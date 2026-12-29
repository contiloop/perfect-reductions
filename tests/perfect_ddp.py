"""Two-rank MNIST DDP experiment varying only the final addend order."""
import argparse
import copy
from datetime import datetime, timezone, timedelta
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import struct
import sys

import numpy as np
import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel

FILES = {
    "train-images-idx3-ubyte.gz": ("f68b3c2dcbeaaa9fbdd348bbdeb94873", (2051, 60000, 28, 28)),
    "train-labels-idx1-ubyte.gz": ("d53e105ee54ea40749a09fcbcd1e9432", (2049, 60000)),
    "t10k-images-idx3-ubyte.gz": ("9fb629c4189551a2d022fa330f9573f3", (2051, 10000, 28, 28)),
    "t10k-labels-idx1-ubyte.gz": ("ec29112dd5afa0611ce80d1b7f02629c", (2049, 10000)),
}
SEEDS = dict(init=1729, permutation=1730, epochs=[1731, 1732])
BATCH = 500
CHECKPOINTS = (1, 120, 240)


def load_mnist(folder):
    hashes, tensors = {}, []
    for name, (md5, header) in FILES.items():
        data = (folder / name).read_bytes()
        if hashlib.md5(data).hexdigest() != md5:
            raise ValueError(f"MD5 mismatch: {name}")
        hashes[name] = hashlib.sha256(data).hexdigest()
        raw = gzip.decompress(data)
        prefix = struct.pack(f">{len(header)}I", *header)
        if not raw.startswith(prefix):
            raise ValueError(f"bad header: {name}")
        values = np.frombuffer(raw, np.uint8, offset=len(prefix)).reshape(header[1:])
        x = torch.from_numpy(values.copy())
        tensors.append(x.flatten(1).float().div_(255) if x.ndim == 3 else x.long())
    return hashes, tensors


def shuffle(size, seed):
    return torch.randperm(size, generator=torch.Generator().manual_seed(seed))


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Linear(784, 256)
        self.output = nn.Linear(256, 10)

    def products(self, x):
        return self.hidden(x).relu()[:, None, :] * self.output.weight

    def reduce(self, products, order, tree=False):
        terms = products.index_select(-1, order)
        if tree:
            while terms.shape[-1] > 1:
                terms = terms[..., ::2] + terms[..., 1::2]
            return terms[..., 0] + self.output.bias
        return torch.sum(terms, dim=-1) + self.output.bias

    def forward(self, x, order):
        return self.reduce(self.products(x), order)


@torch.no_grad()
def snapshot(model):
    flat = nn.utils.parameters_to_vector(model.parameters())
    peers = [torch.empty_like(flat) for _ in range(2)]
    dist.all_gather(peers, flat)
    if not torch.equal(peers[0].view(torch.int32), peers[1].view(torch.int32)):
        raise ArithmeticError("rank parameters differ")
    return flat.cpu().numpy()


@torch.no_grad()
def evaluate(model, images, orders, frozen):
    model.eval()
    outputs = {}
    for x in images.split(BATCH):
        products = model.products(x)
        for layout, order in orders.items():
            for method in (("sum", "tree") if frozen else ("sum",)):
                logits = model.reduce(products, order, method == "tree")
                outputs.setdefault(f"{method}_{layout}", []).append(logits)
    return {key: torch.cat(parts).cpu().numpy() for key, parts in outputs.items()}


def delta(a, b):
    diff = a.astype(np.float64) - b
    return dict(total=a.size, changed=int(np.count_nonzero(diff)),
                bitwise_changed=int(np.count_nonzero(a.view(np.int32) != b.view(np.int32))),
                max_abs=float(np.abs(diff).max()), l2=float(np.linalg.norm(diff)))


def summarize(arrays):
    if any(not np.isfinite(x).all() for x in arrays.values()):
        raise ArithmeticError("non-finite output")
    labels = arrays["labels"]

    def compare(left, right):
        a, b = arrays[left], arrays[right]
        pa, pb = a.argmax(1), b.argmax(1)
        return dict(left=left, right=right, logits=delta(a, b), samples=len(labels),
                    samples_changed=int((a != b).any(1).sum()),
                    classes_changed=int((pa != pb).sum()),
                    accuracy_left=float((pa == labels).mean()),
                    accuracy_right=float((pb == labels).mean()))

    params = {run: {str(i): delta(arrays[f"reference_step{i}"], arrays[f"{run}_step{i}"])
                    for i in CHECKPOINTS} for run in ("repeat", "permuted")}
    control = compare("reference_sum_identity", "repeat_sum_identity")
    identical = all(d["bitwise_changed"] == 0
                    for d in [*params["repeat"].values(), control["logits"]])
    return dict(parameters=params, repeat=control, repeat_bitwise_equal=identical,
                frozen={m: compare(f"reference_{m}_identity", f"reference_{m}_permutation")
                        for m in ("sum", "tree")},
                trained_own_order=compare("reference_sum_identity", "permuted_sum_permutation"),
                trained_common_order=compare("reference_sum_identity", "permuted_sum_identity"))


def experiment(tensors, device, rank):
    train_x, train_y, test_x, test_y = tensors
    schedule = torch.stack([shuffle(len(train_x), s) for s in SEEDS["epochs"]])
    permutation = shuffle(256, SEEDS["permutation"])
    orders = dict(identity=torch.arange(256, device=device), permutation=permutation.to(device))
    batches = schedule.reshape(-1, 2, BATCH // 2)[:, rank].contiguous().to(device)
    train_x, train_y, test_x = (t.to(device) for t in (train_x, train_y, test_x))
    torch.manual_seed(SEEDS["init"])
    initial = Classifier()
    arrays = dict(labels=test_y.numpy(), schedule=schedule.numpy(), permutation=permutation.numpy(),
                  initial=nn.utils.parameters_to_vector(initial.parameters()).detach().numpy())
    for run in ("reference", "repeat", "permuted"):
        model = DistributedDataParallel(copy.deepcopy(initial).to(device), device_ids=[device.index])
        if snapshot(model).tobytes() != arrays["initial"].tobytes():
            raise ArithmeticError("initialization mismatch")
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, foreach=False)
        order = orders["permutation" if run == "permuted" else "identity"]
        for step, ids in enumerate(batches, 1):
            optimizer.zero_grad(set_to_none=True)
            logits = model(train_x.index_select(0, ids), order)
            # Avoid the CUDA NLLLoss path under deterministic algorithms.
            targets = train_y.index_select(0, ids).unsqueeze(1)
            loss = -logits.log_softmax(1).gather(1, targets).mean()
            loss.backward()
            optimizer.step()
            if step in CHECKPOINTS:
                arrays[f"{run}_step{step}"] = snapshot(model)
        if rank == 0:
            outputs = evaluate(model.module, test_x, orders, run == "reference")
            arrays.update({f"{run}_{name}": value for name, value in outputs.items()})
            print(run, "finished", flush=True)
        dist.barrier(device_ids=[device.index])
        del optimizer, model
    return arrays


def save(folder, manifest, arrays):
    metrics = summarize(arrays)
    np.savez(folder / "arrays.npz", **arrays)
    for name, record in (("metrics", metrics), ("manifest", manifest)):
        (folder / f"{name}.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    checks = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n"
              for p in sorted(folder.iterdir())]
    (folder / "checksums.sha256").write_text("".join(checks))
    print(json.dumps(metrics), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("WORLD_SIZE") != "2" or os.getenv("LOCAL_WORLD_SIZE") != "2":
        parser.error("requires two local torchrun workers")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    if os.getenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE") == "1":
        parser.error("remove TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")
    rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=90))
    try:
        folder = args.output.resolve()
        if rank == 0:
            if any((p / "manifest.json").exists() for p in folder.parents):
                raise ValueError("nested run directory")
            folder.mkdir(parents=True, exist_ok=False)
        dist.barrier(device_ids=[rank])
        hashes, tensors = load_mnist(args.data)
        arrays = experiment(tensors, device, rank)
        if rank == 0:
            manifest = dict(run_id=folder.name, status="complete", seeds=SEEDS, input_hashes=hashes,
                            time=datetime.now(timezone.utc).isoformat(), argv=sys.argv,
                            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                            python=platform.python_version(), numpy=np.__version__, torch=torch.__version__,
                            torch_git=torch.version.git_version, cuda=torch.version.cuda,
                            nccl=torch.cuda.nccl.version(), backend=dist.get_backend(),
                            devices=[torch.cuda.get_device_name(i) for i in range(2)],
                            deterministic=torch.are_deterministic_algorithms_enabled(),
                            tf32=torch.backends.cuda.matmul.allow_tf32,
                            cublas_workspace=os.environ["CUBLAS_WORKSPACE_CONFIG"],
                            batch=BATCH, checkpoints=CHECKPOINTS, ranks_equal_at_checkpoints=True)
            save(folder, manifest, arrays)
        dist.barrier(device_ids=[rank])
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
