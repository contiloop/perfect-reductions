"""Sample free permutations on CUDA and check every root by integer arithmetic."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import numpy as np
import torch

from research.precision.perfect_partition import construct
from research.precision.perfect_guard import construct as guarded


def reference(x):
    """Integer nearest-even at 24 bits for this positive, sub-2^40 case."""
    while x.shape[1] > 1:
        y = x[:, ::2]+x[:, 1::2]
        exponents = np.frexp(y.astype(np.float64))[1]  # exact in binary64
        step = np.left_shift(np.int64(1), np.maximum(exponents-24, 0).astype(np.int64))
        q, r = np.divmod(y, step)
        x = (q+((2*r > step) | ((2*r == step) & (q % 2 == 1))))*step
    return x[:, 0]


def pair_sum(t):
    while t.size(1) > 1:
        t = t[:, ::2] + t[:, 1::2]
    return t[:, 0]


def distribution(values, exact):
    keys, counts = np.unique(values-exact, return_counts=True)
    return {str(int(k)): int(c) for k, c in zip(keys, counts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    directory = parser.parse_args().output
    if not torch.cuda.is_available():
        parser.error("CUDA required")
    if any((p/"manifest.json").exists() for p in directory.resolve().parents):
        parser.error("nested runs are not allowed")
    directory.mkdir(parents=True)
    torch.use_deterministic_algorithms(True)
    data = construct((1, 2, 3), p=24, e=0)
    xs = np.array(data.leaves, dtype=np.int64)
    count, batch, seed = 262144, 8192, 20261228
    rng = np.random.Generator(np.random.PCG64(seed))
    cpu, gpu, native = [], [], []
    digest = hashlib.sha256()
    for _ in range(count//batch):
        rows = rng.permuted(np.tile(xs, (batch, 1)), axis=1)
        digest.update(rows.astype("<i8", copy=False).tobytes())
        x = torch.as_tensor(rows, device="cuda", dtype=torch.float32)
        if not np.array_equal(x.cpu().numpy(), rows):
            raise ArithmeticError("input storage mismatch")
        a, b = pair_sum(x), x.sum(1)
        if not a.is_cuda or not b.is_cuda or not (torch.equal(b, x.sum(1)) and
                                                torch.equal(a, pair_sum(x))):
            raise ArithmeticError("device or repeat mismatch")
        truth = reference(rows)
        if not np.array_equal(a.cpu().numpy(), truth):
            raise ArithmeticError("explicit CUDA tree differs from the integer tree")
        cpu.append(truth)
        gpu.append(a.cpu().numpy().astype(np.int64))
        native.append(b.cpu().numpy().astype(np.int64))
    cpu, gpu, native = map(np.concatenate, (cpu, gpu, native))
    exact = sum(data.leaves)
    kernels = []
    if torch.profiler.ProfilerActivity.CUDA in torch.profiler.supported_activities():
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                torch.profiler.ProfilerActivity.CUDA]) as prof:
            x.sum(1)
            torch.cuda.synchronize()
        kernels = sorted({event.name for event in prof.events()
                          if event.device_type == torch.autograd.DeviceType.CUDA})
    b = guarded((6, 6, 6, 7, 8, 9), 21, p=53)
    witnesses = [b.low_witness(), b.witness(((0, 1, 5), (2, 3, 4)))]
    z = torch.tensor([[float(v) for v in row] for row in witnesses],
                     device="cuda", dtype=torch.float64)
    result = pair_sum(z).cpu().tolist()
    if z.cpu().tolist() != [list(r) for r in witnesses] or result != [b.low, b.high]:
        raise ArithmeticError("binary64 witness mismatch")
    np.savez(directory/"roots.npz", leaves=xs, reference=cpu, tree=gpu, native=native)
    report = dict(run_id=directory.name, status="complete", device=torch.cuda.get_device_name(),
                  torch=torch.__version__, cuda=torch.version.cuda, git=torch.version.git_version,
                  python=platform.python_version(), numpy=np.__version__, seed=seed, batch=batch,
                  rows=count, stored_input_i64_sha256=digest.hexdigest(),
                  script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  exact=exact, tree=distribution(gpu, exact), native=distribution(native, exact),
                  disagreement=int((native != gpu).sum()), repeats_equal=True, kernels=kernels,
                  binary64_tree=list(map(int, result)), binary64_native=list(map(int, z.sum(1).tolist())))
    (directory/"manifest.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()
