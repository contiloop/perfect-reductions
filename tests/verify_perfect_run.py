"""Offline cross-check for recovered permutation and distributed experiments."""
import argparse
import hashlib
import json
from math import ldexp
from pathlib import Path

import numpy as np

from research.precision.perfect_partition import construct
from tests.perfect_cuda import distribution, reference
from tests.perfect_ddp import BATCH, CHECKPOINTS, FILES, shuffle, summarize


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_permutations(folder):
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["run_id"] == folder.name and manifest["status"] == "complete"
    assert manifest["script_sha256"] == sha(Path(__file__).with_name("perfect_cuda.py"))
    with np.load(folder/"roots.npz", allow_pickle=False) as archive:
        data = dict(archive)
    n, batch = manifest["rows"], manifest["batch"]
    assert (n, batch, manifest["seed"]) == (262144, 8192, 20261228)
    leaves = np.asarray(construct((1, 2, 3), p=24, e=0).leaves, dtype=np.int64)
    assert np.array_equal(data["leaves"], leaves)
    assert all(data[k].dtype == np.int64 for k in ("leaves", "native", "tree", "reference"))
    assert data["native"].shape == data["tree"].shape == data["reference"].shape == (n,)
    rng = np.random.Generator(np.random.PCG64(manifest["seed"]))
    digest = hashlib.sha256()
    for i in range(0, n, batch):
        x = rng.permuted(np.tile(leaves, (batch, 1)), axis=1)
        digest.update(x.astype("<i8", copy=False).tobytes())
        assert np.array_equal(data["reference"][i:i+batch], reference(x)), (
            f"Permutation replay failed at row block {i} with NumPy {np.__version__}. "
            "Check the archive and use NumPy 2.4.2 for CPU replay."
        )
    assert digest.hexdigest() == manifest["stored_input_i64_sha256"]
    assert np.array_equal(data["reference"], data["tree"])
    assert manifest["exact"] == int(data["leaves"].sum()) == 343597449216
    for key in ("tree", "native"):
        assert manifest[key] == distribution(data[key], manifest["exact"])
    assert manifest["repeats_equal"]
    # Count paired offsets directly. The native kernel can have other outputs.
    offsets = np.column_stack((data["tree"], data["native"])) - manifest["exact"]
    pairs, counts = np.unique(offsets, axis=0, return_counts=True)
    joint = {(int(t), int(s)): int(c) for (t, s), c in zip(pairs, counts)}
    for t in manifest["tree"]:
        for s in manifest["native"]:
            joint.setdefault((int(t), int(s)), 0)
    assert manifest["disagreement"] == sum(c for (t, s), c in joint.items() if t != s)
    result = {k: manifest[k] for k in ("rows", "tree", "native", "disagreement")}
    result["paired_offsets_tree_native"] = joint
    return result


def margin_passes(left, right):
    """Count strict top-two gaps above twice the observed maximum logit change.

    Every finite binary32 value is an integer multiple of 2**-149.
    Scaling it by 2**149 is exact in binary64. Python integers handle
    all differences, including those between logits of opposite signs.
    """
    assert left.dtype == right.dtype == np.float32
    assert left.shape == right.shape == (10000, 10)
    passed = 0
    for x, y in zip(left.tolist(), right.tolist()):
        a = [int(ldexp(v, 149)) for v in x]
        b = [int(ldexp(v, 149)) for v in y]
        runner_up, winner = sorted(a)[-2:]
        change = max(abs(u - v) for u, v in zip(a, b))
        if winner - runner_up > 2 * change:
            assert a.index(winner) == b.index(max(b))
            passed += 1
    return passed


def verify_training(folder):
    remaining = {"arrays.npz", "manifest.json", "metrics.json"}
    for line in (folder/"checksums.sha256").read_text().splitlines():
        expected, name = line.split()
        assert name in remaining, f"Unexpected or duplicate checksum for {name}"
        remaining.remove(name)
        assert sha(folder/name) == expected
    assert not remaining, f"Missing checksums for {sorted(remaining)}"
    manifest = json.loads((folder/"manifest.json").read_text())
    assert manifest["run_id"] == folder.name and manifest["status"] == "complete"
    assert manifest["source_sha256"] == sha(Path(__file__).with_name("perfect_ddp.py"))
    assert manifest["backend"] == "nccl" and len(manifest["devices"]) == 2
    assert manifest["deterministic"] and not manifest["tf32"]
    assert manifest["ranks_equal_at_checkpoints"]
    assert manifest["batch"] == BATCH and tuple(manifest["checkpoints"]) == CHECKPOINTS
    assert set(manifest["input_hashes"]) == set(FILES)
    with np.load(folder/"arrays.npz", allow_pickle=False) as archive:
        a = dict(archive)
    seed = manifest["seeds"]["init"]
    assert manifest["seeds"] == dict(init=seed, permutation=seed+1, epochs=[seed+2, seed+3])
    assert np.array_equal(a["permutation"], shuffle(256, seed+1).numpy())
    assert a["schedule"].shape == (2, 60000)
    for ids, epoch in zip(a["schedule"], manifest["seeds"]["epochs"]):
        assert np.array_equal(ids, shuffle(60000, epoch).numpy())
    assert a["labels"].shape == (10000,)
    calculated = summarize(a)
    metrics = json.loads((folder/"metrics.json").read_text())

    def compare(u, v):
        if isinstance(u, dict):
            assert u.keys() == v.keys()
            for k in u:
                compare(u[k], v[k])
        elif isinstance(u, float):
            np.testing.assert_allclose(u, v, rtol=1e-11, atol=0)
        else:
            assert u == v
    compare(calculated, metrics)
    # Post hoc diagnostics on observed pairs only. A failed check is inconclusive.
    pairs = {"frozen_native": calculated["frozen"]["sum"],
             "frozen_perfect": calculated["frozen"]["tree"],
             "trained_common_order": calculated["trained_common_order"]}
    margins = {name: margin_passes(a[pair["left"]], a[pair["right"]])
               for name, pair in pairs.items()}
    return dict(seed=seed, repeat=calculated["repeat_bitwise_equal"],
                prediction_changes=calculated["trained_common_order"]["classes_changed"],
                images=len(a["labels"]), margin_passes=margins)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("enable assertions")
    parser = argparse.ArgumentParser()
    parser.add_argument("layout", type=Path)
    parser.add_argument("ddp", type=Path)
    args = parser.parse_args()
    print(verify_permutations(args.layout))
    print(verify_training(args.ddp))
