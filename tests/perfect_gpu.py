"""Optional GPU check for the six FP32 batches in tests.perfect_native."""
import argparse
from collections import Counter
import os
import platform

from research.precision.perfect_partition import construct as partition
from research.precision.switches import centered, construct
from tests.perfect_arithmetic import nearest


def batches():
    for e in (0, 2):
        for clauses in (((1,), (2,)), ((1,), (-1,))):
            instance = centered(construct(clauses, 24), e)
            yield f"swaps {clauses} e={e}", [
                instance.permuted(i) for i in range(1 << len(instance.switches))
            ]
    for e in (0, 1):
        instance = partition((1, 2, 3), 24, e=e)
        yield f"partition e={e}", [instance.inputs(i) for i in range(8)]


def check(torch, device, rows):
    def read(tensor, shape):
        if (tensor.device != device or tensor.dtype != torch.float32
                or tensor.shape != shape):
            raise ArithmeticError("unexpected device, dtype or shape")
        return tensor.cpu().tolist()

    x = torch.tensor(rows, dtype=torch.float32, device=device)
    count, width = len(rows), len(rows[0])
    if read(x, (count, width)) != list(map(list, rows)):
        raise ArithmeticError("stored input mismatch")
    exact, = {sum(row) for row in rows}
    level = x
    while width > 1:
        level = level[:, ::2] + level[:, 1::2]
        width //= 2
        rows = [[nearest(a+b, 24) for a, b in zip(row[::2], row[1::2])]
                for row in rows]
        if read(level, (count, width)) != rows:
            raise ArithmeticError(f"explicit tree mismatch at width {width}")
    roots = [row[0] for row in rows]
    native = read(torch.sum(x, dim=1), (count,))
    if not all(y.is_integer() for y in native):
        raise ArithmeticError("expected finite integral sums")
    print(tuple(x.shape), "adds", count*(x.shape[1]-1), "S", exact,
          "R", nearest(exact, 24), "tree-S", Counter(y-exact for y in roots),
          "sum-S", Counter(int(y)-exact for y in native),
          "different rows", sum(a != b for a, b in zip(roots, native)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", required=True, choices=("mps", "cuda"))
    args = parser.parse_args()
    if args.device == "mps" and os.getenv("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        parser.error("disable PYTORCH_ENABLE_MPS_FALLBACK before starting Python")
    import torch
    backend = torch.backends.mps if args.device == "mps" else torch.cuda
    if not backend.is_available():
        parser.error(f"{args.device} unavailable")
    device = torch.device(args.device, 0)
    for op in ("aten::add.Tensor", "aten::sum.dim_IntList"):
        if not torch._C._dispatch_has_kernel_for_dispatch_key(op, device.type.upper()):
            parser.error(f"missing {device.type} kernel for {op}")
    name = backend.get_name() if device.type == "mps" else backend.get_device_name(device)
    print(platform.python_version(), torch.__version__, torch.version.git_version,
          device, name, platform.mac_ver()[0] if device.type == "mps" else torch.version.cuda)
    for label, rows in batches():
        print(label, end=" ", flush=True)
        check(torch, device, rows)


if __name__ == "__main__":
    main()
