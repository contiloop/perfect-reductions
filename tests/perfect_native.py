"""Optional CPU arithmetic check with PyTorch, separate from the stdlib suite.

Run python -B -m tests.perfect_native. Each level is an explicit elementwise
sum of sibling pairs. This does not query a reduction kernel's hidden tree.
"""
from collections import Counter

from research.precision.perfect_guard import construct as guarded
from research.precision.perfect_partition import construct as partition
from research.precision.switches import centered, construct
from tests.perfect_arithmetic import nearest


def check(rows, p):
    import torch
    dtype = {24: torch.float32, 53: torch.float64}[p]
    level = torch.tensor([[float(x) for x in row] for row in rows], dtype=dtype,
                         device="cpu")
    operations = 0
    while True:
        if level.tolist() != [list(row) for row in rows]:
            raise ArithmeticError("stored values disagree with the integer oracle")
        if len(rows[0]) == 1:
            return operations, Counter(row[0] for row in rows)
        level = level[:, 0::2]+level[:, 1::2]
        operations += level.numel()
        rows = [[nearest(x+y, p) for x, y in zip(row[::2], row[1::2])] for row in rows]


def main():
    import torch
    print("PyTorch", torch.__version__, "CPU")
    for p in (24, 53):
        for e in (0, 2):
            for clauses in (((1,), (2,)), ((1,), (-1,))):
                query = centered(construct(clauses, p), e)
                rows = [query.permuted(i) for i in range(1 << len(query.switches))]
                result = check(rows, p)
                print("swaps", p, e, clauses, *result)
    for e in (0, 1):
        a = partition((1, 2, 3), 24, e=e)
        print("partition", 24, e, *check([a.inputs(i) for i in range(8)], 24))
        b = guarded((6, 6, 6, 7, 8, 9), 21, e, p=53)
        print("guard", 53, e, *check([b.low_witness(), b.witness(((0, 1, 5), (2, 3, 4)))], 53))


if __name__ == "__main__":
    main()
