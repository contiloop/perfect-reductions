"""Positive PARTITION instances for a perfect binary tree with disjoint swaps."""
from typing import NamedTuple


class PerfectPartition(NamedTuple):
    p: int
    half: int
    leaves: tuple[int, ...]
    pairs: tuple[tuple[int, int], ...]

    def inputs(self, mask=0):
        """Bit i exchanges item i with its designated filler in the other group."""
        if type(mask) is not int or not 0 <= mask < 1 << len(self.pairs):
            raise ValueError("invalid swap mask")
        values = list(self.leaves)
        for i, (left, right) in enumerate(self.pairs):
            if mask >> i & 1:
                values[left], values[right] = values[right], values[left]
        return tuple(values)


def construct(items, p=None, *, e=None, sign=None):
    """Use e=0 or 1 for reproducibility, or sign=+1 or -1 for extrema.

    The positive integer items must total 2K. Adjacent pairs are added
    simultaneously at each level, rounding every addition to p bits.
    """
    items = tuple(items)
    if (not items or any(type(x) is not int or x <= 0 for x in items)
            or sum(items) % 2):
        raise ValueError("expected positive integers with even total")
    full = e is not None
    if full:
        if type(e) is not int or e not in (0, 1) or sign is not None:
            raise ValueError("expected only e=0 or e=1")
    elif type(sign) is not int or sign not in (-1, 1):
        raise ValueError("expected sign=+1 or sign=-1")

    k = sum(items)//2
    n = 16 << len(items).bit_length()
    q = n - len(items) - (6 if full else 4)
    d = q + 4
    a = 1 << (16*(d*k + q + 1)).bit_length()
    u = 4*a
    minimum = (32*u - 1).bit_length() if full else (8*a*n).bit_length()
    if p is None:
        p = minimum
    if type(p) is not int or p < minimum:
        raise ValueError("precision too small for the construction")

    # Along the leftmost path, each interval [j,2j) is one sibling subtree.
    leaves = [1]*n
    leaves[0] = a << p
    leaves[1] = a + 1
    left, right = n//16, n//8
    leaves[left] = leaves[right] = a + 1 - d*k
    pairs = tuple((left+i, right+i) for i in range(1, len(items)+1))
    for x, (slot, _) in zip(items, pairs):
        leaves[slot] = d*x
    if full:
        leaves[n//4] = u << p
        leaves[n//2] = 4*u - (3*a + 3 + q) + e
    else:
        leaves[1:] = [6*a + sign*x for x in leaves[1:]]
    return PerfectPartition(p, a, tuple(leaves), pairs)
