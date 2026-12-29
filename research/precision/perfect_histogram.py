"""Labeled root counts for free permutations on perfect binary trees.

This small reference implementation uses a common integer unit. See the
paper for the extension to sparse exponents. No floating-point library
or external state is needed.
"""
from collections import Counter
from functools import cache
from itertools import product
from math import comb, prod


def _rounded(total, p):
    step = 1 << max(0, total.bit_length()-p)
    # Compare distances, then prefer the even multiple.
    down = (total//step)*step
    return min((down, down+step), key=lambda x: (abs(total-x), (x//step) % 2))


def counts(values, p):
    """Count permutations of distinct labels by rounded sum, preserving zeros."""
    values = tuple(values)
    n = len(values)
    if type(p) is not int or p < 2 or not n or n & (n-1):
        raise ValueError("need p >= 2 and a positive power of two for the size")
    if any(type(x) is not int or x < 0 or _rounded(x, p) != x for x in values):
        raise ValueError("need nonnegative representable integers")
    # A changed path can climb at most p+1 binades per edge, and
    # its last sibling must coexist with the largest input.
    top = max(values)
    cut_exp = top.bit_length() - (p+1)*(n.bit_length()-1)
    cutoff = 1 << max(0, cut_exp) if n > 1 else 0
    hist = Counter(0 if x < cutoff else x for x in values)
    labels = tuple(hist)

    @cache
    def solve(vector):
        size = sum(vector)
        if size == 1:
            return {labels[vector.index(1)]: 1}
        out = Counter()
        for left in product(*(range(c+1) for c in vector)):
            if sum(left) != size//2:
                continue
            right = tuple(c-i for c, i in zip(vector, left))
            choices = prod(comb(c, i) for c, i in zip(vector, left))
            for x, a in solve(left).items():
                for y, b in solve(right).items():
                    out[_rounded(x+y, p)] += choices*a*b
        return dict(out)

    return solve(tuple(hist.values()))
