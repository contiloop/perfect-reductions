"""Exact, layout-preserving truncations for nonnegative perfect reductions.

A positive binary float is (m,e), meaning m*2**e with a p-bit m.
Zero has a unique spelling (0,0). No exponent gap is expanded.
"""
from collections import Counter

from .perfect_histogram import counts


def _validate(values, p):
    if type(p) is not int or p < 2 or not values or len(values) & (len(values)-1):
        raise ValueError("need p >= 2 and a positive power of two leaves")
    for m, e in values:
        if (type(m) is not int or type(e) is not int or m < 0
                or (m == 0 and e != 0) or (m and m.bit_length() != p)):
            raise ValueError("expected normalized nonnegative pairs")


def truncate(values, p, *, groups=True):
    """Keep all positions. For groups use an integer upper bound on power mass."""
    values = tuple(values)
    _validate(values, p)
    if len(values) == 1 or not any(m for m, _ in values):
        return values
    h = len(values).bit_length()-1
    top = max(e for m, e in values if m)
    limit = top + 1 - (p+1)*h
    if groups:
        # All surviving exponents lie in an interval of length O(ph).
        # Set the unit to 2**(limit-1). For every tail cut, upward
        # round each q-power to a power of two, and round the RHS down.
        freq = Counter(e for m, e in values if m and e >= limit)
        total = 0
        start = limit
        for e in sorted(freq):
            rhs = 1 << ((e-start)*p//(p+1))
            if total < rhs:
                limit = e
            upper = ((e+p+1-start)*p+p)//(p+1)
            total += freq[e] << upper
    return tuple((m, e) if m and e >= limit else (0, 0) for m, e in values)


def sparse_counts(values, p):
    """Exact labeled distribution with signed, unbounded binary exponents."""
    clean = truncate(values, p)
    scale = min((e for m, e in clean if m), default=0)
    integers = [m << (e-scale) if m else 0 for m, e in clean]
    answers = {}
    for x, ways in counts(integers, p).items():
        shift = max(0, x.bit_length()-p)
        key = (x >> shift, scale+shift) if x else (0, 0)
        answers[key] = ways
    return answers
