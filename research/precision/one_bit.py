"""Perfect reductions on powers of two, with a midpoint rounded upward.

Use exponents directly. Every input is positive. For the upper endpoint
this module verifies candidate integer split totals, it does not implement
the general mixed-integer algorithm cited in the paper.
"""
from collections import Counter


def _height(exponents, target):
    n = len(exponents)
    if not n or n & (n-1) or type(target) is not int or any(type(x) is not int
                                                           for x in exponents):
        raise ValueError("expected a power of two integer exponents and an integer target")
    return n.bit_length()-1


def minimum_at_most(exponents, target):
    """Decide whether the one-bit root can have exponent at most target."""
    h = _height(exponents, target)
    if max(exponents) > target:
        return False
    if h == 0:
        return True
    # Shift leaf exponents to the normalized root's coordinate system.
    leaves = [e-target+h for e in exponents]
    indices = range(-h-1, h+2)
    demand = {i: sum(x > i for x in leaves) for i in indices}
    calls = [{i: (1 << t)*max(0, t-i) for i in indices} for t in range(h+1)]

    def fixed(t, i):
        return abs(i) >= t

    for t in range(h+1):
        for i in indices:
            if fixed(t, i):
                calls[t][i] = (1 << t)*max(0, -i)
    while True:
        changed = False

        def lower(t, i, cap):
            nonlocal changed
            if calls[t][i] <= cap:
                return True
            if fixed(t, i) or cap < 0:
                return False
            calls[t][i] = cap
            changed = True
            return True

        for t in range(h):
            for i in range(-h, h+1):
                if not lower(t, i, calls[t+1][i]//2):
                    return False
                if not lower(t+1, i, calls[t][i-1]+calls[t][i+1]):
                    return False
        for i in range(-h-1, h+1):
            if not lower(h, i+1, calls[h][i]-demand[i]):
                return False
        if not changed:
            return True


def feasible_totals(exponents, target, splits):
    """Test one vector of integer split totals for a root >= 2**target."""
    h = _height(exponents, target)
    if len(splits) != max(0, 2*h-1) or any(type(v) is not int or v < 0 for v in splits):
        raise ValueError("invalid split vector")
    if h == 0:
        return exponents[0] >= target
    totals = [*splits, 0, 0]
    prior = before = [0]*(h+1)
    available = Counter(target-e for e in exponents if e < target)
    capacity = sum(e >= target for e in exponents)
    terminals = 0
    for d, count in enumerate(totals):
        arrivals = [int(d == 0) + prior[t] + before[t] for t in range(h)]
        if count > arrivals[-1]:
            return False
        curr = [0]+[min(count, arrivals[t]) for t in range(h)]
        terminals += int(d == 0)+prior[-1]+before[-1]-count
        capacity += available[d]
        if terminals > capacity:
            return False
        before, prior = prior, curr
    return True
