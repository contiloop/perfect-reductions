"""Support and extremal probabilities for perfect binary trees.

Positive integer leaves in a common binary unit. Label counts include
all permutations of the labels on repeated values.
"""
from collections import Counter
from math import comb, factorial, prod


def _domain(h, p):
    if type(h) is not int or h < 1 or type(p) is not int or p < 2:
        raise ValueError("expected h >= 1 and p >= 2")


def block(p, b, r):
    """One support-block layout, scaled by 2**(b+p-1)."""
    _domain(b, p)
    if not 2 <= b <= 1 << p or type(r) is not int or not 0 <= r < b:
        raise ValueError("need 2 <= b <= 2**p and 0 <= r < b")
    scale = 1 << (b+p-1)
    left, right = [scale << p], [scale]
    for i in range(1, b):
        length = 1 << (i-1)
        ones, tiny = [scale//length]*length, [1]*length
        left.extend(tiny if i <= r else ones)
        right.extend(ones if i <= r else tiny)
    return tuple(left+right)


def support_witness(p, h, index):
    """One of 1 + floor(h/2) consecutive outputs on a common multiset."""
    _domain(h, p)
    if h < 2 or type(index) is not int or not 0 <= index <= h//2:
        raise ValueError("need h >= 2 and 0 <= index <= h//2")
    H = 1 << p
    d, end = divmod(h, H)
    j, i = divmod(index, H//2)
    # Make the partly traversed block outermost. Every other block has
    # a power-of-two output, so every intermediate rescaling is exact.
    if j < d:
        stages = [(H, max(0, 2*i-1))]+[(H, H-1)]*j+[(H, 0)]*(d-j-1)
        if end >= 2:
            stages.append((end, 0))
    else:
        stages = [(H, H-1)]*d
        if end >= 2:
            stages.insert(0, (end, max(0, 2*i-1)))
    word = [1]
    for b, r in stages:
        inner = block(p, b, r)
        word = [a*x for a in word for x in inner]
    return tuple(word)*(2 if end == 1 else 1)


def _weight(m, k):
    """Product of factorials of k balanced counts totaling m."""
    a, r = divmod(m, k)
    return (factorial(a)**(k-r) if a > 1 else 1)*factorial(a+1)**r


def optimal_profile(h, p):
    """Minimize the labeled count within the lower-bound equality family.

    Return (count, endpoint-pair counts). The transition has nonincreasing
    smallest minimizing predecessor indices as the current count increases.
    """
    _domain(h, p)
    k = (1 << (p-1))-1
    sizes = [comb(h-1, j) for j in range(h)]
    facts = [1]
    for x in range(1, 1+max(sizes)*2):
        facts.append(x*facts[-1])
    prev = [1]
    pointers = []
    for m in sizes:
        new, back = [0]*(m+1), [0]*(m+1)

        def solve(lo, hi, first, last):
            if lo > hi:
                return
            b = (lo+hi)//2
            val, a = min((prev[a]*(facts[a+b]//facts[a]), a)
                         for a in range(first, last+1))
            new[b] = val*_weight(m-b, k)
            back[b] = a
            solve(lo, b-1, a, last)
            solve(b+1, hi, first, a)

        solve(0, m, 0, len(prev)-1)
        pointers.append(back)
        prev = new
    best, a = min((v, a) for a, v in enumerate(prev))
    path = []
    for back in reversed(pointers):
        path.append(a)
        a = back[a]
    count = (best*prod(factorial(m) for m in sizes)) << ((1 << h)-1)
    return count, tuple(reversed(path))


def extremal_leaves(h, p, mode="optimal"):
    """A minimizing layout, scaled by H**h to use only integers."""
    _domain(h, p)
    k = (1 << (p-1))-1
    sizes = tuple(comb(h-1, j) for j in range(h))
    if mode == "optimal":
        boundary = optimal_profile(h, p)[1]
    elif mode == "powers":
        boundary = sizes
    elif mode == "interior":
        boundary = (0,)*h
    else:
        raise ValueError("unknown profile")
    seen = [0]*h
    out = []
    for i in range(1 << (h-1)):
        j = i.bit_count()
        step = 1 << (p*(h-1-j))
        s = 1 if seen[j] < boundary[j] else 2+(seen[j]-boundary[j]) % k
        out.extend((s*step, ((1 << p)+1-s)*step))
        seen[j] += 1
    return tuple(out)


def lower_count(values, p, target):
    """Count labeled layouts attaining target AND the global lower factor.

    A target that is not the lower bound has count zero for this predicate.
    This function does not count general attainable outputs.
    """
    values = tuple(values)
    n = len(values)
    h = n.bit_length()-1
    _domain(h, p)
    if n != 1 << h or type(target) is not int or target <= 0:
        raise ValueError("expected 2**h leaves and a positive integer target")
    if any(type(x) is not int or x <= 0 or x % (1 << max(0, x.bit_length()-p))
           for x in values):
        raise ValueError("expected positive p-bit representable integers")
    H = 1 << p
    if target & (target-1) or (sum(values) << (p*h)) != target*(H+1)**h:
        return 0
    endpoints = Counter()
    pairs = [Counter() for _ in range(h)]
    for x, mult in Counter(values).items():
        level = (target.bit_length()-1-(x-1).bit_length())//p
        if level < 0 or level > h:
            return 0
        if x << (p*level) == target:
            endpoints[level] += mult
        elif level == h:
            return 0
        else:
            raw, leftover = divmod(x << (p*(level+1)), target)
            if leftover or not 2 <= raw <= H-1:
                return 0
            pairs[level][raw] += mult
    answer = 1 << (n-1)
    previous = 0
    for j, row in enumerate(pairs):
        m = comb(h-1, j)
        answer *= factorial(m)
        need = m
        for s, freq in row.items():
            if row[H+1-s] != freq:
                return 0
            if s <= H//2:
                need -= freq
                answer *= factorial(freq)
        if need < 0 or endpoints[j] != previous+need:
            return 0
        answer *= factorial(need)*comb(previous+need, need)
        previous = need
    return answer if endpoints[h] == previous else 0
