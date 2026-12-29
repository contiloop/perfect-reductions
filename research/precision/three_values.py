"""Perfect binary sums of permutations of B-1, B, B+1 for odd B.

Use a common unit in which the three inputs are consecutive significands
with unit spacing, and assume enough exponent range for the whole tree.
After division by subtree size each rounded output is B plus an offset
in {-1, 0, 1}. Nearest-even rounds either half-integer away from odd B,
so the parent offset is the sign of the sum of its child offsets.
"""


def _capacity(height, budget):
    """Most minus leaves compatible with a + root and at most budget pluses.

    The first plus is mandatory. Each successive plus admits 2**(h-1-j)
    more minuses for a run of F_j steps, j = 1, ..., h-1. The remaining
    increments are zero. A negative capacity means + is impossible.
    """
    if not budget:
        return -1
    extra = budget - 1
    capacity = 0
    run, following = 1, 1
    for j in range(1, height):
        if not extra:
            break
        used = min(extra, run)
        capacity += used << (height - 1 - j)
        extra -= used
        run, following = following, run + following
    return capacity


def _two_value_offsets(height, lower, upper):
    # With no middle leaves the capacity saturates at n - F_(h+2).
    # Cancellation requires F_(h+1) of each sign for the two children.
    cancel, win = 1, 1
    for _ in range(height):
        cancel, win = win, cancel + win
    roots = set()
    if lower >= win:
        roots.add(-1)
    if upper >= win:
        roots.add(1)
    if min(lower, upper) >= cancel:
        roots.add(0)
    return frozenset(roots)


def root_offsets(lower: int, middle: int, upper: int) -> frozenset[int]:
    """Return every root offset for counts of B-1, B, B+1, in that order.

    The total n must be a positive power of two. Each r in the result
    denotes the full rounded sum n*(B+r). The sum is reproducible iff
    the result is a singleton. Uses O(log n) operations on O(log n)-bit
    integers and a constant number of such integers.
    """
    if any(type(x) is not int or x < 0 for x in (lower, middle, upper)):
        raise ValueError("expected nonnegative integer counts")
    n = lower + middle + upper
    if not n or n & (n - 1):
        raise ValueError("expected a positive power of two leaves")
    height = n.bit_length() - 1
    if not middle:
        return _two_value_offsets(height, lower, upper)

    roots = set()
    if upper <= _capacity(height, lower):
        roots.add(-1)
    if lower <= _capacity(height, upper):
        roots.add(1)
    # Put all minority leaves in one child. The other child absorbs
    # up to n/2 majority leaves and must have at least one to cancel.
    small, large = sorted((lower, upper))
    if not large or (small and large <= n // 2 + _capacity(height - 1, small)):
        roots.add(0)
    return frozenset(roots)
