"""Strong 3-PARTITION reduction for a perfect tree with free leaf assignment.

Run python -B -m research.precision.balanced to reproduce the finite base
certificate. All DP values use the spacing of a single anchor as unit.
The constructed inputs and threshold use ordinary positive integers.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import NamedTuple


BASE_HEIGHT = 5
BASE_ANCHORS = 18


def spacing(k):
    """Smallest power of two at least k, for a positive anchor count."""
    return 1 << (k-1).bit_length()


@dataclass(frozen=True)
class Plan:
    k: int
    parity: int
    score: int
    groups: int
    # With two anchored children, delta is the local rounding error.
    # With just a left child, delta is the gain from its small sibling.
    delta: int = 0
    left: Plan | None = None
    right: Plan | None = None

    @property
    def rank(self):
        return self.score, -self.groups, self.k


def _joins(left, right):
    """Enumerate the best feasible error for each parent parity.

    Child outputs may shift by even multiples of their respective spacings.
    Their sum thus ranges over one residue class modulo twice the smaller.
    """
    k = left.k + right.k
    s, u, v = spacing(k), spacing(left.k), spacing(right.k)
    modulus = 2*min(u, v)
    for q in (0, 1):
        limit = s//2 - q  # ties can only produce an even index
        residue = q*s - left.parity*u - right.parity*v
        error = limit - (limit-residue) % modulus
        if error >= -limit:
            yield Plan(k, q, left.score+right.score+error,
                       left.groups+right.groups, error, left, right)


def _attachments(child, length, witness):
    s = spacing(child.k)
    if length < 4*s:
        gains = (0,)
    elif length > 4*s:
        gains = (length//8,)
    elif witness:
        # A canonical assignment uses all active leaves in unit groups.
        gains = (1,) if s == 1 else ()
    else:
        gains = (0, s)
    for gain in gains:
        q = child.parity ^ ((gain//s) % 2)
        groups = child.groups + int(length == 4 and s == gain == 1)
        yield Plan(child.k, q, child.score+gain, groups, gain, child)


@cache
def _base(witness):
    """Optimize over all splits, retaining the fewest unit groups at a tie."""
    layer = {(1, q): Plan(1, q, -1, 0) for q in (0, 1)}
    for h in range(BASE_HEIGHT):
        best = {}

        def keep(candidate):
            key = candidate.k, candidate.parity
            if key not in best or candidate.rank > best[key].rank:
                best[key] = candidate

        for left in layer.values():
            for candidate in _attachments(left, 1 << h, witness):
                keep(candidate)
            for right in layer.values():
                if left.k <= right.k:
                    for candidate in _joins(left, right):
                        keep(candidate)
        layer = best
    return tuple(layer.values())


def base_table():
    """Rows (spacing, (even max, min groups), (odd max, min groups))."""
    rows = []
    for i in range(BASE_HEIGHT+1):
        s = 1 << i
        row = [s]
        for q in (0, 1):
            best = max((p for p in _base(False)
                        if spacing(p.k) == s and p.parity == q),
                       key=lambda p: p.rank)
            row.append((best.score, best.groups))
        rows.append(tuple(row))
    return tuple(rows)


def canonical(height, parity=0):
    """Build a maximizing residue plan independently of the source numbers."""
    if type(height) is not int or height < BASE_HEIGHT or parity not in (0, 1):
        raise ValueError("expected height >= 5 and parity 0 or 1")
    even, odd = (next(p for p in _base(True)
                      if p.k == BASE_ANCHORS and p.parity == q) for q in (0, 1))
    for h in range(BASE_HEIGHT, height):
        even, odd = (Plan(even.k+odd.k, 0, even.score+odd.score+(1 << h),
                          even.groups+odd.groups, 1 << h, odd, even),
                     Plan(2*even.k, 1, 2*even.score, 2*even.groups, 0, even, even))
    return (even, odd)[parity]


class Instance(NamedTuple):
    p: int
    unit: int
    sign: int
    leaves: tuple[int, ...]
    threshold: int
    slots: tuple[int, ...]
    items: tuple[int, ...]
    target: int

    def witness(self, triples):
        """Permute active leaves according to triples of zero-based indices."""
        triples = tuple(tuple(t) for t in triples)
        indices = [i for t in triples for i in t]
        if (any(type(i) is not int for i in indices)
                or sorted(indices) != list(range(len(self.items)))
                or any(len(t) != 3 or sum(self.items[i] for i in t) != self.target
                       for t in triples)):
            raise ValueError("expected a solution of the given 3-PARTITION instance")
        result = list(self.leaves)
        for j, triple in enumerate(triples):
            for pos, i in enumerate((*triple, len(self.items)+j)):
                result[self.slots[4*j+pos]] = self.leaves[self.slots[i]]
        return tuple(result)


def _layout(plan, n, required, offset, residues, slots):
    """Solve the congruences top down, with anchors recorded modulo 2N."""
    left, right = plan.left, plan.right
    if left is None:
        residues[offset] = required % (2*len(residues))
        return
    half = n//2
    raw = required - plan.delta
    if right is None:
        if half == 4 and plan.delta == 1:
            slots.extend(range(offset+half, offset+n))
        _layout(left, half, raw, offset, residues, slots)
        return
    # Give the larger spacing its smallest allowed residue. The remaining
    # sum has the required smaller residue by the transition congruence.
    if left.k > right.k:
        left, right = right, left
    y = right.parity*spacing(right.k)
    _layout(left, half, raw-y, offset, residues, slots)
    _layout(right, half, y, offset+half, residues, slots)


def construct(items, target, sign=1):
    """Return a maximum (+1) or minimum (-1) instance without a solution."""
    items = tuple(items)
    m, leftover = divmod(len(items), 3)
    if (not m or leftover or type(target) is not int or target <= 0
            or any(type(x) is not int or not target < 4*x < 2*target for x in items)
            or sum(items) != m*target):
        raise ValueError("invalid 3-PARTITION input")
    if type(sign) is not int or sign not in (-1, 1):
        raise ValueError("expected sign +1 or -1")

    groups = spacing(m)
    n = groups << BASE_HEIGHT
    plan = canonical(n.bit_length()-1)
    residues = [None]*n
    slots = []
    _layout(plan, n, 0, 0, residues, slots)
    if len(slots) != 4*groups:
        raise ArithmeticError("wrong number of active slots")

    # A zero-code quartet has three ordinary items and a balancer, or four
    # padding items. A single passive leaf spoils any profitable quartet.
    codes = [8*(3*x-target)+1 for x in items] + [-3]*m + [0]*(4*(groups-m))
    offsets = [8*z+1 for z in codes]
    penalty = 4*max(map(abs, offsets))+1
    b = 1 << (n*penalty).bit_length()
    unit = 8*b
    p = (100*n*n*max(n, b)).bit_length()
    anchor = (1 << p) - 10*n*n
    shift = 2*n*unit
    leaves = [shift + sign*(b-penalty) if r is None
              else unit*(anchor + (sign*r) % (2*n)) for r in residues]
    for i, d in zip(slots, offsets):
        leaves[i] = shift + sign*(b+d)

    total = sum(x for x, r in zip(leaves, residues) if r is not None)
    threshold = total + (n-plan.k)*shift + sign*unit*(plan.k+plan.score)
    return Instance(p, unit, sign, tuple(leaves), threshold, tuple(slots),
                    items, target)


if __name__ == "__main__":
    print("spacing   even (score, groups)   odd (score, groups)")
    for grid, even, odd in base_table():
        print(f"{grid:7}   {str(even):22} {odd}")
    for parity in (0, 1):
        plan = canonical(BASE_HEIGHT, parity)
        print(f"witness q={parity} k={plan.k} score={plan.score} groups={plan.groups}")
