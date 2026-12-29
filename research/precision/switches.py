"""A fixed matching of leaf swaps for perfect nearest-even sums.

At precision p >= 3 let B = 2**(p-1) + 1. The only raw leaves are
B-1 and B+1. After normalization by subtree size, offsets from B combine
by sign(x+y). Thus (-1, 0) encodes AND and (0, 1) encodes OR.

An active unswapped cell selects a literal. The left half checks that no
variable has both signs selected. The right checks that every clause has
a selection. The full rounded sum is N*B on acceptance and N*(B-1)
otherwise. Swapping every active cell always gives the latter.
"""
from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True)
class Instance:
    p: int
    d: int
    columns: tuple[tuple[int, ...], ...]
    leaves: tuple[int, ...]
    switches: tuple[tuple[int, int], ...]
    active: tuple[int, ...]

    def permuted(self, mask: int) -> tuple[int, ...]:
        """Apply set bits to the full matching in signed row-major order.

        Rows are +1, -1, +2, -2, ... . Only the bit indices in active
        affect the leaf word. Each inactive switch exchanges equal leaves.
        """
        if type(mask) is not int or mask < 0 or mask.bit_length() > len(self.switches):
            raise ValueError("expected one bit per switch")
        result = list(self.leaves)
        while mask:
            bit = mask & -mask
            i, j = self.switches[bit.bit_length() - 1]
            result[i], result[j] = result[j], result[i]
            mask -= bit
        return tuple(result)


def construct(clauses, p=3, *, variables=None, d=None) -> Instance:
    """Build one instance from nonempty clauses.

    Each clause contains one or more distinct signed integers. Variables
    are numbered from 1 to variables (default: largest index). Opposite
    signs may occur in one clause. Choose d a power of two at least two
    fitting all variables and expanded clauses, or use the smallest fit.
    """
    if type(p) is not int or p < 3:
        raise ValueError("expected integer precision p >= 3")
    columns = tuple(tuple(c) for c in clauses)
    if not columns or any(not c
                          or any(type(x) is not int or x == 0 for x in c)
                          or len(set(c)) != len(c) for c in columns):
        raise ValueError("expected nonempty clauses of distinct literals")
    largest = max(abs(x) for c in columns for x in c)
    if variables is None:
        variables = largest
    if type(variables) is not int or variables < largest:
        raise ValueError("variable count must cover all literal indices")
    needed = max(2, variables, len(columns))
    if d is None:
        d = 1 << (needed - 1).bit_length()
    if type(d) is not int or d < needed or d & (d - 1):
        raise ValueError("expected a power of two fitting all variables and columns")
    columns += (columns[-1],) * (d - len(columns))

    low = 1 << (p - 1)
    high = low + 2
    block = 16 * d
    half = d * block
    leaves = [low] * (2 * half)
    switches = []
    active = []

    # Each variable block contains two 4d rows, then 8d minus leaves.
    # Appending 2d pluses converts a row AND to high encoding. The next
    # join takes the OR of the two rows before conversion back to low.
    for row in range(2 * d):
        literal = (row // 2 + 1) * (-1 if row % 2 else 1)
        start = (row // 2) * block + (row % 2) * 4 * d
        leaves[start + 2*d:start + 4*d] = [high] * (2*d)
        for col, clause in enumerate(columns):
            left = start + 2 * col
            right = half + col * block + 2 * row
            if literal in clause:
                active.append(len(switches))
                leaves[right] = high
            else:
                leaves[left + 1] = high
            leaves[right + 1] = high
            switches.append((left, right))

    # Each clause OR occupies 4d leaves. Its neutral sibling preserves
    # high encoding, then the remaining 8d minus leaves convert to low.
    for col in range(d):
        start = half + col * block
        leaves[start + 4*d:start + 8*d] = [low, high] * (2*d)
    return Instance(p, d, columns, tuple(leaves), tuple(switches), tuple(active))


def one_in_three(clauses, *, variables, p=3):
    """One oracle query for positive exact-one SAT with distinct variables.

    An accepting assignment gives three nonempty selections per original
    clause: the negative pair of its two false variables has two true
    literals. Forced signs on padding variables make the event rare.
    """
    clauses = tuple(tuple(row) for row in clauses)
    if (type(variables) is not int or variables < 1 or not clauses
            or any(len(c) != 3 or len(set(c)) != 3
                   or any(type(x) is not int or not 1 <= x <= variables for x in c)
                   for c in clauses)):
        raise ValueError("expected positive exact-one clauses on declared variables")
    cols = [(i, -i) for i in range(1, variables+1)]
    for x, y, z in clauses:
        cols.extend(((x, y, z), (-x, -y), (-x, -z), (-y, -z)))
    width = 1 << (len(cols)-1).bit_length()
    padding = tuple(range(variables+1, variables+width+1))
    # Each added variable is forced negative. Only the first negative
    # literal may be selected in the remaining dense clauses.
    cols.extend((-i,) for i in padding)
    d = 4*width
    cols.extend([(-padding[0], *padding[1:])]*(d-len(cols)))
    return construct(cols, p, variables=variables+width, d=d)


def centered(instance: Instance, e=0) -> Instance:
    """Append a fixed positive-root sibling so the exact total is n*B+e.

    The input must be an unextended instance from construct. An accepting
    mask then gives n*(B+1), and every other mask gives n*B.
    """
    if type(e) is not int or e not in (0, 2):
        raise ValueError("expected e=0 or 2")
    n = len(instance.leaves)
    if n != 32*instance.d**2:
        raise ValueError("expected a single unextended instance")
    low = 1 << (instance.p-1)
    high = low+2

    # A block of sixteen has child signs + and 0. It uses eleven
    # high leaves, complementary to the five per sixteen in the circuit.
    sibling = ([high]*11 + [low]*5) * (n//16)
    if e:
        sibling[-1] = high
    return replace(instance, leaves=instance.leaves+tuple(sibling))


def extrema(values, switches, add):
    """Exact extrema under any matching, using conditional subtree tables.

    Supply a deterministic coordinatewise monotone addition function.
    States are indexed by the set of crossing switches that are on.
    Disjoint subtree interiors can attain their extrema independently.
    """
    values = tuple(values)
    n = len(values)
    if n < 1 or n & (n-1):
        raise ValueError("expected a power-of-two leaf count")
    pairs = {}
    for edge, (i, j) in enumerate(switches):
        if (type(i) is not int or type(j) is not int or i == j
                or min(i, j) < 0 or max(i, j) >= n or i in pairs or j in pairs):
            raise ValueError("expected disjoint pairs of distinct leaf positions")
        pairs[i], pairs[j] = (edge, j), (edge, i)

    def visit(start, size):
        if size == 1:
            x = values[start]
            table = {frozenset(): (x, x)}
            if start in pairs:
                edge, dest = pairs[start]
                y = values[dest]
                if x != y:
                    active = frozenset((edge,))
                    table[active] = y, y
                    return active, table
            return frozenset(), table
        width = size//2
        left_edges, left = visit(start, width)
        right_edges, right = visit(start+width, width)
        shared = left_edges & right_edges
        parent = {}
        for lbits, (lmin, lmax) in left.items():
            for rbits, (rmin, rmax) in right.items():
                if (lbits ^ rbits) & shared:
                    continue
                key = lbits ^ rbits
                a, b = add(lmin, rmin), add(lmax, rmax)
                if key in parent:
                    low, high = parent[key]
                    a, b = min(a, low), max(b, high)
                parent[key] = a, b
        return left_edges ^ right_edges, parent

    _, roots = visit(0, n)
    return roots[frozenset()]
