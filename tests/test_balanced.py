"""Independent integer arithmetic checks for the perfect-tree reduction."""
from itertools import combinations, product
from random import Random
import unittest

from research.precision.balanced import (
    Plan, _joins, base_table, canonical, construct, spacing,
)
from tests.perfect_arithmetic import nearest


def evaluate(leaves, p):
    values = leaves
    while len(values) > 1:
        values = [nearest(x+y, p) for x, y in zip(values[::2], values[1::2])]
    return values[0]


class TestBalanced(unittest.TestCase):
    def test_base(self):
        # Every entry gives (largest score, least number of unit gains at it).
        self.assertEqual(base_table(), (
            (1, (3, 1), (3, 1)),
            (2, (3, 0), (3, 2)),
            (4, (5, 1), (6, 1)),
            (8, (12, 2), (11, 2)),
            (16, (26, 1), (20, 1)),
            (32, (36, 1), (26, 1)),
        ))
        for q, score in enumerate((36, 26)):
            plan = canonical(5, q)
            self.assertEqual((plan.k, plan.score, plan.groups), (18, score, 1))

    def test_local_transitions(self):
        # Enumerate residue representatives directly, without the DP's
        # congruence or limit formula. k is the number of anchored leaves.
        grids = {(spacing(i), spacing(j), spacing(i+j)): (i, j)
                 for i in range(1, 65) for j in range(i, 65)}
        for (u, v, s), (i, j) in grids.items():
            for a, b in product((0, 1), repeat=2):
                left, right = Plan(i, a, 0, 0), Plan(j, b, 0, 0)
                expected = {}
                for x in range(a*u, 2*s, 2*u):
                    for y in range(b*v, 2*s, 2*v):
                        index = round((x+y)/s)  # small, exact binary fraction
                        q = index % 2
                        error = index*s - (x+y)
                        expected[q] = max(error, expected.get(q, -s))
                self.assertEqual({p.parity: p.delta for p in _joins(left, right)},
                                 expected)

    def test_higher_levels(self):
        def check(plan, size):
            if plan.right is None:
                if plan.left is None:
                    self.assertEqual(size, 1)
                    return
                if size//2 == 4*spacing(plan.k):
                    self.assertEqual((size, plan.delta), (8, 1))
            else:
                check(plan.right, size//2)
            check(plan.left, size//2)

        even, odd = 36, 26
        for h in range(5, 13):
            n = 1 << h
            for q, score in enumerate((even, odd)):
                plan = canonical(h, q)
                self.assertEqual((plan.score, plan.groups, plan.k),
                                 (score, n//32, 9*n//16))
                check(plan, n)
            even, odd = even+odd+n, 2*even

    def test_signed_witnesses_and_permutations(self):
        random = Random(114)
        for m in (1, 3, 4, 5, 8, 9, 19, 35):
            # Each original triple is either (6,7,8) or (6,6,9).
            items = [6]*m + [6+j%2 for j in range(m)] + [9-j%2 for j in range(m)]
            triples = [(j, m+j, 2*m+j) for j in range(m)]
            for sign in (1, -1):
                case = construct(items, 21, sign)
                n = len(case.leaves)
                self.assertEqual(n, 32 << (m-1).bit_length())
                self.assertEqual(len(case.slots), n//8)
                self.assertEqual(len(set(case.slots)), n//8)
                self.assertEqual(len({x.bit_length() for x in case.leaves}), 2)
                self.assertTrue(all(x > 0 and nearest(x, case.p) == x
                                    for x in case.leaves))
                self.assertEqual(case.threshold % (2*n*case.unit), 0)
                witness = case.witness(triples)
                self.assertCountEqual(witness, case.leaves)
                self.assertEqual(evaluate(witness, case.p), case.threshold)
                shuffled = list(case.leaves)
                for _ in range(6):
                    random.shuffle(shuffled)
                    self.assertLessEqual(sign*(evaluate(shuffled, case.p)
                                               - case.threshold), 0)

    def test_every_two_group_split(self):
        # An unsolvable example and one with a solution. Hold the anchors
        # and padding fixed and enumerate the 70 ways to split eight labels.
        for items, solved in (((6, 6, 6, 8, 8, 8), False),
                              ((6, 6, 6, 7, 8, 9), True)):
            for sign in (1, -1):
                case = construct(items, 21, sign)
                indices = range(8)
                hits = 0
                for group in combinations(indices, 4):
                    order = (*group, *(i for i in indices if i not in group))
                    leaves = list(case.leaves)
                    for pos, i in enumerate(order):
                        leaves[case.slots[pos]] = case.leaves[case.slots[i]]
                    value = evaluate(leaves, case.p)
                    self.assertLessEqual(sign*(value-case.threshold), 0)
                    legal = (sum(i >= 6 for i in group) == 1
                             and sum(items[i] for i in group if i < 6) == 21)
                    self.assertEqual(value == case.threshold, legal)
                    hits += legal
                self.assertEqual(bool(hits), solved)

    def test_invalid(self):
        for items in ((), (6, 7), (5, 8, 8), (6, 6, 6)):
            with self.assertRaises(ValueError):
                construct(items, 21)
        with self.assertRaises(ValueError):
            construct((6, 7, 8), 21, 0)
        case = construct((6, 6, 6, 8, 8, 8), 21)
        for triples in ((), ((0, 1, 2), (3, 4, 5)), ((0, 1, 2), (0, 1, 2))):
            with self.assertRaises(ValueError):
                case.witness(triples)


if __name__ == "__main__":
    unittest.main()
