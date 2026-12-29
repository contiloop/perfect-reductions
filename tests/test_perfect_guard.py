"""Independent small certificates, labeled counts, and native binary64."""
from itertools import combinations
from math import factorial
from random import Random
import unittest

from research.precision.perfect_guard import construct
from tests.perfect_arithmetic import nearest


def root(values, p):
    assert all(x > 0 and x == nearest(x, p) for x in values)
    while len(values) > 1:
        parents = []
        for x, y in zip(values[::2], values[1::2]):
            rounded = nearest(x+y, p)
            if p == 53:
                assert float(x) == x and float(y) == y
                assert float(x)+float(y) == rounded
            parents.append(rounded)
        values = parents
    return values[0]


def group_orders(length):
    if not length:
        yield ()
        return
    for indices in combinations(range(length), 4):
        rest = [i for i in range(length) if i not in indices]
        for suffix in group_orders(length-4):
            yield indices + tuple(rest[j] for j in suffix)


def partitions(values, k):
    """Unordered partitions of labeled items. Fix the first remaining label."""
    if not values:
        return 1
    return sum(partitions(tuple(v for t, v in enumerate(values) if t not in (0, i, j)), k)
               for i, j in combinations(range(1, len(values)), 2)
               if values[0]+values[i]+values[j] == k)


class TestPerfectGuard(unittest.TestCase):
    def test_binary64(self):
        for items in ((6, 6, 6, 7, 8, 9), (6, 6, 6, 8, 8, 8)):
            ways = partitions(items, 21)
            for e in (0, 1):
                case = construct(items, 21, e, p=53)
                self.assertEqual(sum(case.leaves), case.low+e)
                self.assertEqual(sum(case.calibrated()), case.low+e)
                self.assertEqual(nearest(case.low+e, 53), case.low)
                self.assertEqual(case.high-case.low, 1 << (44 if ways else 43))
                self.assertEqual(root(case.calibrated(), 53), case.high)
                self.assertEqual(root(case.low_witness(), 53), case.low)
                # Every allocation to the two designated quartets. Their
                # internal orders all yield identical exact partial sums.
                hits = 0
                for order in group_orders(8):
                    leaves = list(case.leaves)
                    for j, i in zip(case.slots, order):
                        leaves[j] = case.leaves[case.slots[i]]
                    result = root(leaves, 53)
                    self.assertIn(result, (case.low, case.high))
                    hits += result == case.high
                self.assertEqual(hits, ways*factorial(2)**2)
                if ways:
                    self.assertEqual(hits, 12)
                    self.assertEqual(root(case.witness(((0, 1, 5), (2, 3, 4))), 53),
                                     case.high)

    def test_anchor_separation(self):
        for m in (1, 2, 3, 5, 9, 17):
            for bits in (0, 12, 130):
                case = construct((6, 7, 8)*m, 21, 1, extra_bits=bits)
                n = len(case.leaves)//2
                k = len(case.anchors)
                d = (case.high-case.low)//case.unit
                h = 1 << case.p
                self.assertEqual(k, 9*n//16)
                self.assertEqual(sum(case.leaves), case.low+1)
                self.assertEqual(d, (64*n**3) << bits)
                self.assertEqual((case.low//(d*case.unit)) % 2, 1)
                for i in case.anchors:
                    c = case.leaves[i]//case.unit - h + d
                    self.assertTrue(d < 3*n*c and 16*c < d)
                triples = [(j, j+1, j+2) for j in range(0, 3*m, 3)]
                solved = case.witness(triples)
                self.assertCountEqual(solved, case.leaves)
                self.assertEqual(root(solved, case.p), case.high)
                self.assertEqual(root(case.calibrated(), case.p), case.high)
                self.assertEqual(root(case.low_witness(), case.p), case.low)

    def test_siblings_of_guard(self):
        rng = Random(3312)
        for items in ((6, 6, 6, 7, 8, 9), (6, 6, 6, 8, 8, 8)):
            case = construct(items, 21, p=53)
            for leaves in (case.leaves, case.calibrated()):
                # Move the correction, an arbitrary passive or the guard
                # to every position. Check the necessary root-half condition.
                marked = set(case.anchors + case.slots)
                n = len(leaves)//2
                for source in (2*n-1, 2*n-2, n):
                    for dest in range(2*n):
                        perm = list(range(2*n))
                        perm[source], perm[dest] = perm[dest], perm[source]
                        result = root([leaves[i] for i in perm], 53)
                        permitted = set(perm[:n]) if perm.index(2*n-2) >= n else set(perm[n:])
                        self.assertIn(result, (case.low, case.high))
                        if not marked <= permitted or 2*n-1 in permitted:
                            self.assertEqual(result, case.low)
                for _ in range(20):
                    values = list(leaves)
                    rng.shuffle(values)
                    self.assertIn(root(values, 53), (case.low, case.high))

    def test_domain(self):
        for kwargs in (dict(p=3), dict(e=True), dict(extra_bits=-1)):
            with self.assertRaises(ValueError):
                construct((6, 7, 8), 21, **kwargs)


if __name__ == "__main__":
    unittest.main()
