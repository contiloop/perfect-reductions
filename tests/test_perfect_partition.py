"""Independent perfect-tree checks for both full permutations and selected swaps."""
from array import array
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement, product
from math import factorial, prod
import unittest

from research.precision.perfect_partition import construct
from tests.perfect_arithmetic import nearest


def all_orders(values, rounded):
    """Count distinct leaf strings by output, including both subtree orders.

    A state records the subtree size and multiplicities other than the
    ubiquitous filler. The size determines the omitted multiplicity.
    """
    counts = Counter(values)
    filler = max(counts, key=counts.get)
    del counts[filler]
    labels = tuple(counts)

    @cache
    def visit(size, rare):
        if size == 1:
            return {labels[rare.index(1)] if any(rare) else filler: 1}
        half = size//2
        results = Counter()
        for left in product(*(range(x+1) for x in rare)):
            if not sum(rare)-half <= sum(left) <= half:
                continue
            right = tuple(x-y for x, y in zip(rare, left))
            for a, m in visit(half, left).items():
                for b, n in visit(half, right).items():
                    results[rounded(a+b)] += m*n
        return results

    roots = visit(len(values), tuple(counts.values()))
    return roots, visit.cache_info().currsize


def balanced(values, rounded):
    while len(values) > 1:
        values = [rounded(x+y) for x, y in zip(values[::2], values[1::2])]
    return values[0]


class TestPerfectPartition(unittest.TestCase):
    def check(self, items, p=None):
        solutions = [2*sum(x for i, x in enumerate(items) if mask >> i & 1)
                     == sum(items) for mask in range(1 << len(items))]
        states = 0
        distributions = []
        for mode in (dict(e=0), dict(e=1), dict(sign=1), dict(sign=-1)):
            data = construct(items, p, **mode)
            xs, a = data.leaves, data.half
            n = len(xs)
            self.assertEqual(n, 1 << (16*(len(items)+1)-1).bit_length())
            self.assertEqual(data.pairs, tuple((n//16+i, n//8+i)
                             for i in range(1, len(items)+1)))
            self.assertEqual(xs[0], a << data.p)
            self.assertTrue(all(type(x) is int and x > 0 and nearest(x, data.p) == x
                                for x in xs))
            if p == 24:
                self.assertEqual(tuple(array('f', xs)), xs)

            @cache
            def rounded(z):
                y = nearest(z, data.p)
                if 'sign' in mode:
                    step = 1 << max(0, z.bit_length()-data.p)
                    self.assertNotEqual(2*(z % step), step)
                if p == 24:
                    self.assertLess(z, 1 << 53)
                    self.assertEqual(array('f', [z])[0], y)
                return y

            if 'e' in mode:
                g, r, u = xs[0], xs[n//4], 4*a
                f = g+r+4*u
                self.assertEqual(r, u << data.p)
                self.assertEqual(sum(xs), f+mode['e'])
                self.assertEqual(rounded(sum(xs)), f)
                # In the monotone lower bound, G and Z may merge before R.
                self.assertEqual(rounded(g+xs[n//2])+r, f-u)
                self.assertEqual(rounded(f-u), f)
                baseline, exceptional = f, f+2*u
            else:
                self.assertTrue(all(4*a <= x < 8*a for x in xs[1:]))
                sign = mode['sign']
                baseline = xs[0]+2*a*(3*(n-1)+2*sign)
                exceptional = baseline+2*a*sign
            for mask, solved in enumerate(solutions):
                values = data.inputs(mask)
                self.assertCountEqual(values, xs)
                self.assertEqual(balanced(values, rounded),
                                 exceptional if solved else baseline)

            roots, size = all_orders(xs, rounded)
            states += size
            distributions.append(roots)
            ways = factorial(n)//prod(factorial(m) for m in Counter(xs).values())
            self.assertEqual(sum(roots.values()), ways)
            if 'e' in mode:
                self.assertEqual(set(roots), {baseline, exceptional}
                                 if any(solutions) else {baseline})
            else:
                best = max if sign == 1 else min
                self.assertEqual(best(roots), exceptional if any(solutions) else baseline)
                self.assertEqual(max(abs(y-sum(xs)) for y in roots) > 2*a, any(solutions))
        return sum(solutions), states, distributions

    def test_small_sources(self):
        rows = [self.check(items) for items in combinations_with_replacement(range(1, 7), 3)
                if sum(items) % 2 == 0]
        self.assertEqual((len(rows), sum(bool(x) for x, _, _ in rows),
                          sum(x for x, _, _ in rows), sum(y for _, y, _ in rows)),
                         (28, 9, 18, 81326))

    def test_binary32(self):
        count, states, yes = self.check((1, 2, 3), 24)
        self.assertEqual((count, states), (2, 3566))
        self.assertEqual(yes[:2], [{343597449216: 4996798050619392,
                                    343597481984: 165603237888}]*2)
        self.assertEqual(max(yes[2]), 68721049600)
        self.assertEqual(min(yes[3]), 68721000448)
        count, states, no = self.check((2, 2, 2), 24)
        self.assertEqual((count, states), (0, 1802))
        self.assertEqual(no[:2], [{343597449216: 832827275642880}]*2)
        self.assertEqual(max(no[2]), 68721041408)
        self.assertEqual(min(no[3]), 68721008640)

    def test_other_heights(self):
        for items, count in (((2,), 0), ((2, 2), 2), ((1, 1, 1, 1), 6)):
            self.assertEqual(self.check(items)[0], count)

    def test_domain_and_precision(self):
        for items in ((), (1,), (0, 2), (-1, 3), (True, 1), (1.0, 1)):
            with self.assertRaises(ValueError):
                construct(items, e=0)
        items = (1, 2, 3)
        for mode in ({}, dict(e=2), dict(sign=0), dict(e=False), dict(sign=True),
                     dict(e=1, sign=1)):
            with self.assertRaises(ValueError):
                construct(items, **mode)
        for mode in (dict(e=1), dict(sign=-1)):
            data = construct(items, **mode)
            for p in (data.p-1, 24.0):
                with self.assertRaises(ValueError):
                    construct(items, p, **mode)
            for mask in (-1, 8, 1.0, True):
                with self.assertRaises(ValueError):
                    data.inputs(mask)
