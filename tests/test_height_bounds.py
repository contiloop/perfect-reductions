"""Finite checks for support bounds, sharp cutoff and extremal probabilities."""
from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, product
from math import comb, factorial, prod
import unittest

from research.precision.height_bounds import (
    block, extremal_leaves, lower_count, optimal_profile, support_witness,
)
from research.precision.perfect_histogram import counts
from tests.test_balanced import evaluate
from tests.perfect_arithmetic import nearest


def convolution(h, alphabet, p):
    """Value-string counts for every histogram using both child orders."""
    layer = {tuple(int(i == j) for j in range(len(alphabet))): Counter({x: 1})
             for i, x in enumerate(alphabet)}
    for _ in range(h):
        new = {}
        for (a, l), (b, r) in product(layer.items(), repeat=2):
            freq = tuple(x+y for x, y in zip(a, b))
            dst = new.setdefault(freq, Counter())
            for u, c in l.items():
                for v, d in r.items():
                    dst[nearest(u+v, p)] += c*d
        layer = new
    return layer


def naive_profile(h, p):
    sizes = [comb(h-1, j) for j in range(h)]
    k = (1 << (p-1))-1
    old = [1]
    for m in sizes:
        new = []
        for b in range(m+1):
            a, r = divmod(m-b, k)
            weight = factorial(m)*factorial(b)*factorial(a)**(k-r)*factorial(a+1)**r
            new.append(weight*min(v*comb(i+b, b) for i, v in enumerate(old)))
        old = new
    return min(old) << ((1 << h)-1)


class TestHeights(unittest.TestCase):
    def test_width(self):
        for p in range(2, 7):
            H = 1 << p
            alphabet = (0, 1, 2, 3, H, H+2, 4*H)
            for h in (1, 2, 3):
                for vals in convolution(h, alphabet, p).values():
                    self.assertLessEqual(len(vals), 2*h)
                    self.assertLessEqual(max(vals)*H**h, min(vals)*(H+2)**h)

    def test_block(self):
        for p in (2, 3, 4, 5, 24, 53):
            H = 1 << p
            for h in range(2, min(H, 10)+1):
                first = Counter(block(p, h, 0))
                roots = set()
                for r in range(h):
                    row = block(p, h, r)
                    self.assertEqual(first, Counter(row))
                    roots.add(evaluate(row, p))
                self.assertGreaterEqual(4*(len(roots)-1), h)
                self.assertGreaterEqual((max(roots)-min(roots))*2*H, h*min(roots))
        H = 4
        for d in (2, 3):
            reference = None
            roots = set()
            for j in range(d):
                for k in range(H):
                    row = block(2, H, k)
                    for i in range(d-1):
                        inner = block(2, H, H-1 if i < j else 0)
                        row = [x*y for x in row for y in inner]
                    if reference is None:
                        reference = Counter(row)
                    self.assertEqual(Counter(row), reference)
                    roots.add(evaluate(row, 2))
            self.assertEqual(len(roots), 1+d*H//2)
            self.assertEqual(max(roots), min(roots)*(1 << d))

    def test_consecutive_witnesses(self):
        for p in (2, 3, 4, 24, 53):
            for h in range(2, 13):
                hist = None
                prior = None
                for i in range(h//2+1):
                    word = support_witness(p, h, i)
                    self.assertEqual(len(word), 1 << h)
                    self.assertTrue(all(x > 0 and not x & (x-1) for x in word))
                    if h >= 1 << p:
                        self.assertLessEqual(max(word), 1 << (2*h))
                    if hist is None:
                        hist = Counter(word)
                    self.assertEqual(Counter(word), hist)
                    value = evaluate(word, p)
                    if prior is not None:
                        self.assertEqual(value, prior+(1 << (prior.bit_length()-p)))
                    prior = value

    def test_rare_counts(self):
        # At p=3 the pair 3*(1, 8) has the required ratio, but the lower
        # endpoint 24 is not a power of two. The sum 27 rounds up to 28.
        self.assertEqual(lower_count((3, 24), 3, 24), 0)
        self.assertEqual(counts((3, 24), 3), {28: 2})
        for p in (2, 3, 4, 5, 6, 24, 53):
            for h in (1, 2, 3):
                target = 1 << (p*h)
                for mode in ("powers", "interior", "optimal"):
                    word = extremal_leaves(h, p, mode)
                    table = counts(word, p)
                    self.assertEqual(min(table), target)
                    self.assertEqual(lower_count(word, p, target), table[target])
        for p in (2, 3):
            H = 1 << p
            alphabet = (1, 2, H-1, H, 2*H, H*(H-1), H*H)
            for hist, values in convolution(2, alphabet, p).items():
                word = [x for x, c in zip(alphabet, hist) for _ in range(c)]
                rate = lower_count(word, p, H*H)
                expected = (values[H*H]*prod(map(factorial, hist))
                            if sum(word) == (H+1)**2 else 0)
                self.assertEqual(rate, expected)

    def test_optimality(self):
        for h in range(1, 10):
            for p in (2, 3, 4, 6):
                expected = naive_profile(h, p)
                best, path = optimal_profile(h, p)
                self.assertEqual(expected, best)
                self.assertEqual(len(path), h)
                word = extremal_leaves(h, p)
                self.assertEqual(lower_count(word, p, 1 << (p*h)), best)
        # Enumerate all possible bottom pairs on the small three-level trees.
        for p in (2, 3):
            H, h = 1 << p, 3
            choices = [list(combinations_with_replacement(range(1, H//2+1), c))
                       for c in (1, 2, 1)]
            best = factorial(8)
            for choice in product(*choices):
                leaves = []
                for j, row in enumerate(choice):
                    for s in row:
                        leaves.extend((x*H**(h-j-1) for x in (s, H+1-s)))
                freq = counts(leaves, p)[H**h]
                self.assertEqual(lower_count(leaves, p, H**h), freq)
                best = min(best, freq)
            self.assertEqual(optimal_profile(h, p)[0], best)

    def test_equality_count_floor(self):
        # The central binomial coefficient is the largest row size.
        # At h=3 and p=2 it exactly fills the available pair types.
        for h in range(1, 11):
            largest = comb(h-1, (h-1)//2)
            floor = (1 << ((1 << h)-1))*prod(factorial(comb(h-1, j)) for j in range(h))
            for p in range(2, 9):
                with self.subTest(h=h, p=p):
                    count, _ = optimal_profile(h, p)
                    if largest <= 1 << (p-1):
                        self.assertEqual(count, floor)
                    else:
                        self.assertGreater(count, floor)

    def test_binary64(self):
        target = 1 << 424
        for mode, prob in (("powers", 6.176167368573843e-113),
                           ("optimal", 4.778240949391398e-304)):
            row = extremal_leaves(8, 53, mode)
            floats = [x/target for x in row]
            self.assertEqual([int(x*target) for x in floats], list(row))
            self.assertGreaterEqual(min(floats), 2.**-424)
            self.assertLessEqual(max(floats), 1.)
            while len(floats) > 1:
                floats = [a+b for a, b in zip(floats[::2], floats[1::2])]
            self.assertEqual(floats, [1.])
            ways = lower_count(row, 53, target)
            self.assertEqual(float(Fraction(ways, factorial(256))), prob)

    def test_domains(self):
        for bad in ([], [-1, 2], [1, 2, 3], [0, 1], [9, 1]):
            with self.assertRaises(ValueError):
                lower_count(bad, 3, 1)
        with self.assertRaises(ValueError):
            optimal_profile(1, 1)
        self.assertEqual(lower_count((2, 3), 2, 3), 0)
