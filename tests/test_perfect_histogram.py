from collections import Counter
from fractions import Fraction
from itertools import combinations_with_replacement, permutations
from math import factorial
import unittest

from research.precision.perfect_histogram import counts
from research.precision.perfect_partition import construct
from tests.test_balanced import evaluate
from tests.test_perfect_partition import all_orders
from tests.perfect_arithmetic import nearest


class TestPerfectHistogram(unittest.TestCase):
    def assert_labeled_counts(self, word, p):
        # permutations() distinguishes positions even for equal leaf values.
        actual = Counter(evaluate(order, p) for order in permutations(word))
        self.assertEqual(counts(word, p), actual)
        orbit_size = 1 << (len(word)-1)
        for ways in actual.values():
            self.assertEqual(ways % orbit_size, 0)

    def test_small_orders(self):
        for p in (2, 3, 4):
            for word in combinations_with_replacement((0, 1, 2, 3, 8, 12, 2**90), 4):
                self.assert_labeled_counts(word, p)
        for word in ((0,)*8, (1, 2, 3, 3, 32, 128, 256, 2**100)):
            self.assert_labeled_counts(word, 3)

    def test_single_orbit_outputs(self):
        # Eight labelings of each four-leaf pairing come from child swaps.
        self.assertEqual(counts((1, 2, 3, 8), 3), {12: 8, 14: 8, 16: 8})
        self.assertEqual(counts((1, 1, 2, 16), 3), {16: 8, 20: 16})

    def test_distinct_labels(self):
        for e in (0, 1):
            with self.subTest(e=e):
                case = construct((1, 2, 3), 24, e=e)
                by_label = counts(case.leaves, 24)
                by_word, _ = all_orders(case.leaves, lambda x: nearest(x, 24))
                self.assertEqual(sum(by_label.values()), factorial(64))
                self.assertEqual(by_label.keys(), by_word.keys())
                for x in by_word:
                    self.assertEqual(by_word[x]*factorial(64), sum(by_word.values())*by_label[x])
                    self.assertEqual(by_label[x] % (1 << 63), 0)

    def test_detection_thresholds(self):
        # Section 4.1. Constant observations can all be low or all be high.
        self.assertEqual(counts((16, 1, 1, 4), 4), {20: 16, 22: 8})
        self.assertEqual(counts((16, 1, 1, 1), 4), {18: 24})
        word = construct((1, 2, 3), 24, e=0).leaves
        roots = counts(word, 24)
        self.assertEqual(len(roots), 2)
        q = Fraction(min(roots.values()), factorial(len(word)))
        a, b = q.numerator, q.denominator
        self.assertAlmostEqual(1 - float(1-q)**1000 - float(q)**1000, 0.0325981653)
        # Clear denominators before exponentiating to check both sides exactly.
        for trials, inverse_miss in ((20915, 2), (90393, 20)):
            t = trials-1
            high, low, total = a**t, (b-a)**t, b**t
            self.assertTrue(inverse_miss*(high+low) >= total)
            self.assertTrue(inverse_miss*(a*high+(b-a)*low) < b*total)

    def test_invalid(self):
        for word in ((), (1, 2, 3), (-1, 2), (9, 1)):
            with self.assertRaises(ValueError):
                counts(word, 3)
