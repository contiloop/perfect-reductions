"""Independent exact tests for layout-preserving truncations."""
from collections import Counter
from itertools import product
from math import factorial
from random import Random
import unittest

from research.precision.perfect_cutoff import truncate, sparse_counts
from research.precision.perfect_histogram import counts
from tests.test_balanced import evaluate


def unpack(word, p):
    if not word:
        return (0, 0)
    shift = word.bit_length()-p
    return (word >> shift, shift) if shift >= 0 else (word << -shift, shift)


def expand(x):
    m, e = x
    return m << e if e >= 0 else m >> -e


class TestCutoff(unittest.TestCase):
    def test_each_layout(self):
        for p in (2, 3, 4):
            d = 1 << (p+1)
            alphabet = [0, 1, 2, d-2, d, d+4, d*(d-2), d*d]
            for row in product(alphabet, repeat=4):
                pairs = [unpack(x, p) for x in row]
                self.assertEqual(tuple(map(expand, pairs)), row)
                exact = evaluate(row, p)
                for groups in (True, False):
                    cleaned = tuple(map(expand, truncate(pairs, p, groups=groups)))
                    self.assertEqual(evaluate(cleaned, p), exact, (p, row, cleaned))

    def test_sharpness(self):
        for p in (2, 3, 6, 24, 53):
            for h in range(2, 9):
                d = 1 << (p+1)
                row = [1]
                for j in range(h):
                    row.extend([(d-2)*d**j]+[0]*(2**j-1))
                pairs = [unpack(v, p) for v in row]
                self.assertEqual(truncate(pairs, p)[0], pairs[0])
                self.assertEqual(evaluate(row, p), d**h)
                self.assertEqual(evaluate([0, *row[1:]], p), max(row))
                row[1], row[len(row)//2] = row[len(row)//2], row[1]
                self.assertEqual(evaluate(row, p), max(row))

    def test_sparse_counts(self):
        rng = Random(731)
        for p in (2, 3, 6):
            for _ in range(80):
                pairs = [(rng.randrange(1 << (p-1), 1 << p), rng.randrange(0, 24))
                         for _ in range(8)]
                want = counts([expand(pair) for pair in pairs], p)
                self.assertEqual(sparse_counts(pairs, p),
                                 {unpack(k, p): v for k, v in want.items()})
        gap = 10**100
        self.assertEqual(sparse_counts([(4, -gap)]*7+[(6, gap)], 3),
                         {(6, gap): factorial(8)})
        self.assertEqual(sparse_counts([(0, 0)]*8, 3), {(0, 0): factorial(8)})

    def test_group_removal(self):
        word = [(4, -j) for j in range(24, 37) for _ in range(8)]
        word += [(0, 0)]*(127-len(word))+[(4, 0)]
        self.assertGreater(len(set(truncate(word, 3, groups=False))), 3)
        self.assertEqual(Counter(truncate(word, 3)), {(4, 0): 1, (0, 0): 127})

    def test_invalid(self):
        for v in ([], [(0, 2)], [(-4, 0)], [(1, 2)], [(4, 1.5)], [(4, 0)]*3):
            with self.assertRaises(ValueError):
                truncate(v, 3)
