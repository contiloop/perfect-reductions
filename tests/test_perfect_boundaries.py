"""Exhaustive comparisons for the one-bit decision and convexity examples."""
from collections import Counter
from functools import cache
from itertools import combinations_with_replacement, permutations
from math import factorial
import unittest

from research.precision.one_bit import feasible_totals, minimum_at_most
from research.precision.perfect_histogram import counts
from tests.test_balanced import evaluate


@cache
def split_vectors(h, offset, length):
    # All possible depth-truncated rule counts, without terminal constraints.
    vectors = {(0,)*length}
    if h:
        for left in split_vectors(h-1, offset+1, length):
            for right in split_vectors(h-1, offset+2, length):
                vectors.add(tuple(x+y+(i == offset)
                                  for i, (x, y) in enumerate(zip(left, right))))
    return vectors


def one_bit_root(row):
    while len(row) > 1:
        row = tuple(max(a, b)+(abs(a-b) <= 1) for a, b in zip(row[::2], row[1::2]))
    return row[0]


class TestBoundaries(unittest.TestCase):
    def test_one_bit(self):
        for h in range(4):
            vectors = split_vectors(h, 0, max(0, 2*h-1))
            for word in combinations_with_replacement((-100, -2, -1, 0), 1 << h):
                permuted = set(permutations(word))
                roots = set(map(one_bit_root, permuted))
                for t in range(max(word)-1, max(word)+h+2):
                    self.assertEqual(minimum_at_most(word, t), min(roots) <= t, (word, t))
                    self.assertEqual(any(feasible_totals(word, t, s) for s in vectors),
                                     max(roots) >= t, (word, t))

    def test_midpoint(self):
        for p in (16, 24, 53):
            unit, scale = 16384, 1 << p
            bottom = 5*unit*scale
            top = bottom+8*unit
            words = []
            for items, split in (((3, 3, 10, 7, 7, 2), 3), ((2, 2, 2, 10, 8, 8), 4),
                                 ((2, 2, 3, 7, 8, 10), 4)):
                word = [1]*32
                word[0], word[16] = unit*(scale+2), 4*unit*scale
                for i, x in enumerate(items):
                    word[4+i if i < split else 8+i-split] = 1088*x
                self.assertEqual(sum(word), bottom+67608)
                attainable = counts(word, p)
                self.assertEqual(sum(attainable.values()), factorial(32))
                if len(words) < 2:
                    self.assertEqual(set(attainable), {bottom, top})
                    self.assertEqual(evaluate(word, p), top)
                else:
                    self.assertEqual(set(attainable), {bottom})
                words.append(word)
            self.assertEqual(Counter(words[0]+words[1]), Counter(words[2]*2))

    def test_p2(self):
        first = [0, 0, 0, 512, 0, 128, 24, 24, 6, 6, 12, 16, 12, 12, 12, 16]
        second = [0]*11+[128, 0, 512, 96, 96]
        middle = [512, 128, 96, 24, 16, 12, 12, 6]+[0]*8
        self.assertEqual(Counter(first+second), Counter(middle*2))
        for i, prefix in enumerate((first, second, middle)):
            word = [128*x or 1 for x in prefix+[6144]+[0]*15]
            total = counts(word, 2)
            self.assertEqual(sum(total.values()), factorial(32))
            if i < 2:
                self.assertEqual(evaluate(word, 2), 128*8192)
            else:
                self.assertEqual(set(total), {128*6144})
