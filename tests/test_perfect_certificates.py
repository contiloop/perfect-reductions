"""Checks independent of the search procedure used to find the base cases."""
from fractions import Fraction
from itertools import product
from random import Random
import unittest

from research.precision.switches import extrema
from tests.perfect_arithmetic import nearest
from tests.test_balanced import evaluate


def formal_plan(layout):
    """Evaluate formal residues, not the data structure used by the planner."""
    layer = []
    for item in layout.split():
        if item in (".", "*"):
            layer.append((0, Fraction(128+(item == "*"), 1024)))
        else:
            layer.append((1, int(item)))
    total = sum(x for j, x in layer if j)
    half = 1
    critical = []
    while len(layer) > 1:
        new = []
        for (i, x), (j, y) in zip(layer[::2], layer[1::2]):
            m = i+j
            z = x+y
            if m:
                grid = 1 << (m-1).bit_length()
                if min(i, j) == 0 and half == 4*grid:
                    critical.append((half, grid))
                z = grid*round(Fraction(z, grid))
            new.append((m, z))
        layer = new
        half *= 2
    k, answer = layer[0]
    return k, answer % 64, answer-total-k, critical


class TestCertificates(unittest.TestCase):
    def test_residues(self):
        even = """22 . . . 62 . 62 1     58 . 1 . 62 . 62 1
                  8 . . . * * * *       50 1 2 0 2 1 62 1"""
        odd = """20 . . . * * * *      54 . 62 1 3 . 62 1
                 53 . . . 58 1 2 0     54 . 62 1 3 . 62 1"""
        self.assertEqual(formal_plan(even), (18, 0, 36, [(4, 1)]))
        self.assertEqual(formal_plan(odd), (18, 32, 26, [(4, 1)]))

    def test_switch_tables(self):
        rng = Random(97)
        for n in (1, 2, 4, 8, 16):
            for _ in range(25):
                values = [rng.choice((0, 1, 2, 4, 5, 6, 16, 32)) for _ in range(n)]
                indices = rng.sample(range(n), 2*rng.randrange(1+n//2))
                pairs = list(zip(indices[::2], indices[1::2]))
                answers = []
                for bits in product((0, 1), repeat=len(pairs)):
                    leaves = values.copy()
                    for bit, (i, j) in zip(bits, pairs):
                        if bit:
                            leaves[i], leaves[j] = leaves[j], leaves[i]
                    answers.append(evaluate(leaves, 3))
                # Measure the rounded additions, including both endpoints.
                calls = 0

                def add(x, y):
                    nonlocal calls
                    calls += 1
                    return nearest(x+y, 3)

                self.assertEqual(extrema(values, pairs, add), (min(answers), max(answers)))
                width = 0
                length = 1
                while length < n:
                    for start in range(0, n, length):
                        block = range(start, start+length)
                        crossing = sum((i in block) != (j in block) for i, j in pairs
                                       if values[i] != values[j])
                        width = max(width, crossing)
                    length *= 2
                self.assertLessEqual(calls, 2*(n-1)*(1 << (3*width//2)))
        with self.assertRaises(ValueError):
            extrema([1]*4, [(0, 1), (0, 2)], int.__add__)
