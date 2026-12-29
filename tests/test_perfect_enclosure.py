"""Recompute Szász et al. (NeurIPS 2026), Appendix F, equations 24–26."""
from collections import Counter
from fractions import Fraction
from itertools import permutations
from math import inf, nextafter
import unittest


def outward(value, sign):
    """Project an exact real endpoint to the closest enclosing binary64."""
    near = float(value)
    if sign*(value-Fraction(near)) > 0:
        near = nextafter(near, sign*inf)
    return Fraction(near)


def interval(values, sign):
    width = Fraction(len(values), 2**52-len(values))
    total = Fraction(0)
    for x in map(Fraction, values):
        term = outward(x + sign*abs(x)*width, sign)
        total = outward(total+term, sign)
    return total


def ordered(values):
    if len(values) == 1:
        yield values[0]
    for i in range(1, len(values)):
        for x in ordered(values[:i]):
            for y in ordered(values[i:]):
                yield x+y


class TestEnclosure(unittest.TestCase):
    def test_appendix_f(self):
        values = (1., 1., float(2**53), -float(2**53))
        free = Counter(y for a in permutations(values) for y in ordered(a))
        perfect = Counter((a+b)+(c+d) for a, b, c, d in permutations(values))
        self.assertEqual(free, {0: 16, 1: 32, 2: 72})
        self.assertEqual(perfect, {1: 16, 2: 8})
        self.assertEqual([interval(values, i) for i in (-1, 1)], [-18, 23])
