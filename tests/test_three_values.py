"""Compare the Fibonacci characterization with every perfect-tree root."""
from itertools import product
import unittest

from research.precision.three_values import root_offsets


def _next_layer(layer):
    """Combine every ordered pair of histograms and all actual child sums."""
    result = {}
    for (a, left), (b, right) in product(layer.items(), repeat=2):
        counts = tuple(x + y for x, y in zip(a, b))
        sums = result.setdefault(counts, set())
        sums.update(x + y for x, y in product(left, right))
    return result


class TestThreeValues(unittest.TestCase):
    def test_all_histograms(self):
        # Binary64 addition itself rounds the sums. Spacing at B is one.
        base = float(2**52 + 3)
        layer = {(1, 0, 0): {base - 1}, (0, 1, 0): {base}, (0, 0, 1): {base + 1}}
        for height in range(7):
            if height:
                layer = _next_layer(layer)
            n = 1 << height
            self.assertEqual(len(layer), (n + 1) * (n + 2) // 2)
            for counts, sums in layer.items():
                actual = {n * (base + r) for r in root_offsets(*counts)}
                self.assertEqual(actual, sums, counts)

    def test_two_value_thresholds(self):
        # Exact (F_(h+1), F_(h+2)), including the heights where the
        # two extreme outcomes first become simultaneously attainable.
        for h, cancel, win in ((1, 1, 2), (3, 3, 5), (4, 5, 8), (5, 8, 13),
                               (10, 89, 144), (40, 165580141, 267914296)):
            n = 1 << h
            for threshold in (cancel, win):
                for upper in range(threshold - 1, threshold + 2):
                    if upper > n:
                        continue
                    lower = n - upper
                    roots = root_offsets(lower, 0, upper)
                    self.assertEqual(1 in roots, upper >= win)
                    self.assertEqual(-1 in roots, lower >= win)
                    self.assertEqual(0 in roots, min(lower, upper) >= cancel)
                    self.assertEqual(root_offsets(upper, 0, lower), {-x for x in roots})

    def test_capacity_with_middle_leaves(self):
        # Check run boundaries, a run interior, and cancellation on both
        # sides of equality. The histogram cannot be expanded into leaves.
        n = 1 << 100
        for upper, units in ((1, 0), (2, 16), (3, 24), (4, 28), (5, 32), (8, 38), (13, 43)):
            capacity = units * (n // 64)
            for offset, limit in ((1, capacity), (0, n // 2 + capacity // 2)):
                for lower in range(max(0, limit - 1), limit + 2):
                    roots = root_offsets(lower, n - lower - upper, upper)
                    self.assertEqual(offset in roots, lower <= limit, (offset, lower, upper))

    def test_invalid_counts(self):
        for counts in ((0, 0, 0), (1, 1, 1), (-1, 1, 1), (True, 0, 0), (0, 1.0, 0)):
            with self.assertRaises(ValueError):
                root_offsets(*counts)


if __name__ == "__main__":
    unittest.main()
