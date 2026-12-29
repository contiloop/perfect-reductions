"""Independent arithmetic and Boolean checks for the fixed switch matching."""
from array import array
from collections import Counter
from itertools import product
import unittest

from research.precision.switches import centered, construct, one_in_three


def _root(leaves, p):
    values = leaves
    while len(values) > 1:
        sums = (x + y for x, y in zip(values[::2], values[1::2]))
        if p == 24:
            # Binary64 represents every pair sum exactly before this cast.
            values = array("f", sums)
        else:
            values = []
            for total in sums:
                step = 1 << max(0, total.bit_length() - p)
                q, r = divmod(total, step)
                if 2*r > step or (2*r == step and q % 2):
                    q += 1
                values.append(q * step)
    return values[0]


def _active_masks(instance):
    # Enumerate just one representative per inactive-bit equivalence class.
    for bits in product((0, 1), repeat=len(instance.active)):
        yield sum(b << i for i, b in zip(instance.active, bits))


def _consistent_cover(columns, mask):
    selected = set()
    for col, clause in enumerate(columns):
        hit = False
        for x in clause:
            row = 2 * (abs(x) - 1) + (x < 0)
            if not mask & (1 << (row * len(columns) + col)):
                if -x in selected:
                    return False
                selected.add(x)
                hit = True
        if not hit:
            return False
    return True


def _assignment_count(clauses, variables, b):
    total = 0
    for bits in product((False, True), repeat=variables):
        weight = 1
        for clause in clauses:
            true = sum(bits[abs(x) - 1] == (x > 0) for x in clause)
            weight *= ((1 << true) - 1) ** b
        total += weight
    return total


class TestSwitches(unittest.TestCase):
    def test_fixed_matching_and_histogram(self):
        for d in (2, 4, 8):
            a = construct(((1,),), d=d)
            b = construct(((1, -1, 2), (-2, 1)), d=d)
            self.assertEqual(a.switches, b.switches)
            self.assertEqual(a.columns, ((1,),) * d)
            self.assertEqual(b.columns, ((1, -1, 2),) + ((-2, 1),) * (d - 1))
            for instance in (a, b):
                self.assertEqual(Counter(instance.leaves), {4: 22*d*d, 6: 10*d*d})
                pairs = instance.switches
                self.assertEqual(len(pairs), 2*d*d)
                self.assertEqual(len({i for pair in pairs for i in pair}), 4*d*d)
                self.assertTrue(all(0 <= i < 16*d*d <= j < 32*d*d and i % 2 == j % 2 == 0
                                    for i, j in pairs))
                active = tuple(k for k, (i, j) in enumerate(pairs)
                               if instance.leaves[i] != instance.leaves[j])
                self.assertEqual(active, instance.active)
                self.assertEqual(len(active), sum(map(len, instance.columns)))

    def test_exhaustive_switches(self):
        for clauses in (((1,),), ((1,), (-1,)), ((1, -1), (2,)),
                        ((1, 2, -1), (-2, -1, 1)), ((1, 2, -3), (-1,), (3,))):
            for p in (3, 24):
                instance = construct(clauses, p)
                # Exhaust all bits for d=2, including swaps of identical leaves.
                masks = (range(1 << len(instance.switches)) if instance.d == 2
                         else _active_masks(instance))
                outputs = set()
                n = len(instance.leaves)
                low = 1 << (p - 1)
                for mask in masks:
                    root = _root(instance.permuted(mask), p)
                    expected = n * (low + _consistent_cover(instance.columns, mask))
                    self.assertEqual(root, expected, (clauses, p, mask))
                    outputs.add(root)
                self.assertIn(n * low, outputs)
                variables = max(abs(x) for c in clauses for x in c)
                self.assertEqual(n * (low + 1) in outputs,
                                 _assignment_count(clauses, variables, 1) > 0)

    def test_centered(self):
        for d in (2, 4, 8):
            for p in (3, 24):
                for e in (0, 2):
                    case = centered(construct(((1,), (2,)), d=d, p=p), e)
                    expected = len(case.leaves)*((1 << (p-1))+1)
                    self.assertEqual(sum(case.leaves), expected+e)
                    self.assertEqual(_root(case.leaves, p), expected+len(case.leaves))
                    self.assertEqual(_root(case.permuted(1), p), expected)
        with self.assertRaises(ValueError):
            centered(construct(((1,),)), 1)

    def test_counting_identity(self):
        # Exhaust all potentially accepting active-bit selections. The
        # unit and dense clauses have a single possible consistent cover.
        source = ((1, 2, 3),)
        case = one_in_three(source, variables=3)
        self.assertEqual(case.d, 32)
        core = [i for i in case.active if i % case.d < 7]
        forced = sum(1 << i for i in case.active if i % case.d >= 7
                     and (i//case.d) % 2 == 0)
        self.assertEqual(forced.bit_count(), 17*7)
        # Limit the first six bits by enumerating the eight sign choices.
        # The four original columns need one selection per positive
        # clause and a nonempty subset of each true negative pair.
        count = 0
        for signs in product((False, True), repeat=3):
            mandatory = forced
            optional = []
            for i in core:
                row, col = divmod(i, case.d)
                if signs[row//2] == bool(row%2):
                    mandatory |= 1 << i
                elif col >= 3:
                    optional.append(i)
            for choices in product((0, 1), repeat=len(optional)):
                mask = mandatory + sum(bit << i for i, bit in zip(optional, choices))
                if _consistent_cover(case.columns, mask):
                    count += 1
                    self.assertEqual(_root(case.permuted(mask), 3), 5*len(case.leaves))
        self.assertEqual(count, 3*3)
        with self.assertRaises(ValueError):
            one_in_three(((1, 1, 2),), variables=2)

    def test_validation(self):
        for clauses in ((), ((),), ((1, 1),), ((0,),), ((True,),)):
            with self.assertRaises(ValueError):
                construct(clauses)
        for options in (dict(p=2), dict(d=3), dict(d=1), dict(variables=1),
                        dict(variables=True)):
            with self.assertRaises(ValueError):
                construct(((2,),), **options)
        instance = construct(((1,),))
        for mask in (-1, 1 << len(instance.switches), 1.0):
            with self.assertRaises(ValueError):
                instance.permuted(mask)


if __name__ == "__main__":
    unittest.main()
