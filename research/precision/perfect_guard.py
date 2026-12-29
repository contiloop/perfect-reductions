"""Reproducibility and counting on a perfect tree with unrestricted permutations.

Use integer physical units throughout. An anchor residue in the proof is
expressed in units of core.unit. The two possible results are low and high.
"""
from __future__ import annotations

from dataclasses import dataclass

from .balanced import Instance as Core, canonical, construct as endpoint


@dataclass(frozen=True)
class Instance:
    p: int
    unit: int
    leaves: tuple[int, ...]
    anchors: tuple[int, ...]
    slots: tuple[int, ...]
    low: int
    high: int
    core: Core

    def witness(self, triples):
        """Place a specified solution into the canonical quartet positions."""
        solved = self.core.witness(triples)
        leaves = list(self.leaves)
        shift = 2*len(solved)*self.unit
        for i in self.slots:
            leaves[i] = solved[i] - shift
        return tuple(leaves)

    def low_witness(self):
        """Place anchors in both halves of the full tree."""
        leaves = list(self.leaves)
        i, j = self.anchors[0], len(leaves)//2
        leaves[i], leaves[j] = leaves[j], leaves[i]
        return tuple(leaves)

    def calibrated(self):
        """The second counting query. Keep all scale parameters unchanged."""
        leaves = list(self.leaves)
        for i in self.slots:
            leaves[i] = self.unit//8 + 1
        return tuple(leaves)


def construct(items, target, e=0, *, p=None, extra_bits=0):
    """From 3-PARTITION, make a two-output instance of exact sum low+e.

    e=0 gives an exactly representable sum. e=1 gives positive optimal
    error in both cases. Increase extra_bits to widen the error gap.
    """
    if type(e) is not int or e not in (0, 1):
        raise ValueError("expected e=0 or 1")
    if type(extra_bits) is not int or extra_bits < 0:
        raise ValueError("expected nonnegative extra_bits")
    core = endpoint(items, target)
    unit, n = core.unit, len(core.leaves)
    plan = canonical(n.bit_length()-1)
    k = plan.k
    d = (64*n**3) << extra_bits
    minimum = (16*d*max(unit, n) - 1).bit_length()
    if p is None:
        p = minimum
    if type(p) is not int or p < minimum:
        raise ValueError("insufficient precision for the requested gap")
    h = 1 << p

    # Preserve residues modulo 2n. Spread the required correction over
    # all k anchors so omitting even one of them leaves a strict margin.
    cut = (1 << (core.p-1))*unit
    anchors = tuple(i for i, x in enumerate(core.leaves) if x >= cut)
    residues = [core.leaves[i]//unit % (2*n) for i in anchors]
    target_sum = d//2 - plan.score - k
    offsets = [r + 2*n*((target_sum-k*r)//(2*n*k)) for r in residues]
    count, rem = divmod(target_sum-sum(offsets), 2*n)
    if len(anchors) != k or rem or not 0 <= count < k:
        raise ArithmeticError("inconsistent root residue")
    leaves = [x-2*n*unit if x < cut else 0 for x in core.leaves]
    passive = min(x for x in leaves if x)
    leaves.extend([passive]*(n-2))
    small_sum = sum(leaves)
    for j, (i, c) in enumerate(zip(anchors, offsets)):
        leaves[i] = unit*(h-d+c+2*n*(j < count))

    guard = unit*(h*d//2)
    correction = unit*(d//2+plan.score+k) - small_sum + e
    leaves.extend((guard, correction))
    low = guard + unit*(k*(h-d)+d)
    return Instance(p, unit, tuple(leaves), anchors, core.slots,
                    low, low+unit*d, core)
