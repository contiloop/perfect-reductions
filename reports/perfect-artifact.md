# Reproducing the perfect-tree results

[Manuscript](perfect-reductions.pdf) · [LaTeX](perfect-reductions.tex) · [Korean guide](perfect-reductions.md)

## Standalone checks

Run the commands from the repository root. The core checks use only the Python standard library. We ran them with CPython 3.14.0, assertions enabled, binary64 arithmetic and nearest-even conversion to binary32. The PyTorch checks below are optional.

```sh
python3 -B -S -m research.precision.balanced
python3 -B -S -m unittest -v \
  tests.test_balanced tests.test_perfect_certificates \
  tests.test_perfect_enclosure tests.test_perfect_guard \
  tests.test_perfect_histogram tests.test_perfect_partition \
  tests.test_switches tests.test_three_values \
  tests.test_perfect_cutoff tests.test_perfect_boundaries tests.test_height_bounds
```

The first command prints the six rows of Lemma 6, then the two 18-anchor witnesses. The second runs 47 tests. The appendix gives a standalone alternative to the first command that uses residue enumeration. All checks use local inputs constructed by the code.

| Claim | Construction | Cross-check |
|---|---|---|
| Two-binade thresholds and parity bound | [balanced.py](../research/precision/balanced.py) | [Local transitions and both signs](../tests/test_balanced.py), [direct rational evaluation of Appendix A](../tests/test_perfect_certificates.py) |
| Two adjacent roots and the counting identity | [perfect_guard.py](../research/precision/perfect_guard.py) | [All 70 quartet allocations with the other 120 positions fixed, two exact offsets, moving special leaves, varying scales](../tests/test_perfect_guard.py) |
| Binary32 distribution | [perfect_partition.py](../research/precision/perfect_partition.py) | [All distinct value strings by multiplicity recursion at both offsets](../tests/test_perfect_partition.py) |
| Small-value truncation and labeled counts | [perfect_histogram.py](../research/precision/perfect_histogram.py) | [Direct permutations and independent unlabeled recursion](../tests/test_perfect_histogram.py) |
| Sharp height cutoff and tail removal | [perfect_cutoff.py](../research/precision/perfect_cutoff.py) | [12,288 ordered four-leaf cases, the tower, and sparse exponents](../tests/test_perfect_cutoff.py) |
| Support, sharp minimum and probability | [height_bounds.py](../research/precision/height_bounds.py) | [Small pair profiles, binary64 witnesses, consecutive roots and the exact minimum criterion](../tests/test_height_bounds.py) |
| Integer holes in convex projections and one-bit model | [one_bit.py](../research/precision/one_bit.py) | [Full distributions at 2, 16, 24, 53 bits and small one-bit instances](../tests/test_perfect_boundaries.py) |
| Three-value capacity | [three_values.py](../research/precision/three_values.py) | [Every histogram through height six, with binary64 additions](../tests/test_three_values.py) |
| Matching and fixed-precision counting | [switches.py](../research/precision/switches.py) | [Boolean, integer and binary32 checks](../tests/test_switches.py), [conditional extrema and the operation bound versus mask enumeration](../tests/test_perfect_certificates.py) |
| Szász et al., Appendix F | [NeurIPS 2026](https://neurips.cc/virtual/2026/poster/149794) | [120 labeled evaluations, 24 perfect layouts and directed rounding of interval endpoints](../tests/test_perfect_enclosure.py) |

The labeled counting reduction is a proof about all positions. The 128-leaf test inspects fixed quartets, explicitly moved leaves and selected permutations. It does not enumerate 128! permutations. The 64-leaf example is a separate, smaller construction. Equal values may be distinguished by labels or by string positions in the two recurrences. Normalizing by the relevant total yields the same probabilities.

## How often do random layouts disagree?

For the 64-leaf example, the program below counts labeled permutations. Section 7 also counts distinct strings of values. Label permutations within equal values cancel in the ratio.

```python
from fractions import Fraction
from math import factorial
from research.precision.perfect_histogram import counts
from research.precision.perfect_partition import construct

x = construct((1, 2, 3), p=24, e=0).leaves
histogram = counts(x, 24)
assert sorted(histogram) == [343597449216, 343597481984]
assert sum(histogram.values()) == factorial(len(x))
q = Fraction(histogram[max(histogram)], factorial(len(x)))
print(q, 1 - float(1-q)**1000 - float(q)**1000)
```

The probability of observing two different roots in 1,000 independent samples is about 0.032598. [The threshold test](../tests/test_perfect_histogram.py) compares integer powers at both sides of the 50% and 95% thresholds. The first sample sizes above them are 20,915 and 90,393. These figures apply to the explicit tree.

## A binary64 witness

```python
from research.precision.perfect_guard import construct

a = construct((6, 6, 6, 7, 8, 9), 21, e=1, p=53)
def reduce64(values):
    xs = list(map(float, values))
    assert xs == list(values)
    while len(xs) > 1:
        xs = [x+y for x, y in zip(xs[::2], xs[1::2])]
    return int(xs[0])

lo = a.low_witness()
hi = a.witness(((0, 1, 5), (2, 3, 4)))
assert sorted(lo) == sorted(hi)
assert sum(lo) == a.low+1
assert reduce64(lo) == a.low
assert reduce64(hi) == a.high
assert a.high-a.low == 2**44
```

## Two 256-leaf examples

```python
from math import factorial
from fractions import Fraction
from research.precision.height_bounds import extremal_leaves, lower_count

for mode in ("powers", "optimal"):
    leaves = extremal_leaves(8, 53, mode)
    y = 1 << 424
    probability = Fraction(lower_count(leaves, 53, y), factorial(256))
    print(mode, float(probability))
```

Divide the integers by 2**424 to obtain the normal binary64 examples with target one. The exact count is calculated with integers before conversion. The probabilities are about 6.17617e-113 and 4.77824e-304 respectively. The optimized count is minimal only among positive inputs attaining the lower factor. The one-bit tests enumerate small split vectors and check feasibility. They do not implement the general mixed-integer algorithm used for the asymptotic bound.

## Optional native tensor arithmetic

The separate [CPU check](../tests/perfect_native.py) requires PyTorch 2.12.1. It specifies each level as an elementwise addition of adjacent pairs, checks every intermediate against integer arithmetic, and prints the number of additions and a histogram of roots for each batch.

```sh
python3 -B -m tests.perfect_native
```

For each of binary32 and binary64, and for each exact offset 0 and 2, the two 256-leaf matching examples return ordinary and exceptional counts (192, 64) and (256, 0). The 64-leaf binary32 example returns (6, 2) on its eight specified layouts. The 128-leaf binary64 example returns (1, 1) on its two witnesses. The latter two tests use offsets 0 and 1. No hidden reduction tree, CUDA timing or model workload is inferred.

## CUDA and distributed checks

See [measurements](perfect-gpu.md), the [initial DDP protocol](perfect-ddp-protocol.md) and the [five-run launcher inputs](../tests/perfect_ddp_repeats.py). The direct checks require two CUDA devices on one host, Linux, Python 3.12.3, PyTorch 2.12.1+cu126 and NumPy 2.4.6. Use a fresh directory for each execution. The six controlled batches also run under MPS with its fallback disabled. This is separate from the standard-library tests.

```sh
export OMP_NUM_THREADS=2
mkdir data
for name in train-images-idx3-ubyte.gz train-labels-idx1-ubyte.gz t10k-images-idx3-ubyte.gz t10k-labels-idx1-ubyte.gz
do
    curl -fsSL "https://ossci-datasets.s3.amazonaws.com/mnist/$name" -o "data/$name"
done
python3 -B -m tests.perfect_gpu --device cuda
python3 -B -m tests.perfect_cuda --output new/layout-01
torchrun --standalone --nproc-per-node=2 -m tests.perfect_ddp --data data --output new/ddp-01
for j in 2 3 4 5
do
    torchrun --standalone --nproc-per-node=2 -m tests.perfect_ddp_repeats "$j" data new
done
```

MNIST filenames and digests follow [the torchvision dataset implementation](https://github.com/pytorch/vision/blob/main/torchvision/datasets/mnist.py). The additional runs use the first protocol with all seeds increased by 10, 20, 30 and 40. The wrapper sets these seeds before calling the same training program. The repository includes the launchers and aggregate results. It excludes the raw device logs, datasets and tensor archives.

### Rechecking without a GPU

Use the outputs produced above. A fresh clone has no measurements under `new/`. For a separate CPU environment, install the pinned dependencies with `python3 -m pip install -r requirements.txt`. The offline checks ran with Python 3.14.0, NumPy 2.4.2 and PyTorch 2.12.1 on arm64. NumPy 1.26.4 produced a different permutation stream during replay.

```sh
for j in 01 02 03 04 05
do
    python3 -B -m tests.verify_perfect_run new/layout-01 "new/ddp-$j"
done
```

The [offline verifier](../tests/verify_perfect_run.py) reconstructs the shuffled inputs, checks their digest and the explicit tree outputs, and tabulates both results row by row. It checks the training archives against their checksums, recomputes the metrics and evaluates the post hoc logit margin in Appendix C. Each stored binary32 logit is an integer multiple of $2^{-149}$. The verifier uses those integer coefficients for all margin comparisons. The replay checks the recorded outputs without running the device kernels.

## Typesetting

The source includes all figures and references. TeX Live 2025 with Libertine, newtxmath and TikZ was used. Run the following commands from the repository root.

```sh
out=$(mktemp -d)
for pass in 1 2 3
do
    pdflatex -interaction=nonstopmode -halt-on-error -output-directory="$out" reports/perfect-reductions.tex
done
```

The PDF is written under the temporary directory. Timestamps and fonts may affect its byte hash.
