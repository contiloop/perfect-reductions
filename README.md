# When is a balanced floating-point sum reproducible?

[Read the paper](reports/perfect-reductions.pdf) · [LaTeX source](reports/perfect-reductions.tex) · [Reproduce the results](reports/perfect-artifact.md) · [한국어 해설](reports/perfect-reductions.md)

A perfect binary tree adds adjacent pairs, then pairs the results until one number remains. Every addition rounds to nearest with ties to even. If we keep the tree fixed and move its inputs, how many answers can we get? How long might it take to see a second one?

## Four numbers, two answers

At four bits of significand precision, the same four labeled inputs give two sums. The two copies of 1 carry distinct labels.

| Pairs at the first level | Rounded pair sums | Final sum | Layouts out of 24 |
|---|---|---:|---:|
| (16, 1) and (1, 4) | 16 and 5 | 20 | 16 |
| (16, 4) and (1, 1) | 20 and 2 | 22 | 8 |

For (16, 1, 1, 1), every layout gives 18. The exact total is 19 and rounds to 20. Reproducibility alone can leave a rounding error undetected.

```sh
python3 -B -S - <<'PY'
from research.precision.perfect_histogram import counts

assert counts((16, 1, 1, 4), 4) == {20: 16, 22: 8}
assert counts((16, 1, 1, 1), 4) == {18: 24}
PY
```

## Results and scope

| Question | Result | Paper |
|---|---|---|
| Does every permutation give the same sum? | Strongly coNP-complete when the precision can grow with the input size, even for positive integers. | Sections 2–3 |
| How many layouts give a specified sum? | #P-complete under two nonadaptive queries. Every labeled count is divisible by $2^{n-1}$. | Section 4 |
| How many sums can occur? | At most $2\log_2 n$ for $n\ge2$ positive inputs and $p\ge2$ bits. The maximum has order $\log n$. | Section 5 |
| What if precision is fixed? | Free permutations admit a quasipolynomial algorithm with unrestricted exponents. Polynomial time remains open. A prescribed matching of independent swaps can already give coNP-completeness at three bits. | Sections 5–6 |

The mathematical model allows sufficient exponent range. The fixed-precision hardness result for matched swaps depends on which exchanges are permitted. It does not settle the case of arbitrary permutations at fixed precision.

## Why a thousand trials can miss a second answer

In the [64-input binary32 example](reports/perfect-artifact.md#how-often-do-random-layouts-disagree), 1,000 independent uniform permutations reveal both answers with probability **3.26%**. The probability first exceeds 50% at 20,915 trials. Those numbers follow from counting layouts exactly.

In a [separate CUDA comparison](reports/perfect-gpu.md), the explicit tree and the native PyTorch reduction disagreed on 15 of 262,144 rows. The two sets of exceptional rows were disjoint. The exact distribution applies to the explicit tree. The native kernel's internal tree is unknown.

## Run the checks

Use CPython 3.14 with assertions enabled. The 47 core tests use the standard library and need no downloads.

```sh
python3 -B -S -m unittest discover -s tests -v
python3 -B -S -m research.precision.balanced
```

The [reproduction guide](reports/perfect-artifact.md) maps the claims to tests, gives two binary64 examples and explains how to build the PDF. It also covers optional PyTorch checks, fresh CUDA runs and the two-GPU MNIST experiment in Appendix C. The repository contains the experiment code and aggregate results. Raw training tensors, device logs and MNIST files are excluded.
