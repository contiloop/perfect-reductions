"""Run one of the four fixed, additional two-rank seeds through torchrun."""
from pathlib import Path
import sys

from tests import perfect_ddp


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in ("2", "3", "4", "5"):
        raise SystemExit("expected REPLICATE_NUMBER DATA_DIR NEW_RESULTS_PARENT")
    j = int(sys.argv[1])-1
    data, parent = map(Path, sys.argv[2:])
    seeds = perfect_ddp.SEEDS
    seeds.update(init=seeds["init"]+10*j, permutation=seeds["permutation"]+10*j,
                 epochs=[s+10*j for s in seeds["epochs"]])
    sys.argv[1:] = ["--data", str(data), "--output", str(parent/f"ddp-{j+1:02}")]
    perfect_ddp.main()


if __name__ == "__main__":
    main()
