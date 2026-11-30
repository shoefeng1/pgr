#!/usr/bin/env python
"""Plot episode-return curves for each relevance_type run on a given env.

Reads progress.txt written by online_cond.py's EpochLogger (see --log_dir in
the README's "Comparing relevance functions" section) and plots
AverageTestEpRet/AverageEpRet (with Min/Max bands) vs Epoch, one line per
relevance function. Runs that haven't produced a progress.txt yet are skipped
with a message rather than erroring, so this can be re-run as each experiment
finishes.

Usage:
    python scripts/plot_relevance_comparison.py --env finger-turn_hard-v0
    python scripts/plot_relevance_comparison.py --env finger-turn_hard-v0 --log_dirs curiosity return
"""
import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt

DATA_ROOT = Path(__file__).resolve().parent.parent / "synther" / "REDQ" / "data"


def load_progress(env: str, log_dir: str):
    path = DATA_ROOT / env / f"{env}_s{log_dir}" / "progress.txt"
    if not path.exists():
        return None
    with open(path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        rows = list(reader)
    return {key: [float(row[key]) for row in rows] for key in reader.fieldnames}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--env", default="finger-turn_hard-v0")
    parser.add_argument("--log_dirs", nargs="*", default=["curiosity", "return", "td_error"])
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    fig, (ax_test, ax_train) = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True)
    found_any = False
    for log_dir in args.log_dirs:
        data = load_progress(args.env, log_dir)
        if data is None:
            print(f"Skipping {log_dir!r}: no progress.txt yet at "
                  f"{DATA_ROOT / args.env / f'{args.env}_s{log_dir}'}")
            continue
        found_any = True
        epochs = data["Epoch"]
        line, = ax_test.plot(epochs, data["AverageTestEpRet"], label=log_dir)
        ax_test.fill_between(epochs, data["MinTestEpRet"], data["MaxTestEpRet"],
                              alpha=0.15, color=line.get_color())
        line, = ax_train.plot(epochs, data["AverageEpRet"], label=log_dir)
        ax_train.fill_between(epochs, data["MinEpRet"], data["MaxEpRet"],
                               alpha=0.15, color=line.get_color())

    if not found_any:
        raise SystemExit(f"No progress.txt found for any of {args.log_dirs} on env {args.env!r}.")

    ax_test.set_title("Deterministic policy (Test)")
    ax_train.set_title("Training (with exploration noise)")
    for ax in (ax_test, ax_train):
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Episode return")
        ax.legend()
    fig.suptitle(f"Relevance function comparison -- {args.env}")
    fig.tight_layout()

    out = Path(args.out) if args.out else Path(f"plots/{args.env}_relevance_comparison.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
