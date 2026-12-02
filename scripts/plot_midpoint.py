"""Learning curves + summary table for the mid-point runs.

Usage (from the repo root):
    python scripts/plot_midpoint.py                 # TAG=midpoint, all envs found
    python scripts/plot_midpoint.py --tag midpoint --out figures/midpoint
    python scripts/plot_midpoint.py --tag midpoint --methods sac_utd10,synther --envs pointmaze-medium-rs

Reads   synther/REDQ/data/<env>/<env>_s<tag>__<method>__s<seed>/progress.txt
Writes  <out>/curves.png, <out>/curves.pdf   one panel per env, mean ± standard error over seeds
        <out>/summary.csv, <out>/summary.md  per (env, method): seeds, final return, success onset,
                                             fraction of seeds that ever reached the goal, run hours
        <out>/compute.txt                    total wall-clock hours across all runs (Section 3)

Metric: AverageTestEpRet. With the sparse fixed-goal PointMaze (continuing task), the return is
the number of steps spent within 0.45 of the goal, so return > 0 means the deterministic
policy reached the goal.
"""
import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from method_styles import METHODS, ordered, style  # noqa: E402  (scripts/ is on sys.path when run as a script)
TEXT = "#3b3b38"
GRID = "#e4e3de"


def load_runs(data_root, tag):
    """-> {env: {method: [ (steps, returns, hours) per seed ]}}"""
    runs = defaultdict(lambda: defaultdict(list))
    pat = re.compile(rf"^(?P<env>.+)_s{re.escape(tag)}__(?P<method>.+)__s(?P<seed>\d+)$")
    for path in sorted(glob.glob(os.path.join(data_root, "*", "*", "progress.txt"))):
        m = pat.match(os.path.basename(os.path.dirname(path)))
        if not m:
            continue
        try:
            d = np.genfromtxt(path, delimiter="\t", names=True)
        except Exception as e:  # empty / half-written file
            print(f"skip {path}: {e}")
            continue
        if d.size == 0:
            continue
        d = np.atleast_1d(d)
        runs[m["env"]][m["method"]].append(dict(
            seed=int(m["seed"]),
            steps=d["TotalEnvInteracts"] + 1,
            ret=d["AverageTestEpRet"],
            hours=float(d["Time"][-1]) / 3600.0,
        ))
    return runs


def align(seeds):
    """Truncate seeds to the shortest run so the mean is over the same steps."""
    n = min(len(s["steps"]) for s in seeds)
    return seeds[0]["steps"][:n], np.stack([s["ret"][:n] for s in seeds])


def summarize(runs, last_k=3):
    rows = []
    for env in sorted(runs):
        for method in ordered(runs[env]):
            seeds = runs[env][method]
            steps, R = align(seeds)
            final = R[:, -last_k:].mean(axis=1)
            onset = []
            for s in seeds:
                hit = np.nonzero(s["ret"] > 0)[0]
                onset.append(s["steps"][hit[0]] if len(hit) else np.nan)
            onset = np.array(onset, dtype=float)
            rows.append(dict(
                env=env, method=method, n_seeds=len(seeds), env_steps=int(steps[-1]),
                final_return_mean=final.mean(),
                final_return_se=final.std(ddof=1) / np.sqrt(len(final)) if len(final) > 1 else np.nan,
                frac_seeds_reached_goal=np.mean(~np.isnan(onset)),
                first_success_step_median=np.nanmedian(onset) if (~np.isnan(onset)).any() else np.nan,
                hours_per_run=np.mean([s["hours"] for s in seeds]),
            ))
    return rows


def plot(runs, out):
    envs = sorted(runs)
    fig, axes = plt.subplots(1, len(envs), figsize=(max(5.5, 4.2 * len(envs)), 3.6), squeeze=False)
    for ax, env in zip(axes[0], envs):
        n_seeds = []
        for method in ordered(runs[env]):
            st = style(method)
            steps, R = align(runs[env][method])
            n_seeds.append(len(R))
            mean = R.mean(axis=0)
            se = R.std(axis=0, ddof=1) / np.sqrt(len(R)) if len(R) > 1 else np.zeros_like(mean)
            ax.plot(steps / 1000, mean, color=st["color"], ls=st["ls"], lw=2, label=st["label"])
            ax.fill_between(steps / 1000, mean - se, mean + se, color=st["color"], alpha=0.15, lw=0)
        n = f"{min(n_seeds)}" if min(n_seeds) == max(n_seeds) else f"{min(n_seeds)}-{max(n_seeds)}"
        ax.set_title(f"{env} (n={n} seeds)", color=TEXT, fontsize=11)
        ax.set_xlabel("environment steps (thousands)", color=TEXT)
        ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT, labelsize=9)
    axes[0][0].set_ylabel("test return (steps at goal)", color=TEXT)
    # Legend = every method in any panel, in the fixed order, placed above the panels so it
    # never covers the titles (bbox_inches="tight" keeps it in the saved figure).
    entries = {}
    for ax in axes[0]:
        for h, l in zip(*ax.get_legend_handles_labels()):
            entries.setdefault(l, h)
    labels = [style(m)["label"] for m in METHODS if style(m)["label"] in entries]
    labels += [l for l in entries if l not in labels]
    fig.tight_layout()
    fig.legend([entries[l] for l in labels], labels, loc="lower center", ncol=min(4, len(labels), 2 * len(envs)),
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.0))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"curves.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_tables(rows, out):
    keys = list(rows[0].keys())
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    def fmt(v, nd=1):
        return "–" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"

    lines = ["| Env | Method | Seeds | Env steps | Final return (± SE) | Seeds reaching goal | Median first-success step | Hours/run |",
             "|---|---|---|---|---|---|---|---|"]
    for r in rows:
        label = style(r["method"])["label"]
        lines.append(f'| {r["env"]} | {label} | {r["n_seeds"]} | {r["env_steps"]:,} | '
                     f'{fmt(r["final_return_mean"])} ± {fmt(r["final_return_se"])} | '
                     f'{r["frac_seeds_reached_goal"]:.0%} | {fmt(r["first_success_step_median"], 0)} | '
                     f'{fmt(r["hours_per_run"], 2)} |')
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="midpoint")
    ap.add_argument("--data_root", default="synther/REDQ/data")
    ap.add_argument("--out", default=None)
    ap.add_argument("--methods", default="", help="comma-separated subset of methods to plot (default: all)")
    ap.add_argument("--envs", default="", help="comma-separated subset of envs to plot (default: all)")
    args = ap.parse_args()
    out = args.out or os.path.join("figures", args.tag)
    os.makedirs(out, exist_ok=True)

    runs = load_runs(args.data_root, args.tag)
    keep_m = {m.strip() for m in args.methods.split(",") if m.strip()}
    keep_e = {e.strip() for e in args.envs.split(",") if e.strip()}
    runs = {e: {m: v for m, v in ms.items() if not keep_m or m in keep_m}
            for e, ms in runs.items() if not keep_e or e in keep_e}
    runs = {e: ms for e, ms in runs.items() if ms}
    if not runs:
        raise SystemExit(f"No runs with tag {args.tag!r} under {args.data_root}")
    plot(runs, out)
    rows = summarize(runs)
    write_tables(rows, out)
    total_h = sum(s["hours"] for env in runs.values() for seeds in env.values() for s in seeds)
    n = sum(len(seeds) for env in runs.values() for seeds in env.values())
    with open(os.path.join(out, "compute.txt"), "w") as f:
        f.write(f"{n} runs, {total_h:.1f} wall-clock hours total (from the logger's Time column)\n")
    print(f"\n{n} runs, {total_h:.1f} wall-clock hours total. Figures and tables in {out}/")


if __name__ == "__main__":
    main()
