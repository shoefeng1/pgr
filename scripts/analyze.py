"""Final-analysis figures and tables: success rate with IQM and 95% bootstrap CIs over seeds.

Usage (from the repo root):
    python scripts/analyze.py --data_root modal_out/sweep/data synther/REDQ/data --tag v2 --out figures/sweep

Reads   <data_root>/<env>/<env>_s<tag>__<method>__s<seed>/progress.txt  (several roots are merged; a run found
        twice keeps the longer copy)
Writes  <out>/summary.csv, summary.md     per (env, method): seeds, final success, AUC, steps to 50% success
        <out>/curves_<group>.png/.pdf      success-rate curves, one panel per env (groups: e1e2, e3, step4, all)
        <out>/gain_heatmap.png/.pdf        AUC gain over SAC-UTD10, difficulty x sparsity, one panel per method

Metrics (test episodes start from the maze's fixed start cell; see redq_sac.eval_fixed_start):
  success        TestSuccess: fraction of test episodes that reached the goal (within 0.45).
  final success  mean success over the last 5 evaluations of a run.
  AUC            mean success over all evaluations (area under the success curve, normalized to [0, 1]).
  steps to 50%   first env step where the 3-eval running mean of success reaches 0.5 (runs that never do: NaN).
Aggregates over seeds are IQM (interquartile mean, as in rliable) with 95% percentile-bootstrap CIs
over seeds (one task per cell, so the stratified bootstrap reduces to resampling seeds).
"""
import argparse
import csv
import glob
import os
import re
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Fixed method -> style. Colors follow the method (never its rank), in the validated default palette's slot
# order; the weakest baseline is a neutral dashed gray. Plot order = this order.
METHODS = {
    "sac_utd10":     dict(label="SAC (UTD 10, real only)", color="#257de0", ls="-"),
    "pgr_curiosity": dict(label="PGR (curiosity)",         color="#f47230", ls="-"),
    "synther":       dict(label="SynthER (unguided)",      color="#00b894", ls="-"),
    "pgr_reward":    dict(label="PGR (reward)",            color="#f2a600", ls="-"),
    "pgr_td":        dict(label="PGR (TD error)",          color="#ee7fac", ls="-"),
    "per_utd10":     dict(label="PER (UTD 10, real only)", color="#008a17", ls="-"),
    "pgr_filter":    dict(label="PGR + ensemble filter",   color="#6a4ce2", ls="-"),
    "pgr_penalized": dict(label="PGR (curiosity − λ·disagreement)", color="#ec4647", ls="-"),
    "sac_utd1":      dict(label="SAC (UTD 1)",             color="#8a8983", ls="--"),
    "pgr_valid":     dict(label="PGR + validity filter",   color="#8f5a00", ls="-"),
    "pgr_pathfront": dict(label="PGR (path + frontier)",   color="#00a3c4", ls="-"),
    "pgr_long":      dict(label="PGR (5× diffusion training)", color="#b0407e", ls="-"),
    "pgr_rtg":       dict(label="PGR (return-to-go)",      color="#5c5b57", ls=":"),
}
# group -> (methods, envs or None for all)
GROUPS = {
    "e1e2": (["sac_utd1", "sac_utd10", "per_utd10", "synther", "pgr_curiosity", "pgr_td", "pgr_reward"],
             ["pointmaze-medium-rs"]),
    "e3": (["sac_utd10", "synther", "pgr_curiosity", "pgr_td", "pgr_reward"], None),
    "step4": (["sac_utd10", "pgr_curiosity", "pgr_filter", "pgr_penalized"], ["pointmaze-medium-rs"]),
    "w5_medium": (["sac_utd10", "pgr_curiosity", "pgr_valid", "pgr_pathfront", "pgr_long"], ["pointmaze-medium-rs"]),
    "w5_large": (["sac_utd10", "pgr_curiosity", "synther", "pgr_pathfront", "pgr_valid", "pgr_long"],
                 ["pointmaze-large-rs", "pointmaze-large-dense-rs"]),
    "all": (list(METHODS), None),
}
SMOOTH = 3   # curves show a running mean over this many evaluations (tables use the raw values)
SIZES = ["umaze", "medium", "large"]
TEXT, MUTED, GRID = "#3b3b38", "#6f6e69", "#e4e3de"
REPS = 2000
RNG = np.random.default_rng(0)


def iqm(x, axis=0):
    """Interquartile mean along `axis`: the mean of the middle 50% (scipy.stats.trim_mean(x, 0.25))."""
    from scipy.stats import trim_mean
    return trim_mean(x, 0.25, axis=axis)


def boot_ci(X, reps=REPS):
    """X: [seeds, ...]. Point IQM over seeds and a 95% percentile-bootstrap CI (resampling seeds)."""
    point = iqm(X, 0)
    idx = RNG.integers(0, len(X), size=(reps, len(X)))
    boots = np.stack([iqm(X[i], 0) for i in idx])
    return point, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0)


def env_parts(env):
    m = re.match(r"^pointmaze-(?P<size>[a-z]+)(?P<dense>-dense)?(?P<rs>-rs)?$", env)
    return (m["size"], "dense" if m["dense"] else "sparse") if m else (env, "")


def env_order(env):
    size, rew = env_parts(env)
    return (SIZES.index(size) if size in SIZES else 9, rew, env)


def load_runs(roots, tag):
    """-> {env: {method: {seed: dict(steps, success, ret)}}}"""
    pat = re.compile(rf"^(?P<env>.+)_s{re.escape(tag)}__(?P<method>.+)__s(?P<seed>\d+)$")
    runs = defaultdict(lambda: defaultdict(dict))
    for root in roots:
        for path in sorted(glob.glob(os.path.join(root, "*", "*", "progress.txt"))):
            m = pat.match(os.path.basename(os.path.dirname(path)))
            if not m:
                continue
            try:
                d = np.atleast_1d(np.genfromtxt(path, delimiter="\t", names=True))
            except Exception as e:  # empty / half-written
                print(f"skip {path}: {e}")
                continue
            if d.size == 0 or "TestSuccess" not in d.dtype.names:
                continue
            run = dict(steps=d["TotalEnvInteracts"] + 1, success=d["TestSuccess"], ret=d["AverageTestEpRet"],
                       hours=float(d["Time"][-1]) / 3600)
            seed = int(m["seed"])
            old = runs[m["env"]][m["method"]].get(seed)
            if old is None or len(run["steps"]) > len(old["steps"]):
                runs[m["env"]][m["method"]][seed] = run
    return runs


def drop_partial(runs):
    """Keep only runs that reached the full length for their env (the longest run of that env)."""
    out = defaultdict(lambda: defaultdict(dict))
    dropped = 0
    for env, by_m in runs.items():
        full = max(len(r["steps"]) for m in by_m.values() for r in m.values())
        for method, seeds in by_m.items():
            for seed, r in seeds.items():
                if len(r["steps"]) >= full:
                    out[env][method][seed] = r
                else:
                    dropped += 1
    print(f"(dropped {dropped} in-progress runs; pass --include_partial to keep them)")
    return out


def aligned(seed_runs, n=None):
    """(steps, success matrix [seeds, evals]) truncated to the shortest run."""
    runs = list(seed_runs.values())
    n = n or min(len(r["steps"]) for r in runs)
    return runs[0]["steps"][:n], np.stack([r["success"][:n] for r in runs])


def iqm_ci(x):
    """IQM and 95% CI over seeds for a 1-D array (one value per seed)."""
    if len(x) < 2:
        return float(np.mean(x)), np.nan, np.nan
    p, lo, hi = boot_ci(np.asarray(x, dtype=float))
    return float(p), float(lo), float(hi)


def steps_to(steps, succ, level=0.5, k=3):
    sm = np.convolve(succ, np.ones(k) / k, mode="valid") if len(succ) >= k else succ
    hit = np.nonzero(sm >= level)[0]
    return float(steps[hit[0] + (k - 1 if len(succ) >= k else 0)]) if len(hit) else np.nan


def summarize(runs):
    rows = []
    for env in sorted(runs, key=env_order):
        for method in [m for m in METHODS if m in runs[env]]:
            steps, S = aligned(runs[env][method])
            final, auc = S[:, -5:].mean(1), S.mean(1)
            t50 = np.array([steps_to(steps, s) for s in S])
            f, flo, fhi = iqm_ci(final)
            a, alo, ahi = iqm_ci(auc)
            rows.append(dict(env=env, size=env_parts(env)[0], reward=env_parts(env)[1], method=method,
                             n_seeds=len(S), env_steps=int(steps[-1]),
                             final_success_iqm=f, final_lo=flo, final_hi=fhi,
                             auc_iqm=a, auc_lo=alo, auc_hi=ahi,
                             frac_seeds_reach_50=float(np.mean(~np.isnan(t50))),
                             steps_to_50_median=float(np.nanmedian(t50)) if (~np.isnan(t50)).any() else np.nan,
                             hours_per_run=float(np.mean([r["hours"] for r in runs[env][method].values()])),
                             auc_per_seed=auc))
    return rows


def style_axis(ax):
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def smooth(S, k=SMOOTH):
    """Trailing running mean over the last k evaluations, per seed (row)."""
    if k <= 1 or S.shape[1] < k:
        return S
    c = np.cumsum(np.pad(S, ((0, 0), (1, 0))), axis=1)
    out = S.copy()
    out[:, k - 1:] = (c[:, k:] - c[:, :-k]) / k
    for j in range(k - 1):
        out[:, j] = c[:, j + 1] / (j + 1)
    return out


def plot_curves(runs, methods, out, name, envs=None):
    envs = [e for e in sorted(runs, key=env_order)
            if (envs is None or e in envs) and any(m in runs[e] for m in methods)]
    if not envs:
        return
    ncol = min(3, len(envs))
    nrow = int(np.ceil(len(envs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(max(4.3 * ncol, 7.5), 3.2 * nrow + (0.8 if ncol == 1 else 0)), squeeze=False)
    for ax in axes.flat[len(envs):]:
        ax.set_visible(False)
    for ax, env in zip(axes.flat, envs):
        for method in [m for m in methods if m in runs[env]]:
            st = METHODS[method]
            steps, S = aligned(runs[env][method])
            S = smooth(S)
            if len(S) >= 2:
                mid, lo, hi = boot_ci(S, reps=500)
                ax.fill_between(steps / 1000, lo, hi, color=st["color"], alpha=0.15, lw=0)
            else:
                mid = S[0]
            ax.plot(steps / 1000, mid, color=st["color"], ls=st["ls"], lw=2, label=f'{st["label"]}')
        ax.set_title(env, color=TEXT, fontsize=11)
        ax.set_ylim(-0.03, 1.03)
        ax.set_xlabel("environment steps (thousands)", color=MUTED, fontsize=9)
        style_axis(ax)
    for ax in axes[:, 0]:
        ax.set_ylabel(f"success rate (IQM, 95% CI;\n{SMOOTH}-eval running mean)", color=MUTED, fontsize=9)
    seen = {}
    for ax in axes.flat:
        for h, l in zip(*ax.get_legend_handles_labels()):
            seen.setdefault(l, h)
    ncol_leg = min(4, len(seen))
    n_leg_rows = int(np.ceil(len(seen) / ncol_leg))
    top = 1 - (0.05 + 0.035 * n_leg_rows) / nrow          # leave room for the legend above the panels
    fig.tight_layout(rect=(0, 0, 1, top))
    fig.legend(seen.values(), seen.keys(), loc="upper center", ncol=ncol_leg, frameon=False,
               fontsize=9, bbox_to_anchor=(0.5, 1.0), labelcolor=TEXT)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"curves_{name}.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_gain_heatmap(rows, out, baseline="sac_utd10"):
    """AUC(method) - AUC(baseline), IQM over seeds; rows = maze size, cols = reward type."""
    by = {(r["env"], r["method"]): r for r in rows}
    envs = sorted({r["env"] for r in rows}, key=env_order)
    rewards = ["sparse", "dense"]
    methods = [m for m in METHODS if m not in (baseline, "sac_utd1")
               and sum((e, m) in by and (e, baseline) in by for e in envs) >= 2]
    if not methods:
        return
    cmap = LinearSegmentedColormap.from_list("div", ["#ec4647", "#efefef", "#257de0"])
    fig, axes = plt.subplots(1, len(methods), figsize=(2.6 * len(methods) + 0.8, 3.0), squeeze=False)
    for ax, method in zip(axes[0], methods):
        G = np.full((len(SIZES), len(rewards)), np.nan)
        for env in envs:
            size, rew = env_parts(env)
            if (env, method) in by and (env, baseline) in by and size in SIZES:
                G[SIZES.index(size), rewards.index(rew)] = by[(env, method)]["auc_iqm"] - by[(env, baseline)]["auc_iqm"]
        im = ax.imshow(G, cmap=cmap, vmin=-0.5, vmax=0.5)
        for i in range(G.shape[0]):
            for j in range(G.shape[1]):
                txt = "–" if np.isnan(G[i, j]) else f"{G[i, j]:+.2f}"
                ax.text(j, i, txt, ha="center", va="center", color=TEXT, fontsize=10)
        for k in range(1, len(rewards)):                    # 2px surface gaps between cells
            ax.axvline(k - 0.5, color="white", lw=2)
        for k in range(1, len(SIZES)):
            ax.axhline(k - 0.5, color="white", lw=2)
        ax.set_xticks(range(len(rewards)), rewards)
        ax.set_yticks(range(len(SIZES)), SIZES if ax is axes[0][0] else [""] * len(SIZES))
        ax.set_title(METHODS[method]["label"], color=TEXT, fontsize=10)
        ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
    fig.subplots_adjust(wspace=0.08)
    cb = fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8)
    cb.set_label(f"AUC gain over {METHODS[baseline]['label']}", color=MUTED, fontsize=9)
    cb.outline.set_visible(False)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"gain_heatmap.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def write_tables(rows, out):
    keys = [k for k in rows[0] if k != "auc_per_seed"]
    with open(os.path.join(out, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def ci(v, lo, hi):
        return f"{v:.2f}" + ("" if np.isnan(lo) else f" [{lo:.2f}, {hi:.2f}]")

    def fmt(v, spec):
        return "–" if np.isnan(v) else format(v, spec)

    lines = ["| Env | Method | Seeds | Env steps | Final success (IQM [95% CI]) | AUC (IQM [95% CI]) | "
             "Seeds reaching 50% | Median steps to 50% | Hours/run |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f'| {r["env"]} | {METHODS[r["method"]]["label"]} | {r["n_seeds"]} | {r["env_steps"]:,} | '
                     f'{ci(r["final_success_iqm"], r["final_lo"], r["final_hi"])} | '
                     f'{ci(r["auc_iqm"], r["auc_lo"], r["auc_hi"])} | {r["frac_seeds_reach_50"]:.0%} | '
                     f'{fmt(r["steps_to_50_median"], ",.0f")} | {r["hours_per_run"]:.2f} |')
    with open(os.path.join(out, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", nargs="+", default=["modal_out/sweep/data", "synther/REDQ/data"])
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--out", default="figures/sweep")
    ap.add_argument("--include_partial", action="store_true",
                    help="also use runs that have not reached the full length (curves are truncated to the shortest)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    runs = load_runs(args.data_root, args.tag)
    if not runs:
        raise SystemExit(f"No runs with tag {args.tag!r} (and a TestSuccess column) under {args.data_root}")
    if not args.include_partial:
        runs = drop_partial(runs)
    rows = summarize(runs)
    write_tables(rows, args.out)
    for name, (methods, envs) in GROUPS.items():
        plot_curves(runs, methods, args.out, name, envs)
    plot_gain_heatmap(rows, args.out)
    hours = sum(r["hours"] for e in runs.values() for m in e.values() for r in m.values())
    n = sum(len(m) for e in runs.values() for m in e.values())
    with open(os.path.join(args.out, "compute.txt"), "w") as f:
        f.write(f"{n} runs, {hours:.1f} run-hours total (from the logger's Time column)\n")
    print(f"\n{n} runs, {hours:.1f} run-hours. Figures in {args.out}/")


if __name__ == "__main__":
    main()
