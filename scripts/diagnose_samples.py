"""Generation-quality diagnostics on the diffusion dumps (samples_t*.npz).

Usage (from the repo root):
    python scripts/diagnose_samples.py                       # TAG=midpoint
    python scripts/diagnose_samples.py --tag midpoint --out figures/midpoint

Reads   results/<tag>/<env>/<method>__s<seed>/samples_t<step>.npz   (written when redq_sac.dump_samples = True)
Writes  <out>/diagnostics.csv, <out>/diagnostics.md   one row per (env, method, seed, retrain step)
        <out>/diagnostics_over_time.png                wall-penetration and false-reward rates vs. retrain step
        <out>/coverage_<env>.png                       real vs. synthetic (x, y) coverage + relevance map

Metrics (synthetic transitions unless noted; obs = [x, y, vx, vy]):
  wall_pct          % of synthetic next states whose (x, y) lies inside a wall cell or outside the maze.
  teleport_pct      % of synthetic transitions whose |Δxy| exceeds the largest |Δxy| seen in real data.
  syn_reward_pct    % of synthetic transitions with reward > 0.5 (sparse goal reward).
  real_reward_pct   the same on the real buffer, for comparison.
  false_reward_pct  % of synthetic transitions with reward > 0.5 whose next state is NOT within the goal
                    radius (0.45), i.e. a hallucinated goal reward. Real data has ~0 here by definition.
  syn_cell_cov      fraction of the maze's free cells that synthetic next states land in.
  real_cell_cov     the same for the real buffer.
  dyn_err_xy        mean |Δ(x, y)| between the generated next state and the TRUE next state: the MuJoCo point is set
                    to the generated (s, a) and stepped once. Needs MuJoCo; skipped with --no_dynamics.
  dyn_err_rel       dyn_err_xy divided by the median real one-step |Δ(x, y)| (≈ 0.01): error in units of a step.
  dyn_bad_pct       % of synthetic transitions with dyn_err_xy > 0.1 (a tenth of a maze cell, ~10 steps).
  dis_err_spearman  Spearman correlation between ensemble disagreement and dyn_err_xy (runs that saved it,
                    i.e. pgr_filter / pgr_penalized): does the uncertainty signal find the bad transitions?
Only the sparse mazes have a meaningful reward metric; for -dense envs the reward columns are left blank.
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

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from synther.online.maze_env import GOAL_RADIUS, MAZES, goal_xy, in_wall, parse_name, wall_mask, xy_to_cell  # noqa: E402

METHOD_LABELS = {"synther": "SynthER (unguided)", "pgr_curiosity": "PGR (curiosity)", "pgr_td": "PGR (TD error)",
                 "pgr_reward": "PGR (reward)", "pgr_filter": "PGR + ensemble filter",
                 "pgr_penalized": "PGR (curiosity − λ·disagreement)", "pgr_valid": "PGR + validity filter",
                 "pgr_pathfront": "PGR (path + frontier)", "pgr_long": "PGR (5× diffusion training)",
                 "pgr_rtg": "PGR (return-to-go)"}
# Same method -> color mapping as scripts/analyze.py
METHOD_COLORS = {"pgr_curiosity": "#f47230", "synther": "#00b894", "pgr_reward": "#f2a600", "pgr_td": "#ee7fac",
                 "pgr_filter": "#6a4ce2", "pgr_penalized": "#ec4647", "pgr_valid": "#8f5a00",
                 "pgr_pathfront": "#00a3c4", "pgr_long": "#b0407e", "pgr_rtg": "#5c5b57"}
METHOD_LS = {}
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"])
TEXT, GRID, WALL = "#3b3b38", "#e4e3de", "#8a8983"


def find_dumps(root, tag):
    pat = re.compile(r"^(?P<method>.+)__s(?P<seed>\d+)$")
    out = []
    for path in glob.glob(os.path.join(root, tag, "*", "*", "samples_t*.npz")):
        run_dir = os.path.dirname(path)
        m = pat.match(os.path.basename(run_dir))
        if not m:
            continue
        env = os.path.basename(os.path.dirname(run_dir))
        t = int(re.search(r"samples_t(\d+)\.npz$", path).group(1))
        out.append(dict(env=env, method=m["method"], seed=int(m["seed"]), t=t, path=path))
    return sorted(out, key=lambda d: (d["env"], d["method"], d["seed"], d["t"]))


def free_cell_coverage(xy, maze_map):
    walls = wall_mask(maze_map)
    row, col = xy_to_cell(xy, maze_map)
    h, w = walls.shape
    ok = (row >= 0) & (row < h) & (col >= 0) & (col < w)
    visited = np.zeros_like(walls)
    visited[row[ok], col[ok]] = True
    free = ~walls
    return (visited & free).sum() / free.sum()


def metrics(d, env):
    size, dense = parse_name(env)
    maze = MAZES[size]["map"]
    g = goal_xy(maze)

    s, s2 = d["syn_obs"], d["syn_next_obs"]
    r = np.ravel(d["syn_rew"])
    rs, rs2 = d["real_obs"], d["real_next_obs"]
    rr = np.ravel(d["real_rew"])

    real_step = np.linalg.norm(rs2[:, :2] - rs[:, :2], axis=1)
    syn_step = np.linalg.norm(s2[:, :2] - s[:, :2], axis=1)
    max_real_step = real_step.max() if len(real_step) else np.inf

    row = dict(
        n_syn=len(s), n_real=len(rs),
        wall_pct=100 * in_wall(s2[:, :2], maze).mean(),
        real_wall_pct=100 * in_wall(rs2[:, :2], maze).mean(),
        teleport_pct=100 * (syn_step > max_real_step).mean(),
        syn_cell_cov=free_cell_coverage(s2[:, :2], maze),
        real_cell_cov=free_cell_coverage(rs2[:, :2], maze),
    )
    if dense:
        row.update(syn_reward_pct=np.nan, real_reward_pct=np.nan, false_reward_pct=np.nan)
    else:
        at_goal = np.linalg.norm(s2[:, :2] - g, axis=1) <= GOAL_RADIUS
        rewarded = r > 0.5
        row.update(
            syn_reward_pct=100 * rewarded.mean(),
            real_reward_pct=100 * (rr > 0.5).mean(),
            false_reward_pct=100 * (rewarded & ~at_goal).mean(),
        )
    return row


_SIM = {}


def dynamics_error(d, env, n=2000, seed=0):
    """|generated s'(x, y) - true s'(x, y)| for n random synthetic transitions (true s' from the simulator)."""
    from synther.online.maze_env import make_pointmaze
    base = env[:-3] if env.endswith("-rs") else env
    if base not in _SIM:
        e = make_pointmaze(base)
        e.reset(seed=0)
        _SIM[base] = e.unwrapped.point_env
    pe = _SIM[base]
    s, a, s2 = d["syn_obs"], d["syn_act"], d["syn_next_obs"]
    idx = np.random.default_rng(seed).choice(len(s), size=min(n, len(s)), replace=False)
    err = np.empty(len(idx))
    for k, i in enumerate(idx):
        pe.set_state(s[i, :2].astype(np.float64), s[i, 2:4].astype(np.float64))
        true_next, *_ = pe.step(np.clip(a[i], -1, 1))
        err[k] = np.linalg.norm(true_next[:2] - s2[i, :2])
    step = np.median(np.linalg.norm(d["real_next_obs"][:, :2] - d["real_obs"][:, :2], axis=1))
    row = dict(dyn_err_xy=float(err.mean()), dyn_err_rel=float(err.mean() / max(step, 1e-8)),
               dyn_bad_pct=float(100 * (err > 0.1).mean()), dis_err_spearman=np.nan)
    if "syn_disagreement" in d.files:
        from scipy.stats import spearmanr
        row["dis_err_spearman"] = float(spearmanr(d["syn_disagreement"][idx], err).correlation)
    return row


def draw_maze(ax, maze_map):
    walls = wall_mask(maze_map)
    h, w = walls.shape
    for i in range(h):
        for j in range(w):
            if walls[i, j]:
                ax.add_patch(plt.Rectangle((j - w / 2, h / 2 - i - 1), 1, 1, color=WALL, lw=0, zorder=3))
    gx, gy = goal_xy(maze_map)
    ax.add_patch(plt.Circle((gx, gy), GOAL_RADIUS, fill=False, ec=TEXT, lw=1.5, ls="--", zorder=4))
    ax.set_xlim(-w / 2, w / 2)
    ax.set_ylim(-h / 2, h / 2)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)


def coverage_figure(env, dumps, out):
    """One row per method (last dump of the lowest seed): real hist | synthetic hist | real colored by relevance."""
    size, _ = parse_name(env)
    maze = MAZES[size]["map"]
    h, w = len(maze), len(maze[0])
    rows = []
    for method in ["synther", "pgr_curiosity"] + sorted({x["method"] for x in dumps} - {"synther", "pgr_curiosity"}):
        cand = [x for x in dumps if x["method"] == method]
        if not cand:
            continue
        seed = min(x["seed"] for x in cand)
        last = max((x for x in cand if x["seed"] == seed), key=lambda x: x["t"])
        rows.append((method, last))
    if not rows:
        return
    fig, axes = plt.subplots(len(rows), 3, figsize=(3.2 * 3 * w / max(h, w) + 1, 3.2 * len(rows) * h / max(h, w) + 0.6),
                             squeeze=False)
    bins = [np.linspace(-w / 2, w / 2, 8 * w + 1), np.linspace(-h / 2, h / 2, 8 * h + 1)]
    for (method, info), ax_row in zip(rows, axes):
        d = np.load(info["path"])
        real_xy, syn_xy = d["real_next_obs"][:, :2], d["syn_next_obs"][:, :2]
        for ax, xy, title in [(ax_row[0], real_xy, "real buffer"),
                              (ax_row[1], syn_xy, "synthetic")]:
            H, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins)
            H = np.where(H > 0, np.log1p(H), np.nan)
            ax.pcolormesh(bins[0], bins[1], H.T, cmap=BLUES, zorder=1)
            draw_maze(ax, maze)
            ax.set_title(f"{METHOD_LABELS.get(method, method)}\n{title}, t={info['t']:,}", fontsize=9, color=TEXT)
        ax = ax_row[2]
        rel = np.ravel(d["real_relevance"])
        order = np.argsort(rel)
        sc = ax.scatter(real_xy[order, 0], real_xy[order, 1], c=rel[order], cmap=BLUES, s=2, lw=0, zorder=2)
        draw_maze(ax, maze)
        ax.set_title("real buffer colored by relevance\n(curiosity score)", fontsize=9, color=TEXT)
        cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
        cb.ax.tick_params(labelsize=7, colors=TEXT)
        cb.outline.set_visible(False)
    fig.suptitle(f"{env}: log visit density (darker = more), goal = dashed circle", fontsize=10, color=TEXT)
    fig.tight_layout()
    fig.savefig(os.path.join(out, f"coverage_{env}.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def over_time_figure(rows, out):
    envs = sorted({r["env"] for r in rows})
    panels = [("wall_pct", "synthetic next states in walls (%)"),
              ("false_reward_pct", "hallucinated goal rewards (%)")]
    if "dyn_err_xy" in rows[0]:
        panels.append(("dyn_err_xy", "dynamics error |Δxy| vs. simulator"))
    fig, axes = plt.subplots(len(envs), len(panels), figsize=(4.2 * len(panels), 3.0 * len(envs)), squeeze=False)
    for env, ax_row in zip(envs, axes):
        for (key, ylabel), ax in zip(panels, ax_row):
            by_method = defaultdict(lambda: defaultdict(list))
            for r in rows:
                if r["env"] == env and not np.isnan(r[key]):
                    by_method[r["method"]][r["t"]].append(r[key])
            for method, series in by_method.items():
                ts = sorted(series)
                mean = np.array([np.mean(series[t]) for t in ts])
                ax.plot(np.array(ts) / 1000, mean, marker="o", ms=5, lw=2,
                        color=METHOD_COLORS.get(method, TEXT), ls=METHOD_LS.get(method, "-"),
                        label=METHOD_LABELS.get(method, method))
            ax.set_title(env, fontsize=10, color=TEXT)
            ax.set_xlabel("env steps at retrain (thousands)", color=TEXT)
            ax.set_ylabel(ylabel, color=TEXT, fontsize=9)
            ax.set_ylim(bottom=0)
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
            ax.tick_params(colors=TEXT, labelsize=8)
    handles, labels = axes[0][0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=len(labels), frameon=False, fontsize=9,
                   bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    fig.savefig(os.path.join(out, "diagnostics_over_time.png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    sys.stdout.reconfigure(encoding="utf-8")   # Windows consoles default to cp1252
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="midpoint")
    ap.add_argument("--results_root", default="results")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_dynamics", action="store_true", help="skip the simulator-based dynamics error")
    ap.add_argument("--last_only", action="store_true", help="only the last dump of each run (faster)")
    args = ap.parse_args()
    out = args.out or os.path.join("figures", args.tag)
    os.makedirs(out, exist_ok=True)

    dumps = find_dumps(args.results_root, args.tag)
    if not dumps:
        raise SystemExit(f"No samples_t*.npz under {args.results_root}/{args.tag}/ (was redq_sac.dump_samples = True?)")

    if args.last_only:
        last = {}
        for x in dumps:
            k = (x["env"], x["method"], x["seed"])
            if k not in last or x["t"] > last[k]["t"]:
                last[k] = x
        dumps = sorted(last.values(), key=lambda d: (d["env"], d["method"], d["seed"], d["t"]))

    rows = []
    for info in dumps:
        d = np.load(info["path"])
        dyn = ({} if args.no_dynamics else dynamics_error(d, info["env"]))
        rows.append(dict(env=info["env"], method=info["method"], seed=info["seed"], t=info["t"],
                         **metrics(d, info["env"]), **dyn))

    keys = list(rows[0].keys())
    with open(os.path.join(out, "diagnostics.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    # Markdown summary: mean over seeds, per (env, method, retrain step).
    agg = defaultdict(list)
    for r in rows:
        agg[(r["env"], r["method"], r["t"])].append(r)
    cols = ["wall_pct", "teleport_pct", "syn_reward_pct", "real_reward_pct", "false_reward_pct",
            "syn_cell_cov", "real_cell_cov", "dyn_err_xy", "dyn_err_rel", "dyn_bad_pct", "dis_err_spearman"]
    cols = [c for c in cols if c in keys]

    def f(v):
        return "–" if np.isnan(v) else f"{v:.2f}"

    names = dict(wall_pct="In walls %", teleport_pct="Teleport %", syn_reward_pct="Syn reward %",
                 real_reward_pct="Real reward %", false_reward_pct="False reward %", syn_cell_cov="Syn cell cov",
                 real_cell_cov="Real cell cov", dyn_err_xy="Dyn err (xy)", dyn_err_rel="Dyn err / step", dyn_bad_pct="Dyn err > 0.1 %",
                 dis_err_spearman="ρ(disagreement, err)")
    lines = ["| Env | Method | Step | Seeds | " + " | ".join(names[c] for c in cols) + " |",
             "|" + "---|" * (4 + len(cols))]
    for (env, method, t), rs in sorted(agg.items()):
        vals = [np.mean([r[c] for r in rs]) for c in cols]
        lines.append(f"| {env} | {METHOD_LABELS.get(method, method)} | {t:,} | {len(rs)} | " +
                     " | ".join(f(v) for v in vals) + " |")
    with open(os.path.join(out, "diagnostics.md"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))

    over_time_figure(rows, out)
    for env in sorted({x["env"] for x in dumps}):
        coverage_figure(env, [x for x in dumps if x["env"] == env], out)
    print(f"\nWrote diagnostics for {len(dumps)} dumps to {out}/")


if __name__ == "__main__":
    main()
