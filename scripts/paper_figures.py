"""Figures for the report and poster (figures/paper/), built from the finished v2 sweep.

    python scripts/paper_figures.py [--data_root modal_out/sweep/data] [--results_root modal_out/sweep/results]

Writes
  method.pdf/png        schematic of PGR: replay buffer -> relevance -> conditional diffusion -> mixed batch
  coverage.pdf/png      medium-rs: real buffer vs synthetic (x, y) density for SynthER / curiosity / reward
  auc_seeds.pdf/png     medium-rs: per-seed AUC for every method, IQM and 95% bootstrap CI
  mechanism.pdf/png     medium-rs: AUC vs synthetic in-wall rate and vs synthetic rewarded rate, per method
Uses the method colors/labels of scripts/analyze.py.
"""
import argparse
import glob
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..")))
from analyze import METHODS, iqm_ci  # noqa: E402
from diagnose_samples import BLUES, TEXT, GRID, draw_maze  # noqa: E402
from synther.online.maze_env import MAZES  # noqa: E402

ENV = "pointmaze-medium-rs"
ORDER = ["sac_utd1", "per_utd10", "sac_utd10", "synther", "pgr_reward", "pgr_td", "pgr_curiosity",
         "pgr_filter", "pgr_penalized"]
SHORT = {"sac_utd1": "SAC UTD1", "per_utd10": "PER", "sac_utd10": "SAC UTD10", "synther": "SynthER",
         "pgr_reward": "PGR-reward", "pgr_td": "PGR-TD", "pgr_curiosity": "PGR-curiosity",
         "pgr_filter": "PGR+filter", "pgr_penalized": "PGR-penalized"}

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": GRID,
                     "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
                     "axes.spines.top": False, "axes.spines.right": False})


def save(fig, out, name):
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=250, bbox_inches="tight")
    plt.close(fig)


def per_seed_auc(data_root, method):
    out = {}
    for p in glob.glob(os.path.join(data_root, ENV, f"*__{method}__s*", "progress.txt")):
        seed = int(re.search(r"__s(\d+)", p).group(1))
        out[seed] = pd.read_csv(p, sep="\t")["TestSuccess"].mean()
    return out


def method_figure(out):
    fig, ax = plt.subplots(figsize=(7.2, 2.5))
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 3.35)
    ax.axis("off")

    def box(x, y, w, h, text, fc, ec="#c9c8c2", bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                    fc=fc, ec=ec, lw=1))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=TEXT,
                fontweight="bold" if bold else "normal", linespacing=1.3)

    def arrow(x0, y0, x1, y1):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=10,
                                     color="#6d6c67", lw=1.1, shrinkA=2, shrinkB=2))

    def note(x, y, text, ha="center"):
        ax.text(x, y, text, ha=ha, va="center", fontsize=7, color="#6d6c67", style="italic")

    top, bot, hh = 2.0, 0.2, 1.0
    box(0.05, top, 1.9, hh, "PointMaze\nenvironment", "#f1f0ec")
    box(2.75, top, 2.0, hh, "real replay\nbuffer", "#dbe9fb")
    box(5.55, top, 2.9, hh, "relevance score F = condition\ncuriosity / TD / reward\nsample with top-25% F", "#fde6d8")
    box(9.25, top, 3.7, hh, "conditional diffusion model\n(EDM, classifier-free guidance)\nretrained every 5k steps",
        "#fde6d8")
    box(9.25, bot, 3.7, hh, "synthetic buffer (100k)\nsampled with guidance w = 2\nStep 4: drop 20% most uncertain", "#fde6d8")
    box(2.75, bot, 5.7, hh, "SAC / REDQ agent, 10 updates per env step\nbatch = 50% real + 50% synthetic",
        "#dbe9fb", bold=True)

    arrow(1.95, top + hh / 2, 2.75, top + hh / 2)
    arrow(4.75, top + hh / 2, 5.55, top + hh / 2)
    arrow(8.45, top + hh / 2, 9.25, top + hh / 2)
    arrow(11.1, top, 11.1, bot + hh)
    arrow(9.25, bot + hh / 2, 8.45, bot + hh / 2)
    arrow(3.75, top, 3.75, bot + hh)
    arrow(2.75, bot + hh / 2, 1.0, bot + hh / 2)
    arrow(1.0, bot + hh / 2, 1.0, top)
    note(1.1, 1.6, "act", ha="left")
    note(3.85, 1.6, "real half", ha="left")
    note(11.2, 1.6, "generate", ha="left")
    ax.text(6.5, 3.33, "Prioritized Generative Replay: generate more data where the relevance score is high",
            ha="center", va="top", fontsize=8.5, color=TEXT)
    save(fig, out, "method")


def coverage_figure(results_root, out, seed=1):
    maze = MAZES["medium"]["map"]
    h, w = len(maze), len(maze[0])
    bins = [np.linspace(-w / 2, w / 2, 8 * w + 1), np.linspace(-h / 2, h / 2, 8 * h + 1)]

    def last_dump(method):
        paths = glob.glob(os.path.join(results_root, "v2", ENV, f"{method}__s{seed}", "samples_t*.npz"))
        return np.load(max(paths, key=lambda p: int(re.search(r"t(\d+)\.npz", p).group(1))))

    panels = [("real buffer\n(PGR-curiosity run)", last_dump("pgr_curiosity")["real_next_obs"]),
              ("synthetic: SynthER\n(unguided)", last_dump("synther")["syn_next_obs"]),
              ("synthetic: PGR-curiosity", last_dump("pgr_curiosity")["syn_next_obs"]),
              ("synthetic: PGR-reward", last_dump("pgr_reward")["syn_next_obs"])]
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1))
    for ax, (title, xy) in zip(axes, panels):
        H, _, _ = np.histogram2d(xy[:, 0], xy[:, 1], bins=bins)
        H = H / H.sum()
        H = np.where(H > 0, np.log10(H), np.nan)
        ax.pcolormesh(bins[0], bins[1], H.T, cmap=BLUES, vmin=-4.5, vmax=-2, zorder=1)
        draw_maze(ax, maze)
        ax.set_title(title, fontsize=8, color=TEXT)
    fig.text(0.5, -0.02, "log density of next-state (x, y) after 50k steps (darker = more); goal = dashed circle",
             ha="center", fontsize=7.5, color=TEXT)
    fig.tight_layout(w_pad=0.6)
    save(fig, out, "coverage")


def auc_figure(data_root, out):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    rng = np.random.default_rng(0)
    ref = per_seed_auc(data_root, "sac_utd10")
    p_ref, lo, hi = iqm_ci(list(ref.values()))
    p = p_ref
    ax.axhspan(lo, hi, color=METHODS["sac_utd10"]["color"], alpha=0.10, lw=0, zorder=0)
    ax.axhline(p, color=METHODS["sac_utd10"]["color"], lw=1, ls=":", zorder=0)
    for i, m in enumerate(ORDER):
        v = np.array(list(per_seed_auc(data_root, m).values()))
        c = METHODS[m]["color"]
        ax.scatter(i + rng.uniform(-0.15, 0.15, len(v)), v, s=14, color=c, alpha=0.55, lw=0, zorder=2)
        p, lo, hi = iqm_ci(v)
        ax.plot([i, i], [lo, hi], color=c, lw=2, zorder=3, solid_capstyle="round")
        ax.scatter([i], [p], s=60, color=c, ec="white", lw=1.5, zorder=4)
    ax.set_xticks(range(len(ORDER)))
    wrap = {"pgr_curiosity": "PGR\ncuriosity", "pgr_penalized": "PGR\npenalized", "pgr_filter": "PGR\n+filter",
            "pgr_reward": "PGR\nreward", "pgr_td": "PGR\nTD", "sac_utd10": "SAC\nUTD10", "sac_utd1": "SAC\nUTD1",
            "synther": "SynthER\n", "per_utd10": "PER\n"}
    ax.set_xticklabels([f"{wrap[m]}\nn={len(per_seed_auc(data_root, m))}" for m in ORDER], fontsize=7.5)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_ylim(-0.02, 0.85)
    ax.set_ylabel("AUC (mean test success)")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.text(len(ORDER) - 0.5, p_ref + 0.01, "SAC UTD10 IQM, 95% CI",
            ha="right", va="bottom", fontsize=7, color=METHODS["sac_utd10"]["color"])
    save(fig, out, "auc_seeds")


def mechanism_figure(data_root, out):
    diag = pd.read_csv(os.path.join("figures", "sweep", "diagnostics.csv"))
    diag = diag[diag.env == ENV]
    methods = ["synther", "pgr_reward", "pgr_td", "pgr_curiosity", "pgr_filter", "pgr_penalized"]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
    for m in methods:
        d = diag[diag.method == m]
        auc = iqm_ci(list(per_seed_auc(data_root, m).values()))[0]
        for ax, col in zip(axes, ["wall_pct", "syn_reward_pct"]):
            x = d[col].mean()
            ax.scatter([x], [auc], s=70, color=METHODS[m]["color"], ec="white", lw=1.5, zorder=3)
            off = {"pgr_curiosity": (6, 2), "pgr_filter": (6, -11), "pgr_td": (-6, -12), "synther": (6, 3)}.get(m, (6, 3))
            ha = "right" if off[0] < 0 else "left"
            ax.annotate(SHORT[m], (x, auc), xytext=off, textcoords="offset points", fontsize=7.5, color=TEXT, ha=ha)
    sac = iqm_ci(list(per_seed_auc(data_root, "sac_utd10").values()))[0]
    for ax, xl in zip(axes, ["synthetic next states inside walls (%)", "synthetic transitions rewarded (%)"]):
        ax.axhline(sac, color=METHODS["sac_utd10"]["color"], lw=1, ls=":")
        ax.set_xlabel(xl)
        ax.grid(color=GRID, lw=0.6)
        ax.set_axisbelow(True)
    axes[0].text(0.3, sac - 0.012, "SAC UTD10", fontsize=7, color=METHODS["sac_utd10"]["color"], va="top")
    axes[1].set_xlim(-5, 115)
    axes[0].set_xlim(-0.5, 14)
    axes[1].set_ylim(0.32, 0.58)
    axes[0].set_ylabel("AUC (IQM over seeds)")
    fig.tight_layout()
    save(fig, out, "mechanism")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="modal_out/sweep/data")
    ap.add_argument("--results_root", default="modal_out/sweep/results")
    ap.add_argument("--out", default="figures/paper")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    method_figure(a.out)
    coverage_figure(a.results_root, a.out)
    auc_figure(a.data_root, a.out)
    mechanism_figure(a.data_root, a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
