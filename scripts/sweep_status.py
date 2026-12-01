"""One line per run of a tag: progress, latest success / return, and (for generative runs) the latest dump's
synthetic-data sanity numbers. Downloads the Modal volume first unless --no_download.

    python scripts/sweep_status.py                  # tag v2, volume pgr-sweep -> modal_out/sweep
    python scripts/sweep_status.py --no_download
"""
import argparse
import glob
import os
import re
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="v2")
    ap.add_argument("--root", default="modal_out/sweep")
    ap.add_argument("--volume", default="pgr-sweep")
    ap.add_argument("--no_download", action="store_true")
    args = ap.parse_args()

    if not args.no_download:
        modal = os.path.join(os.path.dirname(sys.executable), "Scripts", "modal.exe")
        modal = modal if os.path.exists(modal) else "modal"
        os.makedirs(args.root, exist_ok=True)
        subprocess.run([modal, "volume", "get", "--force", args.volume, "/", args.root],
                       env={**os.environ, "MSYS_NO_PATHCONV": "1", "PYTHONIOENCODING": "utf-8"},
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    from synther.online.maze_env import GOAL_RADIUS, MAZES, goal_xy, in_wall, parse_name

    pat = re.compile(rf"^(?P<env>.+)_s{re.escape(args.tag)}__(?P<method>.+)__s(?P<seed>\d+)$")
    print(f"{'run':<52}{'epoch':>6}{'hours':>7}{'succ(last3)':>12}{'max succ':>9}{'ret':>8}   synthetic (last dump)")
    for path in sorted(glob.glob(os.path.join(args.root, "data", "*", "*", "progress.txt"))):
        m = pat.match(os.path.basename(os.path.dirname(path)))
        if not m:
            continue
        try:
            d = np.atleast_1d(np.genfromtxt(path, delimiter="\t", names=True))
        except Exception:
            continue
        if d.size == 0:
            continue
        succ = d["TestSuccess"] if "TestSuccess" in d.dtype.names else np.full(len(d), np.nan)
        line = (f"{m['env'] + ' ' + m['method'] + ' s' + m['seed']:<52}{int(d['Epoch'][-1]):>6}"
                f"{d['Time'][-1] / 3600:>7.2f}{succ[-3:].mean():>12.2f}{succ.max():>9.2f}"
                f"{d['AverageTestEpRet'][-1]:>8.1f}")
        dumps = glob.glob(os.path.join(args.root, "results", args.tag, m["env"], f"{m['method']}__s{m['seed']}",
                                       "samples_t*.npz"))
        if dumps:
            last = max(dumps, key=lambda p: int(re.search(r"samples_t(\d+)", p).group(1)))
            z = np.load(last)
            size, dense = parse_name(m["env"][:-3] if m["env"].endswith("-rs") else m["env"])
            maze = MAZES[size]["map"]
            s2 = z["syn_next_obs"]
            wall = 100 * in_wall(s2[:, :2], maze).mean()
            line += f"   t={int(z['t']):>6} walls {wall:4.1f}%"
            if not dense:
                at_goal = np.linalg.norm(s2[:, :2] - goal_xy(maze), axis=1) <= GOAL_RADIUS
                line += (f"  rew syn {100 * (z['syn_rew'] > 0.5).mean():5.1f}% real "
                         f"{100 * (z['real_rew'] > 0.5).mean():5.1f}%  false {100 * ((z['syn_rew'] > 0.5) & ~at_goal).mean():4.1f}%")
        print(line)


if __name__ == "__main__":
    main()
