"""Run PGR training jobs on Modal GPUs, one container per (env, method, seed).

Each job runs the same command line as a local run (`synther/online/online_cond.py`).
Output goes to the Modal Volume `pgr-runs`, in the layout that the analysis scripts read:

    data/<env>/<env>_s<tag>__<method>__s<seed>/progress.txt   scripts/plot_midpoint.py --data_root
    results/<tag>/<env>/<method>__s<seed>/samples_t*.npz       scripts/diagnose_samples.py --results_root
    logs/<tag>/<env>__<method>__s<seed>.log                    full console output

One-time setup, with the project environment active (`conda activate pgr` or `.venv`):

    pip install -e . modal
    modal setup          # opens a browser to link this machine to your Modal account

The containers do not use your local environment: Modal builds its own image from
requirements.txt and uploads the repo source at each launch.

Check that the pipeline works (two short maze runs, about 15 minutes):

    modal run modal_app.py::sanity

Launch a sweep. All runs start in parallel; add `--detach` to keep them going after you
close the terminal:

    modal run --detach modal_app.py::main --envs pointmaze-umaze,pointmaze-medium \\
        --methods sac_utd10,synther,pgr_curiosity,pgr_rnd_xy,pgr_knn_xy --seeds 0,1,2 --tag relevance

Download and plot (safe to repeat while runs are going):

    modal volume get pgr-runs / modal_out --force
    python scripts/plot_midpoint.py --data_root modal_out/data --tag relevance --out figures/relevance
    python scripts/diagnose_samples.py --results_root modal_out/results --tag relevance --out figures/relevance

Options: `--epochs N` overrides the per-env default, `--extra "a = 1; b = 2"` adds gin bindings,
`--save-models` keeps a diffusion checkpoint at every retrain (large), and
`PGR_MODAL_GPU=A10G modal run ...` changes the GPU (default L4).
"""
import os
import pathlib
import subprocess
import sys
import threading
import time

import modal

REPO = pathlib.Path(__file__).resolve().parent
REMOTE_REPO = "/root/pgr"
VOL = "/vol"
GPU = os.environ.get("PGR_MODAL_GPU", "L4")

# Base gin configs per env family. The maze configs already use a reduced diffusion schedule.
BASE_CONFIGS = {
    "maze": {"sac": "config/online/sac_pointmaze.gin", "gen": "config/online/sac_cond_synther_pointmaze.gin"},
    "dmc": {"sac": "config/online/sac.gin", "gen": "config/online/sac_cond_synther_dmc.gin"},
}
FAST = "config/online/fast_experiment.gin"

# method -> (base config kind, gin bindings). Names match scripts/plot_midpoint.py.
# The generative maze config uses UTD 10 and the DMC config uses UTD 20; compare against
# the SAC baseline with the same UTD ratio.
_XY = ["RNDRelevance.obs_dims = (0, 1)", "KNNNoveltyRelevance.obs_dims = (0, 1)"]
_ORACLE = "redq_sac.sample_filter = 'maze_oracle'"
METHODS = {
    "sac_utd1": ("sac", ["redq_sac.utd_ratio = 1"]),
    "sac_utd10": ("sac", ["redq_sac.utd_ratio = 10"]),
    "sac_utd20": ("sac", ["redq_sac.utd_ratio = 20"]),
    "synther": ("gen", ["redq_sac.cfg_scale = 0.0"]),
    "pgr_curiosity": ("gen", ["redq_sac.relevance_type = 'curiosity'"]),
    "pgr_return": ("gen", ["redq_sac.relevance_type = 'return'"]),
    "pgr_td_error": ("gen", ["redq_sac.relevance_type = 'td_error'"]),
    "pgr_q_disagreement": ("gen", ["redq_sac.relevance_type = 'q_disagreement'"]),
    "pgr_rnd": ("gen", ["redq_sac.relevance_type = 'rnd'"]),
    "pgr_knn": ("gen", ["redq_sac.relevance_type = 'knn_novelty'"]),
    # Maze only: score the (x, y) position and ignore velocity.
    "pgr_rnd_xy": ("gen", ["redq_sac.relevance_type = 'rnd'"] + _XY),
    "pgr_knn_xy": ("gen", ["redq_sac.relevance_type = 'knn_novelty'"] + _XY),
    # Maze only: drop generated transitions that cannot happen in the maze (oracle upper bound).
    "synther_oraclefilter": ("gen", ["redq_sac.cfg_scale = 0.0", _ORACLE]),
    "pgr_curiosity_oraclefilter": ("gen", ["redq_sac.relevance_type = 'curiosity'", _ORACLE]),
    "pgr_rnd_xy_oraclefilter": ("gen", ["redq_sac.relevance_type = 'rnd'"] + _XY + [_ORACLE]),
}

# Default run length. Longer mazes need more steps; DMC falls back to the REDQ table (or 300).
MAZE_EPOCHS = {"umaze": 30, "medium": 50, "large": 80}

app = modal.App("pgr")
volume = modal.Volume.from_name("pgr-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(REPO / "requirements.txt"))
    .env({
        "MUJOCO_GL": "disable",  # no rendering needed: all tasks use state observations
        # Import `synther` and the vendored `redq` from source instead of installing them,
        # so a code change re-uploads files but does not rebuild the image.
        "PYTHONPATH": f"{REMOTE_REPO}:{REMOTE_REPO}/synther/REDQ",
        "PYTHONUNBUFFERED": "1",
    })
    .add_local_dir(
        REPO,
        REMOTE_REPO,
        ignore=[
            ".git", ".venv", "**/__pycache__", "*.egg-info",
            "results", "results_*", "logs", "plots", "figures", "papers", "modal_out",
            "synther/REDQ/data", "*.pdf", "*.png", "*.tex",
        ],
    )
)


def _is_maze(env):
    return env.startswith("pointmaze-")


def default_epochs(env):
    if _is_maze(env):
        return MAZE_EPOCHS[env.split("-")[1]]
    return None  # let redq_sac pick


def run_paths(root, tag, env, method, seed):
    """Paths used by scripts/plot_midpoint.py and scripts/diagnose_samples.py."""
    return dict(
        metrics=f"{root}/data/{env}/{env}_s{tag}__{method}__s{seed}",
        results=f"{root}/results/{tag}/{env}/{method}__s{seed}",
        log=f"{root}/logs/{tag}/{env}__{method}__s{seed}.log",
    )


def build_command(env, method, seed, paths, epochs=None, fast=False, extra=(), repo=".",
                  save_models=False):
    """Return the online_cond.py command line for one run."""
    if method not in METHODS:
        raise ValueError(f"Unknown method {method!r}; choose from {sorted(METHODS)}")
    if method.endswith("_xy") and not _is_maze(env):
        raise ValueError(f"{method} scores obs dims (0, 1) as (x, y); it only makes sense for pointmaze-*")
    if method.endswith("_oraclefilter") and not _is_maze(env):
        raise ValueError(f"{method} filters with the maze map; it only makes sense for pointmaze-*")
    kind, bindings = METHODS[method]
    configs = [BASE_CONFIGS["maze" if _is_maze(env) else "dmc"][kind]] + ([FAST] if fast else [])
    epochs = epochs if epochs is not None else default_epochs(env)
    bindings = list(bindings) + [f"redq_sac.seed = {seed}", f"REDQCondTrainer.save_final_model = {save_models}"]
    if epochs is not None:
        bindings.append(f"redq_sac.epochs = {epochs}")
    bindings += list(extra)
    return [
        sys.executable, f"{repo}/synther/online/online_cond.py",
        "--env", env,
        "--gin_config_files", *[f"{repo}/{c}" for c in configs],
        "--gin_params", *bindings,
        "--output_dir", paths["metrics"],
        "--results_folder", paths["results"],
    ]


def run_training(cmd, log_path, cwd, on_tick=None, tick_seconds=300):
    """Run `cmd`, tee its output to log_path, and call on_tick periodically. Returns the exit code."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    print("Running:", " ".join(cmd), flush=True)
    stop = threading.Event()

    def ticker():
        while not stop.wait(tick_seconds):
            on_tick()

    if on_tick is not None:
        threading.Thread(target=ticker, daemon=True).start()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
        proc.wait()
    stop.set()
    return proc.returncode


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, timeout=24 * 3600, volumes={VOL: volume})
def train(tag, env, method, seed, epochs=None, fast=False, extra=(), save_models=False):
    run_id = f"{tag}/{env}/{method}/s{seed}"
    paths = run_paths(VOL, tag, env, method, seed)
    cmd = build_command(env, method, seed, paths, epochs, fast, extra, repo=REMOTE_REPO,
                        save_models=save_models)
    start = time.time()
    # Commit every 5 minutes so partial curves are visible while the job runs.
    code = run_training(cmd, paths["log"], cwd=REMOTE_REPO, on_tick=volume.commit)
    volume.commit()
    minutes = (time.time() - start) / 60
    if code != 0:
        raise RuntimeError(f"{run_id} exited with code {code} after {minutes:.1f} min; see {paths['log']}")
    return f"{run_id} ({minutes:.1f} min)"


def _launch(jobs):
    for job in jobs:  # fail fast on a typo before any container starts
        build_command(job[1], job[2], job[3], run_paths("", *job[:4]))
    print(f"Launching {len(jobs)} runs on {GPU}; output in volume pgr-runs under tag {jobs[0][0]!r}.")
    # spawn() returns once Modal has queued the call server-side, so with `modal run --detach`
    # every run continues (including ones still waiting for a GPU) after this laptop disconnects.
    calls = [train.spawn(*job) for job in jobs]
    print(f"All {len(calls)} runs are queued on Modal. With --detach it is now safe to close this "
          "terminal; the per-run summary below is printed only while it stays open.", flush=True)
    for job, call in zip(jobs, calls):
        try:
            status = f"ok {call.get()}"
        except Exception as e:  # run failed, or container crashed / timed out
            status = f"FAILED: {e}"
        print(f"{job[1]:>22} {job[2]:>20} seed {job[3]}: {status}", flush=True)


@app.local_entrypoint()
def main(envs: str = "pointmaze-umaze", methods: str = "pgr_curiosity", seeds: str = "0",
         epochs: int = -1, fast: bool = False, tag: str = "", extra: str = "",
         save_models: bool = False):
    tag = tag or time.strftime("%Y%m%d-%H%M%S")
    bindings = tuple(b.strip() for b in extra.split(";") if b.strip())
    _launch([
        (tag, e.strip(), m.strip(), int(s), None if epochs < 0 else epochs, fast, bindings, save_models)
        for e in envs.split(",") for m in methods.split(",") for s in seeds.split(",")
    ])


@app.local_entrypoint()
def sanity():
    """SAC for 3 epochs (the env works) and PGR with RND for 6 epochs (one diffusion retrain)."""
    _launch([
        ("sanity", "pointmaze-umaze", "sac_utd1", 99, 3, False, (), False),
        ("sanity", "pointmaze-umaze", "pgr_rnd_xy", 99, 6, False, (), False),
    ])
