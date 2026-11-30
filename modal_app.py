"""Run PGR training jobs on Modal GPUs.

Each job runs the same command line as a local run (`synther/online/online_cond.py`) in
its own container. All output goes to the Modal Volume `pgr-runs`:

    /runs/<tag>/<env>/<variant>/s<seed>/
        metrics/progress.txt   per-epoch training metrics (EpochLogger)
        diffusion/             conditioning scores saved at each diffusion retrain
        stdout.log             full console output

One-time setup:

    uv pip install --python .venv/bin/python modal
    .venv/bin/modal setup

Launch a sweep (one container per variant and seed, all in parallel):

    modal run modal_app.py --env finger-turn_hard-v0 \\
        --variants unguided,curiosity,rnd,knn_novelty,q_disagreement --seeds 0,1,2 \\
        --epochs 100 --fast --tag finger_relevance

Add `--detach` after `modal run` to keep the jobs running after you close the terminal.
Add `--save-models` to also keep a diffusion checkpoint at every retrain (large).
Pass extra gin bindings with `--extra "redq_sac.cond_top_frac = 0.1; redq_sac.cfg_scale = 1.0"`.
Choose the GPU with `PGR_MODAL_GPU=A10G modal run ...` (default L4).

Download results:

    modal volume get pgr-runs finger_relevance ./results_modal/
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
RUNS = "/runs"
GPU = os.environ.get("PGR_MODAL_GPU", "L4")

DMC = "config/online/sac_cond_synther_dmc.gin"
FAST = "config/online/fast_experiment.gin"

# variant name -> (gin config files, gin bindings)
VARIANTS = {
    # Baselines. "sac" uses 1 update per step; "sac_utd20" matches the guided UTD ratio.
    "sac": (["config/online/sac.gin"], []),
    "sac_utd20": (["config/online/sac.gin"], ["redq_sac.utd_ratio = 20"]),
    # Synthetic replay without guidance (guidance scale w = 0).
    "unguided": ([DMC], ["redq_sac.cfg_scale = 0.0"]),
    # Guided synthetic replay, one variant per relevance function.
    "curiosity": ([DMC], []),
    "return": (["config/online/sac_cond_synther_dmc_return.gin"], []),
    "td_error": (["config/online/sac_cond_synther_dmc_tderror.gin"], []),
    "rnd": (["config/online/sac_cond_synther_dmc_rnd.gin"], []),
    "knn_novelty": (["config/online/sac_cond_synther_dmc_knn.gin"], []),
    "q_disagreement": (["config/online/sac_cond_synther_dmc_qdisagree.gin"], []),
}

app = modal.App("pgr")
runs_volume = modal.Volume.from_name("pgr-runs", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install_from_requirements(str(REPO / "requirements.txt"))
    .env({
        "MUJOCO_GL": "disable",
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
            "results", "results_*", "plots", "papers", "synther/REDQ/data",
            "*.pdf", "*.png", "*.tex",
        ],
    )
)


def build_command(env, variant, seed, epochs=None, fast=False, extra=(), out_dir=".", repo=".",
                  save_models=False):
    """Return the online_cond.py command line for one run."""
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; choose from {sorted(VARIANTS)}")
    config_files, bindings = VARIANTS[variant]
    config_files = list(config_files) + ([FAST] if fast else [])
    bindings = list(bindings) + [f"redq_sac.seed = {seed}",
                                 f"REDQCondTrainer.save_final_model = {save_models}"]
    if epochs is not None:
        bindings.append(f"redq_sac.epochs = {epochs}")
    bindings += list(extra)
    return [
        sys.executable, f"{repo}/synther/online/online_cond.py",
        "--env", env,
        "--gin_config_files", *[f"{repo}/{f}" for f in config_files],
        "--gin_params", *bindings,
        "--output_dir", f"{out_dir}/metrics",
        "--results_folder", f"{out_dir}/diffusion",
    ]


def run_training(cmd, out_dir, cwd, on_tick=None, tick_seconds=600):
    """Run `cmd`, tee its output to out_dir/stdout.log, and call on_tick periodically."""
    os.makedirs(out_dir, exist_ok=True)
    print("Running:", " ".join(cmd), flush=True)
    stop = threading.Event()

    def ticker():
        while not stop.wait(tick_seconds):
            on_tick()

    if on_tick is not None:
        threading.Thread(target=ticker, daemon=True).start()
    with open(f"{out_dir}/stdout.log", "w") as log:
        proc = subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            log.write(line)
            sys.stdout.write(line)
        proc.wait()
    stop.set()
    return proc.returncode


@app.function(image=image, gpu=GPU, cpu=4, memory=16384, timeout=24 * 3600,
              volumes={RUNS: runs_volume})
def train(tag, env, variant, seed, epochs=None, fast=False, extra=(), save_models=False):
    run_id = f"{tag}/{env}/{variant}/s{seed}"
    out_dir = f"{RUNS}/{run_id}"
    cmd = build_command(env, variant, seed, epochs, fast, extra, out_dir=out_dir, repo=REMOTE_REPO,
                        save_models=save_models)
    # Commit every 10 minutes so partial results are visible while the job runs.
    code = run_training(cmd, out_dir, cwd=REMOTE_REPO, on_tick=runs_volume.commit)
    runs_volume.commit()
    if code != 0:
        raise RuntimeError(f"{run_id} exited with code {code}; see {out_dir}/stdout.log")
    return run_id


@app.local_entrypoint()
def main(env: str = "finger-turn_hard-v0", variants: str = "curiosity", seeds: str = "0",
         epochs: int = -1, fast: bool = False, tag: str = "", extra: str = "",
         save_models: bool = False):
    tag = tag or time.strftime("%Y%m%d-%H%M%S")
    bindings = tuple(b.strip() for b in extra.split(";") if b.strip())
    jobs = [
        (tag, env, v.strip(), int(s), None if epochs < 0 else epochs, fast, bindings, save_models)
        for v in variants.split(",") for s in seeds.split(",")
    ]
    for job in jobs:  # fail fast on a typo before any container starts
        build_command(*job[1:4])
    print(f"Launching {len(jobs)} runs under pgr-runs:/{tag}/")
    for job, result in zip(jobs, train.starmap(jobs, return_exceptions=True)):
        status = "FAILED: " + str(result) if isinstance(result, Exception) else "ok"
        print(f"{job[2]:>16} seed {job[3]}: {status}")
