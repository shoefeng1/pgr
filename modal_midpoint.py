"""Run the mid-point sprint on Modal: one container per (env, method, seed), all in parallel.

From the repo root (with the mid-point patch applied and the REDQ submodule checked out):

    modal run modal_midpoint.py::sanity                 # ~10-20 min: SAC 3 epochs + PGR 6 epochs (one diffusion retrain)
    modal run --detach modal_midpoint.py::grid          # the sprint grid (28 runs), keeps going if you close the terminal
    modal volume get pgr-midpoint / modal_out           # download whatever exists (safe to repeat while runs are going)
    python scripts/plot_midpoint.py   --data_root modal_out/data    --out figures/midpoint
    python scripts/diagnose_samples.py --results_root modal_out/results --out figures/midpoint

Each run copies its progress.txt, diffusion dumps and stdout to the volume every SYNC_EVERY seconds,
so partial curves are available long before the runs finish.

Volume layout (pgr-midpoint):
    data/<env>/<env>_s<tag>__<method>__s<seed>/progress.txt   (same layout plot_midpoint.py expects)
    results/<tag>/<env>/<method>__s<seed>/samples_t*.npz       (same layout diagnose_samples.py expects)
    logs/<tag>/<env>__<method>__s<seed>.log / .json            (stdout; start/end/seconds/exit code)
"""
import json
import os
import shutil
import subprocess
import time

import modal

APP_NAME = "pgr-midpoint"
GPU = os.environ.get("PGR_GPU", "L4")          # small nets: L4 / A10G / T4 are all fine
TIMEOUT_H = 6
SYNC_EVERY = 300                               # seconds between copies to the volume

EPOCHS = {"pointmaze-umaze": 30, "pointmaze-medium": 50, "pointmaze-large": 80}

METHODS = {
    "sac_utd1":      ["--gin_config_files", "config/online/sac_pointmaze.gin",
                      "--gin_params", "redq_sac.utd_ratio = 1"],
    "sac_utd10":     ["--gin_config_files", "config/online/sac_pointmaze.gin",
                      "--gin_params", "redq_sac.utd_ratio = 10"],
    "synther":       ["--gin_config_files", "config/online/sac_cond_synther_pointmaze.gin",
                      "--gin_params", "redq_sac.cfg_scale = 0.0"],
    "pgr_curiosity": ["--gin_config_files", "config/online/sac_cond_synther_pointmaze.gin",
                      "--gin_params"],
}

# Sprint grid: P1 (UMaze sparse), P2 (Medium sparse), P3 (UMaze dense). All run at once on Modal.
SPRINT = (
    [("pointmaze-umaze", m, s) for m in METHODS for s in (0, 1, 2)]
    + [("pointmaze-medium", m, s) for m in METHODS for s in (0, 1, 2)]
    + [("pointmaze-umaze-dense", m, s) for m in ("sac_utd10", "pgr_curiosity") for s in (0, 1)]
)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libegl1", "libglib2.0-0")
    .add_local_dir(
        ".", remote_path="/root/pgr", copy=True,
        ignore=[".git", ".venv", "**/.venv", "**/__pycache__", "results", "logs", "figures", "modal_out",
                "synther/REDQ/data", "**/*.egg-info"],
    )
    .run_commands("cd /root/pgr && pip install -e . gymnasium-robotics")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"})
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(APP_NAME, create_if_missing=True)


def _epochs(env):
    for prefix, n in EPOCHS.items():
        if env.startswith(prefix):
            return n
    return 50


@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=TIMEOUT_H * 3600)
def run_one(env: str, method: str, seed: int, tag: str = "midpoint", epochs: int = 0) -> dict:
    from redq.user_config import DEFAULT_DATA_DIR  # where REDQ's logger writes

    os.chdir("/root/pgr")
    run = f"{env}__{method}__s{seed}"
    log_name = f"{tag}__{method}__s{seed}"
    local_results = f"/tmp/results/{tag}/{env}/{method}__s{seed}"
    local_log_dir = os.path.join(DEFAULT_DATA_DIR, env, f"{env}_s{log_name}")
    local_stdout = f"/tmp/{run}.log"

    vol_data = f"/vol/data/{env}/{env}_s{log_name}"
    vol_results = f"/vol/results/{tag}/{env}/{method}__s{seed}"
    vol_logs = f"/vol/logs/{tag}"
    for d in (local_results, vol_data, vol_results, vol_logs):
        os.makedirs(d, exist_ok=True)

    n_epochs = epochs or _epochs(env)
    cmd = (["python", "synther/online/online_cond.py", "--env", env] + METHODS[method]
           + [f"redq_sac.seed = {seed}", f"redq_sac.epochs = {n_epochs}",
              "--log_dir", log_name, "--results_folder", local_results, "--device", "cuda"])

    def sync(final=False):
        if os.path.isdir(local_log_dir):
            shutil.copytree(local_log_dir, vol_data, dirs_exist_ok=True)
        if os.path.isdir(local_results):
            for f in os.listdir(local_results):        # only the small diagnostic dumps, not model checkpoints
                if f.startswith("samples_t") and f.endswith(".npz") and not os.path.exists(os.path.join(vol_results, f)):
                    shutil.copy2(os.path.join(local_results, f), vol_results)
        if os.path.exists(local_stdout):
            shutil.copy2(local_stdout, os.path.join(vol_logs, f"{run}.log"))
        vol.commit()

    start = time.time()
    print(f"[{run}] {' '.join(cmd)}", flush=True)
    with open(local_stdout, "w") as out:
        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT)
        last = time.time()
        while proc.poll() is None:
            time.sleep(10)
            if time.time() - last > SYNC_EVERY:
                sync()
                last = time.time()
    code = proc.returncode
    info = dict(run=run, tag=tag, start=start, end=time.time(), seconds=round(time.time() - start),
                exit_code=code, gpu=GPU, epochs=n_epochs)
    with open(os.path.join(vol_logs, f"{run}.json"), "w") as f:
        json.dump(info, f)
    sync(final=True)
    tail = open(local_stdout).read()[-3000:]
    info["tail"] = tail
    print(f"[{run}] exit {code} after {info['seconds']}s\n{tail[-1500:]}", flush=True)
    return info


def _report(calls):
    for c in calls:
        try:
            r = c.get()
            status = "OK  " if r["exit_code"] == 0 else "FAIL"
            print(f"{status} {r['run']:<45} {r['seconds'] / 60:6.1f} min")
            if r["exit_code"] != 0:
                print(r["tail"][-1500:])
        except Exception as e:  # container crash / timeout
            print(f"ERROR {e}")


@app.local_entrypoint()
def sanity():
    """Short SAC run (env works?) + 6-epoch PGR run (diffusion retrain + sample dump work? how long?)."""
    calls = [
        run_one.spawn("pointmaze-umaze", "sac_utd1", 99, "sanity", 3),
        run_one.spawn("pointmaze-umaze", "pgr_curiosity", 99, "sanity", 6),
    ]
    _report(calls)
    print("\nIf both are OK: check that the PGR log mentions 'Saved diagnostic samples', then launch "
          "`modal run --detach modal_midpoint.py::grid`.\n"
          "Rough full-run estimate: PGR UMaze (30 epochs) ~ 5-6x the 6-epoch time; Medium (50) ~ 9-10x.")


@app.local_entrypoint()
def grid(envs: str = "", methods: str = "", seeds: str = "", tag: str = "midpoint", epochs: int = 0):
    """Default: the 28-run sprint grid. Or pass e.g. --envs pointmaze-large --methods sac_utd10,pgr_curiosity --seeds 0,1"""
    if envs or methods or seeds:
        jobs = [(e, m, int(s))
                for e in (envs or "pointmaze-umaze").split(",")
                for m in (methods or ",".join(METHODS)).split(",")
                for s in (seeds or "0,1,2").split(",")]
    else:
        jobs = SPRINT
    print(f"Launching {len(jobs)} runs (tag={tag}, gpu={GPU}). Results stream to volume '{APP_NAME}'.")
    calls = [run_one.spawn(e, m, s, tag, epochs) for e, m, s in jobs]
    _report(calls)
