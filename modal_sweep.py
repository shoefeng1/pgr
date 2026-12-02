"""Experiment sweeps on Modal: one container per (env, method, seed), all in parallel.

From the repo root:

    modal run modal_sweep.py::check                       # ~10 min: one tiny run per method family
    modal run --detach modal_sweep.py::wave --name w1     # launch a preset (see WAVES); skips finished runs
    modal run --detach modal_sweep.py::wave --envs pointmaze-medium-rs --methods pgr_td --seeds 0,1,2
    modal run --detach modal_sweep.py::wave --name w1 --dry-run   # only print what would launch
    modal volume get --force pgr-sweep / modal_out/sweep  # download (safe to repeat while runs are going)
    python scripts/analyze.py --data_root modal_out/sweep/data --out figures/sweep

Methods without diffusion run in CPU-only containers (cheaper, and not counted against the GPU limit).

Volume layout (pgr-sweep), the same layout the analysis scripts read:
    data/<env>/<env>_s<tag>__<method>__s<seed>/progress.txt
    results/<tag>/<env>/<method>__s<seed>/samples_t*.npz
    logs/<tag>/<env>__<method>__s<seed>.log / .json     (stdout; start/end/seconds/exit code)
"""
import json
import os
import shutil
import subprocess
import time

import modal

APP_NAME = "pgr-sweep"
TAG = "v2"
GPU = os.environ.get("PGR_GPU", "L4")
TIMEOUT_H = 12
SYNC_EVERY = 300

EPOCHS = {"pointmaze-umaze": 30, "pointmaze-medium": 50, "pointmaze-large": 80}   # x 1000 env steps

SAC = "config/online/sac_pointmaze.gin"
GEN = "config/online/sac_cond_synther_pointmaze.gin"
# method -> (gin file, gin overrides, needs GPU)
METHODS = {
    "sac_utd1":       (SAC, ["redq_sac.utd_ratio = 1"], False),
    "sac_utd10":      (SAC, ["redq_sac.utd_ratio = 10"], False),
    "per_utd10":      (SAC, ["redq_sac.utd_ratio = 10", "redq_sac.per = True"], False),
    "synther":        (GEN, ["redq_sac.cfg_scale = 0.0"], True),
    "pgr_curiosity":  (GEN, [], True),
    "pgr_td":         (GEN, ["redq_sac.relevance = 'td_error'"], True),
    "pgr_reward":     (GEN, ["redq_sac.relevance = 'reward'"], True),
    "pgr_penalized":  (GEN, ["redq_sac.relevance = 'curiosity_penalized'"], True),
    "pgr_filter":     (GEN, ["redq_sac.filter_frac = 0.2"], True),
    # Dec 1 follow-ups (docs/PLAN.md, "Follow-up wave w5"): definitions frozen before running
    "pgr_valid":      (GEN, ["redq_sac.filter_frac = 0.2", "redq_sac.filter_mode = 'validity'",
                             "redq_sac.validity_dims = [0, 1]"], True),
    "pgr_pathfront":  (GEN, ["redq_sac.relevance = 'path_frontier'"], True),
    "pgr_rtg":        (GEN, ["redq_sac.relevance = 'return_to_go'"], True),
    "pgr_long":       (GEN, ["REDQCondTrainer.train_num_steps = 50000"], True),
}

S5 = (0, 1, 2, 3, 4)
S3 = (0, 1, 2)
S2 = (0, 1)
WAVES = {
    # W0 calibration: is each (difficulty x sparsity) setting neither 0% nor 100% for SAC?
    "w0": [(f"pointmaze-{z}{d}-rs", "sac_utd10", s)
           for z in ("umaze", "medium", "large") for d in ("", "-dense") for s in S2],
    # W1 = E1 + E2 on medium, sparse, random start (5 seeds)
    "w1": [("pointmaze-medium-rs", m, s)
           for m in ("sac_utd1", "sac_utd10", "per_utd10", "synther", "pgr_curiosity", "pgr_td", "pgr_reward")
           for s in S5],
    # W2 = E3 core: difficulty x sparsity for the methods that don't depend on E2's outcome
    "w2": [(f"pointmaze-{z}{d}-rs", m, s)
           for z, d in (("umaze", ""), ("umaze", "-dense"), ("medium", "-dense"), ("large", ""), ("large", "-dense"))
           for m in ("sac_utd10", "synther", "pgr_curiosity") for s in S3],
    # W3 = Step 4 (new relevance functions), on the E1/E2 setting so it compares directly with W1
    # (the pilot showed ensemble disagreement is only weakly informative, so the large maze was not added)
    "w3": [("pointmaze-medium-rs", m, s) for m in ("pgr_penalized", "pgr_filter") for s in S5],
    # W4 = seeds 5-9 on the E1/E2 setting for the methods whose AUC intervals overlapped at 5 seeds
    "w4": [("pointmaze-medium-rs", m, s)
           for m in ("sac_utd10", "synther", "pgr_curiosity", "pgr_td", "pgr_reward") for s in range(5, 10)],
    # W5 = three follow-up ideas (docs/PLAN.md). w5a: small, quick, reportable on its own (medium maze, 3 seeds,
    # compared with the existing 10 seeds of pgr_curiosity / sac_utd10).
    "w5a": [("pointmaze-medium-rs", m, s) for m in ("pgr_valid", "pgr_pathfront", "pgr_long") for s in S3],
    # w5b: the large mazes, where each idea is supposed to matter. path_frontier uses held-out seeds 3-5 with
    # its baselines rerun on the same seeds; validity filter / long training compare with the E3 seeds 0-2.
    "w5b": ([("pointmaze-large-rs", m, s) for m in ("pgr_pathfront", "pgr_curiosity", "sac_utd10") for s in (3, 4, 5)]
            + [("pointmaze-large-dense-rs", m, s) for m in ("pgr_valid", "pgr_long") for s in S3]),
}

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libegl1", "libglib2.0-0")
    .add_local_dir(
        ".", remote_path="/root/pgr", copy=True,
        ignore=[".git", ".venv", "**/.venv", "**/__pycache__", "results", "logs", "figures", "modal_out", "docs",
                "synther/REDQ/data", "**/*.egg-info"],
    )
    .run_commands("cd /root/pgr && pip install -e . gymnasium-robotics")
    .env({"MUJOCO_GL": "egl", "PYTHONUNBUFFERED": "1"})
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(APP_NAME, create_if_missing=True)


def epochs_for(env):
    for prefix, n in EPOCHS.items():
        if env.startswith(prefix):
            return n
    return 50


def _run(env, method, seed, tag, epochs, device, extra):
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

    # Never run the same (env, method, seed) twice: a relaunched or restarted orchestrator must not overwrite
    # a finished run, or a copy that another call is still running. A preemption retry of THIS call keeps the
    # same function-call id, so it is allowed to continue.
    vol.reload()
    done_json = os.path.join(vol_logs, f"{run}.json")
    if tag != "check" and os.path.exists(done_json):   # `check` is a code test: always rerun it
        with open(done_json) as f:
            prev = json.load(f)
        if prev.get("exit_code") == 0:
            print(f"[{run}] already finished cleanly; skipping", flush=True)
            return dict(prev, skipped="already finished", tail="")
    me = modal.current_function_call_id() or ""
    claim = os.path.join(vol_logs, f"{run}.claim")
    if tag != "check" and os.path.exists(claim):
        with open(claim) as f:
            owner = json.load(f)
        if owner.get("call_id") != me and time.time() - owner.get("time", 0) < TIMEOUT_H * 3600:
            print(f"[{run}] already being run by call {owner.get('call_id')}; skipping", flush=True)
            return dict(run=run, tag=tag, exit_code=0, seconds=0, skipped="running elsewhere", tail="")
    os.makedirs(vol_logs, exist_ok=True)
    with open(claim, "w") as f:
        json.dump(dict(call_id=me, time=time.time()), f)
    vol.commit()

    for d in (local_results, vol_data, vol_results, vol_logs):
        os.makedirs(d, exist_ok=True)

    gin_file, params, _ = METHODS[method]
    n_epochs = epochs or epochs_for(env)
    cmd = (["python", "synther/online/online_cond.py", "--env", env, "--gin_config_files", gin_file,
            "--gin_params", *params, f"redq_sac.seed = {seed}", f"redq_sac.epochs = {n_epochs}", *extra,
            "--log_dir", log_name, "--results_folder", local_results, "--device", device])

    copied = set()   # dumps copied by THIS attempt: after a preemption restart, the new attempt's dumps
                     # overwrite the killed attempt's (progress.txt is rewritten from scratch anyway)

    def sync():
        if os.path.isdir(local_log_dir):
            shutil.copytree(local_log_dir, vol_data, dirs_exist_ok=True)
        if os.path.isdir(local_results):
            for f in os.listdir(local_results):        # only the small diagnostic dumps, not model checkpoints
                if f.startswith("samples_t") and f.endswith(".npz") and f not in copied:
                    shutil.copy2(os.path.join(local_results, f), vol_results)
                    copied.add(f)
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
    info = dict(run=run, tag=tag, start=start, end=time.time(), seconds=round(time.time() - start),
                exit_code=proc.returncode, device=device, epochs=n_epochs, cmd=cmd)
    with open(os.path.join(vol_logs, f"{run}.json"), "w") as f:
        json.dump(info, f)
    sync()
    info["tail"] = open(local_stdout).read()[-3000:]
    return info


@app.function(gpu=GPU, volumes={"/vol": vol}, timeout=TIMEOUT_H * 3600)
def run_gpu(env: str, method: str, seed: int, tag: str = TAG, epochs: int = 0, extra: list = ()) -> dict:
    return _run(env, method, seed, tag, epochs, "cuda", list(extra))


# Non-preemptible (3x CPU/memory price, ~$0.75/h): preempted runs restart from scratch, which cost more wall-clock
# time than money. Modal does not offer this for GPU functions; those simply restart if preempted.
@app.function(cpu=4.0, memory=8192, volumes={"/vol": vol}, timeout=TIMEOUT_H * 3600, nonpreemptible=True)
def run_cpu(env: str, method: str, seed: int, tag: str = TAG, epochs: int = 0, extra: list = ()) -> dict:
    import torch
    torch.set_num_threads(4)
    return _run(env, method, seed, tag, epochs, "cpu", list(extra))


def _finished_runs(tag):
    d = f"/vol/logs/{tag}"
    done = []
    for f in os.listdir(d) if os.path.isdir(d) else []:
        if f.endswith(".json"):
            info = json.load(open(os.path.join(d, f)))
            if info.get("exit_code") == 0:
                done.append(info["run"])
    return done


@app.function(volumes={"/vol": vol})
def finished(tag: str) -> list:
    """Runs of this tag that already exited 0 (relaunching a wave skips them)."""
    vol.reload()
    return _finished_runs(tag)


# nonpreemptible: a preempted orchestrator restarts from the top and would spawn the whole wave again
# (this happened to w5a); 0.25 CPU at the 3x rate is a few cents a day.
@app.function(volumes={"/vol": vol}, timeout=24 * 3600, cpu=0.25, memory=512, nonpreemptible=True)
def orchestrate(jobs: list, tag: str = TAG, epochs: int = 0, extra: list = ()) -> str:
    """Runs remotely and owns the whole wave. With `modal run --detach`, only the LAST function triggered by the
    local entrypoint survives a local disconnect, so the wave is spawned from here, not from the laptop."""
    vol.reload()
    done = set(_finished_runs(tag))
    todo = [tuple(j) for j in jobs if f"{j[0]}__{j[1]}__s{j[2]}" not in done]
    print(f"{len(jobs)} requested, {len(jobs) - len(todo)} already finished, launching {len(todo)}", flush=True)
    report = _launch(todo, tag, epochs, extra)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    vol.reload()
    os.makedirs(f"/vol/logs/{tag}", exist_ok=True)
    with open(f"/vol/logs/{tag}/orchestrator_{stamp}.txt", "w") as f:
        f.write(report)
    vol.commit()
    return report


def _launch(jobs, tag, epochs=0, extra=()):
    calls = []
    for env, method, seed in jobs:
        fn = run_gpu if METHODS[method][2] else run_cpu
        calls.append(fn.spawn(env, method, seed, tag, epochs, list(extra)))
    lines = []
    for job, c in zip(jobs, calls):
        try:
            r = c.get()
            status = "SKIP" if r.get("skipped") else ("OK  " if r["exit_code"] == 0 else "FAIL")
            lines.append(f"{status} {r['run']:<50} {r['seconds'] / 60:6.1f} min {r.get('skipped', '')}")
            if r["exit_code"] != 0:
                lines.append(r["tail"][-1500:])
        except Exception as e:  # container crash / timeout
            lines.append(f"ERROR {job}: {e}")
        print(lines[-1], flush=True)
    return "\n".join(lines) + "\n"


@app.local_entrypoint()
def check():
    """Tiny runs of every code path (SAC, PER, unguided, each relevance, filter) on Modal's image."""
    tiny = ["redq_sac.steps_per_epoch = 300", "redq_sac.start_steps = 300", "redq_sac.retrain_diffusion_every = 600",
            "redq_sac.num_samples = 1000", "redq_sac.n_evals_per_epoch = 1", "REDQCondTrainer.train_num_steps = 50",
            "CondDiffusionGenerator.sample_batch_size = 1000", "CondDiffusionGenerator.num_sample_steps = 8",
            "redq_sac.ensemble_steps = 50"]
    jobs = [("pointmaze-umaze-rs", m, 99) for m in METHODS]
    print(f"Checking {len(jobs)} methods (tag=check)")
    print(_launch(jobs, "check", epochs=3, extra=tiny))


@app.local_entrypoint()
def wave(name: str = "", envs: str = "", methods: str = "", seeds: str = "", tag: str = TAG,
         epochs: int = 0, dry_run: bool = False):
    """A preset (--name w0|w1|w2|w3, comma-separated to combine) or an explicit grid."""
    jobs = []
    for n in filter(None, name.split(",")):
        jobs += WAVES[n]
    if envs or methods or seeds:
        jobs += [(e, m, int(s)) for e in envs.split(",") for m in methods.split(",") for s in seeds.split(",")]
    jobs = list(dict.fromkeys(jobs))
    unknown = {m for _, m, _ in jobs} - set(METHODS)
    if unknown:
        raise SystemExit(f"Unknown methods: {unknown}")
    if dry_run:
        done = set(finished.remote(tag))
        todo = [j for j in jobs if f"{j[0]}__{j[1]}__s{j[2]}" not in done]
        n_gpu = sum(METHODS[m][2] for _, m, _ in todo)
        print(f"{len(jobs)} runs requested, {len(jobs) - len(todo)} already finished, would launch {len(todo)} "
              f"({n_gpu} GPU, {len(todo) - n_gpu} CPU), tag={tag}")
        for j in todo:
            print("  ", *j)
        return
    # Hand the wave to a remote orchestrator and return: with --detach it keeps running if this machine sleeps.
    call = orchestrate.spawn([list(j) for j in jobs], tag, epochs)
    print(f"{len(jobs)} runs handed to orchestrator (call {call.object_id}), tag={tag}. "
          f"Its report is written to logs/{tag}/orchestrator_<time>.txt on the volume.")
    call.get()
