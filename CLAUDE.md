# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code for **Prioritized Generative Replay (PGR)** (Wang et al., ICLR 2025), built on SynthER and REDQ. Online SAC/REDQ trains on a mix of real transitions and transitions sampled from a conditional diffusion model, where the conditioning signal is a "relevance" score (ICM curiosity). This fork has been ported to a modern stack (Python 3.10+, `gymnasium`, official `mujoco`/`dm_control`) and adds a PointMaze course-project experiment ("midpoint", see `MIDPOINT.md`).

## Setup and commands

On the local Windows machine, the `pgr` conda env (Python 3.11, CUDA torch) is already set up: `conda activate pgr`. Scripts are bash; run them from Git Bash.

```bash
git submodule update --init --recursive   # synther/REDQ is a submodule; required
pip install -e . gymnasium-robotics matplotlib   # installs `synther` and the submodule as package `redq`; matplotlib for scripts/
bash scripts/smoke_test.sh                # ~1-2 min CPU end-to-end check (SAC + diffusion train + sample); there is no unit-test suite
```

Single run (all hyperparameters come from gin; override with `--gin_params`):
```bash
python synther/online/online_cond.py --env cheetah-run-v0 \
  --gin_config_files config/online/sac_cond_synther_dmc.gin \
  --gin_params 'redq_sac.cond_top_frac = 0.25' 'redq_sac.epochs = 5' \
  --log_dir my_run --results_folder results/my_run [--device cpu|cuda|mps]
```

Final experiments (tag `v2`, plan in `docs/PLAN.md`, log in `docs/WORKLOG.md`) run on Modal through `modal_sweep.py`:
```bash
modal run modal_sweep.py::check                         # tiny run of every method on Modal's image
modal run --detach modal_sweep.py::wave --name w1       # presets w0..w3 in WAVES; finished runs are skipped
modal volume get --force pgr-sweep / modal_out/sweep
python scripts/analyze.py --data_root modal_out/sweep/data synther/REDQ/data --tag v2 --out figures/sweep
python scripts/diagnose_samples.py --results_root modal_out/sweep/results --tag v2 --out figures/sweep --last_only
```
`modal_sweep.py::METHODS` is the single list of methods (gin file + overrides); `scripts/run_midpoint.sh` mirrors it
for local runs.

Earlier mid-point grid (methods `sac_utd1`, `sac_utd10`, `synther`, `pgr_curiosity`):
```bash
ENVS=pointmaze-umaze METHODS="sac_utd10 pgr_curiosity" SEEDS="0 1" PARALLEL=2 bash scripts/run_midpoint.sh   # DRY_RUN=1 to print commands; reruns skip runs with a .done marker
modal run modal_midpoint.py::sanity            # cloud runs on Modal; ::grid for the full sprint
modal volume get pgr-midpoint / modal_out
python scripts/plot_midpoint.py   --data_root modal_out/data    --out figures/midpoint
python scripts/diagnose_samples.py --results_root modal_out/results --out figures/midpoint
```
Method definitions (gin file + overrides) are duplicated in `scripts/run_midpoint.sh`, `modal_sweep.py` and the older `modal_midpoint.py`; keep them in sync.

## Architecture

- **Entry point / main loop**: `synther/online/online_cond.py::redq_sac` (gin-configurable). Each env step: agent acts, stores the transition, does `utd_ratio` updates. Every `retrain_diffusion_every` steps (if `disable_diffusion=False`) it trains a **fresh** diffusion model from scratch on the real replay buffer, samples `num_samples` synthetic transitions, and replaces the agent's diffusion buffer. Note `redq_sac` reads the module-global `args.results_folder`, so it only works when launched as a script.
- **Agent**: `synther/online/redq_rlpd_agent.py::REDQRLPDCondAgent` subclasses REDQ's `REDQSACAgent`. `sample_data` mixes real and synthetic batches by `diffusion_sample_ratio` (falls back to real-only until the diffusion buffer is large enough). It also owns the curiosity net (`Curiosity` in `conditional_nets.py`), updated once per env step on real data only. With `per=True` it samples the real buffer by TD-error priority (`synther/online/per.py`) and weights the Q loss; real-data-only.
- **Relevance**: `synther/online/relevance.py::Relevance` scores real transitions (`redq_sac.relevance` = `curiosity` | `td_error` | `reward` | `curiosity_penalized` | `constant`); `CondDistri` conditions on its top `cond_top_frac`. `ForwardEnsemble` (dynamics ensemble) backs `curiosity_penalized` and the post-hoc filter `redq_sac.filter_frac`.
- **Diffusion**: `synther/diffusion/`. `utils.construct_diffusion_model` builds an `ElucidatedDiffusion` (EDM) around `ResidualMLPDenoiser` with classifier-free-guidance dropout. `REDQCondTrainer.train_from_redq_buffer` builds a `CondDistri` (scores the whole buffer with the curiosity net, conditions on the top `cond_top_frac`) and trains. `CondDiffusionGenerator.sample(cfg_scale=...)` generates; `cfg_scale = 0` means unconditional (= SynthER baseline). Transition vector layout is `[obs, act, rew, next_obs(, terminal)]`; reward dim is skipped from normalization when `skip_reward_norm`.
- **Evaluation**: `online_cond.evaluate` logs `TestSuccess` (fraction of test episodes that reached the goal). For `-rs` mazes the test env is the fixed-start version (`eval_fixed_start`), so success means navigating from the start cell.
- **Environments**: `synther/online/dmc_env.py::make_env` routes `pointmaze-*` to the maze module, `<domain>-<task>-v0` to a `DMCEnv` gymnasium wrapper around `dm_control`, otherwise `gymnasium.make`. `LegacyStepAPI` adapts gymnasium envs to the old 4-tuple `step` / `env.seed` API that REDQ expects. PointMaze envs (`synther/online/maze_env.py`) have fixed start/goal, `continuing_task=True` (no terminals, so `modelled_terminals = False`), obs `[x, y, vx, vy]`, and variants `-dense` and `-rs` (random start). Sparse-maze return > 0 means the goal was reached.
- **Devices**: `synther/device.py` is the only place that picks the torch device (`--device` / `SYNTHER_DEVICE`; auto never picks `mps`). The SAC agent and the `accelerate`-based diffusion trainer must agree.
- **Configs**: `config/online/sac.gin` (base SAC) → `sac_cond_synther_dmc.gin` (PGR on DMC, UTD 20) → `sac_cond_synther_pointmaze.gin` (compute-reduced diffusion, UTD 10, `dump_samples = True`). `sac_pointmaze.gin` is the real-data-only baseline; its UTD must match the generative method being compared. `config/resmlp_*.gin` are offline-SynthER leftovers using `Trainer`/`SimpleDiffusionGenerator`, not used by the online code.

## Outputs

- Training curves: `synther/REDQ/data/<env>/<env>_s<log_dir>/progress.txt` (REDQ's `EpochLogger`; `TestEpRet` is the eval metric).
- Diffusion artifacts: `--results_folder` (checkpoints, `irews_buf-*.npy`, and `samples_t<step>.npz` dumps when `dump_samples`, which `diagnose_samples.py` reads).
- `run_midpoint.sh` stdout/timing: `logs/<TAG>/`. Modal downloads land in `modal_out/` (committed, mirrors the data/results layout).
- `midpoint_dropin.patch` is a historical patch of the midpoint changes, already applied in this branch.

## Known gotchas

- `epochs`/`steps_per_epoch` short runs: `EpRet` must be logged every epoch, so `steps_per_epoch` must be at least the maze's episode length (300/600/800).
- `synther/online/maze_env.py` is the current maze module; `maze_env_old.py` (no `-rs` support) is unused. Import it as `synther.online...`, never `pgr.synther...`.
- REDQ's logger crashes (`inhomogeneous shape` on `Q1Vals`) if `start_steps` is not a multiple of `steps_per_epoch`, because one epoch then mixes no-update and update steps. Keep it aligned when shortening runs.
- Simulation uses MuJoCo 3.x, so numbers may differ slightly from the paper (MuJoCo 2.2). On Apple Silicon use a native arm64 Python.
