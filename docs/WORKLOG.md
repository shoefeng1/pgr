# Worklog

Newest entries at the bottom. Times are local (ET). Plan: `docs/PLAN.md`.

## 2026-11-30

- Fixed the broken maze import (`pgr.synther.online.maze_env_old` → `synther.online.maze_env`) in
  `synther/online/dmc_env.py` and `scripts/diagnose_samples.py`. `-rs` envs now work.
- Set up the local `pgr` conda env (Python 3.11, torch 2.6 + CUDA, RTX 3070 Ti). Initialized the REDQ submodule.
  Smoke test passes; a 2-epoch `pointmaze-umaze-rs` SAC run completes.
- Added `CLAUDE.md` (repo guide for Claude Code).
- Read `docs/outline.md` and `docs/DRL Project.pdf`. Wrote `docs/PLAN.md`.
- Installed `modal` (1.6.4) and `rliable` in the `pgr` env. Modal has no token on this machine yet; waiting on
  `modal token new`.
- **A1 done** Fixed-start evaluation for `-rs` envs (`redq_sac.eval_fixed_start = True`, default) and a new
  `TestSuccess` column (fraction of test episodes where `info["success"]` fired). `online_cond.py`.
- **A2 done** `synther/online/relevance.py`: `curiosity`, `td_error`, `reward`, `constant`, `curiosity_penalized`.
  Selected with `redq_sac.relevance`. `CondDistri` now takes any scoring function instead of the curiosity net.
  Also fixed: the condition normalizer (and `sample_uncond`) used the whole 1M-slot buffer, mostly unfilled zeros;
  now only the filled part.
- **A3 done** PER (`synther/online/per.py`, sum tree, α 0.6, β 0.4 → 1 over 100k updates, IS-weighted Q loss,
  TD-error priorities). `redq_sac.per = True`, real-data-only. Sampling frequencies checked against priorities.
- **A7 (code) done** `ForwardEnsemble` (5 MLPs, Δs from (s, a), bootstrap batches). `redq_sac.filter_frac` drops the
  most-uncertain synthetic transitions; `relevance = 'curiosity_penalized'` uses z(curiosity) − λ z(disagreement).
  Dumps now also save `relevance`, `kept`, `syn_disagreement`.
- Fixed an original bug: the loop that stores synthetic samples reused `o`, overwriting the agent's current
  observation after every retrain.
- Local tiny-run checks pass for curiosity, td_error, reward, curiosity_penalized, filter 0.2, and PER.
  Note: starting several PointMaze processes in the same instant on one machine can collide on
  Gymnasium-Robotics' timestamp-named temp XML. Not an issue on Modal (one container per run).
- **A4 done** `modal_sweep.py`: method registry (9 methods), wave presets `w0`–`w3`, CPU containers for
  no-diffusion methods, GPU (L4) for generative ones, volume `pgr-sweep`, tag `v2`, skips runs that already exited 0.
  `scripts/run_midpoint.sh` (local runner) now knows the same methods and staggers job starts.
- **A5 done** `scripts/analyze.py`: success-rate IQM with 95% bootstrap CIs over seeds, AUC, steps to 50%, gain
  heatmap over SAC-UTD10, curve groups e1e2 / e3 / step4. rliable's `arch` dependency is broken against the
  installed pandas, so IQM (`trim_mean` 0.25) and the seed bootstrap are implemented directly. Checked on
  fabricated data in the scratchpad (layout only; not used anywhere).
- **A6 done** Dynamics error in `scripts/diagnose_samples.py`: sets the MuJoCo point to the generated (s, a),
  steps once, compares with the generated s′ (replaying a real transition reproduces it to 1e-7).
  Also `dyn_bad_pct` (> 0.1) and ρ(disagreement, error) for runs that save ensemble disagreement.
- **Finding (existing UMaze-rs dumps, last retrain, 2 seeds):** curiosity-guided PGR generates 1.6% rewarded
  transitions vs 48% in the real buffer and 34% for unguided SynthER. Curiosity is low where the agent has
  spent time (the goal region, once found), so guidance steers generation away from reward. Dynamics error is
  small for both (0.01–0.02 in xy). This motivates E2 (reward / TD-error relevance) directly.
- **W0 started locally** (17:10): SAC-UTD10 × {umaze, medium, large}-rs × {sparse, dense} × 2 seeds, tag `v2`,
  4 at a time on the local GPU. Modal still not logged in.
- 17:58 Modal logged in (personal workspace). Billing this month before any new runs: $18.88 metered, all
  covered by credits ($0 billed), likely the Starter plan's $30/month, so ~$11 left today and a reset on Dec 1.
  Rates: L4 $0.80/h, CPU $0.047/core/h (a 4-core, 8 GB container ≈ $0.25/h).
- 18:00 Launched `modal_sweep.py::check` (9 methods × 3 tiny epochs). Local W0: large mazes at 24k/80k steps,
  0% success so far; the 8 medium/umaze W0 jobs were removed from the local queue (they will run on Modal CPU).
- User: $261 of Modal credits available. Target: stay well under it (plan estimate $100–150), staged launches.
- 18:20 Modal `check` passed: all 9 methods OK on Modal's image (CPU and L4/cuda). Measured ~7–9 ms per gradient
  update on both CPU (4 cores) and L4. Projection: medium run ≈ 1.2 h (SAC on CPU ≈ $0.30, PGR on L4 ≈ $1.00);
  large ≈ 2 h ($0.50 / $1.70). Whole plan W1–W3 ≈ $90.
- 18:25 Launched (detached) the **W1 pilot** (medium-rs, seed 0, all 7 W1 methods; 4 GPU + 3 CPU) and the
  **W0 calibration** on Modal CPU (SAC-UTD10, medium/umaze × sparse/dense × 2 seeds, minus the pilot's overlap).
  ≈ $7 total. Go/no-go for W1 seeds 1–4: SAC non-zero success on medium-rs, sane synthetic data
  (walls %, reward-relevance actually produces rewarded transitions), timings as projected.
  Gotcha: in Git Bash, `modal volume get pgr-sweep /` needs `MSYS_NO_PATHCONV=1` (otherwise `/` becomes a Windows path).
- 18:30 **Pilot readout at ~20–26k of 50k steps (medium-rs, seed 0)**, success over the last 3 evals:
  SAC-UTD10 0.27 / 0.40 (s0 / s1, peak 0.8–1.0), **PGR-TD 0.93** (synthetic 12.5% rewarded vs 5.0% real),
  SynthER 0.33, PGR-curiosity 0.07, PGR-reward / PER / SAC-UTD1 0.00 (PGR-reward had no reward in its buffer yet
  at its 15k retrain). Synthetic states in walls 3–6%, hallucinated rewards ≤ 1.4%. ~1 h per medium run.
  Calibration: UMaze sparse and dense are saturated for SAC (1.0 by ~20k steps). Medium-dense: high return but
  0 success (the dense reward lets the agent park near the goal without entering the 0.45 radius).
- 18:35 Local large-maze W0 runs had stalled (1–2 epochs in 30 min, laptop sleep/throttle). Stopped them,
  archived their partial logs to `logs/v2/local_stopped/`, relaunched the 4 large W0 runs on Modal CPU (≈ $2).
  Decision: no more local experiment runs.
- 19:05 **Preemption.** Modal preempted several containers ("Container terminated due to preemption ... restarted
  with the same input"); a restart reruns from scratch (`progress.txt` is rewritten, so curves stay consistent).
  Modal docs: `nonpreemptible=True` is CPU-only, at 3× the CPU/memory price. Changes in `modal_sweep.py`:
  CPU runs are now non-preemptible (~$0.75/h); GPU runs still restart if preempted. Also fixed: a restarted
  attempt now overwrites the killed attempt's `samples_t*.npz` dumps (they were skipped before).
- 19:05 **Pilot final (medium-rs, seed 0)**, success over the last 3 evals: PGR-curiosity 1.00 (0.07 at 26k),
  PGR-TD 1.00 (0.93 already at 25k), SAC-UTD10 1.00 (at 44k), SynthER 0.80 (at 38k), PGR-reward 0.60 (at 38k),
  PER 0.47 (at 36k), SAC-UTD1 0.00 (peak 0.8). Most methods saturate by 50k, so the comparison is about speed
  (AUC, steps to 50%). PGR-reward: **10% of its synthetic transitions carry a hallucinated goal reward**
  (vs ≤ 1.4% for the others), and 31% of its synthetic transitions are rewarded vs 7.8% real.
  **Go** for W1 seeds 1–4.
- 19:10 Launched W1 seeds 1–4 (27 runs; `sac_utd10` s1 was already running as calibration): 16 GPU + 11 CPU,
  ≈ $27. Spend committed so far ≈ $40.
- 19:15 Launched Step-4 pilot: pgr_penalized + pgr_filter on medium-rs seed 0 (2 GPU, ≈ $2). Check: ρ(disagreement, simulator error) > 0, and success not worse than PGR-curiosity.
- 19:50 **Status.** W1: GPU concurrency appears capped at 10 per workspace, so `pgr_td` and `pgr_reward` s1–4
  are queued behind the running GPU runs (they start as GPUs free up). Large-maze calibration: SAC-UTD10 **0% success at
  45–52k of 80k** (sparse and dense; dense peaked at 1.0 once). Decision on large deferred until the runs finish.
- 19:55 **Step-4 pilot diagnostics (medium-rs s0, retrains 5k–20k):** one-step dynamics error vs simulator is
  0.020–0.030 in xy, i.e. **2–3× a typical real step (median |Δxy| ≈ 0.01)**. Transitions with error > 0.1:
  ~1% for curiosity-guided runs vs ~0.1% for unguided SynthER (guidance → ~10× more broken transitions).
  Ensemble disagreement is only weakly informative: ρ(disagreement, error) = +0.06 to +0.21; in-wall rate in the
  top-20% disagreement is 1.2–3× the rest (ρ ≈ +0.03 to +0.07). Expect small effects from filter/penalty.
  Added `dyn_err_rel` (error / median real step) to `diagnose_samples.py`.
- 20:05 Pilot + calibration launches finished: 13 OK, **1 FAIL: `per_utd10` s0** (IndexError in the sum tree at
  ~48.6k steps). Bug: `SumTree` assumed a power-of-two capacity; with 1e6 leaves, leaves sit at two depths and the
  vectorized descent overran once the buffer held > 48,576 transitions. Every PER run crashes just before the end
  of a 50k run; sampling before that point was correct. Fix: round capacity up to 2^20. Verified at 60k entries
  with capacity 1e6 (indices in range; hi/lo sampling ratio 3.45 vs expected 3.41).
  Plan: let the in-flight PER s1–s4 fail (they share an app with PGR runs), then relaunch all 5 PER seeds (≈ $4.50).
- 20:30 **Large-maze calibration (SAC-UTD10, ~75–80k of 80k):** sparse s0 / s1 success 0.53 / 0.00, dense 0.00 / 0.67
  (all peaked at 1.0 except sparse s1). Hard but learnable, high variance → keep large in E3.
  All 5 PER runs failed with the sum-tree bug, as predicted.
- 20:35 W1 (medium-rs) at 49k for most methods: final success PGR-curiosity 1.00 on all 5 seeds; SynthER
  0.73–1.00; SAC-UTD10 0.00–1.00; SAC-UTD1 mostly 0. PGR-TD / PGR-reward s1–4 started late (GPU cap).
- 20:38 Launched PER s0–4 (fixed) and W2 SAC-UTD10 seed 2 for the 5 E3 settings (seeds 0–1 come from calibration).
- 20:40 Modal warned that with `--detach`, only the LAST function triggered by the local entrypoint survives a
  local disconnect. My launcher spawned every run from the laptop, so a laptop sleep could kill in-flight runs.
  Added a remote `orchestrate` function (0.25 CPU) that spawns and awaits the whole wave; `wave` now hands the
  job list to it. Tested: killed the local client mid-run (tag `orchtest`); the run finished and the orchestrator
  wrote its report to the volume. Stopped the two not-yet-started launches (0 tasks) and relaunched via the
  orchestrator: **W2 generative** (SynthER + PGR-curiosity × umaze, umaze-dense, medium-dense, large, large-dense
  × 3 seeds = 30 GPU) and **Step-4 seeds 1–4** (filter + penalized on medium-rs, 8 GPU).
  Older launches (W1, PER, W2-SAC, Step-4 s0, large calibration) still depend on their local clients; they finish
  within ~2 h.
- 20:50 **Spend so far: $32.52** (Nov $6.02 after my start + Dec $26.50; Modal bills in UTC). Projected total
  with everything launched ≈ $90–100.
- 21:05 `analyze.py` checked on the real (partial) W1 data. Changes: in-progress runs are dropped by default
  (`--include_partial` keeps them; previously one early seed truncated a whole method's curve), curve groups only
  plot their own mazes (e1e2/step4 = medium-rs), curves show a 3-eval running mean (tables use raw values), legend
  no longer overlaps titles. Provisional medium-rs (complete runs only): PGR-curiosity final 1.00 [1.00, 1.00],
  AUC 0.58 (n=4); SynthER 0.92, AUC 0.31 (n=4); SAC-UTD10 0.72 [0.25, 0.97], AUC 0.39 (n=5); SAC-UTD1 0.03.
  Gotcha: conda's `cygpath` (first on PATH in this env) maps temp paths into `anaconda3/Library/c/...`; two
  stray output folders there were deleted. Don't use `cygpath` here.
- 21:50 **W1 complete** (7 methods × 5 seeds, medium-rs; PER relaunch all exited 0). Analysis in
  `figures/sweep/` (summary, curves_e1e2, diagnostics with dynamics error). Final success IQM: PGR-curiosity 1.00
  [1.00, 1.00], PGR-reward 0.99, PGR-TD 0.99, SynthER 0.95, SAC-UTD10 0.72 [0.21, 0.97], PER 0.57, SAC-UTD1 0.03.
  AUC: 0.58 / 0.49 / 0.47 / 0.43 / 0.39 / 0.24 / 0.01. AUC CIs overlap → ranking of relevance signals not
  established at n=5. Mechanism: curiosity → 9.8% in walls, 2.6% rewarded (real 42.7%); reward → 93% rewarded,
  28% cell coverage, 4% hallucinated rewards. E1/E2 section written in `docs/RESULTS.md`.
  Next: more seeds (5–9) for SAC-UTD10 / SynthER / PGR-curiosity once the GPU queue frees (W4).
- 21:55 Launched W4: seeds 5–9 for sac_utd10, synther, pgr_curiosity, pgr_td, pgr_reward on medium-rs (20 GPU + 5 CPU, ≈ $25) via orchestrator. Projected total ≈ $125.
- 23:23 Status: W2 umaze(-dense) generative done (all 1.0, saturated as expected); medium-dense generative in progress; large generative starting. Step 4: pgr_filter s0–4 done (4/5 end at 1.0), pgr_penalized s1 done, s2–4 running. W4: sac_utd10 s5–9 done (all end at 1.0); generative s5–9 queued behind the ~10-GPU cap. Spend ≈ $62.8 total (Dec metered $56.76 + Nov $6.02).
- 01:30 Status: W2 medium-dense and umaze done; large generative running (no generative run has reached the sparse large goal yet; SAC-UTD10 large-rs 1/3 seeds). Step 4 complete (filter + penalized, 5 seeds each). W4 generative s5–9 still queued. Spend ≈ $80.5 total (Dec metered $74.43 + Nov $6.02).
  User request: once results are in, write an analysis document and push to a new branch. `modal_out/sweep/results` is 2.7 GB (sample dumps) → will be git-ignored; data/logs/figures (~15 MB) committed.

## Dec 1

- 05:14 All runs finished (115 runs, 125.6 run-hours); Modal app stopped. Final spend ≈ $104.5 (Dec $98.47 + Nov $6.02) of $261.
- 05:30 Final `analyze.py` + `diagnose_samples.py` into `figures/sweep`. Per-seed AUC vs SAC-UTD10 (medium-rs, 10 seeds): PGR-curiosity P(improvement) 0.73, MWU p = 0.09; SynthER/TD/reward ≈ 0.57 (no gain). E3: PGR gain peaks on medium (+0.15 AUC), none on large sparse (no generative run reached the goal). Step 4 negative: filter = curiosity, penalized worse than SAC (ρ(disagreement, error) 0.16–0.21).
- 05:45 Wrote `docs/ANALYSIS.md`; RESULTS.md now points to it. Git-ignored `modal_out/sweep/results/` (2.7 GB). Per user request, committed to a new branch and pushed.
- 07:30 Drafted the final report (`docs/report/report.tex` → `report.pdf`, NeurIPS 2024 style used for format only, preprint mode, 12 pages incl. appendix) and the poster (`docs/poster/poster.tex` → `poster.pdf`, 48×36 in) against the course evaluation criteria. New figures from `scripts/paper_figures.py` → `figures/paper/` (method schematic, coverage maps, per-seed AUC, mechanism scatter). Local TeX lacks `environ`/`grfext`: a 4-line `environ.sty` shim sits next to the report; the poster clears `\@curroptions`. Not committed yet.
- Dec 1: saved 'path + frontier relevance' as an unrun option in docs/PLAN.md, with a frozen definition and anti-hacking protocol.
- Dec 1 (afternoon): implemented the three follow-ups:
  - `path_frontier` / `return_to_go` relevance (rtg_buf filled at episode end);
  - `ValidityFilter` (filter_mode='validity');
  - `pgr_long` (50k diffusion steps).
  Local CPU smoke tests pass for all; the validity filter now drops exactly its 20% budget (tie fix).
  Found that PGR conditions on the relevance VALUE (continuous), drawing conditions from the top 25% at
  sampling. The report and poster describe it as a binary label; to be corrected.
- Dec 1: w5a + w5b launched. Modal started the w5b large runs first (9 GPU) plus pgr_valid medium s0; the other 8 w5a runs and the 3 pgr_long large-dense runs are queued behind the 10-GPU cap. First retrains are clean for all started runs (validity filter keeps 80000/100000).
- Dec 1: per user request, cancelled the 3 queued w5b calls for pgr_long on large-dense-rs s0-2 (fc-...7YQZ, ...82R3, ...875D; identified by spawn order, no logs = not started) so the queued w5a medium runs get the next free GPUs. Relaunch later with: modal run --detach modal_sweep.py::wave --envs pointmaze-large-dense-rs --methods pgr_long --seeds 0,1,2
- 20:05 w5 status: large runs at 73-79/80 epochs. large-rs pathfront: synthetic rewarded 27%/49% on goal-finding seeds (curiosity 1-5%) but 0 test success so far; seed 5 has 4.7% hallucinated rewards. medium pgr_valid s0 done (1.00). Medium pathfront/long still queued. pgr_long large-dense never started (cancel confirmed). Spend ≈ $124.6 total.
- 20:58 The w5a orchestrator was preempted and restarted, relaunching all 9 medium runs. Duplicate pgr_valid s0-2 overwrote the finished originals' progress/dumps on the volume, and are rerunning (kept: now the only copy). Per user OK, cancelled the 6 queued duplicate pgr_pathfront/pgr_long calls (2nd batch, fc-...SY1Q1..SY1QB); container count unchanged (12), so no running run was hit. large-rs pgr_curiosity s5 preempted twice (3rd attempt). Fix pending: make the orchestrator nonpreemptible, and skip runs that already finished cleanly.
- 21:15 Launcher fix: orchestrator is nonpreemptible; _run skips a run whose json shows exit 0, or that another call has claimed (a .claim file holding the Modal call id, valid for TIMEOUT_H). Tested on Modal with a tiny CPU job (tag claimtest): a relaunch skips at the orchestrator, and a direct run_cpu call skips with 'already finished'. The concurrent-claim path is untested.
