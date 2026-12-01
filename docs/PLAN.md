# Two-day plan: finish as much of the outline as possible (started 2026-11-30)

Source: `docs/outline.md` and `docs/DRL Project.pdf`. Progress is tracked in `docs/WORKLOG.md`.
Constraint: nothing is pushed to GitHub. Compute runs on Modal; the local RTX 3070 Ti is used for short checks.

## Where we start

The outline's Step 1 is mostly done: PointMaze with fixed start and goal, compute-reduced gin configs, a sweep script,
and generation diagnostics (`in walls %`, coverage maps). It has 36 runs of results (`figures/midpoint`, `figures/rs`):

- Fixed-start sparse mazes: every method finishes at 0, and nothing ever sees a reward. That is an exploration
  failure, so it can't compare replay methods (it hits the outline's week-1 go/no-go condition).
- UMaze dense: every method reaches about 61 within 1k steps, so it can't compare methods either.
- UMaze random-start (`-rs`): learning works. SAC-UTD10 230.6 ≈ PGR 226.9 > SynthER 214.2 > SAC-UTD1 138.0 (2 seeds).

**Design decision.** Train with random starts (`-rs`), which lets the sparse reward be discovered, and evaluate from
the fixed start cell. Report success rate: the fraction of test episodes that reach the goal from the fixed start.
This keeps "difficulty" meaning one thing per maze and removes the free reward from starting next to the goal.

## What is missing (from the outline) and what this plan covers

| Item | In this plan? |
|---|---|
| Fixed-start evaluation + success-rate logging | Yes (A1) |
| Pluggable relevance interface (curiosity / TD error / reward) | Yes (A2) |
| PER baseline on real data | Yes (A3) |
| Explicit unguided switch | Already exact: `cfg_scale = 0` uses only the unconditional score |
| High-UTD real-only control | Already exists (`sac_utd10`, same UTD as the generative methods) |
| Sweep launcher with presets | Yes (A4, `modal_sweep.py`) |
| IQM + bootstrap CI plots, AUC, steps-to-X | Yes (A5) |
| Dynamics-error diagnostic (reset sim to generated s, a) | Yes (A6) |
| New relevance function (Step 4) | Yes, the two cheapest variants (A7) |
| 5 seeds everywhere, custom intermediate mazes, E3b, unseen-maze generalization | Only if time is left |

## Phase A: code (day 1, before and while the first wave runs)

- **A1** Fixed-start evaluation for `-rs` envs (`redq_sac.eval_fixed_start`), plus a logged `TestSuccess` column.
- **A2** `synther/online/relevance.py`: `curiosity` (existing ICM), `td_error` (|y − Q| from the agent's critics),
  `reward`, and later `curiosity_penalized`. Selected with `redq_sac.relevance = '...'`, scored inside `CondDistri`.
- **A3** PER: a sum-tree over the real buffer with TD-error priorities (α 0.6, β annealed 0.4 → 1, importance
  weights in the Q loss). Method `per_utd10`.
- **A4** `modal_sweep.py`: one method registry, presets per wave, CPU-only containers for the no-diffusion methods
  (cheaper, and they don't count against the GPU limit), streaming to a volume, skipping finished runs.
- **A5** `scripts/analyze.py`: success-rate curves with IQM and 95% bootstrap CIs (rliable), AUC, steps to 50%
  success, a gain-over-SAC-UTD10 heatmap over difficulty × sparsity, and tables.
- **A6** Dynamics error in `scripts/diagnose_samples.py`: set the MuJoCo point to the generated (s, a), step it, and
  compare the true s′ with the generated s′.
- **A7** Step 4, cheapest first: (i) post-hoc filter: drop synthetic transitions whose next state is uncertain under a
  5-model forward ensemble trained on real data; (ii) penalized score: curiosity − λ · disagreement (z-scored).

Every change is checked locally with a short run before anything is launched on Modal.

## Phase B: Modal waves

| Wave | When | Content | Runs |
|---|---|---|---|
| W0 calibration | as soon as A1 works | SAC-UTD10 on {umaze, medium, large}-rs × {sparse, dense}, 2 seeds | 12 (CPU) |
| W1 E1+E2 | day 1 evening | medium-rs sparse, 5 seeds: sac_utd1, sac_utd10, per_utd10, synther, pgr_curiosity, pgr_td, pgr_reward | 35 |
| W2 E3 core | with W1 | {sac_utd10, synther, pgr_curiosity} × {umaze, large}-rs × {sparse, dense} + medium-rs dense, 3 seeds | 45 |
| W3 E3 winner + Step 4 | day 2 morning | best E2 signal on the E3 grid; PGR+filter and PGR-penalized on medium-rs and large-rs | ~30 |
| W4 fill-in | day 2 afternoon | more seeds where CIs overlap, or E3b (`diffusion_sample_ratio`) | as budget allows |

W0 decides which of large-rs sparse and dense stay in W2 (drop a setting where SAC is at ~0% or ~100%).

**Cost estimate.** About 1.2 GPU-hours per medium generative run, ~2.5 for large; about $0.80/h on an L4.
That is ~$100–150 for W1–W3, and SAC-only runs on CPU containers are a few dollars. W4 is optional.

## Phase C: deliverables (day 2 evening)

- Figures: E1/E2 success curves (IQM ± CI), E3 gain heatmap, coverage maps, dynamics error per relevance function.
- `docs/RESULTS.md`: the report draft (question → setup → E1–E3 → new relevance function → limitations), with
  exact configs, seeds, and how to reproduce each figure.
- README section for the experiments. Nothing is pushed.

## Risks and fallbacks

- Modal needs a login on this machine (`modal token new`). Until then, local code and checks continue.
- If large-rs is 0% for SAC too, swap it for a custom intermediate maze, or longer episodes (no HER, per the outline).
- If a wave runs long, cut seeds to 3 before cutting settings.
