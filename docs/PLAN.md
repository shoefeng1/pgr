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

## Option (not run): path + frontier relevance (proposed Dec 1, after the main sweep)

**Status:** saved as an option. Nothing has been implemented or run. Freeze the definition below before running.

**Diagnosis that motivated it** (large-rs buffers at 80k steps, PGR-curiosity and SynthER, seeds 0–2):
- 4 of 6 runs never reached the goal in any training episode, so no relevance function can help them.
- PGR-curiosity seed 2 reached the goal in 19 of 100 training episodes (11.8% of real transitions rewarded) yet
  scored 0 on test. Its rewarded transitions sit at the 22nd curiosity percentile, so only 1.3% of them fall in the
  conditioning set, and only 0.4% of its synthetic samples are rewarded.

**Frozen definition** (no variants):
- G_t = sum over k >= t of 0.99^(k-t) r_k, within each real episode (episodes are a fixed length).
- F = max(rank(curiosity), rank(G_t)), with the usual top 25% as the condition.
- Until the goal is found, G = 0 everywhere and F reduces to curiosity.

**Precedent:** the PGR paper's "return" relevance (Q(s, pi(s))); self-imitation learning (Oh et al., 2018).
It uses only buffer data and environment reward: no goal location, maze map or evaluation information.

**Hacking risk and protocol:**
- The design is post-hoc: it came from looking at large-maze seed 2. Therefore:
  1. Write the definition and success criteria here before running, and try no variants afterwards.
  2. Use held-out seeds 3–5 on large-rs and large-dense-rs, with SAC-UTD10 and PGR-curiosity rerun on the same seeds.
  3. Also run medium-rs and medium-dense-rs, and report every cell.
  4. Ablate with return-to-go alone.
  5. In the report, call it a diagnosis-driven hypothesis, kept separate from the pre-planned Step 4.
- Pre-registered alternative from the outline: density-aware curiosity (curiosity / local data density).

**Success criteria:**
- On large mazes, final success and AUC above both PGR-curiosity and SAC-UTD10.
- More rewarded and on-path synthetic samples than curiosity.
- No drop on medium-sparse.

**Cost:** about $30–40 on Modal.

## Follow-up wave w5 (Dec 1): three ideas, small scale first

Definitions frozen before any run. Code: `synther/online/relevance.py`, `synther/online/online_cond.py`.
Methods are in `modal_sweep.py::METHODS`.

| Method | What changes vs PGR-curiosity | Fixed settings |
|---|---|---|
| `pgr_pathfront` | relevance = max(rank(curiosity), rank(return-to-go)); see the option above | gamma 0.99 (the agent's), top 25%; rank = fraction of buffer strictly smaller |
| `pgr_rtg` (ablation, tier 2) | relevance = rank(return-to-go) | same |
| `pgr_valid` | after sampling, drop 20% of synthetic transitions with the highest max(rank(nn), rank(res)) | 20% = the Step-4 filter's budget |
| `pgr_long` | diffusion training 50k steps per retrain instead of 10k | everything else unchanged |

`pgr_valid` scores:
- **nn**: the distance from generated s' to the nearest real s' over the position dims [0, 1], scaled by the real std. This uses which observation dims are positions, but no maze map.
- **res**: the distance from generated s' to the mean prediction of a 5-member forward ensemble, fit on 95% of the real buffer.

Offline check of `pgr_valid` on saved dumps, run before the wave:
- in-wall 6.5% → 0.15% (medium), 15.2% → 6.8% (large dense), 13.5% → 4.7% (large sparse);
- simulator error > 0.1 falls to about 0%.
- Real-calibrated thresholds (99th percentile) were tried first and rejected 50–90% of samples, so a fixed budget is used.

**Waves:**
- **w5a** (reportable on its own): medium-rs, seeds 0–2, for `pgr_valid`, `pgr_pathfront` and `pgr_long`. Compared with the existing 10 seeds of PGR-curiosity and SAC-UTD10.
- **w5b**:
  - large-rs, held-out seeds 3–5: `pgr_pathfront`, `pgr_curiosity`, `sac_utd10`;
  - large-dense-rs, seeds 0–2: `pgr_valid`, `pgr_long`, compared with the E3 runs on the same seeds.
- **Tier 2** (only if time allows): more seeds, the `pgr_rtg` ablation, and large-dense for `pgr_pathfront`.

**Success criteria:**
- **`pgr_valid`**:
  - in-wall and bad-dynamics rates clearly below PGR-curiosity;
  - learning: medium no worse than PGR-curiosity, and large-dense AUC above PGR-curiosity.
  - If invalid samples drop but learning does not change, that is evidence that validity doesn't matter here, which is itself a result.
- **`pgr_long`**: lower diffusion loss and fewer invalid samples than 10k steps; AUC no worse on medium and better on large-dense.
- **`pgr_pathfront`**: as in the option above.
  - With 3 seeds per cell, all of these are directional results, not significance tests.

**Cost estimate:**
- w5a: about $12 and about 2 h of wall-clock.
- w5b: about $30 and about 4–5 h, limited by the 10-GPU cap.
