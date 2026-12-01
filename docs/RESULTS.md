# When is generative replay useful? Results (draft)

Status: setup and methods reference. **The final analysis of the completed sweep (10-seed E1/E2, E3, Step 4) is in `docs/ANALYSIS.md`**; the E1/E2 tables below are the earlier 5-seed snapshot. Progress: `docs/WORKLOG.md`. Plan: `docs/PLAN.md`.
All numbers come from runs tagged `v2` (`modal_sweep.py`), analysed with `scripts/analyze.py` and
`scripts/diagnose_samples.py`.

## Question

Prioritized Generative Replay (PGR) trains a diffusion model on the replay buffer, conditions it on a relevance
score, and mixes the generated transitions 50/50 with real data. We ask (E1) whether synthetic replay helps at
all on sparse-reward navigation, (E2) whether the choice of relevance signal matters, (E3) how the answer changes
with maze difficulty and reward sparsity, and (Step 4) whether a relevance signal that discounts transitions the
generator is unreliable on does better than curiosity.

## Setup

**Environment.** Gymnasium-Robotics PointMaze (MuJoCo 3), observation `[x, y, vx, vy]`, continuous 2-D action,
fixed goal cell (the cell farthest from the start by BFS), no terminal states (`continuing_task=True`).
Mazes: UMaze (shortest path 6 cells, 300-step episodes), Medium (11 cells, 600), Large (15 cells, 800).
Reward: sparse (1 inside the 0.45 goal radius, else 0) or dense (`exp(-distance)`).

**Training starts are random, evaluation starts are fixed.** With a fixed start, no method ever reached the
sparse goal in our earlier runs (all methods 0 on UMaze and Medium; `figures/midpoint`), so nothing could be
compared. Training episodes therefore start in a random free cell (`-rs`), which lets the reward be discovered.
Test episodes always start from the maze's fixed start cell, so a test success means navigating the whole maze.
Five deterministic test episodes per 1000 env steps.

**Agent.** SAC (REDQ code base, 2 critics, `num_min = 2`), 5000 random-action warm-up steps.
Update-to-data ratio (UTD) 10 for every method except the SAC-UTD1 reference (the paper uses 20; halved for
compute). The real-data-only control runs at the same UTD as the generative methods, so a gain from synthetic
data can't come from the extra updates alone.

**Generative replay (reduced from the paper for compute).** Every 5000 env steps a fresh diffusion model
(residual MLP, width 512, 6 layers, EDM) is trained for 10k steps on the real buffer and generates 100k
transitions with 32 sampling steps, conditioned on the top 25% of the relevance score, with classifier-free
guidance scale 2. Batches are 50% real, 50% synthetic.

**Methods**

| Method | Data | Relevance (conditioning signal) |
|---|---|---|
| SAC-UTD1 | real | – |
| SAC-UTD10 | real | – |
| PER-UTD10 | real, prioritized by TD error (α 0.6, β 0.4 → 1) | – |
| SynthER | real + synthetic | none (guidance scale 0, unconditional) |
| PGR-curiosity | real + synthetic | ICM forward-model error (paper default) |
| PGR-TD | real + synthetic | \|y − Q(s, a)\| from the agent's own critics |
| PGR-reward | real + synthetic | environment reward |
| PGR + filter (Step 4) | real + synthetic, 20% most-uncertain dropped | curiosity |
| PGR-penalized (Step 4) | real + synthetic | z(curiosity) − z(ensemble disagreement) |

The Step-4 ensemble is 5 MLPs predicting Δs from (s, a), retrained on the real buffer at each diffusion retrain;
disagreement is the variance across members.

**Metrics.** Success rate (fraction of test episodes that reach the goal); final success (last 5 evaluations);
AUC (mean success over the run, in [0, 1]); env steps until the 3-eval running mean reaches 50%.
Aggregates over seeds are interquartile means (IQM) with 95% bootstrap CIs over seeds.
Generation quality on the synthetic buffer at each retrain: % of next states inside walls, % rewarded,
% with a hallucinated reward (reward outside the goal radius), and **dynamics error**: the simulator is set to the
generated (s, a) and stepped once; the error is the distance between the true and the generated next position.

## E1 / E2: medium maze, sparse reward (5-seed snapshot; 10-seed results in `docs/ANALYSIS.md`)

Figure: `figures/sweep/curves_e1e2.png`. Table: `figures/sweep/summary.md`. 50k env steps, seeds 0–4.

| Method | Final success (IQM [95% CI]) | AUC (IQM [95% CI]) | Seeds reaching 50% | Median steps to 50% |
|---|---|---|---|---|
| PGR (curiosity) | **1.00 [1.00, 1.00]** | **0.58 [0.42, 0.69]** | 5/5 | 23,000 |
| PGR (reward) | 0.99 [0.72, 1.00] | 0.49 [0.25, 0.67] | 5/5 | 24,000 |
| PGR (TD error) | 0.99 [0.45, 1.00] | 0.47 [0.16, 0.59] | 4/5 | 24,500 |
| SynthER (unguided) | 0.95 [0.72, 1.00] | 0.43 [0.30, 0.67] | 5/5 | 20,000 |
| SAC, UTD 10 (real only) | 0.72 [0.21, 0.97] | 0.39 [0.14, 0.56] | 5/5 | 21,000 |
| PER, UTD 10 (real only) | 0.57 [0.03, 0.97] | 0.24 [0.07, 0.45] | 4/5 | 29,500 |
| SAC, UTD 1 | 0.03 [0.00, 0.39] | 0.01 [0.00, 0.04] | 1/5 | 49,000 |

**E1: synthetic replay helps, and not only through the extra updates.** At the same UTD (10), every generative
method ends above the real-data-only control. Curiosity-guided PGR is the only method whose final-success CI does
not overlap SAC-UTD10's (every seed ends at 1.0). The UTD itself matters most: SAC-UTD1 barely learns in 50k steps.
PER on real data is worse than uniform replay here.

**E2: the relevance signal changes the synthetic data a lot, and the ranking a little.** Point estimates order
curiosity > reward ≈ TD error > unguided, but the AUC intervals overlap at 5 seeds, so the ranking of relevance
signals is suggestive rather than established.

What each signal generates (last retrain at 50k, mean over 5 seeds; `figures/sweep/diagnostics.md`):

| Method | Synthetic states in walls | Rewarded: synthetic / real buffer | Hallucinated reward | Free cells covered | Dynamics error (× real step) | Error > 0.1 |
|---|---|---|---|---|---|---|
| PGR (curiosity) | 9.8% | 2.6% / 42.7% | 0.2% | 100% | 6.1 | 1.3% |
| PGR (TD error) | 5.2% | 8.0% / 32.8% | 1.0% | 100% | 5.5 | 0.7% |
| PGR (reward) | 0.6% | 92.7% / 34.9% | 4.0% | 28% | 3.3 | 0.0% |
| SynthER (unguided) | 5.1% | 17.9% / 27.8% | 1.1% | 100% | 4.8 | 0.03% |

- **Curiosity steers generation away from the goal.** Once the agent finds the goal it spends a lot of time
  there (43% of real transitions are rewarded), so the goal region is the least surprising part of the buffer and
  only 2.6% of curiosity-guided samples are rewarded. Curiosity also produces the least physically valid data
  (most in-wall states, most transitions the simulator contradicts). It still learns fastest: covering the
  exploration frontier appears to matter more than reproducing the reward or keeping every transition valid.
- **Reward guidance collapses onto the goal.** With 35% of real transitions rewarded, the top 25% by reward are
  all goal transitions, so 93% of samples are rewarded, they cover only 28% of the maze, and 4% carry a reward
  outside the goal radius (hallucinated).
- **Dynamics error is large relative to a step for every method** (3–6× the median real |Δxy|), so the synthetic
  transitions are approximate at the scale the agent acts on, even when few are grossly wrong.

## E3: difficulty × sparsity

See `docs/ANALYSIS.md` (E3).

## Step 4: curiosity minus unreliability

See `docs/ANALYSIS.md` (Step 4).

## Limitations

- MuJoCo 3 instead of the paper's MuJoCo 2.2; a reduced diffusion budget (10k training steps, 100k samples,
  32 sampling steps, UTD 10 instead of 20); one environment family.
- Random training starts change the exploration problem compared with fixed-start navigation.
- Modal preempted some GPU runs; a preempted run restarts from scratch, so every reported curve is one complete
  uninterrupted attempt.
