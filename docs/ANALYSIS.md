# When is generative replay useful? Analysis of the PointMaze sweep

All numbers come from the completed `v2` sweep: 115 runs and 125.6 run-hours on Modal, about $104 of compute. Raw
curves are in `modal_out/sweep/data/`. Tables were produced by `scripts/analyze.py`
(`figures/sweep/summary.md`) and `scripts/diagnose_samples.py` (`figures/sweep/diagnostics.md`).
Setup details are in `docs/RESULTS.md`, and the run log is in `docs/WORKLOG.md`.

## Summary

1. **Synthetic replay mostly speeds up learning rather than changing where runs end.** On the medium sparse maze
   with 10 seeds, curiosity-guided PGR learns fastest: AUC 0.55 versus 0.40 for SAC at the same update-to-data
   ratio, a 73% probability of improvement. That gap is suggestive but not significant (Mann-Whitney p = 0.09).
   By 50k steps the real-data-only control also solves the maze in most seeds (final success 0.90 versus 1.00).
2. **The relevance signal matters, and curiosity is the only one that clearly helps.** Unguided SynthER and
   PGR guided by TD error or by reward are statistically indistinguishable from SAC-UTD10. Each has a probability
   of improvement of about 0.57, and AUC 0.41–0.46 versus 0.40. The 5-seed result that "every generative method
   beats the control" did not survive 10 seeds.
3. **The benefit depends on difficulty.**
   - On UMaze, every method saturates.
   - On the medium maze, PGR gains about +0.15 AUC, the largest gain in the grid.
   - On the large sparse maze, no generative run ever reached the goal, while SAC reached it in 1 of 3 seeds. When the real
     buffer holds almost no reward, the diffusion model has nothing useful to amplify.
   - Dense reward on the large maze partly restores the benefit: PGR ends at 0.51 versus 0.40 for SAC. Unguided SynthER
     collapses to 0.05 there.
4. **Making the relevance signal reliability-aware did not help (Step 4).** Filtering out the 20% most-uncertain
   samples matches plain curiosity (AUC 0.55 versus 0.55). Subtracting ensemble disagreement from curiosity is
   worse than the SAC control (AUC 0.34). The ensemble's disagreement is only weakly related to real dynamics error
   (Spearman ρ 0.16–0.21).
5. **The useful property of synthetic data seems to be coverage of the exploration frontier, not physical
   validity.** Curiosity produces the *least* valid data: the most in-wall states and the most transitions the
   simulator contradicts. Yet it is the only signal that helps. Signals that make the data cleaner or more rewarded
   (reward guidance, the disagreement penalty) learn more slowly.

## E1 / E2: medium maze, sparse reward

Figure: `figures/sweep/curves_e1e2.png`. Seeds: 10 for SAC-UTD10, SynthER and the three PGR variants; 5 for the
rest.

| Method | Seeds | Final success (IQM [95% CI]) | AUC (IQM [95% CI]) | P(AUC > SAC-UTD10) | Mann-Whitney p |
|---|---|---|---|---|---|
| PGR (curiosity) | 10 | **1.00 [0.83, 1.00]** | **0.55 [0.39, 0.66]** | 0.73 | 0.09 |
| PGR + ensemble filter | 5 | 1.00 [0.71, 1.00] | 0.55 [0.33, 0.63] | 0.77 | 0.11 |
| SynthER (unguided) | 10 | 0.96 [0.74, 1.00] | 0.46 [0.27, 0.62] | 0.58 | 0.55 |
| PGR (TD error) | 10 | 0.99 [0.83, 1.00] | 0.45 [0.32, 0.57] | 0.57 | 0.62 |
| PGR (reward) | 10 | 0.96 [0.77, 1.00] | 0.41 [0.31, 0.55] | 0.57 | 0.62 |
| SAC, UTD 10 (real only) | 10 | 0.90 [0.67, 1.00] | 0.40 [0.27, 0.50] | – | – |
| PGR (curiosity − λ·disagreement) | 5 | 0.81 [0.61, 1.00] | 0.34 [0.17, 0.53] | 0.42 | 0.68 |
| PER, UTD 10 (real only) | 5 | 0.57 [0.03, 0.97] | 0.24 [0.05, 0.45] | 0.24 | 0.13 |
| SAC, UTD 1 | 5 | 0.03 [0.00, 0.39] | 0.01 [0.00, 0.05] | – | – |

The two right-hand columns compare per-seed AUC (mean test success over the run) against SAC-UTD10's 10 seeds.
P(AUC > SAC-UTD10) is the probability that a random run of the method beats a random SAC-UTD10 run. Mann-Whitney
p is two-sided.

- **The update-to-data ratio (UTD) is the biggest effect in the table.** SAC at UTD 1 essentially never learns in
  50k steps. Going from 1 to 10 updates per step is worth far more than any choice of replay data.
- **With 10 seeds, the gain from generative replay is specific to curiosity.** In the 5-seed snapshot, every
  generative method ended above the control. Seeds 5–9 of SAC-UTD10 all solved the maze, which raised its final
  IQM from 0.72 to 0.90. PGR-reward also lost ground, falling from AUC 0.49 to 0.41. The curiosity advantage
  persists in learning speed: the curiosity curve reaches 1.0 by about 34k steps, while the others are still
  around 0.8 at 40k.
- **Prioritizing real data by TD error (PER) hurts.** It is the worst UTD-10 method. Prioritizing *synthetic*
  data by TD error (PGR-TD) is neutral. Relevance-weighting works better as a conditioning signal for generation
  than as a sampling weight on real data.

### What each relevance signal generates

Statistics come from the last retrain at 50k steps, averaged over seeds.

| Method | In walls | Synthetic / real rewarded | Hallucinated reward | Cells covered | Dynamics error (× real step) | Error > 0.1 |
|---|---|---|---|---|---|---|
| PGR (curiosity) | 10.5% | 2.4% / 37.0% | 0.18% | 100% | 5.1 | 1.38% |
| PGR (TD error) | 5.5% | 14.3% / 31.2% | 1.47% | 100% | 5.0 | 0.72% |
| PGR (reward) | 0.7% | 92.2% / 31.4% | 3.54% | 28% | 3.3 | 0.02% |
| SynthER (unguided) | 6.0% | 18.2% / 25.7% | 0.79% | 100% | 4.3 | 0.04% |

- **Curiosity generates away from the goal.** Once the agent finds the goal it spends much of its time there, so
  the goal region becomes the least surprising part of the buffer. Only 2.4% of curiosity samples are rewarded,
  against 37% of real data. The synthetic half of each batch then covers the rest of the maze, the parts the
  agent visits rarely, while the real half supplies the reward.
- **Reward guidance collapses onto the goal.** 92% of its samples are rewarded, and they cover only 28% of the
  maze's cells. This duplicates what the real buffer already contains and adds hallucinated rewards: 3.5% of
  samples carry a reward outside the goal radius.
- **No generator is very accurate.** The simulator disagrees with the generated next position by 3–5 times the
  typical real step. The agent learns from approximate transitions in every case, and gross errors are rare
  (≤ 1.4%).

## E3: difficulty × sparsity

Figures: `figures/sweep/curves_e3.png` and `figures/sweep/gain_heatmap.png` (AUC gain over SAC-UTD10). There are 3 seeds per cell, so the
intervals are wide and this section reports trends rather than significant differences.

| Maze | Reward | SAC-UTD10 final / AUC | PGR (curiosity) final / AUC | SynthER final / AUC | PGR gain (AUC) | SynthER gain (AUC) |
|---|---|---|---|---|---|---|
| UMaze | sparse | 0.87 / 0.62 | 1.00 / 0.70 | 1.00 / 0.60 | +0.08 | −0.02 |
| UMaze | dense | 1.00 / 0.55 | 1.00 / 0.61 | 1.00 / 0.60 | +0.06 | +0.05 |
| Medium | sparse | 0.90 / 0.40 | 1.00 / 0.55 | 0.96 / 0.46 | +0.15 | +0.06 |
| Medium | dense | 0.67 / 0.34 | 0.67 / 0.48 | 0.73 / 0.34 | +0.14 | −0.01 |
| Large | sparse | 0.13 / 0.04 | 0.00 / 0.00 | 0.00 / 0.00 | −0.04 | −0.04 |
| Large | dense | 0.40 / 0.15 | 0.51 / 0.18 | 0.05 / 0.07 | +0.03 | −0.08 |

The medium-sparse row uses 10 seeds; every other row uses 3 seeds. All values are IQMs over seeds.

- **The benefit is largest at intermediate difficulty.** On UMaze every method solves the task within about 15k
  steps, so there is little room to gain. On the medium maze, PGR learns noticeably faster with either reward.
  The pattern matches the paper's motivation: generative replay pays off once there is a frontier worth
  densifying but exploration is not yet the bottleneck.
- **On the large sparse maze, synthetic replay cannot fix exploration.** The real buffers of the generative runs
  contain almost no reward (0–12% at 80k steps, versus 31–52% on the smaller mazes). Their synthetic buffers
  contain even less (0.15% rewarded for curiosity). A generator trained on the replay buffer can only
  re-weight what the agent has already seen. When the reward has not been found, both PGR and SynthER finish at
  0 in all seeds.
- **Dense reward restores some of the benefit, but only with guidance.**
  - On the large dense maze, PGR-curiosity is the only method with positive success in every seed at the end
    (0.33, 0.80, 0.67).
  - Unguided SynthER collapses to near zero even though it reached the goal at some point in every seed.
  - Generated data gets worse as the maze grows. Dynamics error rises from about 2× the real step on UMaze to
    5–11× on the large maze. On the large dense maze, 18% of PGR's samples "teleport" (a next position
    implausibly far from the current one). Guidance appears to be what makes this noisier data still useful.
- **Sparse versus dense makes little difference on the medium maze** (+0.15 versus +0.14). Maze difficulty
  matters more than reward density for whether synthetic replay helps.

## Step 4: curiosity minus unreliability

Figure: `figures/sweep/curves_step4.png`. Both variants were run on the medium sparse maze with 5 seeds.

| Method | Final success | AUC | In walls | Teleport | Synthetic rewarded | Dynamics error (× step) | Error > 0.1 | ρ(disagreement, error) |
|---|---|---|---|---|---|---|---|---|
| PGR (curiosity) | 1.00 | 0.55 | 10.5% | 7.1% | 2.4% | 5.1 | 1.38% | – |
| PGR + filter (drop top-20% disagreement) | 1.00 | 0.55 | 10.6% | 8.1% | 1.7% | 6.7 | 1.35% | 0.16 |
| PGR (z(curiosity) − z(disagreement)) | 0.81 | 0.34 | 6.5% | 2.3% | 33.0% | 4.8 | 1.51% | 0.21 |

**The hypothesis.** Curiosity rewards transitions the forward model predicts badly. Those include genuinely novel
transitions and transitions the generator is likely to get wrong. Subtracting a model-uncertainty term should
keep the first kind and drop the second.

**The result is negative.**

- **The ensemble's disagreement does not track real error well.** Its rank correlation with actual dynamics error
  is only 0.16–0.21. Dropping the most-uncertain 20% therefore leaves the in-wall rate (10.6%) and the
  gross-error rate (1.35%) unchanged. Learning is unchanged too.
- **The penalty shifts generation in the wrong direction.** Disagreement is highest exactly where curiosity is
  highest: the rarely visited frontier. Subtracting it pulls generation back toward familiar, goal-heavy states.
  33% of samples become rewarded, the same collapse seen with reward guidance. The data is cleaner (fewer wall
  and teleport states), but learning is slower than with plain curiosity and no better than SAC-UTD10.

This reinforces the E2 reading. Within the range we tested, coverage of under-visited states matters more for
learning speed than whether every synthetic transition is valid. Removing invalid samples well would need an
error predictor sharper than a 5-member ensemble, or a validity check against the maze geometry.

## Cost

The comparison is between L4 GPU runs and 4-CPU runs, so wall-clock times are not directly comparable.

| | Hours per run (medium maze) |
|---|---|
| Generative methods (L4 GPU) | 1.0–1.25 |
| SAC-UTD10 (4 CPUs) | 0.95 |

Retraining the diffusion model every 5k steps roughly doubles the cost per environment step compared with
real-data SAC at the same UTD. That cost buys a modest speed-up on medium-difficulty mazes and nothing on easy
or very hard ones.

## Limitations and threats to validity

- **Seed counts.** Only the medium-sparse comparison uses 10 seeds. E3 and Step 4 use 3 and 5 seeds per cell, so
  their differences are trends, not established effects. Even at 10 seeds, the headline PGR-curiosity versus
  SAC-UTD10 AUC gap has p = 0.09.
- **Reduced generative budget** compared with the paper: 10k diffusion training steps, 100k samples, 32 sampling
  steps, and UTD 10 instead of 20. A larger budget might help PGR on the large maze.
- **Different task setup.** Training uses random start cells (`-rs`) and evaluation uses the fixed start. With
  fixed training starts, no method found the sparse goal on any maze. The exploration problem is therefore easier
  than standard fixed-start navigation.
- **One environment family** (PointMaze, 4-D observations), and MuJoCo 3 instead of the paper's MuJoCo 2.2.
- **Preemption.** Modal preempted a few GPU runs (for example PGR-curiosity seed 7). Each restarted from scratch,
  so every curve is one complete, uninterrupted attempt.

## Reproduce

Wave presets `w1`–`w4` are listed in `modal_sweep.py::WAVES`. The commands are in the README section "Course
project".

```bash
modal run --detach modal_sweep.py::wave --name w1   # also w2, w3, w4
MSYS_NO_PATHCONV=1 modal volume get --force pgr-sweep / modal_out/sweep
python scripts/analyze.py --data_root modal_out/sweep/data --tag v2 --out figures/sweep
python scripts/diagnose_samples.py --results_root modal_out/sweep/results --tag v2 --out figures/sweep --last_only
```

The synthetic-sample dumps (`modal_out/sweep/results`, 2.7 GB) are not in git. Regenerate them with the commands
above, or download them from the `pgr-sweep` Modal volume.
