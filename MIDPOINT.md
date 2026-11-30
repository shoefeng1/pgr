# Mid-point experiments (PointMaze)

Setup (once): `pip install -e . && bash scripts/smoke_test.sh`

To run on Modal GPUs instead of locally, use `modal_app.py` (see its docstring). It writes the
same layout under the `pgr-runs` Volume, so steps 4 below work on `modal volume get pgr-runs / modal_out`
with `--data_root modal_out/data` and `--results_root modal_out/results`.

1. **Sanity check the maze** (a few minutes):
   `python synther/online/online_cond.py --env pointmaze-umaze --gin_config_files config/online/sac_pointmaze.gin --gin_params 'redq_sac.epochs = 5' --log_dir sanity`
2. **Timing check** (6 epochs, so it includes one diffusion retrain at step 5000):
   `ENVS=pointmaze-umaze METHODS=pgr_curiosity SEEDS=99 EPOCHS=6 TAG=timing bash scripts/run_midpoint.sh`
   then `cat logs/timing/timing.csv`.
3. **Overnight grid** (priority order):
   - P1 `bash scripts/run_midpoint.sh`  (UMaze sparse, 4 methods x 3 seeds)
   - P2 `ENVS=pointmaze-medium SEEDS="0 1" bash scripts/run_midpoint.sh`
   - P3 `ENVS=pointmaze-umaze-dense METHODS="sac_utd10 pgr_curiosity" SEEDS="0 1" bash scripts/run_midpoint.sh`
   Set `PARALLEL=` to how many runs fit at once; relaunching skips finished runs.
4. **Results** (works on partial runs):
   `python scripts/plot_midpoint.py && python scripts/diagnose_samples.py`  -> `figures/midpoint/`

Methods: `sac_utd1`, `sac_utd10` (real-data control, same UTD as the generative methods),
`synther` (unguided, `cfg_scale = 0`), `pgr_curiosity` (curiosity-guided, top 25%).
Envs: `pointmaze-{umaze,medium,large}[-dense]`, fixed start/goal; see `synther/online/maze_env.py`.
