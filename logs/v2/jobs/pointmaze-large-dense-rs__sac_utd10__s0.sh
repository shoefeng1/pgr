#!/usr/bin/env bash
mkdir -p "results/v2/pointmaze-large-dense-rs/sac_utd10__s0"
sleep $((RANDOM % 30))   # stagger starts: Gymnasium-Robotics names its temp maze XML by timestamp
start=$(date +%s)
echo "[$(date '+%F %T')] start pointmaze-large-dense-rs__sac_utd10__s0"
python synther/online/online_cond.py --env pointmaze-large-dense-rs --gin_config_files config/online/sac_pointmaze.gin --gin_params 'redq_sac.utd_ratio = 10' 'redq_sac.seed = 0' 'redq_sac.epochs = 80' --log_dir v2__sac_utd10__s0 --results_folder results/v2/pointmaze-large-dense-rs/sac_utd10__s0  > "logs/v2/pointmaze-large-dense-rs__sac_utd10__s0.log" 2>&1
code=$?
end=$(date +%s)
echo "pointmaze-large-dense-rs__sac_utd10__s0,${start},${end},$((end-start)),${code}" >> "logs/v2/timing.csv"
if [ $code -eq 0 ]; then touch "logs/v2/pointmaze-large-dense-rs__sac_utd10__s0.done"; echo "[$(date '+%F %T')] done  pointmaze-large-dense-rs__sac_utd10__s0 ($((end-start))s)";
else echo "[$(date '+%F %T')] FAIL  pointmaze-large-dense-rs__sac_utd10__s0 (exit $code) -> see logs/v2/pointmaze-large-dense-rs__sac_utd10__s0.log"; fi
