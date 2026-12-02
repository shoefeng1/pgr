#!/usr/bin/env bash
# Launch the mid-point experiment grid: (env x method x seed), PARALLEL runs at a time.
#
# Usage (from the repo root):
#   bash scripts/run_midpoint.sh                      # P1: UMaze sparse, 4 methods, 3 seeds
#   ENVS="pointmaze-medium" SEEDS="0 1" bash scripts/run_midpoint.sh
#   ENVS="pointmaze-umaze-dense" METHODS="sac_utd10 pgr_curiosity" SEEDS="0 1" bash scripts/run_midpoint.sh
#
#   Timing check first (2 epochs of PGR, nothing else):
#   ENVS="pointmaze-umaze" METHODS="pgr_curiosity" SEEDS="99" EPOCHS=2 TAG=timing bash scripts/run_midpoint.sh
#
# Env vars:
#   ENVS     space-separated env ids (default: pointmaze-umaze)
#   METHODS  any of: sac_utd1 sac_utd10 per_utd10 synther pgr_curiosity pgr_td pgr_reward pgr_penalized pgr_filter
#            pgr_valid pgr_pathfront pgr_rtg pgr_long
#            (default: the first four mid-point methods; same definitions as modal_sweep.py)
#   SEEDS    default "0 1 2"
#   PARALLEL runs at once (default 2; on one GPU, 2-4 usually fits)
#   DEVICE   cpu | cuda | mps (default: auto)
#   EPOCHS   override the per-maze run length (e.g. 2 for a timing check)
#   TAG      experiment tag, used in folder names (default: midpoint)
#   DRY_RUN=1 only print the commands
#
# Outputs:
#   training curves   synther/REDQ/data/<env>/<env>_s<TAG>__<method>__s<seed>/progress.txt
#   diffusion dumps   results/<TAG>/<env>/<method>__s<seed>/samples_t*.npz
#   stdout logs       logs/<TAG>/<env>__<method>__s<seed>.log
#   timing            logs/<TAG>/timing.csv   (start, end, seconds, exit code: for the compute section)
# Completed runs leave a .done marker and are skipped on relaunch.
set -euo pipefail

ENVS=${ENVS:-"pointmaze-umaze"}
METHODS=${METHODS:-"sac_utd1 sac_utd10 synther pgr_curiosity"}
SEEDS=${SEEDS:-"0 1 2"}
PARALLEL=${PARALLEL:-2}
DEVICE=${DEVICE:-}
EPOCHS=${EPOCHS:-}
TAG=${TAG:-midpoint}
DRY_RUN=${DRY_RUN:-0}

LOG_ROOT="logs/${TAG}"
JOB_DIR="${LOG_ROOT}/jobs"
mkdir -p "$JOB_DIR"
rm -f "$JOB_DIR"/*.sh
[ -f "${LOG_ROOT}/timing.csv" ] || echo "run,start,end,seconds,exit_code" > "${LOG_ROOT}/timing.csv"

epochs_for() {
  if [ -n "$EPOCHS" ]; then echo "$EPOCHS"; return; fi
  case "$1" in
    pointmaze-umaze*)  echo 30 ;;
    pointmaze-medium*) echo 50 ;;
    pointmaze-large*)  echo 80 ;;
    *)                 echo 100 ;;
  esac
}

method_args() {
  case "$1" in
    sac_utd1)      echo "--gin_config_files config/online/sac_pointmaze.gin --gin_params 'redq_sac.utd_ratio = 1'" ;;
    sac_utd10)     echo "--gin_config_files config/online/sac_pointmaze.gin --gin_params 'redq_sac.utd_ratio = 10'" ;;
    synther)       echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params 'redq_sac.cfg_scale = 0.0'" ;;
    per_utd10)     echo "--gin_config_files config/online/sac_pointmaze.gin --gin_params 'redq_sac.utd_ratio = 10' 'redq_sac.per = True'" ;;
    pgr_curiosity) echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params" ;;
    pgr_td)        echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params \"redq_sac.relevance = 'td_error'\"" ;;
    pgr_reward)    echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params \"redq_sac.relevance = 'reward'\"" ;;
    pgr_penalized) echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params \"redq_sac.relevance = 'curiosity_penalized'\"" ;;
    pgr_filter)    echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params 'redq_sac.filter_frac = 0.2'" ;;
    pgr_valid)     echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params 'redq_sac.filter_frac = 0.2' \"redq_sac.filter_mode = 'validity'\" 'redq_sac.validity_dims = [0, 1]'" ;;
    pgr_pathfront) echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params \"redq_sac.relevance = 'path_frontier'\"" ;;
    pgr_rtg)       echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params \"redq_sac.relevance = 'return_to_go'\"" ;;
    pgr_long)      echo "--gin_config_files config/online/sac_cond_synther_pointmaze.gin --gin_params 'REDQCondTrainer.train_num_steps = 50000'" ;;
    *) echo "Unknown method: $1" >&2; exit 1 ;;
  esac
}

n_jobs=0
for env in $ENVS; do
  for method in $METHODS; do
    for seed in $SEEDS; do
      run="${env}__${method}__s${seed}"
      results="results/${TAG}/${env}/${method}__s${seed}"
      log="${LOG_ROOT}/${run}.log"
      done_marker="${LOG_ROOT}/${run}.done"
      if [ -f "$done_marker" ]; then echo "skip (done): $run"; continue; fi
      device_arg=""; [ -n "$DEVICE" ] && device_arg="--device $DEVICE"
      cmd="python synther/online/online_cond.py --env ${env} $(method_args "$method") \
'redq_sac.seed = ${seed}' 'redq_sac.epochs = $(epochs_for "$env")' \
--log_dir ${TAG}__${method}__s${seed} --results_folder ${results} ${device_arg}"
      cat > "${JOB_DIR}/${run}.sh" <<EOF
#!/usr/bin/env bash
mkdir -p "${results}"
sleep \$((RANDOM % 30))   # stagger starts: Gymnasium-Robotics names its temp maze XML by timestamp
start=\$(date +%s)
echo "[\$(date '+%F %T')] start ${run}"
${cmd} > "${log}" 2>&1
code=\$?
end=\$(date +%s)
echo "${run},\${start},\${end},\$((end-start)),\${code}" >> "${LOG_ROOT}/timing.csv"
if [ \$code -eq 0 ]; then touch "${done_marker}"; echo "[\$(date '+%F %T')] done  ${run} (\$((end-start))s)";
else echo "[\$(date '+%F %T')] FAIL  ${run} (exit \$code) -> see ${log}"; fi
EOF
      n_jobs=$((n_jobs+1))
      if [ "$DRY_RUN" = "1" ]; then echo "$cmd"; fi
    done
  done
done

if [ "$DRY_RUN" = "1" ] || [ "$n_jobs" -eq 0 ]; then echo "$n_jobs job(s) prepared."; exit 0; fi
echo "Running $n_jobs job(s), $PARALLEL at a time. Logs in ${LOG_ROOT}/"
ls "$JOB_DIR"/*.sh | xargs -P "$PARALLEL" -n 1 bash
echo "All jobs finished. Timing in ${LOG_ROOT}/timing.csv"
