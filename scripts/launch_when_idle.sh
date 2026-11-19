#!/bin/bash
# Start a queue_runner job list only when the target cores are mostly idle (shared server courtesy).
# usage: launch_when_idle.sh <jobs.tsv> <tag> [max_busy_pct=30] [max_wait_min=240]
# Waits until mean busy% of cores 0-87 is below max_busy_pct on two consecutive 60-s checks
# (or max_wait_min has passed), then runs queue_runner in the foreground and touches logs/<tag>.done.
set -u
P=/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark
PY=/home/tien.pham/.conda/envs/dr_retina/bin/python
JOBS=$1; TAG=$2; MAXBUSY=${3:-30}; MAXWAIT=${4:-240}
LOG=$P/logs/${TAG}_gate.log
export HF_HOME=$P/weights/hf TORCH_HOME=$P/weights/torch YOLO_CONFIG_DIR=$P/weights/ultra_cfg PYTHONUNBUFFERED=1
rm -f $P/logs/${TAG}.done
start=$(date +%s); ok=0
while :; do
  busy=$(mpstat -P 0-87 60 1 | awk '/Average/ && $2 ~ /^[0-9]+$/ {s+=100-$NF; n++} END{printf "%.0f", s/n}')
  waited=$(( ($(date +%s) - start) / 60 ))
  echo "$(date '+%F %T') cores 0-87 mean busy ${busy}% (waited ${waited} min)" >> $LOG
  if [ "$busy" -lt "$MAXBUSY" ]; then ok=$((ok+1)); else ok=0; fi
  if [ $ok -ge 2 ]; then echo "$(date '+%F %T') idle -> launching" >> $LOG; break; fi
  if [ $waited -ge $MAXWAIT ]; then echo "$(date '+%F %T') max wait reached -> launching anyway" >> $LOG; break; fi
done
: > $P/logs/${TAG}.pids
$PY $P/scripts/queue_runner.py --jobs $JOBS \
  --primary 0-15 16-31 32-39 40-47 48-55 56-63 --opportunistic 64-71 72-79 80-87 \
  --logdir $P/logs --pidfile $P/logs/${TAG}.pids --idle_pct 8 --poll 60 > $P/logs/queue_runner_${TAG}.out 2>&1
echo "$(date '+%F %T') queue_runner exited $?" >> $LOG
touch $P/logs/${TAG}.done
