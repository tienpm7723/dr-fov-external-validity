#!/usr/bin/env bash
# Phase 1a: owner CNN, YOLO26-cls n/s/m, ViT-S/B, Swin-T/S. Each job pinned to idle physical cores
# (+ their hyperthread siblings for data loading). Jobs are detached (setsid nohup) and survive the session.
set -u
P=/mnt/nas/earth/TienPM/Research/Diabetic_Retinopathy_benchmark
D=/mnt/nas/earth/TienPM/Data/CV/Diabetic_Retinopathy
PY=/home/tien.pham/.conda/envs/dr_retina/bin/python
export HF_HOME=$P/weights/hf TORCH_HOME=$P/weights/torch YOLO_CONFIG_DIR=$P/weights/ultra_cfg PYTHONUNBUFFERED=1
RUNS=$P/runs; mkdir -p $RUNS $P/logs
: > $P/logs/phase1a.pids
launch () {  # name cores threads cmd...
  local name=$1 cores=$2 th=$3; shift 3
  OMP_NUM_THREADS=$th MKL_NUM_THREADS=$th setsid nohup nice -n 10 taskset -c $cores "$@" > $P/logs/$name.log 2>&1 < /dev/null &
  echo "$name $! $cores" >> $P/logs/phase1a.pids
}
TR="$PY $P/scripts/train_timm.py --data $D --out $RUNS --epochs 30 --patience 7 --batch 32 --tta 1 --seed 42"
TF="--lr 1e-4 --head_lr_mult 10 --wd 0.05 --warmup_epochs 1 --aug basic --workers 3"
launch vit_b16 0-15,128-143 16 $TR --run_name vit_b16 --model vit_base_patch16_224.augreg2_in21k_ft_in1k $TF --threads 16
launch swin_s 16-31,144-159 16 $TR --run_name swin_s --model swin_small_patch4_window7_224.ms_in22k_ft_in1k $TF --threads 16
launch swin_t 32-39,160-167 8 $TR --run_name swin_t --model swin_tiny_patch4_window7_224.ms_in22k_ft_in1k $TF --threads 8
launch vit_s16 40-47,168-175 8 $TR --run_name vit_s16 --model vit_small_patch16_224.augreg_in21k_ft_in1k $TF --threads 8
YO="$PY $P/scripts/train_yolo_cls.py --data $D --view $P/data_yolo_view --out $RUNS --epochs 50 --patience 10 --batch 32 --seed 42"
launch yolo26m 48-55,176-183 8 $YO --run_name yolo26m_cls --weights $P/weights/yolo26m-cls.pt --threads 8
launch yolo26s 56-63,184-191 8 $YO --run_name yolo26s_cls --weights $P/weights/yolo26s-cls.pt --threads 8
launch yolo26n 240-247 8 $YO --run_name yolo26n_cls --weights $P/weights/yolo26n-cls.pt --threads 8
launch owner_cnn 248-255 8 $PY $P/scripts/train_timm.py --data $D --out $RUNS --run_name owner_cnn --model owner_cnn \
  --img_size 255 --batch 64 --lr 1e-4 --head_lr_mult 1 --wd 0 --warmup_epochs 0 --sched none --epochs 60 --patience 1000 \
  --select loss --drop_rate 0.15 --aug owner --optimizer adam --pretrained 0 --tta 0 --threads 8 --workers 3 --seed 42
cat $P/logs/phase1a.pids
