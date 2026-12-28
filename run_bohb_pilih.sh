#!/bin/bash
# pakai: bash run_bohb_pilih.sh <exp_meta18> <exp_meta3> [iters] [max_budget]
cd /workspace
E18=${1:?exp meta18}; E3=${2:?exp meta3}; ITERS=${3:-50}; MAXB=${4:-30}
export OMP_NUM_THREADS=1
date +%s > bohb_start_time.txt
for x in "meta18 $E18" "meta3 $E3"; do set -- $x
  [ -f checkpoints/vit_$1_$2/features/X_train.npy ] || { echo "!!! fitur vit_$1_$2 tidak ada"; exit 1; }; done
echo "=== BOHB mulai $(date) | meta18<-$E18 | meta3<-$E3 | iters=$ITERS max_budget=$MAXB ==="
backup() { tar -czf backup_tmp.tar.gz checkpoints/bohb_mlp_*_$E18/ checkpoints/bohb_mlp_*_$E3/ bohb_mlp_*.log bohb_start_time.txt 2>/dev/null \
  && mv backup_tmp.tar.gz backup_bohb.tar.gz && echo "[backup] $(date '+%H:%M') -> backup_bohb.tar.gz"; }
( while true; do sleep 1800; backup; done ) & BK=$!
python3 bohb_head_mlp_v2.py meta18 --iters $ITERS --max_budget $MAXB \
  --feat_dir /workspace/checkpoints/vit_meta18_$E18/features --out_dir /workspace/checkpoints/bohb_mlp_meta18_$E18 \
  2>&1 | tee -a bohb_mlp_meta18.log &
P1=$!
python3 bohb_head_mlp_v2.py meta3 --iters $ITERS --max_budget $MAXB \
  --feat_dir /workspace/checkpoints/vit_meta3_$E3/features --out_dir /workspace/checkpoints/bohb_mlp_meta3_$E3 \
  2>&1 | tee -a bohb_mlp_meta3.log &
P2=$!
wait $P1 $P2; kill $BK 2>/dev/null; backup
python3 rekap_semua.py > rekap_semua.txt 2>&1
tar -czf hasil_bohb_$E18.tar.gz rekap_semua_eksperimen.xlsx rekap_semua.txt checkpoints/bohb_mlp_*_$E18/ checkpoints/bohb_mlp_*_$E3/ bohb_mlp_*.log 2>/dev/null
ls -lh hasil_bohb_$E18.tar.gz; echo "✅ $(date) SELESAI. DOWNLOAD hasil_bohb_$E18.tar.gz, baru destroy instance."
