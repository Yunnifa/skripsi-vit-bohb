#!/bin/bash
# ==============================================================================
# run_bohb.sh — BOHB meta18 + meta3 PARALEL, dengan CADANGAN OTOMATIS tiap 30 menit
#
# Jalankan di dalam tmux:
#   bash /workspace/run_bohb.sh            # 50 iterasi, max budget 27 (default)
#   bash /workspace/run_bohb.sh 30 27      # 30 iterasi (lebih cepat), max budget 27
#
# Cadangan: /workspace/backup_bohb.tar.gz diperbarui tiap 30 menit (CSV, JSON, log, model head).
#   -> DOWNLOAD file ini secara berkala. Kalau Pod mati, jalankan ulang script ini di Pod baru
#      setelah mengekstrak backup: BOHB melanjutkan dari evaluasi yang tercatat.
# ==============================================================================
cd /workspace
ITERS=${1:-50}
MAXB=${2:-27}
export OMP_NUM_THREADS=1
date +%s > bohb_start_time.txt
echo "=== BOHB mulai $(date) | iters=$ITERS max_budget=$MAXB ==="

backup() {
  tar -czf backup_bohb_tmp.tar.gz checkpoints/bohb_mlp_*/ bohb_mlp_*.log bohb_start_time.txt 2>/dev/null \
    && mv backup_bohb_tmp.tar.gz backup_bohb.tar.gz \
    && echo "[backup] $(date '+%H:%M') -> backup_bohb.tar.gz ($(du -h backup_bohb.tar.gz | cut -f1))"
}
( while true; do sleep 1800; backup; done ) &
BK=$!

python3 bohb_head_mlp_v2.py meta18 --iters $ITERS --max_budget $MAXB 2>&1 | tee -a bohb_mlp_meta18.log &
P1=$!
python3 bohb_head_mlp_v2.py meta3  --iters $ITERS --max_budget $MAXB 2>&1 | tee -a bohb_mlp_meta3.log &
P2=$!
wait $P1 $P2
kill $BK 2>/dev/null
backup

echo "=== BOHB selesai $(date) ==="
python3 buat_excel.py || true
tar -czf hasil_bohb_final.tar.gz hasil_lengkap.xlsx perbandingan.csv checkpoints/bohb_mlp_*/ bohb_mlp_*.log 2>/dev/null
ls -lh hasil_bohb_final.tar.gz backup_bohb.tar.gz
echo "✅ DOWNLOAD hasil_bohb_final.tar.gz SEKARANG, baru stop Pod."
