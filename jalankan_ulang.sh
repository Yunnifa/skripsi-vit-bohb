#!/bin/bash
# ==============================================================================
# jalankan_ulang.sh — ulang penuh 4 eksperimen di server, lalu analisis & paket hasil
#
#   1a. ViT tanpa augmentasi (ft15 + frozen30)   -> E1 + fitur untuk E2/E3
#   1b. ViT dengan augmentasi (AUGMENT=1)         -> E1a + fitur untuk E4
#   2.  BOHB di kedua set fitur (paralel di GPU yang sama), latih ulang final 5 seed, refit
#         fitur tanpa augmentasi -> E2 (head default), E3 (head BOHB), E3 + refit
#         fitur augmentasi       -> E2a (head default), E4 (head BOHB), E4 + refit
#   3.  analisis_hasil.py -> kurva, statistik, tabel (CPU)
#   4.  hasil_kecil_<meta>.tar.gz (kirim ke Claude) dan hasil_lengkap_<meta>.tar.gz (SIMPAN)
#
# Pakai (dari /workspace, di dalam tmux):
#   bash jalankan_ulang.sh                 # semua dicari ulang (disarankan)
#   bash jalankan_ulang.sh config_lama     # E3 memakai konfigurasi BOHB lama; E4 tetap dicari
#   bash jalankan_ulang.sh penuh meta3     # jalur meta3
#   ITERS=30 bash jalankan_ulang.sh        # BOHB 30 iterasi (±200 evaluasi), default 50 (±337)
# Kalau terputus: jalankan ulang perintah yang sama, tiap tahap melanjutkan dari checkpoint/CSV.
# ==============================================================================
set -eo pipefail
MODE=${1:-penuh}; META=${2:-meta18}
SEEDS=42,43,44,45,46
ITERS=${ITERS:-50}     # jumlah iterasi BOHB (±337 evaluasi per pencarian); ubah dengan ITERS=30 bash jalankan_ulang.sh
BOHB_ARGS="--iters ${ITERS} --min_budget 3 --max_budget 27 --final_seeds ${SEEDS} --refit --tune_schedule"   # budget 3/9/27 sama dengan run terbaik sebelumnya
cd /workspace
log() { echo -e "\n=== $(date '+%d/%m %H:%M') | $* ==="; }

log "Cek data & paket"
for f in nih14_data/data_with_history.pkl nih14_data/train_val_list.txt nih14_data/test_list.txt nih14_data/Data_Entry_2017_v2020.csv; do
  [ -f "$f" ] || { echo "!!! $f belum ada. Jalankan dulu: bash setup_all.sh"; exit 1; }
done
n=$(ls nih14_data/images_resized | wc -l)
[ "$n" -ge 112120 ] || { echo "!!! images_resized baru $n dari 112120. Jalankan dulu: bash setup_all.sh"; exit 1; }
python3 -c "import scipy, matplotlib, openpyxl" 2>/dev/null || pip install -q scipy matplotlib openpyxl
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee gpu_${META}.txt

log "1a/3 ViT ${META} tanpa augmentasi"
python3 vit_${META}_ft15_frozen30.py 2>&1 | tee -a train_${META}_ft15_frozen30.log
log "1b/3 ViT ${META} dengan augmentasi"
AUGMENT=1 python3 vit_${META}_ft15_frozen30.py 2>&1 | tee -a train_${META}_ft15_frozen30_aug.log

log "2/3 BOHB di kedua set fitur (paralel, mode: ${MODE})"
EXTRA=""; [ "$MODE" = "config_lama" ] && EXTRA="--reuse_config config_lama/best_config_BOHB_MLP_${META}_ft15.json"
C=/workspace/checkpoints
python3 bohb_head_mlp_v2.py ${META} ${BOHB_ARGS} ${EXTRA} \
  --feat_dir ${C}/vit_${META}_ft15_frozen30/features --out_dir ${C}/bohb_mlp_${META}_ft15 \
  > bohb_mlp_${META}.log 2>&1 &
P1=$!
python3 bohb_head_mlp_v2.py ${META} ${BOHB_ARGS} \
  --feat_dir ${C}/vit_${META}_ft15_frozen30_aug/features --out_dir ${C}/bohb_mlp_${META}_ft15_aug \
  > bohb_mlp_${META}_aug.log 2>&1 &
P2=$!
echo "BOHB jalan di background. Pantau: tail -f /workspace/bohb_mlp_${META}.log /workspace/bohb_mlp_${META}_aug.log"
S1=0; S2=0; wait $P1 || S1=$?; wait $P2 || S2=$?
[ $S1 -eq 0 ] && [ $S2 -eq 0 ] || { echo "!!! BOHB gagal (kode $S1 / $S2). Cek log, lalu jalankan ulang perintah yang sama."; exit 1; }

log "3/3 Analisis"
python3 analisis_hasil.py ${META} 2>&1 | tee analisis_${META}.log

log "Paket hasil"
V=${C#/workspace/}/vit_${META}_ft15_frozen30; B=${C#/workspace/}/bohb_mlp_${META}_ft15
# kecil (beberapa MB): cukup untuk analisis ulang, kirim ini ke Claude
tar -czf hasil_kecil_${META}.tar.gz analisis_${META} \
  ${V}/preds ${V}/*.csv ${V}/*.json ${V}/features/info.json ${V}_aug/preds ${V}_aug/*.csv ${V}_aug/*.json ${V}_aug/features/info.json \
  ${B}/*.csv ${B}/*.json ${B}/*.npy ${B}/seeds ${B}_aug/*.csv ${B}_aug/*.json ${B}_aug/*.npy ${B}_aug/seeds \
  *.log gpu_${META}.txt
# lengkap: + fitur numpy & bobot model. SIMPAN di laptop/Drive supaya tidak perlu training ulang lagi
tar -czf hasil_lengkap_${META}.tar.gz --exclude='last_phase*' analisis_${META} ${V} ${V}_aug ${B} ${B}_aug *.log gpu_${META}.txt
ls -lh hasil_kecil_${META}.tar.gz hasil_lengkap_${META}.tar.gz
log "SELESAI. Download KEDUA file .tar.gz di atas sebelum destroy instance."
