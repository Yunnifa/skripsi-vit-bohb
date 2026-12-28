#!/bin/bash
# ==============================================================================
# lanjut_dari_backup.sh — lanjutkan BOHB + analisis dari file backup, TANPA dataset & tanpa training ViT
#
# Dipakai kalau isi /workspace hilang (misalnya pod berhenti saat maintenance).
#   1. Upload ke /workspace: skripsi-vit-bohb-4eksperimen-v4.zip, backup1_esensial.tar.gz,
#      (opsional) backup1_bobot_vit.tar.gz, (opsional, lebih baru) backup2_bohb.tar.gz
#   2. cd /workspace && unzip -o skripsi-vit-bohb-4eksperimen-v4.zip && cp -r skripsi-vit-bohb/. /workspace/
#   3. Upload file ini juga ke /workspace, lalu:  tmux new -s ulang   ->   bash /workspace/lanjut_dari_backup.sh
# BOHB melanjutkan dari evaluasi terakhir di bohb_runs_*.csv (evaluasi yang sudah ada tidak diulang).
# ==============================================================================
set -eo pipefail
META=${META:-meta18}; ITERS=${ITERS:-50}; SEEDS=42,43,44,45,46
BOHB_ARGS="--iters ${ITERS} --min_budget 3 --max_budget 27 --final_seeds ${SEEDS} --refit --tune_schedule"
cd /workspace
log() { echo -e "\n=== $(date '+%d/%m %H:%M') | $* ==="; }

log "Cek file"
for f in backup1_esensial.tar.gz bohb_head_mlp_v2.py analisis_hasil.py; do
  [ -f "$f" ] || { echo "!!! $f belum ada di /workspace"; exit 1; }
done

log "Library"
python3 -c "import torch, transformers, ConfigSpace, hpbandster, scipy, matplotlib, openpyxl" 2>/dev/null || {
  pip install -q "numpy==1.26.4" "pandas==2.2.2" "scikit-learn==1.4.2" "Pillow==10.3.0" "transformers==4.40.2" scipy matplotlib openpyxl Cython
  pip install -q --no-build-isolation "ConfigSpace==0.4.21"
  pip install -q hpbandster==0.7.4; }
python3 -c "import torch, ConfigSpace, hpbandster; print('torch', torch.__version__, '| CUDA', torch.cuda.is_available(), '| ConfigSpace', ConfigSpace.__version__)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee gpu_${META}.txt

C=checkpoints
if [ ! -f "${C}/vit_${META}_ft15_frozen30_aug/features/X_train.npy" ]; then
  log "Ekstrak backup1_esensial (fitur, prediksi ViT, progres BOHB)"
  tar -xzf backup1_esensial.tar.gz
  [ -f backup1_bobot_vit.tar.gz ] && { log "Ekstrak backup1_bobot_vit"; tar -xzf backup1_bobot_vit.tar.gz; }
  # backup2 lebih baru: menimpa progres BOHB dari backup1
  [ -f backup2_bohb.tar.gz ] && { log "Ekstrak backup2_bohb (progres BOHB terbaru)"; tar -xzf backup2_bohb.tar.gz; }
else
  echo "Fitur sudah ada, ekstrak dilewati"
fi

log "Rapikan CSV progres BOHB (buang baris terpotong kalau backup diambil saat file sedang ditulis)"
python3 - << 'PYEOF'
import glob, pandas as pd
for f in sorted(glob.glob("/workspace/checkpoints/bohb_mlp_*/bohb_runs_*.csv")):
    try:
        d = pd.read_csv(f, on_bad_lines="skip")
    except Exception as e:
        print(f"!!! {f} tidak terbaca ({e}); file dipindah, BOHB mulai dari awal untuk pencarian ini")
        import os; os.rename(f, f + ".rusak"); continue
    n = len(d); d = d.dropna()      # baris terpotong punya kolom kosong
    d.to_csv(f, index=False)
    print(f"   {f.split('/')[-2]}: {len(d)} evaluasi dipakai ({n - len(d)} baris dibuang)")
PYEOF

log "BOHB di kedua set fitur (paralel, melanjutkan dari CSV)"
python3 bohb_head_mlp_v2.py ${META} ${BOHB_ARGS} \
  --feat_dir /workspace/${C}/vit_${META}_ft15_frozen30/features --out_dir /workspace/${C}/bohb_mlp_${META}_ft15 \
  >> bohb_mlp_${META}.log 2>&1 &
P1=$!
python3 bohb_head_mlp_v2.py ${META} ${BOHB_ARGS} \
  --feat_dir /workspace/${C}/vit_${META}_ft15_frozen30_aug/features --out_dir /workspace/${C}/bohb_mlp_${META}_ft15_aug \
  >> bohb_mlp_${META}_aug.log 2>&1 &
P2=$!
echo "BOHB jalan di background. Pantau: tail -f /workspace/bohb_mlp_${META}.log /workspace/bohb_mlp_${META}_aug.log"
S1=0; S2=0; wait $P1 || S1=$?; wait $P2 || S2=$?
[ $S1 -eq 0 ] && [ $S2 -eq 0 ] || { echo "!!! BOHB gagal (kode $S1 / $S2). Cek log, lalu jalankan ulang perintah yang sama."; exit 1; }

log "Analisis"
python3 analisis_hasil.py ${META} 2>&1 | tee analisis_${META}.log

log "Paket hasil"
V=${C}/vit_${META}_ft15_frozen30; B=${C}/bohb_mlp_${META}_ft15
tar -czf hasil_kecil_${META}.tar.gz analisis_${META} \
  ${V}/preds ${V}/*.csv ${V}/*.json ${V}/features/info.json ${V}_aug/preds ${V}_aug/*.csv ${V}_aug/*.json ${V}_aug/features/info.json \
  ${B}/*.csv ${B}/*.json ${B}/*.npy ${B}/seeds ${B}_aug/*.csv ${B}_aug/*.json ${B}_aug/*.npy ${B}_aug/seeds \
  *.log gpu_${META}.txt
tar -czf hasil_lengkap_${META}.tar.gz --exclude='last_phase*' analisis_${META} ${V} ${V}_aug ${B} ${B}_aug *.log gpu_${META}.txt
ls -lh hasil_kecil_${META}.tar.gz hasil_lengkap_${META}.tar.gz
log "SELESAI. Download KEDUA file .tar.gz di atas sebelum mematikan pod."
