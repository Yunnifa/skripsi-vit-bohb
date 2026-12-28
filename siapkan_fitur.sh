#!/bin/bash
# ==============================================================================
# siapkan_fitur.sh — JALUR A: pakai fitur ViT yang sudah didownload (fitur_model.tar)
# Gabungkan part (kalau diupload terpisah), ekstrak, lalu cek isi fitur.
# Jalankan: bash /workspace/siapkan_fitur.sh
# ==============================================================================
set -e
cd /workspace

if [ ! -f fitur_model.tar ] && ls fitur_model.part_* >/dev/null 2>&1; then
  echo "=== Menggabungkan part ==="
  ls -lh fitur_model.part_*
  cat fitur_model.part_* > fitur_model.tar
fi
[ -f fitur_model.tar ] || { echo "!!! fitur_model.tar / fitur_model.part_* belum diupload ke /workspace"; exit 1; }
ls -lh fitur_model.tar

if [ -f fitur_model.md5 ]; then
  echo "=== Cek MD5 ==="
  grep " fitur_model.tar" fitur_model.md5 | md5sum -c - || { echo "!!! MD5 tidak cocok, file rusak. Upload ulang."; exit 1; }
fi

echo "=== Ekstrak ==="
tar -xf fitur_model.tar
python3 - << 'PYEOF'
import numpy as np, json, os, sys
ok = True
for m in ["meta3", "meta18"]:
    d = f"/workspace/checkpoints/vit_{m}_ft15_frozen30/features"
    print(f"--- {m}: {d}")
    if not os.path.isdir(d):
        print("   !!! folder tidak ada"); ok = False; continue
    exp = {"train": 74333, "val": 8147, "test": 24953}
    for s, n in exp.items():
        X = np.load(f"{d}/X_{s}.npy", mmap_mode="r"); M = np.load(f"{d}/M_{s}.npy"); Y = np.load(f"{d}/Y_{s}.npy")
        good = X.shape == (n, 768) and M.shape == (n, 18) and Y.shape == (n, 14) and np.isfinite(X[:1000]).all()
        ok &= good
        print(f"   {s:<5} X{X.shape} M{M.shape} Y{Y.shape} {'OK' if good else '!!! SALAH'}")
    info = json.load(open(f"{d}/info.json"))
    print(f"   sumber: epoch {info['phase1_best_epoch']} fase 1, val AUC {info['phase1_best_val_auc']:.4f}")
print("\n✅ FITUR SIAP" if ok else "\n❌ ADA MASALAH, jangan jalankan BOHB dulu"); sys.exit(0 if ok else 1)
PYEOF
