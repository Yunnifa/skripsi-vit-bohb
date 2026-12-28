#!/bin/bash
# ==============================================================================
# setup_all.sh — download, extract, resize ChestX-ray14 + buat data_with_history.pkl (H2)
# HANYA dipakai kalau fitur ViT TIDAK ada (jalur B). Jalur A (punya fitur) tidak perlu ini.
# Jalankan: bash /workspace/setup_all.sh   (aman diulang, bagian yang selesai dilewati)
# ==============================================================================
set -e
D=/workspace/nih14_data
mkdir -p $D && cd $D

if [ "$(ls $D/images_resized 2>/dev/null | wc -l)" -lt 112120 ]; then
  echo "=== [1/4] Download $(date) ==="
  links=(vfk49d74nhbxq3nqjg0900w5nvkorp5c i28rlmbvmfjbl8p2n3ril0pptcmcu9d1 f1t00wrtdk94satdfb9olcolqx20z2jp
         0aowwzs5lhjrceb3qp67ahp0rd1l1etg v5e3goj22zr6h8tzualxfsqlqaygfbsn asi7ikud9jwnkrnkj99jnpfkjdes7l6l
         jn1b4mw4n6lnh74ovmcjb8y48h8xj07n tvpxmn7qyrgl0w8wfh9kqfjskv6nmm1j upyy3ml7qdumlgk2rfcvlb9k6gvqq2pj
         l6nilvfa9cg3s28tqv1qc1olm3gnz54p hhq8fkdgvcari67vfhs7ppg2w6ni4jze ioqwiy20ihqwyr8pf4c24eazhh281pbu)
  for i in "${!links[@]}"; do
    fn=$(printf "images_%02d.tar.gz" $((i+1)))
    echo "--- $fn"
    wget -c -q --show-progress --tries=20 --waitretry=10 --retry-connrefused \
         -O "$fn" "https://nihcc.box.com/shared/static/${links[$i]}.gz"
  done

  echo "=== [2/4] Extract $(date) ==="
  for f in images_*.tar.gz; do echo "--- $f"; tar --no-same-owner -xzf "$f" && rm -f "$f"; done
  n=$(find images -name "*.png" | wc -l)
  echo "PNG: $n (target 112120)"
  [ "$n" -eq 112120 ] || { echo "!!! Jumlah PNG kurang, berhenti"; exit 1; }
  rm -f images_*.tar.gz

  echo "=== [3/4] Resize $(date) ==="
  python3 - << 'PYEOF'
import os, time
from pathlib import Path
from PIL import Image
from concurrent.futures import ThreadPoolExecutor
B = "/workspace/nih14_data"; O = os.path.join(B, "images_resized"); os.makedirs(O, exist_ok=True)
files = list(Path(B, "images").glob("*.png"))
def one(p):
    d = os.path.join(O, p.stem + ".jpg")
    if not os.path.exists(d):
        Image.open(p).convert("RGB").resize((224, 224), Image.BILINEAR).save(d, "JPEG", quality=95)
t0 = time.time()
with ThreadPoolExecutor(16) as ex:
    for i, _ in enumerate(ex.map(one, files), 1):
        if i % 20000 == 0: print(f"  {i:,} ({time.time()-t0:.0f}s)", flush=True)
print(f"JPG: {len(list(Path(O).glob('*.jpg'))):,} (target 112,120)")
PYEOF
else
  echo "=== images_resized sudah lengkap, skip download/extract/resize ==="
fi

echo "=== [4/4] File upload & history $(date) ==="
for f in Data_Entry_2017_v2020.csv train_val_list.txt test_list.txt; do
  [ -f /workspace/$f ] && mv /workspace/$f $D/
  [ -f $D/$f ] || { echo "!!! $f belum ada. Upload ke /workspace lalu jalankan ulang: bash /workspace/setup_all.sh"; exit 1; }
done

python3 - << 'PYEOF'
import os, pandas as pd, numpy as np
B = "/workspace/nih14_data"
C = ["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule","Pneumonia",
     "Pneumothorax","Consolidation","Edema","Emphysema","Fibrosis","Pleural_Thickening","Hernia"]
N = len(C)
df = pd.read_csv(os.path.join(B, "Data_Entry_2017_v2020.csv")); df.columns = df.columns.str.strip()
df["patient_id"] = df["Image Index"].str[:8]
def enc(s):
    v = np.zeros(N + 1, dtype=np.float32); l = [] if pd.isna(s) else s.split("|")
    for i, c in enumerate(C):
        if c in l: v[i] = 1.0
    if v[:N].sum() == 0: v[N] = 1.0
    return v
df["vec"] = df["Finding Labels"].apply(enc)
sick  = df["vec"].apply(lambda v: v[:N].sum() > 0)
n_img = df.groupby("patient_id")["Image Index"].transform("count")
first = df["Follow-up #"] == df.groupby("patient_id")["Follow-up #"].transform("min")
src   = first & (n_img > 1) & sick          # H2
hmap  = dict(zip(df.loc[src, "patient_id"], df.loc[src, "vec"]))
h = np.zeros(N + 1, dtype=np.float32); h[N] = 1.0
keep = df[~src].copy(); keep["history_vec"] = keep["patient_id"].map(lambda p: hmap.get(p, h))
print(f"Dibuang: {src.sum():,} (target 4,687) | Tersisa: {len(keep):,} (target 107,433) | "
      f"Label: {int(np.vstack(keep['vec'].values)[:, :N].sum()):,} (target 74,629)")
keep[["Image Index", "history_vec"]].to_pickle(os.path.join(B, "data_with_history.pkl"))
print("Saved data_with_history.pkl")
PYEOF
echo "=== SETUP SELESAI $(date) ==="
