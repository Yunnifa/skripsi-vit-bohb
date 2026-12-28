#!/usr/bin/env python3
# ==============================================================================
# cek_split.py — cek kebocoran data & perbedaan karakteristik train / val / test (CPU, ±10 detik)
# Split dibuat ulang PERSIS seperti vit_meta18_ft15_frozen30.py (seed 42, val 10% per pasien).
# Aman dijalankan bersamaan dengan training.   python3 cek_split.py
# ==============================================================================
import os
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

B = "/workspace/nih14_data"
C = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
     "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]

df = pd.read_csv(os.path.join(B, "Data_Entry_2017_v2020.csv")); df.columns = df.columns.str.strip()
df = df.merge(pd.read_pickle(os.path.join(B, "data_with_history.pkl"))[["Image Index", "history_vec"]],
              on="Image Index", how="inner")
df["img_path"] = df["Image Index"].apply(lambda x: os.path.join(B, "images_resized", os.path.splitext(x)[0] + ".jpg"))
df["patient_id"] = df["Image Index"].astype(str).str[:8]
df = df[df["img_path"].apply(os.path.exists)].reset_index(drop=True)
Y = np.array([[1.0 if c in str(s).split("|") else 0.0 for c in C] for s in df["Finding Labels"]])
H = np.array([list(v)[:14] for v in df["history_vec"]], dtype=float)

baca = lambda p: set(l.strip() for l in open(os.path.join(B, p)) if l.strip())
tv = df["Image Index"].isin(baca("train_val_list.txt")).values
te = df["Image Index"].isin(baca("test_list.txt")).values
tv_pts = df.loc[tv, "patient_id"].unique()
tr_pts, va_pts = train_test_split(tv_pts, test_size=0.10, random_state=42)
split = np.full(len(df), "", dtype=object)
split[tv & df.patient_id.isin(tr_pts).values] = "train"
split[tv & df.patient_id.isin(va_pts).values] = "val"
split[te] = "test"

print("=" * 78 + "\n1. CEK KEBOCORAN\n" + "=" * 78)
P = {s: set(df.patient_id[split == s]) for s in ("train", "val", "test")}
I = {s: set(df["Image Index"][split == s]) for s in ("train", "val", "test")}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    print(f"   pasien sama {a:>5} & {b:<5}: {len(P[a] & P[b]):>6,}   | gambar sama: {len(I[a] & I[b]):>6,}")
print(f"   gambar di train_val_list DAN test_list: {int((tv & te).sum()):,}")
print(f"   gambar tidak masuk split mana pun     : {int((split == '').sum()):,}")
ok = all(len(P[a] & P[b]) == 0 for a, b in (("train", "val"), ("train", "test"), ("val", "test")))
print(f"   ==> {'TIDAK ADA kebocoran pasien/gambar antar split' if ok else '!!! ADA KEBOCORAN'}")

print("\n" + "=" * 78 + "\n2. KARAKTERISTIK TIAP SPLIT (kenapa val dan test bisa berbeda)\n" + "=" * 78)
rows = []
for s in ("train", "val", "test"):
    m = split == s; d = df[m]
    ipp = d.groupby("patient_id").size()
    rows.append({"split": s, "gambar": f"{int(m.sum()):,}", "pasien": f"{d.patient_id.nunique():,}",
                 "foto/pasien": round(ipp.mean(), 2), "pasien >1 foto (%)": round(100 * (ipp > 1).mean(), 1),
                 "rata2 Follow-up #": round(d["Follow-up #"].mean(), 1),
                 "gambar sakit (%)": round(100 * (Y[m].sum(1) > 0).mean(), 1),
                 "label/gambar": round(Y[m].sum(1).mean(), 3),
                 "punya riwayat sakit (%)": round(100 * (H[m].sum(1) > 0).mean(), 1),
                 "posisi AP (%)": round(100 * (d["View Position"] == "AP").mean(), 1),
                 "umur rata2": round(pd.to_numeric(d["Patient Age"], errors="coerce").mean(), 1)})
pd.set_option("display.width", 250)
print(pd.DataFrame(rows).set_index("split").T.astype(str).to_string())

print("\nPrevalensi per penyakit (%):")
prev = pd.DataFrame({s: (100 * Y[split == s].mean(0)).round(2) for s in ("train", "val", "test")}, index=C)
prev["test/val"] = (prev["test"] / prev["val"]).round(2)
print(prev.to_string())
