#!/usr/bin/env python3
# ==============================================================================
# kurva_per_penyakit.py — satu gambar per penyakit (ROC + Precision-Recall, E1–E4) dan
# kurva ROC 14 penyakit gaya Huang untuk SEMUA eksperimen (termasuk E1a, E2a, refit). CPU saja.
#   python3 kurva_per_penyakit.py meta18 [--root /workspace/checkpoints] [--out /workspace/analisis_meta18]
# ==============================================================================
import os, glob, argparse
import numpy as np
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("meta", choices=["meta3", "meta18"])
ap.add_argument("--root", default="/workspace/checkpoints")
ap.add_argument("--out", default=None)
args = ap.parse_args()
M = args.meta; R = args.root
OUT = os.path.join(args.out or f"/workspace/analisis_{M}", "per_penyakit"); os.makedirs(OUT, exist_ok=True)
V, VA, B, BA = (f"{R}/vit_{M}_ft15_frozen30", f"{R}/vit_{M}_ft15_frozen30_aug",
                f"{R}/bohb_mlp_{M}_ft15", f"{R}/bohb_mlp_{M}_ft15_aug")
L = f"BOHB_MLP_{M}_ft15"
C = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia", "Pneumothorax",
     "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
TXT, TXT2, GRID = "#191919", "#666666", "#e3e3e3"
SERI = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GAYA = {"E1": (SERI[0], ":", 1.7), "E2": (SERI[1], "--", 1.6), "E3": (SERI[2], "-", 1.7), "E4": (SERI[3], "-", 2.0)}
plt.rcParams.update({"savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9, "axes.edgecolor": "#bdbdbd",
                     "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlecolor": TXT, "text.color": TXT,
                     "axes.labelcolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False})

one = lambda p: (sorted(glob.glob(p)) or [None])[0]
Y = np.load(f"{V}/preds/test_labels.npy"); YV = np.load(f"{V}/preds/val_labels.npy")
EKS = {  # kode: (nama, test, prediksi untuk threshold, label untuk threshold)
    "E1": ("E1: ViT ft15+frozen30", one(f"{V}/preds/test_preds_*.npy"), one(f"{V}/preds/val_preds_*.npy"), None),
    "E2": ("E2: head default", f"{B}/test_preds_{L}_default.npy", f"{B}/val_preds_{L}_default.npy", None),
    "E3": ("E3: head BOHB", f"{B}/test_preds_{L}_bohb.npy", f"{B}/val_preds_{L}_bohb.npy", None),
    "E4": ("E4: augmentasi + head BOHB", f"{BA}/test_preds_{L}_bohb.npy", f"{BA}/val_preds_{L}_bohb.npy", None),
    "E1a": ("E1a: ViT + augmentasi", one(f"{VA}/preds/test_preds_*.npy"), one(f"{VA}/preds/val_preds_*.npy"), None),
    "E2a": ("E2a: head default, fitur augmentasi", f"{BA}/test_preds_{L}_default.npy", f"{BA}/val_preds_{L}_default.npy", None),
    "E3r": ("E3 + refit", f"{B}/test_preds_{L}_bohb_refit.npy", f"{B}/oof_preds_{L}_bohb_refit.npy", f"{B}/oof_labels.npy"),
    "E4r": ("E4 + refit", f"{BA}/test_preds_{L}_bohb_refit.npy", f"{BA}/oof_preds_{L}_bohb_refit.npy", f"{BA}/oof_labels.npy"),
}
D = {}
for k, (nm, ft, fv, fy) in EKS.items():
    if ft and fv and os.path.exists(ft) and os.path.exists(fv):
        D[k] = {"nama": nm, "p": np.load(ft), "v": np.load(fv), "vy": np.load(fy) if fy else YV}
print("Eksperimen:", ", ".join(D))

def youden_th(p, y):
    fpr, tpr, t = roc_curve(y, p); j = tpr - fpr; j[~np.isfinite(t)] = -np.inf; return t[np.argmax(j)]

UT = [k for k in ("E1", "E2", "E3", "E4") if k in D]

# 1) satu gambar per penyakit: ROC (dengan titik kerja Youden) + Precision-Recall
for c, nama in enumerate(C):
    y = Y[:, c]; prev = y.mean()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.9))
    a1.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#9e9e9e")
    a2.axhline(prev, ls="--", lw=0.8, color="#9e9e9e", label=f"model acak (prevalensi {prev:.3f})")
    for k in UT:
        e = D[k]; w, ls, lw = GAYA[k]; p = e["p"][:, c]
        fpr, tpr, _ = roc_curve(y, p); auc = roc_auc_score(y, p)
        a1.plot(fpr, tpr, color=w, ls=ls, lw=lw, label=f"{e['nama']} (AUC {auc:.3f})")
        th = youden_th(e["v"][:, c], e["vy"][:, c]); b = p > th
        sens = (b & (y == 1)).sum() / max(1, (y == 1).sum()); spec = (~b & (y == 0)).sum() / max(1, (y == 0).sum())
        a1.scatter(1 - spec, sens, s=34, color=w, edgecolor="white", linewidth=1, zorder=4)
        pr, rc, _ = precision_recall_curve(y, p)
        a2.plot(rc, pr, color=w, ls=ls, lw=lw, label=f"{e['nama']} (AP {average_precision_score(y, p):.3f})")
    a1.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate (1 − specificity)", ylabel="True positive rate (sensitivity)")
    a1.set_title("Kurva ROC (titik = threshold Youden dari val)")
    a1.legend(loc="lower right", fontsize=7.8)
    a2.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="Recall (sensitivity)", ylabel="Precision")
    a2.set_title("Kurva Precision-Recall"); a2.legend(loc="upper right", fontsize=7.8)
    fig.suptitle(f"{nama.replace('_', ' ')} — {int(y.sum()):,} positif dari {len(y):,} gambar test",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"{c+1:02d}_{nama}.png")); plt.close(fig)
    print(f"   🖼  per_penyakit/{c+1:02d}_{nama}.png")

# 2) ROC 14 penyakit gaya Huang untuk semua eksperimen (dibagi 2 panel x 7 penyakit)
for k, e in D.items():
    fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for j, ax in enumerate(axs):
        ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#9e9e9e")
        for i, c in enumerate(range(7 * j, 7 * j + 7)):
            fpr, tpr, _ = roc_curve(Y[:, c], e["p"][:, c])
            ax.plot(fpr, tpr, color=SERI[i], lw=1.5,
                    label=f"{C[c].replace('_', ' ')} ({roc_auc_score(Y[:, c], e['p'][:, c]):.3f})")
        ax.legend(loc="lower right", fontsize=8, title="Penyakit (AUC)", title_fontsize=8)
        ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel="False positive rate")
    axs[0].set_ylabel("True positive rate")
    fig.suptitle(f"Kurva ROC 14 penyakit — {e['nama']} (macro AUC {roc_auc_score(Y, e['p'], average='macro'):.4f})",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"roc_14_penyakit_{k}.png")); plt.close(fig)
    print(f"   🖼  per_penyakit/roc_14_penyakit_{k}.png")
# 3) ROC 14 penyakit dalam SATU grafik (seperti Figure 7 Huang dkk.).
#    14 garis dibedakan dengan 7 warna x 2 gaya garis (penyakit 1–7 garis penuh, 8–14 putus-putus).
for k, e in D.items():
    fig, ax = plt.subplots(figsize=(6.6, 5.6))
    ax.plot([0, 1], [0, 1], ls="--", lw=1.0, color="#ec4647", alpha=0.8)
    for c in range(14):
        fpr, tpr, _ = roc_curve(Y[:, c], e["p"][:, c])
        ax.plot(fpr, tpr, color=SERI[c % 7], ls="-" if c < 7 else (0, (4, 1.6)), lw=1.3,
                label=f"{C[c]} ({roc_auc_score(Y[:, c], e['p'][:, c]):.3f})")
    ax.set(xlim=(-0.05, 1.05), ylim=(-0.05, 1.05), xlabel="False positive rate", ylabel="True positive rate")
    ax.grid(ls="--", alpha=0.7)
    ax.legend(loc="lower right", fontsize=7.4, frameon=True, framealpha=0.95, edgecolor="#cfcfcf",
              title=f"macro AUC {roc_auc_score(Y, e['p'], average='macro'):.4f}", title_fontsize=7.6,
              handlelength=2.6)
    ax.set_title(f"Kurva ROC 14 penyakit — {e['nama']}", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, f"roc_14_satu_grafik_{k}.png")); plt.close(fig)
    print(f"   🖼  per_penyakit/roc_14_satu_grafik_{k}.png")
print(f"✅ Selesai: {OUT}")
