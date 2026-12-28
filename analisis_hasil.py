#!/usr/bin/env python3
# ==============================================================================
# analisis_hasil.py — analisis lengkap semua eksperimen dari prediksi yang tersimpan (CPU saja)
#
# Eksperimen utama
#   E1  ViT fine-tune + frozen, tanpa augmentasi (model utuh, sumber fitur E2 & E3)
#   E2  MetaNet + head default di atas fitur E1
#   E3  MetaNet + head hasil BOHB di atas fitur E1
#   E4  ViT dengan augmentasi -> fitur -> MetaNet + head hasil BOHB (pencarian BOHB sendiri)
# Baris pendukung (untuk menjelaskan E4)
#   E1a ViT dengan augmentasi (model utuh, sumber fitur E4)
#   E2a head default di atas fitur E1a
# Baris refit (tambahan)
#   E3r / E4r  head BOHB dilatih ulang di train+val, threshold dari out-of-fold 5-fold
#
# Aturan yang ditetapkan SEBELUM melihat data test:
#   - threshold dipilih dari data validasi (refit: dari prediksi out-of-fold), tidak pernah dari test
#   - aturan utama Youden J; F1 maksimum dilaporkan sebagai pembanding
#   - model terbaik = val macro AUC tertinggi di antara E1–E4
#
# Statistik: DeLong per penyakit (+ koreksi Holm) dan bootstrap berpasangan per PASIEN (CI 95%).
# Jalankan: python3 analisis_hasil.py meta18      -> /workspace/analisis_meta18/
# ==============================================================================
import os, re, glob, json, argparse, warnings
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score, roc_curve, precision_recall_curve, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("meta", choices=["meta3", "meta18"])
ap.add_argument("--skema", default="ft15_frozen30")
ap.add_argument("--root", default="/workspace/checkpoints")
ap.add_argument("--log_dir", default="/workspace", help="folder log training (untuk waktu ekstraksi fitur)")
ap.add_argument("--out", default=None)
ap.add_argument("--n_boot", type=int, default=2000)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

M = args.meta
OUT = args.out or f"/workspace/analisis_{M}"
os.makedirs(OUT, exist_ok=True)
DIR = {"vit": f"{args.root}/vit_{M}_{args.skema}", "vit_aug": f"{args.root}/vit_{M}_{args.skema}_aug",
       "bohb": f"{args.root}/bohb_mlp_{M}_ft15", "bohb_aug": f"{args.root}/bohb_mlp_{M}_ft15_aug"}
LBL_B = f"BOHB_MLP_{M}_ft15"

CLASS_NAMES = ["Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule", "Pneumonia",
               "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]
K = len(CLASS_NAMES)
METRIK = ["macro_auc", "accuracy", "sensitivity", "specificity", "macro_f1"]
NAMA_METRIK = {"macro_auc": "AUC", "accuracy": "Accuracy", "sensitivity": "Sensitivity",
               "specificity": "Specificity", "macro_f1": "Macro F1"}

# ------------------------------------------------------------------------------
# Gaya grafik: warna kategori urutan tetap + gaya garis sebagai pembeda kedua
# ------------------------------------------------------------------------------
TXT, TXT2, GRID = "#191919", "#666666", "#e3e3e3"
SERI = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
GAYA = {"E1": (SERI[0], ":", 1.6), "E2": (SERI[1], "--", 1.5), "E3": (SERI[2], "-", 1.6), "E4": (SERI[3], "-", 1.9),
        "E1a": (SERI[3], "-", 1.6), "E2a": (SERI[1], ":", 1.5), "E3r": (SERI[2], "-.", 1.5), "E4r": (SERI[3], "-.", 1.5)}
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 300, "savefig.bbox": "tight", "font.size": 9,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TXT, "axes.titlesize": 10, "axes.titleweight": "bold",
    "axes.titlecolor": TXT, "xtick.color": TXT2, "ytick.color": TXT2, "text.color": TXT,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False, "lines.linewidth": 1.5, "hatch.linewidth": 0.6,
})

def simpan(fig, nama):
    fig.savefig(os.path.join(OUT, nama)); plt.close(fig); print(f"   🖼  {nama}")

def garis(ax, x, y, k, **kw):
    w, ls, lw = GAYA[k]; ax.plot(x, y, color=w, ls=ls, lw=lw, **kw)

# ------------------------------------------------------------------------------
# 1. Muat prediksi & label
# ------------------------------------------------------------------------------
def cari(pola):
    f = sorted(glob.glob(pola)); return f[0] if f else None

def wajib(pola):
    f = cari(pola)
    if f is None: raise SystemExit(f"❌ file tidak ditemukan: {pola}")
    return f

Y_VAL = np.load(wajib(f"{DIR['vit']}/preds/val_labels.npy"))
Y_TEST = np.load(wajib(f"{DIR['vit']}/preds/test_labels.npy"))
ids_test = pd.read_csv(wajib(f"{DIR['vit']}/preds/test_ids.csv"))["Image Index"].astype(str)
PASIEN = pd.factorize(ids_test.str[:8])[0]

EKS = {}
def tambah(kode, nama, kelompok, f_test, f_thr, f_thr_y, f_hist=None, bohb_dir=None):
    if not (f_test and os.path.exists(f_test) and f_thr and os.path.exists(f_thr)):
        print(f"   ⚠️  {kode} dilewati (file prediksi tidak ada)"); return
    t, v, vy = np.load(f_test), np.load(f_thr), np.load(f_thr_y)
    assert t.shape == Y_TEST.shape and v.shape == vy.shape, f"❌ ukuran prediksi {kode}"
    EKS[kode] = {"nama": nama, "kelompok": kelompok, "test": t, "thr_p": v, "thr_y": vy,
                 "thr_sumber": "out-of-fold train+val" if "oof" in f_thr else "validasi",
                 "val_auc": roc_auc_score(vy, v, average="macro") if "oof" not in f_thr else np.nan,
                 "hist": f_hist, "bohb_dir": bohb_dir}

for kunci, suf in (("bohb", ""), ("bohb_aug", "_aug")):
    for split in ("val", "test"):
        f = f"{DIR[kunci]}/{split}_labels.npy"
        if os.path.exists(f):
            assert np.array_equal(np.load(f), Y_VAL if split == "val" else Y_TEST), f"❌ urutan/label {split} {kunci} berbeda"
for k in ("vit_aug",):
    for split in ("val", "test"):
        f = f"{DIR[k]}/preds/{split}_labels.npy"
        if os.path.exists(f):
            assert np.array_equal(np.load(f), Y_VAL if split == "val" else Y_TEST), f"❌ urutan/label {split} {k} berbeda"

V, VA_, B, BA = DIR["vit"], DIR["vit_aug"], DIR["bohb"], DIR["bohb_aug"]
sk = args.skema.replace("_", "+")
tambah("E1", f"E1: ViT {sk}", "utama", cari(f"{V}/preds/test_preds_*.npy"), cari(f"{V}/preds/val_preds_*.npy"),
       f"{V}/preds/val_labels.npy", cari(f"{V}/history_*.csv"))
tambah("E2", "E2: head default", "utama", f"{B}/test_preds_{LBL_B}_default.npy", f"{B}/val_preds_{LBL_B}_default.npy",
       f"{V}/preds/val_labels.npy", f"{B}/history_{LBL_B}_default.csv", B)
tambah("E3", "E3: head BOHB", "utama", f"{B}/test_preds_{LBL_B}_bohb.npy", f"{B}/val_preds_{LBL_B}_bohb.npy",
       f"{V}/preds/val_labels.npy", f"{B}/history_{LBL_B}_bohb.csv", B)
tambah("E4", "E4: augmentasi + head BOHB", "utama", f"{BA}/test_preds_{LBL_B}_bohb.npy",
       f"{BA}/val_preds_{LBL_B}_bohb.npy", f"{V}/preds/val_labels.npy", f"{BA}/history_{LBL_B}_bohb.csv", BA)
tambah("E1a", f"E1a: ViT {sk} + augmentasi (sumber fitur E4)", "pendukung", cari(f"{VA_}/preds/test_preds_*.npy"),
       cari(f"{VA_}/preds/val_preds_*.npy"), f"{V}/preds/val_labels.npy", cari(f"{VA_}/history_*.csv"))
tambah("E2a", "E2a: head default, fitur augmentasi", "pendukung", f"{BA}/test_preds_{LBL_B}_default.npy",
       f"{BA}/val_preds_{LBL_B}_default.npy", f"{V}/preds/val_labels.npy", f"{BA}/history_{LBL_B}_default.csv", BA)
tambah("E3r", "E3 + refit (train+val)", "refit", f"{B}/test_preds_{LBL_B}_bohb_refit.npy",
       f"{B}/oof_preds_{LBL_B}_bohb_refit.npy", f"{B}/oof_labels.npy")
tambah("E4r", "E4 + refit (train+val)", "refit", f"{BA}/test_preds_{LBL_B}_bohb_refit.npy",
       f"{BA}/oof_preds_{LBL_B}_bohb_refit.npy", f"{BA}/oof_labels.npy")
for k in ("E1", "E2", "E3"):
    if k not in EKS: raise SystemExit(f"❌ {k} wajib ada")
UTAMA = [k for k in EKS if EKS[k]["kelompok"] == "utama"]
print(f"✅ Eksperimen: {', '.join(EKS)} | val {len(Y_VAL):,} | test {len(Y_TEST):,} gambar, "
      f"{PASIEN.max()+1:,} pasien | output -> {OUT}")

# ------------------------------------------------------------------------------
# 2. Threshold & metrik
# ------------------------------------------------------------------------------
def th_youden(p, y):
    th = np.full(K, 0.5)
    for c in range(K):
        fpr, tpr, t = roc_curve(y[:, c], p[:, c]); j = tpr - fpr; j[~np.isfinite(t)] = -np.inf
        th[c] = float(t[np.argmax(j)])
    return th

def th_f1max(p, y):
    th = np.full(K, 0.5)
    for c in range(K):
        pr, rc, t = precision_recall_curve(y[:, c], p[:, c])
        f1 = 2 * pr[:-1] * rc[:-1] / np.maximum(pr[:-1] + rc[:-1], 1e-12)
        th[c] = float(t[np.argmax(f1)])
    return th

ATURAN = {"youden": "Youden J", "f1max": "F1 maksimum"}
FUNGSI = {"youden": th_youden, "f1max": th_f1max}

def metrik_lengkap(p, y, th):
    b = (p > th[None, :]); yt = y.astype(bool)     # sama dengan skrip training: positif jika p > threshold
    TP = (b & yt).sum(0); FP = (b & ~yt).sum(0); FN = (~b & yt).sum(0); TN = (~b & ~yt).sum(0)
    sens = TP / np.maximum(TP + FN, 1e-8); spec = TN / np.maximum(TN + FP, 1e-8)
    f1 = 2 * TP / np.maximum(2 * TP + FP + FN, 1e-8); acc = (TP + TN) / len(y)
    auc = np.array([roc_auc_score(y[:, c], p[:, c]) for c in range(K)])
    apr = np.array([average_precision_score(y[:, c], p[:, c]) for c in range(K)])
    return {"macro_auc": auc.mean(), "accuracy": acc.mean(), "sensitivity": sens.mean(),
            "specificity": spec.mean(), "macro_f1": f1.mean(), "macro_ap": apr.mean(),
            "kelas": pd.DataFrame({"penyakit": CLASS_NAMES, "threshold": th, "auc": auc, "ap": apr,
                                   "accuracy": acc, "sensitivity": sens, "specificity": spec, "f1": f1})}

for k, e in EKS.items():
    e["th"] = {a: FUNGSI[a](e["thr_p"], e["thr_y"]) for a in ATURAN}
    e["m"] = {a: metrik_lengkap(e["test"], Y_TEST, e["th"][a]) for a in ATURAN}

TERBAIK = max(UTAMA, key=lambda k: EKS[k]["val_auc"])

# ------------------------------------------------------------------------------
# 3. Statistik: DeLong per penyakit & bootstrap berpasangan per pasien
# ------------------------------------------------------------------------------
def _midrank(x):
    j = np.argsort(x); z = x[j]; n = len(x); t = np.zeros(n); i = 0
    while i < n:
        a = i
        while a < n and z[a] == z[i]: a += 1
        t[i:a] = 0.5 * (i + a - 1); i = a
    out = np.empty(n); out[j] = t + 1; return out

def delong(y, p1, p2):
    """DeLong et al. (1988), algoritma cepat Sun & Xu (2014). Return auc1, auc2, z, p dua sisi."""
    pos, neg = y == 1, y == 0; m, n = pos.sum(), neg.sum()
    aucs, v01, v10 = [], [], []
    for p in (p1, p2):
        tx, ty, tz = _midrank(p[pos]), _midrank(p[neg]), _midrank(np.concatenate([p[pos], p[neg]]))
        aucs.append(tz[:m].sum() / m / n - (m + 1) / 2 / n)
        v01.append((tz[:m] - tx) / n); v10.append(1 - (tz[m:] - ty) / m)
    s = np.cov(np.vstack(v01)) / m + np.cov(np.vstack(v10)) / n
    var = s[0, 0] + s[1, 1] - 2 * s[0, 1]
    z = (aucs[0] - aucs[1]) / np.sqrt(var) if var > 0 else 0.0
    return aucs[0], aucs[1], z, 2 * stats.norm.sf(abs(z))

def holm(p):
    p = np.asarray(p); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i]); adj[i] = min(1.0, run)
    return adj

PASANGAN = [(a, b) for a, b in [("E3", "E2"), ("E3", "E1"), ("E4", "E3"), ("E4", "E1"), ("E1a", "E1"),
                                ("E3r", "E3"), ("E4r", "E4")] if a in EKS and b in EKS]
rows = []
for a, b in PASANGAN:
    pv = []
    for c in range(K):
        a1, a2, z, p = delong(Y_TEST[:, c], EKS[a]["test"][:, c].astype(np.float64), EKS[b]["test"][:, c].astype(np.float64))
        rows.append({"perbandingan": f"{a} vs {b}", "penyakit": CLASS_NAMES[c], "auc_A": a1, "auc_B": a2,
                     "selisih": a1 - a2, "z": z, "p": p}); pv.append(p)
    for c, q in enumerate(holm(pv)): rows[-K + c]["p_holm"] = q
DELONG = pd.DataFrame(rows)
DELONG["signifikan_0.05"] = np.where(DELONG.p_holm < 0.05, "ya", "tidak")

class AUCBerbobot:
    """AUC Mann-Whitney dengan bobot sampel (cepat untuk ribuan resample, menangani nilai kembar)."""
    def __init__(self, y, p):
        self.y = y.astype(np.float64); u, inv = np.unique(p, return_inverse=True); self.g, self.G = inv, len(u)
    def __call__(self, w):
        wp = np.bincount(self.g, w * self.y, self.G); wn = np.bincount(self.g, w * (1 - self.y), self.G)
        cn = np.cumsum(wn) - wn
        return float((wp * (cn + 0.5 * wn)).sum() / max(wp.sum() * wn.sum(), 1e-12))

def bootstrap(n_boot, seed):
    """Ambil ulang PASIEN dengan pengembalian (gambar dari pasien yang sama tidak independen)."""
    rng = np.random.default_rng(seed); n_pas = PASIEN.max() + 1
    aucf = {k: [AUCBerbobot(Y_TEST[:, c], e["test"][:, c]) for c in range(K)] for k, e in EKS.items()}
    yt = Y_TEST.astype(bool); ind = {}
    for k, e in EKS.items():
        for a in ATURAN:
            b = e["test"] > e["th"][a][None, :]
            ind[(k, a)] = [x.astype(np.float32) for x in (b & yt, b & ~yt, ~b & yt, ~b & ~yt)]
    hasil = {(k, a, m): np.empty(n_boot) for k in EKS for a in ATURAN for m in METRIK}
    CH = 100
    for s in range(0, n_boot, CH):
        nb = min(CH, n_boot - s)
        W = np.stack([np.bincount(rng.integers(0, n_pas, n_pas), minlength=n_pas)[PASIEN] for _ in range(nb)]).astype(np.float32)
        W64 = W.astype(np.float64); tot = W.sum(1, keepdims=True)
        for k in EKS:
            auc = np.array([[f(W64[i]) for f in aucf[k]] for i in range(nb)]).mean(1)
            for a in ATURAN:
                TP, FP, FN, TN = (W @ x for x in ind[(k, a)])
                hasil[(k, a, "macro_auc")][s:s+nb] = auc
                hasil[(k, a, "accuracy")][s:s+nb] = ((TP + TN) / tot).mean(1)
                hasil[(k, a, "sensitivity")][s:s+nb] = (TP / np.maximum(TP + FN, 1e-8)).mean(1)
                hasil[(k, a, "specificity")][s:s+nb] = (TN / np.maximum(TN + FP, 1e-8)).mean(1)
                hasil[(k, a, "macro_f1")][s:s+nb] = (2 * TP / np.maximum(2 * TP + FP + FN, 1e-8)).mean(1)
        print(f"   bootstrap {s+nb}/{n_boot}", flush=True)
    return hasil

print(f"⏳ Bootstrap {args.n_boot}x per pasien ...")
BOOT = bootstrap(args.n_boot, args.seed)
CI = lambda k, a, m: np.percentile(BOOT[(k, a, m)], [2.5, 97.5])

def p_boot(d):
    return float(min(1.0, max(2 * min((d <= 0).mean(), (d >= 0).mean()), 1 / len(d))))

utama = {}
for a in ATURAN:
    r = []
    for k, e in EKS.items():
        m = e["m"][a]
        row = {"kode": k, "eksperimen": e["nama"], "kelompok": e["kelompok"], "threshold_dari": e["thr_sumber"],
               "val_auc": e["val_auc"]}
        for mt in METRIK:
            lo, hi = CI(k, a, mt); row[mt] = m[mt]; row[f"{mt}_CI95"] = f"[{lo:.4f}, {hi:.4f}]"
        row["macro_ap"] = m["macro_ap"]; r.append(row)
    utama[a] = pd.DataFrame(r)

sel = []
for a, nama_a in ATURAN.items():
    for x, y in PASANGAN:
        for mt in METRIK:
            d = BOOT[(x, a, mt)] - BOOT[(y, a, mt)]; lo, hi = np.percentile(d, [2.5, 97.5])
            sel.append({"threshold": nama_a, "perbandingan": f"{x} vs {y}", "metrik": NAMA_METRIK[mt],
                        "selisih": EKS[x]["m"][a][mt] - EKS[y]["m"][a][mt], "CI95_bawah": lo, "CI95_atas": hi,
                        "p_bootstrap": p_boot(d), "signifikan_0.05": "ya" if (lo > 0 or hi < 0) else "tidak"})
SELISIH = pd.DataFrame(sel)

# ------------------------------------------------------------------------------
# 4. Tabel waktu
# ------------------------------------------------------------------------------
def ringkasan_csv(f):
    return pd.read_csv(f).set_index("metrik")["nilai"] if f and os.path.exists(f) else pd.Series(dtype=object)

waktu = []
for kunci, tag, logf in (("vit", "E1", f"train_{M}_{args.skema}.log"), ("vit_aug", "E1a (augmentasi)", f"train_{M}_{args.skema}_aug.log")):
    hf = cari(f"{DIR[kunci]}/history_*.csv")
    if not hf: continue
    vh = pd.read_csv(hf)
    for fase, nama in ((1, "fase 1: fine-tune ViT"), (2, "fase 2: ViT dibekukan")):
        h = vh[vh.phase == fase]
        waktu.append({"tahap": f"{tag} {nama}", "jumlah": f"{len(h)} epoch",
                      "rata_rata_menit": round(h.epoch_time_min.mean(), 2), "total_menit": round(h.epoch_time_min.sum(), 1)})
    lf = os.path.join(args.log_dir, logf)
    if os.path.exists(lf):
        det = [int(x) for x in re.findall(r"^\s+(?:train|val|test)\s*: X .*\((\d+)s\)", open(lf).read(), re.M)][-3:]
        if det:
            waktu.append({"tahap": f"{tag} ekstraksi fitur CLS", "jumlah": "train+val+test",
                          "rata_rata_menit": None, "total_menit": round(sum(det) / 60, 1)})
for kunci, tag in (("bohb", "E3"), ("bohb_aug", "E4")):
    rf = cari(f"{DIR[kunci]}/bohb_runs_*.csv")
    if rf:
        R = pd.read_csv(rf)
        for bd, g in R.groupby("budget"):
            waktu.append({"tahap": f"{tag} BOHB budget {bd} epoch", "jumlah": f"{len(g)} evaluasi",
                          "rata_rata_menit": round(g.time_min.mean(), 2), "total_menit": round(g.time_min.sum(), 1)})
        waktu.append({"tahap": f"{tag} BOHB total pencarian", "jumlah": f"{len(R)} evaluasi "
                      f"({int(R.model_based_pick.astype(bool).sum())} dari KDE)", "rata_rata_menit": None,
                      "total_menit": round(R.time_min.sum(), 1)})
    sf = cari(f"{DIR[kunci]}/final_seeds_*.csv")
    if sf:
        S = pd.read_csv(sf)
        for nm, g in S.groupby("nama"):
            kd = {"bohb": {"default": "E2", "bohb": "E3"}, "bohb_aug": {"default": "E2a", "bohb": "E4"}}[kunci].get(nm, tag)
            waktu.append({"tahap": f"{kd} latih ulang final head {nm}", "jumlah": f"{len(g)} seed",
                          "rata_rata_menit": round(g.waktu_menit.mean(), 2), "total_menit": round(g.waktu_menit.sum(), 1)})
    s = ringkasan_csv(f"{DIR[kunci]}/test_summary_{LBL_B}_bohb_refit.csv")
    if "waktu_menit" in s:
        waktu.append({"tahap": f"{tag} refit (5 fold OOF + 1 model akhir)", "jumlah": "6 run",
                      "rata_rata_menit": None, "total_menit": float(s["waktu_menit"])})
WAKTU = pd.DataFrame(waktu)
if len(WAKTU): WAKTU["total_jam"] = (WAKTU.total_menit / 60).round(2)

seeds = []
for kunci, tag in (("bohb", "fitur tanpa augmentasi"), ("bohb_aug", "fitur augmentasi")):
    sf = cari(f"{DIR[kunci]}/final_seeds_*.csv")
    if sf:
        s = pd.read_csv(sf); kol = ["val_macro_auc", "test_macro_auc", "test_accuracy", "test_sensitivity",
                                    "test_specificity", "test_macro_f1"]
        g = s.groupby("nama")[kol].agg(["mean", "std"]).round(4); g.columns = [f"{a}_{b}" for a, b in g.columns]
        g["n_seed"] = s.groupby("nama").size(); g = g.reset_index(); g.insert(0, "fitur", tag); seeds.append(g)
SEEDS = pd.concat(seeds, ignore_index=True) if seeds else None

# ------------------------------------------------------------------------------
# 5. Grafik
# ------------------------------------------------------------------------------
print("🖼  Membuat grafik ...")
FPR_GRID = np.linspace(0, 1, 501)
pendek = lambda k: k

def grid_14(judul):
    fig, axs = plt.subplots(4, 4, figsize=(11, 11), sharex=True, sharey=True)
    fig.suptitle(judul, fontsize=12, fontweight="bold", color=TXT, y=0.995)
    return fig, axs.ravel()

def legenda(ax, kode, extra=()):
    h = [plt.Line2D([], [], color=GAYA[k][0], ls=GAYA[k][1], lw=GAYA[k][2], label=EKS[k]["nama"]) for k in kode]
    ax.legend(handles=h + list(extra), loc="center", fontsize=8.5)

def kecil_14(kode, jenis, nama_file):
    roc = jenis == "roc"
    fig, axs = grid_14("Kurva ROC per penyakit pada data test" if roc else "Kurva Precision-Recall per penyakit pada data test")
    for c in range(K):
        ax = axs[c]; teks = []
        if roc: ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#9e9e9e")
        else: ax.axhline(Y_TEST[:, c].mean(), ls="--", lw=0.8, color="#9e9e9e")
        for k in kode:
            e = EKS[k]
            if roc:
                x, y, _ = roc_curve(Y_TEST[:, c], e["test"][:, c]); v = e["m"]["youden"]["kelas"].auc[c]
            else:
                y, x, _ = precision_recall_curve(Y_TEST[:, c], e["test"][:, c]); v = e["m"]["youden"]["kelas"].ap[c]
            garis(ax, x, y, k); teks.append(f"{k} {v:.3f}")
        ax.set_title(CLASS_NAMES[c].replace("_", " "))
        ax.text(0.97, 0.04 if roc else 0.96, ("AUC\n" if roc else "AP\n") + "\n".join(teks), ha="right",
                va="bottom" if roc else "top", fontsize=7.2, color=TXT)
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    for c in range(K, 16): axs[c].axis("off")
    legenda(axs[14], kode, [] if roc else [plt.Line2D([], [], color="#9e9e9e", ls="--", label="prevalensi (model acak)")])
    for i in (0, 4, 8, 12): axs[i].set_ylabel("True positive rate" if roc else "Precision")
    for i in (10, 11, 12, 13):
        axs[i].set_xlabel("False positive rate" if roc else "Recall"); axs[i].xaxis.set_tick_params(labelbottom=True)
    fig.tight_layout(); simpan(fig, nama_file)

kecil_14(UTAMA, "roc", "01_roc_per_penyakit.png")

for k in UTAMA:            # gaya Figure 7 Huang, dibagi 2 panel x 7 penyakit agar warna terbaca
    e = EKS[k]; fig, axs = plt.subplots(1, 2, figsize=(11, 5), sharey=True)
    for j, ax in enumerate(axs):
        ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#9e9e9e")
        for i, c in enumerate(range(7 * j, 7 * j + 7)):
            fpr, tpr, _ = roc_curve(Y_TEST[:, c], e["test"][:, c])
            ax.plot(fpr, tpr, color=SERI[i], label=f"{CLASS_NAMES[c].replace('_', ' ')} ({e['m']['youden']['kelas'].auc[c]:.3f})")
        ax.legend(loc="lower right", fontsize=8, title="Penyakit (AUC)", title_fontsize=8)
        ax.set_xlabel("False positive rate"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    axs[0].set_ylabel("True positive rate")
    fig.suptitle(f"Kurva ROC 14 penyakit — {e['nama']} (macro AUC {e['m']['youden']['macro_auc']:.4f})",
                 fontsize=11, fontweight="bold")
    fig.tight_layout(); simpan(fig, f"02_roc_14_penyakit_{k}.png")

fig, ax = plt.subplots(figsize=(5.4, 5.2))
ax.plot([0, 1], [0, 1], ls="--", lw=0.8, color="#9e9e9e")
for k in UTAMA:
    e = EKS[k]; tprs = []
    for c in range(K):
        fpr, tpr, _ = roc_curve(Y_TEST[:, c], e["test"][:, c]); tprs.append(np.interp(FPR_GRID, fpr, tpr))
    garis(ax, FPR_GRID, np.mean(tprs, 0), k, label=f"{e['nama']} ({e['m']['youden']['macro_auc']:.4f})")
ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate (rata-rata 14 penyakit)")
ax.set_title("Kurva ROC macro pada data test"); ax.legend(loc="lower right", fontsize=7.5, title="macro AUC", title_fontsize=8)
ax.set_xlim(0, 1); ax.set_ylim(0, 1.02); fig.tight_layout(); simpan(fig, "03_roc_macro.png")

kecil_14(UTAMA, "pr", "04_precision_recall_per_penyakit.png")

PANEL = [("loss", "Loss (BCE)"), ("val_macro_auc", "Val macro AUC"), ("val_accuracy", "Val accuracy"),
         ("val_sensitivity", "Val sensitivity"), ("val_specificity", "Val specificity"), ("val_macro_f1", "Val macro F1")]

def kurva_training(kode, judul, nama_file, batas_fase=None):
    seri = [(k, pd.read_csv(EKS[k]["hist"])) for k in kode if k in EKS and EKS[k]["hist"] and os.path.exists(EKS[k]["hist"])]
    if not seri: return
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.6)); axs = axs.ravel()
    for i, (kol, lab) in enumerate(PANEL):
        ax = axs[i]
        for k, h in seri:
            w = GAYA[k][0]; x = h["epoch"]
            if kol == "loss":
                tr = "train_loss" if "train_loss" in h else "train_loss_approx"
                ax.plot(x, h[tr], color=w, ls=(0, (1, 1.5)), lw=1.1, label=f"{k} train")
                if "val_loss" in h: ax.plot(x, h["val_loss"], color=w, ls="-", lw=1.5, label=f"{k} val")
            elif kol in h:
                garis(ax, x, h[kol], k, label=k)
                if kol == "val_macro_auc":
                    b = h[kol].idxmax(); ax.scatter(x[b], h[kol][b], s=28, color=w, edgecolor="white", zorder=3)
        if batas_fase: ax.axvline(batas_fase + 0.5, color="#9e9e9e", ls=":", lw=1)
        ax.set_title(lab); ax.set_xlabel("Epoch"); ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    axs[0].legend(fontsize=7, ncol=1 if len(seri) < 3 else 2)
    if len(seri) > 1: axs[1].legend(fontsize=8)
    if batas_fase:
        axs[1].text(batas_fase + 0.8, axs[1].get_ylim()[0], "fase 2 (ViT beku)", fontsize=7.5, color=TXT2, va="bottom")
    fig.suptitle(judul, fontsize=11, fontweight="bold"); fig.tight_layout(); simpan(fig, nama_file)

vh0 = pd.read_csv(EKS["E1"]["hist"])
kurva_training(["E1", "E1a"], "Kurva training ViT per epoch — tanpa augmentasi (E1) vs dengan augmentasi (E1a)",
               "05_kurva_training_vit.png", batas_fase=int((vh0.phase == 1).sum()))
kurva_training(["E2", "E3", "E4"], "Kurva training head per epoch — E2 default, E3 BOHB, E4 augmentasi + BOHB",
               "06_kurva_training_head.png")

for mt, kol, lab in (("auc", "auc", "AUC"), ("ap", "ap", "Average precision"), ("acc", "accuracy", "Accuracy"),
                     ("sens", "sensitivity", "Sensitivity"), ("spec", "specificity", "Specificity"), ("f1", "f1", "F1")):
    fig, ax = plt.subplots(figsize=(7, 8)); y = np.arange(K); n = len(UTAMA); h = 0.84 / n
    for i, k in enumerate(UTAMA):
        ax.barh(y - 0.42 + h * (i + 0.5), EKS[k]["m"]["youden"]["kelas"][kol], height=h - 0.02,
                color=GAYA[k][0], label=EKS[k]["nama"])
    ax.set_yticks(y); ax.set_yticklabels([c.replace("_", " ") for c in CLASS_NAMES]); ax.invert_yaxis()
    ax.set_xlabel(lab + ("" if kol in ("auc", "ap") else " (threshold Youden)"))
    ax.set_title(f"{lab} per penyakit pada data test"); ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.17), ncol=2, fontsize=8)
    if kol == "auc": ax.set_xlim(0.5, 1)
    fig.tight_layout(); simpan(fig, f"07_batang_{mt}_per_penyakit.png")

def batang_ringkas(kode, nama_file, judul, hatch_refit=False):
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 4.8), sharey=True); n = len(kode); w = 0.84 / n
    for ax, (a, nama_a) in zip(axs, ATURAN.items()):
        x = np.arange(len(METRIK))
        for i, k in enumerate(kode):
            e = EKS[k]; v = np.array([e["m"][a][mt] for mt in METRIK])
            ci = np.array([CI(k, a, mt) for mt in METRIK]); xs = x - 0.42 + w * (i + 0.5)
            ax.bar(xs, v, width=w - 0.025, color=GAYA[k][0], label=e["nama"],
                   hatch="////" if (hatch_refit and e["kelompok"] == "refit") else None, edgecolor="white", linewidth=0,
                   yerr=[v - ci[:, 0], ci[:, 1] - v], error_kw={"elinewidth": 0.8, "capsize": 2, "ecolor": "#555"})
            for xi, vi in zip(xs, v):
                ax.text(xi, 0.02, f"{vi:.3f}", rotation=90, ha="center", va="bottom", fontsize=6.3, color=TXT)
        ax.set_xticks(x); ax.set_xticklabels([NAMA_METRIK[m] for m in METRIK]); ax.set_ylim(0, 1)
        ax.set_title(f"Threshold: {nama_a}"); ax.grid(axis="x", visible=False)
    axs[0].set_ylabel("Nilai pada data test (garis = CI 95% bootstrap)")
    axs[1].legend(loc="upper right", fontsize=7.5)
    fig.suptitle(judul, fontsize=11, fontweight="bold"); fig.tight_layout(); simpan(fig, nama_file)

batang_ringkas(UTAMA, "08_ringkasan_metrik_ci95.png", "Ringkasan metrik eksperimen utama")
REF = [k for k in ("E3", "E3r", "E4", "E4r") if k in EKS]
if any(EKS[k]["kelompok"] == "refit" for k in REF):
    batang_ringkas(REF, "08b_refit_ci95.png", "Pengaruh refit (train+val) — batang bergaris = refit", hatch_refit=True)

ekspl, EVAL = [], {}
for kunci, tag in (("bohb", "E3"), ("bohb_aug", "E4")):
    rf = cari(f"{DIR[kunci]}/bohb_runs_*.csv")
    if not rf: continue
    R = pd.read_csv(rf).reset_index(drop=True); R["urutan"] = np.arange(1, len(R) + 1)
    # semua evaluasi BOHB (tiap config x budget), urut sesuai waktu dicoba, untuk lampiran
    E = R.copy(); E["sumber_config"] = np.where(E.model_based_pick.astype(bool), "KDE", "acak")
    E["peringkat_di_budget"] = E.groupby("budget").val_auc.rank(ascending=False, method="min").astype(int)
    depan = ["urutan", "iteration", "config_id", "budget", "val_auc", "peringkat_di_budget", "sumber_config"]
    EVAL[tag] = E[depan + [c for c in E.columns if c not in depan + ["model_based_pick"]]]
    fig, axs = plt.subplots(1, 2, figsize=(12, 4.4))
    for i, (bd, g) in enumerate(R.groupby("budget")):
        ok = ~g.diverged.astype(bool)
        axs[0].scatter(g.urutan[ok], g.val_auc[ok], s=12, color=SERI[i], label=f"budget {bd} epoch", alpha=0.85)
    v = R[~R.diverged.astype(bool)].val_auc
    axs[0].set_ylim(max(0.5, v.quantile(0.05) - 0.01), v.max() + 0.005)
    axs[0].set_xlabel("Urutan evaluasi"); axs[0].set_ylabel("Val macro AUC"); axs[0].legend(fontsize=8)
    axs[0].set_title(f"Semua evaluasi BOHB ({tag})")
    mx = R.budget.max(); g = R[R.budget == mx]
    axs[1].step(g.urutan, g.val_auc.cummax(), where="post", color=SERI[0], label="terbaik sejauh ini")
    axs[1].scatter(g.urutan, g.val_auc, s=12, color=SERI[0], alpha=0.35, label=f"evaluasi budget {mx}")
    dk = "E2" if tag == "E3" else "E2a"
    if dk in EKS:
        dv = EKS[dk]["val_auc"]; axs[1].axhline(dv, ls="--", color=SERI[1], lw=1, label=f"head default ({dv:.4f})")
    axs[1].set_ylim(max(0.5, g.val_auc.quantile(0.1) - 0.01), g.val_auc.max() + 0.005)
    axs[1].set_xlabel("Urutan evaluasi"); axs[1].set_ylabel("Val macro AUC")
    axs[1].set_title(f"Konvergensi pada budget maksimum ({mx} epoch)"); axs[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout(); simpan(fig, f"09_konvergensi_bohb_{tag}.png")

    # Pengaruh jadwal LR (kalau BOHB dijalankan dengan --tune_schedule)
    if {"warmup_frac", "min_lr_ratio"} <= set(R.columns):
        g = R[(R.budget == mx) & ~R.diverged.astype(bool)]
        fig, axs = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
        for ax, kol, lab in ((axs[0], "warmup_frac", "warmup_frac (porsi step untuk warmup)"),
                             (axs[1], "min_lr_ratio", "min_lr_ratio (LR akhir cosine / LR awal)")):
            ax.scatter(g[kol], g.val_auc, s=16, color=SERI[0], alpha=0.75)
            b = g.val_auc.idxmax()
            ax.scatter(g[kol][b], g.val_auc[b], s=60, facecolor="none", edgecolor=TXT, lw=1.2, label="konfigurasi terbaik")
            ax.set_xlabel(lab); ax.legend(fontsize=8, loc="lower right")
        axs[0].set_ylabel(f"Val macro AUC (budget {mx} epoch)")
        axs[0].set_ylim(max(0.5, g.val_auc.quantile(0.1) - 0.01), g.val_auc.max() + 0.005)
        fig.suptitle(f"Pengaruh jadwal warmup + cosine pada val AUC ({tag}, {len(g)} evaluasi)", fontsize=11, fontweight="bold")
        fig.tight_layout(); simpan(fig, f"10_jadwal_lr_bohb_{tag}.png")

    # Eksplorasi: nilai apa saja yang benar-benar dicoba BOHB untuk tiap hyperparameter
    jf = cari(f"{DIR[kunci]}/best_config_*.json")
    ruang = json.load(open(jf)).get("search_space", {}) if jf else {}
    best = json.load(open(jf)).get("best_config", {}) if jf else {}
    HPS = [h for h in ["num_hidden_layers", "hidden_dim", "activation", "use_layernorm", "dropout", "lr",
                       "optimizer", "batch_size", "warmup_frac", "min_lr_ratio"] if h in R.columns]
    ok = R[~R.diverged.astype(bool)]; bud = sorted(R.budget.unique())
    fig, axs = plt.subplots(3, 4, figsize=(15, 10.5)); axs = axs.ravel(); rng_j = np.random.default_rng(0)
    for i, h in enumerate(HPS):
        ax = axs[i]; kat = R[h].dtype == object or h in ("num_hidden_layers", "use_layernorm", "batch_size")
        if kat:
            lv = [str(x) for x in ruang.get(h, sorted(R[h].astype(str).unique()))]
            pos = {v: j for j, v in enumerate(lv)}
        for j, bd in enumerate(bud):
            g = ok[ok.budget == bd]
            x = (g[h].astype(str).map(pos).astype(float) + rng_j.uniform(-0.25, 0.25, len(g))) if kat else g[h]
            ax.scatter(x, g.val_auc, s=9, color=SERI[j], alpha=0.7, label=f"budget {bd} epoch")
        if kat:
            ax.set_xticks(range(len(lv))); ax.set_xticklabels(lv, rotation=60 if len(lv) > 4 else 0,
                                                              ha="right" if len(lv) > 4 else "center", fontsize=7)
            ax.grid(axis="x", visible=False)
        if h == "lr": ax.set_xscale("log")
        if h in best:
            bv = best[h]
            bx = pos.get(str(bv), np.nan) if kat else bv
            ax.axvline(bx, color=TXT, lw=0.9, ls="--")
        ax.set_title(h); ax.set_ylim(max(0.5, ok.val_auc.quantile(0.02) - 0.01), ok.val_auc.max() + 0.005)
    for i in range(len(HPS), len(axs)): axs[i].axis("off")
    axs[0].set_ylabel("Val macro AUC"); axs[4].set_ylabel("Val macro AUC"); axs[8].set_ylabel("Val macro AUC")
    axs[len(HPS)].legend(*axs[0].get_legend_handles_labels(), loc="center", fontsize=9, title="garis putus = konfigurasi terbaik",
                         title_fontsize=8)
    fig.suptitle(f"Eksplorasi search space oleh BOHB ({tag}, {len(R)} evaluasi)", fontsize=12, fontweight="bold")
    fig.tight_layout(); simpan(fig, f"11_eksplorasi_hyperparameter_{tag}.png")

    for h in HPS:
        kat = R[h].dtype == object or h in ("num_hidden_layers", "use_layernorm", "batch_size")
        rs = ruang.get(h)
        if kat:
            semua = [str(x) for x in (rs if isinstance(rs, list) else sorted(R[h].astype(str).unique()))]
            dicoba = sorted(set(R[h].astype(str)) & set(semua), key=semua.index)
            ekspl.append({"pencarian": tag, "hyperparameter": h, "ruang_pencarian": f"{len(semua)} pilihan",
                          "yang_dicoba": f"{len(dicoba)}/{len(semua)} pilihan", "terbaik": best.get(h),
                          "evaluasi": len(R)})
        else:
            ekspl.append({"pencarian": tag, "hyperparameter": h,
                          "ruang_pencarian": f"{rs[0]} – {rs[1]}" if isinstance(rs, list) else str(rs),
                          "yang_dicoba": f"{R[h].min():.4g} – {R[h].max():.4g}", "terbaik": best.get(h),
                          "evaluasi": len(R)})

# ------------------------------------------------------------------------------
# 6. Simpan tabel
# ------------------------------------------------------------------------------
per_kelas = []
for a, nama_a in ATURAN.items():
    for k, e in EKS.items():
        d = e["m"][a]["kelas"].copy(); d.insert(0, "eksperimen", e["nama"]); d.insert(0, "threshold_aturan", nama_a)
        per_kelas.append(d)
PER_KELAS = pd.concat(per_kelas, ignore_index=True)
tabel = {"utama_youden": utama["youden"], "utama_f1max": utama["f1max"], "selisih_bootstrap": SELISIH,
         "delong_per_penyakit": DELONG, "per_penyakit": PER_KELAS, "waktu": WAKTU}
if SEEDS is not None: tabel["multi_seed"] = SEEDS
if ekspl: tabel["eksplorasi_bohb"] = pd.DataFrame(ekspl)
for tag, E in EVAL.items(): tabel[f"bohb_semua_evaluasi_{tag}"] = E
for nm, df in tabel.items(): df.to_csv(os.path.join(OUT, f"tabel_{nm}.csv"), index=False)
try:
    with pd.ExcelWriter(os.path.join(OUT, "analisis_lengkap.xlsx")) as xw:
        for nm, df in tabel.items(): df.round(6).to_excel(xw, sheet_name=nm[:31], index=False)
except Exception as ex:
    print(f"⚠️  xlsx tidak dibuat ({ex}); CSV tetap tersedia")

# ------------------------------------------------------------------------------
# 7. Ringkasan teks
# ------------------------------------------------------------------------------
L = []; pr = L.append
pr(f"ANALISIS {M.upper()} — {args.skema} | val {len(Y_VAL):,} | test {len(Y_TEST):,} gambar ({PASIEN.max()+1:,} pasien)")
pr(f"Bootstrap {args.n_boot}x per pasien, seed {args.seed}. Threshold dari validasi (refit: out-of-fold), tidak pernah dari test.")
pr(f"Model terbaik menurut aturan (val macro AUC tertinggi di E1–E4): {EKS[TERBAIK]['nama']} "
   f"(val AUC {EKS[TERBAIK]['val_auc']:.4f})")
for a, nama_a in ATURAN.items():
    pr(f"\n=== Metrik test, threshold {nama_a} ===")
    pr(utama[a][["kode", "val_auc"] + METRIK + ["macro_ap"]].round(4).to_string(index=False))
    pr("CI 95%:"); pr(utama[a][["kode"] + [f"{m}_CI95" for m in METRIK]].to_string(index=False))
pr("\n=== Selisih antar eksperimen (bootstrap berpasangan per pasien) ===")
pr(SELISIH.round(4).to_string(index=False))
pr("\n=== DeLong per penyakit (p_holm = koreksi Holm untuk 14 penyakit) ===")
for pb, g in DELONG.groupby("perbandingan", sort=False):
    pr(f"\n{pb}: {int((g.p_holm < 0.05).sum())}/14 penyakit berbeda signifikan (p_holm < 0,05)")
    pr(g[["penyakit", "auc_A", "auc_B", "selisih", "z", "p", "p_holm", "signifikan_0.05"]].round(4).to_string(index=False))
if len(WAKTU): pr("\n=== Waktu ==="); pr(WAKTU.to_string(index=False))
if SEEDS is not None: pr("\n=== Multi-seed latih ulang final (mean ± std) ==="); pr(SEEDS.to_string(index=False))
open(os.path.join(OUT, "ringkasan.txt"), "w").write("\n".join(L))
print("\n".join(L))
print(f"\n✅ Analisis selesai: {OUT}")
