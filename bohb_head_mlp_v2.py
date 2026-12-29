#!/usr/bin/env python3
# ==============================================================================
# bohb_head_mlp.py — BOHB untuk MetaNet + MLP head di atas fitur ViT yang DIBEKUKAN
#
# Turunan bohb_head.py (alur sesuai arahan dosen, format fitur, MetaNet, resume CSV, pembanding
# default tetap sama). Perubahan:
#   1. Search space MLP head: 0–3 hidden layer, hidden_dim 50–3075, 15 aktivasi,
#      LayerNorm on/off, dropout, lr, batch size, 10 optimizer
#   2. Patch ConfigSpace 0.4.21 + self-test KDE (tanpa ini KDE diam-diam random)
#   3. v2: bandwidth KDE kategorikal dibatasi (--cat_bw). Tanpa ini bandwidth optimizer dan
#      aktivasi > 1, sehingga KDE tidak belajar dan malah menjauhi kategori yang bagus
#   4. v2: resume tidak mengulang sampel acak, prediksi test disimpan, --iters default 50
#   5. Latih ulang final: prediksi val ikut disimpan, metrik val lengkap per epoch (untuk kurva),
#      --final_seeds untuk mengulang latih ulang dengan beberapa seed (mean ± std),
#      --reuse_config untuk melewati pencarian dan memakai best_config_*.json run sebelumnya
#   6. --refit: head BOHB dilatih ulang di train+val, threshold dari prediksi out-of-fold 5-fold per pasien
#   7. --tune_schedule: jadwal LR warmup + cosine ikut dicari BOHB: warmup_frac (porsi step untuk
#      warmup, 0–0,2) dan min_lr_ratio (LR akhir cosine = min_lr_ratio x lr, 0–0,1).
#      Tanpa flag ini keduanya tetap 0,05 dan 0 seperti versi sebelumnya.
#
# Alur:
#   1. ViT di-fine-tune 15 epoch (vit_<meta>_ft15_frozen30.py), bobot terbaik disimpan
#   2. Fitur CLS 768-dim diekstrak SEKALI ke numpy (folder features/)
#   3. BOHB mencari hyperparameter MetaNet + MLP head di atas fitur numpy itu
#   4. Konfigurasi terbaik (val AUC, budget maksimum) dilatih ulang lalu dites SEKALI.
#      Konfigurasi default (SGD momentum 0.9, lr 3e-2, batch 16, dropout 0, head linear)
#      juga dilatih sebagai pembanding.
#
# Jalankan:
#   python3 bohb_head_mlp.py meta18
#   python3 bohb_head_mlp.py meta3 --iters 12 --min_budget 3 --max_budget 27
# Kalau terputus, jalankan ulang perintah yang sama: evaluasi yang selesai dibaca dari CSV.
# ==============================================================================
import os, sys, json, time, math, random, argparse, warnings, logging
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score

import ConfigSpace as CS
import ConfigSpace.hyperparameters as CSH
import ConfigSpace.util as CSU
from hpbandster.optimizers.config_generators.bohb import BOHB as BOHBConfigGenerator
from hpbandster.core.dispatcher import Job

warnings.filterwarnings("ignore")
logging.getLogger("hpbandster").setLevel(logging.ERROR)

# ── Patch bug ConfigSpace 0.4.21 ───────────────────────────────────────────────
# deactivate_inactive_hyperparameters (Cython) crash "Expected dict, got Configuration"
# di dalam get_config() -> BOHB fallback ke random tanpa error. Search space ini tanpa
# kondisi, jadi fungsi itu cukup membungkus nilai menjadi Configuration.
_orig_deact = CSU.deactivate_inactive_hyperparameters
def _deact(configuration_space, configuration, *a, **k):
    cfg = configuration if isinstance(configuration, dict) else configuration.get_dictionary()
    if not configuration_space.get_conditions():
        return CS.Configuration(configuration_space, values=cfg)
    return _orig_deact(configuration_space=configuration_space, configuration=cfg, *a, **k)
CSU.deactivate_inactive_hyperparameters = _deact

ap = argparse.ArgumentParser()
ap.add_argument("meta", choices=["meta3", "meta18"])
ap.add_argument("--iters", type=int, default=50, help="jumlah iterasi BOHB (bracket Successive Halving)")
ap.add_argument("--min_budget", type=int, default=3, help="epoch minimum per konfigurasi")
ap.add_argument("--max_budget", type=int, default=27, help="epoch maksimum per konfigurasi")
ap.add_argument("--eta", type=int, default=3)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--batch_choices", default="8,16,32,64")
ap.add_argument("--cat_bw", type=float, default=0.5,
                help="batas bandwidth kategorikal = cat_bw * (c-1)/c; 0 = perilaku hpbandster asli")
ap.add_argument("--feat_dir", default=None, help="default: /workspace/checkpoints/vit_<meta>_ft15_frozen30/features")
ap.add_argument("--out_dir", default=None, help="default: /workspace/checkpoints/bohb_mlp_<meta>_ft15")
ap.add_argument("--final_seeds", default="42",
                help="seed latih ulang final, dipisah koma. Seed pertama = hasil utama (file CSV lama)")
ap.add_argument("--tune_schedule", action="store_true",
                help="masukkan warmup_frac & min_lr_ratio (jadwal warmup + cosine) ke search space BOHB")
ap.add_argument("--refit", action="store_true",
                help="tambahan: latih ulang head BOHB di train+val (epoch = epoch terbaik run final), "
                     "threshold dari prediksi out-of-fold 5-fold per pasien")
ap.add_argument("--reuse_config", default=None,
                help="path best_config_*.json lama: lewati pencarian BOHB, langsung latih ulang final")
args = ap.parse_args()

META_MODE = args.meta
META_DIM  = 3 if META_MODE == "meta3" else 18
FEAT_DIR  = args.feat_dir or f"/workspace/checkpoints/vit_{META_MODE}_ft15_frozen30/features"
LABEL     = f"BOHB_MLP_{META_MODE}_ft15"
OUT_DIR   = args.out_dir or f"/workspace/checkpoints/bohb_mlp_{META_MODE}_ft15"
os.makedirs(OUT_DIR, exist_ok=True)
RUNS_CSV  = os.path.join(OUT_DIR, f"bohb_runs_{LABEL}.csv")

DEVICE  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
VIT_DIM, META_OUT, N_CLASSES = 768, 768, 14
WARMUP_FRAC, MAX_GRAD = 0.05, 1.0
CLASS_NAMES = ["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule","Pneumonia",
               "Pneumothorax","Consolidation","Edema","Emphysema","Fibrosis","Pleural_Thickening","Hernia"]
PAPER_AUC_MEAN  = 0.814
PAPER_PER_CLASS = {"Infiltration": 0.705, "Effusion": 0.856, "Atelectasis": 0.798, "Nodule": 0.748,
                   "Mass": 0.801, "Pneumothorax": 0.860, "Consolidation": 0.790, "Pleural_Thickening": 0.757,
                   "Cardiomegaly": 0.881, "Emphysema": 0.875, "Edema": 0.897, "Fibrosis": 0.789,
                   "Pneumonia": 0.758, "Hernia": 0.894}
# Default = model bohb_head.py lama: head linear, SGD momentum 0.9, lr 3e-2, batch 16, dropout 0
DEFAULT_CONFIG = {"num_hidden_layers": 0, "hidden_dim": 512, "activation": "ReLU",
                  "use_layernorm": True, "dropout": 0.0, "lr": 3e-2,
                  "optimizer": "SGD_Momentum", "batch_size": 16,
                  "warmup_frac": 0.05, "min_lr_ratio": 0.0}   # jadwal LR versi sebelumnya

# ── Search space ───────────────────────────────────────────────────────────────
OPTIMIZERS = ["SGD", "SGD_Momentum", "Adam", "AdamW", "RMSprop", "Adadelta",
              "Adagrad", "Adamax", "NAdam", "RAdam"]                                 # 10
ACTIVATIONS = {"ReLU": nn.ReLU, "GELU": nn.GELU, "LeakyReLU": lambda: nn.LeakyReLU(0.1),
               "SiLU": nn.SiLU, "ELU": nn.ELU, "SELU": nn.SELU, "Tanh": nn.Tanh,
               "Sigmoid": nn.Sigmoid, "Hardswish": nn.Hardswish, "Mish": nn.Mish,
               "PReLU": nn.PReLU, "CELU": nn.CELU, "Softplus": nn.Softplus,
               "Softsign": nn.Softsign, "RReLU": nn.RReLU}                         # 15
assert len(OPTIMIZERS) == 10 and len(ACTIVATIONS) == 15
BATCH_CHOICES = [int(b) for b in args.batch_choices.split(",")]
HID_MIN, HID_MAX = 50, 3075

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

# ------------------------------------------------------------------------------
# 1. Data numpy -> tensor di GPU (sekali saja)
# ------------------------------------------------------------------------------
def load_split(split):
    X = np.load(os.path.join(FEAT_DIR, f"X_{split}.npy")).astype(np.float32)
    M = np.load(os.path.join(FEAT_DIR, f"M_{split}.npy"))[:, :META_DIM].astype(np.float32)
    Y = np.load(os.path.join(FEAT_DIR, f"Y_{split}.npy")).astype(np.float32)
    return (torch.tensor(X, device=DEVICE), torch.tensor(M, device=DEVICE), torch.tensor(Y, device=DEVICE))

for s in ("train", "val", "test"):
    if not os.path.exists(os.path.join(FEAT_DIR, f"X_{s}.npy")):
        raise SystemExit(f"❌ {FEAT_DIR}/X_{s}.npy tidak ada. Jalankan dulu vit_{META_MODE}_ft15_frozen30.py")
TR, VA, TE = load_split("train"), load_split("val"), load_split("test")
FEAT_INFO = json.load(open(os.path.join(FEAT_DIR, "info.json")))
print(f"✅ {LABEL} | device {DEVICE} | fitur dari {FEAT_INFO['source_checkpoint']} (val AUC {FEAT_INFO['phase1_best_val_auc']:.4f})")
print(f"✅ Train {len(TR[0]):,} | Val {len(VA[0]):,} | Test {len(TE[0]):,} | metadata {META_DIM} dim")

# ------------------------------------------------------------------------------
# 2. Model: MetaNet (Figure 4, sama dengan bohb_head.py) + fusion [CLS ; MetaNet]
#    -> MLP head (0–3 hidden layer) -> 14
# ------------------------------------------------------------------------------
class MetaNet(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512), nn.ReLU(), nn.BatchNorm1d(512),
            nn.Linear(512, 1024), nn.ReLU(), nn.BatchNorm1d(1024),
            nn.Linear(1024, 768), nn.ReLU(), nn.BatchNorm1d(768),
            nn.Linear(768, META_OUT))
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, x): return self.net(x)

class Head(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.meta_net = MetaNet(META_DIM)
        nh, hd, do = int(cfg["num_hidden_layers"]), int(cfg["hidden_dim"]), float(cfg["dropout"])
        act = ACTIVATIONS[cfg["activation"]]; uln = str(cfg["use_layernorm"]) == "True"
        layers, d = [nn.Dropout(do)], 2 * VIT_DIM                  # HL=0 -> Dropout -> Linear (= bohb_head.py)
        for _ in range(nh):
            layers += [nn.Linear(d, hd), nn.LayerNorm(hd) if uln else nn.Identity(), act(), nn.Dropout(do)]
            d = hd
        layers.append(nn.Linear(d, N_CLASSES))
        self.head = nn.Sequential(*layers)
        for m in self.head.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight); nn.init.zeros_(m.bias)
    def forward(self, cls, meta):
        return self.head(torch.cat([cls, self.meta_net(meta)], dim=1))   # (B, 1536)

def get_optimizer(model, cfg):
    p, lr, O = model.parameters(), float(cfg["lr"]), torch.optim
    table = {
        "SGD":              lambda: O.SGD(p, lr=lr),
        "SGD_Momentum":     lambda: O.SGD(p, lr=lr, momentum=0.9),
        "SGD_Nesterov":     lambda: O.SGD(p, lr=lr, momentum=0.9, nesterov=True),
        "Adam":             lambda: O.Adam(p, lr=lr),
        "Adam_Amsgrad":     lambda: O.Adam(p, lr=lr, amsgrad=True),
        "AdamW":            lambda: O.AdamW(p, lr=lr),
        "AdamW_Amsgrad":    lambda: O.AdamW(p, lr=lr, amsgrad=True),
        "RMSprop":          lambda: O.RMSprop(p, lr=lr),
        "RMSprop_Momentum": lambda: O.RMSprop(p, lr=lr, momentum=0.9),
        "RMSprop_Centered": lambda: O.RMSprop(p, lr=lr, momentum=0.9, centered=True),
        "Adadelta":         lambda: O.Adadelta(p, lr=lr),
        "Adagrad":          lambda: O.Adagrad(p, lr=lr),
        "Adamax":           lambda: O.Adamax(p, lr=lr),
        "NAdam":            lambda: O.NAdam(p, lr=lr),
        "RAdam":            lambda: O.RAdam(p, lr=lr),
        "ASGD":             lambda: O.ASGD(p, lr=lr),
        "Adam_Aggressive":  lambda: O.Adam(p, lr=lr, betas=(0.5, 0.999)),
        "NAdam_Aggressive": lambda: O.NAdam(p, lr=lr, betas=(0.5, 0.999)),
        "AdamW_LowBeta":    lambda: O.AdamW(p, lr=lr, betas=(0.9, 0.9)),
        "Rprop":            lambda: O.Rprop(p, lr=lr),
    }
    return table[cfg["optimizer"]]()

# ------------------------------------------------------------------------------
# 3. Evaluasi
# ------------------------------------------------------------------------------
@torch.no_grad()
def predict(model, data, bs=4096):
    model.eval(); X, M, Y = data; out = []
    for i in range(0, len(X), bs):
        out.append(torch.sigmoid(model(X[i:i+bs], M[i:i+bs]).float()))
    return torch.cat(out).cpu().numpy(), Y.cpu().numpy()

def youden(p, y):
    th = np.full(N_CLASSES, 0.5)
    for c in range(N_CLASSES):
        fpr, tpr, t = roc_curve(y[:, c], p[:, c]); j = tpr - fpr; j[~np.isfinite(t)] = -np.inf
        th[c] = float(t[np.argmax(j)])
    return th

def metrics(p, y, th):
    b = (p > th[None, :]).astype(int); sens, spec, accs = [], [], []
    for c in range(N_CLASSES):
        yt, yp = y[:, c], b[:, c]
        TP = ((yp == 1) & (yt == 1)).sum(); FN = ((yp == 0) & (yt == 1)).sum()
        TN = ((yp == 0) & (yt == 0)).sum(); FP = ((yp == 1) & (yt == 0)).sum()
        sens.append(TP / (TP + FN + 1e-8)); spec.append(TN / (TN + FP + 1e-8)); accs.append((TP + TN) / len(yt))
    return {"macro_auc": float(roc_auc_score(y, p, average="macro")),
            "per_class_auc": {CLASS_NAMES[i]: float(roc_auc_score(y[:, i], p[:, i])) for i in range(N_CLASSES)},
            "accuracy": float(accuracy_score(y.flatten(), b.flatten())),
            "macro_f1": float(f1_score(y, b, average="macro", zero_division=0)),
            "macro_sens": float(np.mean(sens)), "macro_spec": float(np.mean(spec)),
            "per_class_sens": sens, "per_class_spec": spec, "per_class_acc": accs, "thresholds": th.tolist()}

# ------------------------------------------------------------------------------
# 4. Training satu konfigurasi selama `epochs` epoch (dari awal, seed tetap)
# ------------------------------------------------------------------------------
def make_sched(opt, cfg, total):
    """Warmup linear lalu cosine. warmup_frac = porsi total step untuk warmup;
    min_lr_ratio = LR di akhir cosine sebagai kelipatan LR awal (0 = turun sampai nol)."""
    warm = max(1, int(float(cfg.get("warmup_frac", WARMUP_FRAC)) * total))
    r = float(cfg.get("min_lr_ratio", 0.0))
    def faktor(s):
        if s < warm: return s / warm
        return r + (1 - r) * 0.5 * (1 + math.cos(math.pi * min(1.0, (s - warm) / max(1, total - warm))))
    return torch.optim.lr_scheduler.LambdaLR(opt, faktor)

def train_config(cfg, epochs, seed, keep_best=False, log=False):
    set_seed(seed)
    model = Head(cfg).to(DEVICE)
    bs = int(cfg["batch_size"])
    X, M, Y = TR; n = len(X); steps_ep = n // bs; total = steps_ep * epochs
    opt = get_optimizer(model, cfg); sched = make_sched(opt, cfg, total)
    crit = nn.BCEWithLogitsLoss(); g = torch.Generator(device="cpu").manual_seed(seed)
    best_auc, best_state, best_ep, hist = -1.0, None, 0, []
    for ep in range(epochs):
        t0 = time.perf_counter(); model.train(); perm = torch.randperm(n, generator=g).to(DEVICE); tl = 0.0; nl = 0
        for k in range(steps_ep):
            idx = perm[k * bs:(k + 1) * bs]
            loss = crit(model(X[idx], M[idx]), Y[idx])
            if not torch.isfinite(loss):
                return {"val_auc": 0.0, "best_epoch": ep, "diverged": True, "history": hist}
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD); opt.step(); sched.step()
            if log or k % 50 == 0: tl += loss.item(); nl += 1
        pv, yv = predict(model, VA)
        if not np.all(np.isfinite(pv)):
            return {"val_auc": 0.0, "best_epoch": ep, "diverged": True, "history": hist}
        auc = float(roc_auc_score(yv, pv, average="macro"))
        row = {"epoch": ep + 1, "train_loss_approx": tl / max(1, nl),
               "val_macro_auc": auc, "lr": opt.param_groups[0]["lr"],
               "epoch_time_min": round((time.perf_counter() - t0) / 60, 3)}
        if log:   # hanya latih ulang final: metrik val lengkap per epoch untuk kurva (sama seperti skrip ViT)
            pc = np.clip(pv, 1e-7, 1 - 1e-7)
            vm = metrics(pv, yv, youden(pv, yv))
            row.update({"val_loss": float(-np.mean(yv * np.log(pc) + (1 - yv) * np.log(1 - pc))),
                        "val_accuracy": vm["accuracy"], "val_sensitivity": vm["macro_sens"],
                        "val_specificity": vm["macro_spec"], "val_macro_f1": vm["macro_f1"]})
        hist.append(row)
        if auc > best_auc:
            best_auc, best_ep = auc, ep + 1
            if keep_best: best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if log:
            print(f"     ep {ep+1:>3}/{epochs} | val AUC {auc:.4f}{'  *' if best_ep == ep + 1 else ''}", flush=True)
    out = {"val_auc": best_auc, "best_epoch": best_ep, "diverged": False, "history": hist}
    if keep_best: model.load_state_dict(best_state); out["model"] = model
    return out

# ------------------------------------------------------------------------------
# 5. Search space (8 HP, atau 10 HP dengan --tune_schedule; tanpa kondisi — HP head diabaikan model saat HL=0)
# ------------------------------------------------------------------------------
cs = CS.ConfigurationSpace(seed=args.seed)
# default_value wajib diisi untuk ConfigSpace 0.4.21 (integer HP crash kalau None)
for hp in [CSH.CategoricalHyperparameter("num_hidden_layers", [0, 1, 2, 3], default_value=1),
           CSH.UniformIntegerHyperparameter("hidden_dim", HID_MIN, HID_MAX, default_value=512),
           CSH.CategoricalHyperparameter("activation", list(ACTIVATIONS), default_value="ReLU"),
           CSH.CategoricalHyperparameter("use_layernorm", [True, False], default_value=True),
           CSH.UniformFloatHyperparameter("dropout", 0.0, 0.5, default_value=0.1),
           CSH.UniformFloatHyperparameter("lr", 1e-5, 1e-1, log=True, default_value=3e-2),
           CSH.CategoricalHyperparameter("optimizer", OPTIMIZERS, default_value="SGD_Momentum"),
           CSH.CategoricalHyperparameter("batch_size", BATCH_CHOICES,
                                         default_value=16 if 16 in BATCH_CHOICES else BATCH_CHOICES[0])]:
    (cs.add(hp) if hasattr(cs, "add") else cs.add_hyperparameter(hp))
HP_NAMES = ["num_hidden_layers", "hidden_dim", "activation", "use_layernorm",
            "dropout", "lr", "optimizer", "batch_size"]
if args.tune_schedule:
    for hp in [CSH.UniformFloatHyperparameter("warmup_frac", 0.0, 0.2, default_value=0.05),
               CSH.UniformFloatHyperparameter("min_lr_ratio", 0.0, 0.1, default_value=0.0)]:
        (cs.add(hp) if hasattr(cs, "add") else cs.add_hyperparameter(hp))
    HP_NAMES += ["warmup_frac", "min_lr_ratio"]
    print("✅ Jadwal LR ikut dicari: warmup_frac 0–0,2 | min_lr_ratio 0–0,1")
print(f"✅ Search space: HL 0–3 | hidden_dim {HID_MIN}–{HID_MAX} | {len(ACTIVATIONS)} aktivasi | "
      f"{len(OPTIMIZERS)} optimizer | batch {BATCH_CHOICES} | lr 1e-5–1e-1 | dropout 0–0.5")

def native(cfg):
    d = {k: (v.item() if hasattr(v, "item") else v) for k, v in dict(cfg).items()}
    d["num_hidden_layers"] = int(d["num_hidden_layers"]); d["hidden_dim"] = int(d["hidden_dim"])
    d["batch_size"] = int(d["batch_size"]); d["lr"] = float(d["lr"]); d["dropout"] = float(d["dropout"])
    d["use_layernorm"] = d["use_layernorm"] in (True, "True", "true", 1)
    for k in ("warmup_frac", "min_lr_ratio"):     # hanya ada kalau --tune_schedule (KDE menolak kunci asing)
        if k in d: d[k] = float(d[k])
    return d

# ------------------------------------------------------------------------------
# 6. BOHB: model KDE hpbandster + jadwal Hyperband (Successive Halving)
# ------------------------------------------------------------------------------
class BOHBKategorikal(BOHBConfigGenerator):
    """hpbandster memakai normal_reference: bw = 1,06 * std(indeks kategori) * n^(-1/12). Untuk 10-15
    kategori hasilnya > 1, padahal kernel Aitchison-Aitken hanya sah untuk bw <= (c-1)/c. Akibatnya
    kernel kategori yang sama bernilai negatif dan sampling tidak pernah mempertahankan kategori bagus."""
    def new_result(self, job, update_model=True):
        super().new_result(job, update_model)
        if args.cat_bw <= 0: return
        v = np.array(self.vartypes, dtype=float); cat = v > 0
        for m in self.kde_models.values():
            for kde in (m["good"], m["bad"]):
                bw = np.array(kde.bw, dtype=float)
                bw[cat] = np.minimum(bw[cat], args.cat_bw * (v[cat] - 1) / v[cat])
                kde.bw = bw

def kde_selftest():
    """Pastikan KDE benar-benar memilih konfigurasi (bukan fallback random) sebelum training."""
    t = BOHBKategorikal(cs, top_n_percent=15, num_samples=64, random_fraction=0.0,
                            bandwidth_factor=3, min_bandwidth=1e-3)
    r = np.random.default_rng(0)
    for i in range(40):
        j = Job((i, 0, 0), budget=1.0, config=native(cs.sample_configuration()))
        j.result = {"loss": float(r.random()), "info": {}}; j.exception = None; t.new_result(j)
    return sum(bool(t.get_config(1.0)[1]["model_based_pick"]) for _ in range(10))

_hits = kde_selftest()
print(f"✅ Self-test KDE: {_hits}/10 konfigurasi dari model")
if _hits < 8:
    raise SystemExit("❌ KDE tidak aktif (fallback random). Hentikan supaya tidak buang biaya GPU.")

np.random.seed(args.seed); random.seed(args.seed)
cg = BOHBKategorikal(cs, min_points_in_model=None, top_n_percent=15, num_samples=64,
                         random_fraction=1/3, bandwidth_factor=3, min_bandwidth=1e-3)
eta, bmin, bmax = args.eta, args.min_budget, args.max_budget
# FIX: bohb_head.py memakai -int(log(...)+1e-9)+1 -> rung terkecil hilang (3/27 jadi [9, 27])
S = int(-np.log(bmin / bmax) / np.log(eta) + 1e-9) + 1
BUDGETS = [int(round(b)) for b in bmax * np.power(eta, -np.linspace(S - 1, 0, S))]
_n_eval = sum(max(int(int(np.floor(S/(s+1))*eta**s) * eta**(-i)), 1)
              for it in range(args.iters) for s in [S-1-(it % S)] for i in range(s+1))
print(f"✅ BOHB: {args.iters} iterasi | budget epoch {BUDGETS} | eta {eta} | ±{_n_eval} evaluasi")

done = pd.read_csv(RUNS_CSV).to_dict("records") if os.path.exists(RUNS_CSV) else []
done_keys = {(r["iteration"], r["config_id"], r["budget"]): r for r in done}
if done:
    print(f"🔁 {len(done)} evaluasi sebelumnya dibaca dari {RUNS_CSV}")
    cs.seed(args.seed + len(done))                         # supaya sampel acak tidak mengulang awal run

def evaluate(it, cid, cfg, budget, info):
    key = (it, cid, budget)
    if key in done_keys:
        r = done_keys[key]; loss = 1.0 - r["val_auc"]
    else:
        t0 = time.perf_counter()
        res = train_config(cfg, budget, seed=args.seed + 1000 * it + cid)
        loss = 1.0 - res["val_auc"]
        r = {"iteration": it, "config_id": cid, "budget": budget, **{k: cfg[k] for k in HP_NAMES},
             "val_auc": res["val_auc"], "best_epoch": res["best_epoch"], "diverged": res["diverged"],
             "model_based_pick": bool(info.get("model_based_pick", False)),
             "time_min": round((time.perf_counter() - t0) / 60, 2)}
        done.append(r); done_keys[key] = r; pd.DataFrame(done).to_csv(RUNS_CSV, index=False)
        print(f"   it {it:>2} cfg {cid:>2} | {budget:>2} ep | val AUC {r['val_auc']:.4f} | "
              f"{cfg['optimizer']} lr {cfg['lr']:.1e} bs {cfg['batch_size']} | HL {cfg['num_hidden_layers']} "
              f"dim {cfg['hidden_dim']} {cfg['activation']} LN {int(cfg['use_layernorm'])} do {cfg['dropout']:.2f} | "
              f"{'KDE' if r['model_based_pick'] else 'acak'} | {r['time_min']:.1f} mnt", flush=True)
    job = Job((it, 0, cid), budget=float(budget), config=cfg)
    job.result = {"loss": float(loss), "info": {}}; job.exception = None
    cg.new_result(job)
    return loss

if args.reuse_config is None:
    t_bohb = time.perf_counter()
    for it in range(args.iters):
        s = S - 1 - (it % S)
        n0 = int(np.floor(S / (s + 1)) * eta ** s)
        ns = [max(int(n0 * eta ** (-i)), 1) for i in range(s + 1)]
        bs_ = BUDGETS[-s - 1:]
        print(f"\n=== Iterasi {it+1}/{args.iters}: {ns} konfigurasi pada budget {bs_} epoch ===", flush=True)
        configs = []
        for cid in range(ns[0]):
            prev = [r for r in done if r["iteration"] == it and r["config_id"] == cid]
            if prev:                                           # resume: pakai konfigurasi yang tercatat
                cfg = native({k: prev[0][k] for k in HP_NAMES})
                info = {"model_based_pick": bool(prev[0]["model_based_pick"])}
            else:
                c, info = cg.get_config(bs_[0]); cfg = native(c)
            configs.append((cid, cfg, info))
        for stage, (n_keep, budget) in enumerate(zip(ns, bs_)):
            losses = [(evaluate(it, cid, cfg, budget, info), cid, cfg, info) for cid, cfg, info in configs]
            if stage + 1 < len(ns):
                losses.sort(key=lambda x: x[0])
                configs = [(cid, cfg, info) for _, cid, cfg, info in losses[:ns[stage + 1]]]

    runs = pd.DataFrame(done)
    n_kde = int(runs.model_based_pick.astype(bool).sum())
    print(f"\n✅ BOHB selesai - {(time.perf_counter()-t_bohb)/3600:.2f} jam (sesi ini) | {len(runs)} evaluasi | "
          f"{n_kde} dari model KDE, {len(runs) - n_kde} acak")
    if n_kde == 0:
        print("⚠️  Tidak ada konfigurasi dari model KDE -> BOHB setara random search. Tambah --iters.")

    # Konfigurasi terbaik = val AUC tertinggi pada budget MAKSIMUM (yang paling sebanding)
    top = runs[runs.budget == BUDGETS[-1]].sort_values("val_auc", ascending=False)
    best_row = top.iloc[0]
    BEST = native({k: best_row[k] for k in HP_NAMES})
    print(f"🏆 Konfigurasi terbaik (val AUC {best_row.val_auc:.4f} @ {BUDGETS[-1]} epoch): {BEST}")

else:
    # Pencarian dilewati: pakai konfigurasi terbaik dari run BOHB sebelumnya
    _prev = json.load(open(args.reuse_config))
    BEST = native(_prev["best_config"]); runs, top, n_kde = None, None, _prev.get("n_model_based")
    assert BUDGETS[-1] == _prev["budgets"][-1], f"max_budget harus {_prev['budgets'][-1]} agar sama dengan run lama"
    print(f"🔁 Pencarian BOHB dilewati, konfigurasi dari {args.reuse_config}: {BEST}")

# ------------------------------------------------------------------------------
# 7. Latih ulang: konfigurasi BOHB terbaik & konfigurasi default, lalu evaluasi test SEKALI
# ------------------------------------------------------------------------------
BEST.setdefault("warmup_frac", WARMUP_FRAC); BEST.setdefault("min_lr_ratio", 0.0)   # dicatat di hasil
FINAL_SEEDS = [int(x) for x in args.final_seeds.split(",")]
SEED_DIR = os.path.join(OUT_DIR, "seeds")

def final_run(name, cfg, seed, primary):
    """primary=True: seed utama, menulis file hasil seperti versi sebelumnya.
    primary=False: seed tambahan, hanya prediksi + ringkasan (untuk mean ± std antar seed)."""
    print(f"\n🚀 Final {name} seed {seed}: {cfg} | {BUDGETS[-1]} epoch")
    t0 = time.perf_counter()
    res = train_config(cfg, BUDGETS[-1], seed=seed, keep_best=True, log=True)
    model = res["model"]; n_params = sum(p.numel() for p in model.parameters())
    pv, yv = predict(model, VA); th = youden(pv, yv)
    pt, yt = predict(model, TE); m = metrics(pt, yt, th)
    waktu = round((time.perf_counter() - t0) / 60, 2)
    lab = f"{LABEL}_{name}"
    out = {"nama": name, "seed": seed, **cfg, "params": n_params, "best_epoch": res["best_epoch"],
           "val_macro_auc": round(res["val_auc"], 4),
           "test_macro_auc": round(m["macro_auc"], 4), "test_accuracy": round(m["accuracy"], 4),
           "test_sensitivity": round(m["macro_sens"], 4), "test_specificity": round(m["macro_spec"], 4),
           "test_macro_f1": round(m["macro_f1"], 4), "waktu_menit": waktu}
    if not primary:
        os.makedirs(SEED_DIR, exist_ok=True)
        np.save(os.path.join(SEED_DIR, f"val_preds_{lab}_seed{seed}.npy"), pv)
        np.save(os.path.join(SEED_DIR, f"test_preds_{lab}_seed{seed}.npy"), pt)
        pd.DataFrame(res["history"]).to_csv(os.path.join(SEED_DIR, f"history_{lab}_seed{seed}.csv"), index=False)
        print(f"   ✅ seed {seed}: val AUC {res['val_auc']:.4f} | TEST AUC {m['macro_auc']:.4f} | "
              f"acc {m['accuracy']:.4f} sens {m['macro_sens']:.4f} spec {m['macro_spec']:.4f}")
        return out
    np.save(os.path.join(OUT_DIR, f"test_preds_{lab}.npy"), pt)   # untuk uji DeLong / bootstrap tanpa GPU
    np.save(os.path.join(OUT_DIR, f"val_preds_{lab}.npy"), pv)    # untuk threshold alternatif (dipilih dari val)
    pd.DataFrame(res["history"]).to_csv(os.path.join(OUT_DIR, f"history_{lab}.csv"), index=False)
    rows = [{"penyakit": c, "auc": round(m["per_class_auc"][c], 4), "auc_paper": PAPER_PER_CLASS[c],
             "delta": round(m["per_class_auc"][c] - PAPER_PER_CLASS[c], 4),
             "threshold_youden": round(th[i], 6), "accuracy": round(m["per_class_acc"][i], 4),
             "sensitivity": round(m["per_class_sens"][i], 4), "specificity": round(m["per_class_spec"][i], 4)}
            for i, c in enumerate(CLASS_NAMES)]
    rows.append({"penyakit": "Rata-rata (macro)", "auc": round(m["macro_auc"], 4), "auc_paper": PAPER_AUC_MEAN,
                 "delta": round(m["macro_auc"] - PAPER_AUC_MEAN, 4), "threshold_youden": None,
                 "accuracy": round(m["accuracy"], 4), "sensitivity": round(m["macro_sens"], 4),
                 "specificity": round(m["macro_spec"], 4)})
    pd.DataFrame(rows).to_csv(os.path.join(OUT_DIR, f"test_results_{lab}.csv"), index=False)
    summ = [("best_epoch", res["best_epoch"], None), ("best_val_auc", round(res["val_auc"], 6), None),
            ("test_macro_auc", round(m["macro_auc"], 6), PAPER_AUC_MEAN),
            ("test_accuracy", round(m["accuracy"], 6), None), ("test_sensitivity", round(m["macro_sens"], 6), None),
            ("test_specificity", round(m["macro_spec"], 6), None), ("test_macro_f1", round(m["macro_f1"], 6), None),
            ("params_dilatih", n_params, None), ("waktu_menit", waktu, None), ("seed", seed, None)]
    summ += [(f"hp_{k}", v, None) for k, v in cfg.items()]
    pd.DataFrame(summ, columns=["metrik", "nilai", "paper"]).to_csv(
        os.path.join(OUT_DIR, f"test_summary_{lab}.csv"), index=False)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "meta_mode": META_MODE,
                "feat_source": FEAT_INFO["source_checkpoint"]}, os.path.join(OUT_DIR, f"best_{lab}.pth"))
    print(f"   ✅ val AUC {res['val_auc']:.4f} (epoch {res['best_epoch']}) | TEST macro AUC {m['macro_auc']:.4f} | "
          f"acc {m['accuracy']:.4f} sens {m['macro_sens']:.4f} spec {m['macro_spec']:.4f}")
    return out

# Label val/test ikut disimpan di folder hasil supaya analisis tidak bergantung pada folder fitur
np.save(os.path.join(OUT_DIR, "val_labels.npy"), VA[2].cpu().numpy())
np.save(os.path.join(OUT_DIR, "test_labels.npy"), TE[2].cpu().numpy())

final, semua_seed = [], []
for name, cfg in (("default", DEFAULT_CONFIG), ("bohb", BEST)):
    for k, sd in enumerate(FINAL_SEEDS):
        r = final_run(name, cfg, sd, primary=(k == 0))
        semua_seed.append(r)
        if k == 0: final.append(r)
# ------------------------------------------------------------------------------
# 8. (opsional) REFIT: head BOHB dilatih ulang di train+val, lalu dites sekali
#    Val sudah ikut dilatih, jadi threshold TIDAK boleh dari val. Threshold diambil dari prediksi
#    out-of-fold (5-fold per pasien) di train+val dengan konfigurasi & jumlah epoch yang sama.
# ------------------------------------------------------------------------------
def train_fixed(cfg, epochs, seed, data):
    """Latih `epochs` epoch penuh tanpa val/early stopping (untuk refit). Return model epoch terakhir."""
    set_seed(seed); model = Head(cfg).to(DEVICE); bs = int(cfg["batch_size"])
    X, M_, Y = data; n = len(X); steps_ep = n // bs; total = steps_ep * epochs
    opt = get_optimizer(model, cfg); sched = make_sched(opt, cfg, total)
    crit = nn.BCEWithLogitsLoss(); g = torch.Generator(device="cpu").manual_seed(seed)
    for ep in range(epochs):
        model.train(); perm = torch.randperm(n, generator=g).to(DEVICE)
        for k in range(steps_ep):
            idx = perm[k * bs:(k + 1) * bs]
            loss = crit(model(X[idx], M_[idx]), Y[idx])
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD); opt.step(); sched.step()
    return model

def refit_run(name, cfg, epochs, n_fold=5):
    from sklearn.model_selection import GroupKFold
    print(f"\n🔁 Refit {name}: train+val, {epochs} epoch, threshold dari OOF {n_fold}-fold per pasien")
    t0 = time.perf_counter()
    TV = tuple(torch.cat([a, b]) for a, b in zip(TR, VA))
    ids = []
    for s_ in ("train", "val"):
        f_ = os.path.join(FEAT_DIR, f"ids_{s_}.csv")
        ids += pd.read_csv(f_)["Image Index"].astype(str).str[:8].tolist() if os.path.exists(f_) else []
    groups = np.array(ids) if len(ids) == len(TV[0]) else np.arange(len(TV[0]))
    if len(ids) != len(TV[0]): print("⚠️  ids_*.csv tidak lengkap: fold dibagi per gambar, bukan per pasien")
    oof = np.zeros((len(TV[0]), N_CLASSES), dtype=np.float32)
    for k, (tr_i, ho_i) in enumerate(GroupKFold(n_fold).split(np.zeros(len(groups)), groups=groups)):
        tr_t, ho_t = torch.tensor(tr_i, device=DEVICE), torch.tensor(ho_i, device=DEVICE)
        mdl = train_fixed(cfg, epochs, args.seed + k, tuple(a[tr_t] for a in TV))
        oof[ho_i] = predict(mdl, tuple(a[ho_t] for a in TV))[0]
        print(f"   fold {k+1}/{n_fold} selesai", flush=True)
    y_tv = TV[2].cpu().numpy(); th = youden(oof, y_tv)
    model = train_fixed(cfg, epochs, args.seed, TV)
    pt, yt = predict(model, TE); m = metrics(pt, yt, th)
    lab = f"{LABEL}_{name}_refit"; waktu = round((time.perf_counter() - t0) / 60, 2)
    np.save(os.path.join(OUT_DIR, f"test_preds_{lab}.npy"), pt)
    np.save(os.path.join(OUT_DIR, f"oof_preds_{lab}.npy"), oof)
    np.save(os.path.join(OUT_DIR, "oof_labels.npy"), y_tv)
    pd.DataFrame([("refit_epochs", epochs, None), ("oof_macro_auc", round(roc_auc_score(y_tv, oof, average="macro"), 6), None),
                  ("test_macro_auc", round(m["macro_auc"], 6), PAPER_AUC_MEAN), ("test_accuracy", round(m["accuracy"], 6), None),
                  ("test_sensitivity", round(m["macro_sens"], 6), None), ("test_specificity", round(m["macro_spec"], 6), None),
                  ("test_macro_f1", round(m["macro_f1"], 6), None), ("waktu_menit", waktu, None)],
                 columns=["metrik", "nilai", "paper"]).to_csv(os.path.join(OUT_DIR, f"test_summary_{lab}.csv"), index=False)
    torch.save({"model_state_dict": model.state_dict(), "config": cfg, "epochs": epochs, "thresholds_oof": th.tolist()},
               os.path.join(OUT_DIR, f"best_{lab}.pth"))
    print(f"   ✅ refit: OOF AUC {roc_auc_score(y_tv, oof, average='macro'):.4f} | TEST AUC {m['macro_auc']:.4f} | "
          f"acc {m['accuracy']:.4f} sens {m['macro_sens']:.4f} spec {m['macro_spec']:.4f} | {waktu:.1f} mnt")
    return {"nama": f"{name}_refit", "seed": args.seed, **cfg, "params": sum(p.numel() for p in model.parameters()),
            "best_epoch": epochs, "val_macro_auc": None, "test_macro_auc": round(m["macro_auc"], 4),
            "test_accuracy": round(m["accuracy"], 4), "test_sensitivity": round(m["macro_sens"], 4),
            "test_specificity": round(m["macro_spec"], 4), "test_macro_f1": round(m["macro_f1"], 4), "waktu_menit": waktu}

if args.refit:
    utama_bohb = [r for r in final if r["nama"] == "bohb"][0]
    final.append(refit_run("bohb", BEST, int(utama_bohb["best_epoch"])))

comp = pd.DataFrame(final)
comp.to_csv(os.path.join(OUT_DIR, f"bohb_vs_default_{LABEL}.csv"), index=False)
if len(FINAL_SEEDS) > 1:
    sd_df = pd.DataFrame(semua_seed)
    sd_df.to_csv(os.path.join(OUT_DIR, f"final_seeds_{LABEL}.csv"), index=False)
    kol = ["val_macro_auc", "test_macro_auc", "test_accuracy", "test_sensitivity", "test_specificity", "test_macro_f1"]
    print(f"\n  Rata-rata ± std {len(FINAL_SEEDS)} seed:")
    print(sd_df.groupby("nama")[kol].agg(["mean", "std"]).round(4).to_string())
if top is not None:
    top.head(10).to_csv(os.path.join(OUT_DIR, f"bohb_top10_{LABEL}.csv"), index=False)
json.dump({"best_config": BEST, "budgets": BUDGETS, "iters": args.iters, "eta": eta,
           "n_evaluations": None if runs is None else len(runs), "n_model_based": n_kde,
           "reused_from": args.reuse_config, "final_seeds": FINAL_SEEDS,
           "search_space": {"num_hidden_layers": [0, 1, 2, 3], "hidden_dim": [HID_MIN, HID_MAX],
                            "activation": list(ACTIVATIONS), "use_layernorm": [True, False],
                            "dropout": [0.0, 0.5], "lr": [1e-5, 1e-1], "optimizer": OPTIMIZERS,
                            "batch_size": BATCH_CHOICES,
                            **({"warmup_frac": [0.0, 0.2], "min_lr_ratio": [0.0, 0.1]} if args.tune_schedule
                               else {"warmup_frac": "tetap 0.05", "min_lr_ratio": "tetap 0"})}},
          open(os.path.join(OUT_DIR, f"best_config_{LABEL}.json"), "w"), indent=2)
print(f"\n{'='*70}\n  DEFAULT vs BOHB — {LABEL}\n{'='*70}")
print(comp.to_string(index=False))
print(f"\n✅ Tersimpan di {OUT_DIR}")
