#!/usr/bin/env python3
# Jalankan: python3 vit_meta18_ft15_frozen30.py
# # ViT + Metadata 18 dimensi — Fine-tune 15 epoch, lalu Frozen 30 epoch
# 
# Metadata 18 dim (umur, gender, posisi X-ray + riwayat medis 15-dim). Training dua fase dalam satu notebook:
# 
# | Fase | Epoch | ViT backbone | Yang dilatih |
# |---|---|---|---|
# | 1 | 15 | **fine-tune penuh** | ViT + MetaNet + head |
# | 2 | 30 | **dibekukan** (bobot terbaik fase 1, mode eval) | MetaNet + head |
# 
# Fase 2 dimulai dari checkpoint terbaik fase 1 (berdasarkan val AUC). Model akhir = checkpoint dengan val AUC
# tertinggi dari kedua fase, lalu dievaluasi **sekali** di test set.
# 
# Data, split, metadata, MetaNet, head, optimizer (SGD lr 3e-2, momentum 0.9, warmup + cosine per fase), batch 16,
# Youden, dan format CSV **sama** dengan `vit_meta18_15ep.ipynb`.
# Output: `/workspace/checkpoints/vit_meta18_ft15_frozen30/` + subfolder `features/` (numpy untuk BOHB).
# Kalau terputus, jalankan ulang file ini: training lanjut otomatis dari fase & epoch terakhir.

# ==============================================================================
# 1. IMPORT, KONFIGURASI, SEED
# ==============================================================================
import os, random, warnings, json, time, math, copy
import numpy as np
import pandas as pd
from pathlib import Path
from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim.lr_scheduler import LambdaLR
import torchvision.transforms as T
import transformers
from transformers import ViTModel

warnings.filterwarnings("ignore")

# ---------------- Lokasi data & output ----------------
BASE_DIR       = "/workspace/nih14_data"
RESIZED_DIR    = os.path.join(BASE_DIR, "images_resized")
CSV_PATH       = os.path.join(BASE_DIR, "Data_Entry_2017_v2020.csv")
TRAIN_VAL_LIST = os.path.join(BASE_DIR, "train_val_list.txt")
TEST_LIST      = os.path.join(BASE_DIR, "test_list.txt")
PKL_HISTORY    = os.path.join(BASE_DIR, "data_with_history.pkl")
RESUME         = True        # lanjutkan dari checkpoint terakhir kalau ada

# ---------------- Metadata ----------------
META_MODE      = "meta18"     # umur, gender, posisi X-ray + riwayat medis 15-dim
META_DIM       = 18
META_OUT       = 768

# ---------------- Konstanta ----------------
TARGET_SIZE  = (224, 224)
N_CLASSES    = 14
VIT_DIM      = 768

# ---------------- Hyperparameter ----------------
BATCH_SIZE   = 16
LR_INIT      = 3e-2
MOMENTUM     = 0.9
WEIGHT_DECAY = 0.0
DROPOUT      = 0.1
EPOCHS_FT     = 15         # fase 1: full fine-tune
EPOCHS_FROZEN = 30         # fase 2: backbone dibekukan
N_EPOCHS      = EPOCHS_FT + EPOCHS_FROZEN
# Augmentasi data train (eksperimen 4): AUGMENT=1 python3 <file ini>. Default mati (sesuai paper).
AUGMENT        = os.environ.get("AUGMENT", "0") == "1"
_SUF           = "_aug" if AUGMENT else ""
LABEL          = f"ViT_{META_MODE}_ft{EPOCHS_FT}_frozen{EPOCHS_FROZEN}{_SUF}"
SAVE_DIR       = f"/workspace/checkpoints/vit_{META_MODE}_ft{EPOCHS_FT}_frozen{EPOCHS_FROZEN}{_SUF}"
WARMUP_STEPS = 500
MAX_GRAD     = 1.0
NUM_WORKERS  = 4
SEED         = 42
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP      = torch.cuda.is_available()

CLASS_NAMES = [
    "Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass",
    "Nodule","Pneumonia","Pneumothorax","Consolidation","Edema",
    "Emphysema","Fibrosis","Pleural_Thickening","Hernia"
]
assert len(CLASS_NAMES) == N_CLASSES

# Pembanding: Table 5 paper, kolom "ViT" (gambar saja). Paper tidak punya varian ViT + metadata.
PAPER_AUC_MEAN  = 0.814
PAPER_PER_CLASS = {
    "Infiltration": 0.705, "Effusion": 0.856, "Atelectasis": 0.798, "Nodule": 0.748,
    "Mass": 0.801, "Pneumothorax": 0.860, "Consolidation": 0.790, "Pleural_Thickening": 0.757,
    "Cardiomegaly": 0.881, "Emphysema": 0.875, "Edema": 0.897, "Fibrosis": 0.789,
    "Pneumonia": 0.758, "Hernia": 0.894,
}
PAPER_SUMMARY = {}     # paper tidak melaporkan accuracy/sens/spec untuk baseline

# Table 1 paper, kolom "past medical history partitioning" (jumlah label per penyakit)
PAPER_TABLE1_HIST = {
    "Infiltration": 18339, "Effusion": 12606, "Atelectasis": 10675, "Nodule": 5461,
    "Mass": 4999, "Pneumothorax": 5109, "Consolidation": 4423, "Pleural_Thickening": 3013,
    "Cardiomegaly": 2442, "Emphysema": 2369, "Edema": 2253, "Fibrosis": 1424,
    "Pneumonia": 1336, "Hernia": 181,
}   # total 74,630

def set_seed(s=42):
    random.seed(s)
    os.environ["PYTHONHASHSEED"] = str(s)
    np.random.seed(s)
    torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False

set_seed(SEED)
os.makedirs(SAVE_DIR, exist_ok=True)

print(f"✅ Eksperimen : {LABEL}")
print(f"✅ Device     : {DEVICE} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
print(f"✅ torch {torch.__version__} | transformers {transformers.__version__}")
print(f"✅ Epoch      : fase 1 fine-tune {EPOCHS_FT} + fase 2 frozen {EPOCHS_FROZEN} = {N_EPOCHS} | batch {BATCH_SIZE} | output -> {SAVE_DIR}")
print(f"✅ Model      : ViT-B/16 (token CLS) + MetaNet({META_DIM}->768), fusion 2x768 -> classifier")
print(f"✅ Metadata   : {META_MODE} ({META_DIM} dim)")
print(f"✅ Augmentasi : {'YA (train saja)' if AUGMENT else 'tidak'}")

# ==============================================================================
# 2. CSV, LABEL, SPLIT RESMI
# ==============================================================================
n_resized = len(list(Path(RESIZED_DIR).glob("*.jpg")))
print(f"✅ images_resized: {n_resized:,}")
if n_resized == 0:
    raise RuntimeError("❌ images_resized kosong!")

df = pd.read_csv(CSV_PATH)
df.columns = df.columns.str.strip()
print(f"✅ CSV: {len(df):,} baris")

if not os.path.exists(PKL_HISTORY):
    raise RuntimeError(f"❌ {PKL_HISTORY} tidak ditemukan")
# Dataset disamakan dengan paper & baseline (partisi past medical history, Table 1).
# history_vec dipakai sebagai input hanya kalau META_MODE = "meta18".
df_hist = pd.read_pickle(PKL_HISTORY)[["Image Index", "history_vec"]]
n_before = len(df)
df = df.merge(df_hist, on="Image Index", how="inner")   # gambar riwayat ikut terbuang (sama dengan baseline)
df["history_vec"] = df["history_vec"].apply(lambda x: [float(v) for v in x])
assert all(len(v) == 15 for v in df["history_vec"]), "❌ history_vec harus 15-dim"
bad_15 = sum(1 for v in df["history_vec"] if (v[14] == 1.0) != (sum(v[:14]) == 0))
if bad_15:
    print(f"⚠️  {bad_15:,} history_vec tidak sesuai aturan dimensi ke-15 (sehat) paper")
print(f"✅ Partisi past medical history: {len(df):,} gambar (dibuang {n_before-len(df):,})")

def make_label_vector(s):
    vec = np.zeros(N_CLASSES, dtype=np.float32)
    if pd.isna(s) or s == "No Finding":
        return vec
    parts = s.split("|")
    for i, c in enumerate(CLASS_NAMES):
        if c in parts:
            vec[i] = 1.0
    return vec

df["labels"]     = df["Finding Labels"].apply(make_label_vector)

# --- 3 metadata pasien (hal. 2545 paper) ---
age               = pd.to_numeric(df["Patient Age"], errors="coerce").fillna(49)
df["age_norm"]    = ((age - 1) / 96).clip(0, 1).astype(np.float32)          # [1,97] -> [0,1]
df["gender_norm"] = df["Patient Sex"].map({"M": 0.0, "F": 1.0}).fillna(0.0).astype(np.float32)
df["pos_norm"]    = df["View Position"].map({"PA": 0.0, "AP": 1.0}).fillna(0.0).astype(np.float32)
df["img_path"]   = df["Image Index"].apply(lambda x: os.path.join(RESIZED_DIR, Path(x).stem + ".jpg"))
df["patient_id"] = df["Image Index"].apply(lambda x: str(x)[:8])
df = df[df["img_path"].apply(os.path.exists)].reset_index(drop=True)
print(f"✅ Data valid: {len(df):,}")

_counts = np.vstack(df["labels"].values).sum(0).astype(int)
print(f"   {'Penyakit':<20}{'Data ini':>10}{'Paper':>10}")
for i, c in enumerate(CLASS_NAMES):
    print(f"   {c:<20}{_counts[i]:>10,}{PAPER_TABLE1_HIST[c]:>10,}")
print(f"   {'Total':<20}{_counts.sum():>10,}{sum(PAPER_TABLE1_HIST.values()):>10,}")

for p in [TRAIN_VAL_LIST, TEST_LIST]:
    if not os.path.exists(p):
        raise RuntimeError(f"❌ {p} tidak ditemukan — unduh dari rilis resmi NIH ChestX-ray14")

def read_list(path):
    with open(path) as f:
        return set(l.strip() for l in f if l.strip())

trainval_df = df[df["Image Index"].isin(read_list(TRAIN_VAL_LIST))].reset_index(drop=True)
test_df     = df[df["Image Index"].isin(read_list(TEST_LIST))].reset_index(drop=True)

tv_pts = trainval_df["patient_id"].unique()
train_pts, val_pts = train_test_split(tv_pts, test_size=0.10, random_state=SEED)
train_df = trainval_df[trainval_df["patient_id"].isin(train_pts)].reset_index(drop=True)
val_df   = trainval_df[trainval_df["patient_id"].isin(val_pts)].reset_index(drop=True)

assert not set(train_df.patient_id) & set(test_df.patient_id), "❌ pasien bocor train-test"
assert not set(val_df.patient_id) & set(test_df.patient_id), "❌ pasien bocor val-test"
print(f"✅ Split resmi: Train {len(train_df):,} | Val {len(val_df):,} | Test {len(test_df):,}")

# ==============================================================================
# 3. TRANSFORM, DATASET, DATALOADER
# ==============================================================================
TF = T.Compose([
    T.Resize(TARGET_SIZE),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
# Augmentasi ringan khusus data train. Tanpa flip horizontal: posisi jantung di kiri harus tetap.
# Val, test, dan ekstraksi fitur selalu memakai TF (tanpa augmentasi).
TF_TRAIN = T.Compose([
    T.RandomResizedCrop(TARGET_SIZE, scale=(0.85, 1.0), ratio=(0.95, 1.05)),
    T.RandomRotation(7),
    T.ColorJitter(brightness=0.1, contrast=0.1),
    T.ToTensor(),
    T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
]) if AUGMENT else TF

class NIHDataset(Dataset):
    def __init__(self, dataframe, transform):
        self.df        = dataframe.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = self.transform(Image.open(row["img_path"]).convert("RGB"))
        labels = torch.tensor(row["labels"], dtype=torch.float32)
        meta = [row["age_norm"], row["gender_norm"], row["pos_norm"]]      # 3 dim
        if META_MODE == "meta18":
            meta = meta + row["history_vec"]                               # + 15 dim = 18
        meta = torch.tensor(meta, dtype=torch.float32)
        return img, meta, labels

train_gen = torch.Generator(); train_gen.manual_seed(SEED)   # di-reseed tiap epoch (aman untuk resume)
_loader_kw = dict(num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available(),
                  persistent_workers=NUM_WORKERS > 0)
train_loader = DataLoader(NIHDataset(train_df, TF_TRAIN), batch_size=BATCH_SIZE, shuffle=True,
                          generator=train_gen, drop_last=True, **_loader_kw)
val_loader   = DataLoader(NIHDataset(val_df, TF), batch_size=BATCH_SIZE * 2, shuffle=False, **_loader_kw)
test_loader  = DataLoader(NIHDataset(test_df, TF), batch_size=BATCH_SIZE * 2, shuffle=False, **_loader_kw)
print(f"✅ DataLoader: train={len(train_loader)} | val={len(val_loader)} | test={len(test_loader)} batches")
_m = train_loader.dataset[0][1]
print(f"✅ Contoh metadata ({META_MODE}, {len(_m)} dim): {[round(float(v), 3) for v in _m]}")
assert len(_m) == META_DIM

# ==============================================================================
# 4. MODEL: ViT (token CLS) + MetaNet + fusion + classifier
# ==============================================================================
class MetaNet(nn.Module):                                   # sama dengan model lengkap (Figure 4)
    def __init__(self, in_dim=META_DIM, out_dim=META_OUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 512),
            nn.ReLU(),
            nn.BatchNorm1d(512),
            nn.Linear(512, 1024),
            nn.ReLU(),
            nn.BatchNorm1d(1024),
            nn.Linear(1024, 768),
            nn.ReLU(),
            nn.BatchNorm1d(768),
            nn.Linear(768, out_dim),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        return self.net(x)                                   # (B, 768)


class ViTMeta(nn.Module):
    def __init__(self):
        super().__init__()
        self.vit = ViTModel.from_pretrained(
            "google/vit-base-patch16-224-in21k",
            add_pooling_layer=False,
            hidden_dropout_prob=DROPOUT,
            attention_probs_dropout_prob=DROPOUT,
        )
        self.backbone_frozen = False
        self.meta_net = MetaNet()
        self.head = nn.Linear(2 * VIT_DIM, N_CLASSES)        # [CLS gambar ; fitur metadata] = 1536
        nn.init.xavier_uniform_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def train(self, mode=True):
        super().train(mode)
        if self.backbone_frozen:
            self.vit.eval()                                  # backbone beku selalu eval: dropout mati, fitur tetap
        return self

    def forward(self, images, metadata):
        if self.backbone_frozen:
            with torch.no_grad():
                cls = self.vit(pixel_values=images, return_dict=True).last_hidden_state[:, 0]   # (B, 768)
        else:
            cls = self.vit(pixel_values=images, return_dict=True).last_hidden_state[:, 0]   # (B, 768)
        f_meta = self.meta_net(metadata)                                              # (B, 768)
        g = torch.stack([cls, f_meta], dim=1)                # (B, 2, 768) — fusion seperti Eq.10
        return self.head(g.flatten(start_dim=1))             # (B, 14)


def forward_batch(model, batch):
    img, meta, lbl = batch
    img, meta, lbl = img.to(DEVICE), meta.to(DEVICE), lbl.to(DEVICE)
    return model(img, meta), lbl

set_seed(SEED)
model = ViTMeta().to(DEVICE)


def set_backbone_frozen(model, frozen):
    """frozen=True: ViT tidak dilatih (requires_grad False, eval, no_grad). frozen=False: fine-tune penuh."""
    for p in model.vit.parameters():
        p.requires_grad = not frozen
    model.backbone_frozen = frozen
    model.train(model.training)


def count_params(module):
    total = sum(p.numel() for p in module.parameters())
    train = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return total, train


def print_param_table(model, title):
    print(f"\n   {title}")
    print(f"   {'Bagian':<22}{'Total':>14}{'Dilatih':>14}{'Dibekukan':>14}")
    print(f"   {'-'*64}")
    for name, child in model.named_children():
        t, tr = count_params(child)
        print(f"   {name:<22}{t:>14,}{tr:>14,}{t-tr:>14,}")
    t, tr = count_params(model)
    print(f"   {'-'*64}")
    print(f"   {'TOTAL':<22}{t:>14,}{tr:>14,}{t-tr:>14,}")
    print(f"   Parameter dilatih: {tr:,} dari {t:,} ({100*tr/t:.1f}%)")
    return t, tr


print("✅ Model siap")
set_backbone_frozen(model, True)
N_PARAMS_TOTAL, N_PARAMS_TRAIN_P2 = print_param_table(model, "FASE 2 (ViT dibekukan)")
set_backbone_frozen(model, False)
_, N_PARAMS_TRAIN_P1 = print_param_table(model, "FASE 1 (fine-tune penuh)")
assert N_PARAMS_TRAIN_P1 == N_PARAMS_TOTAL

# ==============================================================================
# 5. CEK CEPAT: bentuk tensor, memori GPU, perkiraan waktu
#    (bobot model dikembalikan seperti semula setelah cek ini)
# ==============================================================================
_init_state = copy.deepcopy(model.state_dict())
_b = next(iter(train_loader))

model.eval()
with torch.no_grad(), torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
    print(f"   token ViT  : {tuple(model.vit(pixel_values=_b[0][:2].to(DEVICE)).last_hidden_state.shape)}"
          f"  (harus (2, 197, 768))")
    print(f"   metadata   : {tuple(_b[1][:2].shape)}  (harus (2, {META_DIM}))")
    _logits, _ = forward_batch(model, [t[:2] for t in _b])
    print(f"   logits     : {tuple(_logits.shape)}  (harus (2, 14))")

_crit = nn.BCEWithLogitsLoss()
N_BENCH = 10

def bench(frozen):
    set_backbone_frozen(model, frozen)
    model.train()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
    for i in range(N_BENCH + 2):
        if i == 2:
            if torch.cuda.is_available(): torch.cuda.synchronize()
            t0 = time.perf_counter()
        with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
            _logits, _lbl = forward_batch(model, _b)
        _crit(_logits.float(), _lbl).backward()
        model.zero_grad(set_to_none=True)
    if torch.cuda.is_available(): torch.cuda.synchronize()
    sec = (time.perf_counter() - t0) / N_BENCH
    mem = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else float("nan")
    return sec, mem

sec_ft, mem_ft = bench(frozen=False)
sec_fz, mem_fz = bench(frozen=True)
set_backbone_frozen(model, False)
ep_ft = sec_ft * len(train_loader) * 1.15                  # +~15% untuk validasi
ep_fz = sec_fz * len(train_loader) * 1.15
print(f"   fase 1 (fine-tune): {sec_ft:.3f} s/step | ~{ep_ft/60:.0f} menit/epoch | GPU {mem_ft:.1f} GB")
print(f"   fase 2 (frozen)   : {sec_fz:.3f} s/step | ~{ep_fz/60:.0f} menit/epoch | GPU {mem_fz:.1f} GB")
print(f"   perkiraan total   : ~{(ep_ft*EPOCHS_FT + ep_fz*EPOCHS_FROZEN)/3600:.1f} jam "
      f"(vs ~{ep_ft*N_EPOCHS/3600:.1f} jam kalau {N_EPOCHS} epoch fine-tune penuh)")

model.load_state_dict(_init_state)
del _init_state, _b, _logits
model.zero_grad(set_to_none=True)
if torch.cuda.is_available(): torch.cuda.empty_cache()
set_seed(SEED)
print("✅ Cek selesai, bobot model dikembalikan")

# ==============================================================================
# 6. EVALUASI, YOUDEN, TRAINING LOOP (checkpoint, resume, CSV per epoch)
# ==============================================================================
def find_youden_thresholds(preds_np, acts_np):
    thresholds = np.full(N_CLASSES, 0.5)
    for c in range(N_CLASSES):
        try:
            fpr, tpr, thresh = roc_curve(acts_np[:, c], preds_np[:, c])
            j = tpr - fpr
            j[~np.isfinite(thresh)] = -np.inf               # abaikan threshold inf (prediksi semua negatif)
            thresholds[c] = float(thresh[np.argmax(j)])
        except Exception:
            thresholds[c] = 0.5
    return thresholds


def evaluate(model, loader, split_name, thresholds=None, self_youden=False):
    # self_youden=True: threshold Youden dihitung dari data yang sama (dipakai untuk pemantauan val per epoch)
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    loss_sum, preds_list, acts_list = 0.0, [], []
    with torch.no_grad():
        for batch in loader:
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits, lbl = forward_batch(model, batch)
            loss_sum += criterion(logits.float(), lbl).item()
            preds_list.append(torch.sigmoid(logits.float()).cpu().numpy())
            acts_list.append(lbl.cpu().numpy())

    preds_np, acts_np = np.vstack(preds_list), np.vstack(acts_list)
    macro_auc = float(roc_auc_score(acts_np, preds_np, average="macro"))
    per_class_auc = {CLASS_NAMES[i]: round(float(roc_auc_score(acts_np[:, i], preds_np[:, i])), 4)
                     for i in range(N_CLASSES)}
    result = {"split": split_name, "loss": round(loss_sum / max(len(loader), 1), 6),
              "macro_auc": round(macro_auc, 6), "per_class_auc": per_class_auc,
              "preds_np": preds_np, "acts_np": acts_np}

    if self_youden:
        thresholds = find_youden_thresholds(preds_np, acts_np)
    if thresholds is not None:
        bin_preds = (preds_np > thresholds[np.newaxis, :]).astype(int)
        sens, spec, accs = [], [], []
        for c in range(N_CLASSES):
            yt, yp = acts_np[:, c], bin_preds[:, c]
            TP = ((yp == 1) & (yt == 1)).sum(); FN = ((yp == 0) & (yt == 1)).sum()
            TN = ((yp == 0) & (yt == 0)).sum(); FP = ((yp == 1) & (yt == 0)).sum()
            sens.append(float(TP / (TP + FN + 1e-8))); spec.append(float(TN / (TN + FP + 1e-8)))
            accs.append(float((TP + TN) / len(yt)))
        result.update({
            "thresholds": [float(t) for t in thresholds],
            "per_class_sens": dict(zip(CLASS_NAMES, sens)),
            "per_class_spec": dict(zip(CLASS_NAMES, spec)),
            "per_class_acc":  dict(zip(CLASS_NAMES, accs)),
            "accuracy":   round(float(accuracy_score(acts_np.flatten(), bin_preds.flatten())), 6),
            "macro_f1":   round(float(f1_score(acts_np, bin_preds, average="macro", zero_division=0)), 6),
            "macro_sens": round(float(np.mean(sens)), 6),
            "macro_spec": round(float(np.mean(spec)), 6),
        })
    return result


HISTORY_CSV = os.path.join(SAVE_DIR, f"history_{LABEL}.csv")
BEST_P1     = os.path.join(SAVE_DIR, f"best_phase1_{LABEL}.pth")   # titik awal fase 2
BEST_ALL    = os.path.join(SAVE_DIR, f"best_{LABEL}.pth")          # model akhir (val AUC tertinggi kedua fase)

def _atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def save_history_csv(history):
    # satu baris per epoch (kedua fase): fase, loss, LR, waktu, AUC/accuracy/sensitivity/specificity validasi,
    # AUC validasi per penyakit. Acc/sens/spec val memakai threshold Youden dari val epoch itu.
    pd.DataFrame(history).to_csv(HISTORY_CSV, index=False)


def run_phase(model, phase, n_epochs, frozen, history, best_auc, best_info):
    last_path = os.path.join(SAVE_DIR, f"last_phase{phase}_{LABEL}.pth")
    run_config = {"LABEL": LABEL, "META_MODE": META_MODE, "PHASE": phase, "FROZEN": frozen,
                  "EPOCHS_FT": EPOCHS_FT, "EPOCHS_FROZEN": EPOCHS_FROZEN,
                  "BATCH_SIZE": BATCH_SIZE, "LR_INIT": LR_INIT, "SEED": SEED}
    ep_offset = 0 if phase == 1 else EPOCHS_FT

    set_backbone_frozen(model, frozen)
    train_params = [p for p in model.parameters() if p.requires_grad]
    n_train = sum(p.numel() for p in train_params)
    optimizer = torch.optim.SGD(train_params, lr=LR_INIT, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
    total_steps = n_epochs * len(train_loader)

    def lr_lambda(step):                                     # warmup + cosine, diulang per fase
        if step < WARMUP_STEPS:
            return step / max(1, WARMUP_STEPS)
        progress = (step - WARMUP_STEPS) / max(1, total_steps - WARMUP_STEPS)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = LambdaLR(optimizer, lr_lambda)
    criterion = nn.BCEWithLogitsLoss()
    scaler    = torch.amp.GradScaler("cuda", enabled=USE_AMP)
    start_epoch, phase_best = 0, 0.0

    if RESUME and os.path.exists(last_path):
        ck = torch.load(last_path, map_location=DEVICE, weights_only=False)
        if ck.get("config") != run_config:
            raise RuntimeError(f"❌ Checkpoint dibuat dengan konfigurasi lain:\n   {ck.get('config')}\n"
                               f"   sekarang: {run_config}\n   Hapus {last_path} atau ganti SAVE_DIR.")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        history, best_auc, best_info = ck["history"], ck["best_auc"], ck["best_info"]
        phase_best, start_epoch = ck["phase_best"], ck["epoch"]
        random.setstate(ck["rng"]["python"]); np.random.set_state(ck["rng"]["numpy"])
        torch.set_rng_state(ck["rng"]["torch"].cpu())
        if torch.cuda.is_available() and ck["rng"]["cuda"] is not None:
            torch.cuda.set_rng_state_all([t.cpu() for t in ck["rng"]["cuda"]])
        save_history_csv(history)
        print(f"🔁 Fase {phase}: melanjutkan dari epoch {start_epoch}/{n_epochs}")

    if start_epoch >= n_epochs:
        print(f"✅ Fase {phase} sudah selesai sebelumnya")
        return history, best_auc, best_info

    t_start = time.perf_counter()
    print(f"\n{'='*70}\n  🚀 FASE {phase}: {'ViT DIBEKUKAN' if frozen else 'FULL FINE-TUNE'} — {n_epochs} epoch "
          f"[{time.strftime('%H:%M:%S')}]")
    print(f"  dilatih {n_train:,} parameter | SGD lr={LR_INIT} momentum={MOMENTUM} | "
          f"warmup {WARMUP_STEPS} + cosine | batch={BATCH_SIZE} | {total_steps:,} step")
    print(f"{'='*70}")
    print(f"  {'Ep':>4} | {'TrLoss':>8} | {'VlLoss':>8} | {'Val AUC':>8} | {'Acc':>6} | {'Sens':>6} | "
          f"{'Spec':>6} | {'LR':>9} | {'Time':>6}")
    print(f"  {'-'*86}")

    for epoch in range(start_epoch, n_epochs):
        t0 = time.perf_counter()
        train_gen.manual_seed(SEED + 100 * (phase - 1) + epoch)   # urutan shuffle sama walau di-resume
        model.train()
        tr_loss, n_batch = 0.0, 0
        for step, batch in enumerate(train_loader):
            optimizer.zero_grad()
            with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                logits, lbl = forward_batch(model, batch)
            loss = criterion(logits.float(), lbl)
            if torch.isnan(loss):
                optimizer.zero_grad(); scheduler.step(); continue
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(train_params, max_norm=MAX_GRAD)
            scaler.step(optimizer); scaler.update()
            scheduler.step()
            tr_loss += loss.item(); n_batch += 1
            if (step + 1) % 500 == 0:
                print(f"       step {step+1:>5}/{len(train_loader)} | loss {tr_loss/n_batch:.4f} | "
                      f"{(time.perf_counter()-t0)/60:.1f} mnt", flush=True)

        avg_tr  = tr_loss / max(n_batch, 1)
        val_m   = evaluate(model, val_loader, "val", self_youden=True)
        lr_now  = optimizer.param_groups[0]["lr"]
        ep_time = time.perf_counter() - t0
        g_ep    = ep_offset + epoch + 1
        print(f"  {g_ep:>4} | {avg_tr:>8.4f} | {val_m['loss']:>8.4f} | {val_m['macro_auc']:>8.4f} | "
              f"{val_m['accuracy']:>6.4f} | {val_m['macro_sens']:>6.4f} | {val_m['macro_spec']:>6.4f} | "
              f"{lr_now:>9.2e} | {ep_time:>5.0f}s", flush=True)

        if phase == 1 and val_m["macro_auc"] > phase_best:
            phase_best = val_m["macro_auc"]
            _atomic_save({"epoch": epoch + 1, "val_auc": phase_best, "model_state_dict": model.state_dict()},
                         BEST_P1)
        is_best = val_m["macro_auc"] > best_auc
        if is_best:
            best_auc = val_m["macro_auc"]
            best_info = {"phase": phase, "epoch_in_phase": epoch + 1, "epoch_global": g_ep, "val_auc": best_auc}
            _atomic_save({"model_state_dict": model.state_dict(), "best_info": best_info}, BEST_ALL)
            print(f"  💾 Best -> fase {phase} epoch {epoch+1} (global {g_ep}) AUC={best_auc:.4f}", flush=True)

        row = {"epoch": g_ep, "phase": phase, "epoch_in_phase": epoch + 1,
               "backbone": "frozen" if frozen else "fine-tune", "params_dilatih": n_train,
               "train_loss": round(avg_tr, 6), "val_loss": val_m["loss"],
               "val_macro_auc": val_m["macro_auc"], "val_accuracy": val_m["accuracy"],
               "val_sensitivity": val_m["macro_sens"], "val_specificity": val_m["macro_spec"],
               "val_macro_f1": val_m["macro_f1"], "lr": lr_now,
               "epoch_time_min": round(ep_time / 60, 2), "is_best": is_best}
        row.update({f"val_auc_{c}": val_m["per_class_auc"][c] for c in CLASS_NAMES})
        history.append(row)
        save_history_csv(history)

        _atomic_save({
            "epoch": epoch + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
            "history": history, "best_auc": best_auc, "best_info": best_info, "phase_best": phase_best,
            "config": run_config,
            "rng": {"python": random.getstate(), "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
        }, last_path)

        done = epoch + 1 - start_epoch
        eta = (time.perf_counter() - t_start) / done * (n_epochs - epoch - 1)
        print(f"       checkpoint & CSV tersimpan | sisa fase {phase} ~{eta/3600:.1f} jam", flush=True)

    print(f"\n✅ Fase {phase} selesai - {(time.perf_counter()-t_start)/3600:.2f} jam (sesi ini)")
    return history, best_auc, best_info

print("✅ Fungsi training & evaluasi siap")

# ==============================================================================
# 7. TRAINING: FASE 1 (fine-tune 15 epoch) -> FASE 2 (frozen 30 epoch)
# ==============================================================================
history, best_auc, best_info = [], 0.0, {}

# ---- FASE 1: full fine-tune ----
history, best_auc, best_info = run_phase(model, phase=1, n_epochs=EPOCHS_FT, frozen=False,
                                         history=history, best_auc=best_auc, best_info=best_info)

# ---- FASE 2 mulai dari bobot TERBAIK fase 1 ----
ck1 = torch.load(BEST_P1, map_location=DEVICE, weights_only=False)
model.load_state_dict(ck1["model_state_dict"])
print(f"\n➡️  Fase 2 memakai bobot terbaik fase 1: epoch {ck1['epoch']} (val AUC {ck1['val_auc']:.4f})")
set_backbone_frozen(model, True)
print_param_table(model, "FASE 2 (ViT dibekukan)")
assert not any(p.requires_grad for p in model.vit.parameters()), "❌ ViT belum beku"

history, best_auc, best_info = run_phase(model, phase=2, n_epochs=EPOCHS_FROZEN, frozen=True,
                                         history=history, best_auc=best_auc, best_info=best_info)

hist = history
best_ep = best_info["epoch_global"]
print(f"\n🏁 Model terbaik: fase {best_info['phase']}, epoch {best_info['epoch_in_phase']} di fase itu "
      f"(epoch global {best_ep}), val AUC {best_auc:.4f}")
print(f"   Riwayat per epoch: {HISTORY_CSV}")

# ==============================================================================
# 8. EVALUASI TEST SET & SIMPAN CSV
# ==============================================================================
ckpt = torch.load(BEST_ALL, map_location=DEVICE, weights_only=False)
model.load_state_dict(ckpt["model_state_dict"])
print(f"Evaluasi model terbaik: fase {ckpt['best_info']['phase']}, epoch global {ckpt['best_info']['epoch_global']}")

val_m  = evaluate(model, val_loader, "val")
youden = find_youden_thresholds(val_m["preds_np"], val_m["acts_np"])
test_m = evaluate(model, test_loader, "test", thresholds=youden)

# Prediksi val & test disimpan supaya kurva ROC/PR, uji DeLong, bootstrap, dan threshold
# alternatif bisa dihitung ulang di CPU tanpa melatih ulang model.
PRED_DIR = os.path.join(SAVE_DIR, "preds")
os.makedirs(PRED_DIR, exist_ok=True)
for _split, _m, _d in (("val", val_m, val_df), ("test", test_m, test_df)):
    np.save(os.path.join(PRED_DIR, f"{_split}_preds_{LABEL}.npy"), _m["preds_np"].astype(np.float32))
    np.save(os.path.join(PRED_DIR, f"{_split}_labels.npy"), _m["acts_np"].astype(np.float32))
    _d[["Image Index"]].to_csv(os.path.join(PRED_DIR, f"{_split}_ids.csv"), index=False)
print(f"✅ Prediksi val & test tersimpan di {PRED_DIR}")

# --- CSV per penyakit ---
rows = []
for i, c in enumerate(CLASS_NAMES):
    rows.append({"penyakit": c, "auc": test_m["per_class_auc"][c], "auc_paper": PAPER_PER_CLASS[c],
                 "delta": round(test_m["per_class_auc"][c] - PAPER_PER_CLASS[c], 4),
                 "threshold_youden": round(test_m["thresholds"][i], 6),
                 "accuracy": round(test_m["per_class_acc"][c], 4),
                 "sensitivity": round(test_m["per_class_sens"][c], 4),
                 "specificity": round(test_m["per_class_spec"][c], 4)})
rows.append({"penyakit": "Rata-rata (macro)", "auc": round(test_m["macro_auc"], 4), "auc_paper": PAPER_AUC_MEAN,
             "delta": round(test_m["macro_auc"] - PAPER_AUC_MEAN, 4), "threshold_youden": None,
             "accuracy": round(test_m["accuracy"], 4),
             "sensitivity": round(test_m["macro_sens"], 4), "specificity": round(test_m["macro_spec"], 4)})
per_class_df = pd.DataFrame(rows)
per_class_csv = os.path.join(SAVE_DIR, f"test_results_{LABEL}.csv")
per_class_df.to_csv(per_class_csv, index=False)

# --- CSV ringkasan ---
summary = [
    ("best_epoch", best_ep, None), ("best_phase", best_info["phase"], None),
    ("best_epoch_in_phase", best_info["epoch_in_phase"], None), ("best_val_auc", round(best_auc, 6), None),
    ("best_val_auc_fase1", round(ck1["val_auc"], 6), None), ("best_epoch_fase1", ck1["epoch"], None),
    ("test_macro_auc", round(test_m["macro_auc"], 6), PAPER_AUC_MEAN),
    ("test_accuracy", test_m["accuracy"], PAPER_SUMMARY.get("accuracy")),
    ("test_sensitivity", test_m["macro_sens"], PAPER_SUMMARY.get("macro_sens")),
    ("test_specificity", test_m["macro_spec"], PAPER_SUMMARY.get("macro_spec")),
    ("test_macro_f1", test_m["macro_f1"], None), ("test_loss", test_m["loss"], None),
    ("params_total", N_PARAMS_TOTAL, None), ("params_dilatih_fase1", N_PARAMS_TRAIN_P1, None),
    ("params_dilatih_fase2", N_PARAMS_TRAIN_P2, None),
    ("waktu_fase1_menit", round(sum(r["epoch_time_min"] for r in hist if r["phase"] == 1), 1), None),
    ("waktu_fase2_menit", round(sum(r["epoch_time_min"] for r in hist if r["phase"] == 2), 1), None),
]
summary_df = pd.DataFrame(summary, columns=["metrik", "nilai", "paper"])
_int_rows = ("best_epoch", "best_phase", "best_epoch_in_phase", "best_epoch_fase1", "params_total", "params_dilatih_fase1", "params_dilatih_fase2")
summary_df["nilai"] = pd.Series([int(v) if m in _int_rows else v for m, v, _ in summary], dtype=object)
summary_csv = os.path.join(SAVE_DIR, f"test_summary_{LABEL}.csv")
summary_df.to_csv(summary_csv, index=False)

print(f"\n{'='*75}\n  EVALUASI TEST SET -- {LABEL}\n{'='*75}")
print(per_class_df.to_string(index=False))
print()
print(summary_df.to_string(index=False))

result = {
    "experiment": f"ViT + metadata ({META_MODE}) — fine-tune {EPOCHS_FT} epoch lalu frozen {EPOCHS_FROZEN} epoch — {LABEL}",
    "sesuai_paper": [
        "ViT-B/16 224, patch 16 non-overlap, 12 layer, 12 head",
        "dropout 0.1 di encoder ViT (aktif di fase 1; mati di fase 2 karena backbone frozen & eval)",
        f"metadata {META_MODE} ({META_DIM} dim), encoding hal. 2545, MetaNet Figure 4",
        "tanpa sliding window, APSM, labeling all image blocks",
        "split resmi ChestX-ray14 + partisi past medical history",
        "SGD lr 3e-2, batch 16",
    ],
    "asumsi": [
        f"fase 1: full fine-tune {EPOCHS_FT} epoch; fase 2: ViT dibekukan {EPOCHS_FROZEN} epoch, mulai dari best fase 1",
        "optimizer & warmup+cosine dibuat ulang di awal fase 2 (MetaNet + head melanjutkan bobot fase 1)",
        "model akhir = val AUC tertinggi dari kedua fase",
        "fusion [CLS ; MetaNet] = 2x768 -> classifier 1 Linear 1536->14",
        "view position PA=0 / AP=1",
        "BCEWithLogitsLoss",
        ("augmentasi train: RandomResizedCrop 0.85-1, rotasi 7 derajat, brightness/contrast 0.1"
         if AUGMENT else "tanpa augmentasi (sesuai paper)"),
        f"momentum {MOMENTUM}, warmup {WARMUP_STEPS} + cosine, grad clip {MAX_GRAD} (TransFG)",
        f"val 10% pasien dari train_val, {EPOCHS_FT}+{EPOCHS_FROZEN} epoch, threshold Youden",
    ],
    "environment": {"gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
                    "torch": torch.__version__, "transformers": transformers.__version__},
    "best_epoch": best_ep, "best_val_auc": best_auc,
    "test_results": {k: v for k, v in test_m.items() if k not in ["preds_np", "acts_np"]},
    "history": hist,
}
with open(os.path.join(SAVE_DIR, f"results_{LABEL}.json"), "w") as f:
    json.dump(result, f, indent=2, default=float)

print(f"\n✅ Tersimpan di {SAVE_DIR}:")
print(f"   - history_{LABEL}.csv       (per epoch)")
print(f"   - test_results_{LABEL}.csv  (per penyakit vs paper)")
print(f"   - test_summary_{LABEL}.csv  (ringkasan)")
print(f"   - results_{LABEL}.json, best_{LABEL}.pth, best_phase1_{LABEL}.pth, last_phase1/2_{LABEL}.pth")


# ==============================================================================
# 9. SIMPAN FITUR NUMPY dari ViT TERBAIK FASE 1 (untuk BOHB, tanpa training ulang ViT)
#    ViT dibekukan & mode eval (tanpa dropout) -> fitur CLS 768-dim tiap gambar.
#    Disimpan per split: X (N,768) fitur CLS, M (N,18) metadata lengkap
#    [umur, gender, posisi, riwayat 15-dim], Y (N,14) label, ids (nama gambar).
# ==============================================================================
FEAT_DIR = os.path.join(SAVE_DIR, "features")
os.makedirs(FEAT_DIR, exist_ok=True)

def _meta18(df_):
    base = df_[["age_norm", "gender_norm", "pos_norm"]].values.astype(np.float32)
    hist = np.array(df_["history_vec"].tolist(), dtype=np.float32)
    return np.concatenate([base, hist], axis=1)

if all(os.path.exists(os.path.join(FEAT_DIR, f"X_{s}.npy")) for s in ("train", "val", "test")):
    print(f"\n✅ Fitur numpy sudah ada di {FEAT_DIR}, dilewati")
else:
    ck1 = torch.load(BEST_P1, map_location=DEVICE, weights_only=False)
    model.load_state_dict(ck1["model_state_dict"])
    set_backbone_frozen(model, True)
    model.eval()
    print(f"\n🧊 Ekstraksi fitur dari ViT terbaik fase 1 (epoch {ck1['epoch']}, val AUC {ck1['val_auc']:.4f})")
    for split, d in (("train", train_df), ("val", val_df), ("test", test_df)):
        loader = DataLoader(NIHDataset(d, TF), batch_size=BATCH_SIZE * 4, shuffle=False,
                            num_workers=NUM_WORKERS, pin_memory=torch.cuda.is_available())
        feats = []
        t0 = time.perf_counter()
        with torch.no_grad():
            for img, _, _ in loader:
                with torch.autocast(device_type=DEVICE.type, enabled=USE_AMP):
                    cls = model.vit(pixel_values=img.to(DEVICE), return_dict=True).last_hidden_state[:, 0]
                feats.append(cls.float().cpu().numpy())
        X = np.concatenate(feats).astype(np.float32)
        Y = np.vstack(d["labels"].values).astype(np.float32)
        M = _meta18(d)
        assert len(X) == len(Y) == len(M) == len(d)
        np.save(os.path.join(FEAT_DIR, f"X_{split}.npy"), X)
        np.save(os.path.join(FEAT_DIR, f"M_{split}.npy"), M)
        np.save(os.path.join(FEAT_DIR, f"Y_{split}.npy"), Y)
        d[["Image Index"]].to_csv(os.path.join(FEAT_DIR, f"ids_{split}.csv"), index=False)
        print(f"   {split:<5}: X {X.shape}  M {M.shape}  Y {Y.shape}  ({time.perf_counter()-t0:.0f}s)")
    with open(os.path.join(FEAT_DIR, "info.json"), "w") as f:
        json.dump({"source_checkpoint": BEST_P1, "phase1_best_epoch": int(ck1["epoch"]),
                   "phase1_best_val_auc": float(ck1["val_auc"]), "meta_mode_training": META_MODE,
                   "M_columns": ["age_norm", "gender_norm", "pos_norm"] + [f"hist_{i}" for i in range(15)],
                   "class_names": CLASS_NAMES}, f, indent=2)
    print(f"✅ Fitur numpy tersimpan di {FEAT_DIR}")
