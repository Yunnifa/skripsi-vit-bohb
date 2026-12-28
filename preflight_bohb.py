#!/usr/bin/env python3
# ==============================================================================
# preflight_bohb.py: uji bohb_head_mlp_v2.py di GPU Pod sebelum run besar (+- 3-5 menit)
#
# Yang dilakukan:
#   1. Membuat fitur acak berukuran sama dengan fitur asli (di folder sementara).
#   2. Menjalankan bohb_head_mlp_v2.py ASLI dengan budget kecil. Jadi import library,
#      self-test KDE, jalur GPU, penulisan CSV, dan evaluasi test ikut teruji.
#   3. Mengukur waktu per step: satu proses, lalu dua proses bersamaan.
#   4. Menghitung durasi dan biaya run sungguhan, lalu membandingkannya dengan budget.
#
# Tidak menyentuh /workspace/checkpoints. Fitur acak hanya untuk mengukur waktu.
#
# Jalankan:
#   python3 preflight_bohb.py --gpu_per_jam 0.27 --disk_gb 150
# ==============================================================================
import argparse, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--script", default="bohb_head_mlp_v2.py")
ap.add_argument("--gpu_per_jam", type=float, required=True, help="harga GPU per jam di dashboard, dolar")
ap.add_argument("--disk_gb", type=float, default=150)
ap.add_argument("--budget", type=float, default=30.0)
ap.add_argument("--sudah_terpakai", type=float, default=0.0, help="saldo yang sudah terpakai, dolar")
ap.add_argument("--iters", type=int, default=50)
ap.add_argument("--max_budget", type=int, default=27)
ap.add_argument("--batch_choices", default="8,16,32,64")
ap.add_argument("--jam_vit", type=float, default=4.4, help="sisa jam training ViT (0 kalau fitur sudah ada)")
ap.add_argument("--jam_setup", type=float, default=0.0, help="sisa jam download + resize data (0 kalau sudah)")
ap.add_argument("--n_train", type=int, default=74333)
ap.add_argument("--n_val", type=int, default=8160)
ap.add_argument("--n_test", type=int, default=24940)
ap.add_argument("--n_eval", type=int, default=4, help="jumlah konfigurasi per pengukuran")
args = ap.parse_args()

if not os.path.exists(args.script):
    sys.exit(f"❌ {args.script} tidak ditemukan. Jalankan dari folder yang berisi script itu.")

tmp = tempfile.mkdtemp(prefix="preflight_")
feat = os.path.join(tmp, "features")
os.makedirs(feat)
rng = np.random.default_rng(0)
for split, n in (("train", args.n_train), ("val", args.n_val), ("test", args.n_test)):
    y = (rng.random((n, 14)) < 0.1).astype(np.float32)
    x = rng.normal(size=(n, 768)).astype(np.float32) + 0.2 * y[:, :1]
    np.save(f"{feat}/X_{split}.npy", x)
    np.save(f"{feat}/M_{split}.npy", rng.random((n, 18)).astype(np.float32))
    np.save(f"{feat}/Y_{split}.npy", y)
json.dump({"source_checkpoint": "preflight", "phase1_best_val_auc": 0.5}, open(f"{feat}/info.json", "w"))


def start(name, meta="meta18", seed=42):
    """Budget 1 epoch dan batch 16: tiap konfigurasi tepat satu epoch."""
    out = os.path.join(tmp, name)
    log = open(os.path.join(tmp, name + ".log"), "w")
    cmd = [sys.executable, args.script, meta, "--feat_dir", feat, "--out_dir", out, "--seed", str(seed),
           "--iters", str(args.n_eval), "--min_budget", "1", "--max_budget", "1", "--batch_choices", "16"]
    return subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT), out, log.name


def ms_per_step(out):
    """Pakai kolom epoch_time_min pada history final (presisi lebih tinggi daripada time_min)."""
    steps = args.n_train // 16
    rows = []
    for f in os.listdir(out):
        if f.startswith("history_") and f.endswith(".csv"):
            rows.append(pd.read_csv(os.path.join(out, f))["epoch_time_min"].mean())
    runs = pd.read_csv([os.path.join(out, f) for f in os.listdir(out) if f.startswith("bohb_runs_")][0])
    vals = rows + runs["time_min"].tolist()
    return float(np.median(vals)) * 60 / steps * 1000, runs


def wait(jobs):
    for p, out, log in jobs:
        if p.wait() != 0:
            print(open(log).read()[-3000:])
            sys.exit(f"❌ {args.script} gagal. Perbaiki error di atas sebelum run besar.")


print("1/2 Mengukur satu proses ...", flush=True)
t0 = time.time()
job = start("satu")
wait([job])
ms1, runs = ms_per_step(job[1])
head = open(job[2]).read()
print("\n".join(l for l in head.splitlines() if "device" in l or "Self-test" in l))
print(f"    {ms1:.2f} ms/step ({time.time()-t0:.0f} detik)")
if "device cuda" not in head:
    print("⚠️  Script berjalan di CPU, bukan GPU. Cek nvidia-smi sebelum lanjut.")

print("2/2 Mengukur dua proses bersamaan ...", flush=True)
t0 = time.time()
jobs = [start("dua_a", "meta18", 42), start("dua_b", "meta3", 43)]
wait(jobs)
ms2 = max(ms_per_step(jobs[0][1])[0], ms_per_step(jobs[1][1])[0])
print(f"    {ms2:.2f} ms/step per proses ({time.time()-t0:.0f} detik)")
paralel_lebih_hemat = ms2 < 2 * ms1 * 0.9

# ------------------------------------------------------------------------------
# Jadwal BOHB, sama dengan rumus di bohb_head_mlp_v2.py
# ------------------------------------------------------------------------------
eta, bmin, bmax = 3, 3, args.max_budget
S = int(-np.log(bmin / bmax) / np.log(eta) + 1e-9) + 1
B = [int(round(b)) for b in bmax * np.power(eta, -np.linspace(S - 1, 0, S))]
epochs = n_ev = 0
for it in range(args.iters):
    s = S - 1 - (it % S)
    n0 = int(np.floor(S / (s + 1)) * eta ** s)
    ns = [max(int(n0 * eta ** (-i)), 1) for i in range(s + 1)]
    epochs += sum(n * b for n, b in zip(ns, B[-s - 1:]))
    n_ev += sum(ns)
batches = [int(b) for b in args.batch_choices.split(",")]
avg_steps = np.mean([args.n_train // b for b in batches])
worst_steps = args.n_train // min(batches)
final_steps = bmax * (args.n_train // 16 + avg_steps)      # retrain default + retrain terbaik
steps = epochs * avg_steps + final_steps
steps_worst = epochs * worst_steps + bmax * (args.n_train // 16 + worst_steps)

per_jam = args.gpu_per_jam + args.disk_gb * 0.10 / (30 * 24)        # disk +- $0,10/GB/bulan
sisa = args.budget - args.sudah_terpakai
print(f"\nJadwal: {args.iters} iterasi, budget {B}, {n_ev} evaluasi, {epochs:,} epoch per metadata")
print(f"Tarif : ${per_jam:.3f}/jam (GPU + disk {args.disk_gb:.0f} GB), sisa budget ${sisa:.2f}\n")
print(f"{'Cara jalan':<34}{'BOHB (jam)':>12}{'Total (jam)':>13}{'Total ($)':>11}")
for nama, jam_b in (("Berurutan, batch merata", 2 * steps * ms1 / 3.6e6),
                    ("Dua proses, batch merata", steps * ms2 / 3.6e6),
                    ("Dua proses, semua batch terkecil", steps_worst * ms2 / 3.6e6)):
    total = jam_b + args.jam_vit + args.jam_setup
    print(f"{nama:<34}{jam_b:>12.1f}{total:>13.1f}{total * per_jam:>11.2f}")
batas = (sisa / per_jam - args.jam_vit - args.jam_setup) * 3.6e6 / (min(ms2, 2 * ms1) * steps / args.iters)
print(f"\nBatas budget: sekitar {int(batas)} iterasi per metadata dengan cara jalan yang lebih hemat.")
print("Dua proses bersamaan " + ("LEBIH HEMAT, jalankan meta18 dan meta3 paralel."
                                 if paralel_lebih_hemat else "tidak menghemat, jalankan berurutan."))
shutil.rmtree(tmp, ignore_errors=True)
print("✅ Preflight selesai. Folder sementara sudah dihapus.")
