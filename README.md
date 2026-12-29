# Multi-Label Disease Classification pada Citra X-Ray Thorax Menggunakan ViT dengan Optimasi Hyperparameter BOHB

Dataset: NIH ChestX-ray14 (split resmi `train_val_list.txt` / `test_list.txt`, validasi 10% pasien dari train_val, seed 42).

## Instalasi

```
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
pip install -r requirements.txt
```

Semua skrip memakai path `/workspace/...` dan dijalankan dari folder yang sama.

## Urutan menjalankan

| Tahap | File | Keterangan |
|---|---|---|
| 1. Data | `setup_all.sh` | Unduh, ekstrak, resize 224x224, buat `data_with_history.pkl` |
| 1b. (opsional) | `siapkan_fitur.sh` | Kalau fitur ViT sudah ada, lewati tahap 2 |
| 2. Fine-tune ViT + ekstraksi fitur | `vit_meta{3,18}_ft{3,10,15}_frozen*.py` | Fase 1 fine-tune, fase 2 backbone dibekukan, lalu fitur CLS disimpan ke NumPy |
| 3. BOHB | `run_bohb_pilih.sh` -> `bohb_head_mlp_v2.py` | Contoh: `bash run_bohb_pilih.sh ft15_frozen30 ft15_frozen30 30 30` |
| 4. Rekap | `rekap_semua.py` | Menghasilkan `rekap_semua.txt` dan `rekap_semua_eksperimen.xlsx` |
| 5. Analisis | `analisis_hasil.py` | Kurva ROC/PR, kurva training semua metrik, uji DeLong, bootstrap CI 95%, tabel waktu |

Alat bantu: `cek_bohb.sh` (progres BOHB), `preflight_bohb.py` (estimasi waktu/biaya), `buat_excel.py`, `run_bohb.sh` (versi awal skrip BOHB).

## Menjalankan ulang 4 eksperimen sekaligus

| Kode | Eksperimen |
|---|---|
| E1 | ViT fine-tune 15 + frozen 30 epoch, tanpa augmentasi |
| E2 | MetaNet + head default di atas fitur E1 |
| E3 | MetaNet + head hasil BOHB di atas fitur E1 |
| E4 | ViT dengan augmentasi (`AUGMENT=1`) -> fitur -> MetaNet + head hasil BOHB |
| E3/E4 + refit | head BOHB dilatih ulang di train+val, threshold dari out-of-fold 5-fold per pasien |

```
bash setup_all.sh                 # data (sekali saja)
bash jalankan_ulang.sh            # ViT x2 -> BOHB x2 (paralel) -> 5 seed + refit -> analisis -> paket hasil
```

`bash jalankan_ulang.sh config_lama` melewati pencarian BOHB untuk E3 dan memakai konfigurasi di `config_lama/`.
BOHB juga mencari jadwal LR head (`--tune_schedule`): `warmup_frac` 0–0,2 dan `min_lr_ratio` 0–0,1.
Threshold selalu dipilih dari validasi (refit: out-of-fold), model terbaik = val macro AUC tertinggi di E1–E4.

## Kesesuaian dengan skripsi

| Bagian skripsi | Implementasi |
|---|---|
| Ruang pencarian 10 hyperparameter (Tabel 4.7) | `bohb_head_mlp_v2.py --tune_schedule`: 5 hyperparameter MLP head, 3 pelatihan (optimizer, learning rate, batch size), dan 2 jadwal learning rate (`warmup_frac`, `min_lr_ratio`) |
| BOHB 50 iterasi, budget 3/9/27 epoch, eta 3 (Tabel 4.8) | `bohb_head_mlp_v2.py` |
| Uji DeLong dengan koreksi Holm (4.2.4) | `analisis_hasil.py` |
| Bootstrap berpasangan per pasien 2.000 kali, CI 95% (4.2.4) | `analisis_hasil.py` |
| Pelatihan ulang 5 seed, 42 sampai 46 (Tabel 4.16) | `bohb_head_mlp_v2.py --final_seeds` |
| Hasil lengkap | folder `hasil/`, daftar isinya di `hasil/README.md` |

Tanpa `--tune_schedule`, porsi warmup tetap 0,05 dan rasio learning rate akhir tetap 0, sehingga hanya 8 hyperparameter yang dicari. Pengujian utama skripsi dijalankan melalui `jalankan_ulang.sh`, sedangkan `run_bohb.sh` dan `run_bohb_pilih.sh` adalah versi awal dengan 8 hyperparameter.

## Hasil

Lihat folder `hasil/`.
