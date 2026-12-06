# Multi-Label Disease Classification pada Citra X-Ray Thorax Menggunakan ViT dengan Optimasi Hyperparameter BOHB

Dataset: NIH ChestX-ray14 (split resmi `train_val_list.txt` / `test_list.txt`, validasi 10% pasien dari train_val, seed 42).

## Instalasi

```
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Semua script memakai path `/workspace/...` dan dijalankan dari folder yang sama.

## Urutan menjalankan

| Tahap | File | Keterangan |
|---|---|---|
| 1. Data | `setup_all.sh` | Download, extract, resize 224x224, buat `data_with_history.pkl` |
| 1b. (opsional) | `siapkan_fitur.sh` | Kalau fitur ViT sudah ada, lewati tahap 2 |
| 2. Fine-tune ViT + ekstraksi fitur | `vit_meta{3,18}_ft{3,10,15}_frozen*.py` | Fase 1 fine-tune, fase 2 backbone dibekukan, lalu fitur CLS disimpan ke NumPy |
| 3. BOHB | `run_bohb_pilih.sh` -> `bohb_head_mlp_v2.py` | Contoh: `bash run_bohb_pilih.sh ft15_frozen30 ft15_frozen30 30 30` |
| 4. Rekap | `rekap_semua.py` | Menghasilkan `rekap_semua.txt` dan `rekap_semua_eksperimen.xlsx` |

Alat bantu: `cek_bohb.sh` (progres BOHB), `preflight_bohb.py` (estimasi waktu/biaya), `buat_excel.py`, `run_bohb.sh` (versi awal skrip BOHB).

## Hasil

Lihat folder `hasil/`.
