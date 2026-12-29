# Multi-Label Disease Classification pada Citra X-Ray Thorax Menggunakan ViT dengan Optimasi Hyperparameter BOHB

Dataset: NIH ChestX-ray14 (split resmi `train_val_list.txt` / `test_list.txt`, validasi 10% pasien dari train_val, seed 42).

## Ringkasan hasil

Penelitian ini mengklasifikasikan 14 penyakit thorax secara multi-label. ViT-B/16 di-*fine-tune* bersama metadata pasien, fiturnya dibekukan, lalu struktur dan *hyperparameter* pelatihan MLP head dicari menggunakan BOHB. Hasil di bawah adalah Eksperimen 1 sampai 3 yang dilaporkan di skripsi, diuji pada 24.953 citra data testing resmi NIH.

| Eksperimen | Val AUC | Test AUC | Accuracy | Sensitivity | Specificity | Macro F1 |
|---|---|---|---|---|---|---|
| E1: ViT utuh | 0,8270 | 0,7796 | 0,6065 | **0,8064** | 0,5822 | 0,2088 |
| E2: head default | 0,8261 | 0,7760 | 0,6136 | 0,7990 | 0,5913 | 0,2098 |
| E3: head BOHB | **0,8319** | **0,7824** | **0,6203** | 0,7967 | **0,5993** | **0,2170** |

*Threshold* setiap penyakit ditentukan dengan Youden's J pada data validasi. Cetak tebal menunjukkan nilai tertinggi pada setiap kolom.

- **E3 terhadap E2:** macro AUC naik 0,0065 (CI 95% 0,0026 sampai 0,0104), signifikan.
- **E3 terhadap E1:** macro AUC naik 0,0028 (CI 95% −0,0001 sampai 0,0058), tidak signifikan.
- **Dibandingkan penelitian terdahulu:** macro AUC E3 masih di bawah ViT pada Huang dkk. (2024), yaitu 0,814.

![Metrik ketiga eksperimen dengan CI 95%](hasil/gambar/gambar_4_06.png)

### AUC setiap penyakit

| Penyakit | E1 | E2 | E3 | Selisih E3 − E2 |
|---|---|---|---|---|
| Atelectasis | 0,7491 | 0,7455 | **0,7520** | +0,0066* |
| Cardiomegaly | **0,8661** | 0,8642 | 0,8641 | −0,0001 |
| Effusion | 0,8077 | 0,8039 | **0,8094** | +0,0055* |
| Infiltration | **0,6953** | 0,6753 | 0,6867 | +0,0114* |
| Mass | **0,8001** | 0,7869 | 0,7999 | +0,0130* |
| Nodule | 0,7225 | 0,7192 | **0,7290** | +0,0099* |
| Pneumonia | 0,6841 | 0,6836 | **0,6924** | +0,0088 |
| Pneumothorax | **0,8357** | 0,8241 | 0,8310 | +0,0069* |
| Consolidation | **0,7272** | 0,7183 | 0,7182 | −0,0001 |
| Edema | **0,8353** | 0,8306 | 0,8301 | −0,0005 |
| Emphysema | 0,8361 | **0,8392** | 0,8374 | −0,0018 |
| Fibrosis | 0,7832 | 0,7854 | **0,7937** | +0,0084 |
| Pleural Thickening | 0,7380 | 0,7385 | **0,7478** | +0,0094* |
| Hernia | 0,8337 | 0,8488 | **0,8620** | +0,0132 |

Tanda * menunjukkan perbedaan signifikan berdasarkan uji DeLong dengan koreksi Holm (p < 0,05).

![AUC setiap penyakit pada ketiga eksperimen](hasil/gambar/gambar_4_08.png)

### Pencarian BOHB

BOHB mengevaluasi 252 konfigurasi (337 evaluasi) dalam 11,72 jam pada satu GPU RTX 3090. Konfigurasi terbaiknya:

| Hyperparameter | Head default (E2) | Head BOHB (E3) |
|---|---|---|
| Jumlah hidden layer | 0 | 2 |
| Hidden dimension | – | 2.831 |
| Fungsi aktivasi | – | LeakyReLU (negative slope 0,1) |
| Layer normalization | – | Ya |
| Dropout | 0 | 0,29 |
| Optimizer | SGD momentum | RMSprop |
| Learning rate | 3 × 10⁻² | 2,14 × 10⁻⁵ |
| Batch size | 16 | 64 |
| Porsi warmup | 0,05 | 0,082 |
| Rasio learning rate akhir | 0 | 0,088 |

![Proses pencarian BOHB](hasil/gambar/gambar_4_03.png)

<details>
<summary><b>Gambar lainnya</b>: kurva training, ROC, precision-recall, dan pengaruh hyperparameter</summary>

**Kurva training ViT (E1)**

![Kurva training ViT (E1)](hasil/gambar/gambar_4_01.png)

**Kurva training head default (E2) dan head BOHB (E3)**

![Kurva training head default (E2) dan head BOHB (E3)](hasil/gambar/gambar_4_02.png)

**Pengaruh hyperparameter terhadap macro AUC validasi**

![Pengaruh hyperparameter terhadap macro AUC validasi](hasil/gambar/gambar_4_04.png)

**Pengaruh jadwal learning rate**

![Pengaruh jadwal learning rate](hasil/gambar/gambar_4_05.png)

**Kurva ROC macro**

![Kurva ROC macro](hasil/gambar/gambar_4_07.png)

**Kurva ROC setiap penyakit**

![Kurva ROC setiap penyakit](hasil/gambar/gambar_4_12.png)

**Sensitivity dan specificity setiap penyakit**

![Sensitivity dan specificity setiap penyakit](hasil/gambar/gambar_4_13.png)

**Accuracy dan F1-score setiap penyakit**

![Accuracy dan F1-score setiap penyakit](hasil/gambar/gambar_4_14.png)

**Kurva precision-recall setiap penyakit**

![Kurva precision-recall setiap penyakit](hasil/gambar/gambar_4_15.png)

</details>

Tabel lengkap dalam format CSV ada di [`hasil/`](hasil/README.md).

## Keterbatasan dan ide perbaikan

Masukan dan perbaikan sangat diterima melalui *Issues* atau *Pull Request*. Beberapa hal yang masih bisa dikembangkan:

- **Kualitas fitur ViT.** Selisih dengan Huang dkk. (2024) sudah muncul pada E1, sehingga tahap *fine-tune* backbone paling berpotensi menaikkan AUC.
- **Rentang learning rate.** Nilai terbaik BOHB dekat dengan batas bawah pencarian (1 × 10⁻⁵), sehingga rentangnya bisa diperluas.
- **Penyakit yang jarang.** F1-score untuk Hernia dan Pneumonia masih rendah karena jumlah citranya sedikit.
- **Pembanding BOHB.** Belum dibandingkan dengan random search atau Hyperband pada budget yang sama.
- **Jumlah seed.** Lima seed baru diterapkan pada pelatihan head, sedangkan backbone ViT dilatih satu kali.

Gunakan data validasi untuk memilih model, dan data testing hanya untuk evaluasi akhir, supaya hasilnya tetap bisa dibandingkan.

> Kode dan model ini dibuat untuk penelitian dan pembelajaran, bukan untuk diagnosis klinis.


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

## Lisensi

Kode di repositori ini memakai [lisensi MIT](LICENSE). Dataset NIH ChestX-ray14 dan bobot awal ViT tidak termasuk, dan mengikuti ketentuan penyedianya masing-masing.

## Penggunaan AI

Kode di repositori ini ditulis dengan bantuan Claude (Anthropic), sebagian dikembangkan dari kode dosen pembimbing. Perancangan penelitian, pelaksanaan eksperimen, dan tanggung jawab atas hasilnya ada pada penulis.
