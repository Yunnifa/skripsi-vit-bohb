# Hasil eksperimen

Folder ini memuat hasil Eksperimen 1 (ViT), Eksperimen 2 (head default), dan Eksperimen 3 (head BOHB), yaitu eksperimen yang dilaporkan di skripsi.

| Isi | Dipakai di skripsi |
|---|---|
| `analisis/tabel_utama_youden.csv` | Tabel 4.13 |
| `analisis/tabel_utama_f1max.csv` | Tabel 4.14 |
| `analisis/tabel_selisih_bootstrap.csv` (2.000 kali, per pasien) | Tabel 4.15 |
| `analisis/tabel_multi_seed.csv`, `bohb_mlp_meta18_ft15/final_seeds_*.csv` (seed 42 sampai 46) | Tabel 4.16, Tabel L.7 |
| `analisis/tabel_delong_per_penyakit.csv` (DeLong, koreksi Holm) | Tabel 4.17, Tabel L.2, Tabel L.3 |
| `analisis/tabel_per_penyakit.csv` | Tabel L.4 sampai Tabel L.6 |
| `analisis/tabel_waktu.csv` | Tabel 4.18 |
| `analisis/tabel_bohb_semua_evaluasi_E3.csv` (337 evaluasi) | Tabel 4.12, Tabel L.1 |
| `bohb_mlp_meta18_ft15/best_config_*.json` | Tabel 4.7, Tabel 4.11 |
| `bohb_mlp_meta18_ft15/bohb_mlp_meta18.log` | Log lengkap pencarian BOHB |
| `vit_meta18_ft15_frozen30/history_*.csv`, `bohb_mlp_meta18_ft15/history_*.csv` | Tabel L.8 sampai Tabel L.10 |
| `gambar/` | Kurva ROC dan proses pencarian BOHB |

Bobot model (`.pth`), fitur dan prediksi (`.npy`), serta dataset tidak disertakan karena ukurannya besar.
