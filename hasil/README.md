# Hasil eksperimen

Isi folder ini dengan menjalankan `bash ambil_hasil.sh <folder ekstrak FINAL_skripsi>` dari folder utama.

Yang seharusnya ada:

- `rekap_semua.txt`, `rekap_semua_eksperimen.xlsx`: rekap semua angka (Tabel 4.7 sampai 4.11)
- `checkpoints/vit_meta{3,18}_ft*_frozen*/`: `history_*.csv`, `test_results_*.csv`, `test_summary_*.csv`, `results_*.json`, `features/info.json`
- `checkpoints/bohb_mlp_meta{3,18}_*/`: `bohb_runs_*.csv`, `bohb_vs_default_*.csv`, `bohb_top10_*.csv`, `best_config_*.json`, serta history/test_results/test_summary untuk head default dan BOHB
- `bohb_mlp_meta18.log`, `bohb_mlp_meta3.log`, `bohb_start_time.txt`

Bobot model (`.pth`), fitur (`.npy`), dan dataset tidak disertakan karena ukurannya besar.
