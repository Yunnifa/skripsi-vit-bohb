#!/bin/bash
# Salin file hasil yang kecil (CSV, JSON, log, rekap) dari arsip FINAL_skripsi ke folder hasil/.
# File besar (.pth, .npy, .pkl, gambar) tidak ikut.
# Pakai: bash ambil_hasil.sh /path/ke/folder_hasil_ekstrak_FINAL_skripsi
set -e
SRC=${1:?"isi path folder hasil ekstrak FINAL_skripsi"}
DST="$(cd "$(dirname "$0")" && pwd)/hasil"
mkdir -p "$DST"
cd "$SRC"
find . -type f \( -name "*.csv" -o -name "*.json" -o -name "*.log" -o -name "*.txt" -o -name "*.xlsx" \) \
  ! -path "*/features/ids_*" -print0 |
while IFS= read -r -d '' f; do
  mkdir -p "$DST/$(dirname "$f")"; cp "$f" "$DST/$f"; echo "  + $f"
done
echo "Selesai. Ukuran folder hasil: $(du -sh "$DST" | cut -f1)"
