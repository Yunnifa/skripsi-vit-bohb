#!/bin/bash
# cek_bohb.sh — progres BOHB, val AUC terbaik sejauh ini, perkiraan selesai & biaya
# Jalankan di jendela tmux lain: bash /workspace/cek_bohb.sh 0.5   (angka = tarif $/jam)
cd /workspace
RATE=${1:-0.5}
START=$(cat bohb_start_time.txt 2>/dev/null || echo $(date +%s))
NOW=$(date +%s); EL=$(( (NOW-START) ))
python3 - "$EL" "$RATE" << 'PYEOF'
import re, sys, glob, os, time
el, rate = float(sys.argv[1]), float(sys.argv[2])
print(f"Berjalan: {el/3600:.1f} jam  (biaya BOHB sejauh ini ~${el/3600*rate:.2f})")
etas = []
for m in ["meta18", "meta3"]:
    f = f"bohb_mlp_{m}.log"
    if not os.path.exists(f): print(f"{m}: log belum ada"); continue
    s = open(f, errors="ignore").read()
    its = re.findall(r"=== Iterasi (\d+)/(\d+)", s)
    aucs = [float(x) for x in re.findall(r"^\s*it\s+\d+\s+cfg.*?val AUC (0\.\d+)", s, re.M)]
    n_eval = len(aucs); kde = len(re.findall(r"^\s*it\s+\d+\s+cfg.*\| KDE \|", s, re.M))
    done = "BOHB selesai" in s or "Tersimpan di" in s
    cur, tot = (int(its[-1][0]), int(its[-1][1])) if its else (0, 0)
    best = max(aucs) if aucs else float("nan")
    line = f"{m:<7}: iterasi {cur}/{tot} | {n_eval} evaluasi ({kde} dari KDE) | val AUC terbaik {best:.4f}"
    if done: line += " | SELESAI"
    elif cur > 1:
        eta = el / (cur - 1) * (tot - cur + 1); etas.append(eta)
        line += f" | sisa ~{eta/3600:.1f} jam"
    print(line)
if etas and len(etas) == 2:
    e = max(etas)
    print(f"\nPerkiraan selesai: {time.strftime('%a %d %b %H:%M', time.gmtime(time.time()+e+8*3600))} WITA "
          f"| biaya BOHB total ~${(el+e)/3600*rate:.2f}")
    print("(perkiraan baru cukup akurat setelah iterasi ~10)")
PYEOF
ls -lh --time-style=+%H:%M backup_bohb.tar.gz 2>/dev/null | awk '{print "Backup terakhir: "$6" ("$5")"}'
