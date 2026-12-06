import glob, os
import pandas as pd

ROOT = "/workspace/checkpoints"
OUT_ALL = "/workspace/hasil_lengkap.xlsx"

def find_one(folder, prefix):
    files = glob.glob(os.path.join(folder, f"{prefix}_*.csv"))
    return files[0] if files else None

def autowidth(ws):
    for col in ws.columns:
        width = max(len(str(c.value)) if c.value is not None else 0 for c in col)
        ws.column_dimensions[col[0].column_letter].width = min(max(width + 2, 8), 24)

def write_block(xw, sheet, hist, summ, res):
    hist.to_excel(xw, sheet_name=sheet, index=False, startrow=0)
    start = len(hist) + 2
    summ.to_excel(xw, sheet_name=sheet, index=False, startrow=start, startcol=0)
    res.to_excel(xw, sheet_name=sheet, index=False, startrow=start, startcol=4)
    ws = xw.sheets[sheet]; ws.freeze_panes = "B2"; autowidth(ws)

experiments, comp_rows = [], []
for folder in sorted(glob.glob(os.path.join(ROOT, "*/"))):
    f_hist, f_summ, f_res = (find_one(folder, p) for p in ("history", "test_summary", "test_results"))
    if not (f_hist and f_summ and f_res):
        print(f"skip {folder} (belum selesai / format lain)"); continue
    label = os.path.basename(f_summ)[len("test_summary_"):-4]
    hist, summ, res = pd.read_csv(f_hist), pd.read_csv(f_summ), pd.read_csv(f_res)
    experiments.append((label, folder, hist, summ, res))
    s = pd.to_numeric(summ.set_index("metrik")["nilai"], errors="coerce")
    if "params_dilatih" in s:
        params = str(int(s["params_dilatih"]))
    elif "params_dilatih_fase1" in s:
        params = f"{int(s['params_dilatih_fase1'])} -> {int(s['params_dilatih_fase2'])}"
    else:
        params = ""
    row = {"eksperimen": label, "params_dilatih": params}
    for k in ("best_epoch", "best_phase"):
        if k in s and pd.notna(s[k]): row[k] = int(s[k])
    for k_out, k_in in [("val_macro_auc", "best_val_auc"), ("test_macro_auc", "test_macro_auc"),
                        ("test_accuracy", "test_accuracy"), ("test_sensitivity", "test_sensitivity"),
                        ("test_specificity", "test_specificity"), ("test_macro_f1", "test_macro_f1")]:
        if k_in in s and pd.notna(s[k_in]): row[k_out] = round(float(s[k_in]), 4)
    row.update({f"auc_{r.penyakit}": r.auc for r in res.itertuples() if r.penyakit != "Rata-rata (macro)"})
    comp_rows.append(row)

if not experiments:
    raise SystemExit("Belum ada eksperimen yang selesai")

for label, folder, hist, summ, res in experiments:
    out = os.path.join(folder, f"hasil_{label}.xlsx")
    with pd.ExcelWriter(out, engine="openpyxl") as xw:
        write_block(xw, label[:31], hist, summ, res)
    print(f"OK {out}")

comp = pd.DataFrame(comp_rows)
with pd.ExcelWriter(OUT_ALL, engine="openpyxl") as xw:
    comp.to_excel(xw, sheet_name="perbandingan", index=False)
    ws = xw.sheets["perbandingan"]; ws.freeze_panes = "B2"; autowidth(ws)
    for label, folder, hist, summ, res in experiments:
        write_block(xw, label[:31], hist, summ, res)
comp.to_csv("/workspace/perbandingan.csv", index=False)
print(f"OK {OUT_ALL}\n")
print(comp[[c for c in comp.columns if not c.startswith("auc_")]].to_string(index=False))
