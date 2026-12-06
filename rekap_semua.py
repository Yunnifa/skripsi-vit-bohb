import glob, os, re
import pandas as pd
pd.set_option("display.width", 250)

ROOTS = ["/workspace/checkpoints", "/workspace/arsip_it30_b27"]
def num(s):
    return pd.to_numeric(s, errors="coerce")

vit = []
for root in ROOTS:
    for f in sorted(glob.glob(f"{root}/**/vit_meta*_ft*_frozen*/test_summary_*.csv", recursive=True)):
        s = num(pd.read_csv(f).set_index("metrik")["nilai"])
        d = os.path.basename(os.path.dirname(f))
        m = re.match(r"vit_(meta\d+)_ft(\d+)_frozen(\d+)", d)
        if not m: continue
        vit.append({"metadata": m.group(1), "model": f"ViT ft{m.group(2)}+frozen{m.group(3)}",
                    "ft": int(m.group(2)), "frozen": int(m.group(3)),
                    "epoch_puncak_fase1": s.get("best_epoch_fase1"), "val_auc_fase1": s.get("best_val_auc_fase1"),
                    "val_macro_auc": s.get("best_val_auc"), "test_macro_auc": s.get("test_macro_auc"),
                    "accuracy": s.get("test_accuracy"), "sensitivity": s.get("test_sensitivity"),
                    "specificity": s.get("test_specificity"), "macro_f1": s.get("test_macro_f1"),
                    "waktu_menit": (s.get("waktu_fase1_menit", 0) or 0) + (s.get("waktu_fase2_menit", 0) or 0)})
vit = pd.DataFrame(vit).drop_duplicates(["metadata", "model"]).sort_values(["metadata", "ft"])

bo = []
for root in ROOTS:
    for f in sorted(glob.glob(f"{root}/**/bohb_vs_default_*.csv", recursive=True)):
        r = pd.read_csv(f)
        meta = re.search(r"(meta\d+)", f).group(1)
        src = re.search(r"bohb_mlp_meta\d+_(ft\d+[^/]*)", f)
        src = src.group(1) if src else "?"
        run = "arsip" if "arsip" in f else "terbaru"
        for _, x in r.iterrows():
            cfg = (f"{x['optimizer']} lr={x['lr']:.1e} bs={int(x['batch_size'])} HL={int(x['num_hidden_layers'])}"
                   f" dim={int(x['hidden_dim'])} {x['activation']} LN={x['use_layernorm']} do={x['dropout']:.2f}")
            bo.append({"metadata": meta, "model": f"Head {x['nama']} (fitur {src}, {run})", "konfigurasi": cfg,
                       "val_macro_auc": x["val_macro_auc"], "test_macro_auc": x["test_macro_auc"],
                       "accuracy": x["test_accuracy"], "sensitivity": x["test_sensitivity"],
                       "specificity": x["test_specificity"], "macro_f1": x["test_macro_f1"]})
bo = pd.DataFrame(bo)

cols = ["model", "val_macro_auc", "test_macro_auc", "accuracy", "sensitivity", "specificity", "macro_f1"]
fmt = lambda df: df.round(4).to_string(index=False)

for meta in ["meta3", "meta18"]:
    print(f"\n{'='*100}\n  {meta.upper()}\n{'='*100}")
    v = vit[vit.metadata == meta]
    b = bo[bo.metadata == meta] if len(bo) else bo
    if len(v):
        print("\n[1] ViT fine-tune + frozen")
        print(fmt(v[["model", "epoch_puncak_fase1", "val_auc_fase1"] + cols[1:] + ["waktu_menit"]]))
    if len(b):
        print("\n[2] MetaNet + head di atas fitur ViT: default vs BOHB")
        print(fmt(b[cols]))
        for _, x in b[b.model.str.contains("bohb")].iterrows():
            print(f"    {x['model']}: {x['konfigurasi']}")
    allm = pd.concat([v[cols], b[cols]] if len(b) else [v[cols]], ignore_index=True)
    if len(allm):
        bv = allm.loc[allm.val_macro_auc.idxmax()]
        print(f"\n[3] Model terbaik menurut VAL macro AUC (dasar pemilihan): {bv['model']}"
              f"  -> val {bv['val_macro_auc']:.4f}, test {bv['test_macro_auc']:.4f}")
        for _, bb in b[b.model.str.contains("bohb")].iterrows():
            src = re.search(r"fitur (\S+?),", bb["model"]).group(1)
            dflt = b[(b.model.str.contains("default")) & (b.model.str.contains(f"fitur {src},"))]
            vsrc = v[v.model.str.startswith("ViT " + src.split("_")[0] + "+")]
            bestv = v.loc[v.val_macro_auc.idxmax()] if len(v) else None
            print(f"\n[4] Apakah BOHB meningkatkan nilai? ({bb['model']})")
            if len(dflt):
                d = dflt.iloc[0]
                print(f"    vs head default (fitur sama) : test {d['test_macro_auc']:.4f} -> {bb['test_macro_auc']:.4f}"
                      f"  ({bb['test_macro_auc']-d['test_macro_auc']:+.4f}) | val {bb['val_macro_auc']-d['val_macro_auc']:+.4f}")
            if len(vsrc):
                s = vsrc.iloc[0]
                print(f"    vs ViT sumber fiturnya       : test {s['test_macro_auc']:.4f} -> {bb['test_macro_auc']:.4f}"
                      f"  ({bb['test_macro_auc']-s['test_macro_auc']:+.4f})")
            if bestv is not None:
                print(f"    vs ViT terbaik (val)         : {bestv['model']} test {bestv['test_macro_auc']:.4f} -> "
                      f"{bb['test_macro_auc']:.4f}  ({bb['test_macro_auc']-bestv['test_macro_auc']:+.4f})")
            print(f"    vs paper Huang ViT (0.814)   : {bb['test_macro_auc']-0.814:+.4f}")

out = "/workspace/rekap_semua_eksperimen.xlsx"
with pd.ExcelWriter(out, engine="openpyxl") as xw:
    vit.round(4).to_excel(xw, sheet_name="ViT ft+frozen", index=False)
    if len(bo): bo.round(4).to_excel(xw, sheet_name="BOHB vs default", index=False)
print(f"\n✅ Tersimpan: {out}")
