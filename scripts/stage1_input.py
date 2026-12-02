"""STAGE 1 - INPUT
Load raw Sentinel-2 / Sentinel-1 / NASADEM patches, build the labels, check them against
Hansen / Dynamic World (Option B) and create spatial-block folds.

Labels: automatic dNDVI proxy labels (Option A, default) or reference labels read from
patches.csv (Option C, labels.source = reference in the config).

Usage:  python scripts/stage1_input.py --config configs/kanha.yaml [--skip-hansen]
Outputs (outputs/<name>/stage1_input/):
    inputs.pkl          model-side arrays only (RGB bands, S1, DEM) - no NIR, no label bands
    labels.csv          patch_id, lon, lat, NDVI T0/T1, dNDVI, label, y
    folds.csv           spatial block id and test fold of every patch
    label_check_*.csv/json, figures
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ecodip.common import load_config, log, save_json, stage_dir
from ecodip.features import model_rgb
from ecodip.io import list_patches, load_patch
from ecodip.labels import compare_proxy_reference, label_table, patch_index_change, reference_label_table
from ecodip import label_check
from ecodip.splits import describe_folds, make_folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    ap.add_argument("--skip-hansen", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = stage_dir(cfg, "stage1_input")
    classes = cfg["labels"]["classes"]

    # ---------------------------------------------------------------- 1. inventory + quality filter
    inv = list_patches(cfg)
    inv["area"] = inv["height"] * inv["width"]
    med_area = inv.loc[inv["missing"] == "", "area"].median()
    inv["keep"] = (inv["missing"] == "") & (inv["area"] >= cfg["patch"]["min_area_fraction"] * med_area)
    inv.to_csv(out / "inventory.csv", index=False)
    log(f"[1] patches listed: {len(inv)}, kept: {int(inv.keep.sum())} "
        f"(dropped {int((~inv.keep).sum())}: missing files or < {cfg['patch']['min_area_fraction']:.0%} of median area)")
    inv = inv[inv.keep].reset_index(drop=True)

    # ---------------------------------------------------------------- 2. load, label index, model arrays
    rows, store = [], {}
    for i, pid in enumerate(inv["patch_id"]):
        p = load_patch(cfg, pid)
        n0, n1, d, nv = patch_index_change(cfg, p)
        left, bottom, right, top = p["bounds"]
        rows.append({"patch_id": pid, "ndvi_T0": n0, "ndvi_T1": n1, "d_ndvi": d, "n_valid_px": nv,
                     "left": left, "bottom": bottom, "right": right, "top": top})
        store[pid] = {"rgb_T0": model_rgb(p["s2_T0"], cfg), "rgb_T1": model_rgb(p["s2_T1"], cfg),
                      "s1_T0": p["s1_T0"], "s1_T1": p["s1_T1"], "dem": p["dem"], "valid": p["valid"]}
        if (i + 1) % 50 == 0:
            log(f"    loaded {i + 1}/{len(inv)}")
    idx = pd.DataFrame(rows)
    extra = [c for c in ("ref_label", "stratum", "loss_frac", "gain_frac", "forest_frac_T0") if c in inv.columns]
    df = inv[["patch_id", "lon", "lat", "height", "width"] + extra].merge(idx, on="patch_id")
    with open(out / "inputs.pkl", "wb") as f:
        pickle.dump(store, f)

    # ---------------------------------------------------------------- 3. labels (frozen here)
    reference = cfg["labels"].get("source", "ndvi_mad") == "reference"
    proxy, info = label_table(df, cfg)                       # Option A: dNDVI rule
    info["source"] = "ndvi_mad"
    if reference:                                            # Option C: labels from patches.csv
        lab, _ = reference_label_table(df, cfg)
        lab["proxy_label"] = proxy["label"].values
        info["source"] = "reference"
        info["proxy_counts"] = proxy["label"].value_counts().reindex(classes).fillna(0).astype(int).to_dict()
        cm, summ = compare_proxy_reference(lab["label"].values, proxy["label"].values, classes)
        cm.to_csv(out / "proxy_vs_reference_confusion.csv")
        save_json(summ, out / "proxy_vs_reference.json")
        lab.groupby("label")[["ndvi_T0", "ndvi_T1", "d_ndvi"]].mean().reindex(classes).to_csv(
            out / "ndvi_by_reference_class.csv")
    else:
        lab = proxy
    lab.to_csv(out / "labels.csv", index=False)
    info["counts"] = lab["label"].value_counts().reindex(classes).fillna(0).astype(int).to_dict()
    save_json(info, out / "label_rule.json")
    if reference:
        log(f"[2] reference labels from patches.csv -> {info['counts']}")
        log(f"    dNDVI proxy rule vs reference labels: {summ}")
    else:
        log(f"[2] labels (k={info['k']}): median dNDVI {info['median']:+.4f}, MAD {info['mad']:.4f}, "
            f"thresholds [{info['lower']:+.4f}, {info['upper']:+.4f}] -> {info['counts']}")
    sens = {}
    for k in cfg["labels"]["sensitivity_k"]:
        lk, ik = label_table(df, cfg, k)
        lk.to_csv(out / f"labels_k{k}.csv", index=False)
        sens[str(k)] = {"counts": lk["label"].value_counts().reindex(classes).to_dict(),
                        "pct_same_as_main": float(100 * (lk["label"] == lab["label"]).mean())}
    save_json(sens, out / "label_sensitivity.json")

    fig, ax = plt.subplots(figsize=(6, 3.5))
    if reference:
        bins = np.linspace(lab["d_ndvi"].min(), lab["d_ndvi"].max(), 41)
        for c, col in zip(classes, ("#b04030", "#8a8a8a", "#3d8a4a")):
            ax.hist(lab.loc[lab.label == c, "d_ndvi"], bins=bins, color=col, alpha=0.6, label=c)
        ax.legend(title="reference label", fontsize=8)
    else:
        ax.hist(lab["d_ndvi"], bins=40, color="#7a9a6a")
    for t in (info["lower"], info["upper"]):
        ax.axvline(t, color="k", ls="--", lw=1)
    ax.axvline(info["median"], color="#b04030", lw=1)
    ax.set_xlabel("patch-mean dNDVI (T1 - T0)")
    ax.set_ylabel("patches")
    ax.set_title(f"dNDVI rule thresholds: median +/- {info['k']} x MAD")
    fig.tight_layout()
    fig.savefig(out / "dndvi_histogram.png", dpi=150)
    plt.close(fig)

    # ---------------------------------------------------------------- 4. spatial-block folds
    folds = make_folds(lab, cfg)
    folds.to_csv(out / "folds.csv", index=False)
    desc = describe_folds(folds, lab["label"])
    desc.to_csv(out / "folds_summary.csv")
    log(f"[3] {cfg['split']['n_folds']}-fold spatial-block CV, {folds['block'].nunique()} blocks of "
        f"{cfg['split']['block_km']} km:\n{desc.to_string()}")

    # ---------------------------------------------------------------- 5. Option B label check
    if not a.skip_hansen:
        log("[4] Option B: reading Hansen Global Forest Change windows ...")
        h = label_check.fetch_hansen(lab[["patch_id", "left", "bottom", "right", "top"]], cfg)
        m = lab.merge(h, on="patch_id")
        m.to_csv(out / "label_check_hansen.csv", index=False)
        per, summ = label_check.summarise_hansen(m, classes)
        per.to_csv(out / "label_check_hansen_by_class.csv")
        save_json(summ, out / "label_check_hansen.json")
        log(per.round(3).to_string())
        log(str(summ))
    dw = out / "dynamic_world.csv"
    if dw.exists():
        d = lab.merge(pd.read_csv(dw), on="patch_id")
        cm, summ, dd = label_check.summarise_dynamic_world(d, cfg)
        cm.to_csv(out / "label_check_dynamic_world_confusion.csv")
        save_json(summ, out / "label_check_dynamic_world.json")
        dd.to_csv(out / "label_check_dynamic_world.csv", index=False)
        log(f"[4] Dynamic World check: {summ}")
    else:
        log("[4] Dynamic World check skipped: run scripts/gee_dynamic_world.py (needs Earth Engine) "
            f"to create {dw}")
    log("Stage 1 done.")


if __name__ == "__main__":
    main()
