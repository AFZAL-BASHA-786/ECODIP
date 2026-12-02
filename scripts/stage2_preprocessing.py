"""STAGE 2 - PREPROCESSING (classical DIP)
Runs the DIP pipeline for the base setting and for every ablation variant, and verifies the
DIP steps (ENL / SSI for the Lee filter, Dice for morphology).

Usage:  python scripts/stage2_preprocessing.py --config configs/kanha.yaml
Outputs (outputs/<name>/stage2_preprocessing/):
    variant_<name>.pkl      per-patch RGB pair, change stack, reference mask, feature vector
    features_<name>.csv     handcrafted DIP feature table
    dip_quality.csv/json    ENL, SSI, Dice
    examples/*.png          visual panels of every DIP step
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

from ecodip import dip
from ecodip.common import load_config, log, save_json, stage_dir
from ecodip.features import VARIANTS, global_stats, process_patch


def panel(pid, p, r, cfg, stats, path):
    """One figure showing each DIP step for a patch."""
    d = cfg["dip"]
    vv0 = dip.db_to_linear(p["s1_T0"][0]) if p["s1_T0"] is not None else None
    raw0 = dip.scale_reflectance(p["rgb_T0"], d["vmax"])
    raw1 = dip.scale_reflectance(p["rgb_T1"], d["vmax"])
    names = r["change_names"]
    ims = [(raw0, "RGB T0 (scaled)", None), (raw1, "RGB T1 (scaled)", None),
           (r["rgb_T0"], "T0 after CLAHE", None), (r["rgb_T1"], "T1 after CLAHE", None)]
    if vv0 is not None:
        lk = stats["looks"].get(cfg["s1"]["bands"][0], 4.4)
        ims += [(10 * np.log10(vv0), "VV T0 raw (dB)", "gray"),
                (10 * np.log10(dip.lee_filter(vv0, d["lee"]["window"], lk)), "VV T0 Lee (dB)", "gray")]
    for i, n in enumerate(names):
        ims.append((r["change_stack"][i], f"d{n.upper()} (smoothed)", "RdBu"))
    ims.append((r["ref_mask"], "Otsu + morphology mask", "gray"))
    fig, axs = plt.subplots(2, (len(ims) + 1) // 2, figsize=(2.6 * ((len(ims) + 1) // 2), 5.4))
    for ax in axs.ravel():
        ax.axis("off")
    for ax, (im, t, cm) in zip(axs.ravel(), ims):
        if cm == "RdBu":
            v = np.percentile(np.abs(im), 98) + 1e-6
            ax.imshow(im, cmap=cm, vmin=-v, vmax=v)
        else:
            ax.imshow(im, cmap=cm)
        ax.set_title(t, fontsize=8)
    fig.suptitle(pid, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    s1dir = stage_dir(cfg, "stage1_input")
    out = stage_dir(cfg, "stage2_preprocessing")
    with open(s1dir / "inputs.pkl", "rb") as f:
        store = pickle.load(f)
    labels = pd.read_csv(s1dir / "labels.csv")
    pids = labels["patch_id"].tolist()

    stats = global_stats([store[p] for p in pids], cfg)
    save_json(stats, out / "global_stats.json")
    log(f"[1] dataset constants (images only, no labels): {stats}")

    quality = []
    for vname, flags in VARIANTS.items():
        res, feats = {}, []
        for pid in pids:
            r = process_patch(store[pid], cfg, stats, flags)
            feats.append({"patch_id": pid, **r.pop("feat")})
            q = r.pop("quality")
            if vname == "base":
                quality.append({"patch_id": pid, **q})
            res[pid] = r
        fdf = pd.DataFrame(feats)
        fdf.to_csv(out / f"features_{vname}.csv", index=False)
        with open(out / f"variant_{vname}.pkl", "wb") as f:
            pickle.dump({"patches": res, "features": fdf, "change_names": res[pids[0]]["change_names"],
                         "flags": flags}, f)
        log(f"[2] variant '{vname}' {flags}: {len(fdf)} patches, {fdf.shape[1] - 1} handcrafted features")

    qdf = pd.DataFrame(quality)
    qdf.to_csv(out / "dip_quality.csv", index=False)
    summ = {c: {"mean": float(qdf[c].mean()), "median": float(qdf[c].median())}
            for c in qdf.columns if c != "patch_id"}
    save_json(summ, out / "dip_quality.json")
    log("[3] DIP verification (base variant):")
    for c, v in summ.items():
        log(f"      {c:>22s}: mean {v['mean']:.3f}  median {v['median']:.3f}")

    ex = out / "examples"
    ex.mkdir(exist_ok=True)
    with open(out / "variant_base.pkl", "rb") as f:
        base = pickle.load(f)
    for cls in cfg["labels"]["classes"]:
        sub = labels[labels.label == cls]
        if len(sub):
            pid = sub.iloc[np.argmax(np.abs(sub.d_ndvi.values - labels.d_ndvi.median()))].patch_id \
                if cls != "stable" else sub.iloc[len(sub) // 2].patch_id
            panel(pid, store[pid], base["patches"][pid], cfg, stats, ex / f"{cls}_{pid}.png")
    log(f"[4] example panels in {ex}")
    log("Stage 2 done.")


if __name__ == "__main__":
    main()
