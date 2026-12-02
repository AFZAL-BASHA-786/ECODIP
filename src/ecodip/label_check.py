"""Stage 1 - Option B: check the automatic dNDVI labels against independent products.

1. Hansen Global Forest Change (UMD/GLAD): tree-cover loss year, 30 m, global.
   Read directly from the public bucket with HTTP range requests (no account needed).
   Checks the Decline class only; Hansen has no yearly gain layer.
2. Dynamic World (Google/WRI): 10 m tree probability. Needs Google Earth Engine; produced by
   scripts/gee_dynamic_world.py into <out_root>/stage1_input/dynamic_world.csv. Checks all classes.

None of this is used for training. It measures how far the proxy labels match other evidence.
"""
import math
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import cohen_kappa_score, confusion_matrix

from .labels import assign_labels


def hansen_tile(lon, lat):
    top = int(math.ceil(lat / 10.0) * 10)
    left = int(math.floor(lon / 10.0) * 10)
    ns = f"{abs(top):02d}{'N' if top >= 0 else 'S'}"
    ew = f"{abs(left):03d}{'E' if left >= 0 else 'W'}"
    return f"{ns}_{ew}"


def fetch_hansen(df_bounds, cfg):
    """df_bounds: patch_id, left, bottom, right, top (EPSG:4326). Returns per-patch Hansen stats."""
    h = cfg["label_check"]["hansen"]
    years = set(h["loss_years"])
    rows = []
    df_bounds = df_bounds.copy()
    df_bounds["tile"] = [hansen_tile((l + r) / 2, (b + t) / 2) for l, b, r, t in
                         df_bounds[["left", "bottom", "right", "top"]].values]
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"):
        for tile, grp in df_bounds.groupby("tile"):
            base = f"/vsicurl/{h['url']}/Hansen_{h['version']}"
            with rasterio.open(f"{base}_lossyear_{tile}.tif") as ly, \
                    rasterio.open(f"{base}_treecover2000_{tile}.tif") as tc:
                for _, r in grp.iterrows():
                    win = from_bounds(r.left, r.bottom, r.right, r.top, ly.transform)
                    loss = ly.read(1, window=win, boundless=True, fill_value=0)
                    cover = tc.read(1, window=win, boundless=True, fill_value=0)
                    n = loss.size
                    lf = float(np.isin(loss, list(years)).sum()) / max(n, 1)
                    rows.append({"patch_id": r.patch_id, "hansen_tile": tile,
                                 "hansen_loss_frac": lf, "hansen_any_loss": lf > 0,
                                 "treecover2000_mean": float(cover.mean()),
                                 "forest_frac_30": float((cover >= 30).mean())})
    return pd.DataFrame(rows)


def summarise_hansen(df, classes):
    """df has label, d_ndvi, hansen_loss_frac."""
    per = df.groupby("label").agg(n=("patch_id", "size"),
                                  mean_loss_pct=("hansen_loss_frac", lambda x: 100 * x.mean()),
                                  pct_patches_with_loss=("hansen_any_loss", lambda x: 100 * x.mean()),
                                  mean_treecover2000=("treecover2000_mean", "mean")).reindex(classes)
    groups = [df.loc[df.label == c, "hansen_loss_frac"].values for c in classes]
    groups = [g for g in groups if len(g) > 1]
    try:
        kw = kruskal(*groups)
        kw_p = float(kw.pvalue)
    except ValueError:  # all values identical (e.g. no loss anywhere)
        kw_p = float("nan")
    rho, rho_p = spearmanr(df["d_ndvi"], df["hansen_loss_frac"])
    lossy = df[df["hansen_loss_frac"] >= 0.01]
    summary = {
        "n_patches": int(len(df)),
        "n_patches_with_any_loss": int(df["hansen_any_loss"].sum()),
        "n_patches_loss_ge_1pct": int(len(lossy)),
        "pct_of_loss_ge_1pct_patches_labelled_decline":
            float(100 * (lossy["label"] == classes[0]).mean()) if len(lossy) else float("nan"),
        "kruskal_p_loss_by_class": kw_p,
        "spearman_dndvi_vs_loss": float(rho), "spearman_p": float(rho_p),
    }
    return per, summary


def summarise_dynamic_world(df, cfg):
    """df has label, d_ndvi, dw_tree_T0, dw_tree_T1. DW labels use the same MAD rule."""
    classes = cfg["labels"]["classes"]
    d = df.dropna(subset=["dw_tree_T0", "dw_tree_T1"]).copy()
    d["d_dw_tree"] = d["dw_tree_T1"] - d["dw_tree_T0"]
    d["dw_label"], _ = assign_labels(d["d_dw_tree"].values, cfg["labels"]["k_mad"], classes)
    cm = pd.DataFrame(confusion_matrix(d["label"], d["dw_label"], labels=classes),
                      index=[f"ndvi_{c}" for c in classes], columns=[f"dw_{c}" for c in classes])
    rho, p = spearmanr(d["d_ndvi"], d["d_dw_tree"])
    summary = {"n_patches": int(len(d)),
               "agreement_pct": float(100 * (d["label"] == d["dw_label"]).mean()),
               "cohen_kappa": float(cohen_kappa_score(d["label"], d["dw_label"])),
               "opposite_direction": int(((d.label == classes[0]) & (d.dw_label == classes[2]) |
                                          (d.label == classes[2]) & (d.dw_label == classes[0])).sum()),
               "spearman_dndvi_vs_dtree": float(rho), "spearman_p": float(p)}
    return cm, summary, d
