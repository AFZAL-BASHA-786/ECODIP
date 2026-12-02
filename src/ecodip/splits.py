"""Stage 1 - Spatial-block cross-validation.

Patches are grouped into block_km x block_km map blocks. Whole blocks are held out, so test
patches are never neighbours of training patches. StratifiedGroupKFold keeps the class mix of
each fold close to the overall mix. Every patch is tested exactly once across the folds.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def block_ids(lon, lat, block_km):
    lat0 = np.deg2rad(np.mean(lat))
    x = np.asarray(lon) * 111.320 * np.cos(lat0)
    y = np.asarray(lat) * 110.574
    bx = np.floor((x - x.min()) / block_km).astype(int)
    by = np.floor((y - y.min()) / block_km).astype(int)
    return bx * 1000 + by


def make_folds(df, cfg):
    s = cfg["split"]
    groups = block_ids(df["lon"].values, df["lat"].values, s["block_km"])
    y = df["y"].values
    out = df[["patch_id"]].copy()
    out["block"] = groups
    out["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=s["n_folds"], shuffle=True, random_state=s["seed"])
    for f, (_, te) in enumerate(sgkf.split(np.zeros(len(y)), y, groups)):
        out.loc[out.index[te], "fold"] = f
    return out


def fold_indices(folds_df, y, fold, cfg):
    """Return (train_idx, val_idx, test_idx) for one fold; val = blocks carved out of train."""
    s = cfg["split"]
    test = np.where(folds_df["fold"].values == fold)[0]
    rest = np.where(folds_df["fold"].values != fold)[0]
    n_inner = max(2, int(round(1.0 / s["val_fraction"])))
    inner = StratifiedGroupKFold(n_splits=n_inner, shuffle=True, random_state=s["seed"] + fold)
    tr_i, va_i = next(inner.split(np.zeros(len(rest)), y[rest], folds_df["block"].values[rest]))
    return rest[tr_i], rest[va_i], test


def describe_folds(folds_df, labels):
    t = pd.crosstab(folds_df["fold"], labels)
    t["n"] = t.sum(1)
    t["blocks"] = folds_df.groupby("fold")["block"].nunique()
    return t
