"""Stage 1 - labels.

Option A (labels.source = ndvi_mad, the default): automatic proxy labels from the patch-mean
change in NDVI.

label = growth  if (dNDVI - median) >  k * MAD
        decline if (dNDVI - median) < -k * MAD
        stable  otherwise
MAD is the scaled median absolute deviation (x1.4826), so k is in robust standard deviations.
Thresholds are derived from each dataset, which makes the rule portable to other areas.

Option C (labels.source = reference): the label is read from the ref_label column of patches.csv
(e.g. MapBiomas forest transitions written by scripts/gee_build_dataset.py). The dNDVI rule is
then still computed, but only to measure how well the proxy rule agrees with the reference.
"""
import numpy as np
import pandas as pd

from .io import band_index


def ndvi(s2, cfg):
    red = s2[band_index(cfg, "s2", cfg["s2"]["label_bands"]["red"])]
    nir = s2[band_index(cfg, "s2", cfg["s2"]["label_bands"]["nir"])]
    return (nir - red) / np.maximum(nir + red, 1e-6)


def patch_index_change(cfg, patch):
    v = patch["valid"]
    n0 = ndvi(patch["s2_T0"], cfg)[v].mean()
    n1 = ndvi(patch["s2_T1"], cfg)[v].mean()
    return float(n0), float(n1), float(n1 - n0), int(v.sum())


def assign_labels(delta, k, classes):
    """delta: array of patch-mean dNDVI. Returns (labels as str array, info dict)."""
    delta = np.asarray(delta, float)
    med = np.median(delta)
    z = delta - med
    mad = 1.4826 * np.median(np.abs(z))
    lab = np.full(delta.shape, classes[1], dtype=object)       # stable
    lab[z > k * mad] = classes[2]                                # growth
    lab[z < -k * mad] = classes[0]                               # decline
    info = {"median": med, "mad": mad, "k": k,
            "lower": med - k * mad, "upper": med + k * mad}
    return lab, info


def label_table(df, cfg, k=None):
    k = cfg["labels"]["k_mad"] if k is None else k
    lab, info = assign_labels(df["d_ndvi"].values, k, cfg["labels"]["classes"])
    out = df.copy()
    out["label"] = lab
    out["y"] = pd.Categorical(lab, categories=cfg["labels"]["classes"]).codes
    return out, info


def reference_label_table(df, cfg):
    """Option C: labels come from the ref_label column of patches.csv."""
    classes = cfg["labels"]["classes"]
    if "ref_label" not in df.columns:
        raise SystemExit("labels.source is 'reference' but patches.csv has no ref_label column")
    bad = sorted(set(df["ref_label"]) - set(classes))
    if bad:
        raise SystemExit(f"ref_label values {bad} are not in labels.classes {classes}")
    out = df.copy()
    out["label"] = out["ref_label"].astype(str)
    out["y"] = pd.Categorical(out["label"], categories=classes).codes
    return out, {"source": "reference"}


def compare_proxy_reference(reference, proxy, classes):
    """How well does the dNDVI proxy rule (Option A) reproduce reference labels (Option C)?"""
    from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score
    cm = pd.DataFrame(confusion_matrix(reference, proxy, labels=classes),
                      index=[f"reference_{c}" for c in classes], columns=[f"proxy_{c}" for c in classes])
    reference, proxy = np.asarray(reference), np.asarray(proxy)
    summ = {"n_patches": int(len(reference)),
            "agreement_pct": float(100 * (reference == proxy).mean()),
            "cohen_kappa": float(cohen_kappa_score(reference, proxy)),
            "macro_f1_of_proxy_rule": float(f1_score(reference, proxy, labels=classes, average="macro",
                                                     zero_division=0)),
            "opposite_direction": int(((reference == classes[0]) & (proxy == classes[2]) |
                                       (reference == classes[2]) & (proxy == classes[0])).sum())}
    for c, f in zip(classes, f1_score(reference, proxy, labels=classes, average=None, zero_division=0)):
        summ[f"f1_{c}"] = float(f)
    return cm, summ
