"""Stage 5 - Metrics, significance tests and Grad-CAM alignment."""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support)


def metrics(y, pred, classes):
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=[0, 1, 2], zero_division=0)
    out = {"macro_f1": f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0),
           "kappa": cohen_kappa_score(y, pred), "accuracy": accuracy_score(y, pred)}
    for i, c in enumerate(classes):
        out[f"precision_{c}"], out[f"recall_{c}"], out[f"f1_{c}"] = p[i], r[i], f[i]
    return out


def load_run(pred_dir, run):
    files = sorted(Path(pred_dir).glob(f"{run}_seed*.csv"))
    files = [f for f in files if not f.stem.endswith("_history")]
    return [pd.read_csv(f) for f in files]


def summarise_run(dfs, classes):
    """Mean/std of metrics over seeds + majority-vote (seed-ensemble) prediction."""
    per_seed = pd.DataFrame([metrics(d["y"], d["pred"], classes) for d in dfs])
    probs = np.mean([d[["p_decline", "p_stable", "p_growth"]].values for d in dfs], axis=0)
    ens = probs.argmax(1)
    return per_seed, ens


def mcnemar_exact(y, pred_a, pred_b):
    """Exact McNemar test on correct/incorrect disagreements of two classifiers."""
    a, b = pred_a == y, pred_b == y
    n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
    n = n01 + n10
    p = 1.0 if n == 0 else binomtest(n01, n, 0.5).pvalue
    return {"a_right_b_wrong": n01, "a_wrong_b_right": n10, "p_value": float(p)}


def confusion(y, pred, classes):
    return pd.DataFrame(confusion_matrix(y, pred, labels=[0, 1, 2]),
                        index=[f"true_{c}" for c in classes], columns=[f"pred_{c}" for c in classes])


def gradcam_alignment(cams, masks, seed=0):
    """Pointing game and equal-area IoU between Grad-CAM and the Otsu/morphology change mask.
    Only patches whose mask is non-empty are scored. Chance level = mean mask area fraction."""
    rng = np.random.default_rng(seed)
    rows = []
    for pid, cam in cams.items():
        m = masks.get(pid)
        if m is None or m.sum() == 0 or m.shape != cam.shape:
            continue
        hit = bool(m.flat[int(np.argmax(cam))])
        k = int(m.sum())
        top = np.zeros(cam.size, bool)
        top[np.argsort(cam.ravel())[::-1][:k]] = True
        top = top.reshape(cam.shape)
        iou = float((top & m).sum() / (top | m).sum())
        rnd = np.zeros(cam.size, bool)
        rnd[rng.choice(cam.size, k, replace=False)] = True
        rnd = rnd.reshape(cam.shape)
        rows.append({"patch_id": pid, "pointing_hit": hit, "iou": iou,
                     "iou_random": float((rnd & m).sum() / (rnd | m).sum()),
                     "mask_area_frac": float(m.mean())})
    return pd.DataFrame(rows)
