"""STAGE 6 - EXTRA ANALYSES
Cheap analyses that need no deep-model training (about a minute on a laptop):
  1. Which DIP feature family carries the signal: an SVM is trained on one family only, and on
     all families except one (same folds as every other run).
  2. Random-forest feature importance, summed per family.
  3. NDVI baseline (reference-label datasets only): an SVM that sees NDVI, to show what the
     hidden NIR band would add.
  4. Late fusion of the random forest and the full EcoDIP-Net (needs Stage 3 predictions).
  5. Bootstrap 95% confidence intervals of macro-F1 for every finished run.
  6. Accuracy per sampling stratum (datasets whose patches.csv has a stratum column).
  7. Training-free DIP rules: a visible-colour index per patch, thresholded with the same
     median +/- k x MAD rule as the labels. No classifier, nothing tuned.

Usage:  python scripts/stage6_extras.py --config configs/kanha.yaml
Output: outputs/<name>/stage6_extras/  (csv, png, extras.md - included in the Stage 5 report)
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
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from ecodip import dip
from ecodip.common import load_config, load_json, log, stage_dir
from ecodip.labels import assign_labels
from ecodip.evaluate import load_run, mcnemar_exact, metrics, summarise_run
from ecodip.dip_extra import EXTENDED_FAMILIES
from ecodip.experiments import EXTENDED_RUNS, FULL, STAGE3_RUNS, STAGE4_RUNS
from ecodip.splits import fold_indices
from ecodip.train import build_arrays, run_classical

FAMILIES = {
    "GLCM texture": lambda c: c.startswith("glcm_"),
    "optical change masks (Otsu + morphology)": lambda c: c.startswith("morph_lum"),
    "luminance change statistics": lambda c: c.startswith("lum_"),
    "radar (SAR statistics + SAR masks)": lambda c: c.startswith(("sar_", "morph_vv", "morph_vh")),
    "terrain (DEM)": lambda c: c.startswith("dem_"),
}


def md_table(df, floatfmt=3):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        vals = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                vals.append("" if np.isnan(v) else f"{v:.{floatfmt}f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join([str(idx).replace("*", "\\*")] + vals) + " |")
    return "\n".join(lines)


def visible_index_changes(p, cfg):
    """Change (T1 - T0) of four visible-light indices for one patch, signed so that a positive
    value means 'greener / more vegetation' under the stated assumption."""
    v = p["valid"] if p["valid"].any() else np.ones(p["valid"].shape, bool)
    mean = [p[k][v].mean(0) for k in ("rgb_T0", "rgb_T1")]              # patch-mean R, G, B reflectance
    lab = [dip.scale_reflectance(p[k], cfg["dip"]["vmax"]) for k in ("rgb_T0", "rgb_T1")]
    lab = [__import__("cv2").cvtColor(x.astype(np.float32) / 255.0, __import__("cv2").COLOR_RGB2LAB)[v].mean(0)
           for x in lab]                                                  # patch-mean L*, a*, b*

    def exg(m):                      # excess green on chromatic coordinates
        r, g, b = m / max(m.sum(), 1e-6)
        return 2 * g - r - b

    def vari(m):                     # visible atmospherically resistant index
        r, g, b = m
        return (g - r) / max(g + r - b, 1e-6)

    return {"CIELAB a* (greener = lower a*)": -(lab[1][1] - lab[0][1]),
            "excess green, ExG = 2g - r - b": exg(mean[1]) - exg(mean[0]),
            "VARI = (G - R) / (G + R - B)": vari(mean[1]) - vari(mean[0]),
            "lightness L* (denser canopy = darker)": -(lab[1][0] - lab[0][0])}


def svm_cv(X, y, folds, cfg):
    proba, _ = run_classical("svm", cfg, {"H": X}, y, folds, 0)
    return proba.argmax(1)


def bootstrap_ci(y, pred, classes, n=2000, seed=0):
    """Percentile interval of macro-F1 over bootstrap resamples of the patches (fast numpy version)."""
    rng = np.random.default_rng(seed)
    k = len(classes)
    code = k * np.asarray(y) + np.asarray(pred)
    vals = np.empty(n)
    for b in range(n):
        cm = np.bincount(code[rng.integers(0, len(code), len(code))], minlength=k * k).reshape(k, k)
        tp = np.diag(cm).astype(float)
        denom = cm.sum(0) + cm.sum(1)                      # 2TP + FP + FN
        vals[b] = np.mean(np.where(denom > 0, 2 * tp / np.maximum(denom, 1), 0.0))
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    classes = cfg["labels"]["classes"]
    s1 = Path(cfg["out_root"]) / "stage1_input"
    out = stage_dir(cfg, "stage6_extras")
    labels = pd.read_csv(s1 / "labels.csv")
    folds = pd.read_csv(s1 / "folds.csv")
    reference = load_json(s1 / "label_rule.json").get("source", "ndvi_mad") == "reference"
    pids = labels["patch_id"].tolist()
    y = labels["y"].values.astype(int)
    has_ext = (Path(cfg["out_root"]) / "stage2_preprocessing" / "features_extended.csv").exists()
    data = build_arrays(cfg, "base", pids, {"extended": True} if has_ext else {})
    H, names = np.nan_to_num(data["H"]), data["feat_names"]
    tests = dict(FAMILIES)
    for fname, pre in EXTENDED_FAMILIES.items():
        tests[fname] = (lambda c, pre=pre: c.startswith(pre))
    fam = {f: [i for i, c in enumerate(names) if test(c)] for f, test in tests.items()}
    fam = {f: idx for f, idx in fam.items() if idx}
    used = sorted(i for idx in fam.values() for i in idx)
    assert used == list(range(len(names))), "every handcrafted feature must belong to exactly one family"
    rep = ["## Extra analyses (Stage 6)", ""]

    # ------------------------------------------------------------ 1. feature families
    base_pred = svm_cv(H, y, folds, cfg)
    base = metrics(y, base_pred, classes)
    rows = [{"features": f"all {len(names)} DIP features", "n_features": len(names),
             "macro_f1": base["macro_f1"], "kappa": base["kappa"], "change_vs_all": 0.0}]
    if has_ext:
        is_x = np.array([c.startswith("x_") for c in names])
        for label, idx in (("proposal features only (Stage 2)", np.where(~is_x)[0]),
                           ("extended features only (Stage 2b)", np.where(is_x)[0])):
            m = metrics(y, svm_cv(H[:, idx], y, folds, cfg), classes)
            rows.append({"features": label, "n_features": len(idx), "macro_f1": m["macro_f1"],
                         "kappa": m["kappa"], "change_vs_all": m["macro_f1"] - base["macro_f1"]})
    for f, idx in fam.items():
        m = metrics(y, svm_cv(H[:, idx], y, folds, cfg), classes)
        rows.append({"features": f"only: {f}", "n_features": len(idx), "macro_f1": m["macro_f1"],
                     "kappa": m["kappa"], "change_vs_all": m["macro_f1"] - base["macro_f1"]})
    for f, idx in fam.items():
        keep = [i for i in range(len(names)) if i not in idx]
        m = metrics(y, svm_cv(H[:, keep], y, folds, cfg), classes)
        rows.append({"features": f"all except: {f}", "n_features": len(keep), "macro_f1": m["macro_f1"],
                     "kappa": m["kappa"], "change_vs_all": m["macro_f1"] - base["macro_f1"]})
    ft = pd.DataFrame(rows).set_index("features")
    ft.to_csv(out / "feature_families_svm.csv")
    rep += ["### Which DIP feature family carries the signal", "",
            "An SVM (same settings and folds as B1) trained on one feature family alone, and on all "
            "families except one. The first five families come from the project proposal (Stage 2); the other "
            "seven are the extended DIP features (Stage 2b). `change_vs_all` is the macro-F1 difference to the SVM with every feature. "
            "The SVM is deterministic, so there is no seed noise in this table.", "", md_table(ft), ""]
    log(f"[1] feature families:\n{ft.round(3).to_string()}")

    # ------------------------------------------------------------ 2. random-forest importance
    imp = np.zeros(len(names))
    nf = 0
    for fold in sorted(folds["fold"].unique()):
        tr, va, _ = fold_indices(folds, y, fold, cfg)
        trv = np.concatenate([tr, va])
        rf = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample", min_samples_leaf=2,
                                    random_state=0, n_jobs=-1).fit(StandardScaler().fit_transform(H[trv]), y[trv])
        imp += rf.feature_importances_
        nf += 1
    imp /= nf
    it = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=False)
    it.to_csv(out / "rf_feature_importance.csv", index=False)
    fam_imp = pd.DataFrame([{"family": f, "n_features": len(idx), "importance_share": float(imp[idx].sum()),
                             "share_per_feature": float(imp[idx].mean())} for f, idx in fam.items()]
                           ).set_index("family").sort_values("importance_share", ascending=False)
    fam_imp.to_csv(out / "rf_importance_by_family.csv")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    top = it.head(15).iloc[::-1]
    ax.barh(top["feature"], top["importance"], color="#3b6e8f")
    ax.set_xlabel("random-forest importance (mean over folds)")
    ax.set_title("Top 15 handcrafted DIP features", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "rf_feature_importance.png", dpi=150)
    plt.close(fig)
    rep += ["### Random-forest feature importance", "",
            "Importance of the handcrafted features in a random forest fitted on the training side of every "
            "fold, summed per family (shares add up to 1).", "", md_table(fam_imp), "",
            "Top 5 features: " + ", ".join(f"`{r.feature}` ({r.importance:.3f})" for r in it.head(5).itertuples())
            + ". Figure: `../stage6_extras/rf_feature_importance.png`.", ""]

    # ------------------------------------------------------------ 3. NDVI baseline (reference labels only)
    if reference:
        N = labels[["ndvi_T0", "ndvi_T1", "d_ndvi"]].values.astype(np.float32)
        rows = []
        for name, X in (("SVM on all DIP features (no NIR)", H),
                        ("SVM on NDVI only (NDVI T0, NDVI T1, dNDVI)", N),
                        ("SVM on DIP features + NDVI", np.hstack([H, N]))):
            p = svm_cv(X, y, folds, cfg)
            m = metrics(y, p, classes)
            rows.append({"model": name, "macro_f1": m["macro_f1"], "kappa": m["kappa"],
                         **{f"f1_{c}": m[f"f1_{c}"] for c in classes}})
        nt = pd.DataFrame(rows).set_index("model")
        nt.to_csv(out / "ndvi_baseline.csv")
        rep += ["### What the hidden NIR band would add", "",
                "With reference labels NDVI is not a label leak, so it can be given to a model. This shows "
                "how much of the task the NIR band (through NDVI) solves, compared with the NIR-free DIP "
                "features.", "", md_table(nt), ""]
        log(f"[3] NDVI baseline:\n{nt.round(3).to_string()}")

    # ------------------------------------------------------------ 7. training-free DIP rules
    with open(s1 / "inputs.pkl", "rb") as f:
        store = pickle.load(f)
    vi = pd.DataFrame([visible_index_changes(store[pid], cfg) for pid in pids])
    del store
    k = cfg["labels"]["k_mad"]
    rows = []
    for name in vi.columns:
        lab_rule, _ = assign_labels(vi[name].values, k, classes)
        pred = pd.Categorical(lab_rule, categories=classes).codes
        m = metrics(y, pred, classes)
        rows.append({"index (visible light only)": name, "macro_f1": m["macro_f1"], "kappa": m["kappa"],
                     "agreement_pct": 100 * m["accuracy"], **{f"f1_{c}": m[f"f1_{c}"] for c in classes}})
    if reference and (s1 / "proxy_vs_reference.json").exists():
        pr = load_json(s1 / "proxy_vs_reference.json")
        rows.append({"index (visible light only)": "for comparison: NDVI (uses NIR)",
                     "macro_f1": pr["macro_f1_of_proxy_rule"], "kappa": pr["cohen_kappa"],
                     "agreement_pct": pr["agreement_pct"], **{f"f1_{c}": pr[f"f1_{c}"] for c in classes}})
    vt = pd.DataFrame(rows).set_index("index (visible light only)")
    vt.to_csv(out / "training_free_rules.csv")
    rep += ["### Training-free DIP rules", "",
            "No classifier is trained here. For each patch one visible-light index is computed at both dates; "
            f"its change is turned into decline / stable / growth with the rule median +/- {k} x MAD, the same "
            "rule and the same k as the label rule, so nothing is tuned. The direction of each index is fixed "
            "in advance (written next to its name). " +
            ("The scores are against the reference labels."
             if reference else
             "Because the labels come from the same rule applied to NDVI, the scores show how well an index "
             "built from visible light alone tracks the near-infrared index."), "", md_table(vt), ""]
    log(f"[7] training-free rules:\n{vt.round(3).to_string()}")

    # ------------------------------------------------------------ 4/5/6 need Stage 3/4 predictions
    ens = {}
    for st, runs in (("stage3_models", {**STAGE3_RUNS, **EXTENDED_RUNS}), ("stage4_ablation", STAGE4_RUNS)):
        d = Path(cfg["out_root"]) / st / "preds"
        for name in runs:
            dfs = load_run(d, name) if d.exists() else []
            if dfs:
                assert (dfs[0]["patch_id"].values == np.array(pids)).all()
                ens[name] = (summarise_run(dfs, classes)[1],
                             np.mean([x[["p_decline", "p_stable", "p_growth"]].values for x in dfs], axis=0))
    forests = [s for s in ("B1_random_forest", "B1x_random_forest_extended_dip") if s in ens]
    if FULL in ens and forests:
        pf, probf = ens[FULL]
        m = metrics(y, pf, classes)
        rows = [{"model": FULL, "macro_f1": m["macro_f1"], "kappa": m["kappa"], "accuracy": m["accuracy"],
                 **{f"f1_{c}": m[f"f1_{c}"] for c in classes}, "mcnemar_p_vs_FULL": np.nan,
                 "mcnemar_p_vs_forest": np.nan}]
        keep = {"patch_id": pids, "y": y}
        for rname in forests:
            pr, probr = ens[rname]
            fused = (0.5 * probf + 0.5 * probr).argmax(1)
            keep[f"fusion_{rname}"] = fused
            for name, p, pv in ((rname, pr, (mcnemar_exact(y, pr, pf)["p_value"], np.nan)),
                                (f"fusion: {rname} + FULL", fused,
                                 (mcnemar_exact(y, fused, pf)["p_value"], mcnemar_exact(y, fused, pr)["p_value"]))):
                m = metrics(y, p, classes)
                rows.append({"model": name, "macro_f1": m["macro_f1"], "kappa": m["kappa"],
                             "accuracy": m["accuracy"], **{f"f1_{c}": m[f"f1_{c}"] for c in classes},
                             "mcnemar_p_vs_FULL": pv[0], "mcnemar_p_vs_forest": pv[1]})
        fu = pd.DataFrame(rows).set_index("model")
        fu.to_csv(out / "fusion.csv")
        rep += ["### Late fusion of the random forest and the deep model", "",
                "Fixed rule, not tuned on the test data: the class probabilities of the random forest and of "
                "FULL (each averaged over its seeds) are averaged with equal weight, and the most probable class "
                "is taken. All rows are seed-ensemble scores. The last two columns are exact McNemar p-values "
                "against FULL and against the random forest that was fused. The SVM is not fused: it gives a "
                "hard vote, and averaging a hard vote with probabilities at equal weight always returns the "
                "SVM's own answer.", "", md_table(fu), ""]
        pd.DataFrame(keep).to_csv(out / "fusion_predictions.csv", index=False)
    if ens:
        rows = []
        for name, (p, _) in ens.items():
            lo, hi = bootstrap_ci(y, p, classes)
            rows.append({"run": name, "macro_f1_ens": metrics(y, p, classes)["macro_f1"], "ci95_low": lo,
                         "ci95_high": hi})
        ci = pd.DataFrame(rows).set_index("run")
        ci.to_csv(out / "bootstrap_ci.csv")
        rep += ["### Bootstrap 95% confidence intervals", "",
                "Macro-F1 of the seed-ensemble prediction of every run; interval from 2000 bootstrap resamples "
                "of the patches. Overlapping intervals mean the difference between two runs is not reliable.",
                "", md_table(ci), ""]
        fig, ax = plt.subplots(figsize=(8, 4.2))
        c2 = ci.sort_values("macro_f1_ens")
        ax.errorbar(c2["macro_f1_ens"], range(len(c2)), fmt="o", color="#3b6e8f",
                    xerr=[c2["macro_f1_ens"] - c2["ci95_low"], c2["ci95_high"] - c2["macro_f1_ens"]], capsize=3)
        ax.set_yticks(range(len(c2)), c2.index)
        ax.set_xlabel("macro-F1 (seed ensemble) with bootstrap 95% CI")
        ax.set_xlim(0, 1)
        fig.tight_layout()
        fig.savefig(out / "bootstrap_ci.png", dpi=150)
        plt.close(fig)
    if "stratum" in labels.columns and ens:
        rows = []
        for st, g in labels.groupby("stratum"):
            r = {"stratum": st, "n": len(g)}
            for name in ("B1_svm", "B1x_svm_extended_dip", "B2_deep_rgb_only", FULL):
                if name in ens:
                    r[f"accuracy_{name}"] = float((ens[name][0][g.index.values] == y[g.index.values]).mean())
            rows.append(r)
        stt = pd.DataFrame(rows).set_index("stratum")
        stt.to_csv(out / "accuracy_by_stratum.csv")
        rep += ["### Accuracy per sampling stratum", "",
                "Share of patches classified correctly in each stratum. Stable patches were sampled from "
                "three kinds of land (mostly forest, mixed, mostly non-forest), so a model cannot score well "
                "by answering 'changed' whenever it sees cleared land.", "", md_table(stt), ""]

    (out / "extras.md").write_text("\n".join(rep), encoding="utf-8")
    log(f"Stage 6 done: {out / 'extras.md'}")


if __name__ == "__main__":
    main()
