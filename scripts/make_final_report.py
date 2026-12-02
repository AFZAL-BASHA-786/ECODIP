"""Write FINAL_REPORT.md from the results of every dataset that has been run.

The report is built only from files in outputs/<name>/, so it can be regenerated at any time and
always reflects the runs that exist. Missing parts are listed as missing instead of failing.

Usage:  python scripts/make_final_report.py [--configs configs/kanha.yaml configs/amazon.yaml] [--out FINAL_REPORT.md]
"""
import argparse
import datetime
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from ecodip.common import PROJECT_ROOT, load_config, load_json
from ecodip.experiments import EXTENDED_RUNS, FULL, STAGE3_RUNS, STAGE4_RUNS

RUN_NAMES = {
    "B0_majority": "B0 always predict the most common class",
    "B1_random_forest": "B1 random forest, 81 proposal DIP features",
    "B1_svm": "B1 SVM, 81 proposal DIP features",
    "B1x_random_forest_extended_dip": "B1x random forest, 131 DIP features (proposal + extended)",
    "B1x_svm_extended_dip": "B1x SVM, 131 DIP features (proposal + extended)",
    "B2_deep_rgb_only": "B2 deep network on RGB only, no DIP",
    "FULL_EcoDIP-Net": "FULL EcoDIP-Net (RGB + change maps + 81 DIP features)",
    "FULLx_EcoDIP-Net_extended_dip": "FULLx EcoDIP-Net with 131 DIP features",
    "A1_no_lee": "A1 without the Lee speckle filter",
    "A2_no_morphology": "A2 without morphology",
    "A3_no_glcm": "A3 without GLCM texture",
    "A4_no_radar": "A4 without radar",
    "A5_no_clahe": "A5 without CLAHE",
    "A6_no_dem": "A6 without terrain (DEM)",
    "A7_no_red_band": "A7 without the red band",
}
INT_COLS = {"n_features", "n", "seeds", "patches"}
CLASSICAL = ["B1_random_forest", "B1_svm", "B1x_random_forest_extended_dip", "B1x_svm_extended_dip"]


def md(df, fmt=3, index_name=None):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([index_name or df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        vals = []
        for c, v in zip(cols, row.values):
            if c in INT_COLS and isinstance(v, (float, np.floating, int, np.integer)) and not pd.isna(v):
                vals.append(str(int(round(float(v)))))
            elif isinstance(v, (float, np.floating)):
                vals.append("" if np.isnan(v) else (f"{int(v)}" if float(v).is_integer() and abs(v) >= 1 and fmt == 0
                                                    else f"{v:.{fmt}f}"))
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join([str(idx).replace("*", "\\*")] + vals) + " |")
    return "\n".join(lines)


def csv(path, **kw):
    return pd.read_csv(path, **kw) if Path(path).exists() else None


def js(path):
    return load_json(path) if Path(path).exists() else None


def peq(p):
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def pval(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


class DS:
    """Everything that exists on disk for one dataset."""

    def __init__(self, cfg_path):
        self.cfg = load_config(cfg_path)
        self.name = self.cfg["name"]
        self.out = Path(self.cfg["out_root"])
        s1, s2, s5, s6 = (self.out / d for d in ("stage1_input", "stage2_preprocessing", "stage5_results",
                                                 "stage6_extras"))
        self.s1, self.s2, self.s5, self.s6 = s1, s2, s5, s6
        self.rule = js(s1 / "label_rule.json")
        self.reference = bool(self.rule) and self.rule.get("source") == "reference"
        self.labels = csv(s1 / "labels.csv")
        self.hansen = js(s1 / "label_check_hansen.json")
        self.hansen_by = csv(s1 / "label_check_hansen_by_class.csv", index_col=0)
        self.dw = js(s1 / "label_check_dynamic_world.json")
        self.proxy = js(s1 / "proxy_vs_reference.json")
        self.proxy_cm = csv(s1 / "proxy_vs_reference_confusion.csv", index_col=0)
        self.sens = js(s1 / "label_sensitivity.json")
        self.quality = js(s2 / "dip_quality.json")
        self.metrics = csv(s5 / "metrics_all_runs.csv", index_col=0)
        self.mcnemar = csv(s5 / "mcnemar_vs_full.csv", index_col=0)
        self.conf = csv(s5 / "confusion_full.csv", index_col=0)
        self.cam = csv(s5 / "gradcam_alignment.csv")
        self.thr = csv(s5 / "threshold_sensitivity.csv", index_col=0)
        self.fam = csv(s6 / "feature_families_svm.csv", index_col=0)
        self.rf = csv(s6 / "rf_importance_by_family.csv", index_col=0)
        self.ndvi = csv(s6 / "ndvi_baseline.csv", index_col=0)
        self.fusion = csv(s6 / "fusion.csv", index_col=0)
        self.ci = csv(s6 / "bootstrap_ci.csv", index_col=0)
        self.strata = csv(s6 / "accuracy_by_stratum.csv", index_col=0)
        self.rules = csv(s6 / "training_free_rules.csv", index_col=0)
        self.title = ("Brazilian Amazon (northern Mato Grosso)" if self.name.startswith("amazon")
                      else "Kanha Tiger Reserve, India" if self.name == "kanha" else self.name)

    def f1(self, run):
        if self.metrics is None or run not in self.metrics.index:
            return None
        return float(self.metrics.loc[run, "macro_f1_mean"])

    def p_vs_full(self, run):
        if self.mcnemar is None or run not in self.mcnemar.index:
            return None
        return float(self.mcnemar.loc[run, "mcnemar_p"])


def img(path, base, caption):
    path = Path(path)
    if not path.exists():
        return []
    rel = os.path.relpath(path, base).replace("\\", "/")
    return [f"![{caption}]({rel})", "", f"*{caption}*", ""]


def status(dss):
    exp = {**STAGE3_RUNS, **EXTENDED_RUNS, **STAGE4_RUNS}
    rows = []
    for d in dss:
        n_seeds = len(d.cfg["model"]["seeds"])
        done = part = 0
        missing = []
        for r, spec in exp.items():
            need = 1 if spec["kind"] == "majority" else n_seeds
            got = 0 if d.metrics is None or r not in d.metrics.index else int(d.metrics.loc[r, "n_seeds"])
            if got >= need:
                done += 1
            else:
                part += got > 0
                missing.append(f"{r} ({got}/{need} seeds)")
        rows.append({"dataset": d.name, "runs complete": f"{done} of {len(exp)}",
                     "still missing": ", ".join(missing) if missing else "nothing"})
    return pd.DataFrame(rows).set_index("dataset")


def findings(d):
    """Sentences computed from the numbers; each one is only written if its inputs exist."""
    out = []
    full = d.f1(FULL)
    if d.metrics is None:
        return ["Model results are not available yet."]
    if full is None:
        out.append("*The deep-network runs have not finished yet, so the comparisons with the deep model are "
                   "missing from this list.*")
    b0, b2 = d.f1("B0_majority"), d.f1("B2_deep_rgb_only")
    cl = {r: d.f1(r) for r in CLASSICAL if d.f1(r) is not None}
    if cl:
        best = max(cl, key=cl.get)
        if full is None:
            out.append(f"**Best classical model.** *{RUN_NAMES[best]}* with macro-F1 {cl[best]:.3f}.")
        else:
            p = d.p_vs_full(best)
            word = "higher than" if cl[best] > full else "lower than"
            sig = "" if p is None else (f" The two make significantly different errors (McNemar {peq(p)})."
                                        if p < 0.05 else
                                        f" The difference is not significant (McNemar {peq(p)}).")
            out.append(f"**Classical DIP against the deep model.** The best classical model is "
                       f"*{RUN_NAMES[best]}* with macro-F1 {cl[best]:.3f}, {word} the full deep network "
                       f"({full:.3f}).{sig}")
    if d.f1("B1_svm") is not None and d.f1("B1x_svm_extended_dip") is not None:
        a, b = d.f1("B1_svm"), d.f1("B1x_svm_extended_dip")
        out.append(f"**Extended DIP features.** Adding the 50 extended features (edges, FFT, local binary "
                   f"patterns, Gabor, SSIM, CIELAB colour change, histogram measures) changes the SVM from "
                   f"{a:.3f} to {b:.3f} ({b - a:+.3f}).")
    if d.fam is not None:
        only = d.fam[d.fam.index.str.startswith("only: ")]["macro_f1"]
        if len(only):
            top = only.sort_values(ascending=False)
            out.append(f"**Strongest single feature family.** Used alone, *{top.index[0][6:]}* reaches macro-F1 "
                       f"{top.iloc[0]:.3f}; the next is *{top.index[1][6:]}* ({top.iloc[1]:.3f}). The weakest is "
                       f"*{top.index[-1][6:]}* ({top.iloc[-1]:.3f}).")
    if d.rules is not None:
        vis = d.rules[~d.rules.index.str.startswith("for comparison")]["macro_f1"].sort_values(ascending=False)
        if len(vis):
            short = {"CIELAB": "the CIELAB a-star shift", "excess": "excess green (ExG)", "VARI": "VARI",
                     "lightness": "lightness"}
            nm = next((v for k_, v in short.items() if vis.index[0].startswith(k_)), vis.index[0])
            out.append(f"**A rule with no training.** Thresholding the change of one visible-light index, "
                       f"{nm}, gives macro-F1 {vis.iloc[0]:.3f} with no classifier at all.")
    if b2 is not None and full is not None:
        p = d.p_vs_full("B2_deep_rgb_only")
        out.append(f"**Does DIP help the deep network?** The network on RGB alone scores {b2:.3f}; with the DIP "
                   f"change maps and features it scores {full:.3f} ({full - b2:+.3f}"
                   + (f", McNemar {peq(p)}" if p is not None else "") + ").")
    fx = d.f1("FULLx_EcoDIP-Net_extended_dip")
    if fx is not None and full is not None:
        p = d.p_vs_full("FULLx_EcoDIP-Net_extended_dip")
        out.append(f"**Deep network with extended DIP features.** {fx:.3f} against {full:.3f} for the standard "
                   f"network ({fx - full:+.3f}"
                   + ("" if p is None else f"; McNemar {peq(p)}, "
                      + ("a significant difference" if p < 0.05 else "not significant")) + ").")
    ab = [(r, d.f1(r), d.p_vs_full(r)) for r in STAGE4_RUNS if d.f1(r) is not None]
    if ab and full is not None:
        ab.sort(key=lambda t: t[1])
        worst = ab[0]
        sigs = [f"{RUN_NAMES[r][3:]} ({f - full:+.3f}, {peq(p)})" for r, f, p in ab if p is not None and p < 0.05]
        out.append(f"**Ablation.** Removing one component at a time, the largest drop comes from "
                   f"*{RUN_NAMES[worst[0]][3:]}* ({worst[1] - full:+.3f}). "
                   + ("Runs whose errors differ significantly from FULL: " + "; ".join(sigs) + "."
                      if sigs else "No ablation differs significantly from FULL (all McNemar p >= 0.05).")
                   + " Differences smaller than about 0.02 are within the spread between seeds.")
    if b0 is not None:
        out.append(f"**Reference point.** Always predicting the most common class gives macro-F1 {b0:.3f}.")
    if d.ndvi is not None and len(d.ndvi) >= 2:
        out.append(f"**How much does the hidden NIR band matter?** An SVM on the NIR-free DIP features scores "
                   f"{d.ndvi['macro_f1'].iloc[0]:.3f}; an SVM that sees NDVI directly scores "
                   f"{d.ndvi['macro_f1'].iloc[1]:.3f}.")
    if d.proxy:
        out.append(f"**The dNDVI rule checked against real labels.** Applied to these patches, the dNDVI rule "
                   f"agrees with the MapBiomas labels on {d.proxy['agreement_pct']:.1f}% of patches "
                   f"(Cohen kappa {d.proxy['cohen_kappa']:.3f}; F1 decline {d.proxy['f1_decline']:.3f}, stable "
                   f"{d.proxy['f1_stable']:.3f}, growth {d.proxy['f1_growth']:.3f}).")
    if d.fusion is not None:
        fus = d.fusion[d.fusion.index.str.startswith("fusion")]
        if len(fus):
            b = fus["macro_f1"].idxmax()
            pf_ = fus.loc[b, "mcnemar_p_vs_FULL"] if "mcnemar_p_vs_FULL" in fus.columns else float("nan")
            full_ens = d.fusion["macro_f1"].iloc[0]
            out.append(f"**Fusion.** Averaging the class probabilities of a random forest and the deep network "
                       f"(equal weights, not tuned) gives ensemble macro-F1 {fus.loc[b, 'macro_f1']:.3f}, against "
                       f"{full_ens:.3f} for the deep network alone"
                       + ("" if pf_ != pf_ else f" (McNemar {peq(pf_)})") + ".")
    if d.cam is not None and len(d.cam):
        out.append(f"**Where the network looks.** The Grad-CAM peak falls inside the DIP change mask for "
                   f"{100 * d.cam.pointing_hit.mean():.1f}% of patches; by chance it would be "
                   f"{100 * d.cam.mask_area_frac.mean():.1f}%.")
    return out


def dataset_section(d, base):
    r = [f"## Results: {d.title}", ""]
    if d.rule is None:
        return r + ["Stage 1 has not been run for this dataset.", ""]
    n = 0 if d.labels is None else len(d.labels)
    src = ("MapBiomas land-cover maps (MapBiomas reference labels)" if d.reference
           else "the dNDVI rule (automatic proxy labels)")
    counts = ", ".join(f"{v} {k}" for k, v in d.rule["counts"].items())
    r += [f"- **Patches:** {n} ({counts})",
          f"- **Imagery periods:** T0 = {d.cfg['dates']['T0']}, T1 = {d.cfg['dates']['T1']}",
          f"- **Labels from:** {src}",
          f"- **Evaluation:** {d.cfg['split']['n_folds']}-fold spatial-block cross-validation with "
          f"{d.cfg['split']['block_km']} km blocks, {len(d.cfg['model']['seeds'])} seeds", ""]

    r += ["### Are the labels trustworthy?", ""]
    if d.hansen_by is not None:
        hb = d.hansen_by.copy()
        hb.columns = ["patches", "mean tree-cover loss (% of patch area)", "patches with any loss (%)",
                      "mean tree cover in 2000 (%)"]
        hb["patches"] = hb["patches"].astype(int).astype(str)
        r += ["Hansen Global Forest Change (an independent map of tree-cover loss), averaged per label:", "",
              md(hb, 1, "label"), ""]
        if d.hansen and d.hansen["n_patches_with_any_loss"] == 0:
            r += ["No patch shows tree-cover loss, so *Decline* here means the canopy became less green "
                  "(drought, season, degradation), not that trees were cleared.", ""]
    if d.dw:
        r += [f"Dynamic World (Google's 10 m land-cover model): turning its change in tree probability into three "
              f"classes agrees with our labels on {d.dw['agreement_pct']:.1f}% of patches (Cohen kappa "
              f"{d.dw['cohen_kappa']:.3f}); only {d.dw['opposite_direction']} of {d.dw['n_patches']} patches point "
              f"in the opposite direction.", ""]
    if d.proxy_cm is not None:
        r += ["The dNDVI rule (which needs NIR) applied to the same patches, against the reference labels:", "",
              md(d.proxy_cm.astype(int).astype(str)), ""]
    r += img(d.s1 / "dndvi_histogram.png", base, f"{d.name}: distribution of the NDVI change per patch")

    if d.quality:
        q = d.quality
        keys = [k for k in ("enl_raw_VV", "enl_lee_VV", "ssi_VV", "enl_raw_VH", "enl_lee_VH", "ssi_VH",
                            "dice_lum_neg", "dice_lum_pos") if k in q]
        qt = pd.DataFrame({k: q[k] for k in keys}).T
        r += ["### Do the DIP steps work?", "",
              "ENL (equivalent number of looks) measures how smooth a radar image is: higher means less speckle. "
              "SSI below 1 means speckle was suppressed. Dice compares the Otsu mask before and after "
              "morphological cleaning (1 = unchanged).", "", md(qt, 3, "measure"), ""]

    if d.metrics is not None:
        t = d.metrics.copy()
        names = [RUN_NAMES.get(i, i) for i in t.index]
        cl = d.cfg["labels"]["classes"]
        show = pd.DataFrame({"model": names, "seeds": t["n_seeds"].astype(int).values,
                             "macro-F1": t["macro_f1_mean"].values, "SD over seeds": t["macro_f1_sd"].values,
                             "ensemble macro-F1": t["ens_macro_f1"].values}).set_index("model")
        if d.ci is not None:
            show["95% CI (ensemble)"] = [f"{d.ci.loc[i, 'ci95_low']:.2f} to {d.ci.loc[i, 'ci95_high']:.2f}"
                                         if i in d.ci.index else "" for i in t.index]
        if d.mcnemar is not None:
            show["p vs FULL"] = [pval(d.mcnemar.loc[i, "mcnemar_p"]) if i in d.mcnemar.index else "" for i in t.index]
        per = pd.DataFrame({"model": names, "kappa": t["kappa_mean"].values, "accuracy": t["accuracy_mean"].values,
                            "F1 decline": t["f1_" + cl[0]].values, "F1 stable": t["f1_" + cl[1]].values,
                            "F1 growth": t["f1_" + cl[2]].values}).set_index("model")
        r += ["### All models", "",
              "Macro-F1 is the main score: 0 is useless, 1 is perfect, and all three classes count equally. "
              "`macro-F1` is the mean over the seeds. `ensemble macro-F1` is the score after averaging the "
              "predictions of the seeds; the confidence interval and the McNemar test refer to that ensemble. "
              "`p vs FULL` is the exact McNemar test against the full network; below 0.05 means the two models "
              "make significantly different errors.", "", md(show), "",
              "Agreement and per-class scores (mean over seeds):", "", md(per), ""]
        r += img(d.s5 / "macro_f1_runs.png", base, f"{d.name}: macro-F1 of every run")
        r += img(d.s6 / "bootstrap_ci.png", base, f"{d.name}: bootstrap 95% confidence intervals")
        r += img(d.s5 / "confusion_matrices.png", base, f"{d.name}: confusion matrices")
    else:
        r += ["### All models", "", "No model results yet for this dataset.", ""]

    if d.fam is not None:
        r += ["### Which DIP features carry the signal", "",
              "An SVM trained on one feature family alone (`only:`) and on everything except one family "
              "(`all except:`). `change_vs_all` compares with the SVM that uses every feature.", "",
              md(d.fam), ""]
    if d.rf is not None:
        r += ["Random-forest importance per family (shares add up to 1):", "", md(d.rf), ""]
        r += img(d.s6 / "rf_feature_importance.png", base, f"{d.name}: the 15 most important DIP features")
    if d.rules is not None:
        r += ["### Training-free DIP rules (no classifier)", "",
              "One visible-light index per patch, thresholded with the same median +/- k x MAD rule as the "
              "labels. Nothing is trained or tuned; the direction of each index is fixed in advance.", "",
              md(d.rules), ""]
    if d.ndvi is not None:
        r += ["### What the hidden NIR band would add", "",
              "With reference labels NDVI is not a leak, so it can be given to a classifier for comparison.", "",
              md(d.ndvi), ""]
    if d.fusion is not None:
        r += ["### Combining the classical and the deep model", "",
              "Equal-weight average of the class probabilities of a random forest and of the full network. "
              "The rule is fixed in advance, not tuned. All rows are seed-ensemble scores.", "",
              md(d.fusion), ""]
    if d.strata is not None:
        r += ["### Accuracy per kind of patch", "", md(d.strata), ""]
    if d.thr is not None:
        r += ["### Label-threshold sensitivity", "",
              "Macro-F1 when the labelling rule is looser (smaller k) or stricter (larger k). The conclusions are "
              "robust if the order of the models is the same in every column.", "", md(d.thr), ""]
    if d.cam is not None and len(d.cam):
        r += img(d.s5 / "gradcam_examples.png", base, f"{d.name}: Grad-CAM (top) against the DIP change mask (bottom)")
    r += ["### Findings", ""] + [f"- {s}" for s in findings(d)] + [""]
    return r


def workflow_section():
    """End-to-end description of the method (static text; no results are computed here)."""
    return [
        '<div style="page-break-before: always"></div>', "", "## End-to-end workflow", "",
        "The project follows one pipeline on two datasets. The diagram shows how the pieces connect; each stage is "
        "described below it.", "",
        "![End-to-end workflow of the project](docs/workflow.png)", "",
        "*Figure: end-to-end workflow. Inputs feed one labelled, spatially split dataset; the baseline, the DIP "
        "feature models and the deep networks are evaluated on the same folds.*", "",
        "### 1. Data and inputs", "",
        "- **Patches and images.** Each sample is a square patch of forest observed at two dates, T0 and T1. "
        "The models see Sentinel-2 red, green and blue, Sentinel-1 radar (VV, VH, in dB) and terrain (elevation, "
        "slope). Optical and radar images are median composites, which suppresses clouds and noise. "
        "The near-infrared band is never shown to a model.",
        "- **Kanha Tiger Reserve (India).** 365 patches of about 640 m. The class is derived from the change in "
        "NDVI = (NIR - Red)/(NIR + Red): the change between T1 and T0 is computed per patch, the region-wide median "
        "change is subtracted, and patches beyond ± k x MAD (k = 1) are labelled Decline or Growth, "
        "the rest Stable. These are automatic proxy labels. Because NDVI defines them, NIR and NDVI are excluded "
        "from every model in this experiment.",
        "- **Brazilian Amazon (northern Mato Grosso).** 550 patches of 700 m (150 Decline, 250 Stable, "
        "150 Growth) labelled from MapBiomas land-cover maps: forest that became non-forest is Decline, "
        "non-forest that became forest is Growth. These are independent reference labels.",
        "- **Splitting.** Patches are grouped into spatial blocks (5 km for Kanha, 10 km for the Amazon) and "
        "evaluated with 5-fold spatial-block cross-validation, so a model is never tested on the neighbours of "
        "its training patches. Every patch is predicted exactly once, out of fold.", "",
        "### 2. No-ML baseline: greenness colour index and threshold", "",
        "A visible-light greenness index (excess green ExG = 2g - r - b, VARI, CIELAB a\\*, or lightness L\\*) is "
        "computed from the RGB image at T0 and T1. Its change is thresholded with the same median ± k x MAD rule "
        "that creates the Kanha labels. Nothing is trained or tuned, and the direction of each index is fixed in "
        "advance. This baseline shows how much of the task a single colour measurement already solves.", "",
        "### 3. DIP feature pipeline: original and extra techniques with classical models", "",
        "Each patch is turned into a vector of numbers by the techniques listed in the next section. The "
        "**original (proposal) techniques** give 81 features: reflectance scaling, CLAHE, Lee speckle filtering, "
        "log-ratio and difference change images, median normalisation, Gaussian smoothing, multi-Otsu "
        "segmentation, morphology, and GLCM texture. The **extended techniques** add 50 features: Sobel/Canny/"
        "Laplacian edges, the 2-D FFT spectrum, local binary patterns, Gabor filters, SSIM and histogram "
        "comparisons, and CIELAB colour change. An SVM and a random forest are trained on the 81 features and on "
        "all 131.", "",
        "How the 131 features are composed (T0 and T1 are the two dates; *change* = T1 - T0):", "",
        "| Group | Source | Features |", "|---|---|---|",
        "| *Original (81)* | | |",
        "| GLCM texture | 4 properties (energy, contrast, homogeneity, entropy) x 2 distances x (T0, T1, change) "
        "| 24 |",
        "| Optical change masks | Luminance change, 2 directions (decline, growth) x (6 shape measures + severe-change "
        "fraction) | 14 |",
        "| Luminance change statistics | Mean, SD, 10th and 90th percentile of the change in L\\* | 4 |",
        "| Radar | Change statistics for VV and VH (4 x 2 = 8) + masks for VV and VH, 2 directions x 7 (= 28) | 36 |",
        "| Terrain | Mean elevation, mean slope, slope SD | 3 |",
        "| *Extended (50)* | | |",
        "| Edges | Sobel mean, Canny density, Laplacian variance x (T0, T1, change) | 9 |",
        "| Frequency domain | High-frequency share, spectral centroid, log power x (T0, T1, change) | 9 |",
        "| Local binary patterns | Change in each of 10 uniform-LBP histogram bins + chi-square distance | 11 |",
        "| Gabor filters | Energy at 2 wavelengths x (T0, T1, change) | 6 |",
        "| SSIM | Mean SSIM, share of low-SSIM pixels, correlation | 3 |",
        "| CIELAB colour change | Mean and SD of the change in a\\* and b\\*, mean and 90th-percentile Delta E | 6 |",
        "| Histogram measures | Entropy (T0, T1, change), skewness change, Bhattacharyya and Wasserstein distance | 6 |",
        "| **Total** | 81 + 50 | **131** |", "",
        "The classical models are a random forest (500 trees, balanced class weights, minimum 2 samples per leaf) "
        "and an RBF-kernel SVM (C = 1, balanced class weights); features are standardised on the training folds.", "",
        "### 4. Deep learning and EcoDIP-Net", "",
        "- **Plain photo network (B2).** A Siamese ResNet-18 receives the raw RGB pair and nothing else. It shows "
        "what deep learning achieves without classical image processing.",
        "- **EcoDIP-Net.** The same Siamese ResNet-18 now sees the CLAHE-enhanced RGB pair. A small "
        "convolutional branch reads the DIP change maps (radar log-ratio for VV and VH, and the luminance "
        "difference), and a dense branch reads the DIP feature vector (81 numbers, or 131 in the extended "
        "variant). The three embeddings are concatenated and classified by a dense layer with dropout. "
        "Comparing it with the plain network shows whether classical DIP helps the deep model.",
        "- **Ablations.** Seven variants of EcoDIP-Net each remove one component (Lee filter, morphology, GLCM "
        "texture, radar, CLAHE, terrain, red band) to test what the network depends on.", "",
        "Architecture and training settings (identical for both datasets):", "",
        "| Component | Specification |", "|---|---|",
        "| RGB branch input | Two 3 x 160 x 160 images (T0, T1); CLAHE-enhanced, reflect-padded to a square and resized |",
        "| RGB branch network | Shared ImageNet-pretrained ResNet-18; conv1 to layer3 frozen, layer4 trained; global average "
        "pooling gives 512-d per date; output [f1 - f0, abs(f1 - f0)] = 1024-d |",
        "| Change-map branch input | 3 x 64 x 64: radar log-ratio VV, radar log-ratio VH, luminance difference L\\*; "
        "standardised per channel |",
        "| Change-map branch network | 4 x (3 x 3 conv, batch norm, ReLU) with 32, 64, 128, 128 channels, max-pool after the "
        "first three, global average pooling; output 128-d |",
        "| DIP feature branch | 81 (or 131) standardised features; Linear to 64-d, ReLU |",
        "| Fusion and classifier | Concatenate 1024 + 128 + 64 = 1216-d; Dropout 0.5; Linear 128; ReLU; Linear 3 "
        "(softmax class probabilities) |",
        "| Loss | Cross-entropy, class weights n / (3 x n_class) from the training fold |",
        "| Optimiser | AdamW, learning rate 1e-4 for layer4 and 1e-3 for all other trainable layers, weight decay 1e-4 |",
        "| Batch size and epochs | 16; at most 20 epochs |",
        "| Model selection | 15% of the training blocks held out as validation; early stopping with patience 6 on "
        "validation macro-F1 (ties broken by validation loss); best weights restored |",
        "| Augmentation | Random one of 8 rotations/flips of the training patch |",
        "| Seeds | 3 (0, 1, 2) |", "",
        "### 5. Fusion of the random forest and EcoDIP-Net", "",
        "The class probabilities of the random forest and of EcoDIP-Net are averaged with equal weights. The "
        "rule is fixed in advance and nothing is tuned, so the result cannot be inflated by selecting a weight "
        "on the test data. Fusion tests whether the classical and deep models make complementary errors.", "",
        "### 6. Evaluation", "",
        "Every dataset is evaluated on 15 settings: the majority-class reference, four classical models, the "
        "plain RGB network, EcoDIP-Net with 81 and with 131 DIP features, and seven ablations. Learning-based "
        "settings are run with 3 random seeds. The main score is **macro-F1**, the mean of the F1 scores of the "
        "three classes, so the rare classes count as much as the common one. Seed-ensemble scores, bootstrap "
        "95% confidence intervals and the exact McNemar test (do two models make significantly different "
        "errors?) show which differences can be trusted. Labels are checked against Hansen forest-loss data and "
        "Dynamic World, and the Kanha labelling threshold is varied to test how robust the conclusions are.", ""]


def gallery_section(dss, base):
    r = ['<div style="page-break-before: always"></div>', "", "## The DIP pipeline, step by step", "",
         "Every technique below is implemented in `src/ecodip/dip.py` (proposal) or `src/ecodip/dip_extra.py` "
         "(extended). Nothing here uses the near-infrared band.", "",
         "| Step | Technique | What it does here |", "|---|---|---|",
         "| Point operations | Fixed reflectance scaling, CLAHE on CIELAB L\\* | Brings both dates to one brightness "
         "scale, then stretches local contrast without changing colours |",
         "| Noise filtering | Lee (MMSE) speckle filter, 5 x 5, looks estimated from the data | Removes radar "
         "speckle but keeps edges |",
         "| Change detection | Log-ratio of radar intensity, difference of L\\* | One change image per sensor |",
         "| Radiometric normalisation | Subtract the dataset-wide median change | Removes a region-wide shift, "
         "such as a drier year |",
         "| Smoothing | 3 x 3 Gaussian | Suppresses pixel noise before thresholding |",
         "| Segmentation | Multi-Otsu thresholding with a noise floor | Splits change into none, moderate, severe |",
         "| Morphology | Opening, closing, hole filling by reconstruction, small-object removal, shape "
         "measures | Cleans the masks and describes their shape |",
         "| Texture | Grey-level co-occurrence matrix (energy, contrast, homogeneity, entropy) | Canopy texture "
         "at both dates |",
         "| Edges *(extended)* | Sobel gradient, Canny, Laplacian variance | Clearings create sharp new edges |",
         "| Frequency domain *(extended)* | 2-D FFT power spectrum, high-frequency share, spectral centroid | "
         "Fine structure appears or disappears |",
         "| Local texture *(extended)* | Local binary patterns, Gabor filter bank | Texture change at fixed scales "
         "and orientations |",
         "| Image comparison *(extended)* | SSIM, correlation, histogram distances | How different the two dates "
         "are |",
         "| Colour science *(extended)* | Shift along CIELAB a\\* and b\\*, Delta E | Greening and browning seen in "
         "visible colour alone |", "",
         "Parameters used (from the configuration files, `src/ecodip/dip.py` and `src/ecodip/dip_extra.py`):", "",
         "| Technique | Parameters |", "|---|---|",
         "| Reflectance scaling | clip(reflectance / 0.22, 0, 1) x 255, the same for both dates |",
         "| CLAHE | On L\\*; clip limit 2.0; 8 x 8 tile grid |",
         "| Lee filter | 5 x 5 window; number of looks estimated per polarisation from the most homogeneous windows "
         "(lowest 10% of local variance-to-mean ratio) |",
         "| Change images | Radar: 10 log10(R_T1 / R_T0); optical: L\\*(T1) - L\\*(T0); dataset median subtracted |",
         "| Gaussian smoothing | 3 x 3 kernel, sigma = 1.0 |",
         "| Multi-Otsu | 3 classes (2 thresholds: moderate and severe change), each at least 2 x the robust SD "
         "(1.4826 x MAD) of the change image |",
         "| Morphology | Elliptical structuring elements: opening 3 x 3, closing 5 x 5; hole filling by reconstruction "
         "(8-connectivity); components under 20 pixels removed; shape measures from a 3 x 3 morphological gradient |",
         "| GLCM | L\\* quantised to 32 levels (1st to 99th percentile); distances 1 and 2 pixels; angles 0, 45, 90 "
         "and 135 degrees, averaged |",
         "| Edges | Sobel 3 x 3; Canny with thresholds 40 and 120 after a 5 x 5 Gaussian; Laplacian 3 x 3 |",
         "| FFT | Hann window; high frequency means above 0.15 cycles per pixel |",
         "| Local binary patterns | Uniform LBP, 8 neighbours, radius 1 (10 bins) |",
         "| Gabor filters | 11 x 11 kernels; wavelengths 4 and 8 pixels; orientations 0, 45, 90, 135 degrees; "
         "sigma = 0.5 x wavelength; aspect ratio 0.7 |",
         "| SSIM and histograms | SSIM with a 7 x 7 window; 32-bin histograms |", ""]
    for d in dss:
        g = d.s2 / "gallery"
        if not g.exists():
            continue
        firsts = sorted(g.glob("decline1_*_1_contrast.png"))
        if not firsts:
            continue
        stem = firsts[0].name[:-len("_1_contrast.png")]
        r += [f"### Example: a Decline patch in {d.title}", ""]
        for suffix, cap in (("1_contrast", "reflectance scaling and CLAHE, with the L\\* histograms"),
                            ("2_radar", "radar speckle filtering and log-ratio change"),
                            ("3_threshold_morphology", "multi-Otsu thresholding and the morphology chain"),
                            ("4_edges_fft_texture", "edges, FFT power spectrum, local binary patterns, Gabor"),
                            ("5_two_dates", "comparing the two dates: SSIM, colour difference, a\\* shift")):
            r += img(g / f"{stem}_{suffix}.png", base, f"{d.name}: {cap}")
        r += [f"More examples (growth and stable patches): `{os.path.relpath(g, base)}`.".replace("\\", "/"), ""]
    return r


CSS = """
* { color: #000000 !important; }
body { font-family: Georgia, 'Times New Roman', serif; max-width: 980px; margin: 2em auto; padding: 0 1.2em;
       line-height: 1.5; background: #ffffff; }
h1, h2, h3, h4 { font-family: Arial, Helvetica, sans-serif; line-height: 1.25; }
h2 { border-bottom: 1px solid #000; padding-bottom: .2em; margin-top: 2em; }
a { text-decoration: underline; }
table { border-collapse: collapse; font-size: 0.86em; margin: 1em 0; display: block; overflow-x: auto; }
th, td { border: 1px solid #555; padding: 4px 8px; text-align: left; }
th { background: #e6e6e6; }
img { max-width: 100%; height: auto; }
code { background: #efefef; padding: 1px 4px; font-size: 0.92em; }
pre { background: #efefef; padding: 10px; overflow-x: auto; font-size: 0.8em; line-height: 1.25; }
blockquote { border-left: 4px solid #000; margin: 1em 0; padding: .3em 1em; background: #efefef; }
h1 { margin-bottom: .3em; }
@page { size: A4; margin: 14mm; }
@media print { body { max-width: none; margin: 0; padding: 0; font-size: 10.5pt; }
  table { display: table; width: 100%; font-size: 0.74em; overflow: visible; page-break-inside: avoid; }
  th, td { padding: 3px 5px; } tr, img { page-break-inside: avoid; }
  h2, h3, p:has(+ table) { page-break-after: avoid; break-after: avoid; } pre { page-break-inside: avoid; font-size: 0.72em; white-space: pre; }
  p > img { max-height: 140mm; width: auto; } }
"""


def write_html(md_path):
    """Self-contained HTML copy of the report (images embedded), for printing to PDF from a browser."""
    try:
        import base64
        import re
        import markdown
    except ImportError:
        print("HTML copy skipped (pip install markdown to enable it)", flush=True)
        return
    text = md_path.read_text(encoding="utf-8")
    body = markdown.markdown(text, extensions=["tables", "fenced_code"])

    def embed(m):
        f = (md_path.parent / m.group(1)).resolve()
        if not f.exists():
            return m.group(0)
        return 'src="data:image/png;base64,' + base64.b64encode(f.read_bytes()).decode("ascii") + '"'

    body = re.sub(r'src="([^"]+[.]png)"', embed, body)
    html = ("<!doctype html><html lang='en'><head><meta charset='utf-8'><title>EcoDIP-Net report</title><style>"
            + CSS + "</style></head><body>" + body + "</body></html>")
    out = md_path.with_suffix(".html")
    out.write_text(html, encoding="utf-8")
    print(f"HTML copy written to {out}", flush=True)
    write_pdf(out)


def write_pdf(html_path):
    """PDF copy, printed by Chrome or Edge in headless mode if one of them is installed."""
    import subprocess
    browsers = [r"C:/Program Files/Google/Chrome/Application/chrome.exe",
                r"C:/Program Files (x86)/Google/Chrome/Application/chrome.exe",
                r"C:/Program Files (x86)/Microsoft/Edge/Application/msedge.exe",
                r"C:/Program Files/Microsoft/Edge/Application/msedge.exe",
                "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
                "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"]
    exe = next((b for b in browsers if Path(b).exists()), None)
    pdf = html_path.with_name("report.pdf")
    if exe is None:
        print("PDF copy skipped (no Chrome or Edge found): open the HTML file in a browser and print to PDF",
              flush=True)
        return
    try:
        subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html_path.resolve().as_uri()],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
    except Exception as e:
        print(f"PDF copy failed ({e}): open the HTML file in a browser and print to PDF", flush=True)
        return
    if pdf.exists():
        print(f"PDF copy written to {pdf}", flush=True)
    else:
        print("PDF copy was not created: open the HTML file in a browser and print to PDF", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="*", default=["configs/kanha.yaml", "configs/amazon.yaml"])
    ap.add_argument("--out", default="FINAL_REPORT.md")
    a = ap.parse_args()
    out = Path(a.out)
    if not out.is_absolute():
        out = PROJECT_ROOT / out
    base = out.parent
    dss = [DS(c) for c in a.configs]
    st = status(dss)
    complete = all(v == "nothing" for v in st["still missing"])

    r = ["# EcoDIP-Net: classifying forest change with classical image processing and a deep model", "",
         "**Digital Image Processing course project**", "",
         "| Team member | Roll number |", "|---|---|",
         "| Afzal Basha Shaik | 2025201097 |",
         "| Aringi Vinay Chaitanya | 2025201041 |",
         "| P. Sriram | 2025201074 |", "",
         "**Code repository:** [https://github.com/AFZAL-BASHA-786/ECODIP](https://github.com/AFZAL-BASHA-786/ECODIP)", ""]
    if not complete:
        r += ["> **Some training runs are missing**, so parts of this report are incomplete: "
              + "; ".join(f"{k}: {v}" for k, v in st["still missing"].items() if v != "nothing") + ".", ""]
    summary = PROJECT_ROOT / "docs" / "summary_of_findings.md"
    if summary.exists() and all(d.name in ("kanha", "amazon") for d in dss) and len(dss) == 2:
        r += [summary.read_text(encoding="utf-8").strip(), ""]
    r += ["## What the project does", "",
          "For a small square of forest (a *patch*, about 700 m across) we have one satellite view from an "
          "earlier date (T0) and one from a later date (T1). The task is to say whether the vegetation "
          "**declined**, stayed **stable**, or showed **growth**.", "",
          "Each patch is processed with classical digital image processing (DIP). The DIP output is used in two "
          "ways: as a table of numbers for classical classifiers (SVM, random forest), and as extra inputs to a "
          "deep network (EcoDIP-Net). We then test which DIP steps and which features actually matter.", "",
          "**Inputs the models may see:** Sentinel-2 red, green and blue; Sentinel-1 radar (VV, VH); terrain "
          "(elevation, slope). **Never:** near-infrared. In the Kanha experiment the labels are computed from "
          "near-infrared (NDVI), so showing it to a model would give away the answer.", "",
          "**Two experiments:**", "",
          "| | Kanha, India | Brazilian Amazon |", "|---|---|---|",
          "| Where the labels come from | A rule on the NDVI change (automatic, a proxy) | MapBiomas land-cover "
          "maps (an independent reference) |",
          "| What a good score shows | The models recover greenness change without seeing NIR | The models agree "
          "with an official map of real forest loss and regrowth |",
          "| What *Decline* means | The canopy became less green | Forest became non-forest |", ""]
    r += workflow_section()
    r += gallery_section(dss, base)
    for d in dss:
        r += dataset_section(d, base)
    r += ["## Limits", "",
          "- Kanha labels are a proxy. They measure a change in greenness, not field-verified forest change; "
          "Hansen shows no tree-cover loss there in the period.",
          "- MapBiomas is itself a model product built from Landsat. Its change years are calendar years, while "
          "our images are dry-season composites, so some changes fall outside the image dates.",
          "- Growth is rare in two years of imagery, so those patches were found by searching a 165 km region and "
          "the classes were balanced by sampling. The scores describe this sample, not the whole region.",
          "- The datasets are small (hundreds of patches), so differences of a few hundredths in macro-F1 are "
          "within noise. The confidence intervals and McNemar tests show which differences can be trusted.",
          "- The two experiments use different label definitions and cannot be compared score for score.", "",
          "## How to reproduce", "",
          "Code repository: [https://github.com/AFZAL-BASHA-786/ECODIP](https://github.com/AFZAL-BASHA-786/ECODIP). The datasets and intermediate outputs are not stored in the "
          "repository; place the datasets under `dataset/` before running the pipeline.", "",
          "```", "pip install -r requirements.txt", "python scripts/run_project.py          # everything, restartable",
          "python scripts/make_final_report.py     # rebuild this report only", "```", "",
          "Per-dataset detail: `outputs/kanha/stage5_results/results.md`, "
          "`outputs/amazon/stage5_results/results.md`. Method: `README.md`.", ""]
    out.write_text("\n".join(r), encoding="utf-8")
    print(f"Report written to {out}", flush=True)
    try:
        write_html(out)
    except Exception as e:      # the Markdown report is the deliverable; never fail because of the HTML copy
        print(f"HTML copy failed: {e}", flush=True)


if __name__ == "__main__":
    main()
