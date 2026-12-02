"""STAGE 5 - RESULTS
Collects everything into tables, figures and one report:
  * metrics per run (mean +/- SD over seeds, and the seed-ensemble)
  * exact McNemar tests of FULL vs every other run
  * confusion matrices, macro-F1 bar chart
  * DIP verification (ENL, SSI, Dice), Option B label check (Hansen, Dynamic World)
  * Grad-CAM vs Otsu/morphology change masks (pointing game, IoU)
  * threshold sensitivity (if stage3/4 were also run with --k)

Usage:  python scripts/stage5_results.py --config configs/kanha.yaml
Output: outputs/<name>/stage5_results/results.md (+ csv / png)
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

from ecodip.common import load_config, load_json, log, stage_dir
from ecodip.evaluate import (confusion, gradcam_alignment, load_run, mcnemar_exact, metrics,
                             summarise_run)
from ecodip.experiments import EXTENDED_RUNS, FULL, STAGE3_RUNS, STAGE4_RUNS


def md_table(df, floatfmt=3):
    df = df.copy()
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |",
             "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        vals = []
        for v in row.values:
            if isinstance(v, (float, np.floating)):
                vals.append("" if np.isnan(v) else f"{v:.{floatfmt}f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join([str(idx)] + vals) + " |")
    return "\n".join(lines)


def collect(cfg, stage_name, runs, classes):
    d = Path(cfg["out_root"]) / stage_name / "preds"
    rows, ens = [], {}
    for name in runs:
        dfs = load_run(d, name) if d.exists() else []
        if not dfs:
            continue
        per_seed, e = summarise_run(dfs, classes)
        y = dfs[0]["y"].values
        em = metrics(y, e, classes)
        r = {"run": name, "n_seeds": len(dfs),
             "macro_f1_mean": per_seed["macro_f1"].mean(), "macro_f1_sd": per_seed["macro_f1"].std(ddof=0),
             "kappa_mean": per_seed["kappa"].mean(), "accuracy_mean": per_seed["accuracy"].mean(),
             "ens_macro_f1": em["macro_f1"], "ens_kappa": em["kappa"]}
        for c in classes:
            r[f"f1_{c}"] = per_seed[f"f1_{c}"].mean()
            r[f"recall_{c}"] = per_seed[f"recall_{c}"].mean()
        rows.append(r)
        ens[name] = (y, e)
    return pd.DataFrame(rows).set_index("run") if rows else pd.DataFrame(), ens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    classes = cfg["labels"]["classes"]
    out = stage_dir(cfg, "stage5_results")
    s1, s2 = Path(cfg["out_root"]) / "stage1_input", Path(cfg["out_root"]) / "stage2_preprocessing"
    rule = load_json(s1 / "label_rule.json")
    reference = rule.get("source", "ndvi_mad") == "reference"
    rep = [f"# EcoDIP-Net results: {cfg['name']}", "",
           "All scores are pooled out-of-fold predictions from spatial-block cross-validation "
           f"({cfg['split']['n_folds']} folds, {cfg['split']['block_km']} km blocks). " +
           ("Labels are REFERENCE labels read from patches.csv (Option C: MapBiomas forest transitions), "
            "so scores measure agreement with an independent land-cover product. The model inputs are the "
            "same as in the proxy-label experiment (RGB, radar, terrain; no NIR)."
            if reference else
            "Labels are the automatic dNDVI proxy labels (Option A), so scores measure agreement with "
            "that rule from inputs that exclude NIR, not field-verified change."), ""]

    # ---------------------------------------------------------------- labels
    rep += ["## Stage 1: labels and label check", ""]
    if reference:
        rep += [f"Reference label counts: {rule['counts']}.", ""]
        if (s1 / "proxy_vs_reference.json").exists():
            pr = load_json(s1 / "proxy_vs_reference.json")
            pcm = pd.read_csv(s1 / "proxy_vs_reference_confusion.csv", index_col=0)
            rep += ["**Option A rule tested against reference labels.** The dNDVI rule (median +/- "
                    f"{rule['k']} x MAD, thresholds [{rule['lower']:+.4f}, {rule['upper']:+.4f}]) was applied to "
                    "these patches and compared with the reference labels:", "", md_table(pcm), "",
                    f"Agreement {pr['agreement_pct']:.1f}%, Cohen kappa {pr['cohen_kappa']:.3f}, macro-F1 of the "
                    f"rule {pr['macro_f1_of_proxy_rule']:.3f} (decline {pr['f1_decline']:.3f}, stable "
                    f"{pr['f1_stable']:.3f}, growth {pr['f1_growth']:.3f}); opposite-direction patches: "
                    f"{pr['opposite_direction']}. This rule uses NIR, which the models never see.", ""]
    else:
        rep += [f"Rule: dNDVI - median ({rule['median']:+.4f}) beyond +/- {rule['k']} x MAD ({rule['mad']:.4f}); "
                f"thresholds [{rule['lower']:+.4f}, {rule['upper']:+.4f}]. Counts: {rule['counts']}.", ""]
    if (s1 / "label_check_hansen.json").exists():
        h = load_json(s1 / "label_check_hansen.json")
        hb = pd.read_csv(s1 / "label_check_hansen_by_class.csv", index_col=0)
        rep += ["**Option B: Hansen Global Forest Change (loss during "
                f"{', '.join('20' + str(y) for y in cfg['label_check']['hansen']['loss_years'])})**", "",
                md_table(hb.round(3)), "",
                f"Patches with any Hansen loss: {h['n_patches_with_any_loss']} of {h['n_patches']}; "
                f"patches with at least 1% loss: {h['n_patches_loss_ge_1pct']}"
                + (f", of which {h['pct_of_loss_ge_1pct_patches_labelled_decline']:.1f}% are labelled decline. "
                   if h['n_patches_loss_ge_1pct'] else ". ") +
                ("Hansen maps stand-replacing tree-cover loss only, so zero loss means the dNDVI Decline "
                 "class reflects reduced canopy greenness (drought, phenology, degradation), not clearing."
                 if h['n_patches_with_any_loss'] == 0 else
                 "Hansen maps stand-replacing tree-cover loss only; it is an independent check of the "
                 "decline class."), ""]
    if (s1 / "label_check_dynamic_world.json").exists():
        dw = load_json(s1 / "label_check_dynamic_world.json")
        rep += ["**Option B: Dynamic World tree probability**", "",
                "The change in mean tree probability was turned into three classes with the same "
                "median +/- k x MAD rule and compared with the labels:", ""]
        if (s1 / "label_check_dynamic_world_confusion.csv").exists():
            rep += [md_table(pd.read_csv(s1 / "label_check_dynamic_world_confusion.csv", index_col=0)), ""]
        rep += [f"Agreement {dw['agreement_pct']:.1f}%, Cohen kappa {dw['cohen_kappa']:.3f}, "
                f"opposite-direction patches {dw['opposite_direction']} of {dw['n_patches']}, Spearman "
                f"correlation between dNDVI and the change in tree probability {dw['spearman_dndvi_vs_dtree']:.3f}.", ""]
    else:
        rep += ["Dynamic World check not yet run (scripts/gee_dynamic_world.py needs Earth Engine access).", ""]
    sens = load_json(s1 / "label_sensitivity.json") if (s1 / "label_sensitivity.json").exists() else {}
    if sens:
        rep += ["Label threshold sensitivity (share of patches keeping the same label): " +
                ", ".join(f"k={k}: {v['pct_same_as_main']:.1f}% {v['counts']}" for k, v in sens.items()), ""]

    # ---------------------------------------------------------------- DIP quality
    if (s2 / "dip_quality.json").exists():
        q = load_json(s2 / "dip_quality.json")
        qt = pd.DataFrame(q).T
        qt.index.name = "measure"
        rep += ["## Stage 2: DIP verification", "",
                "ENL = equivalent number of looks (higher = smoother); SSI < 1 means speckle suppressed; "
                "Dice = overlap between raw Otsu masks and morphology-cleaned masks.", "",
                md_table(qt.round(3)), ""]

    # ---------------------------------------------------------------- models + ablations
    t3, e3 = collect(cfg, "stage3_models", {**STAGE3_RUNS, **EXTENDED_RUNS}, classes)
    t4, e4 = collect(cfg, "stage4_ablation", STAGE4_RUNS, classes)
    ens = {**e3, **e4}
    table = pd.concat([t3, t4]) if len(t4) else t3
    if len(table):
        table.to_csv(out / "metrics_all_runs.csv")
        show = table[["n_seeds", "macro_f1_mean", "macro_f1_sd", "kappa_mean", "accuracy_mean"] +
                     [f"f1_{c}" for c in classes]]
        rep += ["## Stage 3 and 4: models and ablations", "",
                "Mean over seeds (SD = spread over seeds). " +
                ("The dNDVI rule (which uses NIR) is scored against these labels in the Stage 1 section above."
                 if reference else
                 "Upper bound: the dNDVI rule itself scores macro-F1 = 1.0 by definition, so it is not a "
                 "competitor."), "",
                md_table(show), ""]
        if FULL in ens:
            yf, pf = ens[FULL]
            mc = []
            for name, (y, p) in ens.items():
                if name == FULL:
                    continue
                r = mcnemar_exact(y, pf, p)
                mc.append({"run": name, "macro_f1_ens": metrics(y, p, classes)["macro_f1"],
                           "delta_vs_full": metrics(y, p, classes)["macro_f1"] - metrics(yf, pf, classes)["macro_f1"],
                           "full_right_other_wrong": r["a_right_b_wrong"],
                           "full_wrong_other_right": r["a_wrong_b_right"], "mcnemar_p": r["p_value"]})
            mc = pd.DataFrame(mc).set_index("run")
            mc.to_csv(out / "mcnemar_vs_full.csv")
            rep += ["**Exact McNemar test, FULL vs each run (seed-ensemble predictions)**", "",
                    md_table(mc), "", "p < 0.05 means the two runs make significantly different errors.", ""]
            cm = confusion(yf, pf, classes)
            cm.to_csv(out / "confusion_full.csv")
            rep += ["**Confusion matrix, FULL (seed ensemble)**", "", md_table(cm), ""]
            fig, axs = plt.subplots(1, 2, figsize=(9, 3.8))
            for ax, name in zip(axs, [FULL, "B2_deep_rgb_only"]):
                if name not in ens:
                    ax.axis("off")
                    continue
                y, p = ens[name]
                m = confusion(y, p, classes).values.astype(float)
                mn = m / np.maximum(m.sum(1, keepdims=True), 1)
                ax.imshow(mn, cmap="Greens", vmin=0, vmax=1)
                for i in range(3):
                    for j in range(3):
                        ax.text(j, i, f"{int(m[i, j])}\n{mn[i, j]:.2f}", ha="center", va="center", fontsize=8)
                ax.set_xticks(range(3), classes)
                ax.set_yticks(range(3), classes)
                ax.set_xlabel("predicted")
                ax.set_ylabel("label")
                ax.set_title(name, fontsize=9)
            fig.tight_layout()
            fig.savefig(out / "confusion_matrices.png", dpi=150)
            plt.close(fig)
        fig, ax = plt.subplots(figsize=(8, 4))
        tt = table.sort_values("macro_f1_mean")
        colors = ["#3b6e8f" if n.startswith(("B", "FULL")) else "#c07a3a" for n in tt.index]
        ax.barh(tt.index, tt["macro_f1_mean"], xerr=tt["macro_f1_sd"].fillna(0), color=colors)
        ax.set_xlabel("macro-F1 (mean +/- SD over seeds)")
        ax.set_xlim(0, 1)
        fig.tight_layout()
        fig.savefig(out / "macro_f1_runs.png", dpi=150)
        plt.close(fig)
        rep += ["Figures: `macro_f1_runs.png`, `confusion_matrices.png`.", ""]

    # ---------------------------------------------------------------- Grad-CAM
    gc = Path(cfg["out_root"]) / "stage3_models" / "preds" / f"{FULL}_seed{cfg['model']['seeds'][0]}_gradcam.pkl"
    if gc.exists():
        with open(gc, "rb") as f:
            cams = pickle.load(f)
        with open(s2 / "variant_base.pkl", "rb") as f:
            base = pickle.load(f)
        masks = {pid: r["ref_mask"] for pid, r in base["patches"].items()}
        al = gradcam_alignment(cams, masks)
        al.to_csv(out / "gradcam_alignment.csv", index=False)
        if len(al):
            rep += ["## Grad-CAM vs optical change masks", "",
                    f"Patches with a non-empty Otsu/morphology mask: {len(al)}. "
                    f"Pointing-game hit rate {100 * al.pointing_hit.mean():.1f}% "
                    f"(chance = mean mask area {100 * al.mask_area_frac.mean():.1f}%). "
                    f"Equal-area IoU {al.iou.mean():.3f} vs random {al.iou_random.mean():.3f}.", ""]
            ex = al.sort_values("mask_area_frac", ascending=False).head(4)
            fig, axs = plt.subplots(2, len(ex), figsize=(2.6 * len(ex), 5.2))
            axs = np.atleast_2d(axs)
            for j, pid in enumerate(ex.patch_id):
                axs[0, j].imshow(base["patches"][pid]["rgb_T1"])
                axs[0, j].imshow(cams[pid], cmap="jet", alpha=0.45)
                axs[0, j].set_title(f"{pid} Grad-CAM", fontsize=8)
                axs[1, j].imshow(masks[pid], cmap="gray")
                axs[1, j].set_title("Otsu + morphology", fontsize=8)
                for ax in axs[:, j]:
                    ax.axis("off")
            fig.tight_layout()
            fig.savefig(out / "gradcam_examples.png", dpi=140)
            plt.close(fig)
            rep += ["Figure: `gradcam_examples.png`.", ""]

    # ---------------------------------------------------------------- threshold sensitivity
    sens_rows = []
    for k in cfg["labels"]["sensitivity_k"]:
        for st, runs in (("stage3_models", {**STAGE3_RUNS, **EXTENDED_RUNS}), ("stage4_ablation", STAGE4_RUNS)):
            t, _ = collect(cfg, f"{st}_k{k}", runs, classes)
            for name, r in t.iterrows():
                sens_rows.append({"k": k, "run": name, "macro_f1_mean": r["macro_f1_mean"]})
    if sens_rows:
        sd = pd.DataFrame(sens_rows).pivot(index="run", columns="k", values="macro_f1_mean")
        if len(table):
            sd.insert(0, f"k={cfg['labels']['k_mad']} (main)", table["macro_f1_mean"])
        sd.to_csv(out / "threshold_sensitivity.csv")
        rep += ["## Threshold sensitivity (macro-F1)", "", md_table(sd), "",
                "The conclusion is robust if the ranking of runs is the same in every column.", ""]

    # ---------------------------------------------------------------- extra analyses (stage 6)
    ex6 = Path(cfg["out_root"]) / "stage6_extras" / "extras.md"
    if ex6.exists():
        rep += [ex6.read_text(encoding="utf-8"), ""]

    (out / "results.md").write_text("\n".join(rep), encoding="utf-8")
    log(f"Report written to {out / 'results.md'}")


if __name__ == "__main__":
    main()
