"""STAGE 3 - MODELS
Trains and cross-validates the baselines and the full EcoDIP-Net:
    B0 majority, B1 Random Forest / SVM (DIP vector), B2 Siamese ResNet-18 on raw RGB, FULL.

Usage:  python scripts/stage3_models.py --config configs/kanha.yaml [--seeds 0 1 2] [--runs ...] [--extended]
Outputs (outputs/<name>/stage3_models/preds/): out-of-fold predictions per run and seed,
training histories, Grad-CAM maps for FULL (seed 0).
Finished runs are skipped, so the script can be re-started after an interruption.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from ecodip.common import load_config, log, stage_dir
from ecodip.experiments import EXTENDED_RUNS, FULL, STAGE3_RUNS
from ecodip.train import run_one


def run_stage(runs, stage_name, a):
    cfg = load_config(a.config)
    s1 = stage_dir(cfg, "stage1_input")
    labels = pd.read_csv(s1 / (f"labels_k{a.k}.csv" if a.k else "labels.csv"))
    folds = pd.read_csv(s1 / "folds.csv")
    assert (labels["patch_id"].values == folds["patch_id"].values).all()
    out = stage_dir(cfg, stage_name if not a.k else f"{stage_name}_k{a.k}")
    seeds = a.seeds if a.seeds is not None else cfg["model"]["seeds"]
    names = a.runs or list(runs)
    for name in names:
        run = runs[name]
        for s in (seeds if run["kind"] != "majority" else seeds[:1]):
            t = time.time()
            df = run_one(name, run, cfg, labels, folds, s, out, want_cam=(name == FULL and s == seeds[0]))
            acc = (df["pred"] == df["y"]).mean()
            log(f"   -> {name} seed {s}: accuracy {acc:.3f}  ({(time.time() - t) / 60:.1f} min)")
    log(f"{stage_name} done.")


def parse():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--runs", nargs="*")
    ap.add_argument("--k", type=float, default=None, help="use the sensitivity labels labels_k<k>.csv")
    ap.add_argument("--extended", action="store_true",
                    help="stage3 only: run the full network with the extended DIP features (EXTENDED_RUNS)")
    return ap.parse_args()


if __name__ == "__main__":
    args = parse()
    run_stage(EXTENDED_RUNS if args.extended else STAGE3_RUNS, "stage3_models", args)
