"""Run the whole pipeline for ONE dataset, in an order that gives usable results early:

  Stage 1  input, labels, folds                 (skipped if already done)
  Stage 2  DIP preprocessing                    (skipped if already done)
  Stage 2b extended DIP features + gallery      (skipped if already done)
  Stage 3  models, seed 0      -> Stage 4 ablations, seed 0 -> full network + extended DIP, seed 0
  Stage 6 + Stage 5            -> first complete report (one seed)
  Stage 3 / 4 / extended, remaining seeds
  Stage 6 + Stage 5            -> final report

Every training run that has finished is skipped, so this can be stopped and restarted at any time.

Usage:  python scripts/run_all.py --config configs/kanha.yaml [--skip-hansen] [--redo-stage 1 2]
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ecodip.common import load_config  # noqa: E402


def run(args):
    print(">>", " ".join(str(a) for a in args), flush=True)
    subprocess.run([sys.executable, "-W", "ignore"] + [str(a) for a in args], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    ap.add_argument("--skip-hansen", action="store_true")
    ap.add_argument("--redo-stage", type=int, nargs="*", default=[],
                    help="force Stage 1 and/or 2 to run again (2 also redoes 2b)")
    ap.add_argument("--from-stage", type=int, default=1, help="kept for compatibility; 3 skips Stages 1-2b")
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = Path(cfg["out_root"])
    seeds = [str(s) for s in cfg["model"]["seeds"]]
    c = ["--config", a.config]

    if a.from_stage <= 1 and (1 in a.redo_stage or not (out / "stage1_input" / "folds.csv").exists()):
        run([HERE / "stage1_input.py"] + c + (["--skip-hansen"] if a.skip_hansen else []))
    else:
        print("Stage 1 already done, skipping", flush=True)
    if a.from_stage <= 2 and (2 in a.redo_stage or not (out / "stage2_preprocessing" / "dip_quality.json").exists()):
        run([HERE / "stage2_preprocessing.py"] + c)
    else:
        print("Stage 2 already done, skipping", flush=True)
    if a.from_stage <= 2 and (2 in a.redo_stage or not (out / "stage2_preprocessing" / "features_extended.csv").exists()):
        run([HERE / "stage2b_dip_extended.py"] + c)
    else:
        print("Stage 2b already done, skipping", flush=True)

    def train(seed_list):
        run([HERE / "stage3_models.py"] + c + ["--seeds"] + seed_list)
        run([HERE / "stage4_ablation.py"] + c + ["--seeds"] + seed_list)
        run([HERE / "stage3_models.py"] + c + ["--extended", "--seeds"] + seed_list)

    def report():
        run([HERE / "stage6_extras.py"] + c)
        run([HERE / "stage5_results.py"] + c)

    train(seeds[:1])
    report()
    if len(seeds) > 1:
        train(seeds[1:])
        report()


if __name__ == "__main__":
    main()
