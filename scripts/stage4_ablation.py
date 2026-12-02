"""STAGE 4 - ABLATION STUDY
Removes one DIP component at a time from the full EcoDIP-Net (A1-A7) with the same folds and seeds.

Usage:  python scripts/stage4_ablation.py --config configs/kanha.yaml [--seeds 0 1 2] [--runs ...]
Outputs: outputs/<name>/stage4_ablation/preds/
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ecodip.experiments import STAGE4_RUNS
from stage3_models import parse, run_stage

if __name__ == "__main__":
    run_stage(STAGE4_RUNS, "stage4_ablation", parse())
