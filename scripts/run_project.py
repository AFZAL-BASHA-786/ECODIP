"""ONE COMMAND FOR THE WHOLE PROJECT.

    python scripts/run_project.py

Runs everything that is still missing, in this order, and writes FINAL_REPORT.md at the end:

  1. Amazon (MapBiomas reference labels): Stages 1-6 with all seeds   (the long part)
  2. Kanha (dNDVI proxy labels): extended-DIP runs, threshold sensitivity (k = 0.75 and 1.25),
     Stage 6 and Stage 5
  3. FINAL_REPORT.md from the results of both datasets

It is safe to stop it (Ctrl+C, closing the laptop, a crash) and start it again: every training
run that already finished is skipped. The report is also rewritten after each part, so
FINAL_REPORT.md always shows the results that exist so far.

Options:
    --only amazon | kanha | report     run one part only
    --smoke                            quick end-to-end test on the tiny dataset (amazon_smoke)

Nothing here needs the internet or Google Earth Engine: the data is already in dataset/.
Progress is printed and also appended to outputs/run_project.log.
"""
import argparse
import datetime
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from ecodip.common import load_config  # noqa: E402

LOG = ROOT / "outputs" / "run_project.log"


def say(msg):
    line = f"[{datetime.datetime.now():%Y-%m-%d %H:%M}] {msg}"
    print(line, flush=True)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(args, must_succeed=True):
    say(">> " + " ".join(str(a) for a in args))
    r = subprocess.run([sys.executable, "-W", "ignore"] + [str(a) for a in args])
    if r.returncode != 0:
        say(f"!! FAILED (exit code {r.returncode}): {' '.join(str(a) for a in args)}")
        if must_succeed:
            raise SystemExit(r.returncode)
    return r.returncode == 0


def report(configs):
    run([HERE / "make_final_report.py", "--configs"] + configs, must_succeed=False)


def amazon(cfg_path, skip_hansen=False):
    cfg = load_config(cfg_path)
    if not (Path(cfg["data_root"]) / "patches.csv").exists():
        raise SystemExit(f"{cfg['data_root']}/patches.csv is missing. Create the dataset first with\n"
                         f"  python scripts/gee_build_dataset.py --config {cfg_path} --project <ee-project>")
    run([HERE / "run_all.py", "--config", cfg_path] + (["--skip-hansen"] if skip_hansen else []))


def kanha(cfg_path):
    cfg = load_config(cfg_path)
    c = ["--config", cfg_path]
    out = Path(cfg["out_root"])
    if not (out / "stage1_input" / "folds.csv").exists():
        run([HERE / "run_all.py"] + c)                                  # nothing done yet: full pipeline
    else:
        if not (out / "stage2_preprocessing" / "features_extended.csv").exists():
            run([HERE / "stage2b_dip_extended.py"] + c)
        run([HERE / "stage3_models.py"] + c)                            # adds the extended-DIP classical runs
        run([HERE / "stage4_ablation.py"] + c)
        run([HERE / "stage3_models.py"] + c + ["--extended"])           # full network + extended DIP features
    for k in cfg["labels"].get("sensitivity_k", []):                    # threshold sensitivity
        run([HERE / "stage3_models.py"] + c + ["--k", str(k)])
    run([HERE / "stage6_extras.py"] + c)
    run([HERE / "stage5_results.py"] + c)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["amazon", "kanha", "report"])
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        say("SMOKE TEST on configs/amazon_smoke.yaml (tiny data, 2 epochs): checks the code, not the science")
        smoke = load_config("configs/amazon_smoke.yaml")
        old = Path(smoke["out_root"])
        if smoke["name"] == "amazon_smoke" and old.name == "amazon_smoke" and old.exists():
            import shutil
            shutil.rmtree(old)                      # start from scratch so every stage really runs
            say(f"removed old test outputs: {old}")
        amazon("configs/amazon_smoke.yaml", skip_hansen=True)       # no internet needed
        run([HERE / "make_final_report.py", "--configs", "configs/amazon_smoke.yaml", "--out",
             "outputs/amazon_smoke/SMOKE_REPORT.md"])
        say("SMOKE TEST PASSED")
        return
    configs = ["configs/kanha.yaml", "configs/amazon.yaml"]
    say("=== run_project started ===")
    if a.only in (None, "amazon"):
        amazon("configs/amazon.yaml")
        report(configs)
    if a.only in (None, "kanha"):
        kanha("configs/kanha.yaml")
        report(configs)
    if a.only == "report":
        report(configs)
    say("=== run_project finished: open FINAL_REPORT.md ===")


if __name__ == "__main__":
    main()
