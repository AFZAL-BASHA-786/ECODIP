"""OPTION B (part 2) - Dynamic World tree probability per patch, via Google Earth Engine.

Needs:  pip install earthengine-api   and a one-time   earthengine authenticate
        plus a Cloud project registered for Earth Engine (free for research / education).

Usage:  python scripts/gee_dynamic_world.py --config configs/kanha.yaml --project <your-ee-project>
Writes: outputs/<name>/stage1_input/dynamic_world.csv  (patch_id, dw_tree_T0, dw_tree_T1)
Then re-run Stage 1 (with --skip-hansen to save time) to get the agreement report.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from ecodip.common import load_config, log, stage_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    ap.add_argument("--project", required=True, help="Google Cloud project enabled for Earth Engine")
    a = ap.parse_args()
    import ee
    ee.Initialize(project=a.project)
    cfg = load_config(a.config)
    out = stage_dir(cfg, "stage1_input")
    lab = pd.read_csv(out / "labels.csv")

    feats = [ee.Feature(ee.Geometry.Rectangle([r.left, r.bottom, r.right, r.top]), {"patch_id": r.patch_id})
             for r in lab.itertuples()]
    fc = ee.FeatureCollection(feats)
    res = {}
    for t in ("T0", "T1"):
        start, end = cfg["dates"][t].split("/")
        img = (ee.ImageCollection("GOOGLE/DYNAMICWORLD/V1")
               .filterBounds(fc.geometry()).filterDate(start, end).select("trees").mean())
        stats = img.reduceRegions(collection=fc, reducer=ee.Reducer.mean(), scale=10).getInfo()
        for f in stats["features"]:
            res.setdefault(f["properties"]["patch_id"], {})[f"dw_tree_{t}"] = f["properties"].get("mean")
        log(f"  {t}: {len(stats['features'])} patches")
    df = pd.DataFrame([{"patch_id": k, **v} for k, v in res.items()])
    df.to_csv(out / "dynamic_world.csv", index=False)
    log(f"Wrote {out / 'dynamic_world.csv'}")


if __name__ == "__main__":
    main()
