"""Build a dataset with REFERENCE labels (Option C) from Google Earth Engine.

Labels come from MapBiomas yearly land-cover maps (30 m, Landsat based): a patch is
    decline  if a clear share of its area was forest in year T0 and is not forest in year T1
    growth   if a clear share was not forest in T0 and is forest in T1
    stable   if (almost) nothing changed
Patches in between are ambiguous and are not sampled.

For every sampled patch the script downloads the same raw layers as the Kanha dataset, in the
standard layout read by src/ecodip/io.py:
    dataset/<name>/s2/<pid>_T0.tif, _T1.tif   Sentinel-2 L2A, 10 bands, reflectance x 10000
    dataset/<name>/s1/<pid>_T0.tif, _T1.tif   Sentinel-1 GRD VV/VH in dB
    dataset/<name>/dem/<pid>_dem.tif          NASADEM elevation / slope / aspect
    dataset/<name>/patches.csv                patch id, lon, lat, ref_label, change fractions

Needs:  pip install earthengine-api ;  earthengine authenticate ;  a registered Cloud project.

Usage:
    python scripts/gee_build_dataset.py --config configs/amazon.yaml --project <ee-project> --explore
    python scripts/gee_build_dataset.py --config configs/amazon.yaml --project <ee-project>
The download is restartable: patches that are already on disk are skipped.
"""
import argparse
import io
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import Affine

from ecodip.common import load_config, log

PX = 8.983152841195215e-05          # 10 m in degrees, same pixel size as the Kanha rasters
STRATA = {1: "decline", 2: "growth", 3: "stable_forest", 4: "stable_mixed", 5: "stable_nonforest"}


def grid(b):
    """Patch grid: every cell is patch_px x patch_px Sentinel-2 pixels."""
    cell = b["patch_px"] * PX
    lon0, _, _, lat1 = b["region"]
    return cell, [cell, 0, lon0, 0, -cell, lat1]


def class_image(ee, b):
    """Per-cell change fractions and the sampling stratum (1-5, 0 = ambiguous)."""
    cell, tr = grid(b)
    mb = ee.Image(b["mapbiomas_asset"])
    y0, y1 = b["years"]
    f0 = mb.select(f"classification_{y0}").remap(b["forest_classes"], [1] * len(b["forest_classes"]), 0)
    f1 = mb.select(f"classification_{y1}").remap(b["forest_classes"], [1] * len(b["forest_classes"]), 0)
    known = mb.select(f"classification_{y0}").gt(0).And(mb.select(f"classification_{y1}").gt(0))
    layers = ee.Image.cat([f0.And(f1.Not()).rename("loss"), f0.Not().And(f1).rename("gain"),
                           f0.rename("forest0"), known.rename("known")]).toFloat()
    frac = layers.reduceResolution(ee.Reducer.mean(), maxPixels=4096).reproject(crs="EPSG:4326", crsTransform=tr)
    loss, gain, forest0 = frac.select("loss"), frac.select("gain"), frac.select("forest0")
    ok = frac.select("known").gte(0.99)
    c, o, s = b["change_min_frac"], b["other_max_frac"], b["stable_max_frac"]
    stable = loss.lte(s).And(gain.lte(s))
    cls = (ee.Image(0)
           .where(stable.And(forest0.gte(0.9)), 3)
           .where(stable.And(forest0.gt(0.1)).And(forest0.lt(0.9)), 4)
           .where(stable.And(forest0.lte(0.1)), 5)
           .where(loss.gte(c).And(gain.lte(o)), 1)
           .where(gain.gte(c).And(loss.lte(o)), 2)
           .updateMask(ok).rename("stratum").toInt())
    return frac.addBands(cls), tr


def explore(ee, b):
    img, tr = class_image(ee, b)
    region = ee.Geometry.Rectangle(b["region"], None, False)
    h = img.select("stratum").reduceRegion(ee.Reducer.frequencyHistogram(), region, crs="EPSG:4326",
                                           crsTransform=tr, maxPixels=1e9).getInfo()["stratum"]
    out = {STRATA.get(int(float(k)), "ambiguous"): int(v) for k, v in h.items()}
    log(f"candidate cells in {b['region']}: {out}")
    return out


def sample_patches(ee, b):
    img, tr = class_image(ee, b)
    region = ee.Geometry.Rectangle(b["region"], None, False)
    want = b["n_per_stratum"]
    over = b.get("oversample", 1.3)
    vals = [k for k, n in STRATA.items() if want.get(n, 0) > 0]
    pts = [int(np.ceil(want[STRATA[k]] * over)) for k in vals]
    fc = img.stratifiedSample(numPoints=0, classBand="stratum", region=region,
                              projection=ee.Projection("EPSG:4326", tr), classValues=vals, classPoints=pts,
                              seed=b.get("seed", 42), geometries=True, dropNulls=True)
    feats = fc.getInfo()["features"]
    cell = tr[0]
    rows = []
    for f in feats:
        lon, lat = f["geometry"]["coordinates"]
        col = int(np.floor((lon - tr[2]) / cell))
        row = int(np.floor((tr[5] - lat) / cell))
        p = f["properties"]
        st = STRATA[int(p["stratum"])]
        rows.append({"patch_id": f"a{row:04d}_{col:04d}", "lon": tr[2] + (col + 0.5) * cell,
                     "lat": tr[5] - (row + 0.5) * cell, "row": row, "col": col, "stratum": st,
                     "ref_label": st.split("_")[0], "loss_frac": p["loss"], "gain_frac": p["gain"],
                     "forest_frac_T0": p["forest0"]})
    df = pd.DataFrame(rows).drop_duplicates("patch_id").reset_index(drop=True)
    return df, tr


def composites(ee, b, cfg):
    """Server-side images: one 10 m stack (S2 T0, S2 T1, S1 T0, S1 T1) and one DEM stack."""
    region = ee.Geometry.Rectangle(b["region"], None, False)
    bands = cfg["s2"]["bands"]
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")

    def s2(dates):
        a, z = dates.split("/")
        col = (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(region).filterDate(a, z)
               .linkCollection(cs, ["cs_cdf"])
               .map(lambda im: im.updateMask(im.select("cs_cdf").gte(b.get("cloud_score_min", 0.6)))))
        return col.select(bands).median().unmask(0).toFloat()

    s1col = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(region)
             .filter(ee.Filter.eq("instrumentMode", "IW"))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV"))
             .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VH")))
    per = {}
    for t in ("T0", "T1"):
        a, z = cfg["dates"][t].split("/")
        per[t] = s1col.filterDate(a, z)
    # use only relative orbits present at BOTH dates, so the viewing geometry is the same
    o0 = set(per["T0"].aggregate_array("relativeOrbitNumber_start").distinct().getInfo())
    o1 = set(per["T1"].aggregate_array("relativeOrbitNumber_start").distinct().getInfo())
    common = sorted(o0 & o1)
    if not common:
        raise SystemExit("No Sentinel-1 relative orbit is available at both dates for this region.")
    log(f"Sentinel-1 relative orbits used at both dates: {common}")

    def s1(t):
        col = per[t].filter(ee.Filter.inList("relativeOrbitNumber_start", common))
        return col.select(cfg["s1"]["bands"]).median().unmask(-9999).toFloat()

    stack = ee.Image.cat([s2(cfg["dates"]["T0"]), s2(cfg["dates"]["T1"]), s1("T0"), s1("T1")])
    dem = ee.Image("NASA/NASADEM_HGT/001").select("elevation")
    terr = ee.Terrain.products(dem).select(["elevation", "slope", "aspect"]).unmask(-32768).toFloat()
    return stack, terr, common


def _pixels(ee, image, transform, width, height, retries=5):
    req = {"expression": image, "fileFormat": "GEO_TIFF",
           "grid": {"dimensions": {"width": width, "height": height},
                    "affineTransform": {"scaleX": transform[0], "shearX": 0, "translateX": transform[2],
                                        "shearY": 0, "scaleY": transform[4], "translateY": transform[5]},
                    "crsCode": "EPSG:4326"}}
    for i in range(retries):
        try:
            data = ee.data.computePixels(req)
            with rasterio.open(io.BytesIO(data)) as src:
                return src.read().astype(np.float32)
        except Exception as e:  # network hiccup or EE rate limit: wait and retry
            if i == retries - 1:
                raise
            time.sleep(2 ** i + np.random.rand())


def _write(path, arr, transform, nodata=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=arr.shape[1], width=arr.shape[2], count=arr.shape[0],
                       dtype="float32", crs="EPSG:4326", transform=Affine(*transform), nodata=nodata,
                       compress="deflate") as dst:
        dst.write(arr.astype(np.float32))


def download_patch(ee, r, b, cfg, root, stack, terr):
    """Returns (patch_id, status, valid fraction)."""
    pid = r.patch_id
    files = [root / "s2" / f"{pid}_T0.tif", root / "s2" / f"{pid}_T1.tif", root / "s1" / f"{pid}_T0.tif",
             root / "s1" / f"{pid}_T1.tif", root / "dem" / f"{pid}_dem.tif"]
    if all(f.exists() for f in files):
        return pid, "exists", 1.0
    n = b["patch_px"]
    cell = n * PX
    left, top = r.lon - cell / 2, r.lat + cell / 2
    tr10 = [PX, 0, left, 0, -PX, top]
    a = _pixels(ee, stack, tr10, n, n)
    nb = len(cfg["s2"]["bands"])
    s2a, s2b, s1a, s1b = a[:nb], a[nb:2 * nb], a[2 * nb:2 * nb + 2], a[2 * nb + 2:2 * nb + 4]
    valid = (s2a > 0).all(0) & (s2b > 0).all(0) & (s1a > -9000).all(0) & (s1b > -9000).all(0)
    vf = float(valid.mean())
    if vf < b.get("min_valid_frac", 0.98):
        return pid, "cloudy_or_empty", vf
    s1a[s1a < -9000] = np.nan
    s1b[s1b < -9000] = np.nan
    nd = int(np.ceil(n / 3)) + 1                                   # 30 m DEM grid covering the patch
    tr30 = [3 * PX, 0, left, 0, -3 * PX, top]
    d = _pixels(ee, terr, tr30, nd, nd)
    _write(files[0], s2a, tr10)
    _write(files[1], s2b, tr10)
    _write(files[2], s1a, tr10)
    _write(files[3], s1b, tr10)
    _write(files[4], d, tr30, nodata=-32768)
    return pid, "ok", vf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--project", required=True, help="Google Cloud project registered for Earth Engine")
    ap.add_argument("--explore", action="store_true", help="only count candidate cells per class")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import ee
    ee.Initialize(project=a.project, opt_url="https://earthengine-highvolume.googleapis.com")
    cfg = load_config(a.config)
    b = cfg["build"]
    if a.explore:
        explore(ee, b)
        return
    root = Path(cfg["data_root"])
    root.mkdir(parents=True, exist_ok=True)
    cand = root / "candidates.csv"
    if cand.exists():
        df = pd.read_csv(cand)
        log(f"[1] re-using {len(df)} sampled candidates from {cand}")
    else:
        df, _ = sample_patches(ee, b)
        df.to_csv(cand, index=False)
        log(f"[1] sampled {len(df)} candidate patches: {df['stratum'].value_counts().to_dict()}")

    stack, terr, orbits = composites(ee, b, cfg)
    status = {}
    t = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(download_patch, ee, r, b, cfg, root, stack, terr): r.patch_id for r in df.itertuples()}
        for i, f in enumerate(as_completed(futs)):
            try:
                pid, st, vf = f.result()
            except Exception as e:
                pid, st, vf = futs[f], f"error: {str(e)[:120]}", 0.0
            status[pid] = (st, vf)
            if (i + 1) % 25 == 0:
                log(f"    {i + 1}/{len(df)} patches ({(time.time() - t) / 60:.1f} min)")
    df["status"] = [status[p][0] for p in df.patch_id]
    df["valid_frac"] = [status[p][1] for p in df.patch_id]
    df.to_csv(root / "download_log.csv", index=False)
    log(f"[2] download status: {df['status'].str.slice(0, 20).value_counts().to_dict()}")

    good = df[df.status.isin(["ok", "exists"])]
    keep = []                                                   # trim every stratum to the requested size
    for st, n in b["n_per_stratum"].items():
        keep.append(good[good.stratum == st].head(n))
    out = pd.concat(keep).sort_values("patch_id").reset_index(drop=True)
    out["s1_orbits"] = " ".join(str(o) for o in orbits)
    out.drop(columns=["status"]).to_csv(root / "patches.csv", index=False)
    log(f"[3] wrote {root / 'patches.csv'}: {len(out)} patches, labels {out['ref_label'].value_counts().to_dict()}, "
        f"strata {out['stratum'].value_counts().to_dict()}")
    if (df.status.str.startswith("error")).any():
        log("Some patches failed with errors; run the same command again to retry them.")


if __name__ == "__main__":
    main()
