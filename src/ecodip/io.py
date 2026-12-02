"""Stage 1 - Input: read any dataset that follows the standard layout.

dataset/<name>/
    s2/<pid>_T0.tif, <pid>_T1.tif   Sentinel-2 L2A, bands listed in config s2.bands
    s1/<pid>_T0.tif, <pid>_T1.tif   Sentinel-1 (dB), bands listed in config s1.bands
    dem/<pid>_dem.tif               NASADEM elevation / slope / aspect
    patches.csv                     patch_id, lon, lat, ...
"""
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.warp import reproject, Resampling

from . import common  # noqa: F401  (sets GDAL env)


def _paths(cfg, pid):
    r = Path(cfg["data_root"])
    return {
        "s2_T0": r / "s2" / f"{pid}_T0.tif",
        "s2_T1": r / "s2" / f"{pid}_T1.tif",
        "s1_T0": r / "s1" / f"{pid}_T0.tif",
        "s1_T1": r / "s1" / f"{pid}_T1.tif",
        "dem": r / "dem" / f"{pid}_dem.tif",
    }


def band_index(cfg, sensor, name):
    return cfg[sensor]["bands"].index(name)


def list_patches(cfg):
    """Return the patch table with file checks and native sizes."""
    df = pd.read_csv(Path(cfg["data_root"]) / "patches.csv")
    rows = []
    for pid in df["patch_id"]:
        p = _paths(cfg, pid)
        need = ["s2_T0", "s2_T1"]
        if cfg["s1"]["enabled"]:
            need += ["s1_T0", "s1_T1"]
        if cfg["dem"]["enabled"]:
            need += ["dem"]
        missing = [k for k in need if not p[k].exists()]
        h = w = 0
        if not missing:
            with rasterio.open(p["s2_T0"]) as src:
                h, w = src.height, src.width
        rows.append({"patch_id": pid, "height": h, "width": w, "missing": ";".join(missing)})
    info = pd.DataFrame(rows)
    return df.merge(info, on="patch_id")


def _read_to_grid(path, ref_profile, resampling, nodata=None):
    """Read a raster and reproject it onto the reference (Sentinel-2) grid if needed."""
    with rasterio.open(path) as src:
        same = (src.transform == ref_profile["transform"] and
                (src.height, src.width) == (ref_profile["height"], ref_profile["width"]))
        data = src.read().astype(np.float32)
        if nodata is not None:
            data[data == nodata] = np.nan
        if same:
            return data
        out = np.full((src.count, ref_profile["height"], ref_profile["width"]), np.nan, np.float32)
        for b in range(src.count):
            reproject(data[b], out[b], src_transform=src.transform, src_crs=src.crs,
                      dst_transform=ref_profile["transform"], dst_crs=ref_profile["crs"],
                      src_nodata=np.nan, dst_nodata=np.nan, resampling=resampling)
        return out


def load_patch(cfg, pid):
    """Load one patch on the native Sentinel-2 grid.

    Returns dict with
        s2_T0, s2_T1 : (C, H, W) reflectance (0-1)
        s1_T0, s1_T1 : (2, H, W) backscatter in dB (or None)
        dem          : (3, H, W) elevation, slope, aspect resampled to 10 m (or None)
        valid        : (H, W) bool, native pixels valid in every layer
        bounds       : (left, bottom, right, top) in the raster CRS
    """
    p = _paths(cfg, pid)
    out = {}
    with rasterio.open(p["s2_T0"]) as src:
        prof = {"transform": src.transform, "crs": src.crs, "height": src.height, "width": src.width}
        out["s2_T0"] = src.read().astype(np.float32) / cfg["s2"]["scale"]
        out["bounds"] = tuple(src.bounds)
        out["crs"] = str(src.crs)
    out["s2_T1"] = _read_to_grid(p["s2_T1"], prof, Resampling.nearest) / cfg["s2"]["scale"]
    valid = np.isfinite(out["s2_T0"]).all(0) & np.isfinite(out["s2_T1"]).all(0)
    valid &= (out["s2_T0"] > 0).any(0) & (out["s2_T1"] > 0).any(0)

    if cfg["s1"]["enabled"]:
        out["s1_T0"] = _read_to_grid(p["s1_T0"], prof, Resampling.bilinear)
        out["s1_T1"] = _read_to_grid(p["s1_T1"], prof, Resampling.bilinear)
        valid &= np.isfinite(out["s1_T0"]).all(0) & np.isfinite(out["s1_T1"]).all(0)
    else:
        out["s1_T0"] = out["s1_T1"] = None

    if cfg["dem"]["enabled"]:
        dem = _read_to_grid(p["dem"], prof, Resampling.bilinear, nodata=cfg["dem"].get("nodata"))
        # DEM edge pixels can be empty after resampling; fill with patch median (terrain is smooth)
        for b in range(dem.shape[0]):
            m = np.isfinite(dem[b])
            dem[b][~m] = np.nanmedian(dem[b]) if m.any() else 0.0
        out["dem"] = dem
    else:
        out["dem"] = None
    out["valid"] = valid
    return out
