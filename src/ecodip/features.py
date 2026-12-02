"""Stage 2 - Per-patch DIP pipeline producing the three model inputs.

For each patch:
  1. RGB (B4, B3, B2 only) -> fixed reflectance scaling -> CLAHE on L*        -> Siamese branch
  2. S1 dB -> linear -> Lee filter -> log-ratio dSAR (VV, VH), Gaussian 3x3
     RGB L* (before CLAHE) -> dL = L*(T1) - L*(T0), Gaussian 3x3              -> change-stack branch
  3. Multi-Otsu masks on each change image (both directions) -> morphology ->
     geometric features; GLCM texture on L* at T0/T1; SAR change statistics;
     terrain statistics                                                         -> handcrafted vector

NIR, red-edge and SWIR bands are never read here: the label is computed from NDVI (B4, B8),
so giving NIR to the model would let it read the answer.

Variants (for the ablation study) switch single steps off:
  base, nolee (A1), nomorph (A2), noclahe (A5 and the deep-only baseline B2), nored (A7).
"""
import numpy as np

from . import dip
from .io import band_index

VARIANTS = {
    "base":    {"lee": True,  "morph": True,  "clahe": True,  "red": True},
    "nolee":   {"lee": False, "morph": True,  "clahe": True,  "red": True},
    "nomorph": {"lee": True,  "morph": False, "clahe": True,  "red": True},
    "noclahe": {"lee": True,  "morph": True,  "clahe": False, "red": True},
    "nored":   {"lee": True,  "morph": True,  "clahe": True,  "red": False},
}


def model_rgb(s2, cfg):
    """Stage 1 helper: (H, W, 3) reflectance from the model bands only (red, green, blue).
    Only this array is passed to Stage 2, so NIR / red-edge / SWIR can never reach the model."""
    mb = cfg["s2"]["model_bands"]
    return np.stack([s2[band_index(cfg, "s2", mb[c])] for c in ("red", "green", "blue")], -1)


def _rgb(p, key, use_red=True):
    """A7 (no red band) replaces red with green."""
    x = p[key]
    if not use_red:
        x = np.stack([x[..., 1], x[..., 1], x[..., 2]], -1)
    return x


def global_stats(patches, cfg):
    """Dataset-level constants computed from the images only (no labels):
    Lee looks per polarisation, the L* range used to quantise GLCM, and the dataset-wide median
    of every change image. Subtracting that median is a relative radiometric normalisation: it
    removes region-wide shifts between the two dates (e.g. a drier year) so that Otsu
    thresholds respond to local change only."""
    vmax = cfg["dip"]["vmax"]
    win = cfg["dip"]["lee"]["window"]
    looks = {}
    if cfg["s1"]["enabled"]:
        for bi, name in enumerate(cfg["s1"]["bands"]):
            est = [dip.estimate_looks(dip.db_to_linear(p[k][bi]), win)
                   for p in patches for k in ("s1_T0", "s1_T1")]
            looks[name] = float(np.nanmedian(est))
    lvals, dl = [], []
    dsar = {n.lower(): [] for n in cfg["s1"]["bands"]} if cfg["s1"]["enabled"] else {}
    for p in patches:
        L = [dip.lightness(dip.scale_reflectance(_rgb(p, k), vmax)) for k in ("rgb_T0", "rgb_T1")]
        lvals += [L[0][p["valid"]], L[1][p["valid"]]]
        dl.append((L[1] - L[0])[p["valid"]])
        for bi, n in enumerate(dsar):
            d = dip.log_ratio_db(dip.db_to_linear(p["s1_T1"][bi]), dip.db_to_linear(p["s1_T0"][bi]))
            dsar[n].append(d[p["valid"]])
    lo, hi = np.percentile(np.concatenate(lvals), [1, 99])
    allc = {"lum": np.concatenate(dl), **{n: np.concatenate(v) for n, v in dsar.items()}}
    med = {n: float(np.median(v)) for n, v in allc.items()}
    noise = {n: float(1.4826 * np.median(np.abs(v - med[n]))) for n, v in allc.items()}
    return {"looks": looks, "lum_range": [float(lo), float(hi)], "change_median": med,
            "change_noise_sd": noise}


def otsu_floor(cfg, stats, name):
    """tau_floor: fixed value from config, or 'auto' = k x dataset-wide robust SD of that change image."""
    o = cfg["dip"]["otsu"]
    v = o["floor_lum"] if name == "lum" else o["floor_sar_db"]
    if v == "auto":
        return o.get("floor_k", 2.0) * stats["change_noise_sd"][name]
    return float(v)


def process_patch(p, cfg, stats, flags):
    d = cfg["dip"]
    vmax, sig = d["vmax"], d["gauss_sigma"]
    out = {"feat": {}}

    # ---- 1. optical images
    rgb = [dip.scale_reflectance(_rgb(p, k, flags["red"]), vmax) for k in ("rgb_T0", "rgb_T1")]
    L = [dip.lightness(x) for x in rgb]                          # before CLAHE: comparable over time
    if flags["clahe"]:
        rgb = [dip.clahe_rgb(x, d["clahe"]["clip_limit"], d["clahe"]["grid"]) for x in rgb]
    out["rgb_T0"], out["rgb_T1"] = rgb

    # ---- 2. change images
    changes = {}
    dL = dip.gauss3(L[1] - L[0] - stats["change_median"]["lum"], sig)
    changes["lum"] = (dL, otsu_floor(cfg, stats, "lum"))
    out["quality"] = {}
    if cfg["s1"]["enabled"]:
        for bi, name in enumerate(cfg["s1"]["bands"]):
            r0 = dip.db_to_linear(p["s1_T0"][bi])
            r1 = dip.db_to_linear(p["s1_T1"][bi])
            if flags["lee"]:
                lk = stats["looks"][name] if d["lee"]["looks"] == "auto" else d["lee"]["looks"]
                f0 = dip.lee_filter(r0, d["lee"]["window"], lk)
                f1 = dip.lee_filter(r1, d["lee"]["window"], lk)
                out["quality"][f"enl_raw_{name}"] = dip.enl(r0)
                out["quality"][f"enl_lee_{name}"] = dip.enl(f0)
                out["quality"][f"ssi_{name}"] = dip.ssi(f0, r0)
            else:
                f0, f1 = r0, r1
            dsar = dip.gauss3(dip.log_ratio_db(f1, f0) - stats["change_median"][name.lower()], sig)
            changes[name.lower()] = (dsar, otsu_floor(cfg, stats, name.lower()))
    order = [n.lower() for n in cfg["s1"]["bands"]] if cfg["s1"]["enabled"] else []
    order += ["lum"]
    out["change_stack"] = np.stack([changes[k][0] for k in order]).astype(np.float32)
    out["change_names"] = order

    # ---- 3a. Otsu + morphology features
    m = d["morph"]
    ref_mask = np.zeros(dL.shape, bool)
    for name in order:
        delta, floor = changes[name]
        for dname, direction in (("neg", -1), ("pos", +1)):
            mod, sev, (t1, t2) = dip.otsu_change_masks(delta, direction, floor)
            if flags["morph"]:
                mod_c = dip.clean_mask(mod, m["open_size"], m["close_size"], m["min_area"])
                sev_c = dip.clean_mask(sev, m["open_size"], m["close_size"], m["min_area"])
                out["quality"][f"dice_{name}_{dname}"] = dip.dice(mod, mod_c)
            else:
                mod_c, sev_c = mod, sev
            if name == "lum":                 # optical change mask: reference for Grad-CAM (RGB branch)
                ref_mask |= mod_c
            for k, v in dip.mask_features(mod_c).items():
                out["feat"][f"morph_{name}_{dname}_{k}"] = v
            out["feat"][f"morph_{name}_{dname}_severe_frac"] = float(sev_c.mean())
    out["ref_mask"] = ref_mask

    # ---- 3b. GLCM texture on L* (PDF Sec. 3.6; L* instead of NIR to avoid label leakage)
    g = d["glcm"]
    lo, hi = stats["lum_range"]
    t0 = dip.glcm_features(L[0], lo, hi, g["levels"], g["distances"], g["angles_deg"])
    t1 = dip.glcm_features(L[1], lo, hi, g["levels"], g["distances"], g["angles_deg"])
    for k in t0:
        out["feat"][f"glcm_T0_{k}"] = t0[k]
        out["feat"][f"glcm_T1_{k}"] = t1[k]
        out["feat"][f"glcm_d_{k}"] = t1[k] - t0[k]

    # ---- 3c. change statistics
    for name in order:
        x = changes[name][0][p["valid"]]
        pre = "lum" if name == "lum" else f"sar_{name}"
        out["feat"][f"{pre}_mean"] = float(x.mean())
        out["feat"][f"{pre}_std"] = float(x.std())
        out["feat"][f"{pre}_p10"] = float(np.percentile(x, 10))
        out["feat"][f"{pre}_p90"] = float(np.percentile(x, 90))

    # ---- 3d. terrain
    if cfg["dem"]["enabled"]:
        out["feat"]["dem_elev_mean"] = float(p["dem"][0].mean())
        out["feat"]["dem_slope_mean"] = float(p["dem"][1].mean())
        out["feat"]["dem_slope_std"] = float(p["dem"][1].std())
    return out


def feature_groups(columns):
    """Column groups that ablations drop from the handcrafted vector."""
    return {
        "glcm": [c for c in columns if c.startswith("glcm_")],
        "radar": [c for c in columns if c.startswith("sar_") or c.startswith("morph_vv")
                  or c.startswith("morph_vh")],
        "dem": [c for c in columns if c.startswith("dem_")],
    }
