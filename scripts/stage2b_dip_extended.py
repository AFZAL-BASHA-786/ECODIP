"""STAGE 2b - EXTENDED DIP FEATURES AND FIGURE GALLERY
Computes seven more families of classical image-processing features (edges, FFT, local binary
patterns, Gabor filters, SSIM, CIELAB colour change, histogram measures; see
src/ecodip/dip_extra.py) and draws a gallery that shows every DIP step on example patches.

Needs Stage 1 and Stage 2. Takes about a minute.

Usage:  python scripts/stage2b_dip_extended.py --config configs/kanha.yaml
Outputs (outputs/<name>/stage2_preprocessing/):
    features_extended.csv    one row per patch, 47 extra features
    gallery/<class>_<n>_*.png  DIP step figures for example patches of every class
"""
import argparse
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from ecodip import dip, dip_extra as dx
from ecodip.common import load_config, load_json, log, stage_dir
from ecodip.features import otsu_floor


def _show(ax, im, title, cmap=None, sym=False, **kw):
    if sym:
        v = np.percentile(np.abs(im), 99) + 1e-6
        kw.update(vmin=-v, vmax=v)
    ax.imshow(im, cmap=cmap, **kw)
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def gallery(pid, cls, p, cfg, stats, out):
    d = cfg["dip"]
    lo, hi = stats["lum_range"]
    raw = [dip.scale_reflectance(p[k], d["vmax"]) for k in ("rgb_T0", "rgb_T1")]
    eq = [dip.clahe_rgb(x, d["clahe"]["clip_limit"], d["clahe"]["grid"]) for x in raw]
    L = [dip.lightness(x) for x in raw]
    Leq = [dip.lightness(x) for x in eq]
    u = [dx.unit(x, lo, hi) for x in L]
    tag = f"{cls}_{pid}"

    # ---- 1. point operations: scaling, CLAHE, histograms
    fig, axs = plt.subplots(2, 3, figsize=(9, 5.6))
    _show(axs[0, 0], raw[0], "T0: reflectance scaling")
    _show(axs[0, 1], eq[0], "T0: after CLAHE on L*")
    _show(axs[1, 0], raw[1], "T1: reflectance scaling")
    _show(axs[1, 1], eq[1], "T1: after CLAHE on L*")
    for ax, a, b, t in ((axs[0, 2], L[0], Leq[0], "T0"), (axs[1, 2], L[1], Leq[1], "T1")):
        bins = np.linspace(0, 100, 51)
        ax.hist(a.ravel(), bins=bins, alpha=0.6, color="#555555", label="before CLAHE")
        ax.hist(b.ravel(), bins=bins, alpha=0.6, color="#3b6e8f", label="after CLAHE")
        ax.set_title(f"{t}: histogram of L*", fontsize=8)
        ax.set_xlabel("L*", fontsize=7)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=7)
    fig.suptitle(f"{tag}: point operations (contrast)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_1_contrast.png", dpi=130)
    plt.close(fig)

    # ---- 2. speckle filtering and radar change
    if p.get("s1_T0") is not None:
        name = cfg["s1"]["bands"][0]
        lk = stats["looks"][name]
        r0, r1 = dip.db_to_linear(p["s1_T0"][0]), dip.db_to_linear(p["s1_T1"][0])
        f0, f1 = dip.lee_filter(r0, d["lee"]["window"], lk), dip.lee_filter(r1, d["lee"]["window"], lk)
        fig, axs = plt.subplots(2, 3, figsize=(9, 5.6))
        db = lambda x: 10 * np.log10(np.maximum(x, 1e-6))
        vmin, vmax = np.percentile(db(r0), [1, 99])
        _show(axs[0, 0], db(r0), f"{name} T0 raw (dB)", "gray", vmin=vmin, vmax=vmax)
        _show(axs[0, 1], db(f0), f"{name} T0 after Lee filter", "gray", vmin=vmin, vmax=vmax)
        _show(axs[0, 2], db(r0) - db(f0), "removed speckle (raw - Lee)", "RdBu", sym=True)
        _show(axs[1, 0], dip.log_ratio_db(r1, r0), "log-ratio change, raw", "RdBu", sym=True)
        _show(axs[1, 1], dip.log_ratio_db(f1, f0), "log-ratio change, Lee", "RdBu", sym=True)
        _show(axs[1, 2], dip.gauss3(dip.log_ratio_db(f1, f0) - stats["change_median"][name.lower()],
                                    d["gauss_sigma"]), "normalised + Gaussian 3x3", "RdBu", sym=True)
        fig.suptitle(f"{tag}: radar speckle filtering (ENL {dip.enl(r0):.0f} -> {dip.enl(f0):.0f}) "
                     "and change detection", fontsize=9)
        fig.tight_layout()
        fig.savefig(out / f"{tag}_2_radar.png", dpi=130)
        plt.close(fig)

    # ---- 3. thresholding and morphology on the optical change image
    dL = dip.gauss3(L[1] - L[0] - stats["change_median"]["lum"], d["gauss_sigma"])
    floor = otsu_floor(cfg, stats, "lum")
    direction = 1 if (dL > 0).sum() >= (dL < 0).sum() else -1
    best = None
    for dr in (direction, -direction):                       # show the direction with the larger mask
        mod, sev, (t1, t2) = dip.otsu_change_masks(dL, dr, floor)
        if best is None or mod.sum() > best[1].sum():
            best = (dr, mod, sev, t1, t2)
    dr, mod, sev, t1, t2 = best
    m = d["morph"]
    opened = ndi.binary_opening(mod, structure=dip.ellipse(m["open_size"]))
    pad = m["close_size"]
    closed = ndi.binary_closing(np.pad(opened, pad, mode="edge"),
                                structure=dip.ellipse(m["close_size"]))[pad:-pad, pad:-pad]
    filled = dip.fill_holes_reconstruction(closed)
    final = dip.remove_small(filled, m["min_area"])
    fig, axs = plt.subplots(2, 4, figsize=(11.5, 5.8))
    _show(axs[0, 0], dL, "change in L* (normalised, smoothed)", "RdBu", sym=True)
    mag = np.maximum(dr * dL, 0).ravel()
    ax = axs[0, 1]
    ax.hist(mag[mag > 0], bins=40, color="#7a7a7a")
    for t, c, lab_ in ((floor, "#c07a3a", "noise floor"), (t1, "#3b6e8f", "Otsu t1"), (t2, "#b04030", "Otsu t2")):
        if np.isfinite(t):
            ax.axvline(t, color=c, lw=1.2, label=lab_)
    ax.set_title(("brightening" if dr > 0 else "darkening") + " magnitude: histogram", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.legend(fontsize=7)
    _show(axs[0, 2], mod, "multi-Otsu: moderate change", "gray")
    _show(axs[0, 3], sev, "multi-Otsu: severe change", "gray")
    _show(axs[1, 0], opened, f"opening ({m['open_size']} px)", "gray")
    _show(axs[1, 1], closed, f"closing ({m['close_size']} px)", "gray")
    _show(axs[1, 2], filled, "holes filled by reconstruction", "gray")
    _show(axs[1, 3], final, f"small objects removed (< {m['min_area']} px)", "gray")
    fig.suptitle(f"{tag}: thresholding and morphology (Dice raw vs cleaned {dip.dice(mod, final):.2f})", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_3_threshold_morphology.png", dpi=130)
    plt.close(fig)

    # ---- 4. edges, frequency domain, texture
    fig, axs = plt.subplots(2, 5, figsize=(13.5, 5.6))
    for r, t in enumerate(("T0", "T1")):
        P, _ = dx.power_spectrum(u[r])
        g = cv2.filter2D(u[r], cv2.CV_32F, dx._GABOR[(4.0, 0)], borderType=cv2.BORDER_REFLECT)
        _show(axs[r, 0], dx.sobel_magnitude(u[r]), f"{t}: Sobel gradient magnitude", "magma")
        _show(axs[r, 1], dx.canny_edges(u[r]), f"{t}: Canny edges", "gray")
        _show(axs[r, 2], np.log10(P + 1e-9), f"{t}: log power spectrum (FFT)", "viridis")
        _show(axs[r, 3], dx.lbp_map(u[r]), f"{t}: local binary patterns", "tab10")
        _show(axs[r, 4], g, f"{t}: Gabor response (4 px, 0 deg)", "RdBu", sym=True)
    fig.suptitle(f"{tag}: edges, frequency domain and texture on L*", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_4_edges_fft_texture.png", dpi=130)
    plt.close(fig)

    # ---- 5. comparing the two dates
    _, smap = dx.ssim_features(u[0], u[1])
    _, dE = dx.lab_change(raw[0], raw[1])
    da = dx.lab(raw[1])[..., 1] - dx.lab(raw[0])[..., 1]
    fig, axs = plt.subplots(1, 5, figsize=(13.5, 3.1))
    _show(axs[0], raw[0], "T0")
    _show(axs[1], raw[1], "T1")
    _show(axs[2], smap, "SSIM map (dark = changed)", "gray", vmin=0, vmax=1)
    _show(axs[3], dE, "colour difference Delta E", "magma")
    _show(axs[4], da, "change in a* (green < 0 < red)", "PiYG_r", sym=True)
    fig.suptitle(f"{tag}: comparing the two dates", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / f"{tag}_5_two_dates.png", dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/kanha.yaml")
    ap.add_argument("--examples", type=int, default=2, help="gallery patches per class")
    a = ap.parse_args()
    cfg = load_config(a.config)
    s1 = stage_dir(cfg, "stage1_input")
    out = stage_dir(cfg, "stage2_preprocessing")
    with open(s1 / "inputs.pkl", "rb") as f:
        store = pickle.load(f)
    labels = pd.read_csv(s1 / "labels.csv")
    stats = load_json(out / "global_stats.json")

    rows = [{"patch_id": pid, **dx.extended_features(store[pid], cfg, stats)} for pid in labels["patch_id"]]
    df = pd.DataFrame(rows)
    df.to_csv(out / "features_extended.csv", index=False)
    log(f"[1] extended DIP features: {len(df)} patches, {df.shape[1] - 1} features -> features_extended.csv")
    fam = {name: sum(c.startswith(pre) for c in df.columns) for name, pre in dx.EXTENDED_FAMILIES.items()}
    log(f"    per family: {fam}")

    g = out / "gallery"
    g.mkdir(exist_ok=True)
    med = labels["d_ndvi"].median()
    for cls in cfg["labels"]["classes"]:
        sub = labels[labels.label == cls].copy()
        if not len(sub):
            continue
        sub["dist"] = (sub["d_ndvi"] - med).abs()
        # clear examples: strongest change for decline / growth, least change for stable
        sub = sub.sort_values("dist", ascending=(cls == cfg["labels"]["classes"][1]))
        for n, pid in enumerate(sub["patch_id"].head(a.examples)):
            gallery(pid, f"{cls}{n + 1}", store[pid], cfg, stats, g)
    log(f"[2] DIP gallery written to {g}")
    log("Stage 2b done.")


if __name__ == "__main__":
    main()
