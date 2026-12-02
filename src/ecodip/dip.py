"""Stage 2 - Classical DIP operations (taken from the project proposal, download.pdf, Sec. 3).

All functions work on native-resolution arrays (no padding).
    Sec. 3.1  fixed reflectance scaling, CLAHE on CIELAB L*
    Sec. 3.2  Lee (MMSE) speckle filter, log-ratio change
    Sec. 3.3  3x3 Gaussian smoothing of change rasters
    Sec. 3.4  Multi-Otsu thresholding with a physical noise floor
    Sec. 3.5  opening, closing, reconstruction by dilation, connected components
    Sec. 3.6  GLCM energy (ASM), contrast, homogeneity, entropy
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.filters import threshold_multiotsu
from skimage.measure import label as cc_label, regionprops
from skimage.morphology import reconstruction

EPS = 1e-6


# ---------------------------------------------------------------- 3.1 point operations
def scale_reflectance(rgb, vmax):
    """PDF Eq. 1: I_norm = clip(I_raw / vmax, 0, 1) * 255. rgb: (H, W, 3) reflectance."""
    return (np.clip(rgb / vmax, 0, 1) * 255).astype(np.uint8)


def lightness(rgb_u8):
    """CIELAB L* in [0, 100] from an 8-bit RGB image."""
    lab = cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)
    return lab[..., 0]


def clahe_rgb(rgb_u8, clip_limit=2.0, grid=8):
    """CLAHE on the L* channel only, so colours are not distorted."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    lab[..., 0] = clahe.apply(lab[..., 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)


# ---------------------------------------------------------------- 3.2 SAR speckle
def db_to_linear(db):
    return np.power(10.0, db / 10.0)


def local_stats(img, win):
    m = ndi.uniform_filter(img, win, mode="reflect")
    m2 = ndi.uniform_filter(img * img, win, mode="reflect")
    return m, np.maximum(m2 - m * m, 0.0)


def estimate_looks(img, win=5, q=0.10):
    """Equivalent number of looks from the most homogeneous windows (lowest q of CV^2)."""
    m, v = local_stats(img, win)
    cv2_ = (v / np.maximum(m * m, EPS)).ravel()
    cv2_ = cv2_[np.isfinite(cv2_) & (cv2_ > 0)]
    if cv2_.size == 0:
        return np.nan
    thr = np.quantile(cv2_, q)
    return float(1.0 / np.median(cv2_[cv2_ <= thr]))


def lee_filter(img, win=5, looks=4.4):
    """PDF Eq. 2-3. img in LINEAR intensity.
    W = (var_I - mean_I^2 * s_n^2) / (var_I * (1 + s_n^2)),  s_n^2 = 1/L, clipped to [0, 1].
    Homogeneous canopy -> W -> 0 (local mean); edges -> W -> 1 (pixel kept)."""
    m, v = local_stats(img, win)
    s2n = 1.0 / looks
    w = (v - m * m * s2n) / np.maximum(v * (1.0 + s2n), EPS)
    w = np.clip(w, 0.0, 1.0)
    return m + w * (img - m)


def log_ratio_db(r1, r0):
    """PDF Eq. 4: dSAR_dB = 10 log10(R_T1 / R_T0)."""
    return 10.0 * np.log10(np.maximum(r1, EPS) / np.maximum(r0, EPS))


def enl(img):
    """Equivalent Number of Looks = mean^2 / var over the most homogeneous windows."""
    return estimate_looks(img)


def ssi(filtered, original):
    """Speckle Suppression Index = (std_f / mean_f) / (std_o / mean_o). < 1 means suppression."""
    return float((filtered.std() / max(filtered.mean(), EPS)) / (original.std() / max(original.mean(), EPS)))


# ---------------------------------------------------------------- 3.3 smoothing
def gauss3(img, sigma=1.0):
    return cv2.GaussianBlur(img.astype(np.float32), (3, 3), sigma)


# ---------------------------------------------------------------- 3.4 Multi-Otsu
def otsu_change_masks(delta, direction, floor):
    """direction=-1 isolates negative change (PDF: D- = max(-D, 0)); +1 isolates positive change.
    Two Multi-Otsu thresholds split moderate (t1) and severe (t2) change; both are raised to at
    least the physical noise floor tau_floor so stable patches give empty masks."""
    mag = np.maximum(direction * delta, 0.0)
    vals = mag.ravel()
    if np.unique(np.round(vals, 4)).size < 4:
        t1 = t2 = np.inf
    else:
        t1, t2 = threshold_multiotsu(vals, classes=3)
    t1, t2 = max(t1, floor), max(t2, floor)
    return mag > t1, mag > t2, (float(t1), float(t2))


# ---------------------------------------------------------------- 3.5 morphology
def ellipse(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)).astype(bool)


def fill_holes_reconstruction(b):
    """Reconstruction by dilation (PDF Eq. 8): grow a border marker inside the background;
    background pixels it cannot reach are interior voids and are filled. Perimeter unchanged."""
    bg = (~b).astype(np.uint8)
    marker = np.zeros_like(bg)
    marker[0, :], marker[-1, :], marker[:, 0], marker[:, -1] = bg[0, :], bg[-1, :], bg[:, 0], bg[:, -1]
    reached = reconstruction(marker, bg, method="dilation").astype(bool)
    return ~reached


def remove_small(b, min_area):
    lab = cc_label(b, connectivity=2)
    if lab.max() == 0:
        return b
    sizes = np.bincount(lab.ravel())
    keep = sizes >= min_area
    keep[0] = False
    return keep[lab]


def clean_mask(b, open_size=3, close_size=5, min_area=20):
    """Opening (S3) -> closing (S5) -> reconstruction hole fill -> drop components < min_area."""
    b = ndi.binary_opening(b, structure=ellipse(open_size))
    pad = close_size
    bp = np.pad(b, pad, mode="edge")              # avoid an artificial empty frame at the border
    b = ndi.binary_closing(bp, structure=ellipse(close_size))[pad:-pad, pad:-pad]
    b = fill_holes_reconstruction(b)
    return remove_small(b, min_area)


def mask_features(b):
    """Geometric profile of a binary change mask (PDF Sec. 3.5 item 4)."""
    n = b.size
    lab = cc_label(b, connectivity=2)
    props = regionprops(lab)
    area = float(b.sum())
    if not props:
        return {"area_frac": 0.0, "n_comp": 0.0, "perim_density": 0.0,
                "solidity": 0.0, "largest_frac": 0.0, "grad_frac": 0.0}
    areas = np.array([p.area for p in props], float)
    solid = np.array([p.solidity for p in props], float)
    perim = float(sum(p.perimeter for p in props))
    se = ellipse(3)
    grad = ndi.binary_dilation(b, se) & ~ndi.binary_erosion(b, se)   # morphological gradient
    return {"area_frac": area / n, "n_comp": float(len(props)),
            "perim_density": perim / max(area, 1.0),
            "solidity": float((areas * solid).sum() / areas.sum()),
            "largest_frac": float(areas.max() / n), "grad_frac": float(grad.sum() / n)}


def dice(a, b):
    s = a.sum() + b.sum()
    return 1.0 if s == 0 else float(2.0 * (a & b).sum() / s)


# ---------------------------------------------------------------- 3.6 GLCM
def quantize(img, lo, hi, levels):
    q = np.floor((np.clip(img, lo, hi) - lo) / max(hi - lo, EPS) * levels)
    return np.clip(q, 0, levels - 1).astype(np.int64)


def glcm(q, levels, d, theta_deg):
    """Symmetric, normalised co-occurrence matrix P(i, j | d, theta)."""
    t = np.deg2rad(theta_deg)
    dy, dx = int(round(-d * np.sin(t))), int(round(d * np.cos(t)))
    h, w = q.shape
    y0, y1 = max(0, -dy), min(h, h - dy)
    x0, x1 = max(0, -dx), min(w, w - dx)
    a = q[y0:y1, x0:x1].ravel()
    b = q[y0 + dy:y1 + dy, x0 + dx:x1 + dx].ravel()
    P = np.zeros((levels, levels), np.float64)
    np.add.at(P, (a, b), 1)
    P = P + P.T
    return P / max(P.sum(), EPS)


def glcm_props(P):
    """PDF Eq. 9-12."""
    i, j = np.indices(P.shape)
    nz = P[P > 0]
    return {"energy": float((P ** 2).sum()),
            "contrast": float((np.abs(i - j) ** 2 * P).sum()),
            "homogeneity": float((P / (1.0 + np.abs(i - j))).sum()),
            "entropy": float(-(nz * np.log2(nz)).sum())}


def glcm_features(img, lo, hi, levels, distances, angles):
    """Average over angles for each distance -> {prop_d: value}."""
    q = quantize(img, lo, hi, levels)
    out = {}
    for d in distances:
        acc = {}
        for a in angles:
            for k, v in glcm_props(glcm(q, levels, d, a)).items():
                acc.setdefault(k, []).append(v)
        for k, v in acc.items():
            out[f"{k}_d{d}"] = float(np.mean(v))
    return out
