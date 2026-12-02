"""Stage 2b - Extended classical DIP features (beyond the project proposal).

Seven more families of image-processing measurements, all computed from the model-side inputs
only (RGB at T0 and T1; no NIR), on the CIELAB lightness L* unless stated otherwise:

    x_edge_   spatial filtering: Sobel gradient magnitude, Canny edge density, Laplacian variance
    x_fft_    frequency domain: share of spectral power at high frequencies, spectral centroid
    x_lbp_    local binary patterns (uniform, 8 neighbours, radius 1): histogram change
    x_gabor_  Gabor filter bank (2 wavelengths x 4 orientations): texture energy
    x_ssim_   structural similarity (SSIM) and correlation between the T0 and T1 images
    x_lab_    colour change in CIELAB: shift along a* (green-red) and b* (blue-yellow), Delta E
    x_hist_   histogram measures: entropy, skewness, Bhattacharyya and Wasserstein distance

Each family is measured at T0 and T1 and as a change (T1 - T0), so the classifier sees both the
state and the change. The helper functions that return maps are also used for the figure gallery.
"""
import cv2
import numpy as np
from scipy.stats import skew, wasserstein_distance
from skimage.feature import local_binary_pattern
from skimage.metrics import structural_similarity

from . import dip

EPS = 1e-9
GABOR_WAVELENGTHS = (4.0, 8.0)          # pixels (40 m and 80 m on the ground)
GABOR_ANGLES = (0, 45, 90, 135)
HIGH_FREQ = 0.15                        # cycles / pixel: structure finer than about 7 pixels (70 m)


def unit(L, lo, hi):
    """L* scaled to [0, 1] with the fixed dataset range, so T0 and T1 stay comparable."""
    return np.clip((L - lo) / max(hi - lo, EPS), 0, 1).astype(np.float32)


# ---------------------------------------------------------------- edges (spatial filtering)
def sobel_magnitude(u):
    gx = cv2.Sobel(u, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(u, cv2.CV_32F, 0, 1, ksize=3)
    return np.sqrt(gx * gx + gy * gy)


def canny_edges(u, low=40, high=120):
    g = cv2.GaussianBlur((u * 255).astype(np.uint8), (5, 5), 1.0)
    return cv2.Canny(g, low, high) > 0


def edge_features(u):
    lap = cv2.Laplacian(u, cv2.CV_32F, ksize=3)
    return {"sobel_mean": float(sobel_magnitude(u).mean()), "canny_density": float(canny_edges(u).mean()),
            "laplacian_var": float(lap.var())}


# ---------------------------------------------------------------- frequency domain
def power_spectrum(u):
    """Centred 2-D power spectrum of the mean-removed, Hann-windowed image, and the radial
    frequency (cycles / pixel) of every coefficient."""
    h, w = u.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    F = np.fft.fftshift(np.fft.fft2((u - u.mean()) * win))
    P = np.abs(F) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(h))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(w))[None, :]
    return P, np.sqrt(fx * fx + fy * fy)


def fft_features(u):
    P, r = power_spectrum(u)
    tot = P.sum() + EPS
    return {"highfreq_share": float(P[r > HIGH_FREQ].sum() / tot), "centroid": float((r * P).sum() / tot),
            "log_power": float(np.log10(tot))}


# ---------------------------------------------------------------- local binary patterns
def lbp_map(u):
    return local_binary_pattern((u * 255).astype(np.uint8), 8, 1, method="uniform")


def lbp_hist(u):
    h = np.bincount(lbp_map(u).astype(int).ravel(), minlength=10)[:10].astype(float)
    return h / max(h.sum(), 1.0)


# ---------------------------------------------------------------- Gabor filter bank
def gabor_kernels():
    ks = {}
    for lam in GABOR_WAVELENGTHS:
        for a in GABOR_ANGLES:
            k = cv2.getGaborKernel((11, 11), sigma=0.5 * lam, theta=np.deg2rad(a), lambd=lam, gamma=0.7, psi=0,
                                   ktype=cv2.CV_32F)
            ks[(lam, a)] = k - k.mean()            # zero mean: flat areas give no response
    return ks


_GABOR = gabor_kernels()


def gabor_energy(u):
    """Mean squared response per wavelength, averaged over the four orientations."""
    out = {}
    for lam in GABOR_WAVELENGTHS:
        e = [float((cv2.filter2D(u, cv2.CV_32F, _GABOR[(lam, a)], borderType=cv2.BORDER_REFLECT) ** 2).mean())
             for a in GABOR_ANGLES]
        out[lam] = float(np.mean(e))
    return out


# ---------------------------------------------------------------- similarity of the two dates
def ssim_features(u0, u1):
    win = 7 if min(u0.shape) >= 7 else 3
    mean, smap = structural_similarity(u0, u1, data_range=1.0, win_size=win, full=True)
    c = np.corrcoef(u0.ravel(), u1.ravel())[0, 1] if u0.std() > 0 and u1.std() > 0 else 0.0
    return {"mean": float(mean), "low_frac": float((smap < 0.5).mean()), "correlation": float(c)}, smap


# ---------------------------------------------------------------- colour change in CIELAB
def lab(rgb_u8):
    return cv2.cvtColor(rgb_u8.astype(np.float32) / 255.0, cv2.COLOR_RGB2LAB)


def lab_change(rgb0_u8, rgb1_u8):
    d = lab(rgb1_u8) - lab(rgb0_u8)
    dE = np.sqrt((d ** 2).sum(-1))                  # CIE76 colour difference
    return {"da_mean": float(d[..., 1].mean()), "da_std": float(d[..., 1].std()),
            "db_mean": float(d[..., 2].mean()), "db_std": float(d[..., 2].std()),
            "dE_mean": float(dE.mean()), "dE_p90": float(np.percentile(dE, 90))}, dE


# ---------------------------------------------------------------- histogram measures
def hist32(u):
    h = np.histogram(u, bins=32, range=(0, 1))[0].astype(float)
    return h / max(h.sum(), 1.0)


def entropy(p):
    nz = p[p > 0]
    return float(-(nz * np.log2(nz)).sum())


# ---------------------------------------------------------------- all families for one patch
def extended_features(p, cfg, stats):
    """p: one entry of inputs.pkl (rgb_T0, rgb_T1 reflectance). Returns {feature: value}."""
    vmax = cfg["dip"]["vmax"]
    lo, hi = stats["lum_range"]
    rgb = [dip.scale_reflectance(p[k], vmax) for k in ("rgb_T0", "rgb_T1")]
    u = [unit(dip.lightness(x), lo, hi) for x in rgb]
    f = {}

    e = [edge_features(x) for x in u]
    for k in e[0]:
        f[f"x_edge_{k}_T0"], f[f"x_edge_{k}_T1"] = e[0][k], e[1][k]
        f[f"x_edge_{k}_d"] = e[1][k] - e[0][k]

    s = [fft_features(x) for x in u]
    for k in s[0]:
        f[f"x_fft_{k}_T0"], f[f"x_fft_{k}_T1"] = s[0][k], s[1][k]
        f[f"x_fft_{k}_d"] = s[1][k] - s[0][k]

    h0, h1 = lbp_hist(u[0]), lbp_hist(u[1])
    for i in range(10):
        f[f"x_lbp_d_bin{i}"] = float(h1[i] - h0[i])
    f["x_lbp_chi2"] = float(0.5 * ((h1 - h0) ** 2 / (h1 + h0 + EPS)).sum())

    g0, g1 = gabor_energy(u[0]), gabor_energy(u[1])
    for lam in GABOR_WAVELENGTHS:
        n = f"x_gabor_w{int(lam)}"
        f[f"{n}_T0"], f[f"{n}_T1"] = np.log10(g0[lam] + EPS), np.log10(g1[lam] + EPS)
        f[f"{n}_d"] = f[f"{n}_T1"] - f[f"{n}_T0"]

    for k, v in ssim_features(u[0], u[1])[0].items():
        f[f"x_ssim_{k}"] = v

    for k, v in lab_change(rgb[0], rgb[1])[0].items():
        f[f"x_lab_{k}"] = v

    p0, p1 = hist32(u[0]), hist32(u[1])
    f["x_hist_entropy_T0"], f["x_hist_entropy_T1"] = entropy(p0), entropy(p1)
    f["x_hist_entropy_d"] = f["x_hist_entropy_T1"] - f["x_hist_entropy_T0"]
    f["x_hist_skew_d"] = float(skew(u[1].ravel()) - skew(u[0].ravel()))
    f["x_hist_bhattacharyya"] = float(-np.log(np.sqrt(p0 * p1).sum() + EPS))
    f["x_hist_wasserstein"] = float(wasserstein_distance(u[0].ravel(), u[1].ravel()))
    return {k: (float(v) if np.isfinite(v) else 0.0) for k, v in f.items()}


EXTENDED_FAMILIES = {
    "edges (Sobel, Canny, Laplacian)": "x_edge_",
    "frequency domain (FFT)": "x_fft_",
    "local binary patterns": "x_lbp_",
    "Gabor filter bank": "x_gabor_",
    "similarity of the two dates (SSIM)": "x_ssim_",
    "colour change in CIELAB": "x_lab_",
    "histogram measures": "x_hist_",
}
