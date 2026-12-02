"""Stage 3/4 - Training and cross-validated prediction for every run.

Every run is evaluated with the same spatial-block folds and seeds. For each fold the model is
trained on the training blocks, early-stopped on validation blocks carved from the training
side, and predicts the held-out test blocks. Pooling the test predictions of all folds gives one
out-of-fold prediction per patch.
"""
import pickle
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .common import log, set_seed, stage_dir
from .features import feature_groups
from .models import EcoDIPNet
from .splits import fold_indices

IMNET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
IMNET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# ------------------------------------------------------------------ data preparation
def pad_square_resize(img, size, interp=cv2.INTER_LINEAR):
    """Reflect-pad to a square (no artificial zero edges), then resize. Only for network input.
    img: (H, W) or (H, W, C). Returns resized image and geometry to undo it."""
    h, w = img.shape[:2]
    s = max(h, w)
    py, px = s - h, s - w
    top, left = py // 2, px // 2
    padded = cv2.copyMakeBorder(img, top, py - top, left, px - left, cv2.BORDER_REFLECT_101)
    out = cv2.resize(padded, (size, size), interpolation=interp)
    return out, {"h": h, "w": w, "s": s, "top": top, "left": left}


def unpad(map_sq, geom):
    """Map a (size, size) map back onto the native (h, w) grid."""
    m = cv2.resize(map_sq.astype(np.float32), (geom["s"], geom["s"]), interpolation=cv2.INTER_LINEAR)
    return m[geom["top"]:geom["top"] + geom["h"], geom["left"]:geom["left"] + geom["w"]]


_CACHE = {}


def load_variant(cfg, variant):
    if variant not in _CACHE:
        d = stage_dir(cfg, "stage2_preprocessing")
        with open(d / f"variant_{variant}.pkl", "rb") as f:
            _CACHE[variant] = pickle.load(f)
    return _CACHE[variant]


def build_arrays(cfg, variant, pids, run):
    """Tensors for the network: RGB pairs, change stack, handcrafted matrix."""
    key = (variant, tuple(run.get("drop_change", [])), tuple(run.get("drop_groups", [])),
           bool(run.get("extended", False)))
    if key in _CACHE:
        return _CACHE[key]
    V = load_variant(cfg, variant)
    S, C = cfg["model"]["input_size"], cfg["model"]["change_size"]
    names = V["change_names"]
    keep_ch = [i for i, n in enumerate(names) if n not in run.get("drop_change", [])]
    X0 = np.zeros((len(pids), 3, S, S), np.uint8)
    X1 = np.zeros_like(X0)
    CH = np.zeros((len(pids), len(keep_ch), C, C), np.float32)
    geoms = []
    for i, pid in enumerate(pids):
        r = V["patches"][pid]
        a, g = pad_square_resize(r["rgb_T0"], S)
        b, _ = pad_square_resize(r["rgb_T1"], S)
        X0[i], X1[i] = a.transpose(2, 0, 1), b.transpose(2, 0, 1)
        cs = r["change_stack"][keep_ch].transpose(1, 2, 0)
        c, _ = pad_square_resize(np.ascontiguousarray(cs), C)
        CH[i] = (c if c.ndim == 3 else c[..., None]).transpose(2, 0, 1)
        geoms.append(g)
    feats = V["features"].set_index("patch_id").loc[pids]
    drop = []
    groups = feature_groups(feats.columns)
    for gname in run.get("drop_groups", []):
        drop += groups[gname]
    feats = feats.drop(columns=drop)
    if run.get("extended"):                 # Stage 2b: edges, FFT, LBP, Gabor, SSIM, CIELAB, histogram
        fx = stage_dir(cfg, "stage2_preprocessing") / "features_extended.csv"
        if not fx.exists():
            raise SystemExit(f"{fx} is missing: run scripts/stage2b_dip_extended.py first")
        feats = feats.join(pd.read_csv(fx).set_index("patch_id").loc[pids])
    out = {"X0": X0, "X1": X1, "CH": CH, "H": feats.values.astype(np.float32),
           "feat_names": list(feats.columns), "geoms": geoms}
    _CACHE[key] = out
    return out


# ------------------------------------------------------------------ augmentation
def dihedral(t, k):
    """Apply one of 8 rotations/flips to a (C, H, W) tensor."""
    if k >= 4:
        t = torch.flip(t, dims=[-1])
    return torch.rot90(t, k % 4, dims=[-2, -1])


def to_float_rgb(x_u8):
    return ((x_u8.float() / 255.0) - IMNET_MEAN) / IMNET_STD


# ------------------------------------------------------------------ classical models
def run_classical(kind, cfg, data, y, folds_df, seed):
    n = len(y)
    proba = np.zeros((n, 3))
    for fold in sorted(folds_df["fold"].unique()):
        tr, va, te = fold_indices(folds_df, y, fold, cfg)
        trv = np.concatenate([tr, va])                      # no early stopping -> use val for training
        if kind == "majority":
            p = np.bincount(y[trv], minlength=3) / len(trv)
            proba[te] = np.eye(3)[np.argmax(p)]
            continue
        Xtr, Xte = np.nan_to_num(data["H"][trv]), np.nan_to_num(data["H"][te])
        sc = StandardScaler().fit(Xtr)
        if kind == "rf":
            m = RandomForestClassifier(n_estimators=500, class_weight="balanced_subsample",
                                       min_samples_leaf=2, random_state=seed, n_jobs=-1)
        else:
            m = SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced",
                    probability=True, random_state=seed)
        m.fit(sc.transform(Xtr), y[trv])
        pr = np.zeros((len(te), 3))
        if kind == "svm":   # Platt probabilities ignore class weights; use the weighted decision rule
            pr[np.arange(len(te)), m.predict(sc.transform(Xte))] = 1.0
        else:
            pr[:, m.classes_] = m.predict_proba(sc.transform(Xte))
        proba[te] = pr
    return proba, None


# ------------------------------------------------------------------ network
def _batches(idx, bs, shuffle, rng):
    idx = np.array(idx)
    if shuffle:
        rng.shuffle(idx)
    for i in range(0, len(idx), bs):
        yield idx[i:i + bs]


def get_device(cfg):
    """model.device in the config: 'cpu' (default) or 'auto' (use the GPU when PyTorch can see one)."""
    want = str(cfg["model"].get("device", "cpu")).lower()
    if want in ("auto", "cuda", "gpu") and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _forward(model, data, b, ch_mu, ch_sd, h_sc, augment, rng, return_maps=False):
    x0 = torch.from_numpy(data["X0"][b])
    x1 = torch.from_numpy(data["X1"][b])
    c = (torch.from_numpy(data["CH"][b]) - ch_mu) / ch_sd
    h = torch.from_numpy(np.nan_to_num(h_sc.transform(data["H"][b])).astype(np.float32)) \
        if data["H"].shape[1] else None
    if augment:
        ks = rng.integers(0, 8, len(b))
        x0 = torch.stack([dihedral(x0[i], k) for i, k in enumerate(ks)])
        x1 = torch.stack([dihedral(x1[i], k) for i, k in enumerate(ks)])
        c = torch.stack([dihedral(c[i], k) for i, k in enumerate(ks)])
    dev = next(model.parameters()).device
    return model(to_float_rgb(x0).to(dev), to_float_rgb(x1).to(dev), c.to(dev),
                 h.to(dev) if h is not None else None, return_maps=return_maps)


def run_network(run, cfg, data, y, folds_df, seed, want_cam=False):
    mc = cfg["model"]
    torch.set_num_threads(mc.get("threads", 8))
    dev = get_device(cfg)
    n = len(y)
    proba = np.zeros((n, 3))
    cams = {}
    history = []
    for fold in sorted(folds_df["fold"].unique()):
        set_seed(seed * 100 + fold)
        rng = np.random.default_rng(seed * 100 + fold)
        tr, va, te = fold_indices(folds_df, y, fold, cfg)
        ch = data["CH"][tr]
        ch_mu = torch.from_numpy(ch.mean((0, 2, 3))).view(1, -1, 1, 1)
        ch_sd = torch.from_numpy(ch.std((0, 2, 3)) + 1e-6).view(1, -1, 1, 1)
        h_sc = StandardScaler().fit(np.nan_to_num(data["H"][tr])) if data["H"].shape[1] else None
        model = EcoDIPNet(n_change=data["CH"].shape[1], n_hand=data["H"].shape[1],
                          use_rgb=run["rgb"], use_change=run["change"], use_hand=run["hand"],
                          freeze_until=mc["freeze_until"]).to(dev)
        head_params, bb_params = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            (bb_params if name.startswith("layer") else head_params).append(p)
        opt = torch.optim.AdamW([{"params": bb_params, "lr": mc["lr_backbone"]},
                                 {"params": head_params, "lr": mc["lr_head"]}],
                                weight_decay=mc["weight_decay"])
        cnt = np.bincount(y[tr], minlength=3).astype(float)
        wts = torch.tensor(cnt.sum() / (3 * np.maximum(cnt, 1)), dtype=torch.float32)
        crit = nn.CrossEntropyLoss(weight=wts.to(dev))
        best, best_state, bad = (-1, 1e9), None, 0
        for ep in range(mc["epochs"]):
            model.train()
            tl = 0.0
            for b in _batches(tr, mc["batch_size"], True, rng):
                opt.zero_grad()
                loss = crit(_forward(model, data, b, ch_mu, ch_sd, h_sc, True, rng),
                            torch.from_numpy(y[b]).long().to(dev))
                loss.backward()
                opt.step()
                tl += loss.item() * len(b)
            vp, vl = _predict(model, data, va, ch_mu, ch_sd, h_sc, y, crit)
            vf1 = f1_score(y[va], vp.argmax(1), average="macro", labels=[0, 1, 2], zero_division=0)
            history.append({"fold": fold, "epoch": ep, "train_loss": tl / len(tr), "val_loss": vl, "val_macro_f1": vf1})
            if (vf1, -vl) > (best[0], -best[1]):
                best, bad = (vf1, vl), 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= mc["patience"]:
                    break
        model.load_state_dict(best_state)
        proba[te], _ = _predict(model, data, te, ch_mu, ch_sd, h_sc, y, crit)
        log(f"      fold {fold}: best val macro-F1 {best[0]:.3f} (epochs run {ep + 1})")
        if want_cam and run["rgb"]:
            for i in te:
                cams[i] = grad_cam(model, data, i, ch_mu, ch_sd, h_sc, int(proba[i].argmax()))
    return proba, {"history": history, "cams": cams}


@torch.no_grad()
def _predict(model, data, idx, ch_mu, ch_sd, h_sc, y, crit):
    model.eval()
    out, loss = [], 0.0
    for b in _batches(idx, 32, False, None):
        lg = _forward(model, data, b, ch_mu, ch_sd, h_sc, False, None)
        loss += crit(lg, torch.from_numpy(y[b]).long().to(lg.device)).item() * len(b)
        out.append(F.softmax(lg, 1).cpu().numpy())
    return np.concatenate(out), loss / len(idx)


def grad_cam(model, data, i, ch_mu, ch_sd, h_sc, cls):
    """Grad-CAM on the last ResNet block, summed over the T0 and T1 branches, mapped to native grid."""
    model.eval()
    with torch.enable_grad():
        logits, (a0, a1) = _forward(model, data, np.array([i]), ch_mu, ch_sd, h_sc, False, None, return_maps=True)
        a0.retain_grad()
        a1.retain_grad()
        model.zero_grad()
        logits[0, cls].backward()
        cam = torch.zeros(a0.shape[-2:], device=a0.device)
        for a in (a0, a1):
            w = a.grad[0].mean((1, 2))
            cam += F.relu((w.view(-1, 1, 1) * a[0]).sum(0)).detach()
    cam = cam.cpu().numpy()
    S = data["X0"].shape[-1]
    cam = cv2.resize(cam, (S, S), interpolation=cv2.INTER_LINEAR)
    return unpad(cam, data["geoms"][i])


# ------------------------------------------------------------------ driver
def run_one(run_name, run, cfg, labels_df, folds_df, seed, out_dir, want_cam=False):
    """Run one configuration for one seed; writes <out_dir>/preds/<run>_seed<seed>.csv."""
    pred_dir = Path(out_dir) / "preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    f = pred_dir / f"{run_name}_seed{seed}.csv"
    if f.exists():
        log(f"   {run_name} seed {seed}: already done, skipping")
        return pd.read_csv(f)
    pids = labels_df["patch_id"].tolist()
    y = labels_df["y"].values.astype(int)
    log(f"   {run_name} seed {seed}")
    if run["kind"] in ("majority", "rf", "svm"):
        data = build_arrays(cfg, run.get("variant", "base"), pids, run) if run["kind"] != "majority" else None
        proba, extra = run_classical(run["kind"], cfg, data, y, folds_df, seed)
    else:
        data = build_arrays(cfg, run["variant"], pids, run)
        proba, extra = run_network(run, cfg, data, y, folds_df, seed, want_cam)
        pd.DataFrame(extra["history"]).to_csv(pred_dir / f"{run_name}_seed{seed}_history.csv", index=False)
        if extra["cams"]:
            with open(pred_dir / f"{run_name}_seed{seed}_gradcam.pkl", "wb") as fh:
                pickle.dump({pids[i]: c for i, c in extra["cams"].items()}, fh)
    df = pd.DataFrame({"patch_id": pids, "fold": folds_df["fold"].values, "y": y,
                       "p_decline": proba[:, 0], "p_stable": proba[:, 1], "p_growth": proba[:, 2],
                       "pred": proba.argmax(1)})
    df.to_csv(f, index=False)
    return df
