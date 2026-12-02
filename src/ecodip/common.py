"""Shared helpers: config loading, paths, logging, GDAL warning suppression."""
import os
import json
import random
from pathlib import Path

os.environ.setdefault("CPL_LOG", "NUL" if os.name == "nt" else "/dev/null")  # silence GDAL TIFF warnings

import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["data_root"] = str(PROJECT_ROOT / cfg["data_root"])
    cfg["out_root"] = str(PROJECT_ROOT / cfg["out_root"])
    return cfg


def stage_dir(cfg, stage):
    d = Path(cfg["out_root"]) / stage
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_json_default)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
    except ImportError:
        pass


def log(msg):
    print(msg, flush=True)
