"""Run definitions for Stage 3 (models) and Stage 4 (ablations).

Each run names the preprocessing variant it reads, the branches it uses and the feature
groups it drops. Everything else (folds, seeds, optimiser) is shared, so runs are comparable.
"""

STAGE3_RUNS = {
    "B0_majority": {"kind": "majority"},
    "B1_random_forest": {"kind": "rf", "variant": "base"},
    "B1_svm": {"kind": "svm", "variant": "base"},
    # same classifiers with the 50 extended DIP features added (edges, FFT, LBP, Gabor, SSIM, CIELAB, histogram)
    "B1x_random_forest_extended_dip": {"kind": "rf", "variant": "base", "extended": True},
    "B1x_svm_extended_dip": {"kind": "svm", "variant": "base", "extended": True},
    "B2_deep_rgb_only": {"kind": "net", "variant": "noclahe", "rgb": True, "change": False, "hand": False},
    "FULL_EcoDIP-Net": {"kind": "net", "variant": "base", "rgb": True, "change": True, "hand": True},
}

STAGE4_RUNS = {
    "A1_no_lee": {"kind": "net", "variant": "nolee", "rgb": True, "change": True, "hand": True},
    "A2_no_morphology": {"kind": "net", "variant": "nomorph", "rgb": True, "change": True, "hand": True},
    "A3_no_glcm": {"kind": "net", "variant": "base", "rgb": True, "change": True, "hand": True,
                   "drop_groups": ["glcm"]},
    "A4_no_radar": {"kind": "net", "variant": "base", "rgb": True, "change": True, "hand": True,
                    "drop_groups": ["radar"], "drop_change": ["vv", "vh"]},
    "A5_no_clahe": {"kind": "net", "variant": "noclahe", "rgb": True, "change": True, "hand": True},
    "A6_no_dem": {"kind": "net", "variant": "base", "rgb": True, "change": True, "hand": True,
                  "drop_groups": ["dem"]},
    "A7_no_red_band": {"kind": "net", "variant": "nored", "rgb": True, "change": True, "hand": True},
}

# Full network whose handcrafted branch also receives the extended DIP features (Stage 2b).
# Run with:  python scripts/stage3_models.py --config <cfg> --extended
EXTENDED_RUNS = {
    "FULLx_EcoDIP-Net_extended_dip": {"kind": "net", "variant": "base", "rgb": True, "change": True, "hand": True,
                                      "extended": True},
}

FULL = "FULL_EcoDIP-Net"
