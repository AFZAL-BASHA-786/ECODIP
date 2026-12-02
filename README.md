# EcoDIP-Net

**Classical digital image processing (DIP) and deep feature fusion for classifying forest change as Growth, Decline or Stable**

Course project, Digital Image Processing, IIIT Hyderabad

| Team member | Roll number |
|---|---|
| Afzal Basha Shaik | 2025201097 |
| Aringi Vinay Chaitanya | 2025201041 |
| P. Sriram | 2025201074 |

**Repository:** <https://github.com/AFZAL-BASHA-786/ECODIP>

> The results, with a summary of findings at the top, are in [FINAL_REPORT.md](FINAL_REPORT.md) (also as [report.pdf](report.pdf)). The slides are in `EcoDIP_Net_Presentation.pptx`. Datasets are not stored in this repository.

**Main results** (macro-F1; 0 is useless, 1 is perfect)

| | Kanha (proxy labels) | Amazon (MapBiomas labels) |
|---|---|---|
| Always predict the most common class | 0.291 | 0.208 |
| Best rule with no training (one colour index, thresholded) | **0.694** (excess green) | 0.594 (VARI) |
| Best classical model on the DIP features | 0.577 (SVM, 131 features) | 0.734 (random forest, 131 features) |
| Deep network on RGB only | 0.447 | 0.641 |
| Deep network + DIP inputs (EcoDIP-Net) | 0.503 | 0.691 |
| Deep network + extended DIP features | 0.527 | 0.699 |
| Random forest and EcoDIP-Net combined (seed ensemble) | 0.589 | **0.761** |

- Classical DIP alone matches the deep network on both datasets; neither difference is significant.
- On Kanha, a colour-index rule with no training scores highest.
- The extended DIP features add about 0.05 to the SVM on both datasets.
- Combining the random forest with the deep network is significantly better than the deep network alone on both datasets.

**Scope**

- **Experiment 1, Kanha Tiger Reserve (India):** automatic labels from the NDVI change (Option A), checked against independent products (Option B).
- **Experiment 2, Brazilian Amazon (northern Mato Grosso):** reference labels from MapBiomas land-cover maps (Option C). Same inputs, same pipeline. See [Experiment 2](#experiment-2--brazilian-amazon-with-mapbiomas-labels).
- No vision-language models, no evidence cards, no manual labels.

---

## Do the models get numbers or images?

**Both.** It depends on the model:

| Model | What it receives |
|---|---|
| B1 Random Forest / SVM | **Only numbers:** a table of 81 DIP features per patch (texture, mask shape, radar and brightness change statistics, terrain). |
| B2 deep baseline | **Only images:** the before and after RGB image of each patch. |
| EcoDIP-Net (full model) | **Images and numbers:** <ul><li>the RGB image pair (160×160)</li><li>a 3-channel change image (radar VV change, radar VH change, brightness change; 64×64)</li><li>the same 81-number DIP feature vector</li></ul> |

An image is also stored as numbers, but it keeps where each value sits in space, so a CNN can look for shapes. The feature vector is a summary with no spatial layout. The research question is whether giving the network both helps.

---

## The five-stage pipeline

```mermaid
flowchart TD
    subgraph S1["1 · Input"]
        RAW["Sentinel-2 L2A (10 bands) · Sentinel-1 VV/VH · NASADEM<br/>366 patches, T0 = Jan–Feb 2022, T1 = Jan–Feb 2023"]
        RAW --> SPLITB["Band split"]
        SPLITB -->|"B4 + B8 only"| LAB["Option A: patch-mean ΔNDVI<br/>− area median, ± k·MAD<br/>→ Growth / Stable / Decline"]
        SPLITB -->|"B2, B3, B4 + S1 + DEM<br/>(no NIR / red-edge / SWIR)"| INP["Model-side inputs"]
        LAB --> CHK["Option B: Hansen GFC,<br/>Dynamic World"]
        LAB --> CV["5-fold spatial-block CV<br/>(5 km blocks)"]
    end
    subgraph S2["2 · Preprocessing (classical DIP)"]
        INP --> N["Fixed reflectance scaling · CLAHE on L*"]
        INP --> LEE["dB → linear → Lee filter → log-ratio ΔSAR"]
        N --> DL["ΔL* (brightness change)"]
        LEE --> G["3×3 Gaussian · median removal"]
        DL --> G
        G --> OT["Multi-Otsu (both directions, noise floor)"]
        OT --> MO["Opening · closing · reconstruction · components"]
        N --> GL["GLCM texture T0, T1, ΔT"]
    end
    subgraph S3["3 · Models"]
        M1["B0 majority · B1 RF / SVM"]
        M2["B2 Siamese ResNet-18 (raw RGB)"]
        M3["EcoDIP-Net: Siamese RGB + change-stack CNN<br/>+ handcrafted head → fusion → softmax"]
    end
    N --> M2 & M3
    G --> M3
    MO --> M1 & M3
    GL --> M1 & M3
    CV --> S3
    S3 --> S4["4 · Ablation study<br/>A1 Lee · A2 morphology · A3 GLCM · A4 radar<br/>A5 CLAHE · A6 DEM · A7 red band"]
    S4 --> S5["5 · Results<br/>macro-F1, κ, McNemar, confusion matrices,<br/>ENL/SSI/Dice, Grad-CAM vs masks, label check"]
    CHK -.-> S5
```

The dashed arrow marks the main rule. Labels come from NDVI, which uses the red (B4) and near-infrared (B8) bands. So NIR, and the bands that track it closely (red-edge B5–B8A, shortwave infrared B11/B12), never reach any model. Stage 1 writes only the RGB bands, the radar and the DEM into the model-side file (`inputs.pkl`), so the label bands cannot leak into Stages 2–4.

---

## Stage 1 · Input

### Data

The data is in `dataset/kanha/`, extracted from the older project's `data/raw_tiffs/`. Only the sensor rasters were kept.

| Sensor | Bands | Resolution | Note |
|---|---|---|---|
| Sentinel-2 L2A | B2 B3 B4 B5 B6 B7 B8 B8A B11 B12 | 10 m | cloud-masked median composite |
| Sentinel-1 GRD | VV, VH (dB) | 10 m | median composite of 15–20 scenes |
| NASADEM | elevation, slope, aspect | 30 m → resampled to 10 m | |

Dates:
- T0 = 1 January–27 February 2022
- T1 = the same window in 2023

There are 366 patches of about 640 m (about 70×65 pixels). One clipped patch (35×33 pixels) is dropped, which leaves **365**.

### Option A: automatic labels

1. Compute NDVI = (B8 − B4)/(B8 + B4) at T0 and T1, and take the patch mean over native pixels.
2. ΔNDVI = T1 − T0. Subtract the median over all patches (−0.018), because the whole region was less green in 2023.
3. Threshold at ± k × MAD, with k = 1.0 and MAD = 0.032.

|  | Decline | Stable | Growth |
|---|---|---|---|
| Patches | 32 | 282 | 51 |

The labels are fixed before any model is trained. The thresholds come from each dataset, so the same rule works for any area.

### Option B: label check

These products are independent of the labels and are **never used for training**:

- **Hansen Global Forest Change.** Read directly from the public bucket.
  - **Result: 0 of 365 patches show any 2022 tree-cover loss.** The read itself works: there is loss in other years, and 2022 loss exists elsewhere in the study area.
  - So "Decline" here means **reduced canopy greenness** (dry year, phenology, degradation), **not tree clearing**. The report must state this.
- **Dynamic World tree probability.** Checks all three classes. It needs Google Earth Engine, so it is a separate script (`scripts/gee_dynamic_world.py`).
  - **Result:** the change in tree probability, turned into three classes with the same rule, agrees with our labels on 64.1% of patches (Cohen κ = 0.23). Only 2 of 365 patches point in the opposite direction. The Spearman correlation between ΔNDVI and the change in tree probability is 0.54.

### Spatial cross-validation

- Patches are grouped into 5 km × 5 km blocks: 96 blocks in total.
- Each of the 5 folds holds out whole blocks, so every patch is tested exactly once, by a model that never saw its neighbours.
- In each fold, about 15 % of the training blocks are kept aside for early stopping.

This is used instead of the PDF's single 70/15/15 split. With only 32 Decline patches, a single test set would hold about 5 of them, and the score would be mostly noise.

---

## Stage 2 · Preprocessing (classical DIP)

Techniques from the project proposal (`download.pdf`). Each one is kept, adapted or dropped depending on whether it fits Option A + B.

| PDF section | Technique | Status | Why |
|---|---|---|---|
| 3.1 | Fixed reflectance scaling, v_max = 0.22 | ✅ used | Keeps T0 and T1 comparable |
| 3.1 | CLAHE on CIELAB L*, 8×8 grid, clip 2.0 | ✅ used | Applied to the RGB fed to the Siamese branch; ΔL* is computed *before* CLAHE so the change stays comparable |
| 3.2 | Lee (MMSE) filter on linear intensity | ✅ used | Number of looks estimated from the data (≈45, because the inputs are composites) |
| 3.2 | Log-ratio ΔSAR = 10·log₁₀(T1/T0) | ✅ used | VV and VH |
| 3.3 | 3×3 Gaussian, σ = 1, on change images | ✅ used | |
| 3.3 | ΔNDVI as a feature | ❌ dropped | It *is* the label |
| 3.3 | ΔNBR | ❌ dropped | Needs NIR (B8) and SWIR (B12), so it would leak the label |
| 3.4 | Multi-Otsu, two thresholds, with τ_floor | ✅ adapted | Applied to both directions (needed for Growth). τ_floor = 2 × the robust standard deviation of each change image, instead of the NDVI-specific 0.05 |
| — | Removing the dataset-wide median change before Otsu | ➕ added | Relative radiometric normalisation; otherwise the 2023 regional shift flags every patch |
| 3.5 | Opening (S3), closing (S5), reconstruction by dilation, 8-connected components < 20 px removed, perimeter, solidity, morphological gradient | ✅ used | |
| 3.6 | GLCM (d = 1, 2; 0/45/90/135°): energy, contrast, homogeneity, entropy, and ΔT | ✅ adapted | Computed on L* instead of NIR (leakage) |
| 2 | Wildfire class, MODIS MCD64A1 | ❌ dropped | Not one of our three classes |
| 1 | Zero-padding to 512×512 | ❌ dropped | Leftover from the vision-language project; creates artificial edges. Network inputs use reflect-padding instead |

**Outputs per patch:**
- CLAHE RGB pair
- change stack [ΔVV, ΔVH, ΔL*]
- optical change mask (used later for Grad-CAM)
- 81-value feature vector

Five variants are built for the ablations: `base`, `nolee`, `nomorph`, `noclahe`, `nored`.

**DIP verification on Kanha (base variant, median over patches):**

| Check | VV | VH |
|---|---|---|
| ENL raw → after Lee | 44 → 222 | 42 → 215 |
| SSI (below 1 means speckle was suppressed) | 0.86 | 0.84 |

Example panels showing each step are in `outputs/kanha/stage2_preprocessing/examples/`.

### Stage 2b · Extended DIP features and figure gallery

`scripts/stage2b_dip_extended.py` adds seven more families of classical measurements (code in `src/ecodip/dip_extra.py`). They use only the RGB images, measured at T0, at T1 and as a change. That gives 50 more features, so 131 in total.

| Family | Technique | Features |
|---|---|---|
| Edges | Sobel gradient magnitude, Canny edge density, variance of the Laplacian | 9 |
| Frequency domain | 2-D FFT power spectrum (Hann window): share of power above 0.15 cycles/pixel, spectral centroid, total power | 9 |
| Local binary patterns | Uniform LBP (8 neighbours, radius 1): change of the 10-bin histogram, χ² distance | 11 |
| Gabor filter bank | 2 wavelengths (4 and 8 px) × 4 orientations: texture energy | 6 |
| Similarity of the two dates | Mean SSIM, share of low-SSIM pixels, correlation | 3 |
| Colour change | Shift along CIELAB a* (green–red) and b* (blue–yellow), ΔE | 6 |
| Histogram measures | Entropy, skewness, Bhattacharyya and Wasserstein distance | 6 |

The same script writes a **gallery** to `outputs/<name>/stage2_preprocessing/gallery/`: five figures per example patch (contrast and histograms; speckle filtering; Otsu and the morphology chain; edges, FFT and texture; comparison of the two dates).

The extended features are used by the classical models `B1x` and by one extra network run, `FULLx`. The original runs are unchanged, so the first results stay comparable.

**Result on Kanha (SVM, same folds):**

| Features | Macro-F1 |
|---|---|
| 81 proposal features (B1) | 0.530 |
| 131 features, proposal + extended (B1x) | 0.577 |
| 50 extended features only | 0.612 |
| 6 CIELAB colour-change features only | 0.587 |

The colour shift along a* recovers greening and browning from visible light alone. On Kanha it is the strongest single cue, and all of these classical models score above the full deep network (0.503).

---

## Stage 3 · Models

| Run | Input | Notes |
|---|---|---|
| B0 majority | – | Always predicts Stable |
| B1 Random Forest / SVM | 81-value DIP vector | Class-weighted |
| B2 deep only | Raw RGB pair (no CLAHE, no DIP) | Siamese ResNet-18 |
| **FULL EcoDIP-Net** | <ul><li>Siamese ResNet-18 on the CLAHE RGB pair, giving [f₁−f₀, \|f₁−f₀\|] (1024-d)</li><li>4-layer CNN on [ΔVV, ΔVH, ΔL*] (128-d)</li><li>FC layer on the DIP vector (64-d)</li></ul> | Dropout 0.5 → Dense 128 → softmax |

**Training setup:**
- Class-weighted cross-entropy.
- Augmentation: 8 flips/rotations, applied identically to T0, T1 and the change stack.
- AdamW optimiser, early stopping on the fold's validation blocks.
- 3 seeds.
- CPU settings: ImageNet ResNet-18 with conv1–layer3 frozen, 160 px input (native patches are only about 70 px).

## Stage 4 · Ablation study

Each run removes one component from FULL. All runs use the same folds and seeds.

| Run | Removed |
|---|---|
| A1 | Lee filter |
| A2 | Morphology (raw Otsu masks used) |
| A3 | GLCM texture |
| A4 | Radar (ΔVV, ΔVH channels and all radar features) |
| A5 | CLAHE |
| A6 | DEM / terrain features |
| A7 | Red band B4 (replaced by green; checks the only band shared with the label) |

## Stage 5 · Results

`scripts/stage5_results.py` writes `outputs/kanha/stage5_results/results.md`. It contains:

- macro-F1 (main metric), Cohen's κ, accuracy and per-class F1: mean ± SD over seeds, plus the seed ensemble
- exact McNemar tests of FULL against every run
- confusion matrices and a macro-F1 bar chart
- ENL / SSI / Dice
- Option B tables
- Grad-CAM vs optical change masks (pointing game and equal-area IoU, each against its chance level)
- the threshold-sensitivity table, if Stages 3–4 were rerun with `--k 0.75` / `--k 1.25`

**Final results (Kanha)**
- Pooled out-of-fold predictions over 365 patches.
- Mean ± SD over 3 seeds.
- McNemar compares the seed-ensemble predictions of each run against FULL.
- Full report: `outputs/kanha/stage5_results/results.md`.

| Run | Macro-F1 | κ | F1 decline / stable / growth | McNemar p vs FULL |
|---|---|---|---|---|
| B0 majority | 0.291 | 0.00 | 0.00 / 0.87 / 0.00 | <0.001 |
| B1 Random Forest | 0.431 ± 0.008 | 0.14 | 0.22 / 0.86 / 0.22 | <0.001 |
| B1 SVM (class-weighted) | 0.530 ± 0.000 | 0.27 | 0.47 / 0.71 / 0.41 | 0.78 |
| B1x Random Forest, 131 DIP features | 0.430 ± 0.015 | 0.15 | 0.27 / 0.87 / 0.15 | <0.001 |
| B1x SVM, 131 DIP features | **0.577** ± 0.000 | 0.32 | 0.53 / 0.77 / 0.43 | 0.07 |
| B2 deep, RGB only | 0.447 ± 0.015 | 0.15 | 0.21 / 0.74 / 0.39 | 0.08 |
| **FULL EcoDIP-Net** | 0.503 ± 0.013 | 0.25 | 0.36 / 0.70 / 0.45 | — |
| FULLx EcoDIP-Net, 131 DIP features | 0.527 ± 0.028 | 0.26 | 0.40 / 0.76 / 0.42 | 0.004 |
| A1 no Lee filter | 0.506 ± 0.013 | 0.25 | 0.35 / 0.72 / 0.45 | 0.38 |
| A2 no morphology | 0.498 ± 0.018 | 0.24 | 0.35 / 0.71 / 0.44 | 0.49 |
| A3 no GLCM | 0.510 ± 0.009 | 0.24 | 0.41 / 0.70 / 0.42 | 0.88 |
| A4 no radar (S1) | 0.510 ± 0.009 | 0.23 | 0.40 / 0.73 / 0.40 | 0.03 |
| A5 no CLAHE | 0.525 ± 0.015 | 0.25 | 0.39 / 0.76 / 0.43 | 0.03 |
| A6 no DEM | 0.507 ± 0.012 | 0.24 | 0.38 / 0.71 / 0.43 | 0.15 |
| A7 no red band | **0.430** ± 0.009 | 0.13 | 0.33 / 0.64 / 0.33 | 0.12 |

**How to read it**
- **Red band (A7):** removing it causes the largest drop (−0.07 macro-F1). The red band carries most of the signal the model can recover without NIR.
- **Lee, morphology, GLCM, DEM (A1–A3, A6):** each changes macro-F1 by less than 0.01, which is within seed noise.
- **Radar and CLAHE (A4, A5):** removing either one leaves macro-F1 about the same or slightly higher. McNemar p ≈ 0.03, so the errors change, but the score does not get worse. On this data, radar change and CLAHE do not help predict a label defined by ΔNDVI.
- **Deep model vs SVM:** FULL beats the RGB-only deep baseline (B2) and the Random Forest. It does not beat the class-weighted SVM, on the 81 proposal features (0.53, McNemar p = 0.78) or on all 131 DIP features (0.58, p = 0.07). With only 32 decline and 51 growth patches, the small classical model does as well as the deep one.
- **Extended DIP features:** they raise the SVM from 0.530 to 0.577, and the deep network from 0.503 to 0.527 (FULLx, McNemar p = 0.004).
- **Threshold sensitivity:** the order of SVM and deep network is not stable. Macro-F1 at k = 0.75 / 1.0 / 1.25 is 0.572 / 0.577 / 0.480 for the SVM on 131 features and 0.573 / 0.503 / 0.506 for FULL. So neither is reliably better.
- **Fusion:** averaging the class probabilities of the Random Forest (131 features) and FULL gives 0.589 as a seed ensemble, against 0.515 for FULL alone (McNemar p < 0.001).
- **Grad-CAM:** the pointing-game hit rate is 12.4%, against 7.9% by chance. IoU with the optical change mask is 0.076, against 0.043 for random. The network attends to the changed regions only weakly.

The ΔNDVI rule scores 1.0 by definition, because it defines the labels. It is the upper bound, not a competitor.

## Stage 6 · Extra analyses

`scripts/stage6_extras.py` needs no deep-model training and takes about a minute. Its output is appended to the Stage 5 report.

- **Feature families:** an SVM trained on one family alone, and on all families except one.
- **Random-forest feature importance**, summed per family.
- **NDVI baseline** (reference-label datasets only): what the hidden NIR band would add.
- **Late fusion** of the random forest and the full network: an equal-weight average of their class probabilities, fixed in advance and not tuned on test data.
- **Bootstrap 95% confidence intervals** of macro-F1 for every run.
- **Accuracy per sampling stratum** (Amazon).
- **Training-free DIP rules:** one visible-light index per patch (CIELAB a*, excess green ExG, VARI, lightness L*), with its change thresholded by the same median ± k·MAD rule as the labels. No classifier is trained and nothing is tuned.

**Training-free rules, results:**

| Index (visible light only) | Kanha macro-F1 | Amazon macro-F1 |
|---|---|---|
| Excess green, ExG = 2g − r − b | **0.694** | 0.536 |
| VARI = (G − R) / (G + R − B) | 0.623 | **0.594** |
| CIELAB a* | 0.594 | 0.489 |
| Lightness L* | 0.570 | 0.479 |
| For comparison: NDVI rule (uses NIR) | 1.0 by definition | 0.522 |

On Kanha the ExG rule scores above every trained model, including the deep network (0.503). In the Amazon, the VARI rule scores above the NDVI rule against the MapBiomas labels.

---

## Experiment 2 · Brazilian Amazon with MapBiomas labels

Kanha has only proxy labels. The second experiment runs the same pipeline where an independent reference exists.

- **Region:** northern Mato Grosso, 56.5°W–55.0°W, 11.5°S–10.0°S. An active deforestation frontier with some regrowth.
- **Reference:** MapBiomas Brazil Collection 10, yearly land cover at 30 m, compared between 2020 and 2022.
- **Images:** Sentinel-2, Sentinel-1 and NASADEM, same bands and layout as Kanha. Dry-season composites: June–August 2020 (T0) and June–August 2022 (T1).
- **Patches:** 70 × 70 Sentinel-2 pixels (700 m), on a fixed grid.

**Label rule (per patch, from the share of its area that changed):**

| Label | Rule |
|---|---|
| Decline | at least 10% forest → non-forest, and at most 2% the other way |
| Growth | at least 10% non-forest → forest, and at most 2% the other way |
| Stable | at most 1% changed in either direction |
| (not sampled) | everything in between |

**Sample: 550 patches** = 150 Decline, 150 Growth, 250 Stable. The Stable patches come from three kinds of land (80 mostly forest, 90 mixed, 80 mostly non-forest), so a model cannot score well by answering "changed" whenever it sees cleared land. Growth is rare (232 of about 56,000 grid cells qualify), so the classes are balanced by sampling.

`scripts/gee_build_dataset.py` does the sampling and the download through Google Earth Engine. Clouds are masked with Cloud Score+. Radar uses only the relative orbits present at both dates.

**Label checks (Option B applied to the reference labels):**

| Check | Result |
|---|---|
| Hansen tree-cover loss 2020–2022, mean share of patch area | Decline 32.0%, Stable 2.8%, Growth 2.2% |
| Dynamic World, agreement with MapBiomas labels | 70.2%, Cohen κ = 0.52 |

**The Kanha labelling rule tested against real labels.** Applying the ΔNDVI ± k·MAD rule to these patches agrees with MapBiomas on 59.1% of them (κ = 0.33). Per class, F1 is 0.70 for Decline, 0.65 for Stable and 0.22 for Growth. So the proxy rule finds forest loss well and misses most regrowth.

The models see the same inputs as in Kanha (RGB, radar, terrain; no NIR), so the two experiments use one method.

**Final results (Amazon)**
- Pooled out-of-fold predictions over 550 patches, 5-fold spatial-block cross-validation with 10 km blocks.
- Mean ± SD over 3 seeds. McNemar compares seed-ensemble predictions against FULL.
- Full report: `outputs/amazon/stage5_results/results.md`.

| Run | Macro-F1 | κ | F1 decline / stable / growth | McNemar p vs FULL |
|---|---|---|---|---|
| B0 majority | 0.208 | 0.00 | 0.00 / 0.63 / 0.00 | <0.001 |
| B1 Random Forest, 81 features | 0.698 ± 0.007 | 0.54 | 0.68 / 0.73 / 0.69 | 0.63 |
| B1 SVM, 81 features | 0.629 ± 0.000 | 0.43 | 0.65 / 0.58 / 0.65 | <0.001 |
| B1x Random Forest, 131 features | **0.734** ± 0.003 | 0.59 | 0.76 / 0.75 / 0.69 | 0.67 |
| B1x SVM, 131 features | 0.676 ± 0.000 | 0.50 | 0.69 / 0.65 / 0.68 | 0.04 |
| B2 deep, RGB only | 0.641 ± 0.030 | 0.47 | 0.65 / 0.69 / 0.58 | 0.21 |
| **FULL EcoDIP-Net** | 0.691 ± 0.004 | 0.52 | 0.74 / 0.69 / 0.64 | — |
| FULLx EcoDIP-Net, 131 features | 0.699 ± 0.016 | 0.53 | 0.75 / 0.69 / 0.67 | 0.21 |
| A1 no Lee filter | 0.685 ± 0.007 | 0.51 | 0.74 / 0.67 / 0.65 | 0.89 |
| A2 no morphology | 0.689 ± 0.007 | 0.52 | 0.73 / 0.68 / 0.66 | 1.00 |
| A3 no GLCM | 0.706 ± 0.005 | 0.55 | 0.76 / 0.71 / 0.65 | 0.12 |
| A4 no radar | 0.685 ± 0.015 | 0.51 | 0.76 / 0.68 / 0.62 | 0.91 |
| A5 no CLAHE | 0.685 ± 0.009 | 0.51 | 0.74 / 0.67 / 0.65 | 0.91 |
| A6 no DEM | 0.703 ± 0.011 | 0.55 | 0.74 / 0.72 / 0.65 | 0.08 |
| A7 no red band | 0.667 ± 0.022 | 0.49 | 0.72 / 0.67 / 0.61 | 0.30 |

**How to read it**
- **Classical vs deep:** the Random Forest on all 131 DIP features (0.734) and the deep networks (0.691 and 0.699) are level. No difference between them is significant.
- **Fusion:** averaging the class probabilities of that Random Forest and FULL gives 0.761 as a seed ensemble, against 0.718 for FULL alone (McNemar p = 0.001). This is the best model in the Amazon.
- **Extended DIP features:** they raise the SVM by 0.047 and the Random Forest by 0.036.
- **DIP in the deep network:** adding the DIP inputs to the RGB-only network raises macro-F1 from 0.641 to 0.691 (not significant, p = 0.21). The gain is concentrated in Growth, where accuracy rises from 52% to 66%.
- **Ablations:** no single component changes the result significantly. The largest drop is again the red band (−0.025).
- **Feature families (SVM on one family alone):** histogram measures (0.621) and GLCM texture (0.596) lead. On Kanha it was CIELAB colour change. Structure matters more than colour when the label is clearing and regrowth.
- **Hidden NIR:** an SVM on the NIR-free DIP features scores 0.676; an SVM given NDVI directly scores 0.698.
- **Grad-CAM:** the peak falls inside the DIP change mask for 42.6% of patches, against 32.2% by chance.

---

## How to run

```bash
pip install -r requirements.txt
python scripts/run_project.py                # everything for both datasets, then FINAL_REPORT.md (restartable)
python scripts/run_project.py --smoke        # 10-minute end-to-end test on 50 patches
python scripts/make_final_report.py          # rebuild FINAL_REPORT.md only

# one dataset
python scripts/run_all.py --config configs/kanha.yaml

# stage by stage
python scripts/stage1_input.py         --config configs/kanha.yaml
python scripts/stage2_preprocessing.py --config configs/kanha.yaml
python scripts/stage2b_dip_extended.py --config configs/kanha.yaml
python scripts/stage3_models.py        --config configs/kanha.yaml
python scripts/stage4_ablation.py      --config configs/kanha.yaml
python scripts/stage3_models.py        --config configs/kanha.yaml --extended   # FULLx
python scripts/stage6_extras.py        --config configs/kanha.yaml
python scripts/stage5_results.py       --config configs/kanha.yaml

# optional
python scripts/stage3_models.py --config configs/kanha.yaml --k 0.75     # threshold sensitivity (also --k 1.25)
python scripts/gee_dynamic_world.py --config configs/kanha.yaml --project <earth-engine-project>
python scripts/gee_build_dataset.py --config configs/amazon.yaml --project <earth-engine-project>   # re-download
```

**Run time (CPU, 16 threads):**
- Stages 1–2b: about 5–10 minutes per dataset.
- Each network run: about 10–20 minutes per seed. Nine networks × 3 seeds took about 4.5 hours on Kanha.
- `run_all` does seed 0 of everything first and writes a first report, then the other seeds.
- Finished runs are skipped, so the scripts can be restarted after an interruption.
- Set `model.device: auto` in the config to train on a GPU (untested; see [HANDOFF.md](HANDOFF.md)).

## Using another area

1. Put the data in `dataset/<name>/{s2,s1,dem}/` using the same file names, and add `patches.csv` (`patch_id, lon, lat`).
2. Copy `configs/kanha.yaml` to `configs/<name>.yaml` and set the paths, dates and band order.
3. Run `python scripts/run_all.py --config configs/<name>.yaml`.

No code changes are needed, because every area-specific value is either:
- in the config file, or
- estimated from the data itself (label thresholds, Lee looks, Otsu noise floor, GLCM range, median change).

Set `s1.enabled: false` or `dem.enabled: false` if a sensor is missing.

## Repository layout

```
EcoDIP-Net/
├── README.md                 this file (method)
├── FINAL_REPORT.md           results of both experiments (generated)
├── HANDOFF.md                state, the one command, rules, troubleshooting
├── PROGRESS.md               history of the work
├── WHAT_WE_ARE_DOING.md      plain-language overview
├── plan.md                   planning notes and label discussion
├── download.pdf              original proposal
├── configs/
│   ├── kanha.yaml            Experiment 1
│   ├── amazon.yaml           Experiment 2
│   └── amazon_smoke.yaml     tiny test configuration
├── dataset/kanha/, dataset/amazon/    raw S2, S1, DEM + patches.csv
├── src/ecodip/
│   ├── io.py, labels.py, label_check.py, splits.py   Stage 1
│   ├── dip.py, features.py                           Stage 2
│   ├── dip_extra.py                                  Stage 2b
│   ├── models.py, train.py, experiments.py           Stages 3–4
│   └── evaluate.py                                   Stage 5
├── scripts/
│   ├── run_project.py        everything, both datasets
│   ├── run_all.py            everything, one dataset
│   ├── stage1_input.py … stage6_extras.py
│   ├── make_final_report.py
│   └── gee_build_dataset.py, gee_dynamic_world.py    Google Earth Engine
├── outputs/kanha/, outputs/amazon/    stage1_input … stage6_extras
└── docs/README_design_v0.md  earlier design README
```

## Limitations

1. **The labels are a proxy.** Scores measure agreement with the ΔNDVI rule from inputs without NIR, not change verified on the ground. Hansen shows no clearing, so "Decline" means lower greenness.
2. **The classes are imbalanced** (282 Stable). That is why macro-F1, class weights and per-class scores are reported.
3. **The radar inputs are composites** (about 45 looks), so the Lee filter has less to remove than on single scenes. A1 measures how much it still matters.
4. **About 20 % of labels change** when k moves from 1.0 to 0.75. That is why the threshold-sensitivity check exists.
5. **The 366 patches were selected for an earlier project** to balance its own labels. This is a selection bias to state in the report.
6. **The proxy rule misses regrowth.** Tested against MapBiomas in the Amazon, the ΔNDVI rule reaches F1 0.70 for Decline but only 0.22 for Growth.
7. **MapBiomas is itself a model product** built from Landsat. Its maps are per calendar year, while our images are dry-season composites, so some changes fall outside the image dates.
8. **The Amazon classes are balanced by sampling.** Growth is rare, so the scores describe this sample, not the whole region.
9. **The two experiments cannot be compared score for score.** They use different label definitions.
