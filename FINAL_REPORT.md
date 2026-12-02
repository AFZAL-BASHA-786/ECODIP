# EcoDIP-Net: classifying forest change with classical image processing and a deep model

**Digital Image Processing course project**

| Team member | Roll number |
|---|---|
| Afzal Basha Shaik | 2025201097 |
| Aringi Vinay Chaitanya | 2025201041 |
| P. Sriram | 2025201074 |

**Code repository:** [https://github.com/AFZAL-BASHA-786/ECODIP](https://github.com/AFZAL-BASHA-786/ECODIP)

## Summary of findings

All scores are macro-F1: 0 is useless, 1 is perfect, and the three classes count equally.

| | Kanha (proxy labels) | Amazon (MapBiomas labels) |
|---|---|---|
| Always predict the most common class | 0.291 | 0.208 |
| Best rule with **no training** (one colour index, thresholded) | **0.694** (excess green) | 0.594 (VARI) |
| Best classical model on the DIP features | 0.577 (SVM, 131 features) | 0.734 (random forest, 131 features) |
| Deep network on RGB only | 0.447 | 0.641 |
| Deep network + DIP inputs (EcoDIP-Net) | 0.503 | 0.691 |
| Deep network + extended DIP features | 0.527 | 0.699 |
| Random forest and EcoDIP-Net combined | 0.589 | **0.761** |

The last row is a seed-ensemble score. The matching ensemble scores for EcoDIP-Net alone are 0.515 and 0.718.

**What the results show**

1. **Classical DIP alone matches the deep network.** On both datasets the best classifier on handcrafted DIP features scores at least as high as EcoDIP-Net. Neither difference is statistically significant (McNemar p = 0.07 on Kanha, p = 0.67 in the Amazon), so the fair statement is "as good as", not "better than".

2. **On Kanha, the best result needs no classifier at all.** Thresholding the change in the excess-green index (ExG = 2g − r − b) scores 0.694, above every trained model. The Kanha labels measure a change in greenness, and a visible-light greenness index recovers most of it without the near-infrared band.

3. **The extended DIP features help.** Adding edges, FFT, local binary patterns, Gabor filters, SSIM, CIELAB colour change and histogram measures raises the SVM by 0.047 on both datasets, and the Amazon random forest by 0.036. In the deep network they add 0.024 on Kanha (McNemar p = 0.004) and 0.008 in the Amazon (not significant).

4. **Classical and deep models are complementary.** Averaging the class probabilities of the random forest and EcoDIP-Net, with equal weights and no tuning, is significantly better than EcoDIP-Net alone on both datasets (p < 0.001 and p = 0.001). It is the best model in the Amazon.

5. **DIP inputs improve the deep network, most clearly for regrowth.** Adding the DIP change maps and features to the RGB-only network raises the score by about 0.05 on both datasets. Taken alone, neither gain is significant (p = 0.08 and p = 0.21). In the Amazon the gain is concentrated in the Growth class, where accuracy rises from 52% to 66%.

6. **No single proposal component can be shown to matter inside the deep network.** Removing the Lee filter, morphology, GLCM, radar, CLAHE or terrain never lowers the score significantly, on either dataset. Removing the red band causes the largest drop (−0.073 on Kanha, −0.025 in the Amazon).

7. **The useful features depend on what the label means.** On Kanha (greenness change), CIELAB colour change alone reaches 0.587. In the Amazon (clearing and regrowth), histogram measures (0.621) and GLCM texture (0.596) lead: structure and texture matter more than colour.

8. **Hiding the near-infrared band costs little.** In the Amazon, an SVM on the NIR-free DIP features scores 0.676. An SVM given NDVI directly scores 0.698.

**What the label checks show**

- **Kanha:** Hansen shows no tree-cover loss in any patch, so *Decline* means a less green canopy, not clearing. Dynamic World agrees with the labels on 64% of patches, and only 2 of 365 point the opposite way.
- **Amazon:** Hansen shows tree-cover loss over 32% of the area of Decline patches, against 3% for Stable. Dynamic World agrees on 70% of patches.
- **The Kanha labelling rule, tested on the Amazon's reference labels,** finds forest loss well (F1 0.70) and misses most regrowth (F1 0.22). The Kanha Growth labels should be read with that in mind.

**What is not robust**

- **Classical against deep on Kanha depends on the label threshold.** With the looser threshold (k = 0.75) they tie (0.572 and 0.573). With the stricter one (k = 1.25) the deep network is ahead (0.506 against 0.480). Only at the main setting is the SVM ahead.
- **Differences of a few hundredths are within noise.** The datasets hold a few hundred patches; the confidence intervals of most models overlap.

## What the project does

For a small square of forest (a *patch*, about 700 m across) we have one satellite view from an earlier date (T0) and one from a later date (T1). The task is to say whether the vegetation **declined**, stayed **stable**, or showed **growth**.

Each patch is processed with classical digital image processing (DIP). The DIP output is used in two ways: as a table of numbers for classical classifiers (SVM, random forest), and as extra inputs to a deep network (EcoDIP-Net). We then test which DIP steps and which features actually matter.

**Inputs the models may see:** Sentinel-2 red, green and blue; Sentinel-1 radar (VV, VH); terrain (elevation, slope). **Never:** near-infrared. In the Kanha experiment the labels are computed from near-infrared (NDVI), so showing it to a model would give away the answer.

**Two experiments:**

| | Kanha, India | Brazilian Amazon |
|---|---|---|
| Where the labels come from | A rule on the NDVI change (automatic, a proxy) | MapBiomas land-cover maps (an independent reference) |
| What a good score shows | The models recover greenness change without seeing NIR | The models agree with an official map of real forest loss and regrowth |
| What *Decline* means | The canopy became less green | Forest became non-forest |

<div style="page-break-before: always"></div>

## End-to-end workflow

The project follows one pipeline on two datasets. The diagram shows how the pieces connect; each stage is described below it.

![End-to-end workflow of the project](docs/workflow.png)

*Figure: end-to-end workflow. Inputs feed one labelled, spatially split dataset; the baseline, the DIP feature models and the deep networks are evaluated on the same folds.*

### 1. Data and inputs

- **Patches and images.** Each sample is a square patch of forest observed at two dates, T0 and T1. The models see Sentinel-2 red, green and blue, Sentinel-1 radar (VV, VH, in dB) and terrain (elevation, slope). Optical and radar images are median composites, which suppresses clouds and noise. The near-infrared band is never shown to a model.
- **Kanha Tiger Reserve (India).** 365 patches of about 640 m. The class is derived from the change in NDVI = (NIR - Red)/(NIR + Red): the change between T1 and T0 is computed per patch, the region-wide median change is subtracted, and patches beyond ± k x MAD (k = 1) are labelled Decline or Growth, the rest Stable. These are automatic proxy labels. Because NDVI defines them, NIR and NDVI are excluded from every model in this experiment.
- **Brazilian Amazon (northern Mato Grosso).** 550 patches of 700 m (150 Decline, 250 Stable, 150 Growth) labelled from MapBiomas land-cover maps: forest that became non-forest is Decline, non-forest that became forest is Growth. These are independent reference labels.
- **Splitting.** Patches are grouped into spatial blocks (5 km for Kanha, 10 km for the Amazon) and evaluated with 5-fold spatial-block cross-validation, so a model is never tested on the neighbours of its training patches. Every patch is predicted exactly once, out of fold.

### 2. No-ML baseline: greenness colour index and threshold

A visible-light greenness index (excess green ExG = 2g - r - b, VARI, CIELAB a\*, or lightness L\*) is computed from the RGB image at T0 and T1. Its change is thresholded with the same median ± k x MAD rule that creates the Kanha labels. Nothing is trained or tuned, and the direction of each index is fixed in advance. This baseline shows how much of the task a single colour measurement already solves.

### 3. DIP feature pipeline: original and extra techniques with classical models

Each patch is turned into a vector of numbers by the techniques listed in the next section. The **original (proposal) techniques** give 81 features: reflectance scaling, CLAHE, Lee speckle filtering, log-ratio and difference change images, median normalisation, Gaussian smoothing, multi-Otsu segmentation, morphology, and GLCM texture. The **extended techniques** add 50 features: Sobel/Canny/Laplacian edges, the 2-D FFT spectrum, local binary patterns, Gabor filters, SSIM and histogram comparisons, and CIELAB colour change. An SVM and a random forest are trained on the 81 features and on all 131.

How the 131 features are composed (T0 and T1 are the two dates; *change* = T1 - T0):

| Group | Source | Features |
|---|---|---|
| *Original (81)* | | |
| GLCM texture | 4 properties (energy, contrast, homogeneity, entropy) x 2 distances x (T0, T1, change) | 24 |
| Optical change masks | Luminance change, 2 directions (decline, growth) x (6 shape measures + severe-change fraction) | 14 |
| Luminance change statistics | Mean, SD, 10th and 90th percentile of the change in L\* | 4 |
| Radar | Change statistics for VV and VH (4 x 2 = 8) + masks for VV and VH, 2 directions x 7 (= 28) | 36 |
| Terrain | Mean elevation, mean slope, slope SD | 3 |
| *Extended (50)* | | |
| Edges | Sobel mean, Canny density, Laplacian variance x (T0, T1, change) | 9 |
| Frequency domain | High-frequency share, spectral centroid, log power x (T0, T1, change) | 9 |
| Local binary patterns | Change in each of 10 uniform-LBP histogram bins + chi-square distance | 11 |
| Gabor filters | Energy at 2 wavelengths x (T0, T1, change) | 6 |
| SSIM | Mean SSIM, share of low-SSIM pixels, correlation | 3 |
| CIELAB colour change | Mean and SD of the change in a\* and b\*, mean and 90th-percentile Delta E | 6 |
| Histogram measures | Entropy (T0, T1, change), skewness change, Bhattacharyya and Wasserstein distance | 6 |
| **Total** | 81 + 50 | **131** |

The classical models are a random forest (500 trees, balanced class weights, minimum 2 samples per leaf) and an RBF-kernel SVM (C = 1, balanced class weights); features are standardised on the training folds.

### 4. Deep learning and EcoDIP-Net

- **Plain photo network (B2).** A Siamese ResNet-18 receives the raw RGB pair and nothing else. It shows what deep learning achieves without classical image processing.
- **EcoDIP-Net.** The same Siamese ResNet-18 now sees the CLAHE-enhanced RGB pair. A small convolutional branch reads the DIP change maps (radar log-ratio for VV and VH, and the luminance difference), and a dense branch reads the DIP feature vector (81 numbers, or 131 in the extended variant). The three embeddings are concatenated and classified by a dense layer with dropout. Comparing it with the plain network shows whether classical DIP helps the deep model.
- **Ablations.** Seven variants of EcoDIP-Net each remove one component (Lee filter, morphology, GLCM texture, radar, CLAHE, terrain, red band) to test what the network depends on.

Architecture and training settings (identical for both datasets):

| Component | Specification |
|---|---|
| RGB branch input | Two 3 x 160 x 160 images (T0, T1); CLAHE-enhanced, reflect-padded to a square and resized |
| RGB branch network | Shared ImageNet-pretrained ResNet-18; conv1 to layer3 frozen, layer4 trained; global average pooling gives 512-d per date; output [f1 - f0, abs(f1 - f0)] = 1024-d |
| Change-map branch input | 3 x 64 x 64: radar log-ratio VV, radar log-ratio VH, luminance difference L\*; standardised per channel |
| Change-map branch network | 4 x (3 x 3 conv, batch norm, ReLU) with 32, 64, 128, 128 channels, max-pool after the first three, global average pooling; output 128-d |
| DIP feature branch | 81 (or 131) standardised features; Linear to 64-d, ReLU |
| Fusion and classifier | Concatenate 1024 + 128 + 64 = 1216-d; Dropout 0.5; Linear 128; ReLU; Linear 3 (softmax class probabilities) |
| Loss | Cross-entropy, class weights n / (3 x n_class) from the training fold |
| Optimiser | AdamW, learning rate 1e-4 for layer4 and 1e-3 for all other trainable layers, weight decay 1e-4 |
| Batch size and epochs | 16; at most 20 epochs |
| Model selection | 15% of the training blocks held out as validation; early stopping with patience 6 on validation macro-F1 (ties broken by validation loss); best weights restored |
| Augmentation | Random one of 8 rotations/flips of the training patch |
| Seeds | 3 (0, 1, 2) |

### 5. Fusion of the random forest and EcoDIP-Net

The class probabilities of the random forest and of EcoDIP-Net are averaged with equal weights. The rule is fixed in advance and nothing is tuned, so the result cannot be inflated by selecting a weight on the test data. Fusion tests whether the classical and deep models make complementary errors.

### 6. Evaluation

Every dataset is evaluated on 15 settings: the majority-class reference, four classical models, the plain RGB network, EcoDIP-Net with 81 and with 131 DIP features, and seven ablations. Learning-based settings are run with 3 random seeds. The main score is **macro-F1**, the mean of the F1 scores of the three classes, so the rare classes count as much as the common one. Seed-ensemble scores, bootstrap 95% confidence intervals and the exact McNemar test (do two models make significantly different errors?) show which differences can be trusted. Labels are checked against Hansen forest-loss data and Dynamic World, and the Kanha labelling threshold is varied to test how robust the conclusions are.

<div style="page-break-before: always"></div>

## The DIP pipeline, step by step

Every technique below is implemented in `src/ecodip/dip.py` (proposal) or `src/ecodip/dip_extra.py` (extended). Nothing here uses the near-infrared band.

| Step | Technique | What it does here |
|---|---|---|
| Point operations | Fixed reflectance scaling, CLAHE on CIELAB L\* | Brings both dates to one brightness scale, then stretches local contrast without changing colours |
| Noise filtering | Lee (MMSE) speckle filter, 5 x 5, looks estimated from the data | Removes radar speckle but keeps edges |
| Change detection | Log-ratio of radar intensity, difference of L\* | One change image per sensor |
| Radiometric normalisation | Subtract the dataset-wide median change | Removes a region-wide shift, such as a drier year |
| Smoothing | 3 x 3 Gaussian | Suppresses pixel noise before thresholding |
| Segmentation | Multi-Otsu thresholding with a noise floor | Splits change into none, moderate, severe |
| Morphology | Opening, closing, hole filling by reconstruction, small-object removal, shape measures | Cleans the masks and describes their shape |
| Texture | Grey-level co-occurrence matrix (energy, contrast, homogeneity, entropy) | Canopy texture at both dates |
| Edges *(extended)* | Sobel gradient, Canny, Laplacian variance | Clearings create sharp new edges |
| Frequency domain *(extended)* | 2-D FFT power spectrum, high-frequency share, spectral centroid | Fine structure appears or disappears |
| Local texture *(extended)* | Local binary patterns, Gabor filter bank | Texture change at fixed scales and orientations |
| Image comparison *(extended)* | SSIM, correlation, histogram distances | How different the two dates are |
| Colour science *(extended)* | Shift along CIELAB a\* and b\*, Delta E | Greening and browning seen in visible colour alone |

Parameters used (from the configuration files, `src/ecodip/dip.py` and `src/ecodip/dip_extra.py`):

| Technique | Parameters |
|---|---|
| Reflectance scaling | clip(reflectance / 0.22, 0, 1) x 255, the same for both dates |
| CLAHE | On L\*; clip limit 2.0; 8 x 8 tile grid |
| Lee filter | 5 x 5 window; number of looks estimated per polarisation from the most homogeneous windows (lowest 10% of local variance-to-mean ratio) |
| Change images | Radar: 10 log10(R_T1 / R_T0); optical: L\*(T1) - L\*(T0); dataset median subtracted |
| Gaussian smoothing | 3 x 3 kernel, sigma = 1.0 |
| Multi-Otsu | 3 classes (2 thresholds: moderate and severe change), each at least 2 x the robust SD (1.4826 x MAD) of the change image |
| Morphology | Elliptical structuring elements: opening 3 x 3, closing 5 x 5; hole filling by reconstruction (8-connectivity); components under 20 pixels removed; shape measures from a 3 x 3 morphological gradient |
| GLCM | L\* quantised to 32 levels (1st to 99th percentile); distances 1 and 2 pixels; angles 0, 45, 90 and 135 degrees, averaged |
| Edges | Sobel 3 x 3; Canny with thresholds 40 and 120 after a 5 x 5 Gaussian; Laplacian 3 x 3 |
| FFT | Hann window; high frequency means above 0.15 cycles per pixel |
| Local binary patterns | Uniform LBP, 8 neighbours, radius 1 (10 bins) |
| Gabor filters | 11 x 11 kernels; wavelengths 4 and 8 pixels; orientations 0, 45, 90, 135 degrees; sigma = 0.5 x wavelength; aspect ratio 0.7 |
| SSIM and histograms | SSIM with a 7 x 7 window; 32-bin histograms |

### Example: a Decline patch in Kanha Tiger Reserve, India

![kanha: reflectance scaling and CLAHE, with the L\* histograms](outputs/kanha/stage2_preprocessing/gallery/decline1_p05107_1_contrast.png)

*kanha: reflectance scaling and CLAHE, with the L\* histograms*

![kanha: radar speckle filtering and log-ratio change](outputs/kanha/stage2_preprocessing/gallery/decline1_p05107_2_radar.png)

*kanha: radar speckle filtering and log-ratio change*

![kanha: multi-Otsu thresholding and the morphology chain](outputs/kanha/stage2_preprocessing/gallery/decline1_p05107_3_threshold_morphology.png)

*kanha: multi-Otsu thresholding and the morphology chain*

![kanha: edges, FFT power spectrum, local binary patterns, Gabor](outputs/kanha/stage2_preprocessing/gallery/decline1_p05107_4_edges_fft_texture.png)

*kanha: edges, FFT power spectrum, local binary patterns, Gabor*

![kanha: comparing the two dates: SSIM, colour difference, a\* shift](outputs/kanha/stage2_preprocessing/gallery/decline1_p05107_5_two_dates.png)

*kanha: comparing the two dates: SSIM, colour difference, a\* shift*

More examples (growth and stable patches): `outputs/kanha/stage2_preprocessing/gallery`.

### Example: a Decline patch in Brazilian Amazon (northern Mato Grosso)

![amazon: reflectance scaling and CLAHE, with the L\* histograms](outputs/amazon/stage2_preprocessing/gallery/decline1_a0150_0187_1_contrast.png)

*amazon: reflectance scaling and CLAHE, with the L\* histograms*

![amazon: radar speckle filtering and log-ratio change](outputs/amazon/stage2_preprocessing/gallery/decline1_a0150_0187_2_radar.png)

*amazon: radar speckle filtering and log-ratio change*

![amazon: multi-Otsu thresholding and the morphology chain](outputs/amazon/stage2_preprocessing/gallery/decline1_a0150_0187_3_threshold_morphology.png)

*amazon: multi-Otsu thresholding and the morphology chain*

![amazon: edges, FFT power spectrum, local binary patterns, Gabor](outputs/amazon/stage2_preprocessing/gallery/decline1_a0150_0187_4_edges_fft_texture.png)

*amazon: edges, FFT power spectrum, local binary patterns, Gabor*

![amazon: comparing the two dates: SSIM, colour difference, a\* shift](outputs/amazon/stage2_preprocessing/gallery/decline1_a0150_0187_5_two_dates.png)

*amazon: comparing the two dates: SSIM, colour difference, a\* shift*

More examples (growth and stable patches): `outputs/amazon/stage2_preprocessing/gallery`.

## Results: Kanha Tiger Reserve, India

- **Patches:** 365 (32 decline, 282 stable, 51 growth)
- **Imagery periods:** T0 = 2022-01-01/2022-02-27, T1 = 2023-01-01/2023-02-27
- **Labels from:** the dNDVI rule (automatic proxy labels)
- **Evaluation:** 5-fold spatial-block cross-validation with 5 km blocks, 3 seeds

### Are the labels trustworthy?

Hansen Global Forest Change (an independent map of tree-cover loss), averaged per label:

| label | patches | mean tree-cover loss (% of patch area) | patches with any loss (%) | mean tree cover in 2000 (%) |
|---|---|---|---|---|
| decline | 32 | 0.0 | 0.0 | 48.3 |
| stable | 282 | 0.0 | 0.0 | 44.9 |
| growth | 51 | 0.0 | 0.0 | 40.7 |

No patch shows tree-cover loss, so *Decline* here means the canopy became less green (drought, season, degradation), not that trees were cleared.

Dynamic World (Google's 10 m land-cover model): turning its change in tree probability into three classes agrees with our labels on 64.1% of patches (Cohen kappa 0.234); only 2 of 365 patches point in the opposite direction.

![kanha: distribution of the NDVI change per patch](outputs/kanha/stage1_input/dndvi_histogram.png)

*kanha: distribution of the NDVI change per patch*

### Do the DIP steps work?

ENL (equivalent number of looks) measures how smooth a radar image is: higher means less speckle. SSI below 1 means speckle was suppressed. Dice compares the Otsu mask before and after morphological cleaning (1 = unchanged).

| measure | mean | median |
|---|---|---|
| enl_raw_VV | 50.366 | 44.487 |
| enl_lee_VV | 305.830 | 221.730 |
| ssi_VV | 0.847 | 0.856 |
| enl_raw_VH | 46.894 | 41.636 |
| enl_lee_VH | 303.044 | 214.847 |
| ssi_VH | 0.836 | 0.842 |
| dice_lum_neg | 0.635 | 0.865 |
| dice_lum_pos | 0.623 | 0.830 |

### All models

Macro-F1 is the main score: 0 is useless, 1 is perfect, and all three classes count equally. `macro-F1` is the mean over the seeds. `ensemble macro-F1` is the score after averaging the predictions of the seeds; the confidence interval and the McNemar test refer to that ensemble. `p vs FULL` is the exact McNemar test against the full network; below 0.05 means the two models make significantly different errors.

| model | seeds | macro-F1 | SD over seeds | ensemble macro-F1 | 95% CI (ensemble) | p vs FULL |
|---|---|---|---|---|---|---|
| B0 always predict the most common class | 2 | 0.291 | 0.000 | 0.291 | 0.28 to 0.30 | < 0.001 |
| B1 random forest, 81 proposal DIP features | 3 | 0.431 | 0.008 | 0.430 | 0.36 to 0.50 | < 0.001 |
| B1 SVM, 81 proposal DIP features | 3 | 0.530 | 0.000 | 0.530 | 0.47 to 0.59 | 0.783 |
| B1x random forest, 131 DIP features (proposal + extended) | 3 | 0.430 | 0.015 | 0.427 | 0.36 to 0.50 | < 0.001 |
| B1x SVM, 131 DIP features (proposal + extended) | 3 | 0.577 | 0.000 | 0.577 | 0.51 to 0.63 | 0.070 |
| B2 deep network on RGB only, no DIP | 3 | 0.447 | 0.015 | 0.477 | 0.42 to 0.53 | 0.078 |
| FULL EcoDIP-Net (RGB + change maps + 81 DIP features) | 3 | 0.503 | 0.013 | 0.515 | 0.45 to 0.57 |  |
| FULLx EcoDIP-Net with 131 DIP features | 3 | 0.527 | 0.028 | 0.549 | 0.48 to 0.61 | 0.004 |
| A1 without the Lee speckle filter | 3 | 0.506 | 0.013 | 0.538 | 0.48 to 0.60 | 0.377 |
| A2 without morphology | 3 | 0.498 | 0.018 | 0.513 | 0.45 to 0.57 | 0.487 |
| A3 without GLCM texture | 3 | 0.510 | 0.009 | 0.525 | 0.46 to 0.58 | 0.883 |
| A4 without radar | 3 | 0.510 | 0.009 | 0.542 | 0.47 to 0.60 | 0.033 |
| A5 without CLAHE | 3 | 0.525 | 0.015 | 0.535 | 0.46 to 0.60 | 0.029 |
| A6 without terrain (DEM) | 3 | 0.507 | 0.012 | 0.548 | 0.48 to 0.61 | 0.148 |
| A7 without the red band | 3 | 0.430 | 0.009 | 0.458 | 0.40 to 0.51 | 0.117 |

Agreement and per-class scores (mean over seeds):

| model | kappa | accuracy | F1 decline | F1 stable | F1 growth |
|---|---|---|---|---|---|
| B0 always predict the most common class | 0.000 | 0.773 | 0.000 | 0.872 | 0.000 |
| B1 random forest, 81 proposal DIP features | 0.142 | 0.762 | 0.217 | 0.859 | 0.215 |
| B1 SVM, 81 proposal DIP features | 0.270 | 0.611 | 0.473 | 0.706 | 0.410 |
| B1x random forest, 131 DIP features (proposal + extended) | 0.149 | 0.777 | 0.272 | 0.870 | 0.149 |
| B1x SVM, 131 DIP features (proposal + extended) | 0.324 | 0.674 | 0.530 | 0.766 | 0.434 |
| B2 deep network on RGB only, no DIP | 0.149 | 0.616 | 0.214 | 0.738 | 0.390 |
| FULL EcoDIP-Net (RGB + change maps + 81 DIP features) | 0.247 | 0.602 | 0.361 | 0.697 | 0.451 |
| FULLx EcoDIP-Net with 131 DIP features | 0.260 | 0.662 | 0.395 | 0.763 | 0.423 |
| A1 without the Lee speckle filter | 0.245 | 0.616 | 0.354 | 0.715 | 0.448 |
| A2 without morphology | 0.238 | 0.605 | 0.350 | 0.706 | 0.439 |
| A3 without GLCM texture | 0.244 | 0.602 | 0.411 | 0.697 | 0.420 |
| A4 without radar | 0.231 | 0.631 | 0.395 | 0.733 | 0.401 |
| A5 without CLAHE | 0.254 | 0.662 | 0.387 | 0.763 | 0.425 |
| A6 without terrain (DEM) | 0.244 | 0.613 | 0.377 | 0.712 | 0.433 |
| A7 without the red band | 0.132 | 0.527 | 0.327 | 0.638 | 0.326 |

![kanha: macro-F1 of every run](outputs/kanha/stage5_results/macro_f1_runs.png)

*kanha: macro-F1 of every run*

![kanha: bootstrap 95% confidence intervals](outputs/kanha/stage6_extras/bootstrap_ci.png)

*kanha: bootstrap 95% confidence intervals*

![kanha: confusion matrices](outputs/kanha/stage5_results/confusion_matrices.png)

*kanha: confusion matrices*

### Which DIP features carry the signal

An SVM trained on one feature family alone (`only:`) and on everything except one family (`all except:`). `change_vs_all` compares with the SVM that uses every feature.

| features | n_features | macro_f1 | kappa | change_vs_all |
|---|---|---|---|---|
| all 131 DIP features | 131 | 0.577 | 0.324 | 0.000 |
| proposal features only (Stage 2) | 81 | 0.530 | 0.270 | -0.047 |
| extended features only (Stage 2b) | 50 | 0.612 | 0.384 | 0.036 |
| only: GLCM texture | 24 | 0.368 | 0.114 | -0.209 |
| only: optical change masks (Otsu + morphology) | 14 | 0.391 | 0.097 | -0.186 |
| only: luminance change statistics | 4 | 0.499 | 0.251 | -0.078 |
| only: radar (SAR statistics + SAR masks) | 36 | 0.312 | 0.037 | -0.264 |
| only: terrain (DEM) | 3 | 0.289 | 0.022 | -0.288 |
| only: edges (Sobel, Canny, Laplacian) | 9 | 0.276 | 0.022 | -0.301 |
| only: frequency domain (FFT) | 9 | 0.305 | 0.025 | -0.271 |
| only: local binary patterns | 11 | 0.330 | 0.060 | -0.246 |
| only: Gabor filter bank | 6 | 0.278 | 0.032 | -0.299 |
| only: similarity of the two dates (SSIM) | 3 | 0.388 | 0.128 | -0.188 |
| only: colour change in CIELAB | 6 | 0.587 | 0.375 | 0.011 |
| only: histogram measures | 6 | 0.426 | 0.137 | -0.151 |
| all except: GLCM texture | 107 | 0.585 | 0.333 | 0.009 |
| all except: optical change masks (Otsu + morphology) | 117 | 0.609 | 0.372 | 0.032 |
| all except: luminance change statistics | 127 | 0.570 | 0.310 | -0.007 |
| all except: radar (SAR statistics + SAR masks) | 95 | 0.599 | 0.353 | 0.022 |
| all except: terrain (DEM) | 128 | 0.585 | 0.335 | 0.008 |
| all except: edges (Sobel, Canny, Laplacian) | 122 | 0.566 | 0.302 | -0.011 |
| all except: frequency domain (FFT) | 122 | 0.576 | 0.320 | -0.000 |
| all except: local binary patterns | 120 | 0.576 | 0.330 | -0.001 |
| all except: Gabor filter bank | 125 | 0.572 | 0.310 | -0.004 |
| all except: similarity of the two dates (SSIM) | 128 | 0.585 | 0.337 | 0.008 |
| all except: colour change in CIELAB | 125 | 0.548 | 0.291 | -0.029 |
| all except: histogram measures | 125 | 0.590 | 0.348 | 0.013 |

Random-forest importance per family (shares add up to 1):

| family | n_features | importance_share | share_per_feature |
|---|---|---|---|
| luminance change statistics | 4 | 0.154 | 0.039 |
| GLCM texture | 24 | 0.148 | 0.006 |
| colour change in CIELAB | 6 | 0.135 | 0.022 |
| histogram measures | 6 | 0.107 | 0.018 |
| optical change masks (Otsu + morphology) | 14 | 0.096 | 0.007 |
| local binary patterns | 11 | 0.087 | 0.008 |
| radar (SAR statistics + SAR masks) | 36 | 0.071 | 0.002 |
| frequency domain (FFT) | 9 | 0.054 | 0.006 |
| edges (Sobel, Canny, Laplacian) | 9 | 0.053 | 0.006 |
| similarity of the two dates (SSIM) | 3 | 0.041 | 0.014 |
| Gabor filter bank | 6 | 0.036 | 0.006 |
| terrain (DEM) | 3 | 0.018 | 0.006 |

![kanha: the 15 most important DIP features](outputs/kanha/stage6_extras/rf_feature_importance.png)

*kanha: the 15 most important DIP features*

### Training-free DIP rules (no classifier)

One visible-light index per patch, thresholded with the same median +/- k x MAD rule as the labels. Nothing is trained or tuned; the direction of each index is fixed in advance.

| index (visible light only) | macro_f1 | kappa | agreement_pct | f1_decline | f1_stable | f1_growth |
|---|---|---|---|---|---|---|
| CIELAB a\* (greener = lower a\*) | 0.594 | 0.364 | 72.055 | 0.421 | 0.808 | 0.552 |
| excess green, ExG = 2g - r - b | 0.694 | 0.527 | 79.452 | 0.568 | 0.859 | 0.656 |
| VARI = (G - R) / (G + R - B) | 0.623 | 0.409 | 73.973 | 0.484 | 0.820 | 0.564 |
| lightness L\* (denser canopy = darker) | 0.570 | 0.327 | 70.137 | 0.427 | 0.793 | 0.491 |

### Combining the classical and the deep model

Equal-weight average of the class probabilities of a random forest and of the full network. The rule is fixed in advance, not tuned. All rows are seed-ensemble scores.

| model | macro_f1 | kappa | accuracy | f1_decline | f1_stable | f1_growth | mcnemar_p_vs_FULL | mcnemar_p_vs_forest |
|---|---|---|---|---|---|---|---|---|
| FULL_EcoDIP-Net | 0.515 | 0.262 | 0.622 | 0.337 | 0.717 | 0.490 |  |  |
| B1_random_forest | 0.430 | 0.143 | 0.762 | 0.213 | 0.859 | 0.219 | 0.000 |  |
| fusion: B1_random_forest + FULL | 0.586 | 0.348 | 0.748 | 0.448 | 0.835 | 0.476 | 0.000 | 0.620 |
| B1x_random_forest_extended_dip | 0.427 | 0.143 | 0.775 | 0.273 | 0.869 | 0.138 | 0.000 |  |
| fusion: B1x_random_forest_extended_dip + FULL | 0.589 | 0.357 | 0.762 | 0.431 | 0.847 | 0.490 | 0.000 | 0.609 |

### Label-threshold sensitivity

Macro-F1 when the labelling rule is looser (smaller k) or stricter (larger k). The conclusions are robust if the order of the models is the same in every column.

| run | k=1.0 (main) | 0.75 | 1.25 |
|---|---|---|---|
| B0_majority | 0.291 | 0.243 | 0.315 |
| B1_random_forest | 0.431 | 0.509 | 0.320 |
| B1_svm | 0.530 | 0.497 | 0.387 |
| B1x_random_forest_extended_dip | 0.430 | 0.566 | 0.315 |
| B1x_svm_extended_dip | 0.577 | 0.572 | 0.480 |
| B2_deep_rgb_only | 0.447 | 0.482 | 0.406 |
| FULL_EcoDIP-Net | 0.503 | 0.573 | 0.506 |

![kanha: Grad-CAM (top) against the DIP change mask (bottom)](outputs/kanha/stage5_results/gradcam_examples.png)

*kanha: Grad-CAM (top) against the DIP change mask (bottom)*

### Findings

- **Classical DIP against the deep model.** The best classical model is *B1x SVM, 131 DIP features (proposal + extended)* with macro-F1 0.577, higher than the full deep network (0.503). The difference is not significant (McNemar p = 0.070).
- **Extended DIP features.** Adding the 50 extended features (edges, FFT, local binary patterns, Gabor, SSIM, CIELAB colour change, histogram measures) changes the SVM from 0.530 to 0.577 (+0.047).
- **Strongest single feature family.** Used alone, *colour change in CIELAB* reaches macro-F1 0.587; the next is *luminance change statistics* (0.499). The weakest is *edges (Sobel, Canny, Laplacian)* (0.276).
- **A rule with no training.** Thresholding the change of one visible-light index, excess green (ExG), gives macro-F1 0.694 with no classifier at all.
- **Does DIP help the deep network?** The network on RGB alone scores 0.447; with the DIP change maps and features it scores 0.503 (+0.056, McNemar p = 0.078).
- **Deep network with extended DIP features.** 0.527 against 0.503 for the standard network (+0.024; McNemar p = 0.004, a significant difference).
- **Ablation.** Removing one component at a time, the largest drop comes from *without the red band* (-0.073). Runs whose errors differ significantly from FULL: without radar (+0.006, p = 0.033); without CLAHE (+0.022, p = 0.029). Differences smaller than about 0.02 are within the spread between seeds.
- **Reference point.** Always predicting the most common class gives macro-F1 0.291.
- **Fusion.** Averaging the class probabilities of a random forest and the deep network (equal weights, not tuned) gives ensemble macro-F1 0.589, against 0.515 for the deep network alone (McNemar p < 0.001).
- **Where the network looks.** The Grad-CAM peak falls inside the DIP change mask for 12.4% of patches; by chance it would be 7.9%.

## Results: Brazilian Amazon (northern Mato Grosso)

- **Patches:** 550 (150 decline, 250 stable, 150 growth)
- **Imagery periods:** T0 = 2020-06-01/2020-08-31, T1 = 2022-06-01/2022-08-31
- **Labels from:** MapBiomas land-cover maps (MapBiomas reference labels)
- **Evaluation:** 5-fold spatial-block cross-validation with 10 km blocks, 3 seeds

### Are the labels trustworthy?

Hansen Global Forest Change (an independent map of tree-cover loss), averaged per label:

| label | patches | mean tree-cover loss (% of patch area) | patches with any loss (%) | mean tree cover in 2000 (%) |
|---|---|---|---|---|
| decline | 150 | 32.0 | 93.3 | 85.2 |
| stable | 250 | 2.8 | 28.0 | 59.0 |
| growth | 150 | 2.2 | 22.7 | 76.7 |

Dynamic World (Google's 10 m land-cover model): turning its change in tree probability into three classes agrees with our labels on 70.2% of patches (Cohen kappa 0.522); only 14 of 550 patches point in the opposite direction.

The dNDVI rule (which needs NIR) applied to the same patches, against the reference labels:

|  | proxy_decline | proxy_stable | proxy_growth |
|---|---|---|---|
| reference_decline | 109 | 40 | 1 |
| reference_stable | 41 | 196 | 13 |
| reference_growth | 10 | 120 | 20 |

![amazon: distribution of the NDVI change per patch](outputs/amazon/stage1_input/dndvi_histogram.png)

*amazon: distribution of the NDVI change per patch*

### Do the DIP steps work?

ENL (equivalent number of looks) measures how smooth a radar image is: higher means less speckle. SSI below 1 means speckle was suppressed. Dice compares the Otsu mask before and after morphological cleaning (1 = unchanged).

| measure | mean | median |
|---|---|---|
| enl_raw_VV | 60.554 | 56.348 |
| enl_lee_VV | 407.498 | 311.227 |
| ssi_VV | 0.869 | 0.886 |
| enl_raw_VH | 54.657 | 52.094 |
| enl_lee_VH | 400.739 | 304.938 |
| ssi_VH | 0.860 | 0.879 |
| dice_lum_neg | 0.725 | 0.922 |
| dice_lum_pos | 0.805 | 0.955 |

### All models

Macro-F1 is the main score: 0 is useless, 1 is perfect, and all three classes count equally. `macro-F1` is the mean over the seeds. `ensemble macro-F1` is the score after averaging the predictions of the seeds; the confidence interval and the McNemar test refer to that ensemble. `p vs FULL` is the exact McNemar test against the full network; below 0.05 means the two models make significantly different errors.

| model | seeds | macro-F1 | SD over seeds | ensemble macro-F1 | 95% CI (ensemble) | p vs FULL |
|---|---|---|---|---|---|---|
| B0 always predict the most common class | 2 | 0.208 | 0.000 | 0.208 | 0.19 to 0.22 | < 0.001 |
| B1 random forest, 81 proposal DIP features | 3 | 0.698 | 0.007 | 0.699 | 0.66 to 0.74 | 0.632 |
| B1 SVM, 81 proposal DIP features | 3 | 0.629 | 0.000 | 0.629 | 0.59 to 0.67 | < 0.001 |
| B1x random forest, 131 DIP features (proposal + extended) | 3 | 0.734 | 0.003 | 0.725 | 0.69 to 0.76 | 0.671 |
| B1x SVM, 131 DIP features (proposal + extended) | 3 | 0.676 | 0.000 | 0.676 | 0.64 to 0.71 | 0.044 |
| B2 deep network on RGB only, no DIP | 3 | 0.641 | 0.030 | 0.678 | 0.64 to 0.72 | 0.210 |
| FULL EcoDIP-Net (RGB + change maps + 81 DIP features) | 3 | 0.691 | 0.004 | 0.718 | 0.68 to 0.75 |  |
| FULLx EcoDIP-Net with 131 DIP features | 3 | 0.699 | 0.016 | 0.740 | 0.70 to 0.78 | 0.207 |
| A1 without the Lee speckle filter | 3 | 0.685 | 0.007 | 0.717 | 0.68 to 0.75 | 0.888 |
| A2 without morphology | 3 | 0.689 | 0.007 | 0.717 | 0.68 to 0.75 | 1.000 |
| A3 without GLCM texture | 3 | 0.706 | 0.005 | 0.743 | 0.70 to 0.78 | 0.124 |
| A4 without radar | 3 | 0.685 | 0.015 | 0.719 | 0.68 to 0.76 | 0.908 |
| A5 without CLAHE | 3 | 0.685 | 0.009 | 0.716 | 0.68 to 0.75 | 0.913 |
| A6 without terrain (DEM) | 3 | 0.703 | 0.011 | 0.739 | 0.70 to 0.77 | 0.081 |
| A7 without the red band | 3 | 0.667 | 0.022 | 0.692 | 0.65 to 0.73 | 0.299 |

Agreement and per-class scores (mean over seeds):

| model | kappa | accuracy | F1 decline | F1 stable | F1 growth |
|---|---|---|---|---|---|
| B0 always predict the most common class | 0.000 | 0.455 | 0.000 | 0.625 | 0.000 |
| B1 random forest, 81 proposal DIP features | 0.535 | 0.705 | 0.679 | 0.728 | 0.689 |
| B1 SVM, 81 proposal DIP features | 0.428 | 0.624 | 0.652 | 0.584 | 0.652 |
| B1x random forest, 131 DIP features (proposal + extended) | 0.587 | 0.739 | 0.761 | 0.750 | 0.691 |
| B1x SVM, 131 DIP features (proposal + extended) | 0.500 | 0.673 | 0.694 | 0.652 | 0.681 |
| B2 deep network on RGB only, no DIP | 0.466 | 0.652 | 0.652 | 0.691 | 0.580 |
| FULL EcoDIP-Net (RGB + change maps + 81 DIP features) | 0.524 | 0.692 | 0.743 | 0.688 | 0.641 |
| FULLx EcoDIP-Net with 131 DIP features | 0.534 | 0.697 | 0.747 | 0.685 | 0.665 |
| A1 without the Lee speckle filter | 0.512 | 0.682 | 0.738 | 0.671 | 0.645 |
| A2 without morphology | 0.519 | 0.687 | 0.733 | 0.677 | 0.658 |
| A3 without GLCM texture | 0.547 | 0.707 | 0.756 | 0.707 | 0.654 |
| A4 without radar | 0.514 | 0.685 | 0.756 | 0.681 | 0.618 |
| A5 without CLAHE | 0.514 | 0.682 | 0.738 | 0.670 | 0.646 |
| A6 without terrain (DEM) | 0.546 | 0.707 | 0.743 | 0.716 | 0.651 |
| A7 without the red band | 0.488 | 0.668 | 0.721 | 0.670 | 0.609 |

![amazon: macro-F1 of every run](outputs/amazon/stage5_results/macro_f1_runs.png)

*amazon: macro-F1 of every run*

![amazon: bootstrap 95% confidence intervals](outputs/amazon/stage6_extras/bootstrap_ci.png)

*amazon: bootstrap 95% confidence intervals*

![amazon: confusion matrices](outputs/amazon/stage5_results/confusion_matrices.png)

*amazon: confusion matrices*

### Which DIP features carry the signal

An SVM trained on one feature family alone (`only:`) and on everything except one family (`all except:`). `change_vs_all` compares with the SVM that uses every feature.

| features | n_features | macro_f1 | kappa | change_vs_all |
|---|---|---|---|---|
| all 131 DIP features | 131 | 0.676 | 0.500 | 0.000 |
| proposal features only (Stage 2) | 81 | 0.629 | 0.428 | -0.047 |
| extended features only (Stage 2b) | 50 | 0.695 | 0.527 | 0.019 |
| only: GLCM texture | 24 | 0.596 | 0.387 | -0.080 |
| only: optical change masks (Otsu + morphology) | 14 | 0.512 | 0.309 | -0.164 |
| only: luminance change statistics | 4 | 0.448 | 0.220 | -0.228 |
| only: radar (SAR statistics + SAR masks) | 36 | 0.481 | 0.271 | -0.195 |
| only: terrain (DEM) | 3 | 0.467 | 0.213 | -0.209 |
| only: edges (Sobel, Canny, Laplacian) | 9 | 0.545 | 0.304 | -0.131 |
| only: frequency domain (FFT) | 9 | 0.565 | 0.338 | -0.111 |
| only: local binary patterns | 11 | 0.504 | 0.243 | -0.172 |
| only: Gabor filter bank | 6 | 0.527 | 0.283 | -0.149 |
| only: similarity of the two dates (SSIM) | 3 | 0.535 | 0.349 | -0.141 |
| only: colour change in CIELAB | 6 | 0.513 | 0.303 | -0.163 |
| only: histogram measures | 6 | 0.621 | 0.421 | -0.055 |
| all except: GLCM texture | 107 | 0.661 | 0.478 | -0.015 |
| all except: optical change masks (Otsu + morphology) | 117 | 0.667 | 0.487 | -0.009 |
| all except: luminance change statistics | 127 | 0.678 | 0.503 | 0.002 |
| all except: radar (SAR statistics + SAR masks) | 95 | 0.694 | 0.529 | 0.018 |
| all except: terrain (DEM) | 128 | 0.664 | 0.484 | -0.012 |
| all except: edges (Sobel, Canny, Laplacian) | 122 | 0.674 | 0.498 | -0.002 |
| all except: frequency domain (FFT) | 122 | 0.667 | 0.487 | -0.009 |
| all except: local binary patterns | 120 | 0.664 | 0.480 | -0.012 |
| all except: Gabor filter bank | 125 | 0.671 | 0.492 | -0.005 |
| all except: similarity of the two dates (SSIM) | 128 | 0.659 | 0.476 | -0.017 |
| all except: colour change in CIELAB | 125 | 0.680 | 0.506 | 0.004 |
| all except: histogram measures | 125 | 0.672 | 0.494 | -0.004 |

Random-forest importance per family (shares add up to 1):

| family | n_features | importance_share | share_per_feature |
|---|---|---|---|
| GLCM texture | 24 | 0.178 | 0.007 |
| radar (SAR statistics + SAR masks) | 36 | 0.176 | 0.005 |
| similarity of the two dates (SSIM) | 3 | 0.096 | 0.032 |
| optical change masks (Otsu + morphology) | 14 | 0.094 | 0.007 |
| frequency domain (FFT) | 9 | 0.080 | 0.009 |
| colour change in CIELAB | 6 | 0.073 | 0.012 |
| local binary patterns | 11 | 0.067 | 0.006 |
| histogram measures | 6 | 0.057 | 0.010 |
| luminance change statistics | 4 | 0.055 | 0.014 |
| edges (Sobel, Canny, Laplacian) | 9 | 0.054 | 0.006 |
| terrain (DEM) | 3 | 0.040 | 0.013 |
| Gabor filter bank | 6 | 0.029 | 0.005 |

![amazon: the 15 most important DIP features](outputs/amazon/stage6_extras/rf_feature_importance.png)

*amazon: the 15 most important DIP features*

### Training-free DIP rules (no classifier)

One visible-light index per patch, thresholded with the same median +/- k x MAD rule as the labels. Nothing is trained or tuned; the direction of each index is fixed in advance.

| index (visible light only) | macro_f1 | kappa | agreement_pct | f1_decline | f1_stable | f1_growth |
|---|---|---|---|---|---|---|
| CIELAB a\* (greener = lower a\*) | 0.489 | 0.259 | 54.545 | 0.596 | 0.613 | 0.258 |
| excess green, ExG = 2g - r - b | 0.536 | 0.323 | 59.455 | 0.633 | 0.675 | 0.300 |
| VARI = (G - R) / (G + R - B) | 0.594 | 0.404 | 63.455 | 0.671 | 0.699 | 0.411 |
| lightness L\* (denser canopy = darker) | 0.479 | 0.230 | 52.364 | 0.617 | 0.573 | 0.248 |
| for comparison: NDVI (uses NIR) | 0.522 | 0.329 | 59.091 | 0.703 | 0.647 | 0.217 |

### What the hidden NIR band would add

With reference labels NDVI is not a leak, so it can be given to a classifier for comparison.

| model | macro_f1 | kappa | f1_decline | f1_stable | f1_growth |
|---|---|---|---|---|---|
| SVM on all DIP features (no NIR) | 0.676 | 0.500 | 0.694 | 0.652 | 0.681 |
| SVM on NDVI only (NDVI T0, NDVI T1, dNDVI) | 0.698 | 0.540 | 0.702 | 0.727 | 0.665 |
| SVM on DIP features + NDVI | 0.692 | 0.526 | 0.720 | 0.672 | 0.683 |

### Combining the classical and the deep model

Equal-weight average of the class probabilities of a random forest and of the full network. The rule is fixed in advance, not tuned. All rows are seed-ensemble scores.

| model | macro_f1 | kappa | accuracy | f1_decline | f1_stable | f1_growth | mcnemar_p_vs_FULL | mcnemar_p_vs_forest |
|---|---|---|---|---|---|---|---|---|
| FULL_EcoDIP-Net | 0.718 | 0.563 | 0.718 | 0.762 | 0.715 | 0.678 |  |  |
| B1_random_forest | 0.699 | 0.535 | 0.705 | 0.682 | 0.729 | 0.684 | 0.632 |  |
| fusion: B1_random_forest + FULL | 0.750 | 0.616 | 0.755 | 0.780 | 0.766 | 0.705 | 0.012 | 0.009 |
| B1x_random_forest_extended_dip | 0.725 | 0.571 | 0.729 | 0.744 | 0.740 | 0.691 | 0.671 |  |
| fusion: B1x_random_forest_extended_dip + FULL | 0.761 | 0.629 | 0.764 | 0.805 | 0.772 | 0.705 | 0.001 | 0.050 |

### Accuracy per kind of patch

| stratum | n | accuracy_B1_svm | accuracy_B1x_svm_extended_dip | accuracy_B2_deep_rgb_only | accuracy_FULL_EcoDIP-Net |
|---|---|---|---|---|---|
| decline | 150 | 0.700 | 0.727 | 0.800 | 0.780 |
| growth | 150 | 0.693 | 0.720 | 0.520 | 0.660 |
| stable_forest | 80 | 0.588 | 0.700 | 0.738 | 0.725 |
| stable_mixed | 90 | 0.489 | 0.489 | 0.678 | 0.667 |
| stable_nonforest | 80 | 0.537 | 0.662 | 0.775 | 0.762 |

![amazon: Grad-CAM (top) against the DIP change mask (bottom)](outputs/amazon/stage5_results/gradcam_examples.png)

*amazon: Grad-CAM (top) against the DIP change mask (bottom)*

### Findings

- **Classical DIP against the deep model.** The best classical model is *B1x random forest, 131 DIP features (proposal + extended)* with macro-F1 0.734, higher than the full deep network (0.691). The difference is not significant (McNemar p = 0.671).
- **Extended DIP features.** Adding the 50 extended features (edges, FFT, local binary patterns, Gabor, SSIM, CIELAB colour change, histogram measures) changes the SVM from 0.629 to 0.676 (+0.047).
- **Strongest single feature family.** Used alone, *histogram measures* reaches macro-F1 0.621; the next is *GLCM texture* (0.596). The weakest is *luminance change statistics* (0.448).
- **A rule with no training.** Thresholding the change of one visible-light index, VARI, gives macro-F1 0.594 with no classifier at all.
- **Does DIP help the deep network?** The network on RGB alone scores 0.641; with the DIP change maps and features it scores 0.691 (+0.050, McNemar p = 0.210).
- **Deep network with extended DIP features.** 0.699 against 0.691 for the standard network (+0.008; McNemar p = 0.207, not significant).
- **Ablation.** Removing one component at a time, the largest drop comes from *without the red band* (-0.025). No ablation differs significantly from FULL (all McNemar p >= 0.05). Differences smaller than about 0.02 are within the spread between seeds.
- **Reference point.** Always predicting the most common class gives macro-F1 0.208.
- **How much does the hidden NIR band matter?** An SVM on the NIR-free DIP features scores 0.676; an SVM that sees NDVI directly scores 0.698.
- **The dNDVI rule checked against real labels.** Applied to these patches, the dNDVI rule agrees with the MapBiomas labels on 59.1% of patches (Cohen kappa 0.329; F1 decline 0.703, stable 0.647, growth 0.217).
- **Fusion.** Averaging the class probabilities of a random forest and the deep network (equal weights, not tuned) gives ensemble macro-F1 0.761, against 0.718 for the deep network alone (McNemar p = 0.001).
- **Where the network looks.** The Grad-CAM peak falls inside the DIP change mask for 42.6% of patches; by chance it would be 32.2%.

## Limits

- Kanha labels are a proxy. They measure a change in greenness, not field-verified forest change; Hansen shows no tree-cover loss there in the period.
- MapBiomas is itself a model product built from Landsat. Its change years are calendar years, while our images are dry-season composites, so some changes fall outside the image dates.
- Growth is rare in two years of imagery, so those patches were found by searching a 165 km region and the classes were balanced by sampling. The scores describe this sample, not the whole region.
- The datasets are small (hundreds of patches), so differences of a few hundredths in macro-F1 are within noise. The confidence intervals and McNemar tests show which differences can be trusted.
- The two experiments use different label definitions and cannot be compared score for score.

## How to reproduce

Code repository: [https://github.com/AFZAL-BASHA-786/ECODIP](https://github.com/AFZAL-BASHA-786/ECODIP). The datasets and intermediate outputs are not stored in the repository; place the datasets under `dataset/` before running the pipeline.

```
pip install -r requirements.txt
python scripts/run_project.py          # everything, restartable
python scripts/make_final_report.py     # rebuild this report only
```

Per-dataset detail: `outputs/kanha/stage5_results/results.md`, `outputs/amazon/stage5_results/results.md`. Method: `README.md`.
