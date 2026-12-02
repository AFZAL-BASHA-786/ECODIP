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
