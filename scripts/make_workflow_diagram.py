"""Draw the end-to-end workflow diagram (black and white) to docs/workflow.png. Pure matplotlib; no data needed."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

OUT = Path(__file__).resolve().parents[1] / "docs" / "workflow.png"
fig, ax = plt.subplots(figsize=(10, 7.4))
ax.set_xlim(0, 100)
ax.set_ylim(-1, 74)
ax.axis("off")


def box(x, y, w, h, text, fill="white", bold=False, size=9.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.25,rounding_size=1.0", fc=fill, ec="black", lw=1.3))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color="black",
            fontweight="bold" if bold else "normal", linespacing=1.35)


def arrow(x0, y0, x1, y1):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                arrowprops=dict(arrowstyle="-|>", color="black", lw=1.3, shrinkA=0, shrinkB=0))


GRAY, LIGHT = "#d9d9d9", "#f2f2f2"
# inputs
for x, t in ((3, "Sentinel-2\nRGB, T0 and T1"), (36, "Sentinel-1 radar\nVV, VH, T0 and T1"),
             (69, "Terrain\nelevation, slope")):
    box(x, 64, 28, 8, t, LIGHT)
    arrow(x + 14, 64, 50, 57.2)
# stage 1
box(15, 48, 70, 9, "1. Data and labels\npatches, proxy (Kanha) or MapBiomas (Amazon) labels,\n"
    "5-fold spatial-block cross-validation", GRAY, True, 9)
# stages 2-4
cols = [(1, "2. No-ML baseline\n\ngreenness colour index\n(ExG, VARI, CIELAB a*, L*)\nchange thresholded at\n"
            "median ± k·MAD"),
        (35, "3. DIP feature pipeline\n\n81 original + 50 extended\n= 131 features\n\nSVM  |  random forest"),
        (69, "4. Deep networks\n\nB2: plain RGB Siamese ResNet-18\nEcoDIP-Net: RGB + DIP change\n"
             "maps + DIP feature vector")]
for x, t in cols:
    box(x, 26, 30, 17, t, "white")
    arrow(x + 15, 48, x + 15, 43.2)
# fusion
box(35, 12, 64, 9, "5. Fusion\nequal-weight average of random-forest and\nEcoDIP-Net class probabilities", GRAY, True, 9)
arrow(50, 26, 50, 21.2)
arrow(84, 26, 84, 21.2)
# evaluation
box(30, 0, 69, 8, "6. Evaluation\n15 settings x 3 seeds: macro-F1, bootstrap CI, McNemar test", GRAY, True, 9)
arrow(66, 12, 66, 8.2)
ax.plot([16, 16], [26, 4], color="black", lw=1.3)
arrow(16, 4, 29.8, 4)
OUT.parent.mkdir(exist_ok=True)
fig.savefig(OUT, dpi=220, facecolor="white", bbox_inches="tight")
print("written", OUT)
