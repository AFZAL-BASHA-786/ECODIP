"""Build EcoDIP_Net_Presentation.pptx from the finished report and its figures (no experiment is run).

Usage:  python scripts/make_presentation.py
"""
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "EcoDIP_Net_Presentation.pptx"
BLACK, WHITE, LIGHT, EDGE = RGBColor(0, 0, 0), RGBColor(255, 255, 255), RGBColor(0xF2, 0xF2, 0xF2), "BFBFBF"
FONT = "Calibri"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
TITLE_ONLY = prs.slide_layouts[5]
MARGIN = 0.6


def fig(*parts):
    return str(ROOT.joinpath(*parts))


def style_run(r, size, bold=False, italic=False):
    r.font.name, r.font.size, r.font.bold, r.font.italic = FONT, Pt(size), bold, italic
    r.font.color.rgb = BLACK


def new_slide(title, size=30):
    s = prs.slides.add_slide(TITLE_ONLY)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = WHITE
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(MARGIN), Inches(0.35), Inches(13.333 - 2 * MARGIN), Inches(0.9)
    tf = t.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.LEFT
    r = p.add_run()
    r.text = title
    style_run(r, size, bold=True)
    # thin black rule under the title
    ln = s.shapes.add_connector(1, Inches(MARGIN), Inches(1.28), Inches(13.333 - MARGIN), Inches(1.28))
    ln.line.color.rgb, ln.line.width = BLACK, Pt(1.25)
    return s


def add_text(slide, items, x, y, w, h, size=18, bullet=True, space=8, align=PP_ALIGN.LEFT):
    """items: list of str or (bold_lead, rest). Bullets are drawn as a real bullet character."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_after = Pt(space)
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(int(Inches(0.28))))
            pPr.set("indent", str(-int(Inches(0.28))))
            bu = etree.SubElement(pPr, qn("a:buChar"))
            bu.set("char", "•")
        lead, rest = it if isinstance(it, tuple) else (None, it)
        if lead:
            r = p.add_run()
            r.text = lead + " "
            style_run(r, size, bold=True)
        r = p.add_run()
        r.text = rest
        style_run(r, size)
    return tb


def add_picture(slide, path, x, y, w=None, h=None):
    return slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w) if w else None, Inches(h) if h else None)


def set_border(cell, color=EDGE, width=9525):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnL", "a:lnR", "a:lnT", "a:lnB"):
        for old in tcPr.findall(qn(tag)):
            tcPr.remove(old)
        ln = etree.SubElement(tcPr, qn(tag), w=str(width), cap="flat", cmpd="sng", algn="ctr")
        sf = etree.SubElement(ln, qn("a:solidFill"))
        etree.SubElement(sf, qn("a:srgbClr"), val=color)
        etree.SubElement(ln, qn("a:prstDash"), val="solid")
    # borders must precede the fill element in the schema: move the fill to the end
    for f in tcPr.findall(qn("a:solidFill")):
        tcPr.remove(f)
        tcPr.append(f)


def add_table(slide, rows, x, y, w, col_w, row_h, size=14, bold_cells=(), first_col_bold=True):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows)))
    tbl = shape.table
    tblPr = tbl._tbl.tblPr
    for a in ("firstRow", "bandRow"):
        tblPr.set(a, "0")
    sid = tblPr.find(qn("a:tableStyleId"))
    if sid is None:
        sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"          # "No Style, No Grid"
    for j, cw in enumerate(col_w):
        tbl.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        tbl.rows[i].height = Inches(row_h)
        for j, txt in enumerate(row):
            c = tbl.cell(i, j)
            c.margin_left = c.margin_right = Inches(0.1)
            c.margin_top = c.margin_bottom = Inches(0.05)
            c.vertical_anchor = MSO_ANCHOR.MIDDLE
            c.fill.solid()
            c.fill.fore_color.rgb = LIGHT if i == 0 else WHITE
            tf = c.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = txt
            style_run(r, size, bold=(i == 0 or (first_col_bold and j == 0) or (i, j) in bold_cells))
            set_border(c)
    return shape


# ------------------------------------------------------------------ 1. title
s = prs.slides.add_slide(prs.slide_layouts[6])
s.background.fill.solid()
s.background.fill.fore_color.rgb = WHITE
add_text(s, ["EcoDIP-Net: Classifying Forest Change with Classical Image Processing and a Deep Model"],
         0.9, 1.1, 11.5, 2.0, size=40, bullet=False, align=PP_ALIGN.LEFT)
s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
ln = s.shapes.add_connector(1, Inches(0.95), Inches(3.35), Inches(12.4), Inches(3.35))
ln.line.color.rgb, ln.line.width = BLACK, Pt(1.5)
add_text(s, ["Digital Image Processing Course Project"], 0.9, 3.5, 11.5, 0.7, size=26, bullet=False)
add_text(s, [("Afzal Basha Shaik", "(2025201097)"), ("Aringi Vinay Chaitanya", "(2025201041)"),
             ("P. Sriram", "(2025201074)")], 0.9, 4.5, 11.5, 1.8, size=22, bullet=False, space=6)

link = add_text(s, ["Code: https://github.com/AFZAL-BASHA-786/ECODIP"], 0.9, 6.45, 11.5, 0.5, size=18, bullet=False)
link.text_frame.paragraphs[0].runs[0].hyperlink.address = "https://github.com/AFZAL-BASHA-786/ECODIP"

# ------------------------------------------------------------------ 2. problem
s = new_slide("Problem Statement and Motivation")
add_text(s, [
    ("Task:", "classify a forest patch seen at two dates (T0, then T1) as Decline, Stable or Growth."),
    ("Inputs allowed:", "Sentinel-2 red, green, blue; Sentinel-1 radar (VV, VH in dB); terrain (elevation, slope)."),
    ("No near-infrared:", "NIR is never shown to a model. The Kanha labels are computed from NDVI, so NIR would "
                          "leak the answer. The study tests what visible light, radar and DIP can recover."),
    ("Core question:", "how well does a classical DIP pipeline compare with a deep network, and do the two "
                       "complement each other?"),
], 0.8, 1.7, 11.8, 5.2, size=24, space=16)

# ------------------------------------------------------------------ 3. regions
s = new_slide("Study Regions and Label Validation")
rows = [["", "Kanha Tiger Reserve, India", "Brazilian Amazon (Mato Grosso)"],
        ["Patches", "365 patches of about 640 m", "550 patches of 700 m (150 Decline, 250 Stable, 150 Growth)"],
        ["Labels", "Automatic dNDVI proxy: median ± 1.0 × MAD", "MapBiomas reference land-cover maps"],
        ["Evaluation", "5-fold CV, 5 km spatial blocks", "5-fold CV, 10 km spatial blocks"],
        ["What the label measures", "Canopy greenness change", "Forest clearing and regrowth"],
        ["Hansen tree-cover loss", "0% in every patch", "32.0% in Decline vs 2.8% in Stable"],
        ["Dynamic World agreement", "64.1% of patches", "70.2% of patches"]]
add_table(s, rows, 0.6, 1.65, 12.13, [2.9, 4.3, 4.93], 0.72, size=16)
add_text(s, ["Two independent reference maps (Hansen, Dynamic World) check that the labels carry real signal."],
         0.6, 6.85, 12.1, 0.5, size=16, bullet=False)

# ------------------------------------------------------------------ 4. pipeline
s = new_slide("End-to-End Project Pipeline")
add_picture(s, fig("docs", "workflow.png"), 0.5, 1.5, h=5.7)
add_text(s, [
    ("1  Data:", "patches, labels, spatial-block CV folds"),
    ("2  Baseline:", "training-free colour index"),
    ("3  DIP features:", "131 features for SVM and random forest"),
    ("4  Deep networks:", "plain RGB vs EcoDIP-Net"),
    ("5  Fusion:", "equal-weight classical + deep average"),
    ("6  Evaluation:", "15 settings × 3 seeds; macro-F1, bootstrap 95% CI, McNemar test"),
], 8.3, 1.6, 4.5, 5.4, size=16, bullet=False, space=12)

# ------------------------------------------------------------------ 5. DIP features
s = new_slide("Classical DIP Feature Pipeline: 131 Features")
add_text(s, [("Original DIP (81 features)", "")], 0.6, 1.5, 6.0, 0.5, size=20, bullet=False)
add_text(s, [
    ("Preprocessing:", "reflectance scaling; CLAHE on L*; 5 × 5 Lee speckle filter (ENL ↑ about 6×, SSI < 1)"),
    ("Change maps:", "radar log-ratio, ΔL*, median normalisation, 3 × 3 Gaussian"),
    ("Segmentation:", "multi-Otsu, then opening, closing, reconstruction, small-object removal (14 optical + 28 radar mask features)"),
    ("Texture and terrain:", "GLCM (24), radar statistics (8), luminance statistics (4), DEM (3)"),
], 0.6, 2.05, 6.0, 5.0, size=19, space=14)
add_text(s, [("Extended DIP (50 features)", "")], 6.9, 1.5, 6.0, 0.5, size=20, bullet=False)
add_text(s, [
    ("Edges:", "Sobel, Canny, Laplacian (9)"),
    ("Frequency domain:", "2-D FFT spectrum (9)"),
    ("Local texture:", "uniform LBP (11), Gabor filter bank (6)"),
    ("Image comparison:", "SSIM and correlation (3), histogram distances (6)"),
    ("Colour science:", "CIELAB Δa*, Δb*, ΔE (6)"),
], 6.9, 2.05, 5.9, 5.0, size=19, space=14)
ln = s.shapes.add_connector(1, Inches(6.75), Inches(1.6), Inches(6.75), Inches(6.7))
ln.line.color.rgb, ln.line.width = RGBColor(0xBF, 0xBF, 0xBF), Pt(1)

# ------------------------------------------------------------------ 6. DIP figures
s = new_slide("DIP Pipeline in Action: Decline Patches")
K = ("outputs", "kanha", "stage2_preprocessing", "gallery", "decline1_p05107_")
A = ("outputs", "amazon", "stage2_preprocessing", "gallery", "decline1_a0150_0187_")
for x, hdr, base in ((0.9, "Kanha: canopy browning", K), (7.2, "Amazon: structural clearing", A)):
    add_text(s, [hdr], x, 1.38, 5.2, 0.45, size=18, bullet=False)
    s.shapes[-1].text_frame.paragraphs[0].runs[0].font.bold = True
    add_picture(s, fig(*base[:-1], base[-1] + "3_threshold_morphology.png"), x, 1.85, w=5.2)
    add_picture(s, fig(*base[:-1], base[-1] + "4_edges_fft_texture.png"), x, 4.6, w=5.2)
add_text(s, ["Top: multi-Otsu change masks and the morphology chain.  Bottom: edges, FFT spectrum, LBP, Gabor."],
         0.9, 6.9, 11.6, 0.4, size=14, bullet=False)

# ------------------------------------------------------------------ 7. models
s = new_slide("Model Architectures and Experimental Setup")
add_text(s, [
    ("No-ML baseline:", "visible-light index (ExG, VARI, CIELAB a*, L*), change thresholded at median ± k·MAD."),
    ("Classical models:", "RBF SVM (C = 1) and random forest (500 trees) on 81 and 131 standardised DIP features."),
    ("Plain RGB network (B2):", "Siamese ResNet-18 on the raw RGB pair only."),
    ("EcoDIP-Net:", "CLAHE-RGB Siamese ResNet-18 (1024-d) + 4-layer CNN on VV, VH, ΔL* change maps (128-d) "
                    "+ MLP on the DIP features (64-d) → 1216-d → dropout 0.5 → dense 128 → 3 classes."),
    ("Training and fusion:", "weighted cross-entropy, AdamW, batch 16, up to 20 epochs. Fusion averages the random-forest "
                             "and EcoDIP-Net probabilities with equal weights, untuned."),
], 0.7, 1.55, 12.0, 5.6, size=21, space=16)

# ------------------------------------------------------------------ 8. results table
s = new_slide("Final Results: Macro-F1")
rows = [["Method", "Kanha", "Amazon"],
        ["Always predict the most common class", "0.291", "0.208"],
        ["Best training-free colour-index rule", "0.694 (ExG)", "0.594 (VARI)"],
        ["Best classical model on DIP features", "0.577 (SVM)", "0.734 (random forest)"],
        ["Deep network on RGB only", "0.447", "0.641"],
        ["EcoDIP-Net (deep network + DIP inputs)", "0.503", "0.691"],
        ["EcoDIP-Net + extended DIP features", "0.527", "0.699"],
        ["Random forest + EcoDIP-Net fusion", "0.589", "0.761"]]
add_table(s, rows, 0.9, 1.6, 11.5, [6.3, 2.5, 2.7], 0.6, size=18, bold_cells={(2, 1), (7, 2)})
add_text(s, ["Macro-F1: 0 is useless, 1 is perfect; all three classes count equally. Fusion is a seed-ensemble score "
             "(EcoDIP-Net alone: 0.515 and 0.718). Best result per dataset in bold."],
         0.9, 6.6, 11.5, 0.7, size=14, bullet=False)

# ------------------------------------------------------------------ 9. findings
s = new_slide("Key Findings")
add_text(s, [
    ("Classical DIP matches the deep network.", "The best classical model is at least as good as EcoDIP-Net on both "
     "datasets; neither gap is significant (McNemar p = 0.07 and p = 0.67)."),
    ("On Kanha, no classifier is needed.", "Thresholding the excess-green change scores 0.694, above every trained model."),
    ("Classical and deep are complementary.", "Equal-weight fusion beats EcoDIP-Net alone on both datasets "
     "(p < 0.001 and p = 0.001) and is the best Amazon model (0.761)."),
    ("Extended DIP features help.", "SVM +0.047 on both datasets; in EcoDIP-Net +0.024 on Kanha (p = 0.004)."),
    ("DIP inputs help the deep network,", "about +0.05 on both datasets, mostly for the Growth class in the Amazon "
     "(52% to 66% accuracy)."),
], 0.7, 1.55, 12.0, 5.6, size=22, space=18)

# ------------------------------------------------------------------ 10. robustness
s = new_slide("Ablations, Feature Families and Robustness")
add_text(s, [
    ("Ablations:", "removing Lee, morphology, GLCM, radar, CLAHE or terrain never lowers the score significantly; "
                   "removing the red band hurts most (−0.073 Kanha, −0.025 Amazon)."),
    ("Useful features follow the label:", "Kanha favours CIELAB colour change (0.587); the Amazon favours "
                                           "histogram (0.621) and GLCM texture (0.596)."),
    ("Hiding NIR costs little:", "Amazon SVM scores 0.676 without NIR and 0.698 with NDVI."),
    ("Not robust:", "on Kanha, classical vs deep depends on the label threshold; differences of a few hundredths "
                    "are within noise."),
], 0.6, 1.55, 6.3, 5.6, size=18, space=16)
add_picture(s, fig("outputs", "amazon", "stage5_results", "macro_f1_runs.png"), 7.0, 2.1, w=5.8)
add_text(s, ["Amazon: macro-F1 of every run"], 7.0, 5.0, 5.8, 0.4, size=14, bullet=False)

# ------------------------------------------------------------------ 11. limits + conclusion
s = new_slide("Limitations and Conclusions")
add_text(s, [("Limitations", "")], 0.6, 1.5, 6.0, 0.6, size=24, bullet=False)
add_text(s, [
    "Kanha labels are a greenness proxy; Hansen finds no tree-cover loss there.",
    "MapBiomas is itself a model product, and its change years are calendar years.",
    "Few hundred patches: small score differences are within noise.",
    "The two experiments use different label definitions and cannot be compared score for score.",
], 0.6, 2.2, 6.0, 5.0, size=20, space=14)
add_text(s, [("Conclusions", "")], 6.9, 1.5, 6.0, 0.6, size=24, bullet=False)
add_text(s, [
    "Classical DIP is a strong baseline: as good as the deep model with far less machinery.",
    "DIP features and inputs add value to both classical and deep models.",
    "The best results come from combining classical and deep models.",
], 6.9, 2.2, 5.9, 5.0, size=20, space=14)
ln = s.shapes.add_connector(1, Inches(6.75), Inches(1.6), Inches(6.75), Inches(6.7))
ln.line.color.rgb, ln.line.width = RGBColor(0xBF, 0xBF, 0xBF), Pt(1)

prs.save(OUT)
print("saved", OUT)
