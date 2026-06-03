"""Build AutoVision Market Value Intelligence presentation (.pptx)."""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt
import pptx.oxml.ns as nsmap
from lxml import etree

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "reports" / "figures"
OUT = ROOT / "reports" / "autovision_presentation.pptx"

# ── Colours ──────────────────────────────────────────────────────────────────
INDIGO_DARK  = RGBColor(0x1e, 0x1b, 0x4b)
INDIGO_MID   = RGBColor(0x31, 0x2e, 0x81)
INDIGO_LIGHT = RGBColor(0x4f, 0x46, 0xe5)
GOLD         = RGBColor(0xfb, 0xbf, 0x24)
WHITE        = RGBColor(0xff, 0xff, 0xff)
LAVENDER     = RGBColor(0xc7, 0xd2, 0xfe)
CHIP_BG      = RGBColor(0x2d, 0x27, 0x6b)

SLIDE_W = Inches(13.33)
SLIDE_H = Inches(7.5)


# ── Helpers ───────────────────────────────────────────────────────────────────

def new_prs():
    prs = Presentation()
    prs.slide_width  = SLIDE_W
    prs.slide_height = SLIDE_H
    return prs


def blank_slide(prs):
    blank_layout = prs.slide_layouts[6]
    return prs.slides.add_slide(blank_layout)


def fill_bg(slide, colour: RGBColor):
    background = slide.background
    fill = background.fill
    fill.solid()
    fill.fore_color.rgb = colour


def add_gradient_bg(slide):
    """Approximate gradient by layering two rectangles."""
    from pptx.util import Emu
    from pptx.oxml.ns import qn

    sp_dark = slide.shapes.add_shape(1, 0, 0, SLIDE_W, SLIDE_H)
    sp_dark.fill.solid()
    sp_dark.fill.fore_color.rgb = INDIGO_DARK
    sp_dark.line.fill.background()

    sp_mid = slide.shapes.add_shape(1, Inches(4), 0, SLIDE_W - Inches(4), SLIDE_H)
    sp_mid.fill.solid()
    sp_mid.fill.fore_color.rgb = INDIGO_MID
    sp_mid.line.fill.background()

    # set transparency on the overlay via XML
    sp_mid.fill.fore_color.theme_color  # access to ensure element exists
    solidFill = sp_mid.fill._xPr.find(nsmap.qn('a:solidFill'))
    if solidFill is not None:
        srgb = solidFill.find(nsmap.qn('a:srgbClr'))
        if srgb is not None:
            alpha = etree.SubElement(srgb, nsmap.qn('a:alpha'))
            alpha.set('val', '75000')  # 75% opacity


def txbox(slide, text, left, top, width, height,
          font_size=18, bold=False, colour=WHITE,
          align=PP_ALIGN.LEFT, wrap=True):
    txb = slide.shapes.add_textbox(left, top, width, height)
    txb.word_wrap = wrap
    tf = txb.text_frame
    tf.word_wrap = wrap
    p = tf.paragraphs[0]
    p.alignment = align
    run = p.add_run()
    run.text = text
    run.font.size = Pt(font_size)
    run.font.bold = bold
    run.font.color.rgb = colour
    return txb


def chip(slide, text, left, top, width=Inches(1.8), height=Inches(0.38)):
    box = slide.shapes.add_shape(1, left, top, width, height)
    box.fill.solid()
    box.fill.fore_color.rgb = CHIP_BG
    box.line.color.rgb = GOLD
    box.line.width = Pt(1.2)
    tf = box.text_frame
    tf.word_wrap = False
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    run.font.size = Pt(13)
    run.font.bold = True
    run.font.color.rgb = GOLD


def gold_bar(slide, top=Inches(0.55)):
    bar = slide.shapes.add_shape(1, Inches(0.5), top, Inches(0.08), Inches(0.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = GOLD
    bar.line.fill.background()


def section_label(slide, text, left=Inches(0.65), top=Inches(0.3)):
    txbox(slide, text, left, top, Inches(6), Inches(0.35),
          font_size=10, bold=False, colour=LAVENDER)


def slide_title(slide, text, left=Inches(0.65), top=Inches(0.55),
                width=Inches(12), height=Inches(0.85)):
    txbox(slide, text, left, top, width, height,
          font_size=32, bold=True, colour=WHITE)


def add_image(slide, path, left, top, width, height):
    if Path(path).exists():
        slide.shapes.add_picture(str(path), left, top, width, height)
    else:
        ph = slide.shapes.add_shape(1, left, top, width, height)
        ph.fill.solid()
        ph.fill.fore_color.rgb = RGBColor(0x2d, 0x27, 0x6b)
        ph.line.color.rgb = LAVENDER
        tf = ph.text_frame
        tf.paragraphs[0].runs  # ensure exists
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = Path(path).name
        run.font.size = Pt(10)
        run.font.color.rgb = LAVENDER


def divider(slide, top):
    bar = slide.shapes.add_shape(1, Inches(0.5), top, SLIDE_W - Inches(1), Pt(1.5))
    bar.fill.solid()
    bar.fill.fore_color.rgb = RGBColor(0x4f, 0x46, 0xe5)
    bar.line.fill.background()


def metric_box(slide, label, value, left, top,
               w=Inches(2.8), h=Inches(1.1)):
    box = slide.shapes.add_shape(1, left, top, w, h)
    box.fill.solid()
    box.fill.fore_color.rgb = CHIP_BG
    box.line.color.rgb = GOLD
    box.line.width = Pt(1)
    tf = box.text_frame
    tf.word_wrap = False
    # value (large)
    p1 = tf.paragraphs[0]
    p1.alignment = PP_ALIGN.CENTER
    r1 = p1.add_run()
    r1.text = value
    r1.font.size = Pt(22)
    r1.font.bold = True
    r1.font.color.rgb = GOLD
    # label (small)
    p2 = tf.add_paragraph()
    p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run()
    r2.text = label
    r2.font.size = Pt(11)
    r2.font.color.rgb = LAVENDER


def bullet_list(slide, items, left, top, width, height,
                font_size=16, colour=WHITE, spacing=0.1):
    txb = slide.shapes.add_textbox(left, top, width, height)
    txb.word_wrap = True
    tf = txb.text_frame
    tf.word_wrap = True
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(spacing * 72)
        run = p.add_run()
        run.text = f"▸  {item}"
        run.font.size = Pt(font_size)
        run.font.color.rgb = colour


# ── Slide builders ────────────────────────────────────────────────────────────

def slide_01_title(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)

    # accent line
    acc = sl.shapes.add_shape(1, Inches(0.5), Inches(1.4), Inches(0.1), Inches(2.2))
    acc.fill.solid(); acc.fill.fore_color.rgb = GOLD; acc.line.fill.background()

    txbox(sl, "AUTOVISION INTELLIGENCE", Inches(0.75), Inches(1.3), Inches(10), Inches(0.5),
          font_size=12, bold=False, colour=GOLD)
    txbox(sl, "Used Car Market\nValue Prediction", Inches(0.75), Inches(1.75), Inches(10), Inches(1.8),
          font_size=44, bold=True, colour=WHITE)
    txbox(sl, "US × Pakistan Cross-Market Depreciation Analysis",
          Inches(0.75), Inches(3.5), Inches(9), Inches(0.5),
          font_size=18, bold=False, colour=LAVENDER)

    # chips
    chip(sl, "R² = 0.893", Inches(0.75), Inches(4.3), Inches(1.9))
    chip(sl, "1.2M Listings",  Inches(2.8),  Inches(4.3), Inches(1.9))
    chip(sl, "LightGBM · RF",  Inches(4.85), Inches(4.3), Inches(1.9))

    txbox(sl, "Mehdi Abbas", Inches(0.75), Inches(5.5), Inches(6), Inches(0.4),
          font_size=14, colour=LAVENDER)
    txbox(sl, "June 2026", Inches(0.75), Inches(5.9), Inches(6), Inches(0.35),
          font_size=12, colour=LAVENDER)


def slide_02_problem(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "INTRODUCTION")
    slide_title(sl, "The Problem")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    bullet_list(sl, [
        "Used car pricing is opaque — buyers and sellers lack objective market benchmarks",
        "Information asymmetry leads to overpaying, undercutting, or delayed sales",
        "Existing tools (Kelley Blue Book, etc.) are black-box and US-only",
    ], Inches(0.65), Inches(1.7), Inches(12), Inches(1.8), font_size=17)

    # research questions
    txbox(sl, "Research Questions", Inches(0.65), Inches(3.35), Inches(11), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)

    for i, (q, left) in enumerate([
        ("Can ML accurately predict fair used car market value from listing attributes?", Inches(0.65)),
        ("Do used car markets in Pakistan and the US depreciate at the same rate?",       Inches(6.6)),
    ]):
        box = sl.shapes.add_shape(1, left, Inches(3.8), Inches(5.8), Inches(1.6))
        box.fill.solid(); box.fill.fore_color.rgb = CHIP_BG
        box.line.color.rgb = GOLD; box.line.width = Pt(1)
        tf = box.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        run = p.add_run(); run.text = f"Q{i+1}:  {q}"
        run.font.size = Pt(13); run.font.color.rgb = WHITE


def slide_03_datasets(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "DATA")
    slide_title(sl, "Dataset Overview")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    # TrueCar column
    txbox(sl, "🇺🇸  TrueCar (US)", Inches(0.65), Inches(1.65), Inches(5.5), Inches(0.5),
          font_size=18, bold=True, colour=GOLD)
    bullet_list(sl, [
        "1.2 million listings",
        "Fields: Price · Year · Mileage · Make · Model · City · State",
        "Currency: USD",
        "Coverage: nationwide US market",
    ], Inches(0.65), Inches(2.2), Inches(5.5), Inches(2.5), font_size=15)

    # vertical divider
    vd = sl.shapes.add_shape(1, Inches(6.55), Inches(1.6), Pt(1.5), Inches(4.5))
    vd.fill.solid(); vd.fill.fore_color.rgb = INDIGO_LIGHT; vd.line.fill.background()

    # PakWheels column
    txbox(sl, "🇵🇰  PakWheels (Pakistan)", Inches(6.75), Inches(1.65), Inches(5.9), Inches(0.5),
          font_size=18, bold=True, colour=GOLD)
    bullet_list(sl, [
        "47,608 listings",
        "Fields: Price · Mileage · Make · Fuel Type · Transmission · Engine (cc) · City",
        "Currency: PKR",
        "Coverage: major Pakistani cities",
    ], Inches(6.75), Inches(2.2), Inches(5.9), Inches(2.5), font_size=15)

    # note
    txbox(sl, "⚠  Different currencies (USD vs PKR) — datasets not merged directly. "
             "PriceIndex = price ÷ market median used for cross-market comparison.",
          Inches(0.65), Inches(5.6), Inches(12), Inches(0.7),
          font_size=12, colour=LAVENDER)


def slide_04_pipeline(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "METHODOLOGY")
    slide_title(sl, "Data Pipeline & Feature Engineering")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    # pipeline steps
    steps = ["Raw CSVs", "Clean &\nValidate", "Merge &\nStandardise", "Feature\nEngineering", "Model-Ready\nDataset"]
    colours = [CHIP_BG, CHIP_BG, CHIP_BG, CHIP_BG, RGBColor(0x16, 0x5a, 0x3a)]
    for i, (s, c) in enumerate(zip(steps, colours)):
        bx = sl.shapes.add_shape(1, Inches(0.5 + i * 2.5), Inches(1.7), Inches(2.1), Inches(0.9))
        bx.fill.solid(); bx.fill.fore_color.rgb = c
        bx.line.color.rgb = GOLD; bx.line.width = Pt(1)
        tf = bx.text_frame; tf.word_wrap = True
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        run = p.add_run(); run.text = s
        run.font.size = Pt(13); run.font.bold = True; run.font.color.rgb = WHITE
        if i < 4:
            txbox(sl, "→", Inches(2.5 + i * 2.5), Inches(1.95), Inches(0.4), Inches(0.4),
                  font_size=16, colour=GOLD, align=PP_ALIGN.CENTER)

    # engineered features
    txbox(sl, "Engineered Features", Inches(0.65), Inches(2.85), Inches(5), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)
    feats = ["VehicleAge = reference_year − Year",
             "MileagePerYear = Mileage ÷ VehicleAge",
             "LogPrice = log1p(Price)",
             "LogMileage = log1p(Mileage)",
             "MakeModel = Make + '_' + Model",
             "AgeBucket, MileageBucket (binned)"]
    bullet_list(sl, feats, Inches(0.65), Inches(3.3), Inches(5.8), Inches(3), font_size=14)

    # EDA charts
    txbox(sl, "EDA Highlights", Inches(6.65), Inches(2.85), Inches(5), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)
    add_image(sl, FIGURES / "01_price_distribution.png",
              Inches(6.65), Inches(3.3), Inches(3.0), Inches(1.9))
    add_image(sl, FIGURES / "03_mileage_vs_price.png",
              Inches(9.9), Inches(3.3), Inches(3.0), Inches(1.9))


def slide_05_models(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "MODELLING")
    slide_title(sl, "Model Training & Selection")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    txbox(sl, "6 tree-based models evaluated on 500K TrueCar listings — tuned via cross-validation",
          Inches(0.65), Inches(1.65), Inches(12), Inches(0.45), font_size=15, colour=LAVENDER)

    add_image(sl, FIGURES / "16_model_comparison_rmse.png",
              Inches(0.5), Inches(2.2), Inches(7.5), Inches(4.5))

    # winner box
    box = sl.shapes.add_shape(1, Inches(8.3), Inches(2.6), Inches(4.5), Inches(2.0))
    box.fill.solid(); box.fill.fore_color.rgb = CHIP_BG
    box.line.color.rgb = GOLD; box.line.width = Pt(2)
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "🏆  Winner"; r.font.size = Pt(14); r.font.color.rgb = GOLD; r.font.bold = True
    p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = "Random Forest Tuned"
    r2.font.size = Pt(17); r2.font.bold = True; r2.font.color.rgb = WHITE
    p3 = tf.add_paragraph(); p3.alignment = PP_ALIGN.CENTER
    r3 = p3.add_run(); r3.text = "R² = 0.893  ·  MAE = $2,238"
    r3.font.size = Pt(14); r3.font.color.rgb = LAVENDER

    add_image(sl, FIGURES / "17_model_comparison_r2.png",
              Inches(8.3), Inches(4.8), Inches(4.5), Inches(1.9))


def slide_06_us_results(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "US MODEL RESULTS")
    slide_title(sl, "Prediction Performance & Feature Importance")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    metric_box(sl, "R²",         "0.893",   Inches(0.5),  Inches(1.65), Inches(2.4), Inches(1.0))
    metric_box(sl, "MAE",        "$2,238",  Inches(3.1),  Inches(1.65), Inches(2.4), Inches(1.0))
    metric_box(sl, "RMSE",       "$4,105",  Inches(5.7),  Inches(1.65), Inches(2.4), Inches(1.0))
    metric_box(sl, "Test Rows", "100,000",  Inches(8.3),  Inches(1.65), Inches(2.4), Inches(1.0))

    add_image(sl, FIGURES / "11_actual_vs_predicted.png",
              Inches(0.5), Inches(2.85), Inches(4.0), Inches(3.0))
    add_image(sl, FIGURES / "15_feature_importance.png",
              Inches(4.7), Inches(2.85), Inches(4.3), Inches(3.0))
    add_image(sl, FIGURES / "14_price_positioning_confusion_matrix.png",
              Inches(9.2), Inches(2.85), Inches(3.8), Inches(3.0))

    txbox(sl, "Actual vs Predicted", Inches(0.5), Inches(5.95), Inches(4.0), Inches(0.3),
          font_size=10, colour=LAVENDER, align=PP_ALIGN.CENTER)
    txbox(sl, "Feature Importance", Inches(4.7), Inches(5.95), Inches(4.3), Inches(0.3),
          font_size=10, colour=LAVENDER, align=PP_ALIGN.CENTER)
    txbox(sl, "Price Positioning", Inches(9.2), Inches(5.95), Inches(3.8), Inches(0.3),
          font_size=10, colour=LAVENDER, align=PP_ALIGN.CENTER)


def slide_07_hypothesis(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "PAKISTAN EXTENSION")
    slide_title(sl, "Can We Generalise Across Markets?")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    txbox(sl, "Hypothesis", Inches(0.65), Inches(1.65), Inches(11), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)
    txbox(sl, "Used cars in Pakistan depreciate at the same rate as used cars in the US.",
          Inches(0.65), Inches(2.05), Inches(12), Inches(0.5), font_size=16, colour=WHITE)

    txbox(sl, "Challenge: USD ≠ PKR", Inches(0.65), Inches(2.75), Inches(5.5), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)
    bullet_list(sl, [
        "Raw prices cannot be directly compared across currencies",
        "Solution: normalise to a PriceIndex within each market",
    ], Inches(0.65), Inches(3.15), Inches(5.5), Inches(1.1), font_size=14)

    # formula box
    for label, formula, top in [
        ("PriceIndex", "PriceIndex  =  vehicle price  ÷  market median price", Inches(4.5)),
        ("Regression Model", "log(PriceIndex)  =  β₀  +  β₁·VehicleAge  +  β₂·LogMileage", Inches(5.3)),
    ]:
        txbox(sl, label, Inches(0.65), top, Inches(3), Inches(0.35),
              font_size=12, bold=True, colour=LAVENDER)
        box = sl.shapes.add_shape(1, Inches(0.65), top + Inches(0.38), Inches(11.8), Inches(0.55))
        box.fill.solid(); box.fill.fore_color.rgb = CHIP_BG
        box.line.color.rgb = GOLD; box.line.width = Pt(1)
        tf = box.text_frame; tf.word_wrap = False
        p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        run = p.add_run(); run.text = formula
        run.font.size = Pt(16); run.font.bold = True; run.font.color.rgb = WHITE

    txbox(sl, "β₁ is the key: a more negative β₁ means faster depreciation with vehicle age.",
          Inches(0.65), Inches(6.55), Inches(12), Inches(0.5), font_size=12, colour=LAVENDER)


def slide_08_pak_results(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "PAKISTAN MODEL")
    slide_title(sl, "PakWheels Model Results")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    metric_box(sl, "R²",            "0.93",    Inches(0.5),  Inches(1.65), Inches(2.6), Inches(1.0))
    metric_box(sl, "Training Size", "47,608",  Inches(3.3),  Inches(1.65), Inches(2.6), Inches(1.0))
    metric_box(sl, "Algorithm",     "LightGBM",Inches(6.1),  Inches(1.65), Inches(2.6), Inches(1.0))
    metric_box(sl, "Top Feature",   "Engine CC",Inches(8.9), Inches(1.65), Inches(3.0), Inches(1.0))

    add_image(sl, FIGURES / "18_price_index_by_vehicle_age_market.png",
              Inches(0.5), Inches(2.85), Inches(6.0), Inches(3.8))
    add_image(sl, FIGURES / "20_common_make_depreciation_curves.png",
              Inches(6.8), Inches(2.85), Inches(6.0), Inches(3.8))

    txbox(sl, "PriceIndex by Vehicle Age", Inches(0.5), Inches(6.75), Inches(6.0), Inches(0.3),
          font_size=10, colour=LAVENDER, align=PP_ALIGN.CENTER)
    txbox(sl, "Depreciation Curves by Make", Inches(6.8), Inches(6.75), Inches(6.0), Inches(0.3),
          font_size=10, colour=LAVENDER, align=PP_ALIGN.CENTER)


def slide_09_finding(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "CROSS-MARKET FINDING")
    slide_title(sl, "Depreciation Comparison: US vs Pakistan")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    # comparison table
    headers = ["Market", "Age Coefficient (β₁)", "Approx. Yearly Loss", "LogMileage Coeff"]
    rows = [
        ["🇺🇸  US (TrueCar)",       "−0.0719",  "−6.94% / year",  "−0.0893"],
        ["🇵🇰  Pakistan (PakWheels)","−0.0628",  "−6.09% / year",  "+0.0070"],
    ]

    col_w = [Inches(2.8), Inches(2.8), Inches(2.8), Inches(2.8)]
    col_x = [Inches(0.5), Inches(3.4), Inches(6.3), Inches(9.2)]
    row_h = Inches(0.55)

    for ci, (h, x, w) in enumerate(zip(headers, col_x, col_w)):
        hb = sl.shapes.add_shape(1, x, Inches(1.65), w, row_h)
        hb.fill.solid(); hb.fill.fore_color.rgb = INDIGO_LIGHT; hb.line.fill.background()
        tf = hb.text_frame; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = h; r.font.size = Pt(13); r.font.bold = True; r.font.color.rgb = WHITE

    for ri, row in enumerate(rows):
        bg = CHIP_BG if ri % 2 == 0 else RGBColor(0x25, 0x22, 0x6a)
        for ci, (val, x, w) in enumerate(zip(row, col_x, col_w)):
            cb = sl.shapes.add_shape(1, x, Inches(1.65) + row_h * (ri + 1), w, row_h)
            cb.fill.solid(); cb.fill.fore_color.rgb = bg; cb.line.fill.background()
            tf = cb.text_frame; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
            r = p.add_run(); r.text = val
            r.font.size = Pt(14); r.font.color.rgb = GOLD if ci == 2 else WHITE

    add_image(sl, FIGURES / "20_common_make_depreciation_curves.png",
              Inches(0.5), Inches(3.35), Inches(6.1), Inches(3.0))

    # finding callout
    box = sl.shapes.add_shape(1, Inches(6.8), Inches(3.35), Inches(6.0), Inches(3.0))
    box.fill.solid(); box.fill.fore_color.rgb = CHIP_BG
    box.line.color.rgb = GOLD; box.line.width = Pt(2)
    tf = box.text_frame; tf.word_wrap = True
    p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "Key Finding"; r.font.size = Pt(14); r.font.bold = True; r.font.color.rgb = GOLD
    for line in [
        "US cars lose ~6.94% of relative",
        "value per year vs ~6.09% in Pakistan.",
        "",
        "The US market depreciates slightly",
        "faster — but the difference is small.",
        "",
        "Markets behave similarly; local factors",
        "(import duties, engine preference) explain",
        "the mileage coefficient divergence.",
    ]:
        p2 = tf.add_paragraph(); p2.alignment = PP_ALIGN.CENTER
        r2 = p2.add_run(); r2.text = line
        r2.font.size = Pt(13); r2.font.color.rgb = WHITE if line else WHITE


def slide_10_apps(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "DEPLOYMENT")
    slide_title(sl, "Streamlit Apps — Live Demo")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    # US app
    txbox(sl, "🇺🇸  US Market Value Predictor", Inches(0.5), Inches(1.65), Inches(6.1), Inches(0.45),
          font_size=16, bold=True, colour=GOLD)
    bullet_list(sl, [
        "Inputs: Make · Model · Year · Mileage · City · State",
        "Output: Predicted fair market value + ±15% bounds",
        "Price verdict: Underpriced / Fairly Priced / Overpriced",
        "Trained on 500K TrueCar listings  |  R² = 0.893",
    ], Inches(0.5), Inches(2.15), Inches(6.1), Inches(2.2), font_size=14)
    box = sl.shapes.add_shape(1, Inches(0.5), Inches(4.45), Inches(6.1), Inches(0.4))
    box.fill.solid(); box.fill.fore_color.rgb = CHIP_BG; box.line.color.rgb = GOLD; box.line.width = Pt(1)
    tf = box.text_frame; p = tf.paragraphs[0]; p.alignment = PP_ALIGN.CENTER
    r = p.add_run(); r.text = "streamlit run app.py"
    r.font.size = Pt(13); r.font.bold = True; r.font.color.rgb = WHITE

    # vertical divider
    vd = sl.shapes.add_shape(1, Inches(6.72), Inches(1.6), Pt(1.5), Inches(4.5))
    vd.fill.solid(); vd.fill.fore_color.rgb = INDIGO_LIGHT; vd.line.fill.background()

    # Pakistan app
    txbox(sl, "🇵🇰  Pakistan Value Forecaster", Inches(6.85), Inches(1.65), Inches(6.0), Inches(0.45),
          font_size=16, bold=True, colour=GOLD)
    bullet_list(sl, [
        "Inputs: Make · Model · Year · Mileage · Fuel · Transmission · Engine CC · City",
        "Output: 10-year depreciation curve (line chart + table in Lakhs PKR)",
        "Sell/Hold recommendation based on steepest value-drop year",
        "Trained on 47K PakWheels listings  |  R² = 0.93",
    ], Inches(6.85), Inches(2.15), Inches(6.0), Inches(2.2), font_size=14)
    box2 = sl.shapes.add_shape(1, Inches(6.85), Inches(4.45), Inches(6.0), Inches(0.4))
    box2.fill.solid(); box2.fill.fore_color.rgb = CHIP_BG; box2.line.color.rgb = GOLD; box2.line.width = Pt(1)
    tf2 = box2.text_frame; p2 = tf2.paragraphs[0]; p2.alignment = PP_ALIGN.CENTER
    r2 = p2.add_run(); r2.text = "streamlit run app_pakistan.py"
    r2.font.size = Pt(13); r2.font.bold = True; r2.font.color.rgb = WHITE

    txbox(sl, "Both apps load pre-trained .joblib models from the /models directory — no retraining required.",
          Inches(0.5), Inches(5.15), Inches(12.3), Inches(0.4), font_size=12, colour=LAVENDER)


def slide_11_conclusion(prs):
    sl = blank_slide(prs)
    add_gradient_bg(sl)
    section_label(sl, "CONCLUSION")
    slide_title(sl, "Summary & Future Work")
    gold_bar(sl, Inches(0.55))
    divider(sl, Inches(1.5))

    txbox(sl, "Contributions", Inches(0.65), Inches(1.65), Inches(5.5), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)
    bullet_list(sl, [
        "US price prediction model: R² = 0.893, MAE = $2,238 on 1.2M listings",
        "Price positioning layer: classifies listings as Underpriced / Fair / Overpriced",
        "Cross-market finding: US depreciates 6.94%/yr vs Pakistan 6.09%/yr",
    ], Inches(0.65), Inches(2.1), Inches(5.5), Inches(1.8), font_size=15)

    txbox(sl, "Limitations", Inches(0.65), Inches(4.05), Inches(5.5), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)
    bullet_list(sl, [
        "TrueCar data capped at 2018 — no post-pandemic price surge",
        "No real-time scraping pipeline",
        "PakWheels mileage reported in km; conversion assumed",
    ], Inches(0.65), Inches(4.5), Inches(5.5), Inches(1.6), font_size=14, colour=LAVENDER)

    txbox(sl, "Future Work", Inches(6.85), Inches(1.65), Inches(5.9), Inches(0.4),
          font_size=14, bold=True, colour=GOLD)
    bullet_list(sl, [
        "Deep learning (neural network regression)",
        "Transfer learning: fine-tune US model on Pakistani data",
        "Live scraping pipeline for real-time market tracking",
        "Cloud deployment (Streamlit Cloud / HuggingFace Spaces)",
        "Expand to additional markets (UK, UAE, Canada)",
    ], Inches(6.85), Inches(2.1), Inches(5.9), Inches(3.0), font_size=15)

    txbox(sl, "Thank you", Inches(6.85), Inches(5.2), Inches(5.9), Inches(0.55),
          font_size=28, bold=True, colour=GOLD, align=PP_ALIGN.LEFT)
    txbox(sl, "Questions welcome", Inches(6.85), Inches(5.8), Inches(5.9), Inches(0.35),
          font_size=14, colour=LAVENDER, align=PP_ALIGN.LEFT)


# ── Main ──────────────────────────────────────────────────────────────────────

def build():
    prs = new_prs()
    slide_01_title(prs)
    slide_02_problem(prs)
    slide_03_datasets(prs)
    slide_04_pipeline(prs)
    slide_05_models(prs)
    slide_06_us_results(prs)
    slide_07_hypothesis(prs)
    slide_08_pak_results(prs)
    slide_09_finding(prs)
    slide_10_apps(prs)
    slide_11_conclusion(prs)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    prs.save(OUT)
    print(f"Saved: {OUT}")


if __name__ == "__main__":
    build()
