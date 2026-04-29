"""
Build a UGP-style PDF report for the ERWIN project.
Uses reportlab + matplotlib for clean LaTeX-style output.
"""

import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, inch
from reportlab.lib.enums import TA_JUSTIFY, TA_CENTER, TA_LEFT
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image,
    Table, TableStyle, KeepTogether, Frame, PageTemplate, NextPageTemplate,
)
from reportlab.platypus.tableofcontents import TableOfContents
from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.lines import Line2D
import numpy as np

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
FIG_DIR = os.path.join(OUT_DIR, "_report_figs")
os.makedirs(FIG_DIR, exist_ok=True)
PDF_PATH = os.path.join(OUT_DIR, "ERWIN_UGP_Report.pdf")

# ----------------------------------------------------------------------------
# Matplotlib styling — clean, LaTeX-ish
# ----------------------------------------------------------------------------
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "Liberation Serif"],
    "mathtext.fontset": "stix",
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.8,
})

# ----------------------------------------------------------------------------
# Figure 1 — High-level pipeline (end-to-end)
# ----------------------------------------------------------------------------
def fig_pipeline():
    """
    Clean three-row pipeline. 4 columns x 3 rows. Generous spacing between
    rows so arrow-labels never sit next to a box. Arrows are box-edge to
    box-edge and strictly horizontal or vertical.
    """
    fig, ax = plt.subplots(figsize=(9.4, 6.4))
    ax.set_xlim(0, 34); ax.set_ylim(0, 18)
    ax.axis("off")

    BW, BH = 4.4, 1.5    # box width/height
    # column centres on a 4-column grid with WIDE gaps for labels:
    cx = [4.0, 12.0, 20.0, 28.0]
    # row centres:
    ry = [15.0, 9.0, 3.0]

    def box(col, row, text, fc):
        x = cx[col] - BW/2
        y = ry[row] - BH/2
        ax.add_patch(FancyBboxPatch((x, y), BW, BH,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            linewidth=0.9, edgecolor="#333", facecolor=fc))
        ax.text(cx[col], ry[row], text,
                ha="center", va="center", fontsize=9.5)

    def harrow(col_a, col_b, row, label=None, reverse=False):
        y = ry[row]
        x1 = cx[col_a] + BW/2 + 0.1
        x2 = cx[col_b] - BW/2 - 0.1
        if reverse:
            ax.add_patch(FancyArrowPatch((x2, y), (x1, y),
                arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#333"))
        else:
            ax.add_patch(FancyArrowPatch((x1, y), (x2, y),
                arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#333"))
        if label:
            xm = (cx[col_a] + cx[col_b]) / 2
            ax.text(xm, y + 0.55, label, ha="center", va="bottom",
                    fontsize=8.5, style="italic", color="#444")

    def varrow(col, row_a, row_b, label=None, label_side="right"):
        x = cx[col]
        y1 = ry[row_a] - BH/2 - 0.1
        y2 = ry[row_b] + BH/2 + 0.1
        ax.add_patch(FancyArrowPatch((x, y1), (x, y2),
            arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#333"))
        if label:
            ym = (y1 + y2) / 2
            dx = 0.45 if label_side == "right" else -0.45
            ha = "left" if label_side == "right" else "right"
            ax.text(x + dx, ym, label, ha=ha, va="center",
                    fontsize=8.5, style="italic", color="#444")

    # Row 0 (top) - text path
    box(0, 0, "User Input\n(Tkinter UI)",   "#dde8ff")
    box(1, 0, "LLM\n(OpenRouter)",          "#fde6c8")
    box(2, 0, "Sentence\nBuilder",          "#fde6c8")
    box(3, 0, "TTS Engine\n(local / cloud)", "#fde6c8")
    harrow(0, 1, 0, label="user text")
    harrow(1, 2, 0, label="tokens")
    harrow(2, 3, 0, label="chunk")

    # Row 1 (middle) - audio + face path. Order right-to-left so ML backend
    # sits under TTS.
    box(3, 1, "ML Backend\n(Flask)",        "#d6f1d6")
    box(2, 1, "audio_queue\n(synced)",      "#dde8ff")
    box(1, 1, "playback\nworker",           "#dde8ff")
    box(0, 1, "default-anim\nthread (idle)", "#dde8ff")
    varrow(3, 0, 1, label="audio bytes")
    harrow(2, 3, 1, label="blendshapes", reverse=True)
    harrow(1, 2, 1, label="(audio, frames)", reverse=True)
    harrow(0, 1, 1, label="blend", reverse=True)

    # Row 2 (bottom) - outputs
    box(0, 2, "Pygame\naudio",              "#fdd8d8")
    box(1, 2, "LiveLink UDP",               "#fdd8d8")
    box(2, 2, "Emote Socket",               "#fdd8d8")
    box(3, 2, "MetaHuman",                  "#f4d4f4")
    # vertical drops from playback worker to outputs
    varrow(0, 1, 2, label="audio")
    varrow(1, 1, 2, label="face frames")
    varrow(2, 1, 2, label="emotes")
    # horizontal flow at the bottom into MetaHuman
    harrow(0, 1, 2)
    harrow(1, 2, 2)
    harrow(2, 3, 2)

    ax.set_title("End-to-end ERWIN Conversation Pipeline",
                 fontsize=12, pad=10)
    p = os.path.join(FIG_DIR, "fig_pipeline.png")
    fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Figure 2 — Audio feature extraction
# A 5-row layered diagram. Each row is a separate "stage" with a clear gap.
# ----------------------------------------------------------------------------
def fig_features():
    """
    Vertical 5-row pipeline. Branching is done as two short verticals
    coming out of the bottom corners of the framing box and going into the
    top of each feature box; merging is the mirror image. Every arrow is
    clipped to the corresponding box edge so nothing crosses through text.
    """
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ax.set_xlim(0, 30); ax.set_ylim(0, 22)
    ax.axis("off")

    # Boxes are stored as (cx, cy, w, h) so we can edge-clip arrows.
    boxes = {}
    def box(name, cx, cy, t, fc, w=8.0, h=2.0):
        ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            edgecolor="#333", facecolor=fc, lw=0.9))
        ax.text(cx, cy, t, ha="center", va="center", fontsize=9.5)
        boxes[name] = (cx, cy, w, h)

    def edge_point(name, side):
        cx, cy, w, h = boxes[name]
        if side == "top":     return (cx, cy + h/2)
        if side == "bottom":  return (cx, cy - h/2)
        if side == "left":    return (cx - w/2, cy)
        if side == "right":   return (cx + w/2, cy)
        # corners: "tl","tr","bl","br"
        sgn_x = -1 if "l" in side else 1
        sgn_y =  1 if "t" in side else -1
        return (cx + sgn_x * w * 0.32, cy + sgn_y * h/2)

    def arrow(p1, p2, gap=0.15):
        x1, y1 = p1; x2, y2 = p2
        # nudge endpoints away from the box edges
        dx, dy = x2 - x1, y2 - y1
        L = (dx*dx + dy*dy) ** 0.5
        if L < 1e-6: return
        ux, uy = dx/L, dy/L
        ax.add_patch(FancyArrowPatch(
            (x1 + ux*gap, y1 + uy*gap),
            (x2 - ux*gap, y2 - uy*gap),
            arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#333"))

    # rows — plain-language labels, no ML jargon
    box("raw",    15, 19.8, "The voice clip from the TTS engine",
        "#dde8ff", w=12)
    box("resamp", 15, 16.2, "Clean it up:  fix volume,  fix sampling rate",
        "#fde6c8", w=14)
    box("frames", 15, 12.4, "Slice the audio into tiny snippets  (60 every second)",
        "#fde6c8", w=16)
    box("mfcc",    7.5, 7.6,
        "WHICH sound is it ?\n(vowel / consonant\nfingerprint)",
        "#d6f1d6", w=9.0)
    box("autoc",  22.5, 7.6,
        "HOW is it spoken ?\n(pitch, rhythm,\nintonation)",
        "#d6f1d6", w=9.0)
    box("halve",  15, 3.6,
        "Match the snippet rate to the face's 60 frames / second",
        "#fde6c8", w=14)
    box("out",    15, 0.8,
        "One number-summary per face frame  ->  fed to the model",
        "#f4d4f4", w=14)

    # straight vertical arrows
    arrow(edge_point("raw","bottom"),    edge_point("resamp","top"))
    arrow(edge_point("resamp","bottom"), edge_point("frames","top"))
    arrow(edge_point("halve","bottom"),  edge_point("out","top"))

    # branch: bottom-left of frames -> top of mfcc; bottom-right of frames -> top of autoc
    fr_cx, fr_cy, fr_w, fr_h = boxes["frames"]
    bl = (fr_cx - fr_w*0.25, fr_cy - fr_h/2)
    br = (fr_cx + fr_w*0.25, fr_cy - fr_h/2)
    arrow(bl, edge_point("mfcc","top"))
    arrow(br, edge_point("autoc","top"))

    # merge: bottom of mfcc -> top-left of halve; bottom of autoc -> top-right of halve
    hv_cx, hv_cy, hv_w, hv_h = boxes["halve"]
    htl = (hv_cx - hv_w*0.25, hv_cy + hv_h/2)
    htr = (hv_cx + hv_w*0.25, hv_cy + hv_h/2)
    arrow(edge_point("mfcc","bottom"),  htl)
    arrow(edge_point("autoc","bottom"), htr)

    ax.set_title("Audio Feature Extraction Pipeline (per frame)",
                 fontsize=12, pad=10)
    p = os.path.join(FIG_DIR, "fig_features.png")
    fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Figure 3 — Seq2Seq Transformer model.
# Vertical input/output flow on the left, encoder + decoder side by side
# in the middle. Sub-blocks stacked, each with its own row, no overlap.
# ----------------------------------------------------------------------------
def fig_model():
    """
    Single-column vertical pipeline. Encoder is one tall stack, decoder
    is another tall stack below it, joined by a single arrow labelled
    "what the model now understands". Each sub-block carries a plain
    English headline and a small italic technical name underneath.
    """
    fig, ax = plt.subplots(figsize=(8.6, 11.2))
    ax.set_xlim(0, 30); ax.set_ylim(0, 44)
    ax.axis("off")

    cx = 15.0
    BW = 16.0

    def two_line_box(cy, headline, tech, fc, h=2.4, fs=10, w=BW):
        ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.25",
            edgecolor="#333", facecolor=fc, lw=0.9))
        ax.text(cx, cy + 0.35, headline, ha="center", va="center",
                fontsize=fs)
        if tech:
            ax.text(cx, cy - 0.55, tech, ha="center", va="center",
                    fontsize=8.5, style="italic", color="#555")

    def label_box(cy, text, fc, h=1.6, fs=10.5, w=BW):
        ax.add_patch(FancyBboxPatch((cx - w/2, cy - h/2), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.25",
            edgecolor="#333", facecolor=fc, lw=0.9))
        ax.text(cx, cy, text, ha="center", va="center", fontsize=fs)

    def varrow(y_a, y_b, h_a=2.4, h_b=2.4, label=None):
        y1 = y_a - h_a/2 - 0.18
        y2 = y_b + h_b/2 + 0.18
        ax.add_patch(FancyArrowPatch((cx, y1), (cx, y2),
            arrowstyle="-|>", mutation_scale=14, lw=1.2, color="#333"))
        if label:
            ax.text(cx + 0.6, (y1 + y2) / 2, label,
                    ha="left", va="center", fontsize=9.5,
                    style="italic", color="#444")

    # Top: input
    label_box(42.0, "Audio summaries  (one per face frame)", "#dde8ff")
    varrow(42.0, 39.0, h_a=1.6, h_b=1.6)

    label_box(39.0, "Stretch each summary into a richer form", "#fde6c8")
    varrow(39.0, 34.6, h_a=1.6)

    # ENCODER stack
    encoder_rows = [
        ("Each frame looks at every other frame",
         "Multi-Head Self-Attention  (with RoPE position info)",
         "#cfe2ff"),
        ("Keep numbers stable",
         "Add  &  LayerNorm",
         "#e6e6e6"),
        ("Mix and refine the information",
         "Feed-Forward  (4x expand, then squeeze)",
         "#cfe2ff"),
        ("Keep numbers stable",
         "Add  &  LayerNorm",
         "#e6e6e6"),
    ]
    enc_ys = [34.6, 31.7, 28.8, 25.9]
    for y, (head, tech, fc) in zip(enc_ys, encoder_rows):
        two_line_box(y, head, tech, fc)
    for i in range(len(enc_ys) - 1):
        varrow(enc_ys[i], enc_ys[i+1])

    # Encoder wrapper — title sits ABOVE the dashed box
    enc_top = enc_ys[0] + 1.2 + 0.4
    enc_bot = enc_ys[-1] - 1.2 - 0.4
    ax.add_patch(Rectangle((cx - BW/2 - 0.6, enc_bot),
                           BW + 1.2, enc_top - enc_bot,
                           fill=False, edgecolor="#888",
                           linestyle="--", lw=0.9))
    ax.text(cx, enc_top + 0.45,
            "ENCODER   (this whole block is repeated 8 times)",
            fontsize=10, color="#666", weight="bold", va="bottom",
            ha="center")

    # Bridge from encoder to decoder — long arrow so label has plenty of
    # room between the two wrapper titles.
    varrow(enc_ys[-1], 19.5, h_b=2.4,
           label="what the model now understands about the speech")

    # DECODER stack
    decoder_rows = [
        ("Look back at the face frames produced so far",
         "Masked Self-Attention",
         "#d6f1d6"),
        ("Pull in the audio understanding from above",
         "Cross-Attention  (over the encoder's output)",
         "#d6f1d6"),
        ("Mix and refine again",
         "Feed-Forward  (4x expand, then squeeze)",
         "#d6f1d6"),
        ("Keep numbers stable",
         "Add  &  LayerNorm",
         "#e6e6e6"),
    ]
    dec_ys = [19.5, 16.6, 13.7, 10.8]
    for y, (head, tech, fc) in zip(dec_ys, decoder_rows):
        two_line_box(y, head, tech, fc)
    for i in range(len(dec_ys) - 1):
        varrow(dec_ys[i], dec_ys[i+1])

    dec_top = dec_ys[0] + 1.2 + 0.4
    dec_bot = dec_ys[-1] - 1.2 - 0.4
    ax.add_patch(Rectangle((cx - BW/2 - 0.6, dec_bot),
                           BW + 1.2, dec_top - dec_bot,
                           fill=False, edgecolor="#888",
                           linestyle="--", lw=0.9))
    ax.text(cx, dec_top + 0.45,
            "DECODER   (this whole block is repeated 8 times)",
            fontsize=10, color="#666", weight="bold", va="bottom",
            ha="center")

    # Output
    varrow(dec_ys[-1], 6.6, h_b=1.6)
    label_box(6.6, "Squeeze down to 68 face-shape numbers", "#fde6c8")
    varrow(6.6, 2.8, h_a=1.6, h_b=2.4)

    # Final output
    ax.add_patch(FancyBboxPatch((cx - BW/2, 2.8 - 1.2), BW, 2.4,
        boxstyle="round,pad=0.05,rounding_size=0.25",
        edgecolor="#333", facecolor="#f4d4f4", lw=0.9))
    ax.text(cx, 2.8 + 0.45,
            "68 face-shape values, one set every 1/60 second",
            ha="center", va="center", fontsize=10.5)
    ax.text(cx, 2.8 - 0.55,
            "= 51 ARKit blendshapes + 9 head/eye pose + 7 emotion logits",
            ha="center", va="center", fontsize=8.5, style="italic",
            color="#555")

    ax.set_title("How the Audio-to-Face Model Works",
                 fontsize=13, pad=12)
    p = os.path.join(FIG_DIR, "fig_model.png")
    fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Figure 4 — Threading & queue topology. Single horizontal pipeline along
# the top; vertical drops into auxiliary threads. All labels live above
# arrow midpoints and never sit on top of a box.
# ----------------------------------------------------------------------------
def fig_queues():
    """
    Top row: main horizontal pipeline (LLM -> chunk_queue -> tts_worker
    -> audio_queue -> audio_face_worker). Middle row: aux thread
    (Erwin API client) hanging off tts_worker. Bottom row: output threads
    (Pygame, LiveLink) fed by audio_face_worker. Default-anim thread is
    drawn separately on the left bottom with a labeled annotation rather
    than a long crossing arrow.
    """
    fig, ax = plt.subplots(figsize=(9.4, 5.4))
    ax.set_xlim(0, 36); ax.set_ylim(0, 16)
    ax.axis("off")

    BW, BH = 4.6, 1.6
    QW, QH = 4.6, 1.6

    def th(cx, cy, t, fc, w=BW, h=BH):
        ax.add_patch(FancyBboxPatch((cx-w/2, cy-h/2), w, h,
            boxstyle="round,pad=0.05,rounding_size=0.18",
            edgecolor="#333", facecolor=fc, lw=0.9))
        ax.text(cx, cy, t, ha="center", va="center", fontsize=9.5)

    def q(cx, cy, t, w=QW, h=QH):
        ax.add_patch(Rectangle((cx-w/2, cy-h/2), w, h,
            edgecolor="#333", facecolor="#f5f0c2", lw=0.9))
        ax.text(cx, cy, t, ha="center", va="center",
                fontsize=9.5, style="italic")

    def harrow(x_a, y_a, x_b, y_b, w_a=BW, w_b=BW, label=None,
               label_above=True):
        x1 = x_a + w_a/2 + 0.2
        x2 = x_b - w_b/2 - 0.2
        ax.add_patch(FancyArrowPatch((x1, y_a), (x2, y_b),
            arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#333"))
        if label:
            # place WELL above the top of the boxes so it never sits
            # over a box border or text inside
            offset = (max(BH, QH) / 2) + 0.45
            xm = (x1 + x2) / 2
            y_lab = y_a + offset if label_above else y_a - offset
            va = "bottom" if label_above else "top"
            ax.text(xm, y_lab, label, ha="center", va=va,
                    fontsize=8.5, style="italic", color="#444")

    def varrow(x, y_a, y_b, h_a=BH, h_b=BH, label=None, side="right"):
        y1 = y_a - h_a/2 - 0.2
        y2 = y_b + h_b/2 + 0.2
        ax.add_patch(FancyArrowPatch((x, y1), (x, y2),
            arrowstyle="-|>", mutation_scale=12, lw=1.1, color="#333"))
        if label:
            dx = 0.55 if side == "right" else -0.55
            ha = "left" if side == "right" else "right"
            ax.text(x + dx, (y1 + y2)/2, label, ha=ha, va="center",
                    fontsize=8.5, style="italic", color="#444")

    # Five evenly-spaced columns
    cols = [3.5, 11.0, 18.0, 25.0, 32.5]
    yT = 13.0
    th(cols[0], yT, "LLM stream\nthread",  "#fde6c8")
    q (cols[1], yT, "chunk_queue")
    th(cols[2], yT, "tts_worker",          "#fde6c8")
    q (cols[3], yT, "audio_queue")
    th(cols[4], yT, "audio_face\nworker",  "#dde8ff")

    harrow(cols[0], yT, cols[1], yT, w_b=QW, label="put chunk")
    harrow(cols[1], yT, cols[2], yT, w_a=QW, label="get")
    harrow(cols[2], yT, cols[3], yT, w_b=QW, label="put (audio, frames)")
    harrow(cols[3], yT, cols[4], yT, w_a=QW, label="get")

    # Middle: Erwin API client (sync call from tts_worker)
    yM = 8.0
    th(cols[2], yM, "Erwin API client\n(audio -> blendshapes)",
       "#d6f1d6", w=5.6)
    varrow(cols[2], yT, yM, label="audio bytes", side="right")

    # Bottom row: output threads
    yB = 3.0
    th(cols[3], yB, "Pygame\nplayback",     "#fdd8d8")
    th(cols[4], yB, "LiveLink UDP\nsender", "#fdd8d8")

    varrow(cols[3], yT, yB, label="audio",       side="right")
    varrow(cols[4], yT, yB, label="face frames", side="right")

    # Default animation thread — independent, on the far left, with a
    # text-only annotation. No long crossing arrow.
    th(cols[0], yB, "default-anim\nthread (idle)", "#dde8ff")
    ax.text(cols[0] + BW/2 + 0.5, yB,
            "fills face when no\nchunk is playing;\nblended at start/end",
            ha="left", va="center", fontsize=8.5, style="italic",
            color="#666")

    ax.set_title("Threading & Queue Topology",
                 fontsize=12, pad=10)
    p = os.path.join(FIG_DIR, "fig_queues.png")
    fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Figure 5 — Blendshape vector layout.
# Use proportional widths but enforce a minimum width so labels always fit;
# move very thin segments (Tongue=1) to a callout instead of inside the bar.
# ----------------------------------------------------------------------------
def fig_blendshapes():
    """
    Each segment gets an explicit visual width so its label text fits
    without bleeding into the neighbour. Narrow segments (e.g. Tongue=1)
    use a callout label above the bar.
    """
    fig, ax = plt.subplots(figsize=(10.0, 3.4))
    # (name_inside_or_callout, count, colour, visual_width, label_above?)
    groups = [
        ("Eyes\n0-13",                 14, "#cfe2ff", 13, False),
        ("Jaw\n14-17",                  4, "#fde6c8",  4, True),
        ("Mouth\n18-40",               23, "#d6f1d6", 14, False),
        ("Brow / cheek / nose\n41-50", 10, "#f4d4f4", 12, False),
        ("Tongue\n51",                  1, "#fdd8d8",  3, True),
        ("Head + eye pose\n52-60",      9, "#e6e6e6", 11, False),
        ("Emotion logits\n61-67",       7, "#f5f0c2", 10, False),
    ]
    visual_total = sum(g[3] for g in groups)
    ax.set_xlim(-1, visual_total + 3); ax.set_ylim(-2.6, 5.5)
    ax.axis("off")

    bar_y, bar_h = 1.4, 1.6
    x = 0
    for (name, n, c, vw, callout) in groups:
        ax.add_patch(Rectangle((x, bar_y), vw, bar_h,
            edgecolor="#333", facecolor=c, lw=0.8))
        if callout:
            label_y = bar_y + bar_h + 1.4
            ax.text(x + vw/2, label_y, name,
                    ha="center", va="bottom", fontsize=8.5)
            ax.add_patch(FancyArrowPatch(
                (x + vw/2, label_y - 0.05),
                (x + vw/2, bar_y + bar_h + 0.05),
                arrowstyle="-", lw=0.6, color="#666"))
        else:
            ax.text(x + vw/2, bar_y + bar_h/2, name,
                    ha="center", va="center", fontsize=8.5)
        ax.text(x + vw/2, bar_y - 0.45, f"{n} dim",
                ha="center", va="top",
                fontsize=8, color="#444", style="italic")
        x += vw

    ax.text(visual_total + 0.6, bar_y + bar_h/2, "= 68",
            ha="left", va="center", fontsize=11, weight="bold",
            color="#333")

    ax.set_title("Per-frame Output: 68-dimensional Blendshape Vector",
                 fontsize=12, pad=10)
    p = os.path.join(FIG_DIR, "fig_blendshapes.png")
    fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Figure 6 — Latency timeline. Stacked horizontal bars; labels go ABOVE
# the bar (with a leader line) for narrow segments, inside for wide ones.
# ----------------------------------------------------------------------------
def fig_latency():
    fig, ax = plt.subplots(figsize=(8.6, 3.0))
    stages = [
        ("LLM stream to first chunk", 0.30, "#fde6c8"),
        ("TTS synthesis",             0.45, "#d6f1d6"),
        ("Audio to blendshapes",      0.18, "#cfe2ff"),
        ("LiveLink first packet",     0.04, "#fdd8d8"),
    ]
    starts = [0]
    for _, d, _ in stages[:-1]:
        starts.append(starts[-1] + d)
    total = sum(d for _, d, _ in stages)

    bar_y = 0.2
    bar_h = 0.5

    for (name, d, c), s in zip(stages, starts):
        ax.add_patch(Rectangle((s, bar_y), d, bar_h,
            edgecolor="#333", facecolor=c, lw=0.8))
        # narrow segment? label above with leader
        if d < 0.15:
            ax.text(s + d/2, bar_y + bar_h + 0.55, f"{name}\n({int(d*1000)} ms)",
                    ha="center", va="bottom", fontsize=8.5)
            ax.add_patch(FancyArrowPatch(
                (s + d/2, bar_y + bar_h + 0.5),
                (s + d/2, bar_y + bar_h + 0.02),
                arrowstyle="-", lw=0.6, color="#666"))
        else:
            ax.text(s + d/2, bar_y + bar_h/2,
                    f"{name}\n({int(d*1000)} ms)",
                    ha="center", va="center", fontsize=8.5)

    # x-axis with seconds ticks
    ax.set_xlim(-0.02, total + 0.10); ax.set_ylim(-0.5, 2.0)
    ax.set_yticks([])
    ax.set_xticks(np.linspace(0, round(total, 2), 6))
    ax.tick_params(axis="x", labelsize=8.5)
    ax.spines["top"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlabel("seconds  (indicative — varies with GPU, network, model)",
                  fontsize=9)
    ax.set_title("Indicative Per-chunk Latency Budget",
                 fontsize=11, pad=8)
    p = os.path.join(FIG_DIR, "fig_latency.png")
    fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig)
    return p


# ----------------------------------------------------------------------------
# Figure 7 — Repository module map. 3-column x 2-row grid with generous
# inner padding so bullets cannot clip the title or each other.
# ----------------------------------------------------------------------------
def fig_repo():
    """
    2 columns x 3 rows grid — taller & narrower so each box is wide enough
    that bullets never spill past the right edge. Bullets are short
    "name — purpose" pairs.
    """
    fig, ax = plt.subplots(figsize=(9.4, 9.0))
    ax.set_xlim(0, 30); ax.set_ylim(0, 32)
    ax.axis("off")

    GROUPS = [
        ("Frontend / Application", "#dde8ff", [
            "erwin_app.py  —  Tkinter terminal UI",
            "config.py  —  system flags & URLs",
            "llm_initialiser.py  —  boot pipeline",
            "turn_processing.py  —  conversation loop",
            "sentence_builder.py  —  chunk streamer",
        ]),
        ("Speech / Audio", "#fde6c8", [
            "tts_bridge.py  —  TTS dispatcher",
            "local_tts.py  —  local TTS backend",
            "eleven_labs.py  —  ElevenLabs client",
            "kokoro/kokoro_api.py  —  Kokoro TTS",
            "utils/audio/*  —  record / play",
        ]),
        ("ML Backend (recreated)", "#d6f1d6", [
            "erwin_all_in_one.py  —  Flask backend",
            "utils/model/model.py  —  Seq2Seq + RoPE",
            "feature extractor  —  MFCC + autocorr",
            "smoothing  —  easing + blink injection",
            "half-precision GPU inference",
        ]),
        ("MetaHuman / LiveLink", "#fdd8d8", [
            "livelink_init.py  —  UDP socket setup",
            "pylivelinkface.py  —  packet codec",
            "blending_anims.py  —  blend in / out",
            "default_animation.py  —  idle loop",
            "send_to_unreal.py  —  60 FPS streamer",
        ]),
        ("LLM Layer", "#f4d4f4", [
            "OpenRouter cloud  /  local Llama API",
            "llm_utils.py  —  streaming client",
            "chat_utils.py  —  rolling history",
            "local_api/llama3_1, llama3_2",
            "vector-DB context (optional)",
        ]),
        ("Memory & Auxiliary", "#e6e6e6", [
            "vector_db.py  —  JSON vector store",
            "get_embedding.py  —  local / OpenAI",
            "file_utils.py  —  IO helpers",
            "send_emote.py  —  body emotes",
            "erwin_api_connect.py  —  HTTP client",
        ]),
    ]

    # 2 columns x 3 rows
    cols_x = [7.5, 22.5]
    rows_y = [27.0, 17.0, 7.0]
    BW, BH = 14.0, 8.4

    for idx, (title, fc, items) in enumerate(GROUPS):
        col = idx % 2
        row = idx // 2
        cx = cols_x[col]; cy = rows_y[row]
        x = cx - BW/2; y = cy - BH/2
        ax.add_patch(FancyBboxPatch((x, y), BW, BH,
            boxstyle="round,pad=0.10,rounding_size=0.30",
            edgecolor="#333", facecolor=fc, lw=0.9))
        ax.text(cx, y + BH - 0.7, title,
                ha="center", va="top", fontsize=11, weight="bold")
        # divider under title
        ax.add_patch(Rectangle((x + 1.0, y + BH - 1.7),
                               BW - 2.0, 0.04,
                               facecolor="#666", edgecolor="none"))
        for i, it in enumerate(items):
            ax.text(x + 0.7, y + BH - 2.4 - i * 1.05,
                    "•  " + it, ha="left", va="top", fontsize=9)

    ax.set_title("Repository Module Map", fontsize=12, pad=10)
    p = os.path.join(FIG_DIR, "fig_repo.png")
    fig.savefig(p, dpi=220, bbox_inches="tight"); plt.close(fig)
    return p


figs = {
    "pipeline": fig_pipeline(),
    "features": fig_features(),
    "model":    fig_model(),
    "queues":   fig_queues(),
    "blends":   fig_blendshapes(),
    "latency":  fig_latency(),
    "repo":     fig_repo(),
}

# ----------------------------------------------------------------------------
# Document — LaTeX-styled with reportlab
# ----------------------------------------------------------------------------

class TocDocTemplate(SimpleDocTemplate):
    """Catch heading flowables so the TOC entries can be wired via notify."""
    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            style = flowable.style.name
            text = flowable.getPlainText()
            if style == "H1":
                self.notify("TOCEntry", (0, text, self.page))
            elif style == "H2":
                self.notify("TOCEntry", (1, text, self.page))


# Helpers
PAGE_W, PAGE_H = A4
MARGIN_L = MARGIN_R = 2.4 * cm
MARGIN_T = 2.3 * cm
MARGIN_B = 2.3 * cm

def _page_decoration(canv, doc):
    canv.saveState()
    # Header rule
    canv.setStrokeColor(colors.HexColor("#bbbbbb"))
    canv.setLineWidth(0.4)
    canv.line(MARGIN_L, PAGE_H - MARGIN_T + 0.55*cm,
              PAGE_W - MARGIN_R, PAGE_H - MARGIN_T + 0.55*cm)
    canv.setFont("Times-Italic", 9)
    canv.setFillColor(colors.HexColor("#666666"))
    canv.drawString(MARGIN_L, PAGE_H - MARGIN_T + 0.7*cm,
                    "ERWIN — Conversational MetaHuman System (UGP Report)")
    canv.drawRightString(PAGE_W - MARGIN_R, PAGE_H - MARGIN_T + 0.7*cm,
                         "Revanth K")
    # Footer
    canv.line(MARGIN_L, MARGIN_B - 0.3*cm,
              PAGE_W - MARGIN_R, MARGIN_B - 0.3*cm)
    canv.setFont("Times-Roman", 9)
    canv.drawCentredString(PAGE_W/2, MARGIN_B - 0.7*cm, f"— {doc.page} —")
    canv.restoreState()


def _title_page(canv, doc):
    # Plain title page with no header.
    canv.saveState()
    canv.setFont("Times-Italic", 9)
    canv.setFillColor(colors.HexColor("#666666"))
    canv.drawCentredString(PAGE_W/2, MARGIN_B - 0.7*cm, "")
    canv.restoreState()


# ----------------------------------------------------------------------------
# Styles
# ----------------------------------------------------------------------------
styles = getSampleStyleSheet()

def style(name, parent=None, **kw):
    s = ParagraphStyle(name, parent=parent or styles["Normal"], **kw)
    return s

S_TITLE   = style("Title", fontName="Times-Bold",   fontSize=22, leading=26,
                  alignment=TA_CENTER, spaceAfter=10)
S_SUB     = style("Subtitle", fontName="Times-Italic", fontSize=13, leading=17,
                  alignment=TA_CENTER, spaceAfter=20, textColor=colors.HexColor("#444"))
S_AUTHOR  = style("Author", fontName="Times-Roman", fontSize=12, leading=16,
                  alignment=TA_CENTER, spaceAfter=4)
S_BODY    = style("Body", fontName="Times-Roman",   fontSize=10.5, leading=14.5,
                  alignment=TA_JUSTIFY, firstLineIndent=12, spaceAfter=4)
S_BODY_NOIND = style("BodyNoInd", fontName="Times-Roman", fontSize=10.5, leading=14.5,
                  alignment=TA_JUSTIFY, spaceAfter=4)
S_H1      = style("H1", fontName="Times-Bold", fontSize=16, leading=20,
                  spaceBefore=14, spaceAfter=8, textColor=colors.HexColor("#1a1a1a"))
S_H2      = style("H2", fontName="Times-Bold", fontSize=12.5, leading=16,
                  spaceBefore=10, spaceAfter=4, textColor=colors.HexColor("#222"))
S_H3      = style("H3", fontName="Times-Italic", fontSize=11.5, leading=15,
                  spaceBefore=6, spaceAfter=2, textColor=colors.HexColor("#333"))
S_CAPTION = style("Caption", fontName="Times-Italic", fontSize=9.5, leading=12,
                  alignment=TA_CENTER, spaceBefore=2, spaceAfter=12,
                  textColor=colors.HexColor("#444"))
S_CODE    = style("Code", fontName="Courier", fontSize=8.5, leading=11,
                  leftIndent=10, rightIndent=4, spaceBefore=4, spaceAfter=8,
                  backColor=colors.HexColor("#f4f4ee"),
                  borderColor=colors.HexColor("#dadad0"),
                  borderWidth=0.4, borderPadding=4, borderRadius=2,
                  textColor=colors.HexColor("#222"))
S_QUOTE   = style("Quote", fontName="Times-Italic", fontSize=10.5, leading=14,
                  leftIndent=22, rightIndent=22, spaceBefore=4, spaceAfter=8,
                  textColor=colors.HexColor("#333"))
S_BULLET  = style("Bullet", fontName="Times-Roman", fontSize=10.5, leading=14,
                  leftIndent=22, bulletIndent=10, spaceAfter=2)
S_TOC1    = style("TOC1", fontName="Times-Bold", fontSize=11, leading=16,
                  leftIndent=0, spaceAfter=2)
S_TOC2    = style("TOC2", fontName="Times-Roman", fontSize=10.5, leading=14,
                  leftIndent=18, spaceAfter=0)


# ----------------------------------------------------------------------------
# Build content
# ----------------------------------------------------------------------------
story = []
def H1(t): story.append(Paragraph(t, S_H1))
def H2(t): story.append(Paragraph(t, S_H2))
def H3(t): story.append(Paragraph(t, S_H3))
def P(t):  story.append(Paragraph(t, S_BODY))
def PN(t): story.append(Paragraph(t, S_BODY_NOIND))
def C(t):  story.append(Paragraph(t.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;").replace("\n","<br/>"), S_CODE))
def B(items):
    for it in items:
        story.append(Paragraph(it, S_BULLET, bulletText="•"))
def F(path, w_cm=14, caption=""):
    from PIL import Image as PILImage
    pil = PILImage.open(path)
    iw, ih = pil.size
    target_w = w_cm * cm
    target_h = target_w * ih / iw
    story.append(Spacer(1, 4))
    img = Image(path, width=target_w, height=target_h)
    img.hAlign = "CENTER"
    story.append(img)
    if caption:
        story.append(Paragraph(caption, S_CAPTION))
def SP(h=8): story.append(Spacer(1, h))


# -------- Title page --------
story.append(Spacer(1, 4*cm))
story.append(Paragraph("ERWIN", S_TITLE))
story.append(Paragraph("A Real-Time Conversational MetaHuman System",
                       S_SUB))
story.append(Spacer(1, 0.6*cm))
story.append(Paragraph("Undergraduate Project (UGP) Report", S_AUTHOR))
story.append(Spacer(1, 0.2*cm))
story.append(Paragraph("Revanth K", S_AUTHOR))
story.append(Spacer(1, 1.0*cm))

# Abstract on title page
abstract_style = style("Abstract", fontName="Times-Roman", fontSize=10.5,
                       leading=14.5, alignment=TA_JUSTIFY,
                       leftIndent=1.0*cm, rightIndent=1.0*cm)
story.append(Paragraph("<b>Abstract.</b>  ERWIN is an end-to-end, real-time "
    "conversational interface that drives a fully animated 3D MetaHuman "
    "character inside Unreal Engine from natural-language input. The "
    "system stitches together a streaming Large Language Model, a "
    "Text-to-Speech engine, an audio-to-face neural network, and the "
    "Unreal LiveLink protocol behind a queue-based asynchronous "
    "architecture, producing synchronised speech and facial animation at "
    "60 frames per second. This report documents the design, implementation "
    "and engineering decisions that make ERWIN work, with an emphasis on "
    "the parts that were custom-built: the orchestration layer, the "
    "streaming pipeline, the LiveLink bridge, and a re-implementation of "
    "the audio-to-face Transformer architecture. The pretrained weights "
    "for the audio-to-face stage are taken from the open-source NEUROSYNC "
    "model published by ConvAI Tech under the MIT license; everything "
    "else has been written from scratch as part of this project.", abstract_style))
story.append(Spacer(1, 0.8*cm))
story.append(Paragraph("Submitted: April 2026", S_AUTHOR))

story.append(PageBreak())

# -------- TOC --------
toc = TableOfContents()
toc.levelStyles = [S_TOC1, S_TOC2]
H1("Contents")
story.append(toc)
story.append(PageBreak())

# -------- 1 Introduction --------
H1("1. Introduction")
P("Conversational AI has reached a level where a language model can convincingly "
  "carry a dialogue in plain text. The harder problem — and the one this project "
  "addresses — is doing it in a body. ERWIN is an attempt to wrap a streaming "
  "LLM in a real-time multimodal shell so the conversation feels embodied: "
  "the user types a message and a 3D MetaHuman character speaks the reply out "
  "loud, with mouth movement, eye blinks and head motion that match the audio.")
P("The motivation is twofold. First, conversational embodiment is a research "
  "area dominated by closed commercial stacks (notably ConvAI), and the "
  "engineering cost of a comparable open pipeline is not trivial. Second, "
  "every component of such a pipeline is now individually available: open-weight "
  "LLMs, free TTS endpoints, Unreal MetaHumans, and — recently — open audio-to-face "
  "models. The contribution of this project is an integrated, working system "
  "that ties all of them together asynchronously so the latency budget per "
  "spoken turn fits within human conversational tolerance.")
P("The report is structured as follows. Section&nbsp;2 sets out the high-level "
  "architecture. Section&nbsp;3 walks through the lifecycle of a single "
  "conversational turn. Section&nbsp;4 describes each subsystem (LLM, TTS, "
  "audio-to-face backend, LiveLink streamer) in detail. Section&nbsp;5 covers "
  "the threading and queueing model that keeps the pipeline real-time. "
  "Section&nbsp;6 discusses the audio-to-face model — pretrained weights and a "
  "closer recreation of the architecture. Section&nbsp;7 is a hands-on setup "
  "guide for reproducing the system on a fresh machine. Section&nbsp;8 "
  "concludes with evaluation observations and future work.")

H2("1.1  Goals")
B([
  "Build a working real-time speech + facial animation pipeline, not just a "
  "demo, on a single consumer-grade machine.",
  "Keep the architecture modular so the LLM, TTS and audio-to-face backends "
  "can each be swapped without touching the other components.",
  "Achieve perceptible synchronisation between audio playback and facial "
  "movement at 60 FPS over UDP to Unreal Engine.",
  "Use only open-source or freely available models, and document everything.",
])

H2("1.2  Acknowledgement of pre-trained components")
P("This project re-uses one external artefact: the pretrained weights of the "
  "audio-to-face neural network. The weights are taken from the open-source "
  "<i>NEUROSYNC</i> model published by ConvAI Tech on Hugging Face "
  "(<font color='#1a4ea1'>huggingface.co/convaitech/NEUROSYNC</font>), and are "
  "distributed under the MIT license. ConvAI is a large organisation working "
  "on essentially the same problem (embodied conversational characters) using "
  "considerably more resources; ERWIN can be read as a cheaper, fully "
  "re-implementable approximation of that same idea, achievable on a single "
  "GPU.")
P("Everything else in the repository — the orchestration layer, the streaming "
  "queue architecture, the TTS bridge, the LiveLink animation streamer, the "
  "Tkinter UI, the conversation memory layer, and a closer re-implementation "
  "of the model architecture in <font face='Courier'>utils/model/model.py</font> "
  "— is original work for this project.")

# -------- 2 Architecture --------
H1("2. System Architecture")
P("ERWIN is split into two cooperating processes that run on the same machine. "
  "The <b>application layer</b> hosts the user interface, the LLM client, the "
  "TTS bridge, and the LiveLink streamer. The <b>ML backend</b> is a small "
  "Flask service that owns the audio-to-face model and exposes a single "
  "<font face='Courier'>/audio_to_blendshapes</font> endpoint. The application "
  "spawns the backend automatically on launch (<font face='Courier'>"
  "subprocess.Popen</font> in <font face='Courier'>erwin_app.py</font>) so the "
  "user only has to start one program.")
P("Within the application, work flows through two queues: a <i>chunk_queue</i> "
  "that carries short text fragments produced by the streaming LLM, and an "
  "<i>audio_queue</i> that carries pre-rendered audio together with its "
  "corresponding facial-animation frames. A worker thread sits at each queue, "
  "so the slow stages (LLM, TTS, audio-to-face) overlap with the playback "
  "stage — by the time the speaker finishes uttering chunk&nbsp;<i>n</i>, "
  "chunk&nbsp;<i>n+1</i> has already been synthesised and animated.")

F(figs["pipeline"], w_cm=15.5,
  caption="Figure 1: End-to-end ERWIN pipeline, from user text to MetaHuman "
          "speech and animation. Orange = compute, blue = orchestration, "
          "green = ML backend, red = output devices.")

H2("2.1  Configuration surface")
P("All system-wide flags live in <font face='Courier'>config.py</font>. The "
  "important toggles are:")
B([
  "<b>USE_LOCAL_LLM / USE_STREAMING</b> — pick between a local Llama API and "
  "OpenRouter, and toggle token streaming.",
  "<b>USE_LOCAL_AUDIO</b> — switch between a local TTS server and ElevenLabs.",
  "<b>USE_COMBINED_ENDPOINT</b> — when true, the bridge uses a single API "
  "call that returns both audio and blendshapes; otherwise audio and "
  "blendshapes are fetched in two calls.",
  "<b>USE_VECTOR_DB</b> — enable a JSON-backed cosine-similarity memory store "
  "that injects relevant past turns into the system prompt.",
  "<b>ENABLE_EMOTE_CALLS</b> — when true, the worker sends "
  "<i>startspeaking</i> / <i>stopspeaking</i> tokens over a separate socket "
  "to drive Unreal body animation in tandem with the face.",
])

# -------- 3 End-to-end flow --------
H1("3. The Lifecycle of a Conversation Turn")
P("This section walks through what happens between the user pressing "
  "<i>Enter</i> and the MetaHuman finishing its sentence. The numbering "
  "matches the labels in Figure&nbsp;1.")

H2("3.1  Phase 1 — Input capture and context assembly")
P("When the user submits text in the Tkinter terminal "
  "(<font face='Courier'>erwin_app.py</font>), the UI thread immediately "
  "delegates to a worker thread to keep the window responsive. "
  "<font face='Courier'>turn_processing.py</font> takes over: it constructs a "
  "system prompt by concatenating the base persona string with the current "
  "UTC timestamp (and, if <i>USE_VECTOR_DB</i> is enabled, with the top-<i>k</i> "
  "most similar past exchanges retrieved by cosine similarity over text "
  "embeddings).")
P("Because the user might interrupt a previous answer mid-sentence, the "
  "function also flushes both queues and stops any currently-playing pygame "
  "audio. This gives the new turn a clean pipeline.")

H2("3.2  Phase 2 — LLM streaming and chunking")
P("The LLM client lives in <font face='Courier'>utils/llm/llm_utils.py</font> "
  "and is OpenAI-API-compatible, so the same code drives both OpenRouter "
  "(default) and any local server that speaks the OpenAI protocol. Streaming "
  "is on by default: tokens arrive one by one and are pushed into a "
  "<font face='Courier'>token_queue</font>.")
P("A separate <i>SentenceBuilder</i> consumes the token queue and emits "
  "<i>chunks</i> — text segments that are short enough to synthesise quickly "
  "but long enough to sound natural. A chunk is emitted whenever a "
  "sentence-ending punctuation mark is seen, or when the running token count "
  "crosses <font face='Courier'>FLUSH_TOKEN_COUNT</font>. Each chunk is pushed "
  "into <font face='Courier'>chunk_queue</font>.")

H2("3.3  Phase 3 — Text-to-Speech")
P("The TTS bridge (<font face='Courier'>utils/tts/tts_bridge.py</font>) "
  "dequeues chunks and routes them to the configured engine: a local server "
  "(such as Kokoro, exposed at <font face='Courier'>LOCAL_TTS_URL</font>), "
  "ElevenLabs, or — if <i>USE_COMBINED_ENDPOINT</i> is set — a single endpoint "
  "that returns audio and blendshapes together. The output is raw WAV bytes.")
P("If the combined endpoint is not used, the bridge then sends the audio bytes "
  "to the ML backend's <font face='Courier'>/audio_to_blendshapes</font> route "
  "and pairs the resulting facial-data array with the audio. The "
  "(audio, blendshapes) tuple is enqueued into <font face='Courier'>"
  "audio_queue</font>.")

H2("3.4  Phase 4 — Audio-to-Face inference")
P("On the ML backend side (<font face='Courier'>erwin_all_in_one.py</font>), "
  "the request body is the raw audio. The handler decodes it with "
  "<font face='Courier'>librosa</font>, resamples to 88.2 kHz and runs the "
  "feature extractor described in Section&nbsp;4.")
F(figs["features"], w_cm=15.0,
  caption="Figure 2: Turning a voice clip into something the model can read. "
          "The audio is cleaned up, sliced into 60 tiny snippets per second, "
          "and each snippet is summarised by two simple questions — which "
          "sound is it, and how is it being spoken. Those summaries are what "
          "the model actually sees.")
P("The 256-D feature stream is windowed into overlapping chunks of 128 frames "
  "and passed through the Seq2Seq Transformer, which predicts a 68-dimensional "
  "blendshape vector for every input frame. The chunks are linearly blended "
  "across their 32-frame overlap to remove seams, ease-in / ease-out factors "
  "are applied to the first and last 0.1–0.2&nbsp;s of speech, and the "
  "indices that correspond to involuntary motion (eye blinks, head pose) are "
  "explicitly zeroed so they can be driven by the idle animation layer instead.")

H2("3.5  Phase 5 — Synchronised playback")
P("The audio-face worker (<font face='Courier'>utils/audio_face_workers.py</font>) "
  "now has both the audio bytes and a 60-FPS array of blendshape vectors for "
  "the current chunk. It calls <font face='Courier'>run_audio_animation</font>, "
  "which:")
B([
  "Loads the audio into pygame and starts playback.",
  "Runs an idle-to-speech blend-in over the first 0.3–0.5&nbsp;s, with a "
  "faster easing curve for jaw/mouth shapes and a slower curve for the "
  "remaining face.",
  "Fires the encoded LiveLink frames over UDP to "
  "<font face='Courier'>127.0.0.1:11111</font> at exactly 1/60&nbsp;s "
  "intervals; if the system is running late the streamer drops frames "
  "instead of falling behind, so audio and animation never desynchronise.",
  "Performs the symmetric blend-out back to the idle face when the chunk "
  "finishes.",
])

# -------- 4 Subsystems --------
H1("4. Subsystems in Detail")

H2("4.1  Repository layout")
F(figs["repo"], w_cm=15.0,
  caption="Figure 3: Repository module map. The boundaries between subsystems "
          "match the package boundaries in the source tree.")

H2("4.2  Frontend application — erwin_app.py")
P("The frontend is a deliberately minimal Tkinter window. Its only job is to "
  "host the entry box and start the backend. On construction it spawns the "
  "Flask backend with <font face='Courier'>subprocess.Popen</font>, kicks off "
  "<font face='Courier'>initialize_system()</font> on a worker thread, and "
  "disables the entry until initialisation finishes. The disabled state is "
  "important — the LLM warm-up call, LiveLink socket and default-animation "
  "thread all need to be ready before the first chunk lands in the audio "
  "queue.")

H2("4.3  Conversation orchestration")
P("<font face='Courier'>utils/llm/turn_processing.py</font> is the core "
  "control loop. The interesting design choices are:")
B([
  "<b>Flush vs wait-until-idle.</b> The <i>flush</i> flag determines whether "
  "a new turn cancels the previous one (true, default) or waits for it to "
  "finish (false). The default lets the user interrupt naturally.",
  "<b>System message rebuild per turn.</b> The system prompt is regenerated "
  "every turn so the model always knows the current time, and so the vector "
  "DB lookup can be re-run against the latest user input.",
  "<b>History saving.</b> After the LLM returns, both the rolling history "
  "(used as model context) and the full history (kept as a chat log) are "
  "persisted to disk. If a per-character ID is supplied, the histories are "
  "stored under separate files.",
])

H2("4.4  TTS layer")
P("Three TTS providers are wired up (<font face='Courier'>utils/tts/</font>). "
  "<i>local_tts.py</i> talks to a generic local HTTP server such as Kokoro; "
  "<i>eleven_labs.py</i> uses the ElevenLabs cloud API; <i>kokoro/kokoro_api.py</i> "
  "wraps a Kokoro instance directly. The bridge chooses between them based on "
  "<i>USE_LOCAL_AUDIO</i> and <i>USE_COMBINED_ENDPOINT</i>.")
P("All three return raw WAV bytes, which is the contract the rest of the "
  "system relies on. This makes adding a new TTS backend trivial — drop in "
  "another wrapper that returns bytes.")

H2("4.5  ML backend — erwin_all_in_one.py")
P("The backend is a single-file Flask app to keep deployment friction low. "
  "On import it loads the model state-dict from "
  "<font face='Courier'>utils/model/model.pth</font>, builds the Seq2Seq "
  "module with the configured dimensions, optionally converts to float16 "
  "if a CUDA GPU with cuDNN is available, and binds to "
  "<font face='Courier'>127.0.0.1:5000</font>. The single route accepts raw "
  "audio bytes, runs feature extraction → inference → smoothing, and returns "
  "a JSON list of blendshape vectors.")

C(
"""@app.route('/audio_to_blendshapes', methods=['POST'])
def audio_to_blendshapes_route():
    audio_bytes = request.data
    facial = generate_facial_data_from_bytes(
        audio_bytes, blendshape_model, device, config)
    return jsonify({'blendshapes': facial.tolist()})"""
)

H2("4.6  LiveLink streamer")
P("Unreal Engine's LiveLink Face protocol expects a fixed-size UDP packet "
  "carrying a header, a frame number, a sub-frame, and the 61 standard "
  "blendshape values plus head/eye pose. <font face='Courier'>"
  "livelink/connect/pylivelinkface.py</font> implements the wire format; "
  "<font face='Courier'>livelink/send_to_unreal.py</font> drives it.")
P("The streamer pre-encodes every frame for the chunk before playback starts. "
  "This shifts CPU work out of the time-critical loop and means the loop body "
  "is only a sleep and a <font face='Courier'>socket.sendall</font>. Frame "
  "timing is enforced by computing the expected wall-clock for each frame "
  "from the start of playback rather than by sleeping for a fixed 16.67&nbsp;ms; "
  "this prevents drift over long utterances.")

F(figs["blends"], w_cm=15.0,
  caption="Figure 4: Per-frame output of the model. Indices 0–50 are the "
          "ARKit blendshapes used by Unreal's MetaHuman face rig. Indices "
          "51–60 are tongue and head/eye pose. Indices 61–67 are emotion "
          "logits, used downstream for body-language emotes.")

H2("4.7  Memory layer")
P("<font face='Courier'>utils/vector_db/vector_db.py</font> is a JSON-backed "
  "vector store with a 768-dimensional embedding space (1536 if the OpenAI "
  "embedding endpoint is selected instead). Cosine similarity is used for "
  "retrieval. The store is intentionally small and self-contained: each turn "
  "is appended after generation, and at retrieval time the top-<i>k</i> entries "
  "are concatenated into a <i>Related Memory:</i> block at the end of the "
  "system prompt, capped at 4000 characters so it never crowds out the "
  "current user message.")

# -------- 5 Threading --------
H1("5. Threading & Real-Time Constraints")
P("ERWIN runs five long-lived threads inside the application process: the "
  "Tkinter UI thread, an LLM streaming thread spawned per turn, the TTS "
  "worker, the audio-face worker, and the default-animation thread that "
  "drives the idle face when nobody is speaking. They communicate exclusively "
  "through the two queues introduced earlier. The ML backend runs in its own "
  "process, so the Python GIL is never a bottleneck for inference.")

F(figs["queues"], w_cm=15.0,
  caption="Figure 5: Threading and queue topology. Yellow boxes are queues; "
          "blue/orange/green/red are threads grouped by responsibility.")

P("The latency-critical path is the time from the user pressing <i>Enter</i> "
  "to the first audio sample being heard. By streaming the LLM and starting "
  "TTS as soon as the first chunk is ready, this latency is dominated by "
  "the TTS engine rather than by any single end-to-end operation.")

F(figs["latency"], w_cm=15.0,
  caption="Figure 6: Indicative per-chunk latency budget. Audio-to-face "
          "inference and LiveLink dispatch are negligible compared to LLM "
          "and TTS; the pipeline is designed so that the LLM and TTS for "
          "chunk n+1 overlap with playback of chunk n.")

# -------- 6 Model --------
H1("6. The Audio-to-Face Model")

H2("6.1  Origin of the weights")
P("The pretrained checkpoint used at runtime is the open-source NEUROSYNC "
  "model from ConvAI Tech, hosted at "
  "<font color='#1a4ea1'>huggingface.co/convaitech/NEUROSYNC/tree/main</font> "
  "and licensed under MIT. NEUROSYNC is itself the open release of an "
  "internal audio-to-face system used by ConvAI for embodied conversational "
  "characters. ERWIN's contribution at this layer is not the weights but the "
  "<i>integration</i> — wrapping the model in a Flask service, building the "
  "feature pipeline that feeds it, smoothing its output, and synchronising "
  "the result with playback.")
P("This report deliberately keeps model-architecture exposition short, since "
  "the architectural credit goes to ConvAI. The relevant facts for this "
  "report are: the input dimension is 256, the hidden dimension is 1024, "
  "there are 8 encoder layers and 8 decoder layers, each with 16 attention "
  "heads using Rotary Positional Embeddings (RoPE), and the output is a "
  "68-dimensional vector per audio frame.")

F(figs["model"], w_cm=12.5,
  caption="Figure 7: How the model works, in plain language. The encoder "
          "reads through the whole audio and figures out what is being "
          "said and how. The decoder turns that understanding into the "
          "specific face-shape numbers that drive the MetaHuman, one set "
          "every 1/60 of a second.")

H2("6.2  Closer recreation in utils/model/model.py")
P("Alongside the working pipeline, this project includes a closer "
  "re-implementation of the model architecture in "
  "<font face='Courier'>utils/model/model.py</font>. The file mirrors the "
  "structure of the pretrained model — RoPE-augmented multi-head attention, "
  "feed-forward sublayers with 4&times; expansion, encoder/decoder with "
  "residual connections and layer-norm, and an output linear projection — and "
  "is the version that would be retrained from scratch in a longer follow-up. "
  "It is written entirely by me and is the more readable reference for "
  "anyone trying to understand or extend the architecture.")

H2("6.3  Training data")
P("Training is out of scope for this UGP, but the data pipeline that would "
  "be needed for it is straightforward: any video of a human speaker that "
  "comes paired with frame-level ARKit blendshape values can be used. The "
  "most accessible source is Apple's <i>Live Link Face</i> iPhone app, which "
  "records the audio plus the ARKit blendshape stream from the TrueDepth "
  "camera at 60&nbsp;FPS and saves them in time-aligned files. A few hours "
  "of recording from a single subject already gives enough paired (audio, "
  "blendshape) frames to fine-tune a model of this size; that is the "
  "intended next step beyond this UGP.")

# -------- 7 Setup Guide --------
H1("7. Setup Guide")
P("This section is written so that someone with no prior context can clone "
  "the repository, install everything, and have a MetaHuman talking back to "
  "them. The instructions assume Windows 11 with an NVIDIA GPU because that "
  "is what the project was developed on, but the Python side is "
  "platform-agnostic. Linux and macOS work for everything except Unreal "
  "Engine MetaHuman rendering, which is best-supported on Windows.")

H2("7.1  Prerequisites")
B([
  "<b>Operating system:</b> Windows 10 or 11 (recommended), or Linux / macOS "
  "if you only care about the Python pipeline and not the MetaHuman.",
  "<b>GPU:</b> any NVIDIA GPU with 4&nbsp;GB+ VRAM and CUDA 11.8 or newer. "
  "CPU-only also works but inference is roughly 5x slower.",
  "<b>Python:</b> 3.10 or 3.11 (3.11 was used during development).",
  "<b>Git</b> for cloning the repository.",
  "<b>FFmpeg</b> on the system PATH — required by <i>librosa</i> and "
  "<i>pydub</i> to decode audio.",
  "<b>Unreal Engine 5.3 or newer</b> with the <i>MetaHuman</i> and "
  "<i>Live Link</i> plugins enabled. Skip this if you only want the audio "
  "side.",
  "<b>An LLM API key</b> — either an OpenRouter key (free tier works) or a "
  "local Llama server. Setup for both is shown below.",
  "<b>A TTS provider</b> — either an ElevenLabs API key, or a local TTS "
  "server such as Kokoro running on port 8000.",
])

H2("7.2  Step 1 — Clone the repository")
C(
"""git clone <repo-url> erwin
cd erwin"""
)

H2("7.3  Step 2 — Create a Python environment")
P("A virtual environment is strongly recommended so the dependencies don't "
  "collide with your system Python.")
C(
"""python -m venv venv

# Windows:
venv\\Scripts\\activate

# Linux / macOS:
source venv/bin/activate

python -m pip install --upgrade pip"""
)

H2("7.4  Step 3 — Install Python dependencies")
P("The base requirements are listed in <font face='Courier'>requirements.txt</font>. "
  "PyTorch and Flask are deliberately not pinned there because their correct "
  "versions depend on your CUDA setup; install them separately.")
C(
"""# Project dependencies
pip install -r requirements.txt

# Audio + ML stack (one PyTorch line for your CUDA version)
pip install librosa flask numpy

# PyTorch with CUDA 12.1 (most modern NVIDIA GPUs)
pip install torch --index-url https://download.pytorch.org/whl/cu121

# OR PyTorch CPU-only (slower but no GPU needed)
pip install torch --index-url https://download.pytorch.org/whl/cpu"""
)
P("If you see an FFmpeg warning when starting the app, install FFmpeg from "
  "<font color='#1a4ea1'>ffmpeg.org</font> and add the <font face='Courier'>"
  "bin</font> directory to your system PATH.")

H2("7.5  Step 4 — Download the pre-trained audio-to-face model")
P("The model weights are hosted by ConvAI Tech on Hugging Face under the "
  "MIT license. They are not bundled with this repository because they are "
  "large; <font face='Courier'>*.pth</font> files are listed in "
  "<font face='Courier'>.gitignore</font>.")
P("Download the checkpoint from "
  "<font color='#1a4ea1'>huggingface.co/convaitech/NEUROSYNC/tree/main</font>"
  ", rename it to <font face='Courier'>model.pth</font>, and place it at:")
C("utils/model/model.pth")
P("The Flask backend in <font face='Courier'>erwin_all_in_one.py</font> "
  "loads the file from this exact path on startup.")

H2("7.6  Step 5 — Configure API keys and endpoints")
P("All system-wide settings live in <font face='Courier'>config.py</font>. "
  "Open it and review the following flags. The most common configuration is "
  "to use OpenRouter for the LLM and ElevenLabs for the TTS.")

H3("7.6.1  LLM provider")
B([
  "<b>Cloud (recommended for first run):</b> set <font face='Courier'>"
  "USE_LOCAL_LLM = False</font> and put your OpenRouter key in the "
  "<font face='Courier'>OPENROUTER_API_KEY</font> environment variable, or "
  "edit it directly in <font face='Courier'>config.py</font>. Get a free "
  "key from <font color='#1a4ea1'>openrouter.ai/keys</font>.",
  "<b>Local Llama:</b> set <font face='Courier'>USE_LOCAL_LLM = True</font> "
  "and run a local OpenAI-compatible server on port 5050. The repository "
  "ships starter scripts in <font face='Courier'>utils/llm/local_api/</font> "
  "that wrap Llama 3.1 / 3.2.",
])

H3("7.6.2  TTS provider")
B([
  "<b>ElevenLabs (cloud):</b> set <font face='Courier'>USE_LOCAL_AUDIO = "
  "False</font> and export <font face='Courier'>ELEVEN_LABS_API_KEY</font> "
  "as an environment variable. Pick a voice name in "
  "<font face='Courier'>DEFAULT_VOICE_NAME</font>.",
  "<b>Local TTS:</b> set <font face='Courier'>USE_LOCAL_AUDIO = True</font>. "
  "You'll need a local TTS server running on the URL configured by "
  "<font face='Courier'>LOCAL_TTS_URL</font> (default http://127.0.0.1:8000). "
  "Kokoro is included as a wrapper in <font face='Courier'>utils/tts/kokoro/"
  "</font>; any TTS that returns WAV bytes from a JSON POST will work.",
])

H3("7.6.3  Optional features")
B([
  "<b>Vector-DB memory:</b> set <font face='Courier'>USE_VECTOR_DB = True</font> "
  "and run an embedding server on <font face='Courier'>"
  "EMBEDDING_LOCAL_SERVER_URL</font> (or set <font face='Courier'>"
  "USE_OPENAI_EMBEDDING = True</font> to use OpenAI embeddings instead).",
  "<b>Body emotes:</b> set <font face='Courier'>ENABLE_EMOTE_CALLS = True</font>. "
  "An emote socket listener should be running on "
  "<font face='Courier'>EMOTE_SERVER_PORT = 7777</font>. The "
  "<i>startspeaking</i> / <i>stopspeaking</i> tokens drive body language in "
  "Unreal in tandem with the lip-sync.",
])

H2("7.7  Step 6 — Set up Unreal Engine and the MetaHuman")
P("If you only want the audio pipeline you can skip this section. To see the "
  "MetaHuman talk, follow these steps once.")
B([
  "Install Unreal Engine 5.3 or newer via the Epic Games Launcher.",
  "Create a new blank Unreal project. Open <i>Edit &raquo; Plugins</i>, "
  "search for <b>Live Link</b> and <b>MetaHuman</b>, enable both, and "
  "restart the editor.",
  "Open <i>Quixel Bridge</i> from inside Unreal, browse the MetaHuman "
  "library, pick any character and download to the project.",
  "Drag the MetaHuman blueprint into your scene. Select it, scroll to the "
  "<i>LiveLink</i> properties on the face skeletal-mesh component, and tick "
  "<b>Use ARKit Face</b>.",
  "Open <i>Window &raquo; Live Link</i>. Click <b>+ Source &raquo; Message "
  "Bus Source</b> &raquo; <b>LiveLinkFace</b>. The source name doesn't "
  "matter; what matters is that Unreal is now listening on UDP port 11111 "
  "of localhost — which is the port ERWIN sends to.",
  "Press <b>Play</b> in the editor. The MetaHuman is now ready to receive "
  "blendshape packets.",
])

H2("7.8  Step 7 — Run ERWIN")
P("Once everything above is configured, the application launches itself. "
  "It spawns the Flask ML backend as a child process, so you only need to "
  "run one command:")
C("python erwin_app.py")
P("A black terminal-style Tkinter window opens. Wait until the status line "
  "reads <i>[SYSTEM] Ready! Chat with ERWIN.</i> — this can take 10–20 "
  "seconds the first time because the model has to load onto the GPU and "
  "the LLM connection is being warmed up. Type a message in the entry "
  "field, press <b>Enter</b>, and you should hear ERWIN speak through your "
  "speakers and see the MetaHuman lip-sync in Unreal.")

H2("7.9  Step 8 — Verify the pipeline (smoke test)")
P("If the MetaHuman doesn't move on the first message, isolate the failing "
  "stage by checking each component independently:")
B([
  "<b>Flask backend reachable?</b> Open "
  "<font face='Courier'>http://127.0.0.1:5000/audio_to_blendshapes</font> in "
  "a browser — you should see a method-not-allowed message (good — it means "
  "the route is alive).",
  "<b>LLM responding?</b> The terminal window prints streaming tokens as "
  "the model talks. No tokens = LLM key wrong or local server down.",
  "<b>TTS working?</b> The system prints <i>TTS generation failed</i> if "
  "the TTS endpoint can't be reached. Check API key / local server.",
  "<b>LiveLink connection?</b> In Unreal's <i>Live Link</i> window, the "
  "source should show a green tick when ERWIN is sending. If it stays grey, "
  "Unreal isn't bound to UDP 11111 — re-check the LiveLinkFace source.",
  "<b>Audio plays but face doesn't move?</b> The blendshape packets are "
  "going to UDP 11111 but the MetaHuman blueprint isn't subscribed. "
  "Re-tick <i>Use ARKit Face</i> on the face component.",
])

H2("7.10  Common gotchas")
B([
  "<b>CUDA out-of-memory.</b> Set <font face='Courier'>use_half_precision = "
  "True</font> in the <font face='Courier'>config</font> dict at the top of "
  "<font face='Courier'>erwin_all_in_one.py</font>. This halves model VRAM.",
  "<b>FFmpeg not found.</b> Install FFmpeg, restart the terminal, and "
  "re-run.",
  "<b>Port 5000 already in use.</b> Kill the previous backend process "
  "(<i>Task Manager</i> or <font face='Courier'>lsof -i :5000</font>) and "
  "relaunch.",
  "<b>OpenRouter rate-limited.</b> The free tier has a per-minute cap. "
  "Either upgrade or switch to a local LLM by flipping "
  "<font face='Courier'>USE_LOCAL_LLM</font>.",
  "<b>Audio plays but blendshapes are silent.</b> Most often the model "
  "<font face='Courier'>.pth</font> file is missing. Re-download to "
  "<font face='Courier'>utils/model/model.pth</font>.",
])

# -------- 8 Conclusion --------
H1("8. Conclusion and Future Work")
P("ERWIN demonstrates that a fully embodied conversational character — voice, "
  "face, body language — can be built end-to-end with open-source components "
  "on a single workstation. The non-trivial engineering effort is not in any "
  "individual component but in the orchestration: streaming the LLM so TTS "
  "can start early, decoupling TTS from inference with a queue, pre-encoding "
  "LiveLink frames to keep the playback loop tight, and gracefully handling "
  "interruption.")
P("The natural directions for follow-up work are: (i) replacing the "
  "pretrained NEUROSYNC weights with a from-scratch model trained on "
  "iPhone Live Link Face captures of a target speaker, so the resulting "
  "MetaHuman matches that speaker's idiolect; (ii) folding the TTS step "
  "into the model itself, eliminating the audio round-trip; and (iii) "
  "replacing the Tkinter UI with a microphone-driven loop so the system "
  "is fully voice-to-voice.")

# References / acknowledgements
H1("9. References & Acknowledgements")
B([
  "ConvAI Tech, <i>NEUROSYNC: Audio-to-Face model.</i> "
  "huggingface.co/convaitech/NEUROSYNC. MIT License. (Pretrained weights used "
  "by this project.)",
  "Apple, <i>Live Link Face</i>. iOS app, free. (Suggested training-data source.)",
  "Epic Games, <i>MetaHuman</i> &amp; <i>LiveLink</i> protocols, Unreal Engine.",
  "OpenAI / OpenRouter — LLM streaming protocol used by the conversation layer.",
  "<i>librosa</i>, <i>PyTorch</i>, <i>Flask</i>, <i>pygame</i>, <i>reportlab</i> — "
  "core software dependencies.",
])

# ----------------------------------------------------------------------------
# Build
# ----------------------------------------------------------------------------
doc = TocDocTemplate(
    PDF_PATH,
    pagesize=A4,
    leftMargin=MARGIN_L, rightMargin=MARGIN_R,
    topMargin=MARGIN_T, bottomMargin=MARGIN_B,
    title="ERWIN — UGP Report",
    author="Revanth K",
)

frame = Frame(MARGIN_L, MARGIN_B, PAGE_W - MARGIN_L - MARGIN_R,
              PAGE_H - MARGIN_T - MARGIN_B, id="normal")
title_tmpl = PageTemplate(id="title", frames=[frame],
                          onPage=_title_page)
body_tmpl  = PageTemplate(id="body",  frames=[frame],
                          onPage=_page_decoration)
doc.addPageTemplates([title_tmpl, body_tmpl])

# First page uses title template; switch to body template after.
real_story = [NextPageTemplate("body")] + story
doc.multiBuild(real_story)
print(f"Wrote {PDF_PATH}")
