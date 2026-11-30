"""Draw the report's system architecture diagram (#27): offline indexing and training
above, the shared indexes in the middle, online answering below.

Usage (CPU only; needs matplotlib, which is in the `figures` extra):
    python scripts/architecture.py            # report version
    python scripts/architecture.py --slides   # deck version, results/figures/slides/

Writes results/figures/architecture.png. The numbers in the boxes are typed in from
the report (section 4 data, section 5 components); edit BOXES if they change.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "results" / "figures" / "architecture.png"

# Same palette as scripts/figures.py: blue = retrieval, orange = reranker (R6).
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
NEUTRAL_FILL, NEUTRAL_EDGE = "#f4f4f2", "#a3a29c"
BLUE_FILL, ORANGE_FILL = "#e3eefb", "#fdebe2"
BAND = "#fafaf8"

BAND_EDGE, BAND_LABEL, PAGE = "#e4e3df", MUTED, "white"
ARROW = MUTED
STYLES = {
    "neutral": (NEUTRAL_FILL, NEUTRAL_EDGE),
    "blue": (BLUE_FILL, BLUE),
    "orange": (ORANGE_FILL, ORANGE),
}


def use_slides_theme() -> None:
    """The deck's dark scheme (see scripts/figures_slides.py): cards on dark brown,
    green for retrieval, cream for the reranker."""
    global INK, INK_2, MUTED, BAND, BAND_EDGE, BAND_LABEL, PAGE, ARROW, STYLES, OUT
    bg, card, green, cream = "#2a1f19", "#3a2e28", "#adc690", "#f3eee6"
    INK, INK_2, MUTED = cream, "#cfc6bb", "#9a8c80"
    BAND, BAND_EDGE, BAND_LABEL, PAGE, ARROW = card, card, green, bg, "#9a8c80"
    STYLES = {
        "neutral": (bg, "#5a4d44"),
        "blue": (bg, green),
        "orange": (bg, cream),
    }
    OUT = OUT.parent / "slides" / OUT.name


def box(ax, x, y, w, h, title, sub="", style="neutral", dashed=False):
    fill, edge = STYLES[style]
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.12",
        facecolor=fill, edgecolor=edge, linewidth=1.2,
        linestyle=(0, (4, 3)) if dashed else "solid", zorder=2))
    cx = x + w / 2
    if sub:
        ax.text(cx, y + h - 0.3, title, ha="center", va="top", fontsize=9.5,
                fontweight="bold", color=INK, zorder=3)
        ax.text(cx, y + h - 0.68, sub, ha="center", va="top", fontsize=7.6,
                color=INK_2, linespacing=1.35, zorder=3)
    else:
        ax.text(cx, y + h / 2, title, ha="center", va="center", fontsize=9.5,
                fontweight="bold", color=INK, zorder=3)


def arrow(ax, x0, y0, x1, y1, label=None, label_dx=0.12):
    ax.annotate("", xy=(x1, y1), xytext=(x0, y0), zorder=1,
                arrowprops=dict(arrowstyle="-|>", color=ARROW, lw=1.2,
                                shrinkA=0, shrinkB=0, mutation_scale=11))
    if label:
        ax.text((x0 + x1) / 2 + label_dx, (y0 + y1) / 2, label, fontsize=7.2,
                color=MUTED, ha="left", va="center", style="italic")


def line(ax, xs, ys):
    ax.plot(xs, ys, color=ARROW, lw=1.2, zorder=1, solid_capstyle="butt")


def band(ax, y0, y1, label):
    ax.add_patch(FancyBboxPatch(
        (0.15, y0), 15.7, y1 - y0, boxstyle="round,pad=0,rounding_size=0.2",
        facecolor=BAND, edgecolor=BAND_EDGE, linewidth=1.0, zorder=0))
    ax.text(15.65, y1 - 0.22, label, ha="right", va="top", fontsize=8.5,
            fontweight="bold", color=BAND_LABEL)


def main() -> None:
    fig, ax = plt.subplots(figsize=(12, 9.4), facecolor=PAGE)
    ax.set_xlim(0, 16)
    ax.set_ylim(0, 12.5)
    ax.set_aspect("equal")
    ax.axis("off")

    # ---- offline: indexing and training -------------------------------------
    band(ax, 7.25, 12.35, "OFFLINE: INDEXING AND TRAINING")
    row_a, row_h = 10.2, 1.45
    box(ax, 0.4, row_a, 2.85, row_h, "EnterpriseRAG-Bench",
        "512K docs, 9 sources\n500 questions")
    box(ax, 3.6, row_a, 2.6, row_h, "Subsample",
        "139K docs: gold +\nlook-alikes + random")
    box(ax, 6.6, row_a, 3.1, row_h, "Chunker",
        "772,960 passages\ndated header, ≤512 tokens")
    box(ax, 10.1, row_a, 2.8, row_h, "Synthetic questions",
        "Qwen3-8B, 53K\ngold docs excluded")
    box(ax, 13.3, row_a, 2.3, row_h, "Filter",
        "cross-encoder\nscore threshold")
    for x0, x1 in [(3.25, 3.6), (6.2, 6.6), (9.7, 10.1), (12.9, 13.3)]:
        arrow(ax, x0, row_a + row_h / 2, x1, row_a + row_h / 2)

    row_b = 7.6
    box(ax, 10.45, row_b, 5.15, 1.55, "Fine-tune R4 (bge-base, 110M)",
        "hard negatives from BM25 + R2, false-negative guards\n"
        "cached MNRL (InfoNCE), early stop on dev Recall@10", style="blue")
    arrow(ax, 14.45, row_a, 14.45, row_b + 1.55)

    # ---- indexes ---------------------------------------------------------------
    idx_y, idx_h = 5.45, 1.05
    ax.text(0.4, idx_y + idx_h + 0.62, "INDEXES  (built offline, searched online)",
            fontsize=8.5, fontweight="bold", color=BAND_LABEL, va="center")
    idx = [
        (0.4, "R1  BM25", "Pyserini / Lucene"),
        (4.3, "R2  bge-base-en-v1.5", "FAISS"),
        (8.2, "R3  Qwen3-Embedding-4B", "FAISS"),
        (12.1, "R4  fine-tuned bge-base", "FAISS"),
    ]
    centers = []
    for x, t, s in idx:
        box(ax, x, idx_y, 3.5, idx_h, t, s, style="blue")
        centers.append(x + 1.75)
    # chunker feeds R1–R3 through a bus; R4 comes from training
    bus_top = idx_y + idx_h + 0.28
    chunk_cx = 6.6 + 1.55
    line(ax, [chunk_cx, chunk_cx], [row_a, bus_top])
    line(ax, [centers[0], centers[2]], [bus_top, bus_top])
    for cx in centers[:3]:
        arrow(ax, cx, bus_top, cx, idx_y + idx_h)
    ax.text(chunk_cx + 0.12, 8.6, "passages", fontsize=7.2, color=MUTED,
            style="italic", va="center")
    arrow(ax, centers[3], row_b, centers[3], idx_y + idx_h)

    # ---- online: answering -----------------------------------------------------
    band(ax, 0.2, 4.8, "ONLINE: ANSWERING A QUESTION")
    on_y, on_h = 2.55, 1.6
    bus_bot = idx_y - 0.3
    for cx in centers:
        line(ax, [cx, cx], [idx_y, bus_bot])
    line(ax, [centers[0], centers[3]], [bus_bot, bus_bot])

    box(ax, 0.4, on_y, 1.85, on_h, "Question", "colleague DM\nor test question")
    box(ax, 2.7, on_y, 3.1, on_h, "First-stage retrieval",
        "R1–R4 alone\nR5 = RRF(R1, R3), k = 60\nB0 = RRF(R1, R4)", style="blue")
    box(ax, 6.25, on_y, 2.5, on_h, "Reranker R6",
        "optional\nbge-reranker-v2-m3\nreorders top 50", style="orange")
    box(ax, 9.2, on_y, 3.0, on_h, "Context (small-to-big)",
        "top 5 hits + ±1 neighbours\nmerged per doc, numbered\n[1]–[5] with dated header")
    box(ax, 12.65, on_y, 2.95, on_h, "Generator",
        "Qwen3.5-9B, thinking off\nvLLM, temp 0, 768 tok\nprompt v7 (SHA-256 logged)")
    arrow(ax, 4.25, bus_bot, 4.25, on_y + on_h)
    y_mid = on_y + on_h / 2
    for x0, x1 in [(2.25, 2.7), (5.8, 6.25), (8.75, 9.2), (12.2, 12.65)]:
        arrow(ax, x0, y_mid, x1, y_mid)

    low_y, low_h = 0.45, 1.6
    box(ax, 10.6, low_y, 5.0, low_h, "Answer parser",
        "[n] citations → doc IDs\nabstention: canned line, detected\nby the answer's opening (rule 2)")
    arrow(ax, 14.1, on_y, 14.1, low_y + low_h)
    box(ax, 5.25, low_y, 4.85, low_h, "Run folder → evaluation",
        "hits, answers, prompt hash, model, GPU\nRecall@10 · LLM judge · citation support\nhand-scoring · significance · latency")
    arrow(ax, 10.6, low_y + low_h / 2, 10.1, low_y + low_h / 2)
    box(ax, 0.4, low_y, 4.4, low_h, "Demo: First Day at Redwood",
        "serves B0 only, 4 GB AWS Lightsail\nONNX R4 encoder, FAISS float16\nsame prompt file and parser",
        dashed=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=200, bbox_inches="tight", facecolor=PAGE)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    import sys

    if "--slides" in sys.argv:
        use_slides_theme()
    main()
