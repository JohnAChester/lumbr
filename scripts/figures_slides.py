"""Slide versions of the report figures (#27), in the deck's dark colour scheme.

Usage (CPU only; needs matplotlib, which is in the `figures` extra):
    python scripts/figures_slides.py

Reads the same results tables as scripts/figures.py (and reuses its loaders), and
writes four PNGs to results/figures/slides/. The report figures are unchanged.

Colour meaning, as on the deck's results slide:
    green  the best setup, or setups tied for best (no significant difference)
    cream  the BM25 keyword baseline (R1)
    grey   everything else
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

from figures import (  # noqa: E402  (scripts/ is on sys.path when run directly)
    REPO, RESULTS, SCATTER_OFFSETS, load_answers, load_category, load_latency,
    load_test_recall,
)

OUT = RESULTS / "figures" / "slides"

# Deck palette, sampled from the slides.
BG = "#2a1f19"        # slide background
CARD = "#3a2e28"      # card / panel
GREEN = "#adc690"     # accent: best
CREAM = "#f3eee6"     # baseline bar, primary text
GREY_BAR = "#61544a"  # other bars
TEXT_2 = "#cfc6bb"    # secondary text
MUTED = "#9a8c80"     # captions, axes, dashed baseline
FONT = "Segoe UI"     # the deck uses a rounded face; swap in Comfortaa if installed

# Plain-language names, as on the deck. Codes stay so the report can cross-reference.
NAMES = {
    "R1": "Keyword search",
    "R2": "Small meaning model",
    "R3": "Big meaning model",
    "R4": "Ours: R2 fine-tuned",
    "R5": "Hybrid",
    "R1+R4": "Keyword + ours (demo)",
    "R1+R6": "Keyword, then re-rank",
    "R3+R6": "Big meaning model, then re-rank",
    "R4+R6": "Ours, then re-rank",
    "R5+R6": "Hybrid, then re-rank",
    "R1+R4+R6": "Keyword + ours + re-rank",
}
CODES = {"R5+R6": "R5 + R6", "R1+R4+R6": "R1 + R4 + R6", "R1+R4": "R1 + R4",
         "R1+R6": "R1 + R6", "R3+R6": "R3 + R6", "R4+R6": "R4 + R6"}
# R5+R6 vs R1+R4+R6 is not significant (results/test_significance.md), so both are best.
BEST_RETRIEVAL = {"R5+R6", "R1+R4+R6"}
EMPHASIS = {"R1+R4"}  # the demo setup: name in bold


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG,
        "font.family": FONT, "font.size": 12, "text.color": CREAM,
        "axes.labelcolor": TEXT_2, "xtick.color": TEXT_2, "ytick.color": TEXT_2,
        "axes.edgecolor": CARD,
    })


def code(s: str) -> str:
    return CODES.get(s, s)


def colour(s: str, best: set[str]) -> str:
    if s in best:
        return GREEN
    return CREAM if s == "R1" else GREY_BAR


def rounded_bars(ax, ys, widths, colours, height=0.58, radius_px=5) -> None:
    """Horizontal bars with rounded corners, like the deck's results slide."""
    fig = ax.figure
    fig.canvas.draw()
    bbox = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    x_per_px = (x1 - x0) / bbox.width
    y_per_px = abs(y1 - y0) / bbox.height
    for y, w, c in zip(ys, widths, colours):
        ax.add_patch(FancyBboxPatch(
            (0, y - height / 2), w, height,
            boxstyle=f"round,pad=0,rounding_size={radius_px * x_per_px}",
            mutation_aspect=y_per_px / x_per_px, facecolor=c, edgecolor="none", zorder=2))


def labels_left(fig, ax, order, best, x_code=0.02, x_name=None) -> None:
    """Green code column, then the plain name (cream, bold if best or the demo)."""
    for i, s in enumerate(order):
        y = ax.transData.transform((0, i))[1]
        _, fy = fig.transFigure.inverted().transform((0, y))
        fig.text(x_code, fy, code(s), color=GREEN, fontsize=12, va="center", ha="left")
        bold = s in best or s in EMPHASIS
        fig.text(x_name, fy, NAMES[s], color=CREAM if bold else TEXT_2, fontsize=12.5,
                 va="center", ha="left", fontweight="semibold" if bold else "normal")


def bar_axes(fig, rect, n, xmax):
    ax = fig.add_axes(rect)
    ax.set_xlim(0, xmax)
    ax.set_ylim(n - 0.5, -0.5)  # first item at the top
    ax.axis("off")
    return ax


def save(fig, name: str):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=200, pad_inches=0.25, bbox_inches="tight")
    plt.close(fig)
    return path


# ---------------------------------------------------------------- figures


def fig_retrieval(recall: dict[str, float]):
    order = sorted(recall, key=recall.get, reverse=True)
    n = len(order)
    fig = plt.figure(figsize=(12, 0.55 * n + 1.3))
    ax = bar_axes(fig, [0.37, 0.12, 0.53, 0.84], n, 0.85)
    vals = [recall[s] for s in order]
    rounded_bars(ax, range(n), vals, [colour(s, BEST_RETRIEVAL) for s in order])
    for i, v in enumerate(vals):
        ax.text(v + 0.012, i, f"{v * 100:.0f}%", va="center", fontsize=12.5, color=TEXT_2)
    base = recall["R1"]
    ax.plot([base, base], [-0.6, n - 0.35], color=MUTED, lw=1.2, ls=(0, (4, 4)), zorder=3,
            clip_on=False)
    ax.text(base, n - 0.1, "keyword baseline", ha="center", va="top", fontsize=10.5, color=TEXT_2)
    labels_left(fig, ax, order, BEST_RETRIEVAL, x_code=0.02, x_name=0.115)
    fig.text(0.02, 0.0, "Recall@10 on 376 test questions never used for training or tuning. "
             "Green: tied for best (no significant difference).", fontsize=10.5, color=TEXT_2)
    return save(fig, "retrieval_recall.png")


def fig_answers(answers: dict[str, tuple[float, float]]):
    order = sorted(answers, key=lambda s: answers[s][0], reverse=True)
    n = len(order)
    best = {max(answers, key=lambda s: answers[s][0])}
    fig = plt.figure(figsize=(13, 0.6 * n + 1.9))
    panels = [(0, "CORRECTNESS · HIGHER IS BETTER", 0.33, 72),
              (1, "FALSE REFUSALS · LOWER IS BETTER", 0.66, 52)]
    axes = []
    for idx, title, left, xmax in panels:
        ax = bar_axes(fig, [left, 0.1, 0.24, 0.74], n, xmax)
        vals = [answers[s][idx] for s in order]
        rounded_bars(ax, range(n), vals, [colour(s, best) for s in order])
        for i, v in enumerate(vals):
            ax.text(v + xmax * 0.025, i, f"{v:.0f}%", va="center", fontsize=12, color=TEXT_2)
        fig.text(left, 0.9, title, color=GREEN, fontsize=11, va="bottom")
        axes.append(ax)
    labels_left(fig, axes[0], order, best, x_code=0.02, x_name=0.12)
    fig.text(0.02, 0.0, "LLM judge on 400 test questions. False refusals: answerable questions "
             "the assistant declined.", fontsize=10.5, color=TEXT_2)
    return save(fig, "answer_metrics.png")


def fig_latency(recall: dict[str, float], latency: dict[str, float]):
    fig, ax = plt.subplots(figsize=(11, 6.2))
    for s in recall:
        c = colour(s, BEST_RETRIEVAL)
        ax.scatter(latency[s], recall[s], s=110, zorder=3, color=c if c != GREY_BAR else "#8f8174",
                   edgecolor=BG, linewidth=2)
        dx, dy = SCATTER_OFFSETS[s]
        ax.annotate(code(s), (latency[s], recall[s]), xytext=(dx * 1.3, dy * 1.3),
                    textcoords="offset points", ha="left" if dx > 0 else "right", va="center",
                    fontsize=11.5, color=GREEN if s in BEST_RETRIEVAL else TEXT_2)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000], ["20", "50", "100", "200", "500", "1,000"])
    ax.minorticks_off()
    ax.set_xlim(14, 1600)
    ax.set_ylim(0.48, 0.82)
    ax.set_yticks([0.5, 0.6, 0.7, 0.8], ["50%", "60%", "70%", "80%"])
    ax.grid(color=CARD, linewidth=1)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, labelsize=11)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.set_xlabel("Search time per question, median ms (L4 GPU, log scale)", fontsize=11.5,
                  labelpad=10)
    ax.set_ylabel("Recall@10 (test)", fontsize=11.5, labelpad=10)
    ax.text(0, -0.2, "Writing the answer (Qwen3.5-9B) adds about 10.5 s to every setup and "
            "isn't shown.", transform=ax.transAxes, fontsize=10.5, color=TEXT_2)
    return save(fig, "latency_vs_recall.png")


def fig_category(cats, ns, setups, values):
    cmap = LinearSegmentedColormap.from_list("deck_green", [CARD, "#5f6b4c", GREEN])
    fig, ax = plt.subplots(figsize=(13, 6.4))
    ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(setups)), [code(s) for s in setups], rotation=35, ha="right",
                  color=GREEN, fontsize=11)
    ax.set_yticks(range(len(cats)),
                  [f"{c}  (n={n}){' *' if n < 20 and c != 'OVERALL' else ''}"
                   for c, n in zip(cats, ns)], fontsize=11.5, color=TEXT_2)
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            r, g, b, _ = cmap(v)
            light = 0.2126 * r + 0.7152 * g + 0.0722 * b > 0.42  # pick the readable ink
            ax.text(j, i, f"{v * 100:.0f}", ha="center", va="center", fontsize=11,
                    color=BG if light else CREAM,
                    fontweight="semibold" if i == len(values) - 1 else "normal")
    ax.set_xticks([x - 0.5 for x in range(1, len(setups))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(cats))], minor=True)
    ax.grid(which="minor", color=BG, linewidth=3)
    ax.axhline(len(cats) - 1.5, color=CREAM, linewidth=1.5)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    ax.text(0, -0.24, "Recall@10 (%) on the test set. * fewer than 20 questions: read as "
            "descriptive only.", transform=ax.transAxes, fontsize=10.5, color=TEXT_2)
    return save(fig, "category_heatmap.png")


def main() -> None:
    style()
    recall = load_test_recall()
    paths = [
        fig_retrieval(recall),
        fig_answers(load_answers()),
        fig_latency(recall, load_latency()),
        fig_category(*load_category()),
    ]
    for p in paths:
        print("wrote", p.relative_to(REPO))


if __name__ == "__main__":
    main()
