"""Build the report figures (#27) from the committed tables in results/.

Usage (CPU, no Drive, no GPU; needs matplotlib, which is in the `figures` extra):
    pip install -e .[figures]
    python scripts/figures.py

Reads results/test_table.md, results/latency.md, results/test_by_category.md and
results/answer_metrics.md, and writes four PNGs to results/figures/:

    retrieval_recall.png    test Recall@10 for the 11 setups
    latency_vs_recall.png   retrieval latency (median, L4) against test Recall@10
    category_heatmap.png    test Recall@10 by question category and setup
    answer_metrics.png      answer correctness and false refusals, 7 main runs

Every number comes from those tables, so rerun this after any of them changes.
Nothing else is read or modified.
"""

from __future__ import annotations

import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results"
OUT = RESULTS / "figures"

# Palette: the dataviz reference instance, light mode (validated: blue/orange pass
# every check all-pairs, CVD dE 24.7). Text never wears a series color.
BLUE, ORANGE = "#2a78d6", "#eb6834"
INK, INK_2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df"
SURFACE = "#ffffff"
BLUES = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

# Setup names as they appear in each table -> one display name used in every figure.
TEST_TABLE_NAMES = {
    "R1 (BM25)": "R1",
    "R2 (BGE-base)": "R2",
    "R3 (Qwen3)": "R3",
    "R4 (fine-tuned BGE)": "R4",
    "R5 (R1+R3 RRF)": "R5",
    "R1+R4 RRF (k=60)": "R1+R4",
    "R1 + R6": "R1+R6",
    "R3 + R6": "R3+R6",
    "R4 + R6": "R4+R6",
    "R5 + R6": "R5+R6",
    "R1+R4 + R6": "R1+R4+R6",
}
ANSWER_NAMES = {
    "R1 (BM25)": "R1",
    "R2 (BGE-base)": "R2",
    "R3 (Qwen3-4B)": "R3",
    "R4 (fine-tuned BGE)": "R4",
    "R5 (R1+R3 RRF)": "R5",
    "R5+R6 (reranked)": "R5+R6",
    "R1+R4 (B0)": "R1+R4",
}
DESCRIPTIONS = {
    "R1": "BM25",
    "R2": "BGE-base",
    "R3": "Qwen3-Embedding-4B",
    "R4": "fine-tuned BGE-base",
    "R5": "BM25 + Qwen3 (RRF)",
    "R1+R4": "BM25 + fine-tuned BGE (RRF), B0",
    "R1+R6": "BM25, reranked",
    "R3+R6": "Qwen3, reranked",
    "R4+R6": "fine-tuned BGE, reranked",
    "R5+R6": "BM25 + Qwen3, reranked",
    "R1+R4+R6": "B0, reranked",
}


def reranked(name: str) -> bool:
    return name.endswith("+R6")


# ---------------------------------------------------------------- table parsing


def md_tables(path: Path) -> list[list[dict[str, str]]]:
    """Every pipe table in a markdown file, as a list of row dicts keyed by header."""
    tables, block = [], []
    for line in path.read_text(encoding="utf-8").splitlines() + [""]:
        if line.strip().startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
            continue
        if len(block) >= 3:
            header, rows = block[0], block[2:]  # block[1] is the --- separator
            tables.append([dict(zip(header, r)) for r in rows])
        block = []
    return tables


def num(cell: str) -> float:
    return float(cell.rstrip("%"))


def load_test_recall() -> dict[str, float]:
    (table,) = md_tables(RESULTS / "test_table.md")
    out = {TEST_TABLE_NAMES[r["run"]]: num(r["recall@10"]) for r in table}
    assert len(out) == 11, out
    return out


def load_latency() -> dict[str, float]:
    table = next(t for t in md_tables(RESULTS / "latency.md") if "Setup" in t[0])
    out = {r["Setup"]: num(r["Retrieval median ms"]) for r in table}
    assert set(out) == set(TEST_TABLE_NAMES.values()), out
    return out


def load_category() -> tuple[list[str], list[int], list[str], list[list[float]]]:
    recall = md_tables(RESULTS / "test_by_category.md")[0]  # first table is recall@10
    setups = [c for c in recall[0] if c not in ("Category", "n")]
    cats, ns, values = [], [], []
    for r in recall:
        cats.append(r["Category"].replace(" ⚠ small n", "").replace("_", " "))
        ns.append(int(r["n"]))
        values.append([num(r[s]) for s in setups])
    return cats, ns, setups, values


def load_answers() -> dict[str, tuple[float, float]]:
    main = md_tables(RESULTS / "answer_metrics.md")[0]  # first table is the main runs
    out = {ANSWER_NAMES[r["Run"]]: (num(r["Correctness"]), num(r["False-refusal"])) for r in main}
    assert len(out) == 7, out
    return out


# ---------------------------------------------------------------- styling


def style() -> None:
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "text.color": INK,
        "axes.labelcolor": INK_2,
        "axes.edgecolor": GRID,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "legend.fontsize": 9,
    })


def bare_value_axis(ax, axis: str = "x") -> None:
    """Recessive grid on the value axis only; no spine on the category side."""
    ax.grid(axis=axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def save(fig, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    fig.savefig(path, dpi=200, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)
    return path


def legend_patches(ax, loc="lower right"):
    ax.legend(handles=_patches(), loc=loc)


def legend_below(fig, y: float = 0.0):
    """Legend in a row under the plot, clear of every bar and label."""
    fig.legend(handles=_patches(), loc="upper center", ncol=2, bbox_to_anchor=(0.5, y))


def _patches():
    from matplotlib.patches import Patch

    return [Patch(color=BLUE, label="first-stage retrieval"),
            Patch(color=ORANGE, label="+ cross-encoder reranker (R6)")]


# ---------------------------------------------------------------- figures


def fig_retrieval(recall: dict[str, float]) -> Path:
    order = sorted(recall, key=recall.get)  # lowest at the bottom
    fig, ax = plt.subplots(figsize=(7.0, 4.4))
    y = range(len(order))
    vals = [recall[s] for s in order]
    ax.barh(y, vals, height=0.62, color=[ORANGE if reranked(s) else BLUE for s in order],
            edgecolor=SURFACE, linewidth=1)
    ax.set_yticks(list(y), [f"{s}  ·  {DESCRIPTIONS[s]}" for s in order])
    for yi, v in zip(y, vals):
        ax.text(v + 0.008, yi, f"{v:.3f}", va="center", fontsize=8.5, color=INK_2, zorder=4,
                bbox=dict(facecolor=SURFACE, edgecolor="none", pad=0.6))
    ax.axvline(recall["R1"], color=MUTED, linewidth=1, linestyle=(0, (3, 3)), zorder=3)
    ax.text(recall["R1"], len(order) - 0.35, " BM25 baseline", fontsize=8, color=MUTED, va="bottom")
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("Recall@10 (test, 376 scorable questions)")
    ax.set_title("Retrieval quality by setup")
    bare_value_axis(ax)
    fig.tight_layout()
    legend_below(fig)
    return save(fig, "retrieval_recall.png")


# Label offsets (points) chosen by eye so the 11 labels don't collide.
SCATTER_OFFSETS = {
    "R1": (8, -3), "R2": (8, -3), "R3": (8, -10), "R4": (-8, 6), "R5": (-8, 6),
    "R1+R4": (-8, 6), "R1+R6": (8, -6), "R3+R6": (8, -4), "R4+R6": (-8, -12),
    "R5+R6": (8, 2), "R1+R4+R6": (-8, 6),
}


def fig_latency(recall: dict[str, float], latency: dict[str, float]) -> Path:
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    for s in recall:
        ax.scatter(latency[s], recall[s], s=58, zorder=3,
                   color=ORANGE if reranked(s) else BLUE, edgecolor=SURFACE, linewidth=1.5)
        dx, dy = SCATTER_OFFSETS[s]
        ax.annotate(s, (latency[s], recall[s]), xytext=(dx, dy), textcoords="offset points",
                    ha="left" if dx > 0 else "right", va="center", fontsize=8.5, color=INK)
    ax.set_xscale("log")
    ax.set_xticks([20, 50, 100, 200, 500, 1000], ["20", "50", "100", "200", "500", "1,000"])
    ax.minorticks_off()
    ax.set_xlim(14, 1600)
    ax.set_ylim(0.48, 0.82)
    ax.set_xlabel("Retrieval latency, median ms per question (L4 GPU, log scale)")
    ax.set_ylabel("Recall@10 (test)")
    ax.set_title("Accuracy vs retrieval latency")
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)
    legend_patches(ax, loc="lower right")
    ax.text(0, -0.2, "Generation (Qwen3.5-9B) adds a median of ~10.5 s to every setup and is not shown.",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    return save(fig, "latency_vs_recall.png")


def fig_category(cats, ns, setups, values) -> Path:
    cmap = LinearSegmentedColormap.from_list("lumbr_blues", BLUES)
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    im = ax.imshow(values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(setups)), setups, rotation=35, ha="right")
    ax.set_yticks(range(len(cats)),
                  [f"{c}  (n={n}){' *' if n < 20 and c != 'OVERALL' else ''}" for c, n in zip(cats, ns)])
    for i, row in enumerate(values):
        for j, v in enumerate(row):
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.8,
                    color="#ffffff" if v >= 0.55 else INK)
    # white gaps between cells and a rule above OVERALL
    ax.set_xticks([x - 0.5 for x in range(1, len(setups))], minor=True)
    ax.set_yticks([y - 0.5 for y in range(1, len(cats))], minor=True)
    ax.grid(which="minor", color=SURFACE, linewidth=2)
    ax.axhline(len(cats) - 1.5, color=INK, linewidth=1.2)
    ax.tick_params(which="both", length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    cbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cbar.set_label("Recall@10", color=INK_2)
    cbar.outline.set_visible(False)
    cbar.ax.tick_params(length=0, labelsize=8)
    ax.set_title("Recall@10 by question category (test)")
    ax.text(0, -0.28, "* fewer than 20 questions: read as descriptive only.",
            transform=ax.transAxes, fontsize=8, color=MUTED)
    return save(fig, "category_heatmap.png")


def fig_answers(answers: dict[str, tuple[float, float]]) -> Path:
    order = sorted(answers, key=lambda s: answers[s][0])  # by correctness, best on top
    fig, (left, right) = plt.subplots(1, 2, figsize=(8.4, 3.6), sharey=True,
                                      gridspec_kw={"wspace": 0.12})
    y = range(len(order))
    labels = [f"{s}  ·  {DESCRIPTIONS[s]}" for s in order]
    for ax, idx, title, xmax in ((left, 0, "Correctness (higher is better)", 70),
                                 (right, 1, "False refusals (lower is better)", 50)):
        vals = [answers[s][idx] for s in order]
        ax.barh(y, vals, height=0.62, color=[ORANGE if reranked(s) else BLUE for s in order],
                edgecolor=SURFACE, linewidth=1)
        for yi, v in zip(y, vals):
            ax.text(v + 0.8, yi, f"{v:.1f}%", va="center", fontsize=8.5, color=INK_2)
        ax.set_xlim(0, xmax)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("% of test questions" if idx == 0 else "% of answerable test questions")
        bare_value_axis(ax)
    left.set_yticks(list(y), labels)
    fig.suptitle("Answer quality by retrieval setup (LLM judge, 400 test questions)",
                 x=0.02, ha="left", fontsize=11, fontweight="bold", y=1.03)
    legend_below(fig, y=-0.04)
    return save(fig, "answer_metrics.png")


def main() -> None:
    style()
    recall = load_test_recall()
    paths = [
        fig_retrieval(recall),
        fig_latency(recall, load_latency()),
        fig_category(*load_category()),
        fig_answers(load_answers()),
    ]
    for p in paths:
        print("wrote", p.relative_to(REPO))


if __name__ == "__main__":
    main()
