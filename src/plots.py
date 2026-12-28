# charts for the report, called by benchmark.py

import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap

from evaluate import hit_at, mean_reciprocal_rank

FIGURES_DIR = "reports/figures"
RESULTS_DIR = FIGURES_DIR + "/test_set_v2"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647", "#666666"]
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
RANK_COLORS = ["#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"]
MAX_K = 10

DIFFICULTIES = [
    ("direct", "Direct"),
    ("paraphrase", "Paraphrase"),
    ("confusable", "Confusable"),
    ("acronym", "Acronym"),
    ("n/a", "Similar paper"),
]

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Helvetica Neue", "Arial", "DejaVu Sans"],
    "font.size": 11,
    "text.color": INK,
    "axes.edgecolor": AXIS,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "legend.frameon": False,
})


def save(fig, name, folder=RESULTS_DIR):
    os.makedirs(folder, exist_ok=True)
    fig.savefig(f"{folder}/{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def title(ax, text, subtitle):
    ax.set_title(text, loc="left", fontsize=13, fontweight="bold", pad=26)
    ax.text(0, 1.03, subtitle, transform=ax.transAxes, color=MUTED, fontsize=10)


def confidence_interval(rows, draws=5000):
    rng = random.Random(0)
    values = sorted(mean_reciprocal_rank(rng.choices(rows, k=len(rows))) for _ in range(draws))
    return values[int(0.025 * draws)], values[int(0.975 * draws)]


def plot_mrr(results, random_probabilities):
    random_mrr = sum(p / rank for rank, p in enumerate(random_probabilities, start=1))
    labels = ["Random"] + list(results)
    values = [random_mrr] + [mean_reciprocal_rank(rows) for rows in results.values()]

    fig, ax = plt.subplots(figsize=(7.5, 1.2 + 0.55 * len(labels)))
    ax.barh(labels, values, height=0.45, color=[AXIS] + COLORS[:len(results)])
    ax.text(random_mrr + 0.015, 0, f"{random_mrr:.3f}", va="center")
    for y, rows in enumerate(results.values(), start=1):
        low, high = confidence_interval(rows)
        ax.plot([low, high], [y, y], color=INK, linewidth=1.5)
        ax.text(high + 0.015, y, f"{values[y]:.3f}", va="center")
    ax.set_xlim(0, 1.08)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.invert_yaxis()
    ax.grid(axis="x")
    n = len(next(iter(results.values())))
    title(ax, "MRR by method", f"{n} queries, black line = 95% bootstrap interval")
    save(fig, "mrr_by_method")


def plot_hit_at_k(results, random_probabilities):
    ks = list(range(1, MAX_K + 1))
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for color, (label, rows) in zip(COLORS, results.items()):
        ax.plot(ks, [hit_at(rows, k) for k in ks], color=color, linewidth=2, marker="o",
                markersize=7, markeredgecolor="white", label=label)
    ax.plot(ks, [sum(random_probabilities[:k]) for k in ks], color=MUTED, linewidth=1.5,
            linestyle=(0, (4, 3)), label="Random")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.05)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:.0%}")
    ax.set_xlabel("k (papers returned)")
    ax.grid(axis="y")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    title(ax, "hit@k", "share of queries with an expected paper in the top k")
    save(fig, "hit_at_k")


def plot_difficulty(results):
    fig, ax = plt.subplots(figsize=(7.5, 4))
    width = min(0.4, 0.8 / len(results))
    first_rows = next(iter(results.values()))
    ticks = []
    for x, (difficulty, name) in enumerate(DIFFICULTIES):
        ticks.append(f"{name}\nn={sum(row['difficulty'] == difficulty for row in first_rows)}")
        for i, rows in enumerate(results.values()):
            mrr = mean_reciprocal_rank([row for row in rows if row["difficulty"] == difficulty])
            position = x + (i - (len(results) - 1) / 2) * width
            ax.bar(position, mrr, width=width, color=COLORS[i], edgecolor="white", linewidth=1.5)
            if len(results) <= 2:
                ax.text(position, mrr + 0.02, f"{mrr:.2f}", ha="center")
    ax.set_xticks(range(len(ticks)), ticks)
    ax.set_ylim(0, 1.1)
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.grid(axis="y")
    if len(results) > 1:
        handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in COLORS[:len(results)]]
        ax.legend(handles, list(results), loc="upper left", bbox_to_anchor=(1, 1))
    subtitle = "MRR" if len(results) > 1 else "MRR, " + next(iter(results))
    title(ax, "Results by query difficulty", subtitle)
    save(fig, "mrr_by_difficulty")


def plot_ranks(results):
    order = [difficulty for difficulty, _ in DIFFICULTIES]
    first_rows = next(iter(results.values()))
    columns = sorted(range(len(first_rows)), key=lambda i: order.index(first_rows[i]["difficulty"]))
    ranks = [[rows[i]["rank"] for i in columns] for rows in results.values()]

    fig, ax = plt.subplots(figsize=(max(12, 0.36 * len(columns)), 1.2 + 0.5 * len(results)))
    cmap = ListedColormap(RANK_COLORS)
    norm = BoundaryNorm([0.5, 1.5, 3.5, 10.5, 10000], cmap.N)
    ax.pcolormesh(ranks, cmap=cmap, norm=norm, edgecolors="white", linewidth=2)
    for y, line in enumerate(ranks):
        for x, rank in enumerate(line):
            ax.text(x + 0.5, y + 0.5, rank, ha="center", va="center", fontsize=10,
                    color="white" if rank > 3 else INK)

    ax.set_xticks([x + 0.5 for x in range(len(columns))],
                  [first_rows[i]["id"] for i in columns], fontsize=9)
    ax.set_yticks([y + 0.5 for y in range(len(results))], list(results))
    ax.invert_yaxis()
    ax.spines[:].set_visible(False)

    start = 0
    for difficulty, name in DIFFICULTIES:
        count = sum(row["difficulty"] == difficulty for row in first_rows)
        ax.annotate(name, (start, 0), xytext=(3, 6), textcoords="offset points",
                    fontsize=10, color=MUTED)
        start += count
        if start < len(columns):
            ax.axvline(start, color="white", linewidth=8)

    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for color in RANK_COLORS]
    ax.legend(handles, ["1", "2-3", "4-10", "over 10"], title="Rank", loc="center left",
              bbox_to_anchor=(1, 0.5))
    ax.set_title("Rank of the expected paper, query by query", loc="left", fontsize=13,
                 fontweight="bold", pad=28)
    save(fig, "rank_by_query")


def plot_scores(results, out_of_corpus):
    size = len(out_of_corpus)
    fig, axes = plt.subplots(size, 1, figsize=(7.5, 1 + 1.6 * size), squeeze=False)
    for ax, color, label in zip(axes[:, 0], COLORS, out_of_corpus):
        rows = results[label]
        groups = [
            ("Right paper first", [row["top1_score"] for row in rows if row["rank"] == 1]),
            ("Wrong paper first", [row["top1_score"] for row in rows if row["rank"] > 1]),
            ("Out of corpus", out_of_corpus[label]),
        ]
        for y, (_, scores) in enumerate(groups):
            ax.scatter(scores, [y] * len(scores), s=60, color=color, alpha=0.6, edgecolor="white")
        ax.set_yticks(range(3), [f"{name} (n={len(scores)})" for name, scores in groups])
        ax.set_ylim(2.5, -0.5)
        ax.grid(axis="x")
        ax.set_xlabel(f"score of the first paper, {label}")
    title(axes[0, 0], "Can a threshold say \"I don't know\"?", "one dot per query")
    fig.tight_layout()
    save(fig, "top_score")


def plot_all(results, random_probabilities, out_of_corpus):
    plot_mrr(results, random_probabilities)
    plot_hit_at_k(results, random_probabilities)
    plot_difficulty(results)
    plot_ranks(results)
    plot_scores(results, out_of_corpus)
    print("\ncharts saved in", RESULTS_DIR)


# the columns of grid follow BASE: dense, bm25, keywords, citations
def plot_weights(grid, mrr):
    fig, ax = plt.subplots(figsize=(8, 6))
    cells = [(bm25, keywords, value) for (dense, bm25, keywords, citations), value in zip(grid, mrr) if citations == 0]
    norm = plt.Normalize(min(cell[2] for cell in cells), max(cell[2] for cell in cells))
    cmap = LinearSegmentedColormap.from_list("blues", RANK_COLORS)
    for bm25, keywords, value in cells:
        ax.add_patch(plt.Rectangle((bm25 - 0.05, keywords - 0.05), 0.1, 0.1, color=cmap(norm(value)), ec="white", lw=2))
        ax.text(bm25, keywords, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="white" if norm(value) > 0.45 else INK)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.set_xticks([i / 10 for i in range(11)])
    ax.set_yticks([i / 10 for i in range(11)])
    ax.spines[:].set_visible(False)
    ax.set_xlabel("weight of BM25 on the full text")
    ax.set_ylabel("weight of BM25 on abstract + keywords")
    title(ax, "MRR for every mix of weights", "the rest goes to BGE on the full text, no citations; bottom left = BGE alone")
    save(fig, "hybrid_weights")


def plot_citation_weight(weights, curves, groups):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    panels = [
        (axes[0], curves, "Random or realistic citations", "MRR on all the queries"),
        (axes[1], groups, "Who gains from popularity?", "MRR with the realistic citations, by group of queries"),
    ]
    for ax, lines, text, subtitle in panels:
        for color, marker, (label, values) in zip(COLORS, "os^D", lines.items()):
            ax.plot(weights, values, color=color, linewidth=2, marker=marker, markersize=6, markeredgecolor="white", label=label)
        ax.set_ylim(0, 1.05)
        ax.set_xticks([i / 10 for i in range(11)])
        ax.set_xlabel("weight of the citations")
        ax.grid(axis="y")
        ax.legend(loc="lower left")
        title(ax, text, subtitle)
    fig.tight_layout()
    save(fig, "citation_weight")


def plot_correlations(labels, scores, success):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), sharey=True)
    cmap = LinearSegmentedColormap.from_list("diverging", [COLORS[1], "#f2f2f2", COLORS[0]])
    panels = [
        (axes[0], scores, "Do they rank the papers alike?", "Spearman correlation of the scores, mean of the queries where both find a match"),
        (axes[1], success, "Do they succeed on the same queries?", "correlation of 1 / rank over the queries"),
    ]
    for ax, matrix, text, subtitle in panels:
        size = len(matrix)
        ax.pcolormesh(matrix, cmap=cmap, vmin=-1, vmax=1, edgecolors="white", linewidth=2)
        for y in range(size):
            for x in range(size):
                ax.text(x + 0.5, y + 0.5, f"{matrix[y][x]:.2f}", ha="center", va="center", fontsize=10,
                        color="white" if abs(matrix[y][x]) > 0.75 else INK)
        ax.set_xticks([x + 0.5 for x in range(size)], labels, rotation=35, ha="right")
        ax.set_yticks([y + 0.5 for y in range(size)], labels)
        ax.spines[:].set_visible(False)
        title(ax, text, subtitle)
    axes[0].invert_yaxis()
    fig.tight_layout()
    save(fig, "correlations")


def plot_threshold(thresholds, points, chosen):
    fig, (left, right) = plt.subplots(1, 2, figsize=(13, 4.2))
    lines = [("expected paper found", 3, "o"), ("recall", 1, "s"), ("precision", 0, "^")]
    for color, (label, column, marker) in zip(COLORS, lines):
        left.plot(thresholds, [point[column] for point in points], color=color, linewidth=2, marker=marker,
                  markersize=7, markeredgecolor="white", label=label)
    left.legend(loc="lower left")
    title(left, "What a threshold keeps and loses", "mean of the queries, papers taken among the 3 first")
    right.plot(thresholds, [point[2] for point in points], color=COLORS[0], linewidth=2, marker="o",
               markersize=7, markeredgecolor="white")
    title(right, "Papers given to the user", "mean number per query, 3 without a threshold")
    for ax, top in ((left, 1.05), (right, 3.2)):
        ax.axvline(chosen, color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)))
        ax.text(chosen + 0.005, 0.04 * top, f"chosen: {chosen}", color=MUTED, fontsize=10)
        ax.set_ylim(0, top)
        ax.set_xlabel("threshold, share of the score of the first paper")
        ax.grid(axis="y")
    fig.tight_layout()
    save(fig, "threshold")


def plot_rerank(shares, curves):
    names = {"abstract": "reads the abstract", "best": "best of 3 texts", "mean": "mean of 3 texts"}
    fig, ax = plt.subplots(figsize=(8, 4.2))
    lines = [(names[merge], values) for (merge, depth), values in curves.items() if depth == 10]
    for color, marker, (label, values) in zip(COLORS, "os^", lines):
        ax.plot(shares, values, color=color, linewidth=2, marker=marker, markersize=7, markeredgecolor="white", label=label)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("weight of the reranker, 0 = hybrid search alone, 1 = reranker alone")
    ax.grid(axis="y")
    ax.legend(loc="lower left")
    title(ax, "Does the reranker help?", "MRR on the tuning queries (optimistic), it reads the 10 first papers of the hybrid search")
    fig.tight_layout()
    save(fig, "rerank")


VARIANT_LABELS = {
    "v12_pagerank_replaces": "PageRank instead of the citations",
    "v12_date_added": "publication date added",
    "v12_bm25_bigrams_replaces": "BM25 with pairs of words",
    "v12_bm25_title_replaces": "BM25, title counts 3 times",
    "v12_bm25_feedback_replaces": "BM25, words of the first results added",
    "v12_bm25_hyde_replaces": "BM25, HyDE passage added",
    "v12_bm25_tuned_replaces": "BM25, settings tuned",
    "v12_dense_hyde": "HyDE",
    "v12_dense_hyde_mean": "HyDE + question",
    "v12_dense_feedback": "question moved to the first results",
    "v12_dense_120": "chunks of 120 words",
    "v12_dense_120_top3": "chunks of 120 words, 3 best",
    "v12_dense_350": "chunks of 350 words",
    "v12_dense_350_top3": "chunks of 350 words, 3 best",
    "v13_dense_mpnet": "mpnet",
    "v13_dense_mpnet_top3": "mpnet, 3 best chunks",
    "v13_dense_qwen": "Qwen3",
    "v13_dense_qwen_top3": "Qwen3, 3 best chunks",
}


def variant_label(run):
    if run in VARIANT_LABELS:
        return VARIANT_LABELS[run]
    name, _, use = run.rpartition("_")
    return VARIANT_LABELS[name] + (" (added)" if use == "added" else " (instead of BGE)")


def plot_variants(summary, name="variants", heading="Other methods in the hybrid search"):
    base, *variants = summary
    rows = sorted(variants, key=lambda row: row["change"])
    fig, ax = plt.subplots(figsize=(10, 2 + 0.3 * len(rows)))
    left, right = min(row["low"] for row in rows) - 0.005, max(row["high"] for row in rows) + 0.015
    for y, row in enumerate(rows):
        ax.plot([row["low"], row["high"]], [y, y], color=AXIS, linewidth=3, zorder=2)
        ax.plot(row["change"], y, marker="o", color=COLORS[0], markersize=8, markeredgecolor="white", zorder=3)
        ax.text(right, y, f"{row['validation_mrr']:.3f}", va="center", ha="right", fontsize=10)
    ax.axvline(0, color=INK, linewidth=1, zorder=1)
    ax.set_yticks(range(len(rows)), [variant_label(row["run"]) for row in rows])
    ax.set_xlim(left, right)
    ax.set_xlabel("change of the validation MRR, with its 95% interval")
    title(ax, heading, f"57 tuning questions, validation MRR on the right, {base['validation_mrr']:.3f} for the current system")
    fig.tight_layout()
    save(fig, name)
