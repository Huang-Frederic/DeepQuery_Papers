# charts for the report, called by benchmark.py

import os
import random

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap

from evaluate import hit_at, mean_reciprocal_rank

FIGURES_DIR = "reports/figures"
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]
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


def save(fig, name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    fig.savefig(f"{FIGURES_DIR}/{name}.png", dpi=160, bbox_inches="tight", facecolor="white")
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

    fig, ax = plt.subplots(figsize=(12, 1.2 + 0.5 * len(results)))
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
    fig, axes = plt.subplots(len(results), 1, figsize=(7.5, 1 + 1.6 * len(results)), squeeze=False)
    for ax, color, (label, rows) in zip(axes[:, 0], COLORS, results.items()):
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
    print("\ncharts saved in", FIGURES_DIR)
