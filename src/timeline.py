# chart of the project step by step, from runs.csv and tuning.csv
# run from root: python src/timeline.py

import csv

import matplotlib.pyplot as plt

from plots import AXIS, COLORS, INK, MUTED, save, title

STEPS = [
    ("v1_baseline", "1. Abstract, 20 papers"),
    ("v2_abstract", "2. Abstract, 212 papers"),
    ("v3_chunks", "3. Full text in chunks"),
    ("v4_bm25_abstract", "4. BM25, abstract"),
    ("v5_bm25_keywords", "4. BM25, abstract + keywords"),
    ("v6_bm25_chunks", "4. BM25, full text"),
    ("v7_equal_weights", "5. Hybrid, equal weights"),
    ("v7_hybrid", "5. Hybrid, tuned weights"),
]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def mean(rows, column):
    return sum(float(row[column]) * int(row["validation_queries"]) for row in rows) / sum(
        int(row["validation_queries"]) for row in rows)


if __name__ == "__main__":
    runs = {row["run"]: float(row["mrr"]) for row in read("reports/runs.csv") if "v0" in row["test_set"]}
    tuning = [row for row in read("reports/details/tuning.csv") if row["run"] == "v7_hybrid"]
    split_means = {}
    for split in {row["split"] for row in tuning}:
        rows = [row for row in tuning if row["split"] == split]
        split_means[split] = mean(rows, "validation_mrr")
    runs["v7_hybrid"] = sum(split_means.values()) / len(split_means)
    train = sum(float(row["train_mrr"]) for row in tuning) / len(tuning)

    labels = [label for _, label in STEPS]
    values = [runs[run] for run, _ in STEPS]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(labels, values, height=0.45, color=[AXIS] + [COLORS[0]] * (len(STEPS) - 1))
    for y, value in enumerate(values):
        ax.text(value - 0.015, y, f"{value:.3f}", va="center", ha="right", color=INK if y == 0 else "white")
    last = len(STEPS) - 1
    ax.plot(train, last, marker="D", color=COLORS[1], markersize=8, markeredgecolor="white")
    ax.text(train + 0.02, last, f"{train:.3f} on the training questions", va="center", fontsize=10)
    ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.set_xlim(0, 1.3)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.invert_yaxis()
    title(ax, "MRR step by step", "same 27 questions; step 1 is easier, it searches 20 papers instead of 212")
    save(fig, "timeline")
