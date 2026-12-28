# chart of the project step by step, from runs.csv and the tuning files
# run from root: python src/timeline.py

import csv

import matplotlib.pyplot as plt

from plots import AXIS, COLORS, FIGURES_DIR, INK, RESULTS_DIR, save, title

OLD_STEPS = [
    ("v1_baseline", "1. Abstract, 20 papers"),
    ("v2_abstract", "2. Abstract, 212 papers"),
    ("v3_chunks", "3. Full text in chunks"),
    ("v4_bm25_abstract", "4. BM25, abstract"),
    ("v5_bm25_keywords", "4. BM25, abstract + keywords"),
    ("v6_bm25_chunks", "4. BM25, full text"),
    ("v7_hybrid", "5. Hybrid, tuned weights"),
]
NEW_STEPS = OLD_STEPS[1:] + [
    ("v9_realistic_citations", "8. Realistic citations"),
    ("v10_limits", "9. Limits on the weights"),
    ("v10_plus_lsa", "9. LSA added"),
    ("v11_rerank_only_mean_10", "10. Reranker alone"),
    ("v11_rerank_mean_10", "10. Reranker mixed in"),
    ("v12_dense_hyde", "12. HyDE alone"),
    ("v12_dense_hyde_replaces", "12. HyDE instead of BGE"),
    ("v13_dense_qwen_top3", "13. Qwen3 alone, 3 best chunks"),
    ("v13_dense_qwen_top3_replaces", "13. Qwen3 instead of BGE"),
]
V2_STEPS = [
    ("v3_chunks", "16. BGE alone"),
    ("v10_dense_top3", "16. BGE alone, 3 best chunks"),
    ("v6_bm25_chunks", "16. BM25 alone"),
    ("v16_same_weights", "16. Hybrid, weights of step 9"),
    ("v10_plus_lsa", "16. Same methods, tuned again"),
    ("v10_top3_instead", "16. BGE 3 best chunks, no LSA"),
    ("v13_dense_qwen_top3", "17. Qwen3 alone, 3 best chunks"),
    ("v13_dense_qwen_top3_replaces", "17. Qwen3 instead of BGE"),
]
FINAL_STEPS = [
    ("final_bm25", "18. BM25 alone"),
    ("final_dense", "18. BGE alone"),
    ("final_dense_top3", "18. BGE alone, 3 best chunks"),
    ("final_hybrid_212", "18. Hybrid, weights of step 9"),
    ("final_hybrid", "18. Final system"),
]
V1_FILES = [f"reports/details/test_set_v1/{name}.csv" for name in ("tuning", "rerank", "variants", "embedders")]
V2_FILES = [f"reports/details/test_set_v2/{name}.csv" for name in ("tuning", "embedders")]


def read(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def tuned_scores(tuning, run):
    rows = [row for row in tuning if row["run"] == run]
    queries = sum(int(row["validation_queries"]) for row in rows)
    validation = sum(float(row["validation_mrr"]) * int(row["validation_queries"]) for row in rows) / queries
    training = sum(float(row["train_mrr"]) for row in rows) / len(rows)
    return validation, training


def plot_steps(ax, steps, test_set, tuning_files):
    runs = {row["run"]: float(row["mrr"]) for row in read("reports/runs.csv") if test_set in row["test_set"]}
    tuning = [row for path in tuning_files for row in read(path)]
    tuned = {row["run"] for row in tuning}
    ax.set_yticks(range(len(steps)), [label for _, label in steps])
    for y, (run, _) in enumerate(steps):
        value = runs[run]
        if run in tuned:
            value, training = tuned_scores(tuning, run)
            ax.plot(training, y, marker="D", color=COLORS[1], markersize=8, markeredgecolor="white", zorder=3)
            ax.text(training + 0.025, y, f"{training:.3f} in training", va="center", fontsize=10)
        ax.barh(y, value, height=0.45, color=AXIS if run == "v1_baseline" else COLORS[0])
        ax.text(value - 0.015, y, f"{value:.3f}", va="center", ha="right",
                color=INK if run == "v1_baseline" else "white")
    ax.set_xlim(0, 1.35)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1])
    ax.invert_yaxis()


# the same systems on the questions used to tune them and on the ones kept aside
def plot_final():
    runs = {row["run"]: float(row["mrr"]) for row in read("reports/runs.csv") if "v2" in row["test_set"]}
    before = dict(zip([run for run, _ in FINAL_STEPS], ["v6_bm25_chunks", "v3_chunks", "v10_dense_top3", "v16_same_weights"]))
    expected = {run: runs[name] for run, name in before.items()}
    expected["final_hybrid"] = tuned_scores(read(V2_FILES[0]), "v10_top3_instead")[0]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for y, (run, _) in enumerate(FINAL_STEPS):
        ax.plot([expected[run], runs[run]], [y, y], color=AXIS, linewidth=3, zorder=1)
        ax.plot(expected[run], y, marker="o", color=AXIS, markersize=11, markeredgecolor="white", label="57 tuning questions" if y == 0 else None)
        ax.plot(runs[run], y, marker="o", color=COLORS[0], markersize=11, markeredgecolor="white", label="30 final questions" if y == 0 else None)
        ax.text(1, y, f"{expected[run]:.3f} then {runs[run]:.3f}", va="center", ha="right")
    ax.set_yticks(range(len(FINAL_STEPS)), [label.split(". ", 1)[1] for _, label in FINAL_STEPS])
    ax.set_xlim(0.6, 1)
    ax.set_xticks([0.6, 0.7, 0.8, 0.9])
    ax.set_ylim(-0.6, len(FINAL_STEPS) - 0.4)
    ax.invert_yaxis()
    ax.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(0.45, -0.12))
    title(ax, "The final system keeps its score on new questions", "MRR, 1028 papers; the final questions were measured once, at the end")
    save(fig, "final", RESULTS_DIR)


if __name__ == "__main__":
    fig, ((left, middle), (right, last)) = plt.subplots(2, 2, figsize=(17, 11))
    plot_steps(left, OLD_STEPS, "v0", ["reports/details/tuning.csv"])
    title(left, "First test set, 27 questions", "MRR; step 1 is easier, it searches 20 papers instead of 212")
    plot_steps(middle, NEW_STEPS, "v1", V1_FILES)
    title(middle, "New test set, 57 tuning questions", "MRR, 212 papers; the same methods measured again, then the new steps")
    plot_steps(right, V2_STEPS, "v2", V2_FILES)
    title(right, "Same 57 questions, 1028 papers", "MRR; five times more papers to choose from")
    plot_steps(last, FINAL_STEPS, "v2", V2_FILES)
    title(last, "30 final questions, 1028 papers", "MRR; never used before, measured once")
    fig.tight_layout()
    save(fig, "timeline", FIGURES_DIR)
    plot_final()
