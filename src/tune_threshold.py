# threshold of the hybrid search: a paper is kept if its score is close enough to the score of the first one
# run from root, after tune_hybrid.py: python src/tune_threshold.py

import csv

import numpy as np

from evaluate import DETAILS_DIR, load_queries
from hybrid import TOP_K, combine, factor_scores, keep_best, load_factors, load_weights
from plots import plot_threshold
from retrieval.index import load_model, load_papers
from tune_hybrid import FINAL_NAMES, LIMITS, REPEATS, best_weights, make_folds, rank_table, weight_grid

THRESHOLD_FILE = DETAILS_DIR + "/threshold.csv"
THRESHOLDS = [round(0.5 + 0.05 * i, 2) for i in range(11)]
RECALL_KEPT = 0.99


def measure(q, scores, weights, paper_ids, threshold):
    kept = {paper_id for paper_id, _ in keep_best(combine(scores[q["id"]], weights, paper_ids), threshold)}
    found = len(kept & set(q["expected_ids"]))
    return found / len(kept), found / min(TOP_K, len(q["expected_ids"])), len(kept), found > 0


def curve(queries, scores, weights, paper_ids):
    return [np.mean([measure(q, scores, weights, paper_ids, threshold) for q in queries], axis=0)
            for threshold in THRESHOLDS]


# the highest threshold that keeps 99% of the recall of the 3 first papers
def choose(points):
    recalls = [point[1] for point in points]
    return max(t for t, recall in zip(THRESHOLDS, recalls) if recall >= RECALL_KEPT * recalls[0])


if __name__ == "__main__":
    paper_ids = [paper["arxiv_id"] for paper in load_papers()]
    everything = load_queries()
    queries = [q for q in everything if q["expected_ids"]]
    factors = load_factors(load_model())
    scores = {q["id"]: factor_scores(q["query"], factors, paper_ids) for q in everything}

    points = curve(queries, scores, load_weights(), paper_ids)
    print("threshold  precision  recall  papers kept  expected paper found")
    for threshold, point in zip(THRESHOLDS, points):
        print(f"{threshold:<9}  {point[0]:<9.3f}  {point[1]:<6.3f}  {point[2]:<11.2f}  {point[3]:.3f}")
    print("chosen on all the queries:", choose(points))
    outside = [q for q in everything if not q["expected_ids"]]
    kept = [len(keep_best(combine(scores[q["id"]], load_weights(), paper_ids), choose(points))) for q in outside]
    print(f"papers kept for the {len(outside)} out-of-corpus queries: {np.mean(kept):.2f}")

    grid = weight_grid(FINAL_NAMES, LIMITS)
    table = rank_table(queries, scores, grid, paper_ids)
    chosen, before, after = [], [], []
    for seed in range(REPEATS):
        for test in make_folds(queries, seed):
            train = [q for q in queries if q not in test]
            weights = best_weights(train, table, grid)
            threshold = choose(curve(train, scores, weights, paper_ids))
            chosen.append(threshold)
            before += [measure(q, scores, weights, paper_ids, 0) for q in test]
            after += [measure(q, scores, weights, paper_ids, threshold) for q in test]
    print("cross-validated, thresholds chosen:", {t: chosen.count(t) for t in sorted(set(chosen))})
    print("precision, recall, papers kept, found: top 3", np.mean(before, axis=0).round(3),
          "with threshold", np.mean(after, axis=0).round(3))

    with open(THRESHOLD_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["threshold", "precision", "recall", "papers_kept", "expected_found"])
        for threshold, point in zip(THRESHOLDS, points):
            writer.writerow([threshold, *(round(float(value), 3) for value in point)])
    plot_threshold(THRESHOLDS, points, choose(points))
