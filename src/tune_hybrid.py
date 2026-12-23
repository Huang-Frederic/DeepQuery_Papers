# weights of the hybrid search, chosen with a 5-fold cross-validation
# run from root: python src/tune_hybrid.py

import csv
import json
import random
from itertools import product

import numpy as np

from evaluate import DETAILS_DIR, load_queries, mean_reciprocal_rank, rank_queries, save_run
from hybrid import FACTORS, WEIGHTS_FILE, combine, factor_scores, load_factors
from plots import plot_citation_weight, plot_weights
from retrieval.index import MODEL_NAME, load_model, load_papers

FOLDS = 5
STEP = 0.1
REPEATS = 20
SHUFFLES = 100
TUNING_FILE = DETAILS_DIR + "/tuning.csv"
GROUPS = {"test_set_v0": "Old queries", "random_paper": "New, random papers", "famous_paper": "New, famous papers"}


def weight_grid(names):
    steps = round(1 / STEP)
    grid = []
    for parts in product(range(steps + 1), repeat=len(FACTORS)):
        unused = [part for part, name in zip(parts, FACTORS) if name not in names]
        if sum(parts) == steps and not any(unused):
            grid.append([part / steps for part in parts])
    return np.array(grid)


def make_folds(queries, seed):
    rng = random.Random(seed)
    shuffled = rng.sample(queries, len(queries))
    shuffled.sort(key=lambda q: q["difficulty"])
    return [shuffled[i::FOLDS] for i in range(FOLDS)]


def reciprocal_ranks(q, scores, grid, paper_ids):
    totals = scores[q["id"]] @ grid.T
    ranks = [(totals >= totals[paper_ids.index(i)]).sum(axis=0) for i in q["expected_ids"]]
    return 1 / np.min(ranks, axis=0)


def best_weights(queries, scores, grid, paper_ids):
    mrr = np.mean([reciprocal_ranks(q, scores, grid, paper_ids) for q in queries], axis=0)
    return grid[mrr >= mrr.max() - 1e-9].mean(axis=0)


def rank_with(queries, scores, weights, paper_ids):
    ids = {q["query"]: q["id"] for q in queries}
    return rank_queries(queries, lambda query: combine(scores[ids[query]], weights, paper_ids))


def cross_validate(queries, scores, names, paper_ids, seed=0):
    grid = weight_grid(names)
    rows, fold_weights = [], []
    for test in make_folds(queries, seed):
        train = [q for q in queries if q not in test]
        weights = best_weights(train, scores, grid, paper_ids)
        fold_weights.append(weights)
        rows += rank_with(test, scores, weights, paper_ids)
    return sorted(rows, key=lambda row: row["id"]), fold_weights


def tuning_rows(run_name, seed, queries, scores, rows, fold_weights, paper_ids):
    validated = {row["id"]: row for row in rows}
    lines = []
    for fold, (test, weights) in enumerate(zip(make_folds(queries, seed), fold_weights)):
        train = [q for q in queries if q not in test]
        line = {"run": run_name, "split": seed, "fold": fold, "train_queries": len(train), "validation_queries": len(test)}
        line["train_mrr"] = round(mean_reciprocal_rank(rank_with(train, scores, weights, paper_ids)), 5)
        line["validation_mrr"] = round(mean_reciprocal_rank([validated[q["id"]] for q in test]), 5)
        line.update({name: round(float(weight), 3) for name, weight in zip(FACTORS, weights)})
        lines.append(line)
    return lines


def save_tuning(lines):
    with open(TUNING_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)


def shuffle_citations(scores, seed):
    column = FACTORS.index("citations")
    order = np.random.default_rng(seed).permutation(len(next(iter(scores.values()))))
    shuffled = {}
    for query_id, matrix in scores.items():
        shuffled[query_id] = matrix.copy()
        shuffled[query_id][:, column] = matrix[order, column]
    return shuffled


def citation_curve(queries, scores, others, steps, paper_ids):
    mixes = np.array([[*(np.array(others) * (1 - step)), step] for step in steps])
    return np.mean([reciprocal_ranks(q, scores, mixes, paper_ids) for q in queries], axis=0)


def show(weights):
    return "  ".join(f"{name}={weight:.2f}" for name, weight in zip(FACTORS, weights))


if __name__ == "__main__":
    paper_ids = [paper["arxiv_id"] for paper in load_papers()]
    queries = [q for q in load_queries() if q["expected_ids"]]
    model = load_model()
    all_scores = {}
    for field in ("references", "realistic_references"):
        factors = load_factors(model, field)
        all_scores[field] = {q["id"]: factor_scores(q["query"], factors, paper_ids) for q in queries}
    random_scores, realistic_scores = all_scores.values()

    experiments = {"v7_hybrid": (random_scores, FACTORS), "v9_realistic_citations": (realistic_scores, FACTORS)}
    for removed in FACTORS:
        experiments["v9_without_" + removed] = (realistic_scores, [name for name in FACTORS if name != removed])
    tuning = []
    for run_name, (scores, names) in experiments.items():
        print("\n" + run_name)
        rows, fold_weights = cross_validate(queries, scores, names, paper_ids)
        save_run(run_name, rows, MODEL_NAME + " + BM25", "", len(paper_ids), "5-fold cross-validation")
        for weights in fold_weights:
            print("fold weights:", show(weights))
        repeats, train = [], []
        for seed in range(REPEATS):
            rows, fold_weights = cross_validate(queries, scores, names, paper_ids, seed)
            lines = tuning_rows(run_name, seed, queries, scores, rows, fold_weights, paper_ids)
            repeats.append(mean_reciprocal_rank(rows))
            train += [line["train_mrr"] for line in lines]
            tuning += lines
        print(f"{REPEATS} random splits: mean MRR={np.mean(repeats):.3f}, {min(repeats):.3f} to {max(repeats):.3f}")
        print(f"on the training queries: mean MRR={np.mean(train):.3f}")
    save_tuning(tuning)

    scores = realistic_scores
    print("\nv9_equal_weights")
    rows = rank_with(queries, scores, [1 / len(FACTORS)] * len(FACTORS), paper_ids)
    save_run("v9_equal_weights", rows, MODEL_NAME + " + BM25", "", len(paper_ids), "no tuning")

    grid = weight_grid(FACTORS)
    final = best_weights(queries, scores, grid, paper_ids)
    final_mrr = mean_reciprocal_rank(rank_with(queries, scores, final, paper_ids))
    print("\nfinal weights, tuned on all the queries:", show(final))
    print(f"MRR on the same queries (optimistic): {final_mrr:.3f}")
    with open(WEIGHTS_FILE, "w") as f:
        json.dump({name: round(float(w), 3) for name, w in zip(FACTORS, final)}, f, indent=2)
        f.write("\n")

    tuned, validated = [], []
    for seed in range(SHUFFLES):
        shuffled = shuffle_citations(scores, seed)
        weights = best_weights(queries, shuffled, grid, paper_ids)
        tuned.append(mean_reciprocal_rank(rank_with(queries, shuffled, weights, paper_ids)))
        validated.append(mean_reciprocal_rank(cross_validate(queries, shuffled, FACTORS, paper_ids)[0]))
    print(f"\n{SHUFFLES} random citations, tuned on all the queries: "
          f"mean MRR={np.mean(tuned):.3f}, {min(tuned):.3f} to {max(tuned):.3f}")
    print(f"same, cross-validated: mean MRR={np.mean(validated):.3f}, {min(validated):.3f} to {max(validated):.3f}")

    grid_mrr = np.mean([reciprocal_ranks(q, scores, grid, paper_ids) for q in queries], axis=0)
    plot_weights(grid, grid_mrr)

    others = final[:3] / final[:3].sum()
    steps = np.linspace(0, 1, 21)
    plot_citation_weight(steps, {
        "Realistic": citation_curve(queries, realistic_scores, others, steps, paper_ids),
        "Random": citation_curve(queries, random_scores, others, steps, paper_ids),
    }, {
        label: citation_curve([q for q in queries if q["origin"] == origin], realistic_scores, others, steps, paper_ids)
        for origin, label in GROUPS.items()
    })
