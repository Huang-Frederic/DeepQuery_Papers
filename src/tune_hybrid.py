# weights of the hybrid search, chosen with a 5-fold cross-validation
# run from root: python src/tune_hybrid.py

import csv
import json
import random
from itertools import combinations

import numpy as np

from evaluate import DETAILS_DIR, load_queries, mean_reciprocal_rank, rank_queries, save_run
from hybrid import BASE, FACTORS, WEIGHTS_FILE, combine, factor_scores, fuse_ranks, load_factors, load_weights
from plots import plot_citation_weight, plot_weights
from retrieval.index import MODEL_NAME, load_model, load_papers

FOLDS = 5
STEP = 0.1
REPEATS = 20
OLD_WEIGHTS_FILE = "eval/hybrid_weights_212.json"  # tuned on the corpus of 212 papers
SHUFFLES = 100
FINAL = "v10_top3_instead"
FINAL_NAMES = ["dense_top3"] + BASE[1:]
LIMITS = {"dense": (0.1, 1), "bm25": (0.1, 1), "keywords": (0.1, 1), "citations": (0.1, 0.2)}
TUNING_FILE = DETAILS_DIR + "/tuning.csv"
GROUPS = {"test_set_v0": "Old queries", "random_paper": "New, random papers", "famous_paper": "New, famous papers"}


# every way to share 10 steps of 0.1 between the factors
def weight_grid(names, limits={}, columns=FACTORS):
    steps = round(1 / STEP)
    grid = []
    for bars in combinations(range(steps + len(names) - 1), len(names) - 1):
        edges = [-1, *bars, steps + len(names) - 1]
        weights = {name: (edges[i + 1] - edges[i] - 1) / steps for i, name in enumerate(names)}
        if all(low <= weights[name] <= high for name, (low, high) in limits.items() if name in names):
            grid.append([weights.get(name, 0) for name in columns])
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


def rank_table(queries, scores, grid, paper_ids):
    return {q["id"]: reciprocal_ranks(q, scores, grid, paper_ids) for q in queries}


def best_weights(queries, table, grid):
    mrr = np.mean([table[q["id"]] for q in queries], axis=0)
    return grid[mrr >= mrr.max() - 1e-9].mean(axis=0)


def rank_with(queries, scores, weights, paper_ids):
    ids = {q["query"]: q["id"] for q in queries}
    return rank_queries(queries, lambda query: combine(scores[ids[query]], weights, paper_ids))


def cross_validate(queries, scores, table, grid, paper_ids, seed=0):
    rows, fold_weights = [], []
    for test in make_folds(queries, seed):
        train = [q for q in queries if q not in test]
        weights = best_weights(train, table, grid)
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


def citation_curve(queries, scores, weights, steps, paper_ids):
    column = FACTORS.index("citations")
    others = np.array(weights)
    others[column] = 0
    mixes = np.outer(1 - steps, others / others.sum())
    mixes[:, column] = steps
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

    print("\nv16_same_weights")
    rows = rank_with(queries, realistic_scores, load_weights(OLD_WEIGHTS_FILE), paper_ids)
    save_run("v16_same_weights", rows, MODEL_NAME + " + BM25", "", len(paper_ids), "weights tuned on 212 papers")

    experiments = {
        "v7_hybrid": (random_scores, BASE, {}),
        "v9_realistic_citations": (realistic_scores, BASE, {}),
    }
    for removed in BASE:
        experiments["v9_without_" + removed] = (realistic_scores, [name for name in BASE if name != removed], {})
    experiments["v10_limits"] = (realistic_scores, BASE, LIMITS)
    experiments["v10_top3_instead"] = (realistic_scores, FINAL_NAMES, LIMITS)
    for added in ("dense_top3", "tfidf", "lsa"):
        experiments["v10_plus_" + added] = (realistic_scores, BASE + [added], LIMITS)
    experiments["v10_all"] = (realistic_scores, FACTORS, LIMITS)

    tuning = []
    for run_name, (scores, names, limits) in experiments.items():
        print("\n" + run_name)
        grid = weight_grid(names, limits)
        table = rank_table(queries, scores, grid, paper_ids)
        rows, _ = cross_validate(queries, scores, table, grid, paper_ids)
        save_run(run_name, rows, MODEL_NAME + " + BM25", "", len(paper_ids), "5-fold cross-validation")
        repeats, train = [], []
        for seed in range(REPEATS):
            rows, fold_weights = cross_validate(queries, scores, table, grid, paper_ids, seed)
            lines = tuning_rows(run_name, seed, queries, scores, rows, fold_weights, paper_ids)
            repeats.append(mean_reciprocal_rank(rows))
            train += [line["train_mrr"] for line in lines]
            tuning += lines
        print(f"{REPEATS} random splits: mean MRR={np.mean(repeats):.3f}, {min(repeats):.3f} to {max(repeats):.3f}")
        print(f"on the training queries: mean MRR={np.mean(train):.3f}")
        print("tuned on all the queries:", show(best_weights(queries, table, grid)))
    save_tuning(tuning)

    scores = realistic_scores
    ids = {q["query"]: q["id"] for q in queries}
    for run_name, names in {"v9_equal_weights": BASE, "v10_equal_weights": FACTORS}.items():
        print("\n" + run_name)
        weights = [1 / len(names) if name in names else 0 for name in FACTORS]
        save_run(run_name, rank_with(queries, scores, weights, paper_ids), MODEL_NAME + " + BM25", "", len(paper_ids), "no tuning")
    for run_name, names in {"v10_rrf": BASE, "v10_rrf_all": FACTORS}.items():
        print("\n" + run_name)
        rows = rank_queries(queries, lambda query: fuse_ranks(scores[ids[query]], names, paper_ids))
        save_run(run_name, rows, MODEL_NAME + " + BM25", "", len(paper_ids), "fusion of the ranks, no tuning")

    _, names, limits = experiments[FINAL]
    grid = weight_grid(names, limits)
    final = best_weights(queries, rank_table(queries, scores, grid, paper_ids), grid)
    final_mrr = mean_reciprocal_rank(rank_with(queries, scores, final, paper_ids))
    print("\nfinal weights,", FINAL, "tuned on all the queries:", show(final))
    print(f"MRR on the same queries (optimistic): {final_mrr:.3f}")
    with open(WEIGHTS_FILE, "w") as f:
        json.dump({name: round(float(w), 3) for name, w in zip(FACTORS, final)}, f, indent=2)
        f.write("\n")

    grid = weight_grid(BASE)
    validated = []
    for seed in range(SHUFFLES):
        shuffled = shuffle_citations(scores, seed)
        table = rank_table(queries, shuffled, grid, paper_ids)
        validated.append(mean_reciprocal_rank(cross_validate(queries, shuffled, table, grid, paper_ids)[0]))
    print(f"\n{SHUFFLES} random citations, cross-validated: "
          f"mean MRR={np.mean(validated):.3f}, {min(validated):.3f} to {max(validated):.3f}")

    table = rank_table(queries, scores, grid, paper_ids)
    plot_weights(grid[:, :len(BASE)], np.mean(list(table.values()), axis=0))

    steps = np.linspace(0, 1, 21)
    plot_citation_weight(steps, {
        "Realistic": citation_curve(queries, realistic_scores, final, steps, paper_ids),
        "Random": citation_curve(queries, random_scores, final, steps, paper_ids),
    }, {
        label: citation_curve([q for q in queries if q["origin"] == origin], realistic_scores, final, steps, paper_ids)
        for origin, label in GROUPS.items()
    })
