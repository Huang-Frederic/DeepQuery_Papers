# are the other methods of the course better? each one alone, then in the hybrid search
# same folds as tune_hybrid.py, compared with the hybrid search kept so far, made on the corpus of 212 papers
# run from root, after make_hyde.py and chunks.py 120 25 and chunks.py 350 50: python src/tune_variants.py

import csv

import numpy as np

from evaluate import DETAILS_DIR, load_queries, mean_reciprocal_rank, rank_queries, save_run
from hybrid import FACTORS, factor_scores, load_factors, scale
from plots import plot_variants
from retrieval.index import MODEL_NAME, load_model, load_papers
from tune_hybrid import FINAL, FINAL_NAMES, LIMITS, REPEATS, best_weights, cross_validate, make_folds, rank_table, weight_grid
from variants import BM25_SETTINGS, SIZES, load_variants

VARIANTS_FILE = DETAILS_DIR + "/variants.csv"
DRAWS = 10000


def swap(old, new):
    return [new if name == old else name for name in FINAL_NAMES]


# an experiment is a list of mixes, the best mix and its weights are chosen on the training queries
def list_experiments():
    dense = ["dense_hyde", "dense_hyde_mean", "dense_feedback"]
    dense += [f"dense_{size}{top}" for size in SIZES for top in ("", "_top3")]
    experiments = {FINAL: [FINAL_NAMES]}
    experiments["v12_pagerank_replaces"] = [swap("citations", "pagerank")]
    experiments["v12_date_added"] = [FINAL_NAMES + ["date"]]
    for name in ("bm25_bigrams", "bm25_title", "bm25_feedback", "bm25_hyde"):
        experiments[f"v12_{name}_replaces"] = [swap("bm25", name)]
    experiments["v12_bm25_tuned_replaces"] = [swap("bm25", f"bm25_{k1}_{b}") for k1, b in BM25_SETTINGS] + [FINAL_NAMES]
    for name in dense:
        experiments[f"v12_{name}_replaces"] = [swap(FINAL_NAMES[0], name)]
        experiments[f"v12_{name}_added"] = [FINAL_NAMES + [name]]
    return experiments


# the variants have the same limits as the method that they replace
def limits_of(names):
    limits = dict(LIMITS)
    for name in names:
        if name == "pagerank":
            limits[name] = LIMITS["citations"]
        elif name not in LIMITS and name.startswith("bm25"):
            limits[name] = LIMITS["bm25"]
    main = next(name for name in names if name.startswith("dense"))
    return limits | {main: LIMITS["dense"]}


# measures every method alone, then every mix in cross-validation, compared with the hybrid search kept so far
def measure(queries, papers, factors, variants, experiments, version, summary_file, model_names={}):
    paper_ids = [paper["arxiv_id"] for paper in papers]
    columns = FACTORS + list(variants)
    scores = {}
    for q in queries:
        extra = []
        for search in variants.values():
            found = dict(search(q))
            extra.append(scale(np.array([found[paper_id] for paper_id in paper_ids], dtype=float)))
        scores[q["id"]] = np.column_stack([factor_scores(q["query"], factors, paper_ids), *extra])

    by_query = {q["query"]: q["id"] for q in queries}
    alone = {}
    for name in ["dense", "bm25", "citations", *variants]:
        column = columns.index(name)
        rows = rank_queries(queries, lambda query: sorted(
            zip(paper_ids, scores[by_query[query]][:, column].tolist()), key=lambda item: item[1], reverse=True))
        alone[name] = mean_reciprocal_rank(rows)
        if name in variants:
            print(f"\n{version}_{name}")
            method = model_names.get(name) or (MODEL_NAME if name.startswith("dense") else name.split("_")[0])
            save_run(f"{version}_{name}", rows, method, "", len(paper_ids))

    summary, base = [], None
    draws = np.random.default_rng(0).integers(0, len(queries), (DRAWS, len(queries)))
    for run_name, mixes in experiments.items():
        print("\n" + run_name)
        grid = np.concatenate([weight_grid(names, limits_of(names), columns) for names in mixes])
        table = rank_table(queries, scores, grid, paper_ids)
        ranks, train = [], []
        for seed in range(REPEATS):
            rows, fold_weights = cross_validate(queries, scores, table, grid, paper_ids, seed)
            if seed == 0 and run_name != FINAL:
                save_run(run_name, rows, "hybrid", "", len(paper_ids), "5-fold cross-validation")
            ranks.append([1 / row["rank"] for row in rows])
            for test, weights in zip(make_folds(queries, seed), fold_weights):
                kept = rank_table([q for q in queries if q not in test], scores, weights[None, :], paper_ids)
                train.append(np.mean(list(kept.values())))
        ranks = np.array(ranks)
        base = ranks.mean(axis=0) if base is None else base
        change = ranks.mean(axis=0) - base
        low, high = np.quantile(change[draws].mean(axis=1), [0.025, 0.975])
        weights = best_weights(queries, table, grid)
        shown = " ".join(f"{name}={weight:.2f}" for name, weight in zip(columns, weights) if weight > 0.005)
        summary.append({
            "run": run_name, "validation_queries": len(queries), "train_mrr": round(float(np.mean(train)), 3), "validation_mrr": round(float(ranks.mean()), 3),
            "lowest_split": round(float(ranks.mean(axis=1).min()), 3), "highest_split": round(float(ranks.mean(axis=1).max()), 3),
            "change": round(float(change.mean()), 3), "low": round(float(low), 3), "high": round(float(high), 3), "weights": shown,
        })
        print(summary[-1])

    print("\nalone:", {name: round(value, 3) for name, value in alone.items()})
    with open(summary_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(summary)
    return summary


def load_tuning_queries():
    return sorted((q for q in load_queries() if q["expected_ids"]), key=lambda q: q["id"])


if __name__ == "__main__":
    papers, model = load_papers(), load_model()
    variants = load_variants(papers, model)
    summary = measure(load_tuning_queries(), papers, load_factors(model), variants, list_experiments(), "v12", VARIANTS_FILE)
    plot_variants(summary)
