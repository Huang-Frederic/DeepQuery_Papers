# does a reranker improve the hybrid search? same folds as tune_hybrid.py
# run from root, about 1 minute 30: python src/tune_rerank.py

import csv

import numpy as np

from chunks import load_chunk_index
from evaluate import DETAILS_DIR, expected_ranks, load_queries, rank_queries, save_run
from hybrid import combine, factor_scores, load_factors, load_weights
from plots import plot_rerank
from rerank import RERANKER_NAME, load_reranker, mean, read_papers, rerank
from retrieval.index import load_model, load_papers
from tune_hybrid import FINAL_NAMES, LIMITS, REPEATS, best_weights, make_folds, rank_table, weight_grid

RERANK_FILE = DETAILS_DIR + "/rerank.csv"
SHARES = [round(0.1 * i, 1) for i in range(11)]
MERGES = {"abstract": lambda scores: scores[0], "best": max, "mean": mean}
SETUPS = [("mean", 5), ("abstract", 10), ("best", 10), ("mean", 10), ("mean", 20)]


def share_table(queries, results, read, merge, depth):
    table = {}
    for q in queries:
        table[q["id"]] = np.array([
            1 / min(expected_ranks(rerank(results[q["id"]], read[q["id"]], share, depth, MERGES[merge]), q["expected_ids"]))
            for share in SHARES
        ])
    return table


# index of the best share, the middle one if several are equal
def best_share(queries, table):
    mrr = np.mean([table[q["id"]] for q in queries], axis=0)
    best = np.flatnonzero(mrr >= mrr.max() - 1e-9)
    return best[len(best) // 2]


if __name__ == "__main__":
    papers = {paper["arxiv_id"]: paper for paper in load_papers()}
    paper_ids = list(papers)
    queries = [q for q in load_queries() if q["expected_ids"]]
    model = load_model()
    factors = load_factors(model)
    scores = {q["id"]: factor_scores(q["query"], factors, paper_ids) for q in queries}

    grid = weight_grid(FINAL_NAMES, LIMITS)
    hybrid_table = rank_table(queries, scores, grid, paper_ids)
    folds = []
    for seed in range(REPEATS):
        for fold, test in enumerate(make_folds(queries, seed)):
            train = [q for q in queries if q not in test]
            folds.append((seed, fold, train, test, tuple(best_weights(train, hybrid_table, grid))))
    final = tuple(load_weights())
    results = {weights: {q["id"]: combine(scores[q["id"]], weights, paper_ids) for q in queries}
               for weights in {final, *(fold[-1] for fold in folds)}}

    reranker = load_reranker()
    index, chunks = load_chunk_index()
    deepest = max(depth for _, depth in SETUPS)
    read = {}
    for q in queries:
        candidates = sorted({paper_id for found in results.values() for paper_id, _ in found[q["id"]][:deepest]})
        read[q["id"]] = read_papers(q["query"], candidates, reranker, model, index, chunks, papers)
    assert np.isfinite([value for found in read.values() for values in found.values() for value in values]).all()

    lines, curves = [], {}
    for merge, depth in SETUPS:
        tables = {weights: share_table(queries, found, read, merge, depth) for weights, found in results.items()}
        curves[merge, depth] = np.mean(list(tables[final].values()), axis=0)
        for name, tuned in ((f"v11_rerank_{merge}_{depth}", True), (f"v11_rerank_only_{merge}_{depth}", False)):
            picked = {}
            for seed, fold, train, test, weights in folds:
                table = tables[weights]
                share = best_share(train, table) if tuned else len(SHARES) - 1
                if seed == 0:
                    picked.update({q["query"]: (weights, q["id"], SHARES[share]) for q in test})
                lines.append({
                    "run": name, "split": seed, "fold": fold,
                    "train_queries": len(train), "validation_queries": len(test),
                    "train_mrr": round(float(np.mean([table[q["id"]][share] for q in train])), 5),
                    "validation_mrr": round(float(np.mean([table[q["id"]][share] for q in test])), 5),
                    "share": SHARES[share],
                })

            def search(query):
                weights, query_id, share = picked[query]
                return rerank(results[weights][query_id], read[query_id], share, depth, MERGES[merge])

            print("\n" + name)
            rows = rank_queries(queries, search)
            save_run(name, rows, "hybrid + " + RERANKER_NAME, "", len(paper_ids), "5-fold cross-validation")
            mine = [line for line in lines if line["run"] == name]
            repeats = [sum(line["validation_mrr"] * line["validation_queries"] for line in mine if line["split"] == seed)
                       / len(queries) for seed in range(REPEATS)]
            print(f"{REPEATS} random splits: mean MRR={np.mean(repeats):.3f}, {min(repeats):.3f} to {max(repeats):.3f}")
            print(f"on the training queries: mean MRR={np.mean([line['train_mrr'] for line in mine]):.3f}")

    with open(RERANK_FILE, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(lines[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(lines)
    plot_rerank(SHARES, curves)
