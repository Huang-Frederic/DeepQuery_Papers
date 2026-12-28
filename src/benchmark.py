# every method on the same test set, then the charts in reports/figures/
# run from root: python src/benchmark.py

from math import comb

import numpy as np
from scipy.stats import spearmanr

from evaluate import load_queries, out_of_corpus_scores, rank_queries, save_run
from hybrid import factor_scores, load_factors
from keyword_search import build_bm25, search_bm25
from plots import plot_all, plot_correlations
from retrieval.index import MODEL_NAME, QUERY_INSTRUCTION, load_index, load_model, load_papers, search
from tune_hybrid import FINAL, FINAL_NAMES, LIMITS, cross_validate, rank_table, weight_grid


def random_rank_probabilities(queries, corpus_size):
    probabilities = [0] * corpus_size
    scored = [q for q in queries if q["expected_ids"]]
    for q in scored:
        expected = len(q["expected_ids"])
        for rank in range(1, corpus_size + 1):
            p = comb(corpus_size - rank, expected - 1) / comb(corpus_size, expected)
            probabilities[rank - 1] += p / len(scored)
    return probabilities


def score_correlations(queries, searches, paper_ids):
    matrices = []
    for q in queries:
        columns = []
        for search_fn in searches:
            scores = dict(search_fn(q["query"]))
            columns.append([scores[paper_id] for paper_id in paper_ids])
        matrices.append(spearmanr(np.array(columns).T).statistic)
    return np.nanmean(matrices, axis=0)


if __name__ == "__main__":
    model = load_model()
    index, ids = load_index()
    queries = load_queries()
    papers = load_papers()
    paper_ids = [paper["arxiv_id"] for paper in papers]
    bm25_abstracts = build_bm25([paper["title"] + ". " + paper["abstract"] for paper in papers])
    factors = load_factors(model)

    methods = {
        "v2_abstract": {
            "label": "Abstract (BGE)",
            "search": lambda query: search(query, model, index, ids, k=len(ids)),
            "model": MODEL_NAME,
            "instruction": QUERY_INSTRUCTION,
        },
        "v3_chunks": {
            "label": "Full text (BGE)",
            "search": factors["dense"],
            "model": MODEL_NAME,
            "instruction": "",
        },
        "v4_bm25_abstract": {
            "label": "Abstract (BM25)",
            "search": lambda query: search_bm25(query, bm25_abstracts, paper_ids),
            "model": "BM25",
            "instruction": "",
        },
        "v5_bm25_keywords": {
            "label": "Abstract + keywords (BM25)",
            "search": factors["keywords"],
            "model": "BM25",
            "instruction": "",
        },
        "v6_bm25_chunks": {
            "label": "Full text (BM25)",
            "search": factors["bm25"],
            "model": "BM25",
            "instruction": "",
        },
        "v10_dense_top3": {
            "label": "Full text, 3 best chunks (BGE)",
            "search": factors["dense_top3"],
            "model": MODEL_NAME,
            "instruction": "",
        },
        "v10_tfidf": {
            "label": "Full text (TF-IDF)",
            "search": factors["tfidf"],
            "model": "TF-IDF",
            "instruction": "",
        },
        "v10_lsa": {
            "label": "Full text (LSA)",
            "search": factors["lsa"],
            "model": "LSA",
            "instruction": "",
        },
    }

    results, out_of_corpus = {}, {}
    for run_name, method in methods.items():
        print("\n" + run_name)
        rows = rank_queries(queries, method["search"])
        save_run(run_name, rows, method["model"], method["instruction"], len(ids))
        results[method["label"]] = rows
        out_of_corpus[method["label"]] = out_of_corpus_scores(queries, method["search"])

    scored = [q for q in queries if q["expected_ids"]]
    success = np.corrcoef([[1 / row["rank"] for row in rows] for rows in results.values()])
    searches = [method["search"] for method in methods.values()]
    plot_correlations(list(results), score_correlations(scored, searches, paper_ids), success)

    print("\n" + FINAL)
    scores = {q["id"]: factor_scores(q["query"], factors, paper_ids) for q in scored}
    grid = weight_grid(FINAL_NAMES, LIMITS)
    rows, _ = cross_validate(scored, scores, rank_table(scored, scores, grid, paper_ids), grid, paper_ids)
    save_run(FINAL, rows, MODEL_NAME + " + BM25", "", len(ids), "5-fold cross-validation")
    results["Hybrid (cross-validated)"] = rows

    plot_all(results, random_rank_probabilities(queries, len(ids)), out_of_corpus)
