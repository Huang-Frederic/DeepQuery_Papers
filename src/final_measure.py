# last measure, on the questions never used to compare or tune anything: only once, when the system is chosen
# run from root: python src/final_measure.py
# to test the script on the tuning questions, nothing is saved: python src/final_measure.py dev

import sys

import numpy as np

from evaluate import load_queries, print_scores, save_run
from hybrid import FACTORS, factor_scores, load_factors, load_weights
from plots import confidence_interval
from retrieval.index import MODEL_NAME, load_model, load_papers
from tune_hybrid import OLD_WEIGHTS_FILE, rank_with

DRAWS = 10000


def only(name):
    return np.array([factor == name for factor in FACTORS], dtype=float)


# the same questions are drawn for both systems
def difference(first, second):
    change = np.array([1 / a["rank"] - 1 / b["rank"] for a, b in zip(first, second)])
    draws = np.random.default_rng(0).integers(0, len(change), (DRAWS, len(change)))
    return change.mean(), *np.quantile(change[draws].mean(axis=1), [0.025, 0.975])


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "final"
    paper_ids = [paper["arxiv_id"] for paper in load_papers()]
    queries = [q for q in load_queries(split) if q["expected_ids"]]
    factors = load_factors(load_model())
    scores = {q["id"]: factor_scores(q["query"], factors, paper_ids) for q in queries}

    systems = {
        "final_bm25": (only("bm25"), "BM25"),
        "final_dense": (only("dense"), MODEL_NAME),
        "final_dense_top3": (only("dense_top3"), MODEL_NAME),
        "final_hybrid_212": (load_weights(OLD_WEIGHTS_FILE), MODEL_NAME + " + BM25"),
        "final_hybrid": (load_weights(), MODEL_NAME + " + BM25"),
    }
    results = {}
    for run_name, (weights, model_name) in systems.items():
        print("\n" + run_name)
        rows = results[run_name] = rank_with(queries, scores, weights, paper_ids)
        if split == "final":
            save_run(run_name, rows, model_name, "", len(paper_ids), "final questions, measured once")
        else:
            print_scores("all", rows)
        print("95%% interval of the MRR: %.3f to %.3f" % confidence_interval(rows))
    for other in list(systems)[:-1]:
        print("\nfinal_hybrid - %s: %+.3f, 95%% interval %+.3f to %+.3f" % (other, *difference(results["final_hybrid"], results[other])))
