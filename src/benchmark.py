# every method on the same test set, then the charts in reports/figures/
# run from root: python src/benchmark.py

from math import comb

from evaluate import load_queries, out_of_corpus_scores, rank_queries, save_run
from plots import plot_all
from retrieval.index import MODEL_NAME, QUERY_INSTRUCTION, load_index, load_model, search


def random_rank_probabilities(queries, corpus_size):
    probabilities = [0] * corpus_size
    scored = [q for q in queries if q["expected_ids"]]
    for q in scored:
        expected = len(q["expected_ids"])
        for rank in range(1, corpus_size + 1):
            p = comb(corpus_size - rank, expected - 1) / comb(corpus_size, expected)
            probabilities[rank - 1] += p / len(scored)
    return probabilities


if __name__ == "__main__":
    model = load_model()
    index, ids = load_index()
    queries = load_queries()

    methods = {
        "v2_abstract": {
            "label": "Dense (BGE)",
            "search": lambda query: search(query, model, index, ids, k=len(ids)),
            "model": MODEL_NAME,
            "instruction": QUERY_INSTRUCTION,
        },
    }

    results, out_of_corpus = {}, {}
    for run_name, method in methods.items():
        print("\n" + run_name)
        rows = rank_queries(queries, method["search"])
        save_run(run_name, rows, method["model"], method["instruction"], len(ids))
        results[method["label"]] = rows
        out_of_corpus[method["label"]] = out_of_corpus_scores(queries, method["search"])

    plot_all(results, random_rank_probabilities(queries, len(ids)), out_of_corpus)
