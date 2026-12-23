# every method on the same test set, then the charts in reports/figures/
# run from root: python src/benchmark.py

from math import comb

from chunks import load_chunk_index, search_chunks, text_to_embed
from evaluate import load_queries, out_of_corpus_scores, rank_queries, save_run
from keyword_search import build_bm25, search_bm25
from plots import plot_all
from retrieval.index import MODEL_NAME, QUERY_INSTRUCTION, load_index, load_model, load_papers, search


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
    chunk_index, chunks = load_chunk_index()
    queries = load_queries()

    papers = load_papers()
    paper_ids = [paper["arxiv_id"] for paper in papers]
    chunk_ids = [chunk["arxiv_id"] for chunk in chunks]
    titles = {paper["arxiv_id"]: paper["title"] for paper in papers}

    abstracts = [paper["title"] + ". " + paper["abstract"] for paper in papers]
    with_keywords = [text + " " + " ".join(paper["keywords"]) for text, paper in zip(abstracts, papers)]
    bm25_abstracts = build_bm25(abstracts)
    bm25_keywords = build_bm25(with_keywords)
    bm25_chunks = build_bm25([text_to_embed(chunk, titles[chunk["arxiv_id"]]) for chunk in chunks])

    methods = {
        "v2_abstract": {
            "label": "Abstract (BGE)",
            "search": lambda query: search(query, model, index, ids, k=len(ids)),
            "model": MODEL_NAME,
            "instruction": QUERY_INSTRUCTION,
        },
        "v3_chunks": {
            "label": "Full text (BGE)",
            "search": lambda query: search_chunks(query, model, chunk_index, chunks),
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
            "search": lambda query: search_bm25(query, bm25_keywords, paper_ids),
            "model": "BM25",
            "instruction": "",
        },
        "v6_bm25_chunks": {
            "label": "Full text (BM25)",
            "search": lambda query: search_bm25(query, bm25_chunks, chunk_ids),
            "model": "BM25",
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

    plot_all(results, random_rank_probabilities(queries, len(ids)), out_of_corpus)
