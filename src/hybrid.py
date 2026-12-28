# hybrid search: weighted sum of several scores, each one scaled between 0 and 1 for every query

import json
from collections import Counter
from math import log1p

import numpy as np
from scipy.stats import rankdata

from chunks import load_chunk_index, search_chunks, text_to_embed
from keyword_search import build_bm25, build_lsa, build_tfidf, search_bm25, search_lsa, search_tfidf
from retrieval.index import load_papers

WEIGHTS_FILE = "eval/hybrid_weights.json"
BASE = ["dense", "bm25", "keywords", "citations"]
FACTORS = BASE + ["dense_top3", "tfidf", "lsa"]
RRF_K = 60
TOP_K = 3
THRESHOLD = 0.8  # chosen by tune_threshold.py


def load_factors(model, references="realistic_references"):
    papers = load_papers()
    paper_ids = [paper["arxiv_id"] for paper in papers]
    titles = {paper["arxiv_id"]: paper["title"] for paper in papers}

    chunk_index, chunks = load_chunk_index()
    chunk_ids = [chunk["arxiv_id"] for chunk in chunks]
    texts = [text_to_embed(chunk, titles[chunk["arxiv_id"]]) for chunk in chunks]
    bm25_chunks = build_bm25(texts)
    vectorizer, tfidf = build_tfidf(texts)
    svd, reduced = build_lsa(tfidf)
    bm25_keywords = build_bm25([
        paper["title"] + ". " + paper["abstract"] + " " + " ".join(paper["keywords"]) for paper in papers
    ])

    received = Counter(cited for paper in papers for cited in paper[references])
    citations = [(paper_id, log1p(received[paper_id])) for paper_id in paper_ids]

    return {
        "dense": lambda query: search_chunks(query, model, chunk_index, chunks),
        "bm25": lambda query: search_bm25(query, bm25_chunks, chunk_ids),
        "keywords": lambda query: search_bm25(query, bm25_keywords, paper_ids),
        "citations": lambda query: citations,
        "dense_top3": lambda query: search_chunks(query, model, chunk_index, chunks, top=3),
        "tfidf": lambda query: search_tfidf(query, vectorizer, tfidf, chunk_ids),
        "lsa": lambda query: search_lsa(query, vectorizer, svd, reduced, chunk_ids),
    }


def scale(values):
    low, high = values.min(), values.max()
    if high == low:
        return np.zeros(len(values))
    return (values - low) / (high - low)


def factor_scores(query, factors, paper_ids):
    columns = []
    for name in FACTORS:
        scores = dict(factors[name](query))
        columns.append(scale(np.array([scores[paper_id] for paper_id in paper_ids])))
    return np.column_stack(columns)


def combine(scores, weights, paper_ids):
    total = scores @ np.array(weights)
    return sorted(zip(paper_ids, total.tolist()), key=lambda item: item[1], reverse=True)


def keep_best(results, threshold=THRESHOLD, top_k=TOP_K):
    return [(paper_id, score) for paper_id, score in results[:top_k] if score >= threshold * results[0][1]]


# reciprocal rank fusion: only the ranks count, no weights to tune
def fuse_ranks(scores, names, paper_ids):
    columns = [FACTORS.index(name) for name in names]
    total = (1 / (RRF_K + rankdata(-scores[:, columns], method="max", axis=0))).sum(axis=1)
    return sorted(zip(paper_ids, total.tolist()), key=lambda item: item[1], reverse=True)


def load_weights(path=WEIGHTS_FILE):
    with open(path) as f:
        weights = json.load(f)
    return [weights.get(name, 0) for name in FACTORS]


def search_hybrid(query, factors, weights, paper_ids):
    return combine(factor_scores(query, factors, paper_ids), weights, paper_ids)
