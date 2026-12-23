# hybrid search: weighted sum of four scores, each one scaled between 0 and 1 for every query

import json
from collections import Counter
from math import log1p

import numpy as np

from chunks import load_chunk_index, search_chunks, text_to_embed
from keyword_search import build_bm25, search_bm25
from retrieval.index import load_papers

WEIGHTS_FILE = "eval/hybrid_weights.json"
FACTORS = ["dense", "bm25", "keywords", "citations"]


def load_factors(model, references="realistic_references"):
    papers = load_papers()
    paper_ids = [paper["arxiv_id"] for paper in papers]
    titles = {paper["arxiv_id"]: paper["title"] for paper in papers}

    chunk_index, chunks = load_chunk_index()
    chunk_ids = [chunk["arxiv_id"] for chunk in chunks]
    bm25_chunks = build_bm25([text_to_embed(chunk, titles[chunk["arxiv_id"]]) for chunk in chunks])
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


def load_weights():
    with open(WEIGHTS_FILE) as f:
        weights = json.load(f)
    return [weights[name] for name in FACTORS]


def search_hybrid(query, factors, weights, paper_ids):
    return combine(factor_scores(query, factors, paper_ids), weights, paper_ids)
