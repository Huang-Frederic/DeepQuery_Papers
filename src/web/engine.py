# search with the settings of the page, and measures on the test questions

from functools import cache, lru_cache, wraps
from threading import Lock

import numpy as np
from scipy.stats import rankdata

from chunks import best_passages
from evaluate import hit_at, load_queries, mean_reciprocal_rank, rank_queries
from hybrid import FACTORS, THRESHOLD, TOP_K, combine, factor_scores, keep_best, load_weights
from rag import PASSAGES, build_prompt, load_rag
from rerank import DEPTH, load_reranker, read_papers, rerank, scale

METHODS = {
    "dense_top3": ("BGE, 3 best passages", "Compares the meaning of the question with every passage. The paper gets the mean of its 3 best passages."),
    "bm25": ("BM25, full text", "Looks for the exact words of the question in the full text."),
    "keywords": ("BM25, abstract + keywords", "Looks for the exact words of the question in the title, the abstract and the OpenAlex keywords."),
    "citations": ("Citations", "Popularity of the paper: number of fictive citations received, log-normal."),
    "dense": ("BGE, best passage", "Same as BGE, but the paper gets the score of its best passage."),
    "lsa": ("LSA", "Groups the words that are often used together. Weaker than BGE alone, but it fails on other questions."),
    "tfidf": ("TF-IDF", "Older version of the search by words. Not useful in our tests."),
}
SHOWN = 10
MODEL_LOCK = Lock()


# the requests come from several threads: the models answer one at a time, and never twice the same thing
def one_at_a_time(function):
    remembered = lru_cache(maxsize=2000)(function)

    @wraps(function)
    def call(*args):
        with MODEL_LOCK:
            return remembered(*args)
    return call


@cache
def get_rag():
    return load_rag()


@cache
def get_reranker():
    return load_reranker()


# only the tuning questions, the final ones are never shown
@cache
def get_questions():
    return load_queries()


def paper_ids():
    return list(get_rag()["papers"])


@one_at_a_time
def score_question(query):
    return factor_scores(query, get_rag()["factors"], paper_ids())


@one_at_a_time
def get_passages(query, paper_id):
    rag = get_rag()
    return best_passages(query, rag["model"], rag["index"], rag["chunks"], paper_id, PASSAGES)


@one_at_a_time
def read_with_reranker(query, ids):
    rag = get_rag()
    return read_papers(query, ids, get_reranker(), rag["model"], rag["index"], rag["chunks"], rag["papers"])


def best_settings():
    weights = {name: weight for name, weight in zip(FACTORS, load_weights()) if weight}
    return {"weights": weights, "threshold": THRESHOLD, "top_k": TOP_K, "rerank": None}


def weight_vector(settings):
    weights = np.array([settings["weights"].get(name, 0) for name in FACTORS])
    return weights / weights.sum()


def search(query, settings):
    results = combine(score_question(query), weight_vector(settings), paper_ids())
    if settings["rerank"] is None:
        return results
    read = read_with_reranker(query, tuple(paper_id for paper_id, _ in results[:DEPTH]))
    return rerank(results, read, settings["rerank"])


# part of the final score that comes from each method
def score_parts(query, settings, shown):
    matrix, weights, ids = score_question(query), weight_vector(settings), paper_ids()
    if settings["rerank"] is None:
        return [{name: float(matrix[ids.index(paper_id), FACTORS.index(name)] * weights[FACTORS.index(name)])
                 for name in METHODS if name in settings["weights"]} for paper_id, _ in shown]
    first = [paper_id for paper_id, _ in combine(matrix, weights, ids)[:DEPTH]]
    hybrid = dict(zip(first, scale([float(matrix[ids.index(paper_id)] @ weights) for paper_id in first])))
    return [{"hybrid": (1 - settings["rerank"]) * hybrid[paper_id],
             "reranker": score - (1 - settings["rerank"]) * hybrid[paper_id]} for paper_id, score in shown]


def expected_papers(query, results):
    question = next((q for q in get_questions() if q["query"] == query), None)
    if not question:
        return None
    ranks = {paper_id: rank for rank, (paper_id, _) in enumerate(results, 1)}
    return [{"id": paper_id, "rank": ranks[paper_id]} for paper_id in question["expected_ids"]]


def explain(query, settings):
    results = search(query, settings)
    kept = keep_best(results, settings["threshold"], settings["top_k"])
    shown = results[:SHOWN]
    ids = paper_ids()
    ranks = rankdata(-score_question(query), method="max", axis=0).astype(int)
    return {
        "kept": [{"id": paper_id, "score": score, "passages": get_passages(query, paper_id)} for paper_id, score in kept],
        "top": [{"id": paper_id, "score": score, "parts": parts,
                 "ranks": {name: int(ranks[ids.index(paper_id), FACTORS.index(name)]) for name in METHODS}}
                for (paper_id, score), parts in zip(shown, score_parts(query, settings, shown))],
        "expected": expected_papers(query, results),
        "prompt": build_prompt(query, read_papers_found(query, [paper_id for paper_id, _ in kept])),
    }


def read_papers_found(query, ids):
    return [(get_rag()["papers"][paper_id], get_passages(query, paper_id)) for paper_id in ids]


@cache
def score_test_set():
    return {q["id"]: score_question(q["query"]) for q in get_questions() if q["expected_ids"]}


def rank_test_set(settings):
    return rank_queries([q for q in get_questions() if q["expected_ids"]], lambda query: search(query, settings))


def measure(settings):
    rows = rank_test_set(settings)
    return {"mrr": mean_reciprocal_rank(rows), "hit1": hit_at(rows, 1), "hit3": hit_at(rows, 3), "questions": len(rows)}
