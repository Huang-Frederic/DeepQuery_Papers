# other ways to score a paper, seen in the course, to compare with the ones of the hybrid search

import json

import numpy as np
from rank_bm25 import BM25Okapi

from chunks import CHUNKS_NAME, load_chunk_index, search_chunks, search_vector, text_to_embed
from keyword_search import best_text, build_tfidf, tokenize
from retrieval.index import nearest

HYDE_FILE = "eval/hyde.json"
BM25_SETTINGS = [(0.9, 0.4), (0.9, 0.75), (1.5, 0.4), (1.5, 0.9), (2.5, 0.4), (2.5, 0.75)]  # default: 1.5, 0.75
SIZES = [120, 350]
DAMPING = 0.85
TITLE_WEIGHT = 3
FEEDBACK_CHUNKS = 3
FEEDBACK_WORDS = 10


# a citation counts more if it comes from a paper that is cited itself
def pagerank(papers, field="realistic_references"):
    position = {paper["arxiv_id"]: i for i, paper in enumerate(papers)}
    links = np.zeros((len(papers), len(papers)))
    for paper in papers:
        cited = [position[i] for i in paper[field]]
        links[cited if cited else slice(None), position[paper["arxiv_id"]]] = 1 / (len(cited) or len(papers))
    rank = np.full(len(papers), 1 / len(papers))
    for _ in range(100):
        rank = (1 - DAMPING) / len(papers) + DAMPING * links @ rank
    return rank


# number of months, from the arXiv id
def month(paper_id):
    return int(paper_id[:2]) * 12 + int(paper_id[2:4])


def with_bigrams(text):
    words = tokenize(text)
    return words + [first + "_" + second for first, second in zip(words, words[1:])]


def normalized(vector):
    return vector / np.linalg.norm(vector, axis=1, keepdims=True)


def load_variants(papers, model):
    paper_ids = [paper["arxiv_id"] for paper in papers]
    titles = {paper["arxiv_id"]: paper["title"] for paper in papers}
    index, chunks = load_chunk_index()
    chunk_ids = [chunk["arxiv_id"] for chunk in chunks]
    texts = [text_to_embed(chunk, titles[chunk["arxiv_id"]]) for chunk in chunks]
    words = [tokenize(text) for text in texts]
    with open(HYDE_FILE, encoding="utf-8") as f:
        hyde = json.load(f)

    def bm25_search(corpus, k1=1.5, b=0.75, prepare=tokenize):
        bm25 = BM25Okapi(corpus, k1=k1, b=b)
        return lambda q: best_text(bm25.get_scores(prepare(q["query"])), chunk_ids)

    def encode(text):
        return model.encode([text], normalize_embeddings=True)

    ranks = list(zip(paper_ids, np.log(pagerank(papers)).tolist()))
    dates = [(paper_id, month(paper_id)) for paper_id in paper_ids]
    plain = BM25Okapi(words)
    vectorizer, tfidf = build_tfidf(texts)
    vocabulary = vectorizer.get_feature_names_out()

    # pseudo relevance feedback: the best words of the 3 first passages are added to the question
    def bm25_feedback(q):
        question = tokenize(q["query"])
        first = np.argsort(-plain.get_scores(question))[:FEEDBACK_CHUNKS]
        weights = np.asarray(tfidf[first].mean(axis=0)).ravel()
        added = [vocabulary[i] for i in np.argsort(-weights)[:FEEDBACK_WORDS]]
        return best_text(plain.get_scores(question + added), chunk_ids)

    # same idea with vectors: the question moves towards its 3 first passages
    def dense_feedback(q):
        vector = encode(q["query"])
        positions = nearest(index, vector, FEEDBACK_CHUNKS)[1][0]
        passages = np.mean([index.reconstruct(int(i)) for i in positions], axis=0)
        return search_vector(normalized(vector + 0.5 * passages), index, chunks)

    variants = {
        "pagerank": lambda q: ranks,
        "date": lambda q: dates,
        "bm25_bigrams": bm25_search([with_bigrams(text) for text in texts], prepare=with_bigrams),
        "bm25_title": bm25_search([found + tokenize(titles[i]) * (TITLE_WEIGHT - 1) for i, found in zip(chunk_ids, words)]),
        "bm25_feedback": bm25_feedback,
        "bm25_hyde": lambda q: best_text(plain.get_scores(tokenize(q["query"] + " " + hyde[q["id"]])), chunk_ids),
        "dense_feedback": dense_feedback,
        "dense_hyde": lambda q: search_vector(encode(hyde[q["id"]]), index, chunks),
        "dense_hyde_mean": lambda q: search_vector(
            normalized(encode(q["query"]) + encode(hyde[q["id"]])), index, chunks),
    }
    for k1, b in BM25_SETTINGS:
        variants[f"bm25_{k1}_{b}"] = bm25_search(words, k1, b)
    for size in SIZES:
        other_index, other_chunks = load_chunk_index(f"{CHUNKS_NAME}_{size}")
        variants[f"dense_{size}"] = lambda q, i=other_index, c=other_chunks: search_chunks(q["query"], model, i, c)
        variants[f"dense_{size}_top3"] = lambda q, i=other_index, c=other_chunks: search_chunks(q["query"], model, i, c, top=3)
    return variants
