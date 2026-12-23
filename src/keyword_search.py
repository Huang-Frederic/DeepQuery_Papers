# keyword search with BM25, a paper gets the score of its best text

import re
from functools import lru_cache

import snowballstemmer
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=None)
def stem(word):
    return stemmer.stemWord(word)


def tokenize(text):
    words = re.findall(r"\w+", text.lower())
    return [stem(word) for word in words if word not in ENGLISH_STOP_WORDS]


def build_bm25(texts):
    return BM25Okapi([tokenize(text) for text in texts])


def search_bm25(query, bm25, paper_ids):
    scores = bm25.get_scores(tokenize(query))
    best = {}
    for paper_id, score in zip(paper_ids, scores):
        best[paper_id] = max(best.get(paper_id, float("-inf")), float(score))
    return sorted(best.items(), key=lambda item: item[1], reverse=True)
