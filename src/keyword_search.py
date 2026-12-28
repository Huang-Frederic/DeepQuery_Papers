# keyword search with BM25, TF-IDF and LSA, a paper gets the score of its best text

import re
from functools import lru_cache

import snowballstemmer
from rank_bm25 import BM25Okapi
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.preprocessing import normalize

LSA_DIMENSIONS = 200

stemmer = snowballstemmer.stemmer("english")


@lru_cache(maxsize=None)
def stem(word):
    return stemmer.stemWord(word)


def tokenize(text):
    words = re.findall(r"\w+", text.lower())
    return [stem(word) for word in words if word not in ENGLISH_STOP_WORDS]


def build_bm25(texts):
    return BM25Okapi([tokenize(text) for text in texts])


def best_text(scores, paper_ids):
    best = {}
    for paper_id, score in zip(paper_ids, scores):
        best[paper_id] = max(best.get(paper_id, float("-inf")), float(score))
    return sorted(best.items(), key=lambda item: item[1], reverse=True)


def search_bm25(query, bm25, paper_ids):
    return best_text(bm25.get_scores(tokenize(query)), paper_ids)


def build_tfidf(texts):
    vectorizer = TfidfVectorizer(analyzer=tokenize, sublinear_tf=True)
    return vectorizer, vectorizer.fit_transform(texts)


def search_tfidf(query, vectorizer, vectors, paper_ids):
    return best_text((vectors @ vectorizer.transform([query]).T).toarray()[:, 0], paper_ids)


# LSA: the TF-IDF vectors reduced to 200 dimensions, words used together end up close
def build_lsa(vectors):
    svd = TruncatedSVD(LSA_DIMENSIONS, random_state=0)
    return svd, normalize(svd.fit_transform(vectors))


def search_lsa(query, vectorizer, svd, reduced, paper_ids):
    vector = normalize(svd.transform(vectorizer.transform([query])))
    return best_text(reduced @ vector[0], paper_ids)
