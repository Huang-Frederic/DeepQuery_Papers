# settings of the expert mode and data shared by the pages

from retrieval.index import load_papers

import numpy as np
import streamlit as st

from evaluate import load_queries
from hybrid import FACTORS, THRESHOLD, TOP_K, combine, factor_scores, load_weights
from plots import COLORS
from rag import load_rag
from rerank import DEPTH, load_reranker, read_papers, rerank

METHODS = {
    "dense": ("BGE, best passage", "Compares the meaning of the question with every passage. The paper gets the score of its best passage."),
    "lsa": ("LSA", "Groups the words that are often used together. Weaker than BGE alone, but it fails on other questions."),
    "citations": ("Citations", "Popularity of the paper: number of fictive citations received, log-normal."),
    "bm25": ("BM25, full text", "Looks for the exact words of the question in the full text."),
    "keywords": ("BM25, abstract + keywords", "Looks for the exact words of the question in the title, the abstract and the OpenAlex keywords."),
    "dense_top3": ("BGE, 3 best passages", "Same as BGE, but the paper gets the mean of its 3 best passages."),
    "tfidf": ("TF-IDF", "Older version of the search by words. Not useful in our tests."),
}
METHOD_COLORS = {name: COLORS[i] for i, name in enumerate(METHODS)}
DEFAULT_WEIGHT = 0.2


@st.cache_resource(show_spinner="Loading the papers and the models (about 15 seconds, only once)")
def get_rag():
    return load_rag()


@st.cache_resource(show_spinner="Loading the reranker")
def get_reranker():
    return load_reranker()


@st.cache_data
def get_papers():
    return {paper["arxiv_id"]: paper for paper in load_papers()}


# only the tuning questions, the final ones are never shown
@st.cache_data
def get_questions():
    return load_queries()


@st.cache_data(show_spinner=False, max_entries=500)
def score_question(query):
    return factor_scores(query, get_rag()["factors"], list(get_papers()))


@st.cache_data(show_spinner="Scoring the test questions with every method (about 10 seconds, only once)")
def score_test_set():
    return {q["id"]: score_question(q["query"]) for q in get_questions() if q["expected_ids"]}


@st.cache_data(show_spinner=False, max_entries=2000)
def read_with_reranker(query, paper_ids):
    rag = get_rag()
    return read_papers(query, paper_ids, get_reranker(), rag["model"], rag["index"], rag["chunks"], rag["papers"])


def short(title, size=48):
    return title if len(title) <= size else title[:size - 1].rstrip() + "…"


def link(paper_id):
    return f"https://arxiv.org/abs/{paper_id}"


def best_settings():
    weights = dict(zip(FACTORS, load_weights()))
    values = {"rerank": False, "share": 0.4, "threshold": THRESHOLD, "top_k": TOP_K}
    for name in METHODS:
        values["on_" + name] = weights[name] > 0
        values["weight_" + name] = weights[name] or DEFAULT_WEIGHT
    return values


def reset():
    st.session_state.update(best_settings())


# Streamlit forgets the value of a widget that is not on the screen, unless it is written again
def keep_state(values):
    for key, value in values.items():
        st.session_state[key] = st.session_state.get(key, value)


# the settings of the sidebar only count in expert mode
def settings():
    best = best_settings()
    return {key: st.session_state[key] for key in best} if st.session_state["expert"] else best


def header(title):
    row = st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center")
    row.title(title, anchor=False, width="content")
    row.toggle("Expert mode", key="expert", help="Change the search methods and see how every score is made.")
    current = settings()
    if not any(current["on_" + name] for name in METHODS):
        st.warning("Turn on at least one method in the sidebar.")
        st.stop()


def show_settings():
    keep_state(best_settings())
    if not st.session_state["expert"]:
        return

    with st.sidebar:
        st.subheader("Search settings")
        st.button("Best settings", on_click=reset, icon=":material/restart_alt:", width="stretch",
                  help="Weights and threshold with the best cross-validated score.")
        for name, (label, description) in METHODS.items():
            left, right = st.columns([3, 2], vertical_alignment="center")
            left.toggle(label, key="on_" + name, help=description)
            right.slider(label, 0.05, 1.0, step=0.05, key="weight_" + name, label_visibility="collapsed",
                         disabled=not st.session_state["on_" + name])
        st.caption("Only the proportions count: the weights are scaled so that their sum is 1.")
        st.toggle("Reranker", key="rerank",
                  help=f"A second model reads the question with the {DEPTH} first papers and sorts them again. "
                       "It did not improve the results in our tests.")
        st.slider("Share of the reranker in the score", 0.0, 1.0, step=0.1, key="share", disabled=not st.session_state["rerank"])
        st.slider("Threshold", 0.0, 1.0, step=0.05, key="threshold",
                  help="A paper is kept if its score is at least this share of the score of the first paper.")
        st.slider("Papers at most", 1, 5, key="top_k")


def current_weights():
    state = settings()
    weights = np.array([state["weight_" + name] if state["on_" + name] else 0 for name in FACTORS])
    return weights / weights.sum()


def is_best():
    current = settings()
    return all(current[key] == value for key, value in best_settings().items()
               if not key.startswith("weight_") or current["on_" + key.removeprefix("weight_")])


def search(query, matrix):
    results = combine(matrix, current_weights(), list(get_papers()))
    if not settings()["rerank"]:
        return results
    read = read_with_reranker(query, [paper_id for paper_id, _ in results[:DEPTH]])
    return rerank(results, read, settings()["share"])
