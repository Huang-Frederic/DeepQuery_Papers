# page 1: a question, the answer, the papers on the map, and why they were found

import re
import time

import altair as alt
import pandas as pd
import streamlit as st
from scipy.stats import rankdata

from hybrid import FACTORS, keep_best
from interface.common import (METHOD_COLORS, METHODS, current_weights, get_papers, get_questions, get_rag, header, is_best,
                              link, score_question, search, settings, short)
from interface.paper_map import count_citations, draw_map
from plot_corpus import NAMES, TOPICS
from rag import build_prompt, call_llm, check_citations, read_passages, refused
from plots import COLORS, INK
from rerank import DEPTH, scale

EXAMPLES = [
    "What's CLIP?",
    "How can I fine-tune a large model with little memory?",
    "Which papers use neural embeddings to find documents instead of keyword matching?",
]
HIDDEN_NAMES = {"PPO", "A3C", "ViT", "ResNet", "GPT-3", "LoRA", "ELMo", "DPR", "RAG best practices"}  # too close to the others
SHOWN = 10


# part of the final score that comes from each method
def score_parts(results, matrix, papers):
    order = list(papers)
    shown = results[:SHOWN]
    rows = []
    if settings()["rerank"]:
        share, weights = settings()["share"], current_weights()
        first = [paper_id for paper_id, _ in results[:DEPTH]]
        hybrid = dict(zip(first, scale([float(matrix[order.index(paper_id)] @ weights) for paper_id in first])))
        for paper_id, score in shown:
            rows.append((paper_id, score, "Hybrid search", (1 - share) * hybrid[paper_id]))
            rows.append((paper_id, score, "Reranker", score - (1 - share) * hybrid[paper_id]))
    else:
        for paper_id, score in shown:
            parts = matrix[order.index(paper_id)] * current_weights()
            rows += [(paper_id, score, METHODS[name][0], parts[FACTORS.index(name)])
                     for name in METHODS if settings()["on_" + name]]
    return pd.DataFrame(rows, columns=["arXiv", "score", "method", "part"])


def plot_parts(parts, results, kept, papers):
    ranks = {paper_id: rank for rank, (paper_id, _) in enumerate(results[:SHOWN], 1)}
    parts["paper"] = [f"{ranks[i]}. {short(papers[i]['title'])}" for i in parts["arXiv"]]
    parts["status"] = ["kept" if i in kept else "not kept" for i in parts["arXiv"]]
    parts["order"] = range(len(parts))
    methods = list(dict.fromkeys(parts["method"]))
    colors = {label: METHOD_COLORS[name] for name, (label, _) in METHODS.items()}
    colors.update({"Hybrid search": COLORS[0], "Reranker": COLORS[1]})
    limit = settings()["threshold"] * results[0][1]
    top = max(results[0][1] * 1.05, 0.01)

    bars = alt.Chart(parts).mark_bar(size=16, stroke="white", strokeWidth=1.5).encode(
        x=alt.X("part:Q", title="score", scale=alt.Scale(domain=[0, top])),
        y=alt.Y("paper:N", title=None, sort=list(dict.fromkeys(parts["paper"])), axis=alt.Axis(labelLimit=380)),
        color=alt.Color("method:N", scale=alt.Scale(domain=methods, range=[colors[m] for m in methods]),
                        legend=alt.Legend(orient="top", title=None, columns=4, labelLimit=260)),
        opacity=alt.Opacity("status:N", scale=alt.Scale(domain=["kept", "not kept"], range=[1, 0.35]), legend=None),
        order="order:Q",
        tooltip=["paper", "method", alt.Tooltip("part:Q", format=".3f", title="part of the score"),
                 alt.Tooltip("score:Q", format=".3f", title="total score"), "status"],
    )
    rule = alt.Chart(pd.DataFrame({"x": [limit]})).mark_rule(color=INK, strokeDash=[5, 4]).encode(x="x:Q")
    st.altair_chart((bars + rule).properties(height=36 * len(ranks) + 60), width="stretch")
    st.caption(f"Dashed line: threshold, {settings()['threshold']:.0%} of the first score. "
               f"At most {settings()['top_k']} papers are kept, the others are faded.")


def show_ranks(results, matrix, papers):
    ranks = rankdata(-matrix, method="max", axis=0).astype(int)
    order = list(papers)
    st.dataframe(pd.DataFrame([
        {"paper": papers[paper_id]["title"], "final": rank}
        | {label: ranks[order.index(paper_id), FACTORS.index(name)] for name, (label, _) in METHODS.items()}
        for rank, (paper_id, _) in enumerate(results[:SHOWN], 1)
    ]), hide_index=True, width="stretch")
    st.caption(f"Rank of the paper if each method was alone, out of {len(papers)}. "
               "Papers with the same score get the worst rank.")


def show_expected(query, results, kept, papers):
    question = next((q for q in get_questions() if q["query"] == query), None)
    if not question:
        return
    if not question["expected_ids"]:
        st.info("Test question: no paper of the corpus answers it, the right answer is \"I don't know\".")
        return
    ranks = {paper_id: rank for rank, (paper_id, _) in enumerate(results, 1)}
    text = ", ".join(f"[{short(papers[i]['title'], 70)}]({link(i)}), rank {ranks[i]}" for i in question["expected_ids"])
    show = st.success if any(i in kept for i in question["expected_ids"]) else st.error
    show(f"Test question. Expected: {text}")


# arXiv ids become links with the number of the paper on the page
def with_links(text, kept):
    def replace(cite):
        return f"[[{kept.index(cite[1]) + 1}]]({link(cite[1])})" if cite[1] in kept else cite[0]
    return re.sub(r"\[?(\d{4}\.\d{4,5})\]?", replace, text)


def write_answer(query, kept, found, place):
    start, text, tokens = time.time(), "", 0
    place.markdown(":gray[Reading the papers…]")
    for part in call_llm(query, found, stream=True):
        text += part["message"]["content"]
        tokens = part.get("prompt_eval_count") or tokens
        place.markdown(with_links(text, kept) + " ▌")
    return text, tokens, time.time() - start


def show_answer(query, best, found):
    kept = [paper_id for paper_id, _ in best]
    key = (query, tuple(kept))
    answers = st.session_state.setdefault("answers", {})
    if key not in answers:
        if not st.session_state.get("ask") and not st.button("Write the answer with these papers", icon=":material/edit_note:"):
            return
        place = st.empty()
        try:
            answers[key] = write_answer(query, kept, found, place)
        except Exception as error:
            place.error(f"The local model did not answer. Start Ollama, then search again. ({error})")
            return
        finally:
            st.session_state["ask"] = False
        place.empty()
    text, tokens, seconds = answers[key]
    if refused(text):
        st.warning("The model did not find a full answer in the papers below. They are the closest ones in the corpus.")
    st.markdown(with_links(text, kept))
    cited, invented = check_citations(text, best)
    if invented:
        st.warning("Cited but not given to the model: " + ", ".join(invented))
    if st.session_state["expert"]:
        st.caption(f"Papers cited: {len(cited)} of the {len(kept)} given. "
                   f"Written in {seconds:.1f} s from a prompt of {tokens} tokens.")


def show_papers(found, best):
    for rank, ((paper, passages), (_, score)) in enumerate(zip(found, best), 1):
        authors = paper["authors"][0] + (" et al." if len(paper["authors"]) > 1 else "")
        details = f"{authors}, {paper['published'][:4]}, {TOPICS[paper['topic']][0]}"
        details += f", score {score:.2f}" if st.session_state["expert"] else ""
        st.markdown(f"**{rank}. [{paper['title']}]({link(paper['arxiv_id'])})**  \n:gray[{details}]")
        with st.expander("Passages read by the model"):
            for passage in passages:
                st.markdown(f"**{passage['section'] or 'No section title'}**")
                st.text(passage["text"])


def show_details(query, results, matrix, best, found, papers):
    kept = [paper_id for paper_id, _ in best]
    show_expected(query, results, kept, papers)
    why, table, prompt = st.tabs(["Why these papers", "Rank by method", "Prompt"])
    with why:
        plot_parts(score_parts(results, matrix, papers), results, kept, papers)
    with table:
        show_ranks(results, matrix, papers)
    with prompt:
        st.code(build_prompt(query, found), language=None, wrap_lines=True)


def pick_test_question():
    if st.session_state["test_question"]:
        st.session_state.update(query=st.session_state["test_question"], ask=False)


papers = get_papers()
header(f"Ask {len(papers)} AI papers")
left, right = st.columns([6, 5], gap="large")

with left:
    with st.form("question", border=False):
        row = st.container(horizontal=True, vertical_alignment="bottom")
        typed = row.text_input("Question, in English", placeholder=EXAMPLES[0])
        if row.form_submit_button("Search", type="primary") and typed.strip():
            st.session_state.update(query=typed.strip(), ask=True)
    if st.session_state["expert"]:
        st.selectbox("Or a question of the test set", [q["query"] for q in get_questions()], index=None,
                     key="test_question", on_change=pick_test_question, placeholder="Choose a question")

query = st.session_state.get("query")
if not query:
    with left:
        st.write("The answer is written from the papers, and the papers found light up on the map. For example:")
        for example in EXAMPLES:
            if st.button(example, type="tertiary", icon=":material/search:"):
                st.session_state.update(query=example, ask=True)
                st.rerun()
    with right:
        draw_map(count_citations(), names={i: name for i, name in NAMES.items() if name not in HIDDEN_NAMES})
        st.caption("One point is one paper, larger when it is more cited. Close papers have close subjects.")
    st.stop()

rag = get_rag()
matrix = score_question(query)
results = search(query, matrix)
best = keep_best(results, settings()["threshold"], settings()["top_k"])
found = read_passages(query, best, rag)

with left:
    st.subheader(query, anchor=False)
    answer = st.container()
    st.markdown("**Papers found**")
    show_papers(found, best)
with right:
    draw_map(count_citations(), [paper_id for paper_id, _ in best])
    st.caption(f"{len(best)} of {len(papers)} papers kept, with "
               + ("the best settings." if is_best() else "your settings."))
if st.session_state["expert"]:
    show_details(query, results, matrix, best, found, papers)

# last, so that the papers do not wait for the model
with answer:
    show_answer(query, best, found)
