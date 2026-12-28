# page 2: every method and every experiment on the test set

import os

import altair as alt
import pandas as pd
import streamlit as st

from evaluate import RUNS_FILE, hit_at, mean_reciprocal_rank, rank_queries
from hybrid import combine, load_weights
from interface.common import get_papers, get_questions, header, is_best, score_test_set, search, settings
from plots import COLORS, DIFFICULTIES, FIGURES_DIR, INK, MAX_K, RANK_COLORS
from timeline import V1_FILES, V2_FILES

RUNS = {
    "v2_abstract": "BGE, abstract",
    "v3_chunks": "BGE, best passage",
    "v4_bm25_abstract": "BM25, abstract",
    "v5_bm25_keywords": "BM25, abstract + keywords",
    "v6_bm25_chunks": "BM25, full text",
    "v7_hybrid": "Hybrid, random citations",
    "v9_realistic_citations": "Hybrid, realistic citations",
    "v9_without_dense": "Hybrid without BGE",
    "v9_without_bm25": "Hybrid without BM25 full text",
    "v9_without_keywords": "Hybrid without the keywords",
    "v9_without_citations": "Hybrid without the citations",
    "v9_equal_weights": "Hybrid, equal weights",
    "v10_dense_top3": "BGE, 3 best passages",
    "v10_tfidf": "TF-IDF",
    "v10_lsa": "LSA",
    "v10_limits": "Hybrid, limits on the weights",
    "v10_top3_instead": "Hybrid, BGE with 3 passages",
    "v10_plus_dense_top3": "Hybrid + BGE 3 passages",
    "v10_plus_tfidf": "Hybrid + TF-IDF",
    "v10_plus_lsa": "Hybrid + LSA",
    "v10_all": "Hybrid + all the methods",
    "v10_equal_weights": "All the methods, equal weights",
    "v10_rrf": "Fusion of the ranks, 4 methods",
    "v10_rrf_all": "Fusion of the ranks, 7 methods",
    "v16_same_weights": "Hybrid + LSA, weights of the 212 papers",
    "v11_rerank_only_mean_10": "Reranker alone",
    "v11_rerank_mean_10": "Hybrid + LSA + reranker",
    "v12_dense_hyde": "HyDE",
    "v12_dense_hyde_replaces": "Hybrid + LSA, HyDE replaces BGE",
    "v12_bm25_hyde_replaces": "Hybrid + LSA, HyDE added to BM25",
    "v12_bm25_tuned_replaces": "Hybrid + LSA, BM25 tuned",
    "v12_pagerank_replaces": "Hybrid + LSA, PageRank",
    "v12_date_added": "Hybrid + LSA + publication date",
    "v12_dense_120_replaces": "Hybrid + LSA, passages of 120 words",
    "v12_dense_350_replaces": "Hybrid + LSA, passages of 350 words",
    "v13_dense_mpnet_top3": "mpnet, 3 best passages",
    "v13_dense_mpnet_top3_replaces": "Hybrid + LSA, mpnet replaces BGE",
    "v13_dense_qwen_top3": "Qwen3, 3 best passages",
    "v13_dense_qwen_top3_replaces": "Hybrid, Qwen3 replaces BGE",
}
DEFAULT_RUNS = ["v2_abstract", "v3_chunks", "v6_bm25_chunks", "v10_lsa", "v10_plus_lsa", "v10_top3_instead"]
MINE = "Current settings"
CORPORA = {"1028 papers": ("v2", V2_FILES, "v10_top3_instead"), "212 papers": ("v1", V1_FILES, "v10_plus_lsa")}


@st.cache_data
def load_runs(test_set, tuning_files):
    runs = pd.read_csv(RUNS_FILE)
    runs = runs[runs["test_set"].str.contains(test_set) & runs["run"].isin(RUNS)].drop_duplicates("run", keep="last")
    folds = pd.concat([pd.read_csv(path) for path in tuning_files if os.path.exists(path)])
    folds["sum"] = folds["validation_mrr"] * folds["validation_queries"]
    groups = folds.groupby("run")
    runs["validation"] = runs["run"].map(groups["sum"].sum() / groups["validation_queries"].sum()).fillna(runs["mrr"])
    runs["training"] = runs["run"].map(groups["train_mrr"].mean())
    runs["method"] = runs["run"].map(RUNS)
    return runs


# the questions kept aside until the end
def show_final():
    runs = pd.read_csv(RUNS_FILE).set_index("run")
    final, dense = runs.loc["final_hybrid"], runs.loc["final_dense"]
    st.info(f"**Final measure: MRR {final['mrr']:.3f}** on {final['n']:.0f} other questions, never used to choose a method or a weight. "
            f"BGE alone gets {dense['mrr']:.3f} on them. See the last steps of the project history.")


@st.cache_data
def load_details(run, test_set):
    return pd.read_csv(f"reports/details/test_set_{test_set}/{run}.csv", keep_default_na=False).to_dict("records")


def measure(search_fn):
    return rank_queries([q for q in get_questions() if q["expected_ids"]], search_fn)


def recall(rows):
    return sum(row["recall3"] for row in rows) / len(rows)


def show_current():
    st.subheader("Your settings on the test questions" if st.session_state["expert"] else "The current system on the test questions")
    matrices = score_test_set()
    ids = {q["query"]: q["id"] for q in get_questions()}
    best = measure(lambda query: combine(matrices[ids[query]], load_weights(), list(get_papers())))
    if settings()["rerank"]:
        st.caption("The reranker reads 10 papers for each question: about 40 seconds the first time.")
        if not st.toggle("Measure with the reranker"):
            return best
    with st.spinner("Measuring"):
        mine = measure(lambda query: search(query, matrices[ids[query]]))

    scores = [
        ("MRR", mean_reciprocal_rank, "Mean of 1 / rank of the expected paper. 1 = always first."),
        ("hit@1", lambda rows: hit_at(rows, 1), "Share of the questions with an expected paper in first place."),
        ("hit@3", lambda rows: hit_at(rows, 3), "Share of the questions with an expected paper in the 3 first."),
        ("recall@3", recall, "Share of the expected papers found in the 3 first."),
    ]
    for column, (name, score, description) in zip(st.columns(4), scores):
        change = score(mine) - score(best)
        column.metric(name, f"{score(mine):.3f}", None if is_best() else f"{change:+.3f} vs best settings",
                      delta_color="off" if abs(change) < 0.0005 else "normal", help=description, border=True)
    st.caption(f"{len(mine)} tuning questions. The best settings were chosen on these same questions, so this score is "
               "optimistic: in cross-validation they get the score of the table below. Turn on the expert mode to change the settings and see the effect.")
    return mine


def plot_runs(runs, kept):
    order = runs.sort_values("validation", ascending=False)["method"].tolist()
    base = alt.Chart(runs).encode(y=alt.Y("method:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)))
    tooltip = ["method", alt.Tooltip("validation:Q", format=".3f"), alt.Tooltip("training:Q", format=".3f")]
    bars = base.mark_bar(size=14, cornerRadiusEnd=4).encode(
        x=alt.X("validation:Q", title="MRR", scale=alt.Scale(domain=[0, 1])),
        color=alt.condition(alt.datum.run == kept, alt.value(COLORS[0]), alt.value("#9dbfe6")), tooltip=tooltip)
    numbers = base.mark_text(align="right", dx=-6, color=INK).encode(x="validation:Q", text=alt.Text("validation:Q", format=".3f"))
    training = base.mark_point(shape="diamond", size=70, filled=True, color=COLORS[1], opacity=1).encode(x="training:Q", tooltip=tooltip)
    st.altair_chart((bars + numbers + training).properties(height=24 * len(runs) + 40), width="stretch")
    st.caption("Bar: validation MRR, mean of 20 cross-validations for the hybrids. Diamond: MRR on the training questions, "
               "only for the methods with weights to tune. Dark blue: the one kept. No method above it is proven better.")


def show_table(runs):
    columns = {"method": "method", "training": "MRR training", "validation": "MRR validation", "hit1": "hit@1", "hit3": "hit@3",
               "recall3": "recall@3", "mrr_direct": "direct", "mrr_paraphrase": "paraphrase",
               "mrr_confusable": "confusable", "mrr_acronym": "acronym", "mrr_similar_paper": "similar paper"}
    table = runs.sort_values("validation", ascending=False)[list(columns)].rename(columns=columns)
    st.dataframe(table, hide_index=True, width="stretch", height=36 * len(table) + 40,
                 column_config={name: st.column_config.NumberColumn(format="%.3f") for name in table.columns[1:]})
    st.caption("hit@k, recall@3 and the MRR by type of question come from the first cross-validation split.")


def show_hits(rows_by_method):
    points = pd.DataFrame([{"method": name, "k": k, "share": hit_at(rows, k)}
                           for name, rows in rows_by_method.items() for k in range(1, MAX_K + 1)])
    colors = alt.Scale(domain=list(rows_by_method), range=[INK] + COLORS)
    chart = alt.Chart(points).mark_line(point=alt.OverlayMarkDef(size=50), strokeWidth=2).encode(
        x=alt.X("k:O", title="k, number of papers returned", axis=alt.Axis(labelAngle=0)),
        y=alt.Y("share:Q", title="questions with an expected paper", axis=alt.Axis(format="%"), scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("method:N", scale=colors, legend=alt.Legend(title=None, orient="right", labelLimit=240)),
        tooltip=["method", "k", alt.Tooltip("share:Q", format=".1%")])
    st.altair_chart(chart.properties(height=340), width="stretch")


def show_heatmap(rows_by_method):
    names = dict(DIFFICULTIES)
    questions = {q["id"]: q["query"] for q in get_questions()}
    cells = pd.DataFrame([
        {"method": name, "id": row["id"], "rank": int(row["rank"]), "type": names[row["difficulty"]],
         "question": questions[row["id"]][:200],
         "group": "1" if row["rank"] == 1 else "2-3" if row["rank"] <= 3 else "4-10" if row["rank"] <= 10 else "over 10"}
        for name, rows in rows_by_method.items() for row in rows])
    only_missed = st.toggle("Only the questions where a method fails", value=True)
    if only_missed:
        cells = cells[cells["id"].isin(cells.loc[cells["rank"] > 1, "id"])]
    if cells.empty:
        st.success("Every method puts an expected paper first.")
        return
    base = alt.Chart(cells).encode(
        x=alt.X("method:N", sort=list(rows_by_method), title=None, axis=alt.Axis(orient="top", labelAngle=0, labelLimit=150)),
        y=alt.Y("id:N", title=None))
    boxes = base.mark_rect(stroke="white", strokeWidth=2).encode(
        color=alt.Color("group:N", scale=alt.Scale(domain=["1", "2-3", "4-10", "over 10"], range=RANK_COLORS), title="rank"),
        tooltip=["method", "rank", "type", "question"])
    text = base.mark_text().encode(
        text="rank:Q", color=alt.condition(alt.datum.rank > 3, alt.value("white"), alt.value(INK)))
    st.altair_chart((boxes + text).properties(height=22 * cells["id"].nunique() + 60), width="stretch")
    st.caption("Rank of the expected paper. Move the mouse over a cell to read the question. "
               "The other hybrids come from the cross-validation, so their ranks can differ.")


def list_figures(folder):
    return {
        "Timeline": [(f"{FIGURES_DIR}/timeline.png", "The project step by step.")],
        "Weights": [(f"{folder}/hybrid_weights.png", "First hybrid, without citations: MRR of every mix of weights."),
                    (f"{folder}/threshold.png", "Choice of the threshold.")],
        "Correlations": [(f"{folder}/correlations.png", "Two methods that fail on different questions are worth mixing.")],
        "Reranker": [(f"{folder}/rerank.png", "The more the reranker counts, the lower the score.")],
        "Other methods": [(f"{folder}/variants.png", "The other methods of the course, in the hybrid search."),
                          (f"{folder}/embedders.png", "Other embedding models, in the hybrid search.")],
        "First scores": [(f"{folder}/top_score.png", "Why one threshold on the first score cannot detect the questions out of the corpus.")],
    }


def show_figures(folder):
    figures = {name: [(path, text) for path, text in images if os.path.exists(path)]
               for name, images in list_figures(folder).items()}
    figures = {name: images for name, images in figures.items() if images}
    for tab, images in zip(st.tabs(list(figures)), figures.values()):
        with tab:
            for path, caption in images:
                st.image(path, caption=caption)


header("Compare the methods")
mine = show_current()
show_final()

st.subheader("Every experiment")
corpus = st.segmented_control("Corpus", list(CORPORA), default="1028 papers", required=True,
                              help="The first experiments were made on 212 papers. The most useful ones were run again on 1028.")
test_set, tuning_files, kept = CORPORA[corpus]
runs = load_runs(test_set, tuning_files)
chart, table = st.tabs(["Chart", "All the metrics"])
with chart:
    plot_runs(runs, kept)
with table:
    show_table(runs)

st.subheader("Question by question")
available = [run for run in RUNS if run in set(runs["run"])]
chosen = st.multiselect("Methods to compare", available, default=[run for run in DEFAULT_RUNS if run in available],
                        format_func=RUNS.get, max_selections=8)
current = {MINE: mine} if test_set == "v2" else {}
rows_by_method = current | {RUNS[run]: load_details(run, test_set) for run in chosen}
if rows_by_method:
    ranks, hits = st.tabs(["Rank of the expected paper", "hit@k"])
    with ranks:
        show_heatmap(rows_by_method)
    with hits:
        show_hits(rows_by_method)

st.subheader("Charts of the report")
show_figures(f"{FIGURES_DIR}/test_set_{test_set}")
