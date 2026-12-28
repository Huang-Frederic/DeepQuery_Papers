# page 3: how the popularity is spread, and what its weight changes

from math import log1p

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from data.make_citations import MEDIAN, SIGMA
from hybrid import FACTORS, scale
from interface.common import current_weights, get_papers, get_questions, header, score_test_set
from interface.paper_map import count_citations, draw_map
from plot_corpus import lognormal_cdf
from plots import COLORS, INK
from tune_hybrid import GROUPS, citation_curve

FIELDS = {"Realistic": "realistic_references", "Random": "references"}
STEPS = np.linspace(0, 1, 21)
BIN = 3


@st.cache_data(show_spinner=False)
def popularity_curves(weights):
    papers = list(get_papers())
    column = FACTORS.index("citations")
    queries = [q for q in get_questions() if q["expected_ids"]]
    scores = {"Realistic": score_test_set()}
    random_column = scale(np.array([log1p(count) for count in count_citations("references").values()]))
    scores["Random"] = {i: matrix.copy() for i, matrix in scores["Realistic"].items()}
    for matrix in scores["Random"].values():
        matrix[:, column] = random_column
    rows = [{"line": name, "weight": step, "mrr": value, "panel": "draw"}
            for name in scores for step, value in zip(STEPS, citation_curve(queries, scores[name], weights, STEPS, papers))]
    for origin, label in GROUPS.items():
        group = [q for q in queries if q["origin"] == origin]
        rows += [{"line": label, "weight": step, "mrr": value, "panel": "group"}
                 for step, value in zip(STEPS, citation_curve(group, scores["Realistic"], weights, STEPS, papers))]
    return pd.DataFrame(rows)


def plot_distribution(counts):
    values = list(counts.values())
    starts = range(0, max(values) + BIN, BIN)
    bins = pd.DataFrame([{
        "start": start, "end": start + BIN,
        "papers": sum(start <= value < start + BIN for value in values),
        "expected": len(values) * (lognormal_cdf(start + BIN) - lognormal_cdf(start)),
    } for start in starts])
    bars = alt.Chart(bins).mark_bar(color=COLORS[0], stroke="white", strokeWidth=1.5).encode(
        x=alt.X("start:Q", title="citations received", bin="binned"), x2="end:Q",
        y=alt.Y("papers:Q", title="number of papers"),
        tooltip=[alt.Tooltip("start:Q", title="from"), alt.Tooltip("end:Q", title="to (excluded)"), "papers"])
    line = alt.Chart(bins).transform_calculate(middle=f"datum.start + {BIN / 2}").mark_line(color=INK, strokeDash=[5, 4]).encode(
        x="middle:Q", y="expected:Q")
    st.altair_chart((bars + line).properties(height=300), width="stretch")
    st.caption(f"Bars: the corpus. Dashed line: log-normal law, median {MEDIAN}, sigma {SIGMA}. "
               "Most papers receive a few citations, a few receive a lot.")


def plot_curves(data, title, current):
    lines = alt.Chart(data).mark_line(strokeWidth=2, point=alt.OverlayMarkDef(size=40)).encode(
        x=alt.X("weight:Q", title="weight of the citations"),
        y=alt.Y("mrr:Q", title="MRR", scale=alt.Scale(domain=[0, 1])),
        color=alt.Color("line:N", sort=None, scale=alt.Scale(range=COLORS), legend=alt.Legend(title=None, orient="top", labelLimit=240)),
        tooltip=["line", alt.Tooltip("weight:Q", format=".2f"), alt.Tooltip("mrr:Q", format=".3f")])
    rule = alt.Chart(pd.DataFrame({"x": [current]})).mark_rule(color=INK, strokeDash=[5, 4]).encode(x="x:Q")
    st.markdown(f"**{title}**")
    st.altair_chart((lines + rule).properties(height=300), width="stretch")


header("Popularity of the papers")
st.write("The citations are fictive: how many a paper receives follows a log-normal law, as for real papers. "
         "**Random**: anyone can become popular. **Realistic**: the largest numbers go to the papers that are the most cited in real life.")
draw = st.segmented_control("Citations", list(FIELDS), default="Realistic", required=True)
counts = count_citations(FIELDS[draw])

left, right = st.columns([3, 2])
with left:
    st.subheader("How the citations are spread")
    plot_distribution(counts)
with right:
    st.subheader("Most cited papers")
    top = sorted(counts.items(), key=lambda item: item[1], reverse=True)[:8]
    st.dataframe(pd.DataFrame([{"citations": count, "paper": get_papers()[i]["title"]} for i, count in top]),
                 hide_index=True, width="stretch", column_config={"citations": st.column_config.NumberColumn(width=80)})

st.subheader("Map of the corpus")
draw_map(counts, height=640)
st.caption("One point = one paper, the size = citations received. Close papers have close abstracts, the axes have no meaning. "
           "The names are papers of the test set. Move the mouse over a point to read its title.")

st.subheader("How much should popularity count?")
weights = current_weights()
current = float(weights[FACTORS.index("citations")])
if 1 - current < 1e-9:
    st.info("Turn on another method in the sidebar to see the effect of the citations.")
    st.stop()
curves = popularity_curves(tuple(weights))
left, right = st.columns(2)
with left:
    plot_curves(curves[curves["panel"] == "draw"], "Random or realistic citations", current)
with right:
    plot_curves(curves[curves["panel"] == "group"], "Who gains from it, realistic citations", current)
st.caption(f"Dashed line: current weight, {current:.2f}. The other methods share the rest, without the reranker. "
           "Too much popularity hides the less known papers, so the final weight is limited to 0.2.")
