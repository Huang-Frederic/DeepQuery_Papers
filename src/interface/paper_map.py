# map of the corpus: one point per paper, close papers have close abstracts

from collections import Counter

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from interface.common import get_papers
from plot_corpus import LABELS_ON_THE_LEFT, NAMES, TOPICS, map_positions
from plots import INK

GAP = 0.07  # between two papers found, share of the size of the map
SHAPES = {"o": "circle", "s": "square", "^": "triangle-up", "D": "diamond"}


@st.cache_data(show_spinner="Drawing the map")
def get_positions():
    return {paper_id: (float(x), float(y)) for paper_id, (x, y) in map_positions().items()}


def count_citations(field="realistic_references"):
    papers = get_papers()
    received = Counter(cited for paper in papers.values() for cited in paper[field])
    return {paper_id: received[paper_id] for paper_id in papers}


# moves the papers found away from each other, so that their numbers can be read
def spread(positions, found):
    size = np.ptp(np.array(list(positions.values())), axis=0)
    moved = {paper_id: np.array(positions[paper_id]) / size for paper_id in found}
    for _ in range(50):
        for a in found:
            for b in found:
                apart = moved[a] - moved[b]
                distance = np.linalg.norm(apart)
                if a != b and distance < GAP:
                    push = apart / distance * (GAP - distance) / 2 if distance else np.array([GAP / 2, 0])
                    moved[a], moved[b] = moved[a] + push, moved[b] - push
    return positions | {paper_id: tuple(point * size) for paper_id, point in moved.items()}


# the papers found keep their color and get their rank, the others fade
def draw_map(counts, found=(), names=NAMES, height=560):
    papers, found = get_papers(), list(found)
    points = pd.DataFrame([
        {"x": x, "y": y, "title": papers[i]["title"], "arXiv": i, "citations": counts[i], "topic": TOPICS[papers[i]["topic"]][0],
         "name": names.get(i, ""), "on_the_left": NAMES.get(i) in LABELS_ON_THE_LEFT,
         "rank": found.index(i) + 1 if i in found else 0}
        for i, (x, y) in spread(get_positions(), found).items()])
    topics = [label for label, _, _ in TOPICS.values()]
    colors = alt.Scale(domain=topics, range=[color for _, color, _ in TOPICS.values()])
    shapes = alt.Scale(domain=topics, range=[SHAPES[marker] for _, _, marker in TOPICS.values()])
    base = alt.Chart(points).encode(
        x=alt.X("x:Q", axis=None, scale=alt.Scale(zero=False)), y=alt.Y("y:Q", axis=None, scale=alt.Scale(zero=False)))
    layers = [base.mark_point(filled=True, opacity=0.18 if found else 0.7, stroke="white", strokeWidth=0.5).encode(
        size=alt.Size("citations:Q", scale=alt.Scale(range=[14, 420]), legend=None),
        color=alt.Color("topic:N", scale=colors, legend=alt.Legend(title=None, orient="top", columns=2, symbolSize=140, symbolOpacity=1)),
        shape=alt.Shape("topic:N", scale=shapes),
        order=alt.Order("citations:Q", sort="descending"),
        tooltip=["title", "citations", "topic", "arXiv"])]
    if found:
        lit = base.transform_filter("datum.rank > 0")
        layers.append(lit.mark_circle(size=700, opacity=1, stroke="white", strokeWidth=2).encode(
            color=alt.Color("topic:N", scale=colors), tooltip=["rank", "title", "citations", "topic", "arXiv"]))
        layers.append(lit.mark_text(color=INK, fontSize=15, fontWeight="bold").encode(text="rank:Q"))
    else:
        style = {"fontWeight": "bold", "fontSize": 13}
        named = base.transform_filter("datum.name != ''").encode(text="name:N")
        for side, align, dx in ((named.transform_filter("!datum.on_the_left"), "left", 12), (named.transform_filter("datum.on_the_left"), "right", -12)):
            layers.append(side.mark_text(align=align, dx=dx, color="white", stroke="white", strokeWidth=5, **style))
            layers.append(side.mark_text(align=align, dx=dx, color=INK, **style))
    st.altair_chart(alt.layer(*layers).properties(height=height), width="stretch")
