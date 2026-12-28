# page 2: the project step by step, read from reports/timeline.md

import re

import altair as alt
import pandas as pd
import streamlit as st

from plots import COLORS, MUTED
from timeline import FINAL_STEPS, NEW_STEPS, OLD_STEPS, V1_FILES, V2_FILES, V2_STEPS, read, tuned_scores

TIMELINE_FILE = "reports/timeline.md"
FIRST_SET, NEW_SET, MORE_PAPERS, FINAL_SET = "27 questions", "57 questions, 212 papers", "57 questions, 1028 papers", "30 final questions, 1028 papers"
SOURCES = [
    (FIRST_SET, "v0", OLD_STEPS, ["reports/details/tuning.csv"], ["v1_baseline", "v2_abstract", "v3_chunks", "v7_hybrid"]),
    (NEW_SET, "v1", NEW_STEPS, V1_FILES, ["v2_abstract", "v3_chunks", "v7_hybrid", "v9_realistic_citations", "v10_limits", "v10_plus_lsa"]),
    (MORE_PAPERS, "v2", V2_STEPS, V2_FILES, ["v16_same_weights", "v10_top3_instead"]),
    (FINAL_SET, "v2", FINAL_STEPS, V2_FILES, ["final_hybrid"]),
]


# number, title and text of every step
@st.cache_data
def load_steps():
    with open(TIMELINE_FILE, encoding="utf-8") as f:
        parts = re.split(r"^## Step (\d+) - (.+)$", f.read(), flags=re.MULTILINE)
    return {int(number): (title, text.strip()) for number, title, text in zip(parts[1::3], parts[2::3], parts[3::3])}


@st.cache_data
def load_points():
    points = []
    for questions, test_set, steps, files, kept in SOURCES:
        runs = {row["run"]: float(row["mrr"]) for row in read("reports/runs.csv") if test_set in row["test_set"]}
        tuning = [row for path in files for row in read(path)]
        tuned = {row["run"] for row in tuning}
        for run, label in steps:
            step, name = label.split(". ", 1)
            validation, training = tuned_scores(tuning, run) if run in tuned else (runs[run], None)
            points.append({"step": int(step), "method": name, "questions": questions, "validation": validation,
                           "training": training, "kept": "kept" if run in kept else "tested, not kept"})
    return pd.DataFrame(points)


def plot_progress(points, step):
    scale = alt.Scale(domain=[FIRST_SET, NEW_SET, MORE_PAPERS, FINAL_SET], range=[MUTED, *COLORS[:3]])
    base = alt.Chart(points).encode(
        x=alt.X("step:Q", title="step", scale=alt.Scale(domain=[0.5, max(load_steps()) + 0.5]),
                axis=alt.Axis(values=list(load_steps()), format="d", grid=False)),
        y=alt.Y("validation:Q", title="MRR", scale=alt.Scale(domain=[0.6, 1]), axis=alt.Axis(values=[0.6, 0.7, 0.8, 0.9, 1])),
        color=alt.Color("questions:N", scale=scale, legend=alt.Legend(title=None, orient="top", labelLimit=300)),
        tooltip=["method", "questions", alt.Tooltip("validation:Q", format=".3f"), alt.Tooltip("training:Q", format=".3f"), "kept"])
    here = alt.Chart(pd.DataFrame({"start": [step - 0.4], "end": [step + 0.4]})).mark_rect(color="#e4eefb").encode(
        x="start:Q", x2="end:Q")
    line = base.transform_filter("datum.kept == 'kept'").mark_line(strokeWidth=2.5)
    marks = base.mark_point(size=90, strokeWidth=2, opacity=1).encode(
        fill=alt.condition("datum.kept == 'kept'", alt.Color("questions:N", scale=scale), alt.value("white")))
    st.altair_chart((here + line + marks).properties(height=280), width="stretch")
    st.caption("Full points: the system at this step. Empty points: methods tested and not kept. "
               "The lines cannot be compared: the questions change after step 7, the corpus at step 16, the questions again at step 18.")


def show_scores(points):
    rows = points.to_dict("records")
    for start in range(0, len(rows), 4):
        for column, row in zip(st.columns(4), rows[start:start + 4]):
            training = "" if pd.isna(row["training"]) else f", {row['training']:.3f} in training"
            column.metric(row["method"], f"{row['validation']:.3f}", help=f"MRR on {row['questions']}{training}")
            column.caption(row["questions"] + training)


def show_text(text):
    for part in re.split(r"(!\[.*?\]\(.*?\))", text):
        image = re.match(r"!\[(.*?)\]\((.*?)\)", part)
        if image:
            st.image("reports/" + image[2], width=820)
        elif part.strip():
            st.markdown(part)


def move(change):
    st.session_state["step"] += change


steps, points = load_steps(), load_points()
step = st.session_state["step"]
st.title("How the project was built", anchor=False)
plot_progress(points, step)

left, middle, right = st.columns([1, 6, 1], vertical_alignment="center")
left.button("Previous", on_click=move, args=(-1,), disabled=step == min(steps), icon=":material/arrow_back:", width="stretch")
with middle.container(horizontal_alignment="center"):
    st.segmented_control("Step", list(steps), key="step", required=True, label_visibility="collapsed")
right.button("Next", on_click=move, args=(1,), disabled=step == max(steps), icon=":material/arrow_forward:", width="stretch")

title, text = steps[step]
st.header(f"{step}. {title}", anchor=False)
show_scores(points[points["step"] == step])
show_text(text)
