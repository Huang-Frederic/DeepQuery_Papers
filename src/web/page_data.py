# data of the map and of the pages History, Methods and Popularity

import html
import os
import re
from collections import Counter
from functools import cache
from math import log, log1p

import numpy as np
from scipy.spatial import cKDTree

from evaluate import RUNS_FILE
from hybrid import FACTORS, scale
from plot_corpus import LABELS_ON_THE_LEFT, NAMES, TOPICS, lognormal_cdf, map_positions
from timeline import FINAL_STEPS, NEW_STEPS, OLD_STEPS, V1_FILES, V2_FILES, V2_STEPS, read, tuned_scores
from tune_hybrid import GROUPS, citation_curve
from web.engine import best_settings, get_questions, get_rag, score_test_set, weight_vector

HIDDEN_NAMES = {"PPO", "A3C", "ViT", "ResNet", "GPT-3", "LoRA", "ELMo", "DPR", "RAG best practices"}  # too close to the others
MAP_SIZE, GAP = 612, 1.2  # pixels
CITATIONS = {"realistic": "realistic_references", "random": "references"}
STEPS = np.linspace(0, 0.5, 11)
BIN = 3

TIMELINE_FILE = "reports/timeline.md"
STEP_SOURCES = [
    ("27 questions", "v0", OLD_STEPS, ["reports/details/tuning.csv"], {"v1_baseline", "v2_abstract", "v3_chunks", "v7_hybrid"}),
    ("57 questions, 212 papers", "v1", NEW_STEPS, V1_FILES,
     {"v2_abstract", "v3_chunks", "v7_hybrid", "v9_realistic_citations", "v10_limits", "v10_plus_lsa"}),
    ("57 questions, 1028 papers", "v2", V2_STEPS, V2_FILES, {"v16_same_weights", "v10_top3_instead"}),
    ("30 final questions, 1028 papers", "v2", FINAL_STEPS, V2_FILES, {"final_hybrid"}),
]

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
ALWAYS_SHOWN = {"v2_abstract", "v3_chunks", "v6_bm25_chunks", "v10_lsa", "v10_plus_lsa", "v10_top3_instead"}
CORPORA = [("1028 papers", "v2", V2_FILES, "v10_top3_instead"), ("212 papers", "v1", V1_FILES, "v10_plus_lsa")]
TYPES = ["direct", "paraphrase", "confusable", "acronym"]


def count_citations(field):
    papers = get_rag()["papers"]
    received = Counter(cited for paper in papers.values() for cited in paper[field])
    return [received[paper_id] for paper_id in papers]


# close papers have close abstracts, between 0 and 1
@cache
def raw_positions():
    positions = map_positions()
    points = np.array([positions[paper_id] for paper_id in get_rag()["papers"]], dtype=float)
    points = (points - points.min(axis=0)) / np.ptp(points, axis=0)
    points[:, 1] = 1 - points[:, 1]
    return points


# pushes the points away from each other until they do not overlap
def spread(points, radius):
    start = points * MAP_SIZE
    moved = start.copy()
    for _ in range(400):
        pairs = cKDTree(moved).query_pairs(2 * radius.max() + GAP, output_type="ndarray")
        apart = moved[pairs[:, 0]] - moved[pairs[:, 1]]
        distance = np.linalg.norm(apart, axis=1) + 1e-6
        overlap = radius[pairs[:, 0]] + radius[pairs[:, 1]] + GAP - distance
        close = overlap > 0
        if not close.any():
            break
        push = apart[close] / distance[close, None] * overlap[close, None] / 4
        np.add.at(moved, pairs[close, 0], push)
        np.add.at(moved, pairs[close, 1], -push)
        moved += (start - moved) * 0.004
    return (moved - moved.min(axis=0)) / np.ptp(moved, axis=0)


def draw_points(field):
    citations = count_citations(field)
    radius = 2.1 + 1.12 * np.sqrt(citations)
    return {"citations": citations, "radius": radius.round(2).tolist(),
            "points": spread(raw_positions(), radius).round(4).tolist()}


def clean_title(title):
    return " ".join(title.replace(r"$\mathbf{(N,K)}$", "(N,K)").replace("$", "").split())


@cache
def corpus():
    topics = list(TOPICS)
    papers = get_rag()["papers"].values()
    return {
        "papers": [{"id": p["arxiv_id"], "title": clean_title(p["title"]), "topic": topics.index(p["topic"]),
                    "by": p["authors"][0] + (" et al." if len(p["authors"]) > 1 else "") + ", " + p["published"][:4]}
                   for p in papers],
        "names": [{"id": i, "name": name, "left": name in LABELS_ON_THE_LEFT}
                  for i, name in NAMES.items() if name not in HIDDEN_NAMES],
        "map": draw_points(CITATIONS["realistic"]),
    }


def inline(text):
    return re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", html.escape(text, quote=False)).replace("`", "")


def list_to_html(lines):
    rows = ""
    for line in lines:
        label, text = re.match(r"- (?:\*\*(.+?)\*\*:? ?)?(.*)", line).groups()
        text = text[:1].upper() + text[1:] if label else text
        rows += f"<div><dt>{inline(label or '')}</dt><dd>{inline(text)}</dd></div>"
    return f"<dl>{rows}</dl>"


def table_to_html(lines):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    head = "".join(f'<th scope="col">{inline(cell)}</th>' for cell in rows[0])
    body = ""
    for row in rows[2:]:
        best = ' class="best"' if any("**" in cell for cell in row) else ""
        body += f"<tr{best}>" + "".join(f"<td>{inline(cell.replace('**', ''))}</td>" for cell in row) + "</tr>"
    return f'<div class="wide"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


# the timeline only uses lists, tables, images and paragraphs, the commits go to the end
def to_html(text):
    page = ""
    commits = re.search(r"^- \*\*(Commits?)\*\*: (.+)$", text, flags=re.MULTILINE)
    if commits:
        text = text.replace(commits[0], "")
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = block.strip().split("\n")
        if lines[0].startswith("- "):
            page += list_to_html(lines)
        elif lines[0].startswith("|"):
            page += table_to_html(lines)
        elif not lines[0].startswith("!["):
            page += f"<p>{inline(block)}</p>"
    return page + (f'<p class="small muted">{commits[1]} {inline(commits[2])}</p>' if commits else "")


def step_scores():
    scores = []
    for questions, test_set, steps, files, kept in STEP_SOURCES:
        runs = {row["run"]: float(row["mrr"]) for row in read(RUNS_FILE) if test_set in row["test_set"]}
        tuning = [row for path in files for row in read(path)]
        tuned = {row["run"] for row in tuning}
        for run, label in steps:
            step, method = label.split(". ", 1)
            mrr = tuned_scores(tuning, run)[0] if run in tuned else runs[run]
            scores.append({"step": int(step), "method": method, "questions": questions, "mrr": mrr, "kept": run in kept})
    return scores


@cache
def history():
    with open(TIMELINE_FILE, encoding="utf-8") as f:
        parts = re.split(r"^## Step (\d+) - (.+)$", f.read(), flags=re.MULTILINE)
    steps = [{"number": int(number), "title": title, "html": to_html(text)}
             for number, title, text in zip(parts[1::3], parts[2::3], parts[3::3])]
    return {"steps": steps, "scores": step_scores()}


def load_runs(test_set, files, kept):
    last = {row["run"]: row for row in read(RUNS_FILE) if test_set in row["test_set"] and row["run"] in RUNS}
    tuning = [row for path in files if os.path.exists(path) for row in read(path)]
    tuned = {row["run"] for row in tuning}
    runs = []
    for run, row in last.items():
        validation, training = tuned_scores(tuning, run) if run in tuned else (float(row["mrr"]), None)
        ranks = {r["id"]: int(r["rank"]) for r in read(f"reports/details/test_set_{test_set}/{run}.csv")}
        runs.append({"name": RUNS[run], "validation": validation, "training": training, "kept": run == kept,
                     "always": run in ALWAYS_SHOWN, "ranks": ranks,
                     **{name: float(row[name]) for name in ("hit1", "hit3", "recall3")},
                     "types": {name: float(row["mrr_" + name]) for name in TYPES}})
    return sorted(runs, key=lambda run: run["validation"], reverse=True)


# the questions go from the easiest to the hardest for the methods always shown
def sort_questions(runs):
    shown = [run["ranks"] for run in runs if run["always"]]
    order = sorted(shown[0], key=lambda i: (sum(log(ranks[i]) for ranks in shown), i))
    for run in runs:
        run["ranks"] = [run["ranks"][i] for i in order]
    return order


@cache
def methods():
    questions = {q["id"]: q["query"] for q in get_questions()}
    corpora = []
    for name, test_set, files, kept in CORPORA:
        runs = load_runs(test_set, files, kept)
        corpora.append({"name": name, "questions": [questions[i] for i in sort_questions(runs)], "runs": runs})
    final = {row["run"]: row for row in read(RUNS_FILE) if row["run"].startswith("final_")}
    return {"corpora": corpora, "final": {name: float(final["final_" + name]["mrr"]) for name in ("hybrid", "dense", "bm25")},
            "final_questions": int(final["final_hybrid"]["n"])}


@cache
def citation_curves():
    papers, weights = list(get_rag()["papers"]), weight_vector(best_settings())
    column = FACTORS.index("citations")
    queries = [q for q in get_questions() if q["expected_ids"]]
    realistic = score_test_set()
    random = {i: matrix.copy() for i, matrix in realistic.items()}
    for matrix in random.values():
        matrix[:, column] = scale(np.array([log1p(count) for count in count_citations(CITATIONS["random"])]))

    def curve(questions, scores):
        return citation_curve(questions, scores, weights, STEPS, papers).tolist()

    return {
        "weights": STEPS.tolist(), "current": float(weights[column]),
        "draws": {"realistic": curve(queries, realistic), "random": curve(queries, random)},
        "groups": {origin: curve([q for q in queries if q["origin"] == origin], realistic) for origin in GROUPS},
    }


def distribution(citations):
    starts = range(0, max(citations) + BIN, BIN)
    return {
        "papers": [sum(start <= count < start + BIN for count in citations) for start in starts],
        "law": [len(citations) * (lognormal_cdf(start + BIN) - lognormal_cdf(start)) for start in starts],
        "share": sum(sorted(citations, reverse=True)[:round(len(citations) / 10)]) / sum(citations),
    }


@cache
def popularity():
    maps = {name: draw_points(field) for name, field in CITATIONS.items()}
    return {"maps": maps, "distributions": {name: distribution(drawn["citations"]) for name, drawn in maps.items()},
            "bin": BIN}
