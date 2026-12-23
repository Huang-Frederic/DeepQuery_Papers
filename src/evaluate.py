# retrieval eval on the test set: MRR, hit@1, hit@3
# run from root, after building the index: python src/evaluate.py <run_name> ["notes"]
# 1 line per run in reports/runs.csv, per-query details in reports/details/

import csv
import json
import os
import sys
from datetime import datetime

from retrieval.index import MODEL_NAME, QUERY_INSTRUCTION, load_index, load_model, search

TEST_FILE = "eval/test_set_v0.jsonl"
RUNS_FILE = "reports/runs.csv"
DETAILS_DIR = "reports/details"

GROUPS = [
    ("intent", "problem"),
    ("intent", "topic"),
    ("intent", "similar_paper"),
    ("difficulty", "direct"),
    ("difficulty", "paraphrase"),
    ("difficulty", "acronym"),
    ("difficulty", "confusable"),
]


def load_queries():
    with open(TEST_FILE, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def recall_at(ranked_ids, expected_ids, k):
    found = len(set(ranked_ids[:k]) & set(expected_ids))
    return found / min(k, len(expected_ids))


def out_of_corpus_scores(queries, search_fn):
    return [search_fn(q["query"])[0][1] for q in queries if not q["expected_ids"]]


def rank_queries(queries, search_fn):
    rows = []
    for q in queries:
        if not q["expected_ids"]:
            continue

        results = search_fn(q["query"])
        ranked_ids = [paper_id for paper_id, score in results]
        rank = min(ranked_ids.index(paper_id) for paper_id in q["expected_ids"]) + 1

        rows.append({
            "id": q["id"],
            "intent": q["intent"],
            "difficulty": q["difficulty"],
            "rank": rank,
            "recall3": round(recall_at(ranked_ids, q["expected_ids"], 3), 3),
            "expected": " ".join(q["expected_ids"]),
            "top3": " ".join(ranked_ids[:3]),
            "top1_score": round(results[0][1], 3),
        })
    return rows


def hit_at(rows, k):
    return sum(1 for row in rows if row["rank"] <= k) / len(rows)


def mean_reciprocal_rank(rows):
    return sum(1 / row["rank"] for row in rows) / len(rows)


def print_scores(name, rows):
    mrr, hit1, hit3 = mean_reciprocal_rank(rows), hit_at(rows, 1), hit_at(rows, 3)
    print(f"{name:<24} n={len(rows):<3} MRR={mrr:.3f}  hit@1={hit1:.2f}  hit@3={hit3:.2f}")
    return round(mrr, 3), round(hit1, 2), round(hit3, 2)


def already_logged(run):
    if not os.path.exists(RUNS_FILE):
        return False
    ignored = ("date", "notes")
    with open(RUNS_FILE, newline="", encoding="utf-8") as f:
        for old in csv.DictReader(f):
            if all(old[key] == str(value) for key, value in run.items() if key not in ignored):
                return True
    return False


def save_run(run_name, rows, model_name, instruction, papers, notes=""):
    run = {
        "date": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "run": run_name,
        "model": model_name,
        "instruction": instruction or "none",
        "test_set": TEST_FILE,
        "papers": papers,
        "notes": notes,
        "n": len(rows),
    }
    run["mrr"], run["hit1"], run["hit3"] = print_scores("all", rows)
    run["recall3"] = round(sum(row["recall3"] for row in rows) / len(rows), 2)
    print(f"recall@3={run['recall3']:.2f}")
    for field, value in GROUPS:
        group = [row for row in rows if row[field] == value]
        run["mrr_" + value] = print_scores(field + "=" + value, group)[0]

    os.makedirs(DETAILS_DIR, exist_ok=True)
    with open(DETAILS_DIR + "/" + run_name + ".csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    if already_logged(run):
        print("same run already in", RUNS_FILE)
        return

    new_file = not os.path.exists(RUNS_FILE)
    with open(RUNS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(run.keys()), lineterminator="\n")
        if new_file:
            writer.writeheader()
        writer.writerow(run)
    print("run saved in", RUNS_FILE)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python src/evaluate.py <run_name> [notes]")
        sys.exit(1)
    run_name = sys.argv[1]
    notes = sys.argv[2] if len(sys.argv) > 2 else ""

    model = load_model()
    index, ids = load_index()
    rows = rank_queries(load_queries(), lambda query: search(query, model, index, ids, k=len(ids)))
    save_run(run_name, rows, MODEL_NAME, QUERY_INSTRUCTION, len(ids), notes)
