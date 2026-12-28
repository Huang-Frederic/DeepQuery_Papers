# automatic checks on the generated answers: citations and "I don't know"
# run from root, about 30 minutes: python src/check_answers.py <run_name> [split]

import csv
import sys

from evaluate import DETAILS_DIR, load_queries
from rag import answer, check_citations, load_rag, refused


if __name__ == "__main__":
    rag = load_rag()
    split = sys.argv[2] if len(sys.argv) > 2 else "dev"
    rows = []
    for q in load_queries(split):
        text, results, prompt_tokens = answer(q["query"], rag)
        cited, invented = check_citations(text, results)
        rows.append({
            "id": q["id"],
            "difficulty": q["difficulty"],
            "expected": " ".join(q["expected_ids"]),
            "given": " ".join(paper_id for paper_id, score in results),
            "cited": " ".join(cited),
            "invented": " ".join(invented),
            "refused": refused(text),
            "prompt_tokens": prompt_tokens,
            "answer": " ".join(text.split()),
        })
        print(q["id"], "refused" if rows[-1]["refused"] else "cited " + rows[-1]["cited"], flush=True)

    with open(f"{DETAILS_DIR}/{sys.argv[1]}.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    inside = [row for row in rows if row["expected"]]
    outside = [row for row in rows if not row["expected"]]
    answered = [row for row in inside if not row["refused"]]
    right = [row for row in answered if set(row["cited"].split()) & set(row["expected"].split())]
    print("answers with an invented id:", sum(bool(row["invented"]) for row in rows), "/", len(rows))
    print("answered:", len(answered), "/", len(inside), "queries with an expected paper")
    print("cite an expected paper:", len(right), "/", len(answered))
    print("no citation at all:", sum(not row["cited"] for row in answered), "/", len(answered))
    print("out of corpus refused:", sum(row["refused"] for row in outside), "/", len(outside))
    print("longest prompt:", max(row["prompt_tokens"] for row in rows), "tokens")
