# fictive references between papers, added to data/raw/papers.jsonl
# the number of citations a paper receives follows a log-normal law
# run from root, after fetch_keywords.py: python src/data/make_citations.py

import json
import math
import random

PAPERS_FILE = "data/raw/papers.jsonl"
MEDIAN = 4
SIGMA = 1
SEED = 0


def date_key(paper_id):
    month, number = paper_id.split(".")
    return int(month), int(number)


def draw_references(paper_ids):
    rng = random.Random(SEED)
    by_date = sorted(paper_ids, key=date_key)
    references = {paper_id: [] for paper_id in by_date}
    capped = []
    for position, paper_id in enumerate(by_date):
        newer = by_date[position + 1:]
        wanted = round(rng.lognormvariate(math.log(MEDIAN), SIGMA))
        if wanted > len(newer):
            capped.append((paper_id, wanted, len(newer)))
        for citing in rng.sample(newer, min(wanted, len(newer))):
            references[citing].append(paper_id)
    return references, capped


if __name__ == "__main__":
    with open(PAPERS_FILE, encoding="utf-8") as f:
        papers = [json.loads(line) for line in f]

    references, capped = draw_references([paper["arxiv_id"] for paper in papers])
    for paper in papers:
        paper["references"] = references[paper["arxiv_id"]]

    with open(PAPERS_FILE, "w", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")

    print(sum(len(ids) for ids in references.values()), "citations between", len(papers), "papers")
    print(len(capped), "capped, not enough newer papers (id, wanted, possible):", capped)
