# fictive references between papers, added to data/raw/papers.jsonl
# the number of citations a paper receives follows a log-normal law
# references: the papers with many citations are random
# realistic_references: same law, but the largest numbers go to the papers that are really popular
# run from root, after fetch_keywords.py: python src/data/make_citations.py

import json
import math
import random

PAPERS_FILE = "data/raw/papers.jsonl"
COUNTS_FILE = "eval/real_citations.json"
MEDIAN = 4
SIGMA = 1
SEED = 0


def date_key(paper_id):
    month, number = paper_id.split(".")
    return int(month), int(number)


def draw_count(rng):
    return round(rng.lognormvariate(math.log(MEDIAN), SIGMA))


def draw_references(paper_ids, popularity=None):
    rng = random.Random(SEED)
    by_date = sorted(paper_ids, key=date_key)
    if popularity:
        counts = sorted(draw_count(rng) for _ in by_date)
        counts = dict(zip(sorted(by_date, key=popularity.get), counts))
    references = {paper_id: [] for paper_id in by_date}
    capped = []
    for position, paper_id in enumerate(by_date):
        newer = by_date[position + 1:]
        wanted = counts[paper_id] if popularity else draw_count(rng)
        if wanted > len(newer):
            capped.append((paper_id, wanted, len(newer)))
        for citing in rng.sample(newer, min(wanted, len(newer))):
            references[citing].append(paper_id)
    return references, capped


if __name__ == "__main__":
    with open(PAPERS_FILE, encoding="utf-8") as f:
        papers = [json.loads(line) for line in f]

    with open(COUNTS_FILE) as f:
        real_counts = json.load(f)

    paper_ids = [paper["arxiv_id"] for paper in papers]
    for field, popularity in (("references", None), ("realistic_references", real_counts)):
        references, capped = draw_references(paper_ids, popularity)
        for paper in papers:
            paper[field] = references[paper["arxiv_id"]]
        print(field + ":", sum(len(ids) for ids in references.values()), "citations between", len(papers), "papers")
        print(len(capped), "capped, not enough newer papers (id, wanted, possible):", capped)

    with open(PAPERS_FILE, "w", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")
