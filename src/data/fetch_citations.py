# real number of citations of every paper, from OpenAlex, only used to rank the papers by popularity
# the counts change every day, so they are frozen in eval/real_citations.json: only the new papers are asked
# run from root, after fetch_arxiv.py: python src/data/fetch_citations.py

import json
import time

import requests
from requests.adapters import HTTPAdapter, Retry

from fetch_arxiv import OUTPUT_FILE
from fetch_keywords import URL

COUNTS_FILE = "eval/real_citations.json"


if __name__ == "__main__":
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        paper_ids = [json.loads(line)["arxiv_id"] for line in f]

    session = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    with open(COUNTS_FILE) as f:
        counts = json.load(f)
    unknown = []
    for paper_id in paper_ids:
        if paper_id in counts:
            continue
        response = session.get(URL + paper_id, params={"select": "cited_by_count"}, timeout=10)
        if response.status_code == 404:
            unknown.append(paper_id)
            counts[paper_id] = 0
            continue
        response.raise_for_status()
        counts[paper_id] = response.json()["cited_by_count"]
        time.sleep(0.1)

    with open(COUNTS_FILE, "w") as f:
        json.dump(counts, f, indent=2)
        f.write("\n")
    print(len(counts), "papers, most cited:", max(counts, key=counts.get), "- not in OpenAlex, set to 0:", unknown)
