# adds the OpenAlex keywords to data/raw/papers.jsonl, for the papers that do not have them yet
# run from root, after fetch_arxiv.py: python src/data/fetch_keywords.py

import json
import time

import requests
from requests.adapters import HTTPAdapter, Retry

from fetch_arxiv import OUTPUT_FILE

URL = "https://api.openalex.org/works/doi:10.48550/arxiv."


def fetch_keywords(session, paper_id):
    response = session.get(URL + paper_id, params={"select": "keywords"}, timeout=10)
    if response.status_code == 404:
        return []
    response.raise_for_status()
    return [keyword["display_name"] for keyword in response.json()["keywords"]]


if __name__ == "__main__":
    with open(OUTPUT_FILE, encoding="utf-8") as f:
        papers = [json.loads(line) for line in f]

    session = requests.Session()
    retries = Retry(total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503])
    session.mount("https://", HTTPAdapter(max_retries=retries))
    for paper in papers:
        if "keywords" in paper:
            continue
        paper["keywords"] = fetch_keywords(session, paper["arxiv_id"])
        time.sleep(0.1)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")

    missing = [paper["arxiv_id"] for paper in papers if not paper["keywords"]]
    print(len(papers) - len(missing), "papers with keywords,", len(missing), "without:", missing)
