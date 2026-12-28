# full text of every paper: HTML from ar5iv, or PDF from the public arXiv dataset when ar5iv has none
# see https://info.arxiv.org/help/bulk_data.html, arXiv blocks the scripts that take the PDFs from its site
# -> data/raw/html/ and data/raw/pdf/
# run from root, about 4 hours, can be stopped and restarted: python src/data/fetch_fulltext.py

import json
import os
import time

import requests
from requests.adapters import HTTPAdapter, Retry

from fetch_arxiv import CORPUS_FILE, USER_AGENT

HTML_URL = "https://ar5iv.labs.arxiv.org/html/"
PDF_LIST_URL = "https://storage.googleapis.com/storage/v1/b/arxiv-dataset/o"
PDF_URL = "https://storage.googleapis.com/arxiv-dataset/"
HTML_DIR = "data/raw/html"
PDF_DIR = "data/raw/pdf"
CRAWL_DELAY = 15  # asked by arxiv.org/robots.txt


def fetch_html(session, paper_id):
    response = session.get(HTML_URL + paper_id, timeout=60)
    time.sleep(CRAWL_DELAY)
    # ar5iv sometimes returns a page with 0 or 1 paragraph when it could not convert the paper
    if not response.ok or "/html/" not in response.url or response.content.count(b'class="ltx_p"') < 2:
        return False
    with open(f"{HTML_DIR}/{paper_id}.html", "wb") as f:
        f.write(response.content)
    return True


def fetch_pdf(session, paper_id):
    prefix = f"arxiv/arxiv/pdf/{paper_id[:4]}/{paper_id}v"
    files = session.get(PDF_LIST_URL, params={"prefix": prefix}, timeout=60).json().get("items", [])
    if not files:
        return False
    last = max(files, key=lambda file: int(file["name"].removeprefix(prefix).removesuffix(".pdf")))
    response = session.get(PDF_URL + last["name"], timeout=60)
    if not response.ok or not response.content.startswith(b"%PDF"):
        return False
    with open(f"{PDF_DIR}/{paper_id}.pdf", "wb") as f:
        f.write(response.content)
    return True


if __name__ == "__main__":
    with open(CORPUS_FILE) as f:
        corpus = json.load(f)
    os.makedirs(HTML_DIR, exist_ok=True)
    os.makedirs(PDF_DIR, exist_ok=True)

    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    session.mount("https://", HTTPAdapter(max_retries=Retry(total=3, backoff_factor=CRAWL_DELAY)))

    missing = []
    for paper_id in [i for ids in corpus.values() for i in ids]:
        if os.path.exists(f"{HTML_DIR}/{paper_id}.html") or os.path.exists(f"{PDF_DIR}/{paper_id}.pdf"):
            continue
        if fetch_html(session, paper_id):
            print(paper_id, "html", flush=True)
        elif fetch_pdf(session, paper_id):
            print(paper_id, "pdf", flush=True)
        else:
            missing.append(paper_id)
            print(paper_id, "MISSING", flush=True)

    print("done,", len(missing), "without full text:", missing)
