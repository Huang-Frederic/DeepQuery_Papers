# metadata of the papers listed in eval/corpus_v2.json, the ones already in papers.jsonl are kept
# run from root: python src/data/fetch_arxiv.py

import json
import os
import time
import xml.etree.ElementTree as ET

import arxiv
import requests

CORPUS_FILE = "eval/corpus_v2.json"
OUTPUT_FILE = "data/raw/papers.jsonl"

# arXiv blocks /api/query by IP when its robot detection triggers (HTTP 403),
# while the OAI-PMH endpoint keeps working. OAI-PMH is the
# harvesting path arXiv recommends, so we use it as a fallback.
# See https://arxiv.org/denied.html and https://info.arxiv.org/help/oa/index.html
OAI_URL = "https://oaipmh.arxiv.org/oai"
OAI_NS = {"arxiv": "http://arxiv.org/OAI/arXiv/", "oai": "http://www.openarchives.org/OAI/2.0/"}

# arXiv asks for one request every 3 seconds
REQUEST_DELAY = 3
API_PAGE = 100
USER_AGENT = "arxiv-corpus-builder/0.1"


def clean(text):
    # arXiv wraps titles and abstracts over several lines
    return " ".join(text.split()) if text else ""


def fetch_via_api(all_ids):
    """Metadata from the arXiv API. Raises arxiv.HTTPError if arXiv refuses."""
    # num_retries=1: retrying a 403 only renews the block
    client = arxiv.Client(delay_seconds=REQUEST_DELAY, num_retries=1)
    found = []
    for start in range(0, len(all_ids), API_PAGE):
        search = arxiv.Search(id_list=all_ids[start:start + API_PAGE])
        found += client.results(search)

    # arxiv order != ours
    results = {}
    for result in found:
        paper_id = result.get_short_id().split("v")[0]  # drop version
        results[paper_id] = {
            "title": clean(result.title),
            "abstract": clean(result.summary),
            "authors": [author.name for author in result.authors],
            "published": str(result.published.date()),
            "primary_category": result.primary_category,
            "categories": result.categories,
            "url": result.entry_id,
        }
    return results


def parse_oai_record(xml_text):
    """Pull one paper out of an OAI-PMH GetRecord response. None if absent."""
    root = ET.fromstring(xml_text)

    error = root.find("oai:error", OAI_NS)
    if error is not None:
        print("    OAI error:", error.get("code"), clean(error.text))
        return None

    meta = root.find(".//arxiv:arXiv", OAI_NS)
    if meta is None:
        return None

    def text_of(tag):
        node = meta.find("arxiv:" + tag, OAI_NS)
        return clean(node.text) if node is not None else ""

    authors = []
    for author in meta.findall("arxiv:authors/arxiv:author", OAI_NS):
        keyname = author.find("arxiv:keyname", OAI_NS)
        forenames = author.find("arxiv:forenames", OAI_NS)
        parts = [forenames, keyname]
        authors.append(" ".join(clean(p.text) for p in parts if p is not None and p.text))

    categories = text_of("categories").split()
    paper_id = text_of("id")

    return {
        "title": text_of("title"),
        "abstract": text_of("abstract"),
        "authors": authors,
        # OAI gives the date of the version it serves, which is not always v1:
        # it can differ from the API's "published". Unused by retrieval.
        "published": text_of("created"),
        "primary_category": categories[0] if categories else "",
        "categories": categories,
        "url": "https://arxiv.org/abs/" + paper_id if paper_id else "",
    }


def fetch_via_oai(all_ids):
    """Metadata from OAI-PMH, one request per paper."""
    session = requests.Session()
    session.headers.update({"user-agent": USER_AGENT})

    results = {}
    for i, paper_id in enumerate(all_ids):
        if i > 0:
            time.sleep(REQUEST_DELAY)

        params = {
            "verb": "GetRecord",
            "identifier": "oai:arXiv.org:" + paper_id,
            "metadataPrefix": "arXiv",
        }
        response = session.get(OAI_URL, params=params, timeout=60)

        # OAI-PMH uses 503 + Retry-After for flow control
        if response.status_code == 503:
            wait = int(response.headers.get("retry-after", REQUEST_DELAY))
            print("    arXiv asked us to wait", wait, "s")
            time.sleep(wait)
            response = session.get(OAI_URL, params=params, timeout=60)

        if response.status_code != 200:
            print("    HTTP", response.status_code, "for", paper_id)
            continue

        record = parse_oai_record(response.text)
        if record is not None:
            results[paper_id] = record
            print("   ", paper_id, "ok -", record["title"][:60])
    return results


def fetch_papers(corpus, known):
    all_ids = []
    for topic in corpus:
        all_ids += [paper_id for paper_id in corpus[topic] if paper_id not in known]

    print("Fetching", len(all_ids), "papers from the arXiv API...")
    try:
        results = fetch_via_api(all_ids)
    except arxiv.HTTPError as err:
        if err.status != 403:
            raise
        print()
        print("arXiv answered 403 Forbidden on /api/query.")
        print("Its robot detection blocks this IP on that endpoint (see")
        print("https://arxiv.org/denied.html). Falling back to OAI-PMH,")
        print("the harvesting endpoint arXiv recommends.")
        print()
        results = fetch_via_oai(all_ids)

    papers = []
    for topic in corpus:
        for paper_id in corpus[topic]:
            if paper_id in known:
                papers.append(known[paper_id])
                continue
            if paper_id not in results:
                print("WARNING: paper not found on arXiv:", paper_id)
                continue
            paper = {"arxiv_id": paper_id, "topic": topic}
            paper.update(results[paper_id])
            papers.append(paper)
    return papers


if __name__ == "__main__":
    with open(CORPUS_FILE) as f:
        corpus = json.load(f)
    known = {}
    if os.path.exists(OUTPUT_FILE):
        with open(OUTPUT_FILE, encoding="utf-8") as f:
            known = {paper["arxiv_id"]: paper for paper in map(json.loads, f)}
    papers = fetch_papers(corpus, known)

    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for paper in papers:
            f.write(json.dumps(paper, ensure_ascii=False) + "\n")

    print(len(papers), "papers saved in", OUTPUT_FILE)
