# corpus v1: the 20 papers of the test set + 192 random papers, 4 per topic and year
# already run, the ids are frozen in eval/corpus_v1.json: a new run would change the corpus

import json
import random
import time
import xml.etree.ElementTree as ET

import requests

from fetch_arxiv import OAI_NS, OAI_URL, REQUEST_DELAY, USER_AGENT

CORPUS_FILE = "eval/corpus_v1.json"
THEMES = {
    "nlp": "cs.CL",
    "rag": "cs.IR",
    "computer_vision": "cs.CV",
    "reinforcement_learning": "cs.LG",
}
YEARS = range(2013, 2025)
PAPERS_PER_YEAR = 4
SEED = 0

CORPUS_V0 = {
    "nlp": [
        "1810.04805",  # BERT
        "1802.05365",  # ELMo
        "2005.14165",  # GPT-3
        "2201.11903",  # Chain-of-Thought
        "2106.09685",  # LoRA
    ],
    "rag": [
        "2005.11401",  # RAG (Lewis et al.)
        "2407.01219",  # Best Practices in RAG
        "2004.04906",  # DPR
        "2004.12832",  # ColBERT
        "2212.10496",  # HyDE
    ],
    "computer_vision": [
        "1512.03385",  # ResNet
        "2010.11929",  # ViT
        "1506.02640",  # YOLO
        "1505.04597",  # U-Net
        "2103.00020",  # CLIP
    ],
    "reinforcement_learning": [
        "1312.5602",  # DQN
        "1712.01815",  # AlphaZero
        "1707.06347",  # PPO
        "1602.01783",  # A3C
        "1801.01290",  # SAC
    ],
}


def list_ids(category, year):
    params = {
        "verb": "ListRecords",
        "metadataPrefix": "arXiv",
        "set": "cs:cs:" + category.split(".")[1],
        "from": f"{year}-03-01",
        "until": f"{year}-05-31",
    }
    response = requests.get(OAI_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=120)
    response.raise_for_status()

    ids = []
    for meta in ET.fromstring(response.content).findall(".//arxiv:arXiv", OAI_NS):
        paper_id = meta.findtext("arxiv:id", "", OAI_NS)
        categories = meta.findtext("arxiv:categories", "", OAI_NS).split()
        if paper_id.startswith(str(year)[2:]) and categories[0] == category:
            ids.append(paper_id)
    return sorted(ids)


if __name__ == "__main__":
    rng = random.Random(SEED)
    corpus = {}
    for topic, category in THEMES.items():
        corpus[topic] = list(CORPUS_V0[topic])
        for year in YEARS:
            candidates = [i for i in list_ids(category, year) if i not in CORPUS_V0[topic]]
            corpus[topic] += rng.sample(candidates, PAPERS_PER_YEAR)
            print(topic, year, len(candidates), "candidates", flush=True)
            time.sleep(REQUEST_DELAY)

    with open(CORPUS_FILE, "w") as f:
        json.dump(corpus, f, indent=2)
    print(sum(len(ids) for ids in corpus.values()), "ids saved in", CORPUS_FILE)
