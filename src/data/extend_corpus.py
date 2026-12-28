# corpus v2: the 212 papers of corpus v1 + 816 new random papers, 17 per topic and year
# already run, the ids are frozen in eval/corpus_v2.json: a new run could change the corpus

import json
import random
import time

from fetch_arxiv import REQUEST_DELAY
from sample_corpus import THEMES, YEARS, list_ids

OLD_FILE = "eval/corpus_v1.json"
NEW_FILE = "eval/corpus_v2.json"
PAPERS_PER_YEAR = 17
SEED = 1


if __name__ == "__main__":
    with open(OLD_FILE) as f:
        corpus = json.load(f)
    known = {paper_id for ids in corpus.values() for paper_id in ids}

    rng = random.Random(SEED)
    for topic, category in THEMES.items():
        for year in YEARS:
            candidates = [i for i in list_ids(category, year) if i not in known]
            corpus[topic] += rng.sample(candidates, min(PAPERS_PER_YEAR, len(candidates)))
            print(topic, year, len(candidates), "candidates", flush=True)
            time.sleep(REQUEST_DELAY)

    with open(NEW_FILE, "w") as f:
        json.dump(corpus, f, indent=2)
    print(sum(len(ids) for ids in corpus.values()), "ids saved in", NEW_FILE)
