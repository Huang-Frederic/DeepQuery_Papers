# retrieval v1: bge embeddings + faiss
# build: python src/retrieval/index.py (from root)
# rebuild if model or corpus changes

import json
import os

# IMPORTANT: torch and sentence-transformers must be imported BEFORE faiss.
# faiss-cpu ships faiss/.dylibs/libomp.dylib and torch ships torch/lib/libomp.dylib.
# Importing faiss first loads both OpenMP runtimes in the process and
# model.encode() then dies with SIGSEGV on macOS. Keep this order, and do not
# let an import sorter move faiss above these two lines.
import torch
from sentence_transformers import SentenceTransformer

import faiss

PAPERS_FILE = "data/raw/papers.jsonl"
INDEX_DIR = "data/index"
MODEL_NAME = "BAAI/bge-base-en-v1.5"
QUERY_INSTRUCTION = ""  # bge query prefix, empty = none


def pick_device():
    """Device for the embedding model.

    MPS is skipped on purpose: with torch 2.15 on macOS 14 even a plain
    nn.Linear aborts with
        -[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector
    Set DEEPQUERY_DEVICE=mps to try it again after upgrading macOS or torch.
    """
    forced = os.environ.get("DEEPQUERY_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


DEVICE = pick_device()


def load_model(name=MODEL_NAME):
    # single place where the model is built, so every script gets the same device
    # float32: some models are saved in bfloat16, 600 times slower on an M1 processor
    # use_cache: only useful to generate text, with Qwen3 it takes up to 11 GB
    return SentenceTransformer(name, device=DEVICE, model_kwargs={"dtype": torch.float32},
                               config_kwargs={"use_cache": False})


# above 10,000 vectors, faiss with several threads crashes next to torch on macOS
# set before every search: it only counts for the current thread, and Streamlit changes thread all the time
def nearest(index, vectors, k):
    faiss.omp_set_num_threads(1)
    return index.search(vectors, k)


def load_papers():
    papers = []
    with open(PAPERS_FILE, encoding="utf-8") as f:
        for line in f:
            papers.append(json.loads(line))
    return papers


def build_index():
    papers = load_papers()
    texts = []
    for paper in papers:
        texts.append(paper["title"] + ". " + paper["abstract"])

    model = load_model()
    vectors = model.encode(texts, normalize_embeddings=True)

    # normalized vectors: inner product = cosine
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, INDEX_DIR + "/papers.faiss")
    with open(INDEX_DIR + "/ids.json", "w") as f:
        json.dump([paper["arxiv_id"] for paper in papers], f)

    print(len(papers), "papers indexed on", DEVICE)


def load_index():
    index = faiss.read_index(INDEX_DIR + "/papers.faiss")
    with open(INDEX_DIR + "/ids.json") as f:
        ids = json.load(f)
    return index, ids


def search(query, model, index, ids, k=3):
    vector = model.encode([QUERY_INSTRUCTION + query], normalize_embeddings=True)
    scores, positions = nearest(index, vector, k)

    results = []
    for score, pos in zip(scores[0], positions[0]):
        results.append((ids[pos], float(score)))
    return results


if __name__ == "__main__":
    build_index()
