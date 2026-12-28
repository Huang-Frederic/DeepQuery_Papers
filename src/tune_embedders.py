# is another embedding model better than BGE? alone, then in the hybrid search, same folds as tune_variants.py
# the first run embeds the chunks with each model, about one hour in total
# run from root: python src/tune_embedders.py

import gc
import os

from chunks import CHUNKS_NAME, build_chunk_index, load_chunk_index, search_vector
from evaluate import DETAILS_DIR
from hybrid import load_factors
from plots import plot_variants
from retrieval.index import load_model, load_papers
from tune_hybrid import FINAL, FINAL_NAMES
from tune_variants import load_tuning_queries, measure, swap

EMBEDDERS = {"mpnet": "sentence-transformers/all-mpnet-base-v2", "qwen": "Qwen/Qwen3-Embedding-0.6B"}
QUERY_PROMPTS = {"qwen": "Instruct: Given a question, find the AI research paper that answers it\nQuery:"}
EMBEDDERS_FILE = DETAILS_DIR + "/embedders.csv"


# the vectors of the questions are computed once, then the model leaves the memory
def load_embedder(name, queries):
    model = load_model(EMBEDDERS[name])
    index_name = f"{CHUNKS_NAME}_{name}"
    if not os.path.exists(index_name + ".faiss"):
        build_chunk_index(name=index_name, model=model)
    texts = [QUERY_PROMPTS.get(name, "") + q["query"] for q in queries]
    vectors = model.encode(texts, normalize_embeddings=True)
    index, chunks = load_chunk_index(index_name)
    return {q["id"]: vector[None, :] for q, vector in zip(queries, vectors)}, index, chunks


if __name__ == "__main__":
    papers, queries = load_papers(), load_tuning_queries()
    variants, model_names, experiments = {}, {}, {FINAL: [FINAL_NAMES]}
    for name in EMBEDDERS:
        vectors, index, chunks = load_embedder(name, queries)
        gc.collect()
        for method, top in ((f"dense_{name}", 1), (f"dense_{name}_top3", 3)):
            variants[method] = lambda q, v=vectors, i=index, c=chunks, t=top: search_vector(v[q["id"]], i, c, t)
            model_names[method] = EMBEDDERS[name]
            experiments[f"v13_{method}_replaces"] = [swap("dense", method)]
            experiments[f"v13_{method}_added"] = [FINAL_NAMES + [method]]
    factors = load_factors(load_model())
    summary = measure(queries, papers, factors, variants, experiments, "v13", EMBEDDERS_FILE, model_names)
    plot_variants(summary[1:], "embedders", "Other embedding models in the hybrid search")
