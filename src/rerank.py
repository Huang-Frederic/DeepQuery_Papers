# reranker: a model reads the question and a paper together, only for the first papers of the hybrid search
# not used by default, it does not improve the results (see tune_rerank.py)

from sentence_transformers import CrossEncoder

from chunks import text_to_embed
from retrieval.index import DEVICE, nearest

RERANKER_NAME = "cross-encoder/ms-marco-MiniLM-L6-v2"
DEPTH = 10
PASSAGES = 2


def load_reranker():
    reranker = CrossEncoder(RERANKER_NAME, device=DEVICE, max_length=512)
    # the weights of this file are not aligned in memory, torch then gives NaN or crashes on macOS: copy them
    for parameter in reranker.model.parameters():
        parameter.data = parameter.data.clone()
    return reranker


# scores of the abstract and of the 2 best passages of every paper
def read_papers(query, paper_ids, reranker, model, index, chunks, papers):
    texts = {i: [papers[i]["title"] + ". " + papers[i]["abstract"]] for i in paper_ids}
    vector = model.encode([query], normalize_embeddings=True)
    for position in nearest(index, vector, len(chunks))[1][0]:
        chunk = chunks[position]
        found = texts.get(chunk["arxiv_id"])
        if found and chunk["section"] != "Abstract" and len(found) <= PASSAGES:
            found.append(text_to_embed(chunk, papers[chunk["arxiv_id"]]["title"]))
    pairs = [(query, text) for paper_id in paper_ids for text in texts[paper_id]]
    scores = iter(reranker.predict(pairs, show_progress_bar=False).tolist())
    return {paper_id: [next(scores) for _ in texts[paper_id]] for paper_id in paper_ids}


def mean(values):
    return sum(values) / len(values)


def scale(values):
    low, high = min(values), max(values)
    return [(value - low) / (high - low) if high > low else 0 for value in values]


# weight = share of the reranker in the new score, the papers after the first ones keep their order
def rerank(results, read, weight, depth=DEPTH, merge=mean):
    first = results[:depth]
    hybrid = scale([score for _, score in first])
    reranked = scale([merge(read[paper_id]) for paper_id, _ in first])
    mixed = [(paper_id, weight * new + (1 - weight) * old)
             for (paper_id, _), old, new in zip(first, hybrid, reranked)]
    others = [(paper_id, score - first[-1][1]) for paper_id, score in results[depth:]]
    return sorted(mixed, key=lambda item: item[1], reverse=True) + others
