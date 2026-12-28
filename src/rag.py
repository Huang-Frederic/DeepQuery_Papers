# rag v3: best papers with the hybrid search, up to 3, answer from their best passages with a local llm (ollama)
# run from root: python src/rag.py "your question"

import re
import sys

import ollama

from chunks import best_passages, load_chunk_index
from hybrid import keep_best, load_factors, load_weights, search_hybrid
from retrieval.index import load_model, load_papers

LLM_NAME = "qwen2.5:7b"
PASSAGES = 2

SYSTEM_PROMPT = """You are a research assistant for AI papers.
Answer the question using only the papers given below.
Cite every paper you use with its arXiv id in square brackets, like [1810.04805].
If the papers answer only a part of the question, give this part, then say what is missing.
If no paper is about the subject of the question, reply exactly: I don't know.
Keep the answer short (5 sentences max)."""

SIMILAR_PROMPT = """You are a research assistant for AI papers.
The user gives the abstract of a paper, called "your paper", and looks for similar papers.
For each paper below, say in one sentence what it has in common with your paper and how it differs.
If the link is weak, say it. Cite every paper below with its arXiv id in square brackets, like [1810.04805].
Never give an id to your paper."""

ABSTRACT_WORDS = 80  # a longer text without a question mark is a pasted abstract


def load_rag():
    model = load_model()
    index, chunks = load_chunk_index()
    return {
        "model": model,
        "index": index,
        "chunks": chunks,
        "papers": {paper["arxiv_id"]: paper for paper in load_papers()},
        "factors": load_factors(model),
        "weights": load_weights(),
    }


def is_abstract(query):
    return len(query.split()) >= ABSTRACT_WORDS and "?" not in query


def build_prompt(query, papers):
    text = "Papers:\n\n"
    for paper, passages in papers:
        text += "[" + paper["arxiv_id"] + "] " + paper["title"] + "\n"
        text += "Abstract: " + " ".join(paper["abstract"].split()) + "\n"
        for passage in passages:
            text += passage["section"] + ": " + passage["text"] + "\n"
        text += "\n"
    return text + ("Abstract of the user: " if is_abstract(query) else "Question: ") + query


def read_passages(query, results, rag):
    papers = []
    for paper_id, score in results:
        passages = best_passages(query, rag["model"], rag["index"], rag["chunks"], paper_id, PASSAGES)
        papers.append((rag["papers"][paper_id], passages))
    return papers


def call_llm(query, papers, stream=False):
    return ollama.chat(
        model=LLM_NAME,
        messages=[
            {"role": "system", "content": SIMILAR_PROMPT if is_abstract(query) else SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(query, papers)},
        ],
        options={"temperature": 0, "seed": 0, "num_ctx": 8192},  # default ctx may cut the prompt
        stream=stream,
    )


def ask_llm(query, papers):
    response = call_llm(query, papers)
    return response["message"]["content"], response["prompt_eval_count"]


def answer(query, rag):
    results = keep_best(search_hybrid(query, rag["factors"], rag["weights"], list(rag["papers"])))
    text, prompt_tokens = ask_llm(query, read_passages(query, results, rag))
    return text, results, prompt_tokens


def refused(text):
    return text.strip().lower().replace("’", "'").startswith("i don't know")


def check_citations(text, results):
    cited = set(re.findall(r"\d{4}\.\d{4,5}", text))
    given = {paper_id for paper_id, score in results}
    return sorted(cited & given), sorted(cited - given)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('usage: python src/rag.py "your question"')
        sys.exit(1)
    query = sys.argv[1]

    rag = load_rag()
    text, results, _ = answer(query, rag)
    cited, invented = check_citations(text, results)

    print("retrieved:")
    for paper_id, score in results:
        print(" ", paper_id, round(score, 3), rag["papers"][paper_id]["title"])
    print("\n" + text)
    print("\ncited:", ", ".join(cited) or "none")
    if invented:
        print("WARNING, cited but not given to the model:", ", ".join(invented))
