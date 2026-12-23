# DeepQuery Papers

NLP 2026 course project (ESGI, A. Fouchet): a RAG over scientific papers.

## Goal

Given a natural-language question, find the most relevant paper (or the top 3) in a corpus of AI papers from arXiv, then generate an answer that cites those papers.

Long term, the corpus should cover the main domains an AI engineer needs to know.

## Approach

We work in iterations and measure every version on the same test set:

1. Corpus v0: 20 hand-picked papers (title + abstract), 5 per topic: NLP, RAG, computer vision, reinforcement learning
2. Test set v0: questions, each with the paper(s) expected to be retrieved
3. Retrieval v1: embeddings + FAISS, measured with MRR and hit@3
4. Generation v1: a local LLM (qwen2.5:7b via Ollama) answers and cites the retrieved papers
5. Failure analysis, then improvements (BM25, reranker, full-text chunking)
6. Scale up to more data

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

Generation runs locally with [Ollama](https://ollama.com). Install it, then download the model (about 5 GB):

```bash
ollama pull qwen2.5:7b
```

## Usage

```bash
python src/data/fetch_arxiv.py  # papers of eval/corpus_v1.json -> data/raw/papers.jsonl
python src/data/fetch_keywords.py  # adds the OpenAlex keywords
python src/retrieval/index.py   # embeddings + FAISS index -> data/index/
python src/data/make_citations.py  # adds fictive citations between papers (log-normal)
python src/data/fetch_fulltext.py  # full texts from ar5iv or PDF, about 1 hour -> data/raw/html/ and pdf/
python src/chunks.py            # full texts cut in chunks + FAISS index -> data/index/
python src/evaluate.py <run_name> ["notes"]  # MRR, hit@1, hit@3 -> reports/runs.csv
python src/plot_corpus.py       # citation distribution and map of the papers
python src/tune_hybrid.py      # weights of the hybrid search -> eval/hybrid_weights.json
python src/benchmark.py         # every method on the test set + charts -> reports/figures/
python src/rag.py "your question"  # top 3 papers + generated answer
```

Run every command from the project root. Each evaluation adds one line to `reports/runs.csv` (parameters + scores) and writes per-query details in `reports/details/<run_name>.csv`. Progress and failures are logged in `reports/journal.md`.

## Data

arXiv metadata (titles, abstracts, authors) and OpenAlex keywords are released under CC0. The `data/` folder is not versioned: the scripts regenerate it.
