# DeepQuery Papers

NLP 2026 course project (ESGI, A. Fouchet): a RAG over scientific papers.

## Goal

Given a natural-language question, find the most relevant paper (or the top 3) in a corpus of AI papers from arXiv, then generate an answer that cites those papers.

Long term, the corpus should cover the main domains an AI engineer needs to know.

## How it works

1. **Corpus**: 212 arXiv papers (NLP, RAG, computer vision, reinforcement learning), full text cut into 6554 chunks
2. **Search**: weighted sum of BGE embeddings + FAISS, BM25 on the full text, BM25 on abstract + keywords, and fictive citations. The weights are tuned with a cross-validation.
3. **Answer**: a local LLM (qwen2.5:7b with Ollama) answers from the best passages of the top 3 papers and cites them. The cited ids are checked.

## Results

On 27 questions, MRR = 1 when the right paper is always first:

| Method | MRR |
|---|---|
| Random ranking | 0.032 |
| BGE on title + abstract | 0.658 |
| BGE on the full text | 0.831 |
| Hybrid, cross-validated (mean of 20 splits) | 0.839 |

The full text makes the difference. The hybrid is not proven better than BGE alone. Details, charts and failures: [progress report](reports/report.md).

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
python src/tune_hybrid.py       # weights of the hybrid search -> eval/hybrid_weights.json
python src/tune_threshold.py    # threshold of the hybrid search, to copy in src/hybrid.py
python src/tune_rerank.py       # is a reranker useful?
python src/data/make_hyde.py    # HyDE passages written by the local model, about 5 minutes -> eval/hyde.json
python src/chunks.py 120 25     # other chunk sizes to compare, also with 350 50, about 10 minutes each
python src/tune_variants.py     # are the other methods of the course useful?
python src/tune_embedders.py    # is another embedding model better than BGE? 1.6 GB to download, about 1 hour
python src/benchmark.py         # every method on the test set + charts -> reports/figures/
python src/rag.py "your question"  # up to 3 papers + generated answer
streamlit run src/app.py        # interface: ask a question, project history, compare the methods, popularity
python src/check_answers.py     # answers to the test set + citation checks, about 10 minutes
```

Run every command from the project root. Each evaluation adds one line to `reports/runs.csv` (parameters + scores) and writes per-query details in `reports/details/<run_name>.csv`. Progress and failures are logged in `reports/journal.md`.

## Data

arXiv metadata (titles, abstracts, authors) and OpenAlex keywords are released under CC0. The `data/` folder is not versioned: the scripts regenerate it.
