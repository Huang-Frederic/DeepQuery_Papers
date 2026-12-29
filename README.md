# DeepQuery Papers

NLP 2026 course project (ESGI, A. Fouchet): a RAG over scientific papers.

## Goal

Given a natural-language question, find the most relevant paper (or the top 3) in a corpus of AI papers from arXiv, then generate an answer that cites those papers.

Long term, the corpus should cover the main domains an AI engineer needs to know.

## How it works

1. **Corpus**: 1028 arXiv papers (NLP, RAG, computer vision, machine learning), full text cut into 31,802 chunks
2. **Search**: weighted sum of BGE embeddings + FAISS (0.7), BM25 on the full text (0.1), BM25 on abstract + keywords (0.1) and popularity from fictive citations (0.1). The weights are tuned with a cross-validation.
3. **Answer**: a local LLM (qwen2.5:7b with Ollama) answers from the best passages of 1 to 3 papers and cites them. The cited ids are checked.
4. **Interface**: a local web page to ask a question, switch the methods on or off, compare them and read the project step by step

## Results

30 questions never used to choose a method or a weight, measured once at the end. MRR = 1 when the right paper is always first:

| Method | MRR | right paper first | in the 3 first |
|---|---|---|---|
| BM25 (keywords) | 0.735 | 63% | 80% |
| BGE (embeddings) | 0.827 | 73% | 90% |
| **Final mix** | **0.890** | **83%** | **93%** |

![Final measure](reports/figures/test_set_v2/final.png)

The cross-validation on the 57 other questions had given 0.888. There, the gain on BGE alone is proven (+0.099, 95% interval 0.033 to 0.167). On the 30 final questions it is smaller and not proven (+0.063, -0.030 to 0.165).

The answers on these questions: 27 out of 30 answered, 26 of them cite an expected paper, no invented citation, and the 4 questions without an answer in the corpus are refused.

A reranker, HyDE, other chunk sizes and larger embedding models were also tested, without any proven gain. More: [report](reports/report.md), [project step by step](reports/timeline.md), [journal](reports/journal.md).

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
python src/data/fetch_arxiv.py  # papers of eval/corpus_v2.json -> data/raw/papers.jsonl
python src/data/fetch_keywords.py  # adds the OpenAlex keywords
python src/retrieval/index.py   # embeddings + FAISS index -> data/index/
python src/data/make_citations.py  # adds fictive citations between papers (log-normal)
python src/data/fetch_fulltext.py  # full texts from ar5iv or PDF, about 4 hours -> data/raw/html/ and pdf/
python src/chunks.py            # full texts cut in chunks + FAISS index, about 40 minutes -> data/index/
python src/evaluate.py <run_name> ["notes"]  # MRR, hit@1, hit@3 -> reports/runs.csv
python src/plot_corpus.py       # citation distribution and map of the papers
python src/tune_hybrid.py       # weights of the hybrid search -> eval/hybrid_weights.json
python src/tune_threshold.py    # threshold of the hybrid search, to copy in src/hybrid.py
python src/tune_rerank.py       # is a reranker useful? (made on the 212 papers of corpus_v1)
python src/data/make_hyde.py    # HyDE passages written by the local model, about 5 minutes -> eval/hyde.json
python src/chunks.py 120 25     # other chunk sizes to compare, also with 350 50, about 10 minutes each
python src/tune_variants.py     # are the other methods of the course useful?
python src/tune_embedders.py    # is another embedding model better than BGE? 1.2 GB to download, about 3 hours
python src/benchmark.py         # every method on the test set + charts -> reports/figures/
python src/rag.py "your question"  # up to 3 papers + generated answer
python src/server.py            # interface on http://localhost:8000: ask a question, history, methods, popularity
python src/final_measure.py     # last measure, on the questions kept aside: already done, once
python src/check_answers.py <run_name> [split]  # answers to the test set + citation checks, about 30 minutes
```

Run every command from the project root. Each evaluation adds one line to `reports/runs.csv` (parameters + scores) and writes per-query details in `reports/details/test_set_v2/<run_name>.csv`. Progress and failures are logged in `reports/journal.md`.

## Data

arXiv metadata (titles, abstracts, authors) and OpenAlex keywords are released under CC0. The `data/` folder is not versioned: the scripts regenerate it.
