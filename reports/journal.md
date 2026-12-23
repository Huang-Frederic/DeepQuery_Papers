# Journal

What we did, why, results and failures. Newest entries at the bottom.
Every evaluation run is also logged in `reports/runs.csv`.

## 2026-10-17 - Corpus v0

- 20 hand-picked arXiv papers, 5 per topic: nlp, rag, computer_vision, reinforcement_learning.
- Title + abstract only, fetched by arXiv id with `src/data/fetch_arxiv.py`.
- Topic is our own label: arXiv categories don't map to AI domains (RL papers are in cs.LG or cs.AI).

Issues:
- First raw API call refused by arXiv (HTTP 429). Switched to the `arxiv` lib (3 s delay + retries).
- arXiv returns papers in a different order than asked. We re-sort, so every run writes the same file.
- The `.gitignore` rule `data/` also hid `src/data/`. Fixed with `/data/`.
- Common names missing from the abstracts: ELMo, DQN, A3C, DPR. CLIP only appears in a GitHub URL.

## 2026-10-17 - Test set v0

- 30 queries in `eval/test_set_v0.jsonl`.
- intent: problem 12, topic 12, similar_paper 6.
- difficulty: direct 4, paraphrase 7, acronym 5, confusable 5, out_of_corpus 3.
- 24 queries written by an LLM agent with no access to the abstracts, to limit wording bias. Expected papers checked by hand against the abstracts.
- 6 similar_paper queries: title + abstract of papers outside the corpus (RoBERTa, DistilBERT, TRPO, Double DQN, Self-RAG, Faster R-CNN).

Issues:
- Without seeing the abstracts, the agent still wrote q19 almost like the YOLO abstract (famous papers are memorized). To rephrase.
- PPO is a right answer for q04, but its abstract never mentions actor-critic. Hard to find from abstracts only.

TODO: group review and rephrasing of the queries.

## 2026-10-17 - Retrieval v1 (run v1_baseline)

- Model BAAI/bge-base-en-v1.5, one vector per paper (title + abstract), normalized.
- FAISS inner product index (= cosine similarity), no query instruction.
- Evaluated on the 27 queries that have an expected paper.

| run | MRR | hit@1 | hit@3 |
|---|---|---|---|
| random ranking (computed) | 0.199 | 0.06 | 0.18 |
| v1_baseline | 0.795 | 0.70 | 0.85 |

By difficulty: direct 1.00, paraphrase 1.00, confusable 0.65, acronym 0.34 (MRR).

Failures:
- Acronyms: ELMo rank 13, CLIP rank 10, DPR rank 5, A3C rank 3. Only DQN found first.
- q13 (SAC) rank 4, behind PPO: the query names PPO.
- q03 (ColBERT) 2nd behind HyDE. q17 (RAG best practices) 2nd behind RAG.
- q26 (DistilBERT abstract) puts GPT-3 before BERT.

Observation: top-1 score is low on failed acronym queries (0.42 to 0.53), at least 0.64 on successes. A threshold could help to answer "I don't know".

Ideas to test: BGE query instruction, add common names to the indexed text, HyDE, BM25 as a second baseline.

## 2026-10-17 - Generation v1, first manual tries

- Local LLM to keep it free: qwen2.5:7b with Ollama on an RTX 4060 (8 GB). Claude Haiku 5.5 was considered (about 2 cents per run) but dropped for cost.
- `src/rag.py`: top 3 papers from retrieval v1, then the LLM answers with arXiv id citations, or "I don't know". Temperature 0, context 4096 tokens.

First tries:
- q06 (LoRA): right paper first, correct answer, cited [2106.09685].
- q12 ("What's CLIP?"): retrieval fails (3 RAG papers), the LLM answers "I don't know". No hallucination, but no answer: the error comes from retrieval.
- q18 (diffusion, out of corpus): "I don't know", followed by an explanation. The prompt asked for exactly "I don't know": the check will have to look at the start of the answer.

## 2026-10-17 - Decision: no formal evaluation of the generated answers

- The single job of our RAG is to find the right papers. Retrieval is what we evaluate objectively (MRR, hit@1, hit@3 on the test set, runs logged in `reports/runs.csv`).
- The generated answer is a presentation layer on top of the retrieved papers. We show it with commented examples (see the first tries above) instead of scoring it.
- Considered and not kept for now: reference answers + ROUGE / semantic similarity (a lot of writing for a weak metric), LLM as a judge.
- Known risks we accept: the LLM could cite a paper it was not given, say "I don't know" when the right paper was retrieved, or answer an out-of-corpus question. Possible follow-up: automatic citation checks (cited ids must be among the given papers).

## 2026-12-02 - arXiv API blocked (403), fallback to OAI-PMH

- `src/data/fetch_arxiv.py` failed with HTTP 403 on every call to `export.arxiv.org/api/query`.
- Not our code, and not the User-Agent: four different UAs (`arxiv.py/4.0.1`, `python-requests`, a descriptive one, none at all) all got 403.
- On the same host other endpoints answered 200: `/oai2`, `/abs/`, `/list/`, plus `rss.arxiv.org`. So the refusal is specific to `/api/query`, not the network or the IP as a whole.
- `arxiv.org/denied.html` confirms it: arXiv's automatic robot detection blocked our IP. That page notes a block can also be caused by another user behind the same proxy.
- The `arxiv` lib (4.0.1) retries a 403 three times in a row, which only renews the block. Now built with `num_retries=1`.
- Fix: fall back to OAI-PMH (`GetRecord`, one request per id, 3 s apart), the harvesting endpoint arXiv recommends for this. 20/20 papers recovered, same output schema.

Known difference: in fallback, `published` comes from the OAI `created` field, which is the date of the version served and not always v1 (BERT: 2019-05-24 instead of 2018-10-11). Retrieval only uses title + abstract, so the metrics are unaffected.

## 2026-12-02 - Retrieval crashed on macOS: two separate bugs

Building the index died before writing anything. Two unrelated causes, found one after the other.

1. MPS backend. `index.py` took the default device, so MPS. torch 2.15.0 on macOS 14.6.1 aborts there with
   `-[MPSNDArray arrayViewWithShape:strides:]: unrecognized selector`.
   Reproduced with a plain `nn.Linear` on MPS, so nothing specific to this project.
   Fix: `pick_device()` returns `cuda` when available, else `cpu`, and skips MPS on purpose. `DEEPQUERY_DEVICE=mps` forces it back after a macOS or torch upgrade.

2. Two OpenMP runtimes. Even on CPU, `encode()` died with SIGSEGV when `faiss` was imported before `sentence_transformers`. `faiss-cpu` ships `faiss/.dylibs/libomp.dylib` and torch ships `torch/lib/libomp.dylib`; `vmmap` shows both loaded, at different addresses. `index.py` imported `faiss` first (alphabetical order), so this would have surfaced as soon as bug 1 was fixed.
   Fix: import torch and sentence-transformers before faiss, with a comment so an import sorter does not undo it.

Also: `evaluate.py` and `rag.py` each built their own `SentenceTransformer(MODEL_NAME)`. All three now go through `load_model()`, so the device is decided in one place. `torch` added to `requirements.txt`, since it is imported directly now.

Checked: index rebuilt, and the v1_baseline numbers come back identical (MRR 0.795, hit@1 0.70, hit@3 0.85; direct 1.00, paraphrase 1.00, confusable 0.65, acronym 0.34). That also confirms the OAI-PMH corpus is equivalent to what the API used to return. `rag.py` answers correctly on LoRA.

Trade-off accepted: retrieval runs on CPU on this Mac instead of the GPU. Imperceptible on 20 papers, and `cuda` is picked automatically on the Nvidia machine.

## 2026-12-23 - Benchmark before new experiments

- `src/benchmark.py` runs every method on the same 27 queries and redraws the charts in `reports/figures/`: MRR by method, hit@k, MRR by difficulty, rank query by query.
- The metrics stay in `src/evaluate.py`, now split into functions that both scripts share. A run with the same name, settings and scores is not logged twice.
- Check: v1_baseline comes back identical (MRR 0.795, hit@1 0.70, hit@3 0.85), and the random baseline too (0.199).

Observation: with 27 queries, the 95% bootstrap interval of the MRR is wide, 0.66 to 0.91. A small gain between two methods will not prove much by itself, so we also compare them query by query.

## 2026-12-23 - Corpus v1, 212 papers (run v2_abstract)

- The 20 papers of the test set plus 192 random ones: 4 per topic and per year, 2013 to 2024, from the arXiv categories cs.CL, cs.IR, cs.CV and cs.LG. Drawn with `src/data/sample_corpus.py` (seed 0).
- The ids are frozen in `eval/corpus_v1.json`, so everybody gets the same corpus and comparable scores.
- Years are spread evenly on purpose. With recent papers only, ours would be the oldest, so the most cited, and the future citation score would point at the right answers by construction.
- PR #1 replaced the 20 papers with recent ones from arXiv. The listing by category is kept, the 20 papers are back: the test set needs them.
- Same retrieval as v1 (title + abstract, one vector per paper), only the corpus changes.

| run | papers | MRR | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|---|
| v1_baseline | 20 | 0.795 | 0.70 | 0.85 | 0.83 |
| v2_abstract | 212 | 0.658 | 0.56 | 0.74 | 0.70 |
| random ranking (computed) | 212 | 0.032 | | | |

Failures:
- Acronyms collapse, MRR 0.34 to 0.08: ELMo rank 140, CLIP 60, DPR 58, A3C 44. DQN drops from 1 to 3. The top results have nothing to do with the question.
- Confusable queries also drop (0.65 to 0.51): q17 (RAG best practices) from 2 to 9.
- q30 (Faster R-CNN abstract): YOLO is 2nd behind HyperNet, a new paper that is also a good answer. The test set only knows the 20 original papers, so a relevant new paper counts as an error.
- "I don't know" with a threshold on the top score: does not work. The 3 out-of-corpus queries score 0.62 to 0.73, in the middle of the queries we answer correctly.

Keywords: fetched from OpenAlex with `src/data/fetch_keywords.py`, 212/212 papers covered, median 6.5 per paper. Among the 5 acronym queries, only CLIP has its name in the keywords: ELMo, DQN, A3C and DPR are still missing.

Issues:
- The arXiv API returned 100 papers out of 212 (page size). Now asked by batches of 100.
- One stuck OpenAlex request lost all the keywords. Now 10 s timeout and automatic retries.

## 2026-12-23 - Fictive citations and map of the corpus

- `src/data/make_citations.py` adds a `references` list to every paper (seed 0). The citations are fictive, as asked by the teacher.
- Each paper draws the number of citations it receives from a log-normal law (median 4, sigma 1). That many random newer papers then cite it, so a paper never cites a paper published after it.
- Result: 1177 citations, median 4, mean 5.6, max 34, and 6 papers never cited. The mean of the log is 1.36 (theory 1.39) and its deviation 0.87 (theory 1).
- `src/plot_corpus.py` draws the distribution (`citations.png`) and the map (`paper_map.png`): position = abstract similarity (t-SNE), size = citations, lines = fictive citations.

Check: the citations must not point at the right answers. A paper of the test set is more cited than another paper in 49.8% of the pairs, so the same as chance.

Limits:
- 5 recent papers could not get all their citations because too few papers are newer. RAG best practices is the newest of the corpus: 0 citations instead of 8.
- The citations say nothing true about the papers. A citation score has no reason to improve the retrieval here, the point is to build and measure the method.
- On the t-SNE map, only close neighbours mean something. Distances between groups do not.
