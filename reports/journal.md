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

## 2026-12-23 - Full text in chunks (run v3_chunks)

- `src/data/fetch_fulltext.py` downloads the full text of the 212 papers: 178 as HTML from ar5iv, 34 as PDF from arXiv when ar5iv has nothing.
- `src/chunks.py` cuts every paper by section, in chunks of 250 words with 50 words of overlap: 6554 chunks. Each one is embedded like a small abstract, with the title and the section name in front. A paper gets the score of its best chunk.

| run | text | MRR | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|---|
| v2_abstract | title + abstract | 0.658 | 0.56 | 0.74 | 0.70 |
| v3_chunks | full text | 0.831 | 0.74 | 0.89 | 0.88 |

- Paired bootstrap on the 27 queries: +0.173 MRR, 95% interval 0.012 to 0.349. 9 queries improve, 5 get worse. The gain is real but its size is uncertain.
- Acronyms: MRR 0.08 to 0.84. ELMo goes from rank 140 to 1, CLIP 60 to 1, DPR 58 to 1, A3C 44 to 1. The names are in the body of the papers, not in the abstracts.
- The expected paper is always in the top 5.

Check, does the gain come from paper length? The papers of the test set are longer (median 40 chunks, 27 for the others) and the best chunk favors long papers. Ranking by length only gives an MRR of 0.063. With at most 20 random chunks per paper, the MRR stays at 0.806 on average (20 draws, 0.771 to 0.861). So length helps a little but does not explain the gain.

Failures:
- DQN drops from 3 to 5. The Atari paper only writes "DQN" twice, DisCor 20 times.
- q10 (neural embeddings for passage retrieval) drops from 2 to 5, behind RAG best practices, which covers the same subject.
- Queries made of a whole abstract (similar paper) drop from 0.83 to 0.72: they look like an abstract, not like a passage.
- The "I don't know" threshold still does not work: out-of-corpus queries score 0.67 to 0.75, right answers start at 0.57.

Issues:
- ar5iv has no HTML for some papers, only added ones, which would have favored the 20 papers of the test set. PDF used instead.
- ar5iv returned an empty page for PPO and 1704.02552, and the script counted them as full texts. The first run was made without them (MRR 0.833, kept in `runs.csv` with a note). The script now rejects empty pages.
- PDF text is less clean: no sections, and tables and formulas are mixed with the text.

## 2026-12-23 - Keyword search with BM25 (runs v4, v5, v6)

- `src/keyword_search.py`: BM25 with lowercase, English stop words removed and stemming. Tried on the abstracts, on the abstracts with the OpenAlex keywords, and on the same chunks as v3.
- A tie now counts as the worst rank. When no word matches, dozens of papers score 0 and the order of the file would decide, with our 20 papers first. The BGE scores do not change.

| run | text | MRR | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|---|
| v4_bm25_abstract | title + abstract | 0.628 | 0.52 | 0.70 | 0.68 |
| v5_bm25_keywords | title + abstract + keywords | 0.660 | 0.59 | 0.70 | 0.68 |
| v6_bm25_chunks | full text | 0.688 | 0.56 | 0.78 | 0.75 |

- On abstracts, BM25 and BGE are equivalent (0.628 and 0.658).
- The keywords add 0.032, 95% interval -0.010 to 0.092: not proven with 27 queries.
- On the full text BGE is better than BM25 by 0.143, interval -0.016 to 0.300: likely, not proven.
- They fail on different queries, so mixing them makes sense. BM25 on the full text is better on q05 (1 against 2), q10 (1 against 5), q13 (2 against 5) and q27 (1 against 2).

Failures:
- On abstracts, 4 acronyms out of 5 share no word with the right paper: last rank.
- q14 describes BERT as "not the LSTM one". BM25 returns ELMo: it matches the word and ignores the negation.
- Whole abstracts as queries get worse with the full text (0.83 to 0.51): with so many words, any long passage matches some of them.

## 2026-12-23 - Hybrid search and its weights (runs v7)

- `src/hybrid.py`: score = a x BGE on the full text + b x BM25 on the full text + c x BM25 on abstract + keywords + d x citations. Each score is scaled between 0 and 1 for every query. The citation score is log(1 + citations received).
- `src/tune_hybrid.py` tries the 286 mixes (steps of 0.1, sum = 1) with a 5-fold cross-validation: the weights are chosen on 4/5 of the queries and measured on the rest. Folds are balanced by difficulty. If several mixes are equal, their mean is used.
- The result depends on the split, so the table also gives the mean of 20 random splits. `runs.csv` keeps the first split.

| run | first split MRR | mean of 20 splits | range |
|---|---|---|---|
| v3_chunks (BGE alone, no tuning) | 0.831 | | |
| v7_hybrid, 4 factors | 0.809 | 0.839 | 0.802 to 0.889 |
| v7_without_dense | 0.605 | 0.636 | 0.605 to 0.667 |
| v7_without_bm25 | 0.863 | 0.872 | 0.832 to 0.900 |
| v7_without_keywords | 0.840 | 0.844 | 0.810 to 0.864 |
| v7_without_citations | 0.828 | 0.848 | 0.826 to 0.877 |
| v7_equal_weights, no tuning | 0.764 | | |

- The hybrid is not proven better than BGE alone. On the first split: -0.022 MRR, 95% interval -0.097 to 0.045. It finds the paper in the top 3 a bit more often (hit@3 0.93 against 0.89).
- BGE on the full text does most of the work: without it the MRR falls to 0.64.
- Removing BM25 on the full text gives the best mean (0.872). This is one choice among several made after looking at the same 27 queries, so it is a lead, not a result.
- Weights tuned on all the queries: BGE 0.8, BM25 full text 0, keywords 0.1, citations 0.1. MRR 0.900, but measured on the queries used for the tuning, so too optimistic.

Check, do the citations help? They got a weight of 0.1 although they are random. With 100 other random draws, the tuning also reaches 0.899 on average (0.877 to 0.926), and 0.836 with cross-validation. So the gain is luck: with 27 queries, the tuning can use noise.

Correlations (`correlations.png`): BGE and BM25 rank the papers differently (0.33 to 0.45), and they do not succeed on the same queries (0.21 to 0.27 for BGE on the full text). The keywords change almost nothing in the BM25 ranking (0.99).

Failures:
- DQN gets worse, rank 5 to 7: both BM25 scores push the Atari paper down.
- q14 (BERT, "not the LSTM one") goes from 1 to 3 in the first split, because of BM25.
- 27 queries are not enough to tune 4 weights: they change from one fold to another (BGE 0.6 to 0.9).

## 2026-12-23 - RAG v2 and checks on the answers

- `src/rag.py` now uses the hybrid search with the final weights. The LLM gets, for each of the 3 papers, the abstract and its 2 best passages, instead of the abstract only. Context raised to 8192 tokens, the longest prompt is 3300.
- `src/check_answers.py` generates the answers to the 30 queries and checks the citations. Same LLM as before (qwen2.5:7b, temperature 0), same instructions.
- This follows the decision of 2026-10-17: the answers are not scored, only checked automatically and read.

| check | result |
|---|---|
| answers citing an id that was not given | 0 / 30 |
| answered, among the queries with an expected paper | 19 / 27 |
| cite an expected paper, among the answered | 18 / 19 |
| out-of-corpus queries refused | 2 / 3 |

Failures:
- 8 wrong refusals, all with an expected paper among the 3 given: 5 similar_paper queries (an abstract is not a question) and q03, q05, q17, where the right paper was first. For q05 the model says that the ResNet paper does not explain the problem.
- q23 (molecules, out of corpus): answered from general knowledge, with a citation to an unrelated GNN paper. The id check cannot see this.
- q08 (DQN): the Atari paper is not in the top 3, the answer comes from two other papers.
- q13: right paper (SAC), but the answer calls PPO off-policy, which is false.

The prompt was not changed after reading these answers. To try next: ask for a partial answer instead of a refusal, and treat a pasted abstract as "find similar papers".

The project report is in `reports/report.md`.

## 2026-12-23 - Training scores and timeline

- `src/tune_hybrid.py` now saves every fold of the 20 splits in `reports/details/tuning.csv`: weights, training MRR and validation MRR. Before, the training scores were lost. The validation results are identical.
- Hybrid with 4 factors: 0.907 on the training queries, 0.839 on the validation queries. This gap of 0.07 is overfitting.
- `reports/timeline.md` tells the project step by step, with its chart (`src/timeline.py`).

## 2026-12-23 - Leads measured before the next steps

Quick tests on the 27 queries, with scripts that were not kept. They only choose what to build next: everything kept will be measured again and logged in `runs.csv`.

- Realistic citations. Ours are random: BERT gets 2, RAG 1, ColBERT 0. With the same log-normal law, but the largest draws given to the papers with the most real citations (OpenAlex), the hybrid goes from 0.839 to 0.891. Careful: 18 of our 20 papers are in the 10% most cited, so the test set favors popularity.
- Every weight at 0.1 or more, so BM25 is not at 0: 0.880 instead of 0.886 with realistic citations. With the citations also limited to 0.2: 0.905.
- Threshold: keeping only the papers with at least 80% of the score of the first one leaves 2.3 papers instead of 3, and loses no expected paper. At 95%, 1.4 papers but some expected papers are lost.
- Other methods alone: mean of the 3 best chunks 0.851, fusion of the ranks (RRF) 0.838, LSA 0.761, TF-IDF 0.736. BGE with its query instruction is worse (0.790 against 0.831).

## 2026-12-23 - Test set v1, 100 queries

- `eval/test_set_v1.jsonl`: the 30 queries of v0, unchanged, and 70 new ones.
- New queries: 40 on papers drawn at random (10 per topic, seed 1), 20 on the famous papers, 10 out of corpus.
- Two groups. `dev`, 65 queries: the 30 old ones and 35 new ones, to compare and tune. `final`, 35 new queries, 30 with an expected paper: not measured before the end. The old queries are all in `dev`, because we already used them many times.
- Written by an LLM, like most of v0. This time it had read the abstracts, which is needed for unknown papers. The queries describe a need in other words: on average 40% of their words are in the abstract for the random papers, 48% for the famous ones.
- Other right answers: for every query, the first 4 papers of 4 methods were read in random order. 3 queries got a second expected paper (LoRA, PPO, SAC).
- For the out-of-corpus queries, the subject was searched in the full texts. "RLHF" was replaced, one paper is about human preferences.

First look at the 57 scored `dev` queries:

| Queries | n | BGE abstract | BGE full text | BM25 full text | Hybrid, old weights |
|---|---|---|---|---|---|
| v0 | 27 | 0.658 | 0.831 | 0.688 | 0.900 (tuned on them) |
| new, random papers | 20 | 0.942 | 0.904 | 0.864 | 0.975 |
| new, famous papers | 10 | 0.867 | 0.817 | 0.803 | 0.817 |

- The random papers are easier to find, not harder: each one is often the only paper on its subject.
- On the new queries the abstract is as good as the full text. The gain of step 3 comes from the queries of v0, mostly the acronyms.

The queries were read and approved before being used.

## 2026-12-23 - Every method on test set v1

- `src/evaluate.py` now reads test set v1 and only gives the `dev` queries. Details and charts go to `reports/details/test_set_v1/` and `reports/figures/test_set_v1/`, the ones of v0 are kept.

| run | MRR | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|
| v2_abstract | 0.794 | 0.72 | 0.86 | 0.83 |
| v3_chunks | 0.854 | 0.77 | 0.93 | 0.92 |
| v4_bm25_abstract | 0.708 | 0.60 | 0.81 | 0.79 |
| v5_bm25_keywords | 0.744 | 0.67 | 0.81 | 0.79 |
| v6_bm25_chunks | 0.770 | 0.67 | 0.86 | 0.85 |
| v7_hybrid, first split | 0.898 | 0.84 | 0.96 | 0.94 |

- v7_hybrid: 0.904 on average over 20 splits, 0.932 on the training queries. The gap is 0.03, against 0.07 with 27 queries.
- "I don't know" with a threshold on the first score still does not work: the 8 out-of-corpus queries score like the others.

## 2026-12-23 - Realistic citations (runs v9)

- `src/data/fetch_citations.py` reads the real number of citations on OpenAlex, frozen in `eval/real_citations.json`. Only the order of the papers is used.
- `src/data/make_citations.py` draws 212 numbers from the same log-normal law (median 4, sigma 1) and gives the largest to the most popular papers. A paper still only cites older ones. Saved in `realistic_references`, the random version stays in `references`.
- Result: 1333 citations, median 4, max 47 (BERT, 2 before), 3 papers never cited. 4 recent papers are capped, RAG best practices still has 0.

Mean of 20 splits, 57 queries:

| run | training MRR | validation MRR | range |
|---|---|---|---|
| v7_hybrid, random citations | 0.932 | 0.904 | 0.871 to 0.921 |
| v9_realistic_citations | 0.949 | 0.908 | 0.885 to 0.925 |
| v9_without_dense | 0.858 | 0.821 | 0.805 to 0.836 |
| v9_without_bm25 | 0.947 | 0.931 | 0.903 to 0.942 |
| v9_without_keywords | 0.905 | 0.881 | 0.854 to 0.903 |
| v9_without_citations | 0.933 | 0.906 | 0.871 to 0.921 |
| v9_equal_weights, no tuning | | 0.894 | |

Paired bootstrap on the queries:

| comparison | difference | 95% interval |
|---|---|---|
| hybrid - BGE alone | +0.054 | 0.000 to 0.113 |
| realistic - random citations | +0.004 | -0.029 to 0.038 |
| hybrid - hybrid without the keywords | +0.027 | -0.015 to 0.070 |
| hybrid without BM25 full text - hybrid | +0.023 | 0.006 to 0.044 |

- The gain seen before on 27 queries (0.839 to 0.891) is not confirmed. On the first split, 29 random draws out of 100 do as well as the realistic citations.
- By group, realistic against random: famous papers 0.947 against 0.894, random papers 0.936 against 0.966. Popularity moves the famous papers up, at the expense of the others.
- Influence (`citation_weight.png`): best around 0.15 to 0.2. The queries on random papers fall from 0.95 to 0.87 with a weight of 0.3, and to 0.40 with 0.5.
- The hybrid is now at the limit of being proven better than BGE alone.
- Weights tuned on all the `dev` queries: BGE 0.7, BM25 full text 0, keywords 0.2, citations 0.1. MRR 0.945 on these same queries, too optimistic.

To do next: BM25 on the full text with a minimum weight of 0.1 and the citations limited to 0.2, with the new methods.

## 2026-12-23 - New methods and limits on the weights (runs v10)

- `src/keyword_search.py`: TF-IDF on the chunks, and LSA (the TF-IDF vectors reduced to 200 dimensions). `src/chunks.py`: a paper can get the mean of its 3 best chunks. `src/hybrid.py`: fusion of the ranks (RRF).
- Limits asked for the final system: BGE, BM25 full text, keywords and citations at 0.1 or more, citations at 0.2 or less.
- `src/tune_hybrid.py` computes the rank of every mix once, so the 16 experiments take 30 seconds. The results of v7 and v9 come back identical.

Alone, 57 queries:

| run | MRR | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|
| v3_chunks | 0.854 | 0.77 | 0.93 | 0.92 |
| v10_dense_top3 | 0.900 | 0.84 | 0.95 | 0.94 |
| v10_lsa | 0.796 | 0.68 | 0.88 | 0.88 |
| v10_tfidf | 0.714 | 0.56 | 0.86 | 0.84 |

Mixes, mean of 20 splits:

| run | training MRR | validation MRR | range |
|---|---|---|---|
| v9_realistic_citations, no limits | 0.949 | 0.908 | 0.885 to 0.925 |
| v10_limits | 0.942 | 0.911 | 0.887 to 0.939 |
| v10_top3_instead, 3 best chunks instead of the best | 0.953 | 0.936 | 0.922 to 0.944 |
| v10_plus_dense_top3 | 0.953 | 0.934 | 0.922 to 0.942 |
| v10_plus_tfidf | 0.942 | 0.911 | 0.887 to 0.939 |
| v10_plus_lsa | 0.960 | 0.946 | 0.933 to 0.955 |
| v10_all | 0.961 | 0.941 | 0.929 to 0.952 |
| v10_equal_weights, 7 factors, no tuning | | 0.925 | |
| v10_rrf, 4 factors, no tuning | | 0.783 | |
| v10_rrf_all, 7 factors, no tuning | | 0.882 | |

Paired bootstrap:

| comparison | difference | 95% interval |
|---|---|---|
| hybrid with LSA - BGE alone | +0.092 | 0.036 to 0.155 |
| hybrid with LSA - hybrid with the limits | +0.035 | 0.010 to 0.064 |
| hybrid with LSA - hybrid with the 3 best chunks | +0.012 | 0.001 to 0.025 |
| hybrid with LSA - same without BM25 full text | -0.006 | -0.026 to 0.008 |
| hybrid with LSA - same without the citations | +0.023 | -0.010 to 0.057 |
| 3 best chunks - best chunk, BGE alone | +0.046 | 0.004 to 0.094 |

- v10_plus_lsa is kept. Weights tuned on all the `dev` queries: BGE 0.4, LSA 0.2, citations 0.2, BM25 full text 0.1, keywords 0.1.
- LSA helps because it does not fail on the same queries as BGE (correlation of the success 0.28, against 0.79 between the two versions of BGE).
- BM25 full text at 0.1 costs nothing measurable. TF-IDF always gets a weight of 0.
- RRF is bad because the citations count as much as the other factors. Without them it gives 0.873.

Careful: v10_plus_lsa is the best of 6 mixes compared on the same queries, so 0.946 is a bit optimistic. The `final` queries will tell.

Failures: q08 (DQN) goes to rank 8, q55 (when does a CNN stop learning) is at 4, q13 (SAC) at 3, q30 (Faster R-CNN abstract) at 2.

## 2026-12-23 - Threshold on the scores

- Always giving 3 papers fills the list with papers that have nothing to do with the question. Now a paper is kept only if its score is at least 80% of the score of the first one, 3 papers at most (`keep_best` in `src/hybrid.py`).
- `src/tune_threshold.py` takes the highest threshold that keeps 99% of the recall of the 3 first papers.

| threshold | precision | recall | papers kept | expected paper found |
|---|---|---|---|---|
| none | 0.363 | 0.977 | 3.00 | 0.982 |
| 0.75 | 0.518 | 0.977 | 2.46 | 0.982 |
| 0.80 | 0.611 | 0.968 | 2.12 | 0.982 |
| 0.85 | 0.731 | 0.959 | 1.79 | 0.982 |
| 0.90 | 0.822 | 0.924 | 1.42 | 0.947 |

- Cross-validated, weights and threshold chosen on the training queries: precision 0.356 to 0.572, recall 0.961 to 0.952, 2.26 papers, expected paper found in 0.969 of the cases with and without the threshold.
- "What's CLIP?" now gives one paper, the right one. The question on neural embeddings for search keeps its three expected papers.
- The threshold does not detect the out-of-corpus queries: 2.88 papers are kept for them. Their scores are close to each other, which could be a lead.

## 2026-12-28 - Reranker (runs v11), not kept

- `src/rerank.py`: `cross-encoder/ms-marco-MiniLM-L6-v2` reads the question with the first papers of the hybrid search (abstract + 2 best passages). New score = share of the reranker + rest from the hybrid search, both scaled between 0 and 1.
- `src/tune_rerank.py`: same 20 x 5 folds as `tune_hybrid.py`. The weights of the hybrid search and the share of the reranker are both chosen on the training queries. Details in `reports/details/test_set_v1/rerank.csv`.

Validation MRR, mean of 20 splits, 0.946 without a reranker:

| text read | papers read | reranker alone | mixed, training | mixed, validation |
|---|---|---|---|---|
| mean of the 3 texts | 5 | 0.866 | 0.966 | 0.941 |
| abstract | 10 | 0.765 | 0.961 | 0.948 |
| best of the 3 texts | 10 | 0.846 | 0.961 | 0.943 |
| mean of the 3 texts | 10 | 0.839 | 0.965 | 0.945 |
| mean of the 3 texts | 20 | 0.834 | 0.965 | 0.944 |

Paired bootstrap, mean of the 3 texts, 10 papers:

| comparison | difference | 95% interval |
|---|---|---|
| reranker alone - hybrid | -0.106 | -0.170 to -0.043 |
| mixed - hybrid | -0.001 | -0.007 to 0.005 |

- Alone it helps one query (q55, when does a CNN stop learning) and hurts 15.
- The best mix (abstract, 0.948) is +0.002 above the hybrid, interval -0.012 to 0.020: nothing proven, and it is the best of 5 tries.
- Not kept. It stays in the code for the interface. A larger reranker (`BAAI/bge-reranker-base`, 1.1 GB) was not tested.

Failure on the way: the first scores were 65% NaN, then the script crashed with a bus error. The file is intact (same sha256 as on Hugging Face), but its weights are not aligned in memory, and torch 2.15 reads them wrong on this Mac. `load_reranker` copies them, then the scores of the model card come back (8.607 and -4.320). BGE checked too: no weight badly aligned, same vectors as the index.

## 2026-12-28 - Other methods of the course (runs v12), none kept

- The slides of the course name methods that were not tested yet: HyDE, PageRank, publication date, query expansion, pairs of words, field weights, BM25 settings, other chunk sizes.
- `src/variants.py` has one function per method, `src/tune_variants.py` measures each one alone, then in the hybrid search, instead of the method it is close to or added to the 5 others. Same 20 x 5 folds and same limits as `tune_hybrid.py`.
- HyDE: `src/data/make_hyde.py` asks qwen2.5:7b (temperature 0) for a fake abstract that answers the question, and the search uses it. The passages are in `eval/hyde.json`, only for the `dev` queries.
- Details in `reports/details/test_set_v1/variants.csv`, two runs give the same numbers.

MRR, 57 queries. BGE alone is at 0.854, BM25 full text at 0.770, the current hybrid at 0.946 in validation:

| method | alone | in the hybrid, training | in the hybrid, validation | change | 95% interval |
|---|---|---|---|---|---|
| BM25 + HyDE passage | 0.822 | 0.970 | 0.952 | +0.007 | -0.018 to 0.033 |
| HyDE instead of BGE | 0.869 | 0.960 | 0.945 | -0.000 | -0.029 to 0.034 |
| mean of HyDE and question, instead of BGE | 0.883 | 0.955 | 0.935 | -0.011 | -0.024 to -0.001 |
| chunks of 350 words, instead of 250 | 0.838 | 0.958 | 0.942 | -0.004 | -0.009 to -0.001 |
| chunks of 120 words, instead of 250 | 0.864 | 0.948 | 0.919 | -0.026 | -0.056 to -0.005 |
| BM25, title counted 3 times | 0.747 | 0.958 | 0.942 | -0.004 | -0.025 to 0.015 |
| BM25, k1 and b tuned (6 settings + default) | 0.743 to 0.783 | 0.964 | 0.941 | -0.005 | -0.013 to 0.001 |
| publication date added | 0.066 | 0.962 | 0.934 | -0.012 | -0.030 to 0.001 |
| question moved to its 3 first passages (BGE) | 0.865 | 0.953 | 0.928 | -0.018 | -0.042 to -0.002 |
| BM25 with pairs of words | 0.739 | 0.955 | 0.927 | -0.019 | -0.038 to -0.004 |
| PageRank instead of the citations | 0.064 | 0.950 | 0.927 | -0.019 | -0.044 to 0.002 |
| BM25 + words of its 3 first passages | 0.738 | 0.947 | 0.922 | -0.024 | -0.051 to -0.003 |

- Nothing is kept. The best one (BM25 + HyDE passage) is the best of 21 tries, and its interval contains 0.
- HyDE alone finds the 7 acronym queries first (MRR 0.79 to 1.00), but mixes up close papers more often (confusable 0.84 to 0.76). In the hybrid both effects cancel out: q55 goes from rank 4 to 1, q08 (DQN) from 8 to 5, but q14 from 1 to 3. It also needs a call to the LLM for every question.
- PageRank follows the links of fictive references, so it adds noise to the order that comes from OpenAlex.
- Chunk size changes little. The mean of the 3 best chunks helps with every size (0.887 with 120 and 350 words, 0.900 with 250).
- Not tested: synonyms from a dictionary, typo tolerance, semantic chunking, small to big (it changes what the LLM reads, not the search), questions generated for each chunk (too long with the local LLM). HNSW and IVF only make the search faster, which takes about 1 ms here.

Failure on the way: the search crashed with the index of 120-word chunks. Above 10,000 vectors faiss uses several threads, and its OpenMP library conflicts with the one of torch. `src/retrieval/index.py` now keeps faiss on one thread. The earlier indexes are smaller, and the scores of the current hybrid are the same as before.

## 2026-12-28 - Other embedding models (runs v13), BGE kept for now

- `src/tune_embedders.py`: `all-mpnet-base-v2` (438 MB, the model of the course) and `Qwen3-Embedding-0.6B` (1.2 GB, more recent) instead of BGE, on the same 6554 chunks. Alone, then in the hybrid search, same folds and limits as before.
- Qwen3 wants an instruction before the question. One was written, "Given a question, find the AI research paper that answers it", no other was tried.
- Details in `reports/details/test_set_v1/embedders.csv`.

MRR of the model alone, 57 queries:

| model | best chunk | mean of the 3 best | hit@1, 3 best | time to embed the corpus | one question |
|---|---|---|---|---|---|
| BGE | 0.854 | 0.900 | | | 43 ms |
| mpnet | 0.873 | 0.883 | 45 / 57 | about 10 min | 44 ms |
| Qwen3 | 0.909 | 0.950 | 52 / 57 | 43 min | 156 ms |

In the hybrid search, 0.960 in training and 0.946 in validation for the current one:

| change | training | validation | change | 95% interval |
|---|---|---|---|---|
| Qwen3, 3 best chunks, instead of BGE | 0.966 | 0.954 | +0.008 | -0.021 to 0.043 |
| Qwen3, 3 best chunks, added | 0.967 | 0.949 | +0.003 | -0.018 to 0.026 |
| Qwen3 instead of BGE | 0.957 | 0.948 | +0.002 | -0.029 to 0.039 |
| mpnet, 3 best chunks, instead of BGE | 0.960 | 0.946 | +0.001 | -0.038 to 0.041 |
| Qwen3 added | 0.967 | 0.944 | -0.001 | -0.022 to 0.020 |
| mpnet added | 0.966 | 0.938 | -0.007 | -0.028 to 0.010 |
| mpnet, 3 best chunks, added | 0.967 | 0.935 | -0.011 | -0.037 to 0.010 |
| mpnet instead of BGE | 0.953 | 0.930 | -0.016 | -0.048 to 0.010 |

- Qwen3 alone is as good as the whole tuned hybrid with BGE. Against BGE with the same 3 best chunks: +0.050, interval -0.004 to 0.107, almost proven.
- In the hybrid search the gain is not proven, and it is the best of 8 tries. Qwen3 fixes q55 (rank 4 to 1) and helps q08 (8 to 4), but q14 and q40 go from 1 to 2.
- BGE is kept: 4 times faster and less memory next to the LLM. Qwen3 has to be compared again with more papers, where the search is harder and the difference should be easier to see.
- mpnet brings nothing. A quarter of the chunks are longer than what it can read (384 tokens).

Failure on the way: Qwen3 needed more than 5 minutes for 64 chunks. Its weights are saved in bfloat16, and an M1 processor multiplies matrices 600 times slower in this format. `load_model` now always uses float32: 2.6 chunks per second, and the example scores of the model card come back exactly.

## 2026-12-28 - Interface

- `src/app.py` and `src/interface/`, with Streamlit. The pages call the same functions as the scripts, no copy of the search code.
- A first version showed every setting at once and was too heavy. The second one has a simple page by default, and an expert mode with the 7 methods, their weights, the reranker, the threshold and the details of the scores.
- Ask a question: the answer is written word by word, the papers found light up on the map of the corpus. Two papers that are too close on the map are moved apart a little, so that their numbers can be read.
- Project history: reads `reports/timeline.md` and `reports/runs.csv`, one step at a time with its scores and charts. Nothing to update by hand.
- Compare the methods, Popularity: the metrics of the current settings computed live, 38 experiments, question by question.
- Only the tuning questions are shown, the `final` ones stay hidden.
- The default settings give a MRR of 0.959, same value as `tune_hybrid.py` on the same questions.
- `src/rag.py` is cut in smaller functions so that the interface can show the papers before the answer.
- Tested with odd questions, an empty question, the local model stopped, an invented citation, every method off, and every step of the history. One bug found and fixed: with every method off, the switch of the expert mode disappeared.
- The server only listens on this computer (`.streamlit/config.toml`), by default Streamlit opens it to the whole network. Its usage statistics are off.

## 2026-12-28 - Answers of the LLM checked again

- `src/check_answers.py` on the 65 `dev` queries, with the current search and threshold. Same LLM and same instructions as on 2026-12-23. Every answer is in `reports/details/test_set_v1/v8_answers.csv`.

| check | 2026-12-23, 30 queries | now, 65 queries |
|---|---|---|
| answers citing an id that was not given | 0 / 30 | 0 / 65 |
| answered, among the queries with an expected paper | 19 / 27 | 43 / 57 |
| cite an expected paper, among the answered | 18 / 19 | 42 / 43 |
| out-of-corpus queries refused | 2 / 3 | 7 / 8 |

These are automatic checks, plus a reading of all the failures and of 7 of the other answers. They do not say if an answer is fully right.

Failures:
- 14 wrong refusals, all with an expected paper among the ones given. 5 are pasted abstracts ("find similar papers"), which are not questions. In the 9 others the model often says "I don't know", then gives a part of the answer (q05, q17, q74, q78).
- q71: it refuses because BERT "does not specify needing only one extra layer", but the abstract of BERT says "just one additional output layer".
- q23 (molecules, out of corpus): still answered from general knowledge, with two citations that are not about it.
- q08 (DQN): the Atari paper is not given, so the answer cites A3C.

The search is no longer the weak part, the LLM is: it finds the paper first for 53 queries out of 57, and answers 43.

## 2026-12-28 - New instructions for the LLM (run v14_answers)

- The LLM refused 14 questions with the right paper in front of it. Two changes in `src/rag.py`, nothing else moves: same model, same papers, same passages.
- Questions: "If the papers answer only a part of the question, give this part, then say what is missing."
- Pasted abstracts (80 words or more, no question mark) get their own instructions: compare each paper found with the abstract, in one sentence.

| check, 65 `dev` queries | before | after |
|---|---|---|
| answered, among the 57 with an expected paper | 43 | 52 |
| cite an expected paper, among the answered | 42 / 43 | 51 / 52 |
| out-of-corpus queries refused | 7 / 8 | 8 / 8 |
| answers with an invented id | 0 | 0 |

- Three versions were tried, chosen on these same `dev` queries, so the gain is optimistic. The `final` queries will tell. Another version ("answer with what the paper says, even if it is only a part") fixed only 1 real question out of 9 and the 5 abstracts.
- Price: the answers are longer (109 words on average, 90 before) and 25 of them now say what the papers do not cover, 2 before.
- Still refused: q03, q05, q38, q55, q78. For q05 and q78 the model says that the paper does not answer, and it does.
- q29 (Self-RAG abstract): the model gives the id of the RAG paper to the pasted paper. The check does not see it, because this id was given.

## 2026-12-28 - Corpus v2, 1028 papers

- Why: 53 questions out of 57 already have the right paper first, so 212 papers are too easy to compare the methods. More papers = more wrong papers that look right.
- The 212 papers stay, plus 816 random ones: 17 more per topic and per year, 2013 to 2024, same categories, `src/data/extend_corpus.py` (seed 1). 257 papers per topic. The ids are frozen in `eval/corpus_v2.json`.
- The fetch scripts only ask for what is new. The real citation counts of the 212 first papers did not move.
- The fictive references are drawn again on the 1028 papers, random and realistic. Realistic: median 4 citations received, the most cited are BERT (63), ViT (56) and YOLO (55). 4 papers could not get all their citations, because too few papers are newer.
- Full text: 857 papers in HTML from ar5iv, 170 in PDF, 1 without any (1505.01065, the proceedings of a workshop, only its abstract is indexed).

Problems on the way:
- `export.arxiv.org` now refuses the scripts that take PDFs (403). The download was stopped, and the script uses the public arXiv dataset instead, the source that arXiv gives for this.
- 2 PDFs are encrypted, `pypdf` needs `cryptography` to read them.
- ar5iv answers with an empty page when the conversion fails. Two papers had no text because of it, the script now takes the PDF when the page has less than 2 paragraphs.
- A few papers are written in French, Russian or Portuguese. They were drawn like the others, so they stay.

## 2026-12-28 - The same experiments with 1028 papers (test set v2)

- 31,802 chunks instead of 6,554, same model, same cutting.
- `eval/test_set_v2.jsonl`: the same 57 `dev` questions. A new paper can also be a right answer, so the titles of the 816 new papers were read, then the best new papers of 6 methods for every question, in random order and without knowing the method. A paper is added only if it answers the question as well as the expected one. When in doubt it is not, which can only lower the scores.
- Added: q04 + 1704.03073 (DDPG), q05 + 1605.07716 (deeply-fused nets), q10 + 2104.06967 (TAS-B) and 2201.05409 (bi-granular). These choices were written before any measure.
- 4 out-of-corpus questions removed, because new papers now answer them, at least in part: q11 (transcription), q18 (diffusion), q23 (molecules), q92 (Mamba). 4 new ones on subjects that are in no text: protein structure, Gaussian splatting, Segment Anything, weather forecasts.
- The results on 212 papers stay in `reports/details/test_set_v1/`, the new ones are in `test_set_v2/`.

| method, 57 `dev` questions | 212 papers | 1028 papers |
|---|---|---|
| BGE, abstract | 0.794 | 0.669 |
| BGE, best chunk | 0.854 | 0.789 |
| BGE, 3 best chunks | 0.900 | 0.822 |
| BM25, full text | 0.770 | 0.662 |
| LSA | 0.796 | 0.590 |
| Hybrid + LSA, weights of the 212 papers, not touched | | 0.874 |
| Hybrid + LSA, tuned again | 0.946 | 0.852 (training 0.884) |
| Hybrid, BGE with 3 chunks, no LSA | 0.936 | **0.888** (training 0.893) |

- Every method loses points, the hybrid search loses less. Against BGE alone (best chunk) the gain is now proven: +0.099, 95% interval 0.033 to 0.167. Against BGE with 3 chunks: +0.066, 0.013 to 0.121.
- The weights chosen on 212 papers still work (0.874), without any change.
- LSA is not useful any more: its 200 dimensions have to describe 5 times more passages. BGE with 3 chunks instead of BGE + LSA: +0.036, interval 0.002 to 0.076. It is the best of 12 mixes, so the gain is a bit optimistic, but this mix is also the most stable one, 0.863 to 0.892 over the 20 splits.
- New system: BGE with 3 chunks 0.7, BM25 0.1, keywords 0.1, citations 0.1. The threshold stays at 0.8, chosen in 97 folds out of 100.
- Popularity: 0.810 without the citations, 0.864 with them (limits on the weights). With a weight above 0.1 the questions on random papers get worse. 100 random draws of the citations give 0.782 on average.
- hit@3 = 0.96 with the old weights: the paper is nearly always in the 3 first ones, but not always the first one.
- The failures are now between close papers: q48 (3 papers on social recommendations), q82 "What is ViT?" (a paper that improves ViT comes first), q56 (2 papers on objects for robots).

Failures on the way:
- The interface crashed at the first question with the new index, but not the scripts. faiss was limited to one thread when the module was loaded, and this only counts for the thread that asks for it. Streamlit runs the pages in other threads. The limit is now set before every search. With 212 papers there were less than 10,000 chunks, so the bug could not be seen.
- With batches of 32 texts, Qwen3 took 11 GB and the computer started to swap. It kept a cache that is only useful to generate text. Turned off in `load_model`, same vectors. Batches of 4 are also faster than batches of 16: 2.5 chunks per second instead of 1.4.

## 2026-12-28 - BGE or Qwen3 with 1028 papers

- Same comparison as on 212 papers, `src/tune_embedders.py`, only with Qwen3. The 25,226 new chunks took 2 h 35 on the processor, about 30 minutes for BGE.

| 57 `dev` questions | training | validation | against the current system |
|---|---|---|---|
| BGE alone, 3 best chunks | | 0.822 | |
| Qwen3 alone, 3 best chunks | | 0.850 | |
| Hybrid with BGE, current system | 0.893 | 0.888 | |
| Hybrid with Qwen3, 3 best chunks | 0.912 | 0.900 | +0.012, 95% interval -0.036 to 0.058 |
| Hybrid with both | 0.919 | 0.895 | +0.007, -0.027 to 0.041 |
| Hybrid with Qwen3, best chunk | 0.894 | 0.866 | -0.022, -0.080 to 0.034 |

- Alone, Qwen3 is at +0.028 on BGE, interval -0.049 to 0.107. On 212 papers it was +0.050. More papers did not make the difference clearer.
- In the mix the two models fail on different questions: Qwen3 is better on q08, q13, q30, q55, q58, q67 and q82, BGE on q01, q40 and q80.
- BGE is kept: no proven gain, and Qwen3 is about 5 times slower to embed the corpus.
- The system is now frozen: BGE 3 best chunks 0.7, BM25 0.1, keywords 0.1, citations 0.1, threshold 0.8.

## 2026-12-28 - Labels of the final questions, before the measure

- The 35 questions kept aside were checked against the 816 new papers, like the `dev` ones: the first 4 new papers of 6 methods for each question, in random order, without the method and without any score. 453 candidates.
- Added: q62 + 1904.11473 (symptoms and procedures taken out of clinical notes with a recurrent network).
- Removed: q95 (mixture of experts), no longer out of the corpus. 2001.01871 and 2202.05317 explain it in part.
- Not added, in doubt: 2403.14946 for q75, a study of LoRA more than a way to use it.
- Left: 34 questions, 30 with an expected paper and 4 out of the corpus.
- Nothing was measured on these questions before this entry. The system is the one of step 16, and it will not change after the measure.

## 2026-12-28 - Final measure on the questions kept aside

- `src/final_measure.py`, 30 questions, 5 systems chosen before. Final system: **MRR 0.890**, 95% interval 0.792 to 0.973, hit@1 0.83, hit@3 0.93, recall@3 0.93. The cross-validation had given 0.888.

| | MRR | final system against it, 95% interval |
|---|---|---|
| BM25 | 0.735 | +0.155, 0.056 to 0.270 |
| BGE, best chunk | 0.827 | +0.063, -0.030 to 0.165 |
| BGE, 3 best chunks | 0.825 | +0.065, -0.015 to 0.158 |
| Hybrid + LSA, weights of the 212 papers | 0.787 | +0.102, 0.025 to 0.201 |

- The first launch stopped after the first system (BM25): none of the final questions is a pasted abstract, and the mean of an empty group failed when the run was saved. Fixed in `evaluate.py`, then launched again without any other change.
- Not first: q31 (rank 2), q69 (2), q36 (3), q52 (5), q75 (6).
- q75 is a real failure: "keep one frozen base model and ship a tiny file of weights for each customer" is LoRA without any of its words. BM25 finds it at rank 4, BGE at rank 13.
- The gain on BGE alone is smaller than on the tuning questions (+0.063 against +0.099) and not proven here.

## 2026-12-28 - Answers of the final system, 1028 papers

- `check_answers.py`, run `v18_answers` on the 65 `dev` questions and `final_answers` on the 34 final ones, same instructions as before, nothing changed between the two.

| | dev | final |
|---|---|---|
| answered, with an expected paper in the corpus | 56 / 57 | 27 / 30 |
| cite an expected paper | 54 / 56 | 26 / 27 |
| out of corpus, refused | 8 / 8 | 4 / 4 |
| invented citation | 0 / 65 | 0 / 34 |

- `dev`: q38 refused with the right paper given. q08 (DQN) and q13 (SAC) answered from other papers, because the threshold and the limit of 3 papers left the expected one out.
- `final`: q35 and q59 refused with the right paper given, q75 refused without it. q52 cites other papers on faces and says that they do not really answer.
- 12 final answers read by hand (q32, q61, q68, q72, q73, q76, q77, q79, q81, q83, q86, q90): 8 right and complete. Incomplete: q72 (says that fine-tuning is needed, the paper only says that it helps in some cases, and nothing on mixing the layers), q73 (vague on where GPT-3 fails), q77 (says it does not know the chunk size and the vector database, both are in the paper), q83 (no word on localization errors).
- Some good answers end with a useless "I don't know the details".

## 2026-12-29 - New interface

- `src/server.py` and `src/web/`: a small server (starlette and uvicorn, already installed with Streamlit) and four pages in plain HTML, CSS and JavaScript. Streamlit limits the layout and the style, and the project is also made to be shown.
- The search is not written again: `src/web/engine.py` calls `hybrid.py`, `rag.py` and `rerank.py`. The page only sends the settings and shows the result.
- Checked against the Streamlit app: same papers, passages and prompts on 5 questions, same ranks on the 57 `dev` questions (MRR 0.892 with the final weights, 0.888 in cross-validation), same numbers for the 27 and 38 methods and for the curves of the popularity.
- As before, the final questions are not shown, only the `dev` ones.
- Not kept from Streamlit: the images of the report, and the choice of up to 8 methods to compare. The page compares one method with 6 fixed ones.
- The answer takes up to 30 seconds on this computer, almost all of it to read the passages. The papers are shown before. An answer already written is kept until the server stops.
- The points of the map are moved a little so that they do not overlap. Close papers still have close abstracts.
- The server only listens on this computer. The font comes from Google Fonts, without internet the page uses the font of the system.

Issue:
- A question changed during an answer: the model may finish reading the first prompt before it stops. The next answer was not slower in a test (28 seconds against 24).
