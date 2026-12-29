# DeepQuery Papers - report

NLP 2026 course project (ESGI, A. Fouchet). 2026-12-28.

The project step by step, with the training and validation scores: [timeline](timeline.md). The failures and the decisions, day by day: [journal](journal.md).

## 1. Summary

**Goal.** Given a question in natural language, find the right AI papers in an arXiv corpus, then write a short answer that cites them.

**The system.** 1028 papers indexed on their full text. The score of a paper is a weighted sum of four factors: embeddings, keyword search on the full text, keyword search on the abstract and keywords, and popularity. A local LLM writes the answer from the best passages of 1 to 3 papers.

**The result.** On 30 questions never used before, measured once at the end:

| | MRR | right paper first | right paper in the 3 first |
|---|---|---|---|
| BM25 alone (keywords) | 0.735 | 63% | 80% |
| BGE alone (embeddings, RAG) | 0.827 | 73% | 90% |
| **Final system (mix)** | **0.890** | **83%** | **93%** |

![Final measure](figures/test_set_v2/final.png)

**What we learned.**
- Reading the whole papers instead of the abstracts is the biggest gain of the project.
- The mix is better than each method alone, even when some of these methods are weak.
- Most of the recent methods we tried (reranker, HyDE, larger embedding model) bring no proven gain once the mix is tuned.
- Popularity helps only if it follows the real popularity of the papers, and with a small weight.

## 2. What was asked, and where it is

| Request | Answer |
|---|---|
| A fictive list of references for each paper, log-normal number of citations | Section 4, `src/data/make_citations.py` |
| A keyword search, with keywords fetched | BM25 and the OpenAlex keywords, section 5 |
| Compare it with the RAG, and with a mix of both | Sections 5 and 6 |
| A final score with coefficients (citations, RAG, keywords) | Section 6, weights tuned by cross-validation |
| A benchmark with metrics | Section 3, `src/benchmark.py` |
| A trace of every experiment | `runs.csv`, `details/`, `journal.md`, `timeline.md` |

## 3. How we measure

- **Test set**: `eval/test_set_v2.jsonl`, 99 questions with the papers we expect. 57 to tune, 30 kept aside for one final measure, and 12 whose answer is not in the corpus.
- **MRR**: 1 / rank of the first expected paper, averaged. 1 = always first, 0.5 = second on average.
- **hit@k**: share of the questions with an expected paper in the first k results.
- **recall@3**: share of the expected papers found in the 3 first.
- A tie counts as the worst rank.
- **Training and validation**: the weights are chosen on 4/5 of the tuning questions and measured on the last 1/5, 20 times with other splits. A question never helps to choose the weights that are tested on it.
- **Uncertainty**: every comparison has a 95% interval, question by question. We say "proven" only when the interval does not contain 0.

## 4. Data

- **1028 papers** from arXiv, 257 for each topic (NLP, RAG and search, computer vision, machine learning and RL), 2013 to 2024. 20 were chosen by hand, the others are drawn at random.
- **Full text**: 857 papers from ar5iv (HTML), 170 from the PDF, 1 with its abstract only. Cut into 31,802 chunks of 250 words, with 50 words of overlap.
- **Keywords** from OpenAlex.
- **Fictive citations**: the number of citations a paper receives follows a log-normal law (median 4), and a paper only cites older ones. 6748 citations in total. The links are fictive, but the papers with many citations are the ones that are really popular. A version where they are random is kept to compare.

![Citations](figures/test_set_v2/citations_realistic.png)

![Map of the papers](figures/test_set_v2/paper_map_realistic.png)

The project started with 20 papers, then 212, then 1028. The search is harder each time: BGE on the full text goes from 0.854 with 212 papers to 0.789 with 1028.

## 5. The methods alone

57 tuning questions, 1028 papers:

| Method | Text | MRR |
|---|---|---|
| TF-IDF | full text | 0.589 |
| LSA | full text | 0.590 |
| BM25 | abstract | 0.593 |
| BM25 | abstract + keywords | 0.611 |
| BM25 | full text | 0.662 |
| BGE | abstract | 0.669 |
| BGE | full text, best chunk | 0.789 |
| **BGE** | **full text, mean of the 3 best chunks** | **0.822** |

- **The full text fixes the acronyms.** ELMo or DPR are not written in the abstracts of their papers. With 212 papers, "What is ELMo?" found its paper at rank 140 with the abstracts, and first with the full texts.
- **RAG against keywords**: BGE is better than BM25 on the same text. But they fail on different questions, so a mix makes sense.

![Rank by question](figures/test_set_v2/rank_by_query.png)

## 6. The mix

`score = 0.7 x BGE (3 best chunks) + 0.1 x BM25 full text + 0.1 x BM25 abstract + keywords + 0.1 x citations`

Each factor is first scaled between 0 and 1. Every factor counts for at least 0.1, and the citations for 0.2 at most.

| Mix, 1028 papers | Training MRR | Validation MRR |
|---|---|---|
| Equal weights, no tuning | | 0.820 |
| BGE best chunk, BM25, keywords, citations | 0.880 | 0.864 |
| Same + LSA | 0.884 | 0.852 |
| All the methods | 0.895 | 0.866 |
| **BGE 3 best chunks, BM25, keywords, citations** | **0.893** | **0.888** |

![Methods](figures/test_set_v2/mrr_by_method.png)

- **Proven better than BGE alone** on the tuning questions: +0.099, 95% interval 0.033 to 0.167.
- **Popularity helps a little**: 0.810 without the citations, 0.845 with them, everything else equal. If the same numbers of citations are given to random papers, the gain disappears (0.808). Above 0.1, the questions on less known papers get worse.
- **Threshold**: a paper is shown only if its score is at least 80% of the first one, 3 papers at most.

![Popularity](figures/test_set_v2/citation_weight.png)

## 7. What we tried and did not keep

| Method | Corpus | Validation MRR | System at that time |
|---|---|---|---|
| Fusion of the ranks (RRF) | 212 | 0.783 | 0.911 |
| Reranker (cross-encoder) alone | 212 | 0.839 | 0.946 |
| Reranker in the mix | 212 | 0.945 | 0.946 |
| HyDE instead of BGE | 212 | 0.945 | 0.946 |
| Chunks of 120 or 350 words | 212 | 0.919, 0.942 | 0.946 |
| BM25 settings tuned | 212 | 0.941 | 0.946 |
| PageRank instead of the citations | 212 | 0.927 | 0.946 |
| mpnet instead of BGE | 212 | 0.946 | 0.946 |
| Qwen3 instead of BGE | 212 | 0.954 | 0.946 |
| Qwen3 instead of BGE | 1028 | 0.900 | 0.888 |

Qwen3 is a bit better both times, but the gain is not proven (+0.012, interval -0.036 to 0.058) and it is 5 times slower to index the corpus.

## 8. The final measure

35 questions were kept aside before the tuning. One of them had to be removed, because a new paper answers it, and 4 have no answer in the corpus. Their labels were checked and committed before the measure, then everything was measured once.

- **Final system: MRR 0.890**, 95% interval 0.792 to 0.973. The cross-validation had given 0.888: the score was not inflated by the tuning.
- Better than BM25 alone: +0.155, interval 0.056 to 0.270.
- Better than BGE alone by 0.063, but the interval goes from -0.030 to 0.165. The gain is proven on the 57 tuning questions, not on these 30.
- The 5 questions where the right paper is not first: q31 and q69 (rank 2), q36 (3), q52 (5), q75 (6). q75 describes LoRA without any of its words.

## 9. Generated answers

`src/rag.py` gives the abstract and the 2 best passages of each paper to a local LLM (qwen2.5:7b). The answer must cite the ids of the papers, or say "I don't know". The script then checks that every cited id was really given to the model.

With 1028 papers:

| Check | Tuning questions | Final questions |
|---|---|---|
| Answers citing a paper that was not given | 0 / 65 | 0 / 34 |
| Questions answered, when the corpus has the paper | 56 / 57 | 27 / 30 |
| Answers that cite an expected paper | 54 / 56 | 26 / 27 |
| Questions out of the corpus, refused | 8 / 8 | 4 / 4 |

- **The instructions matter.** On 212 papers, the first ones gave 43 answers out of 57. Asking for a partial answer instead of a refusal gave 52.
- **A right citation does not make a complete answer.** We read 12 final answers: 8 are right and complete, 4 miss a part of the question that is in the paper. For YOLO, the answer does not mention its localization errors.

## 10. The interface

`python src/server.py`, then http://localhost:8000: ask a question and see the papers on the map of the corpus, switch every method on or off in expert mode, read the project step by step, compare the methods question by question, and see the effect of the popularity. A small Python server runs the search with the same functions as the scripts, the pages only show the results.

## 11. What went wrong on the way

| Problem | What we did |
|---|---|
| The arXiv API refused our requests | Waiting time and retries, then the public arXiv dataset |
| The search crashed on macOS above 10,000 chunks, then again in the interface | One thread for faiss, set before every search |
| Some papers had no HTML version, never ours, so our papers had an advantage | Text taken from the PDF |
| Empty pages counted as full texts | Empty pages rejected, results measured again |
| The reranker gave invalid scores (NaN) | Weights copied in memory, the file is not aligned |
| Qwen3 filled the memory | A useless cache switched off, smaller batches |
| Ties were decided by the order of the file, with our papers first | A tie counts as the worst rank |

## 12. Limits

- **87 scored questions** are too few to prove a difference below 0.05.
- **The questions were written with an LLM** and checked by hand. Real users would ask other things.
- **The citations are fictive.** Their order follows the real popularity, not their links.
- **A right paper can be missing from the labels.** We read the best candidates of 6 methods, not the 1028 papers for each question.
- **The corpus is a random sample**: many famous papers are not in it.

## 13. Next steps

1. More questions, written by real users.
2. Real citations between the papers.
3. A score for the quality of the answers, not only for their citations.
