# Project timeline

The project in the order it happened, for the presentation. One section per step: what we changed, why, the numbers, what we learned.
Details and failures are in `journal.md`, every run is in `runs.csv`, the training and validation scores are in `details/tuning.csv` (first test set), `details/test_set_v1/tuning.csv` (new one) and `details/test_set_v2/tuning.csv` (1028 papers).

MRR = 1 / rank of the first expected paper, averaged over the questions. 1 means always first.

![MRR step by step](figures/timeline.png)

## Overview

| Step | Date | What changed | Papers | MRR | hit@1 | hit@3 |
|---|---|---|---|---|---|---|
| 1 | 2026-10-17 | BGE on title + abstract | 20 | 0.795 | 0.70 | 0.85 |
| 2 | 2026-12-23 | 192 random papers added | 212 | 0.658 | 0.56 | 0.74 |
| 3 | 2026-12-23 | BGE on the full text, in chunks | 212 | 0.831 | 0.74 | 0.89 |
| 4 | 2026-12-23 | BM25 keyword search, on the full text | 212 | 0.688 | 0.56 | 0.78 |
| 5 | 2026-12-23 | Hybrid with 4 factors, tuned weights | 212 | 0.839 | 0.77 | 0.90 |

Steps 1 to 5 use the same 27 questions (test set v0). Step 5 is the mean of 20 cross-validation splits, the first split alone gives 0.809.

From step 7, everything is measured on the 57 tuning questions of the new test set, so these numbers cannot be compared with the table above:

| Step | Method | MRR | hit@1 | hit@3 |
|---|---|---|---|---|
| 2 | BGE on title + abstract | 0.794 | 0.72 | 0.86 |
| 3 | BGE on the full text | 0.854 | 0.77 | 0.93 |
| 4 | BM25 on the full text | 0.770 | 0.67 | 0.86 |
| 5 | Hybrid, random citations | 0.904 | 0.84 | 0.96 |
| 8 | Hybrid, realistic citations | 0.908 | 0.84 | 0.98 |
| 9 | Hybrid, limits on the weights | 0.911 | 0.81 | 0.96 |
| 9 | Hybrid, LSA added | 0.946 | 0.93 | 0.96 |
| 10 | Reranker alone, not kept | 0.839 | 0.74 | 0.95 |
| 10 | Reranker mixed in, not kept | 0.945 | 0.93 | 0.96 |
| 12 | HyDE instead of BGE, not kept | 0.945 | 0.91 | 0.98 |
| 13 | Qwen3 alone, not kept | 0.950 | 0.91 | 1.00 |
| 13 | Qwen3 instead of BGE, not kept | 0.954 | 0.91 | 0.98 |

At step 16 the corpus grows to 1028 papers, same 57 questions:

| Step | Method | MRR | hit@1 | hit@3 |
|---|---|---|---|---|
| 16 | BGE on the full text | 0.789 | 0.68 | 0.86 |
| 16 | BGE, 3 best chunks | 0.822 | 0.72 | 0.91 |
| 16 | Hybrid + LSA, weights of step 9 | 0.874 | 0.79 | 0.96 |
| 16 | Hybrid with BGE 3 best chunks, no LSA | 0.888 | 0.82 | 0.96 |

At step 18, one single measure on 30 questions never used before:

| Step | Method | MRR | hit@1 | hit@3 |
|---|---|---|---|---|
| 18 | BM25 on the full text | 0.735 | 0.63 | 0.80 |
| 18 | BGE on the full text | 0.827 | 0.73 | 0.90 |
| 18 | Final system | 0.890 | 0.83 | 0.93 |

The MRR of the hybrids is the mean of 20 splits, their hit@1 and hit@3 come from the first split.

## Step 1 - Start small

- **Change**: 20 papers chosen by hand, one BGE vector for each title + abstract, 30 questions to measure. A local LLM (qwen2.5:7b) writes the answer.
- **Result**: MRR 0.795. Random ranking gives 0.199.
- **Learned**: acronyms fail (MRR 0.34). "ELMo", "DPR" and "A3C" are not written in the abstracts.
- **Commits**: `45fc66c` to `8a0ed8a`.

## Step 2 - A realistic corpus

- **Change**: 192 random papers, spread over 4 topics and 12 years.
- **Why**: finding a paper among 20 proves little.
- **Result**: MRR falls from 0.795 to 0.658. The method is the same, the task is harder. Random ranking gives 0.032.
- **Learned**: acronyms collapse (0.34 to 0.08). ELMo goes to rank 140.
- **Commits**: `28680aa`, `0e06909`.

## Step 3 - Read the whole papers

- **Change**: full texts cut into 6554 chunks of 250 words. A paper gets the score of its best chunk.
- **Why**: the names missing from the abstracts are in the body of the papers.
- **Result**: MRR 0.658 to 0.831, 95% interval of the gain 0.012 to 0.349. Acronyms go from 0.08 to 0.84.
- **Learned**: this is the biggest gain of the project. It does not come from the length of the papers.
- **Went wrong**: two empty pages were counted as full texts, one of them PPO. Measured again, 0.833 became 0.831.
- **Commits**: `08d125b`, `05912a6`.

## Step 4 - Keyword search, to compare

- **Change**: BM25 on the abstracts (0.628), with the OpenAlex keywords (0.660), on the full text (0.688).
- **Why**: asked by the teacher, and a classic method to compare with.
- **Learned**: BGE is better on the full text, but the two methods fail on different questions, so a mix makes sense.
- **Commits**: `fe4102e`, `05912a6`.

## Step 5 - Mix everything

- **Change**: score = weighted sum of BGE, BM25 full text, BM25 abstract + keywords, and fictive citations.
- **Training**: 286 mixes of weights. The weights are chosen on 4/5 of the questions and measured on the last 1/5, 20 times with other splits.

| Factors | Training MRR | Validation MRR | Gap |
|---|---|---|---|
| All four | 0.907 | 0.839 | 0.07 |
| Without BGE | 0.738 | 0.636 | 0.10 |
| Without BM25 on the full text | 0.902 | 0.872 | 0.03 |
| Without the keywords | 0.884 | 0.844 | 0.04 |
| Without the citations | 0.900 | 0.848 | 0.05 |

- **Weights kept**: BGE 0.8, BM25 full text 0, keywords 0.1, citations 0.1.
- **Learned**: the gap shows overfitting, 27 questions are too few for 4 weights. The hybrid is not proven better than BGE alone (0.831).
- **Learned**: the citations bring nothing, because they are drawn at random: BERT gets 2 citations, ColBERT 0.
- **Commits**: `55d3f27`, `7527151`.

## Step 6 - Generated answers

- **Change**: the LLM reads the abstract and the 2 best passages of the 3 best papers.
- **Result**: 0 invented citation out of 30 answers, 19 answers out of 27, and 18 of these 19 cite an expected paper.
- **Learned**: the LLM refuses too often, 8 times with the right paper in front of it.
- **Commits**: `c6429f9`, `5971ee9`.

## Step 7 - More questions

- **Change**: test set v1, 100 questions: the 30 old ones and 70 new ones. 65 to tune, 35 kept aside for the final measure.
- **Why**: 27 questions are too few, and they only target famous papers.
- **Result**: every method measured again, see the second table. The order of the methods does not change, except that BGE on the abstracts now beats BM25 on the full text.
- **Learned**: the new questions are easier. A random paper is often the only one on its subject.
- **Learned**: the overfitting shrinks. The gap between training and validation goes from 0.07 to 0.03 for the same hybrid.
- **Commit**: `151291c`.

## Step 8 - Realistic popularity

- **Change**: same log-normal law, but the largest numbers of citations go to the papers that are really popular (order taken from OpenAlex). BERT goes from 2 citations to 47. The random version is kept to compare.
- **Why**: with random citations, popularity says nothing about the papers.

| Citations | Training MRR | Validation MRR |
|---|---|---|
| None | 0.933 | 0.906 |
| Random | 0.932 | 0.904 |
| Realistic | 0.949 | 0.908 |

- **Result**: no proven gain. Realistic against random: +0.004, 95% interval -0.029 to 0.038. A first test on the old 27 questions gave 0.839 to 0.891, the new questions do not confirm it.
- **Learned**: popularity helps for famous papers and hurts for the others. With a weight of 0.5, the questions on random papers fall from 0.95 to 0.40. Its weight has to stay at 0.2 or less.
- **Weights kept**: BGE 0.7, BM25 full text 0, keywords 0.2, citations 0.1.

![Effect of the citations](figures/test_set_v1/citation_weight.png)

- **Commits**: `c84e68a`, `1ae0e66`.

## Step 9 - New methods, limits and threshold

- **Change**: three new ways to score a paper. TF-IDF and LSA on the full text, and BGE with the mean of the 3 best chunks instead of the best one.
- **Change**: limits on the weights. BGE, BM25, keywords and citations always count for at least 0.1, and the citations for 0.2 at most.

| Method | Training MRR | Validation MRR |
|---|---|---|
| TF-IDF alone | | 0.714 |
| LSA alone | | 0.796 |
| BGE alone, best chunk | | 0.854 |
| BGE alone, 3 best chunks | | 0.900 |
| Fusion of the ranks (RRF), 4 factors | | 0.783 |
| Hybrid with the limits | 0.942 | 0.911 |
| Hybrid + TF-IDF | 0.942 | 0.911 |
| Hybrid + BGE 3 best chunks | 0.953 | 0.934 |
| **Hybrid + LSA** | **0.960** | **0.946** |
| Hybrid + the three | 0.961 | 0.941 |

- **Result**: the hybrid with LSA is better than BGE alone by 0.092, 95% interval 0.036 to 0.155.
- **Learned**: a method does not have to be good alone to be useful. LSA is worse than BGE, but it fails on other questions.
- **Learned**: the simple fusion of the ranks is bad here, because it gives the citations as much weight as the others.
- **Weights kept**: BGE 0.4, LSA 0.2, citations 0.2, BM25 0.1, keywords 0.1.
- **Threshold**: a paper is shown only if its score is at least 80% of the score of the first one. In cross-validation, 2.3 papers are given instead of 3, precision goes from 0.36 to 0.57, and the expected paper is found as often (0.97).
- **Still fails**: "Explain DQN" (rank 8) and a question on when a CNN stops learning (rank 4).

![Threshold](figures/test_set_v1/threshold.png)

- **Commits**: `f304307`, `1e4aada`.

## Step 10 - Reranker, not kept

- **Change**: a second model (`cross-encoder/ms-marco-MiniLM-L6-v2`, 91 MB) reads the question together with each of the 10 first papers of the hybrid search, then sorts them again. For every paper it reads the abstract and the 2 best passages.
- **Why**: BGE never sees the question and the paper together. A reranker does, so it is often the last step of a RAG.

| Method | Training MRR | Validation MRR |
|---|---|---|
| Hybrid + LSA, no reranker | 0.960 | 0.946 |
| Reranker alone sorts the 10 papers | 0.839 | 0.839 |
| Reranker mixed with the hybrid score, tuned share | 0.965 | 0.945 |

- **Result**: alone, it makes the search worse by 0.106, 95% interval 0.043 to 0.170. Mixed, it changes nothing: -0.001, interval -0.007 to 0.005.
- **Learned**: one more model is not always better. This one was trained on short web searches, which may explain why it does worse on questions about research papers.
- **Learned**: 65% of its first scores were invalid (NaN), and it crashed. The weights of its file are not aligned in memory and torch reads them wrong on this Mac. Copying them in memory fixes it. BGE does not have the problem, so the earlier results are valid.
- **Kept in the code** but switched off, to compare it in the interface.

![Reranker](figures/test_set_v1/rerank.png)

- **Commit**: `78821cb`.

## Step 11 - Interface

- **Change**: a Streamlit interface (`streamlit run src/app.py`). A question, the answer written from the papers, and the papers found on the map of the corpus.
- **Expert mode**: every method of the project can be switched on or off, with its weight. It shows what each method brings to the score of a paper. The default is the best cross-validated setting.
- **Other pages**: this timeline step by step, every experiment compared question by question, the popularity of the papers.
- **Numbers**: nothing new to measure, the interface gives the same scores as the scripts (MRR 0.959 for the final weights on the questions used to tune them, 0.946 in validation).

## Step 12 - The other methods of the course, none kept

- **Change**: 12 methods named in the course and not tested yet, each one alone, then in the hybrid search (21 mixes).
- **Why**: to know whether the system can still get better with a known method, and to be able to say that it was checked.

| Method | Alone | Training MRR | Validation MRR |
|---|---|---|---|
| Hybrid + LSA, current system | | 0.960 | 0.946 |
| BM25 with a HyDE passage added | 0.822 | 0.970 | 0.952 |
| HyDE instead of BGE | 0.869 | 0.960 | 0.945 |
| Chunks of 350 words instead of 250 | 0.838 | 0.958 | 0.942 |
| BM25 settings tuned | 0.743 to 0.783 | 0.964 | 0.941 |
| Publication date added | 0.066 | 0.962 | 0.934 |
| PageRank instead of the citations | 0.064 | 0.950 | 0.927 |
| Chunks of 120 words instead of 250 | 0.864 | 0.948 | 0.919 |

- **Result**: no proven gain. The best one is at +0.007, 95% interval -0.018 to 0.033, and it is the best of 21 tries.
- **HyDE**: the LLM writes a fake answer, and the search uses it instead of the question. Alone, it finds all the questions on acronyms (0.79 to 1.00) but mixes up close papers more often (0.84 to 0.76).
- **Learned**: once several methods are mixed, a new one has little left to correct. 53 questions out of 57 already have the right paper first.
- **Learned**: above 10,000 chunks the search crashed, because of a conflict between faiss and torch. Fixed before adding more papers.

![Other methods](figures/test_set_v1/variants.png)

- **Commits**: `e79f80f`, `46d0659`.

## Step 13 - Other embedding models, BGE kept for now

- **Change**: two other models turn the texts into vectors. mpnet, the one of the course, and Qwen3-Embedding-0.6B, more recent and 5 times larger than BGE.
- **Why**: BGE has the largest weight in the search, so it is the part where a better model could help the most.

| Method | Training MRR | Validation MRR |
|---|---|---|
| BGE alone, 3 best chunks | | 0.900 |
| mpnet alone, 3 best chunks | | 0.883 |
| Qwen3 alone, 3 best chunks | | 0.950 |
| Hybrid + LSA with BGE, current system | 0.960 | 0.946 |
| Same with mpnet, 3 best chunks | 0.960 | 0.946 |
| Same with Qwen3, 3 best chunks | 0.966 | 0.954 |

- **Result**: Qwen3 alone does as well as the whole mix with BGE. In the mix, +0.008 is not proven, 95% interval -0.021 to 0.043.
- **Learned**: mixing several simple methods can replace a larger model. BGE with LSA, BM25, keywords and citations gives 0.946, Qwen3 alone 0.950.
- **Learned**: the number format matters. Qwen3 was 600 times too slow until it was loaded in float32.
- **Kept**: BGE, 4 times faster. Qwen3 will be compared again with more papers.

![Embedding models](figures/test_set_v1/embedders.png)

- **Commit**: `609300a`.

## Step 14 - The answers checked again

- **Change**: nothing in the system. The 65 tuning questions go through the whole RAG, search and answer.
- **Why**: the answers had not been checked since the new weights and the threshold.

| Check | Step 6, 30 questions | Now, 65 questions |
|---|---|---|
| Invented citations | 0 / 30 | 0 / 65 |
| Questions answered, when the corpus has the paper | 19 / 27 | 43 / 57 |
| Answers that cite an expected paper | 18 / 19 | 42 / 43 |
| Questions out of the corpus refused | 2 / 3 | 7 / 8 |

- **Learned**: the weak part is now the LLM. It refuses 14 questions with the right paper in front of it, and 5 of them are pasted abstracts, which are not questions.

## Step 15 - Better instructions for the LLM

- **Change**: the LLM gives the part of the answer it has instead of refusing. A pasted abstract is compared with the papers found.
- **Why**: at step 14 it refused 14 questions with the right paper in front of it.

| Check, 65 questions | Before | After |
|---|---|---|
| Questions answered, when the corpus has the paper | 43 / 57 | 52 / 57 |
| Answers that cite an expected paper | 42 / 43 | 51 / 52 |
| Questions out of the corpus refused | 7 / 8 | 8 / 8 |
| Invented citations | 0 | 0 |

- **Learned**: two sentences in the instructions help more than any new search method at this point. The price is longer answers, that often say what is missing.

## Step 16 - Five times more papers

- **Change**: 1028 papers instead of 212, and 31,802 chunks instead of 6,554. Same 57 tuning questions, and 4 new questions out of the corpus.
- **Why**: with 212 papers, 53 questions out of 57 already had the right paper first. It was too easy to see which method is the best.

| Method | 212 papers | 1028 papers |
|---|---|---|
| BM25, full text | 0.770 | 0.662 |
| BGE alone, best chunk | 0.854 | 0.789 |
| BGE alone, 3 best chunks | 0.900 | 0.822 |
| Hybrid + LSA, weights of step 9 not touched | | 0.874 |
| Hybrid + LSA, validation | 0.946 | 0.852 |
| Hybrid with BGE 3 best chunks, no LSA, validation | 0.936 | **0.888** |
| Same, training | 0.953 | 0.893 |

- **Result**: every method loses points, the hybrid search loses less. Its gain on BGE alone is now proven: +0.099, 95% interval 0.033 to 0.167.
- **Learned**: the weights found on 212 papers still work on 1028. The mix was not made for one corpus only.
- **Learned**: LSA helped with 212 papers, not any more. BGE with the mean of its 3 best chunks takes its place: +0.036, interval 0.002 to 0.076.
- **Learned**: the citations still help (0.810 without, 0.845 with, no limits on the weights), but only with a small weight, 0.1.
- **Kept**: BGE 3 best chunks 0.7, BM25 0.1, keywords 0.1, citations 0.1. The threshold stays at 0.8.

![Methods](figures/test_set_v2/mrr_by_method.png)

![Popularity](figures/test_set_v2/citation_weight.png)

![Map of the 1028 papers](figures/test_set_v2/paper_map_realistic.png)

## Step 17 - Qwen3 again, BGE kept

- **Change**: Qwen3 compared with BGE again, on the 1028 papers.
- **Why**: at step 13 its small gain was not proven. A harder search could have made the difference clearer.

| Method | Training MRR | Validation MRR |
|---|---|---|
| BGE alone, 3 best chunks | | 0.822 |
| Qwen3 alone, 3 best chunks | | 0.850 |
| Hybrid with BGE, current system | 0.893 | 0.888 |
| Same with Qwen3 | 0.912 | 0.900 |
| Same with both | 0.919 | 0.895 |

- **Result**: +0.012 for Qwen3 in the mix, 95% interval -0.036 to 0.058. Not proven.
- **Learned**: with 57 questions, a difference below 0.05 cannot be proven. More questions would help more than a new model.
- **Kept**: BGE, about 5 times faster to index the corpus. The search system does not change any more.

![Embedding models](figures/test_set_v2/embedders.png)

## Step 18 - The final measure

- **Change**: none. The system of step 16 is measured on the questions kept aside since step 7.
- **Why**: the 57 tuning questions were used many times to choose the methods and the weights. Only new questions can tell if the score is real.
- **How**: the labels were checked and committed first, then the script `src/final_measure.py` measured everything once. 30 questions with an expected paper.

| Method | Tuning questions | Final questions |
|---|---|---|
| BM25 alone | 0.662 | 0.735 |
| BGE alone | 0.789 | 0.827 |
| BGE alone, 3 best chunks | 0.822 | 0.825 |
| Hybrid, weights of step 9 | 0.874 | 0.787 |
| **Final system** | **0.888** (validation) | **0.890** |

- **Result**: MRR 0.890, 95% interval 0.792 to 0.973. The right paper is first for 25 questions out of 30, and in the 3 first ones for 28.
- **Proven on these questions**: better than BM25 (+0.155, interval 0.056 to 0.270) and than the weights of step 9 (+0.102, 0.025 to 0.201).
- **Not proven on these questions**: better than BGE alone (+0.063, -0.030 to 0.165). It was proven on the 57 tuning questions, and the direction is the same, but 30 questions are few.
- **Learned**: the cross-validation gave the right score. Tuning the weights again for 1028 papers was needed: the old ones lose 0.10.

![Final measure](figures/test_set_v2/final.png)

## Step 19 - The answers of the final system

- **Change**: none. All the questions go through the whole RAG with 1028 papers, search and answer.
- **Why**: at step 15 the answers were checked on 212 papers only.

| Check | Step 15, 212 papers | Tuning questions, 1028 papers | Final questions, 1028 papers |
|---|---|---|---|
| Questions answered, when the corpus has the paper | 52 / 57 | 56 / 57 | 27 / 30 |
| Answers that cite an expected paper | 51 / 52 | 54 / 56 | 26 / 27 |
| Questions out of the corpus refused | 8 / 8 | 8 / 8 | 4 / 4 |
| Invented citations | 0 / 65 | 0 / 65 | 0 / 34 |

- **Refused**: 3 final questions. For q75 the search did not give the right paper, so refusing is the good answer. For q35 and q59 the right paper was given, and the LLM did not see that it answers.
- **Read by hand**: 12 of the final answers. 8 are right and complete. 4 miss a part of the question that is in the paper, for example q83 does not say that YOLO makes more localization errors.
- **Learned**: a right citation does not make a complete answer. The search is now better than the 7B model that reads the papers.

## Step 20 - A new interface

- **Change**: web pages made for the project (`python src/server.py`) instead of Streamlit. Four pages: ask a question, history, methods, popularity.
- **Why**: Streamlit decides how the pages look. The new ones are lighter, and the map of the corpus is the center of the page.
- **Numbers**: nothing new to measure, the search does not change. Same papers, same scores and same ranks as before on the 57 tuning questions.
- **Learned**: the search was already apart from the interface, so only the pages had to be written again.
