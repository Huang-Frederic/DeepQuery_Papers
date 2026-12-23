# DeepQuery Papers - progress report

NLP 2026 course project (ESGI, A. Fouchet). 2026-12-23.

## 1. Summary

**Goal.** Given a question in natural language, find the right AI paper in an arXiv corpus, then write a short answer that cites it.

**What we have.** 212 papers indexed on their full text, a hybrid search with tuned weights, and answers written by a local LLM. Every method is measured on the same 27 queries.

| | MRR | right paper first | right paper in the top 3 |
|---|---|---|---|
| Random ranking | 0.032 | | |
| Title + abstract (starting point) | 0.658 | 56% | 74% |
| **Full text in chunks** | **0.831** | 74% | 89% |
| **Hybrid, 4 factors, cross-validated** | **0.839** on average | 70% | 93% |

(Hybrid: the MRR is the mean of 20 random splits, the two other columns are the first split.)

**What we learned.**
- Indexing the full text is what made the difference: +0.17 MRR.
- The weighted mix is not proven better than the full text search alone.
- The fictive citations bring nothing, and we can show that their apparent gain is luck.

## 2. How we measure

- **Test set**: 30 questions (`eval/test_set_v0.jsonl`), each with the paper(s) we expect. 24 were written by an LLM that had not seen the abstracts, 6 are the abstracts of papers outside the corpus. The expected papers were checked by hand.
- 27 questions are scored. The 3 others have no answer in the corpus, to see if the system can say "I don't know".
- **MRR**: 1 / rank of the first expected paper, averaged. 1 = always first, 0.5 = second on average.
- **hit@k**: share of questions with an expected paper in the first k results.
- **recall@3**: share of the expected papers found in the top 3.
- A tie counts as the worst rank.
- **Uncertainty**: 27 questions is few. We give 95% bootstrap intervals and compare the methods question by question.

Every run is in `runs.csv`, the rank of every question in `details/`, and the story with the failures in `journal.md`.

## 3. Data

- **212 papers**: 20 chosen by hand (the answers of the test set) and 192 drawn at random, spread evenly over 4 topics (NLP, RAG, computer vision, reinforcement learning) and 12 years.
- **Full text**: 178 papers from ar5iv (HTML), 34 from the PDF. Cut into 6554 chunks of 250 words, with 50 words of overlap.
- **Keywords** from OpenAlex, for all the papers.
- **Fictive citations**: the number of citations a paper receives follows a log-normal law (median 4, sigma 1), and a paper only cites older ones. 1177 citations in total.

![Citations](figures/citations.png)

![Map of the papers](figures/paper_map.png)

## 4. Comparing the methods

- **BGE** (dense search) compares the meaning of the question and of the text, through embeddings.
- **BM25** (keyword search) looks for the same words, and gives more weight to rare ones.

![MRR by method](figures/mrr_by_method.png)

The hybrid bar shows the first split (0.809). The mean of 20 splits is 0.839.

| Method | Text | MRR | hit@1 | hit@3 | recall@3 |
|---|---|---|---|---|---|
| BGE | abstract | 0.658 | 0.56 | 0.74 | 0.70 |
| BGE | full text | 0.831 | 0.74 | 0.89 | 0.88 |
| BM25 | abstract | 0.628 | 0.52 | 0.70 | 0.68 |
| BM25 | abstract + keywords | 0.660 | 0.59 | 0.70 | 0.68 |
| BM25 | full text | 0.688 | 0.56 | 0.78 | 0.75 |

![Rank by query](figures/rank_by_query.png)

**The full text fixes the acronyms.** "What is ELMo?" found the paper at rank 140 with the abstracts and finds it first now. CLIP (60), DPR (58) and A3C (44) are also first now. These names are in the body of the papers, not in the abstracts.

**The gain is real, its size is uncertain**: +0.173 MRR, 95% interval 0.012 to 0.349.

**It does not come from the length of the papers.** Our 20 papers are longer than the others, which could help them. But ranking the papers by length only gives 0.063, and keeping at most 20 chunks per paper still gives 0.806.

**The keywords are not proven useful**: +0.032, interval -0.010 to 0.092.

![Results by difficulty](figures/mrr_by_difficulty.png)

![hit@k](figures/hit_at_k.png)

## 5. Mixing the factors

`score = a x BGE full text + b x BM25 full text + c x BM25 abstract + keywords + d x citations`

Each score is first scaled between 0 and 1. We try 286 mixes of weights with a 5-fold cross-validation: the weights are chosen on 4/5 of the questions and measured on the rest, so a question never helps to choose the weights that are tested on it.

| Factors | MRR, mean of 20 splits | range |
|---|---|---|
| All four | 0.839 | 0.802 to 0.889 |
| Without BGE | 0.636 | 0.605 to 0.667 |
| Without BM25 on the full text | 0.872 | 0.832 to 0.900 |
| Without the keywords | 0.844 | 0.810 to 0.864 |
| Without the citations | 0.848 | 0.826 to 0.877 |
| *BGE full text alone* | *0.831* | |
| *Equal weights, no tuning* | *0.764* | |

**Final weights**: BGE 0.8, BM25 full text 0, keywords 0.1, citations 0.1. On the questions used to choose them the MRR is 0.900, which is too optimistic: the honest figure is 0.839.

![Weights](figures/hybrid_weights.png)

**The hybrid is not proven better than BGE alone.** On the first split the difference is -0.022, interval -0.097 to 0.045.

**Are the citations useful? No.** They got a weight of 0.1 although they are random. We drew 100 other sets of random citations: the tuning reaches 0.899 on average, the same as with ours. With 27 questions, the tuning can find a use for pure noise. Above 0.2, they make the results worse.

![Effect of the citations](figures/citation_weight.png)

**Why try a mix?** BGE and BM25 rank the papers differently and do not succeed on the same questions, so they could have completed each other. But BGE on the full text is already much better than the others, and little is left to correct.

![Correlations](figures/correlations.png)

## 6. Generated answers

`src/rag.py` gives the 3 best papers to a local LLM (qwen2.5:7b): for each one, the abstract and its 2 best passages. The answer must cite the ids of the papers, or say "I don't know". The script then checks that every cited id was really given to the model.

We generated the answers to the 30 questions (`details/v8_answers.csv`) and read them. The search uses the final weights, which were tuned on these same questions. These are automatic checks, not a score of the quality of the answers.

| Check | Result |
|---|---|
| Answers citing a paper that was not given | 0 / 30 |
| Questions with an expected paper that get an answer | 19 / 27 |
| Of these, answers that cite an expected paper | 18 / 19 |
| Questions without an answer in the corpus, refused | 2 / 3 |

- **The acronyms are now answered**: ELMo, CLIP, DPR and A3C get an answer based on the right paper. In the first version, "What's CLIP?" got "I don't know".
- **The model refuses too often.** It said "I don't know" 8 times although the expected paper was among the 3 given. 5 of them are whole abstracts, which are not really questions. The 3 others are real questions with the right paper first (ColBERT, ResNet, RAG best practices).
- **It answered a question outside the corpus** (molecules as graphs), with general knowledge and a citation to a paper about something else.
- **A right citation does not make a right answer**: for the robot arm question it recommends the right paper (SAC), but calls PPO an off-policy method, which is false.

## 7. Weak points

- **DQN**: rank 5 with BGE, 7 with the hybrid. The original paper writes "DQN" only twice, another paper of the corpus 20 times.
- **"I don't know" from the search score does not work.** The questions without an answer get scores in the middle of the others, whatever the method.
- **Whole abstracts as questions** are found less well with the full text (BGE 0.83 to 0.72).
- **Negation**: BERT described as "not the LSTM one" makes BM25 return ELMo, because it matches the word.

![Scores of the first paper](figures/top_score.png)

## 8. What went wrong on the way

| Problem | What we did |
|---|---|
| The arXiv API refused our requests (429, then 403) | Waiting time and retries, then another arXiv service (OAI-PMH) |
| The search crashed on macOS, for two reasons | Run on the CPU, import torch before faiss |
| A merge replaced the 20 papers of the test set | Papers put back, ids now frozen in `eval/corpus_v1.json` |
| Ties were decided by the order of the file, with our 20 papers first | A tie counts as the worst rank |
| Some papers had no HTML version, never ours, so our papers had an advantage | Text taken from the PDF |
| Two empty pages were counted as full texts, one of them PPO | Empty pages rejected, results measured again (0.833 to 0.831) |

## 9. Limits

- **27 questions** are too few to separate close methods or to tune 4 weights well: the weight of BGE goes from 0.6 to 0.9 depending on the split.
- **The same questions were used all along** to compare the methods and to choose what to try next. New questions would probably give lower scores.
- **Only our 20 papers count as right answers.** A random paper that also answers the question counts as an error (HyperNet for the Faster R-CNN question).
- **The citations are fictive**, so nothing here tells if real citations would help.
- The score of a paper is its best chunk, which slightly favors long papers.

## 10. Next steps

1. More questions, written by the group, with a part kept aside for the final measure only.
2. A reranker on the first 10 papers: with the full text, the right one is always in the top 5.
3. A better prompt or a bigger LLM, to refuse less often when the right paper is there.
4. Real citations instead of fictive ones, and a bigger corpus.
