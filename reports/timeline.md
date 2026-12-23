# Project timeline

The project in the order it happened, for the presentation. One section per step: what we changed, why, the numbers, what we learned.
Details and failures are in `journal.md`, every run is in `runs.csv`, the training and validation scores are in `details/tuning.csv`.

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
- **Numbers**: the methods will be measured again on the 65 tuning questions, so every next step can be compared.
