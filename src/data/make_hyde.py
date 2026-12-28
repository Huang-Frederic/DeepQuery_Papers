# HyDE: the llm writes a fake passage that answers each question, the search then uses this passage
# run from root, with Ollama, about 5 minutes: python src/data/make_hyde.py

import json
import os
import sys

import ollama

sys.path.insert(0, "src")

from evaluate import load_queries

HYDE_FILE = "eval/hyde.json"
LLM_NAME = "qwen2.5:7b"
PROMPT = """Write a short passage (about 100 words) of a scientific paper about AI that answers this request.
Write it like the abstract of the paper, with precise technical words. Write only the passage.

Request: """


if __name__ == "__main__":
    passages = {}
    if os.path.exists(HYDE_FILE):
        with open(HYDE_FILE, encoding="utf-8") as f:
            passages = json.load(f)
    for q in load_queries():
        if q["id"] in passages:
            continue
        response = ollama.chat(
            model=LLM_NAME,
            messages=[{"role": "user", "content": PROMPT + q["query"]}],
            options={"temperature": 0, "seed": 0, "num_ctx": 2048, "num_predict": 250},
        )
        passages[q["id"]] = " ".join(response["message"]["content"].split())
        print(q["id"], passages[q["id"]][:80], flush=True)
        with open(HYDE_FILE, "w", encoding="utf-8") as f:
            json.dump(passages, f, ensure_ascii=False, indent=1)
            f.write("\n")
