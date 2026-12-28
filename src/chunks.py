# full text cut in chunks, one vector per chunk, a paper gets the score of its best chunk
# run from root, after fetch_fulltext.py: python src/chunks.py
# another size, to compare: python src/chunks.py <words> <overlap>

import json
import os
import sys

from bs4 import BeautifulSoup
from pypdf import PdfReader

from retrieval.index import INDEX_DIR, load_model, load_papers, nearest

import faiss

HTML_DIR = "data/raw/html"
PDF_DIR = "data/raw/pdf"
CHUNKS_NAME = INDEX_DIR + "/chunks"
CHUNK_WORDS = 250
OVERLAP_WORDS = 50
MIN_WORDS = 20


def read_html(path):
    with open(path, encoding="utf-8") as f:
        soup = BeautifulSoup(f, "html.parser")
    for tag in soup.select("figure, table, .ltx_note, .ltx_abstract, .ltx_authors, .ltx_bibliography"):
        tag.decompose()
    for math in soup.select("math"):
        math.replace_with(math.get("alttext", ""))

    sections = []
    for paragraph in soup.select("p.ltx_p"):
        section = paragraph.find_parent("section")
        heading = section.find(["h2", "h3", "h4", "h5", "h6"]) if section else None
        name = " ".join(heading.get_text().split()) if heading else ""
        words = paragraph.get_text().split()
        if sections and sections[-1][0] == name:
            sections[-1][1].extend(words)
        else:
            sections.append((name, words))
    return sections


def read_pdf(path):
    text = "\n".join(page.extract_text() for page in PdfReader(path).pages)
    references = max(text.rfind("References"), text.rfind("REFERENCES"))
    if references > len(text) / 2:
        text = text[:references]
    return [("Full text", text.split())]


def split_words(words, size, overlap):
    step = size - overlap
    last_start = max(len(words) - overlap, 1)
    return [" ".join(words[start:start + size]) for start in range(0, last_start, step)]


def chunk_paper(paper, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    chunks = [{"arxiv_id": paper["arxiv_id"], "section": "Abstract", "text": paper["abstract"]}]
    html_path = f"{HTML_DIR}/{paper['arxiv_id']}.html"
    pdf_path = f"{PDF_DIR}/{paper['arxiv_id']}.pdf"
    if os.path.exists(html_path):
        sections = read_html(html_path)
    elif os.path.exists(pdf_path):
        sections = read_pdf(pdf_path)
    else:
        return chunks
    for name, words in sections:
        if len(words) >= MIN_WORDS:
            for text in split_words(words, size, overlap):
                chunks.append({"arxiv_id": paper["arxiv_id"], "section": name, "text": text})
    return chunks


def text_to_embed(chunk, title):
    if chunk["section"] == "Abstract":
        return title + ". " + chunk["text"]
    return title + ". " + chunk["section"] + ". " + chunk["text"]


def build_chunk_index(size=CHUNK_WORDS, overlap=OVERLAP_WORDS, name=CHUNKS_NAME, model=None):
    papers = load_papers()
    titles = {paper["arxiv_id"]: paper["title"] for paper in papers}
    chunks = [chunk for paper in papers for chunk in chunk_paper(paper, size, overlap)]
    texts = [text_to_embed(chunk, titles[chunk["arxiv_id"]]) for chunk in chunks]

    vectors = (model or load_model()).encode(texts, normalize_embeddings=True, show_progress_bar=True, batch_size=4)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    os.makedirs(INDEX_DIR, exist_ok=True)
    faiss.write_index(index, name + ".faiss")
    with open(name + ".jsonl", "w", encoding="utf-8") as f:
        for chunk in chunks:
            f.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(len(chunks), "chunks indexed from", len(papers), "papers")


def load_chunk_index(name=CHUNKS_NAME):
    with open(name + ".jsonl", encoding="utf-8") as f:
        chunks = [json.loads(line) for line in f]
    return faiss.read_index(name + ".faiss"), chunks


# score of a paper = mean of its best chunks
def search_chunks(query, model, index, chunks, top=1):
    return search_vector(model.encode([query], normalize_embeddings=True), index, chunks, top)


def search_vector(vector, index, chunks, top=1):
    scores, positions = nearest(index, vector, len(chunks))
    best = {}
    for score, position in zip(scores[0], positions[0]):
        found = best.setdefault(chunks[position]["arxiv_id"], [])
        if len(found) < top:
            found.append(float(score))
    return sorted(((paper_id, sum(found) / len(found)) for paper_id, found in best.items()),
                  key=lambda item: item[1], reverse=True)


def best_passages(query, model, index, chunks, paper_id, k):
    vector = model.encode([query], normalize_embeddings=True)
    scores, positions = nearest(index, vector, len(chunks))
    ranked = [chunks[position] for position in positions[0]]
    return [chunk for chunk in ranked if chunk["arxiv_id"] == paper_id and chunk["section"] != "Abstract"][:k]


if __name__ == "__main__":
    if len(sys.argv) == 3:
        size, overlap = int(sys.argv[1]), int(sys.argv[2])
        build_chunk_index(size, overlap, f"{CHUNKS_NAME}_{size}")
    else:
        build_chunk_index()
