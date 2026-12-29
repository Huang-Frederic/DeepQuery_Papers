# web interface: ask a question, history of the project, compare the methods, popularity
# run from root: python src/server.py, then open http://localhost:8000

import json
import time
from threading import Thread

import uvicorn
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.exceptions import HTTPException
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from web import page_data
from web.engine import METHODS, best_settings, explain, get_questions, get_rag, measure, read_papers_found, score_test_set
from rag import call_llm, check_citations, refused

STATIC = "src/web/static"
PAGES = {"/": "ask", "/history": "history", "/methods": "methods", "/popularity": "popularity"}
MAX_PAPERS = 5
answers = {}


def bad_request(text):
    raise HTTPException(400, text)


def read_query(body):
    query = body.get("query")
    if not isinstance(query, str) or not query.strip():
        bad_request("The question is empty.")
    return query.strip()


def read_settings(body):
    settings = body.get("settings") or best_settings()
    try:
        weights = {name: float(weight) for name, weight in settings["weights"].items() if float(weight) > 0}
        share = settings["rerank"]
        clean = {"weights": weights, "threshold": float(settings["threshold"]), "top_k": int(settings["top_k"]),
                 "rerank": None if share is None else float(share)}
    except (AttributeError, KeyError, OverflowError, TypeError, ValueError):
        bad_request("The settings cannot be read.")
    if not weights or not set(weights) <= set(METHODS) or max(weights.values()) > 1:
        bad_request("Turn on at least one method.")
    if not 0 <= clean["threshold"] <= 1 or not 1 <= clean["top_k"] <= MAX_PAPERS or not 0 <= (clean["rerank"] or 0) <= 1:
        bad_request("The settings are out of range.")
    return clean


async def read_body(request):
    try:
        body = await request.json()
    except ValueError:
        bad_request("The request is not JSON.")
    return body if isinstance(body, dict) else bad_request("The request is not a JSON object.")


def options(request):
    return JSONResponse({
        "methods": [{"id": name, "label": label, "help": text} for name, (label, text) in METHODS.items()],
        "best": best_settings(),
        "questions": [q["query"] for q in get_questions()],
    })


def show_data(build):
    return lambda request: JSONResponse(build())


async def search(request):
    body = await read_body(request)
    return JSONResponse(await run_in_threadpool(explain, read_query(body), read_settings(body)))


async def score(request):
    settings = read_settings(await read_body(request))
    if settings["rerank"] is not None:
        bad_request("The reranker is too slow to be measured here.")
    return JSONResponse(await run_in_threadpool(measure, settings))


# one JSON object per line: the parts of the text, then the checks
def write_answer(query, ids):
    if (query, ids) not in answers:
        start, text, tokens = time.time(), "", 0
        try:
            for part in call_llm(query, read_papers_found(query, ids), stream=True):
                text += part["message"]["content"]
                tokens = part.get("prompt_eval_count") or tokens
                yield json.dumps({"text": part["message"]["content"]}) + "\n"
        except Exception as error:
            print("the local model did not answer:", error)
            yield json.dumps({"error": "The local model did not answer. Start Ollama, then search again."}) + "\n"
            return
        cited, invented = check_citations(text, [(paper_id, 0) for paper_id in ids])
        answers[query, ids] = {"text": text, "refused": refused(text), "cited": len(cited), "invented": invented,
                               "tokens": tokens, "seconds": round(time.time() - start, 1), "done": True}
    yield json.dumps(answers[query, ids]) + "\n"


async def answer(request):
    body = await read_body(request)
    query, ids = read_query(body), body.get("papers")
    known = get_rag()["papers"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= MAX_PAPERS or not all(isinstance(i, str) and i in known for i in ids):
        bad_request("These papers are not in the corpus.")
    return StreamingResponse(write_answer(query, tuple(ids)), media_type="application/x-ndjson")


def show_page(name):
    return lambda request: FileResponse(f"{STATIC}/{name}.html")


def show_error(request, error):
    return JSONResponse({"error": error.detail}, status_code=error.status_code)


app = Starlette(
    routes=[Route(path, show_page(name)) for path, name in PAGES.items()] + [
        Route("/api/options", options),
        Route("/api/corpus", show_data(page_data.corpus)),
        Route("/api/history", show_data(page_data.history)),
        Route("/api/methods", show_data(page_data.methods)),
        Route("/api/popularity", show_data(page_data.popularity)),
        Route("/api/curves", show_data(page_data.citation_curves)),
        Route("/api/search", search, methods=["POST"]),
        Route("/api/measure", score, methods=["POST"]),
        Route("/api/answer", answer, methods=["POST"]),
        Mount("/static", StaticFiles(directory=STATIC)),
    ],
    exception_handlers={HTTPException: show_error},
)

if __name__ == "__main__":
    print("Loading the papers and the models, about 15 seconds")
    get_rag()
    page_data.corpus()
    Thread(target=score_test_set, daemon=True).start()  # about 10 seconds, only used by the expert mode and Popularity
    print("Ready: http://localhost:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")
