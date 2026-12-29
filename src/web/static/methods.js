// page 3: every method measured on the test questions

import { $, el, getJson, path, start, svg } from "./common.js";

const TYPES = { direct: "Direct", paraphrase: "Paraphrase", confusable: "Confusable", acronym: "Acronym" };
const MAX_K = 10;

let corpus, chosen, question;

const level = (rank) => (rank === 1 ? 1 : rank <= 3 ? 2 : rank <= 10 ? 3 : 4);
const shownRuns = () => corpus.runs.filter((run) => run.kept)
  .concat(corpus.runs.filter((run) => run.always && !run.kept), chosen.kept || chosen.always ? [] : [chosen]);

// share of the questions with an expected paper in the first k results
function hitCurve(run, attributes) {
  const points = Array.from({ length: MAX_K }, (_, i) =>
    [28 + (i * 344) / (MAX_K - 1), 10 + 120 * (1 - run.ranks.filter((rank) => rank <= i + 1).length / run.ranks.length)]);
  return svg("path", { d: path(points), fill: "none", "stroke-width": 2, ...attributes });
}

function drawHits() {
  const kept = corpus.runs.find((run) => run.kept);
  const levels = [0, 0.5, 1].flatMap((share) => [
    svg("path", { d: `M28 ${130 - 120 * share}h348`, stroke: "#eef0f4" }),
    svg("text", { x: 20, y: 134 - 120 * share, "text-anchor": "end" }, share)]);
  const steps = [1, 3, 5, 10].map((k) => svg("text", { x: 28 + ((k - 1) * 344) / (MAX_K - 1), y: 152, "text-anchor": "middle" }, k));
  $("#hits").replaceChildren(...levels, ...steps, hitCurve(kept, { stroke: "#c5d3fa" }), hitCurve(chosen, { style: "stroke: var(--tone)" }));
}

function showMethod() {
  $("#method").classList.toggle("kept", chosen.kept);
  $("#status").textContent = chosen.kept ? "The system kept" : "Tested, not kept";
  $("#name").textContent = chosen.name;
  $("#mrr").textContent = chosen.validation.toFixed(3);
  $("#training").textContent = "MRR" + (chosen.training === null ? "" : `, ${chosen.training.toFixed(3)} in training`);
  $("#types").replaceChildren(...Object.entries(TYPES).map(([type, name]) => el("li", {}, el("span", {}, name),
    el("span", {}, chosen.types[type].toFixed(2)), el("i", { style: `--share: ${100 * chosen.types[type]}%` }))));
  $("#shares").textContent = `hit@1 ${chosen.hit1.toFixed(2)}, hit@3 ${chosen.hit3.toFixed(2)}, recall@3 ${chosen.recall3.toFixed(2)}. By type and by k: first cross-validation split.`;
  drawHits();
  corpus.runs.forEach((run, i) => $("#runs").children[i].setAttribute("aria-pressed", run === chosen));
  drawQuestions();
}

function drawRuns() {
  $("#runs").replaceChildren(...corpus.runs.map((run) => {
    const choose = () => { if (run !== chosen) { chosen = run; showMethod(); } };
    return el("button", { class: run.kept ? "run kept" : "run", style: `--share: ${200 * (run.validation - 0.5)}%`, onclick: choose, onmouseenter: choose, onfocus: choose },
      el("span", { class: "cut" }, run.name), el("span", { class: "line" }, el("i")), el("span", {}, run.validation.toFixed(3)));
  }));
}

function drawQuestions() {
  const runs = shownRuns();
  $("#grid .names").replaceChildren(...runs.map((run) => el("div", { class: run === chosen ? "cut chosen" : "cut" }, run.name)));
  $("#questions").replaceChildren(...corpus.questions.map((text, i) => {
    const choose = () => { if (i !== question) { question = i; showQuestion(); } };
    return el("button", { "aria-label": text.slice(0, 200), onclick: choose, onmouseenter: choose, onfocus: choose },
      ...runs.map((run) => el("span", {}, el("i", { class: `level-${level(run.ranks[i])}` }))));
  }));
  showQuestion();
}

function showQuestion() {
  const [text, note] = $("#question").children;
  text.textContent = corpus.questions[question];
  note.textContent = `Question ${question + 1} of ${corpus.questions.length}, from the easiest to the hardest. On the right, the rank of the expected paper.`;
  $("#grid .ranks").replaceChildren(...shownRuns().map((run) => el("div", {}, run.ranks[question])));
  [...$("#questions").children].forEach((button, i) => button.setAttribute("aria-pressed", i === question));
}

function showCorpus(next) {
  corpus = next;
  chosen = corpus.runs.find((run) => run.kept);
  question = corpus.questions.length - 1;
  $("#count").textContent = corpus.runs.length;
  [...$("#corpora").children].forEach((button) => button.setAttribute("aria-pressed", button.textContent === corpus.name));
  drawRuns();
  showMethod();
}

start(async () => {
  const { corpora, final, final_questions } = await getJson("/api/methods");
  $("#final").replaceChildren("The system kept gets an MRR of ", el("strong", { style: "font-weight: 600; color: var(--accent)" }, final.hybrid.toFixed(3)),
    ` on ${final_questions} questions never used to choose it. BGE alone gets ${final.dense.toFixed(3)} on them, and BM25 ${final.bm25.toFixed(3)}.`);
  $("#corpora").replaceChildren(...corpora.map((next) => el("button", { onclick: () => showCorpus(next) }, next.name)));
  showCorpus(corpora[0]);
});
