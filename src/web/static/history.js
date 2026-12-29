// page 2: the project step by step

import { $, el, getJson, path, start, svg } from "./common.js";

const LEFT = 44, WIDTH = 1230, LOW = 0.6;
// name of the line, its color, the last step where the system is measured this way, place of its name
const LINES = [
  { questions: "27 questions", name: "27 questions", color: "#a9bff6", ink: "#4a5c8c", at: "first", dx: -22, dy: -16 },
  { questions: "57 questions, 212 papers", name: "57 questions, 212 papers", color: "#6e92ee", ink: "#3e63c4", until: 15, at: "last", dx: -10, dy: -16 },
  { questions: "57 questions, 1028 papers", name: "1028 papers", color: "#2654d6", ink: "#2654d6", until: 17, at: "last", dy: -34 },
  { questions: "30 final questions, 1028 papers", name: "final questions", color: "#142c73", ink: "#142c73", at: "last", dy: -16 },
];

let steps, scores, current;

const x = (step) => LEFT + ((step - 0.5) * WIDTH) / steps.length;
const y = (mrr) => 26 + ((1 - mrr) / (1 - LOW)) * 250;

function drawLine({ questions, name, color, ink, until, at, dx, dy }) {
  const kept = scores.filter((score) => score.questions === questions && score.kept).map(({ step, mrr }) => [x(step), y(mrr)]);
  const last = kept.at(-1), [labelX, labelY] = at === "first" ? kept[0] : last;
  const shapes = [svg("path", { d: path(kept), fill: "none", stroke: color, "stroke-width": 2, "stroke-linejoin": "round" })];
  if (until) shapes.push(svg("path", { d: `M${last}H${x(until)}`, stroke: color, "stroke-width": 1.5, "stroke-dasharray": "1 6", "stroke-linecap": "round" }));
  shapes.push(svg("text", { x: labelX + (dx || 0), y: labelY + dy, "text-anchor": dx ? "start" : "middle", "font-weight": 500, style: `fill: ${ink}` }, name));
  return shapes;
}

function drawProgress() {
  const color = Object.fromEntries(LINES.map((line) => [line.questions, line.color]));
  const levels = [0.6, 0.7, 0.8, 0.9, 1].flatMap((mrr) => [
    svg("path", { d: `M${LEFT} ${y(mrr)}h${WIDTH}`, stroke: "#eef0f4" }),
    svg("text", { x: LEFT - 10, y: y(mrr) + 5, "text-anchor": "end" }, mrr.toFixed(1))]);
  const points = [...scores].sort((a, b) => a.kept - b.kept).map(({ step, mrr, kept, questions }) => svg("circle", {
    cx: x(step), cy: y(mrr), r: kept ? 5.5 : 3.5, fill: kept ? color[questions] : "#fff", stroke: kept ? "#fff" : "#a6afbf", "stroke-width": kept ? 2 : 1.5 }));
  $("#progress").prepend(svg("svg", { viewBox: "0 0 1280 300", role: "img", "aria-label": "MRR of every method at every step of the project" },
    ...levels, ...LINES.flatMap(drawLine), ...points));
  $("#columns").replaceChildren(...steps.map(({ number, title }) =>
    el("button", { "aria-label": `Step ${number}, ${title}`, title, onclick: () => move(number) }, number)));
}

function scoreList(rows) {
  const sets = new Set(rows.map((row) => row.questions)), only = sets.size === 1 ? `, on ${rows[0].questions}` : "";
  const list = rows.sort((a, b) => b.kept - a.kept || b.mrr - a.mrr).map(({ method, mrr, kept, questions }) => {
    const note = [only ? "" : questions, kept ? "" : "not kept"].filter(Boolean).join(", ");
    return el("li", { class: kept ? "kept" : "" }, el("span", {}, method), el("b", {}, mrr.toFixed(3)), el("span", { class: "small muted" }, note));
  });
  return [el("ul", { class: "scores" }, ...list), el("p", { class: "small muted" }, `MRR, mean of 1 / rank of the expected paper${only}`)];
}

function showStep() {
  current = Math.min(steps.length, Math.max(1, parseInt(location.hash.slice(1), 10) || 1));
  const { number, title, html } = steps[current - 1], rows = scores.filter((score) => score.step === number);
  const story = el("div", { class: "story appear" });
  story.innerHTML = html;  // written by the server from reports/timeline.md, already escaped
  $("#step").replaceChildren(el("div", { class: "appear" }, el("p", { class: "muted" }, `Step ${number} of ${steps.length}`),
    el("h2", {}, title), ...(rows.length ? scoreList(rows) : [])), story);
  $("#previous").disabled = current === 1;
  $("#next").disabled = current === steps.length;
  [...$("#columns").children].forEach((button, i) => button.setAttribute("aria-pressed", i + 1 === current));
}

// the step is in the address: a reload or a link opens the same one
function move(number) {
  if (number < 1 || number > steps.length) return;
  history.replaceState(null, "", `#${number}`);
  showStep();
}

start(async () => {
  ({ steps, scores } = await getJson("/api/history"));
  $("#count").textContent = steps.length;
  drawProgress();
  showStep();
  $("#previous").addEventListener("click", () => move(current - 1));
  $("#next").addEventListener("click", () => move(current + 1));
  addEventListener("hashchange", showStep);
  addEventListener("keydown", (event) => {
    if (event.altKey || event.metaKey || event.ctrlKey) return;
    if (event.key === "ArrowLeft") move(current - 1);
    if (event.key === "ArrowRight") move(current + 1);
  });
});
