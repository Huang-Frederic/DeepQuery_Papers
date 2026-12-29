// page 4: how the citations are spread, and what their weight changes

import { $, arxiv, el, getJson, path, start, svg } from "./common.js";
import { PaperMap, legend } from "./map.js";

const DRAWS = {
  realistic: ["Realistic", "The largest numbers go to the papers that are the most cited in real life."],
  random: ["Random", "Any paper can become popular, whatever its real success."],
};
// name, color, distance between the name and the line
const DRAW_LINES = { realistic: ["Realistic", "#2654d6", -12], random: ["Random", "#a6afbf", -6] };
const GROUP_LINES = {
  famous_paper: ["Famous papers", "#2654d6", 20], test_set_v0: ["First questions", "#8fabf3", 24], random_paper: ["Random papers", "#a6afbf", -2],
};
const LABEL_WEIGHT = 0.35, TOP = 6;

let corpus, popularity, map;

function drawBars({ papers, law }) {
  const most = 1.05 * Math.max(...Object.values(popularity.distributions).flatMap((d) => [...d.papers, ...d.law]));
  const size = 480 / papers.length, x = (i) => (i + 0.5) * size, y = (count) => 138 - (130 * count) / most;
  const marks = [0, 20, 40, 60].filter((count) => count / popularity.bin < papers.length);
  $("#bars").replaceChildren(
    ...papers.map((count, i) => svg("rect", { x: x(i) - 7, y: y(count), width: 14, height: 138 - y(count), rx: 2, fill: "#c5d3fa" },
      svg("title", {}, `${i * popularity.bin} to ${(i + 1) * popularity.bin - 1} citations: ${count} papers`))),
    svg("path", { d: "M0 138H480", stroke: "#d5dae2" }),
    svg("path", { d: path(law.map((count, i) => [x(i), y(count)])), fill: "none", stroke: "#2654d6", "stroke-width": 2, "stroke-linejoin": "round" }),
    ...marks.map((count) => svg("text", { x: (count / popularity.bin) * size, y: 158, "text-anchor": count ? "middle" : "start" }, count)));
}

function showDraw(name) {
  const drawn = popularity.maps[name], best = drawn.citations.map((count, i) => [count, i]).sort((a, b) => b[0] - a[0] || a[1] - b[1]).slice(0, TOP);
  $("#draw").textContent = DRAWS[name][1];
  $("#share").textContent = `${Math.round(100 * popularity.distributions[name].share)}%`;
  [...$("#draws").children].forEach((button) => button.setAttribute("aria-pressed", button.textContent === DRAWS[name][0]));
  drawBars(popularity.distributions[name]);
  $("#top").replaceChildren(...best.map(([count, i]) => el("li", { onmouseenter: () => map.point(i), onmouseleave: () => map.point(-1) },
    el("a", { href: arxiv(corpus.papers[i].id), target: "_blank", rel: "noopener" }, el("span", { class: "cut" }, corpus.papers[i].title), el("b", {}, count)))));
}

function drawCurves(title, lines, values, { weights, current }) {
  const x = (weight) => 36 + (500 * weight) / weights.at(-1), y = (mrr) => 10 + 230 * (1 - mrr);
  const at = weights.findIndex((weight) => Math.abs(weight - LABEL_WEIGHT) < 0.001);
  const levels = [0, 0.5, 1].flatMap((mrr) => [svg("path", { d: `M36 ${y(mrr)}h500`, stroke: "#eef0f4" }), svg("text", { x: 26, y: y(mrr) + 5, "text-anchor": "end" }, mrr)]);
  const steps = [0, 0.1, 0.2, 0.3, 0.4, 0.5].map((weight) => svg("text", { x: x(weight), y: 266, "text-anchor": "middle" }, weight));
  const curves = Object.entries(lines).flatMap(([name, [text, color, dy]]) => [
    svg("path", { d: path(values[name].map((mrr, i) => [x(weights[i]), y(mrr)])), fill: "none", stroke: color, "stroke-width": 2.2, "stroke-linejoin": "round" }),
    svg("text", { x: x(LABEL_WEIGHT) + (color === "#a6afbf" ? 10 : 0), y: y(values[name][at]) + dy, "font-weight": 500, style: `fill: ${color === "#2654d6" ? color : "#3a465b"}` }, text)]);
  return el("div", {}, el("h3", {}, title), el("div", { class: "wide" },
    svg("svg", { viewBox: "0 0 560 276", role: "img", "aria-label": "MRR for every weight of the citations" },
      svg("rect", { x: x(current) - 13, y: 4, width: 26, height: 240, rx: 8, fill: "#edf2fe" }), ...levels, ...steps, ...curves)));
}

start(async () => {
  [corpus, popularity] = await Promise.all([getJson("/api/corpus"), getJson("/api/popularity")]);
  map = new PaperMap($(".map"), corpus);
  $(".map").after(legend());
  $("#draws").replaceChildren(...Object.entries(DRAWS).map(([name, [text]]) => el("button", { onclick: () => {
    if (map.target === popularity.maps[name]) return;
    map.change(popularity.maps[name]);
    showDraw(name);
  } }, text)));
  map.target = map.current = popularity.maps.realistic;
  showDraw("realistic");
  const curves = await getJson("/api/curves");
  $("#weight").textContent = curves.current.toFixed(1);
  $("#curves").replaceChildren(drawCurves("Realistic or random citations", DRAW_LINES, curves.draws, curves),
    drawCurves("Who gains from it, realistic citations", GROUP_LINES, curves.groups, curves));
});
