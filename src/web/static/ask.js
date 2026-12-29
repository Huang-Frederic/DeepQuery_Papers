// page 1: a question, the answer, the papers on the map, and in expert mode why they were found

import { $, arxiv, el, explain, getJson, send, start } from "./common.js";
import { PaperMap, legend } from "./map.js";

const EXAMPLES = [
  "What's CLIP?",
  "How can I fine-tune a large model with little memory?",
  "Which papers use neural embeddings to find documents instead of keyword matching?",
];
const COLORS = {
  dense_top3: "#2654d6", bm25: "#5fbfa6", keywords: "#b5e0d3", citations: "#f2b95c", dense: "#a9bff6", lsa: "#c7b8f0", tfidf: "#f0a5a5",
  hybrid: "#2654d6", reranker: "#f2b95c",
};
const OFF_WEIGHT = 0.2, RERANK_SHARE = 0.4, LONG = 160;
const TABS = [["Why these papers", showParts], ["Rank by method", showRanks], ["Prompt", showPrompt]];

let corpus, options, map, papers;
let settings, expert = false, tab = 0;
let query = "", result = null, turn = 0;
let writing = null;          // the answer being written: { key, stop }
let measured = {};           // scores on the test questions, by settings
const answers = new Map();   // finished answers, by question and papers

const label = (name) => options.methods.find((method) => method.id === name)?.label;

// settings

function bestSettings() {
  const { weights, threshold, top_k } = options.best;
  return {
    methods: options.methods.map(({ id }) => ({ id, on: id in weights, weight: weights[id] ?? OFF_WEIGHT })),
    threshold, top_k, rerank: false, share: RERANK_SHARE,
  };
}

// the settings only count in expert mode
function sentSettings() {
  if (!expert) return options.best;
  const weights = Object.fromEntries(settings.methods.filter((method) => method.on).map(({ id, weight }) => [id, weight]));
  return { weights, threshold: settings.threshold, top_k: settings.top_k, rerank: settings.rerank ? settings.share : null };
}

function sameAsBest() {
  const now = sentSettings(), best = options.best;
  return now.threshold === best.threshold && now.top_k === best.top_k && now.rerank === best.rerank
    && options.methods.every(({ id }) => now.weights[id] === best.weights[id]);
}

function range(name, value, low, high, step, change) {
  const share = () => `--share: ${(100 * (value - low)) / (high - low)}%`;
  const input = el("input", { class: "range", type: "range", min: low, max: high, step, value, "aria-label": name, style: share() });
  input.addEventListener("input", () => {
    value = Number(input.value);
    input.style = share();
    change(value);
  });
  return input;
}

function toggle(name, on, color, help, value, change) {
  return el("button", { class: "method", role: "switch", "aria-checked": on, title: help, style: `--color: ${color}`, onclick: change },
    el("i"), el("span", {}, name), el("span", {}, on ? value : ""));
}

function drawSettings() {
  const redraw = () => { drawSettings(); settingsChanged(); };
  const row = (name, on, color, help, holder, key, flip) => {
    const button = toggle(name, on, color, help, holder[key].toFixed(2), () => { flip(); redraw(); });
    if (!on) return el("li", {}, button);
    return el("li", {}, button, range(`Weight of ${name}`, holder[key], 0.05, 1, 0.05, (value) => {
      holder[key] = value;
      button.lastChild.textContent = value.toFixed(2);
      settingsChanged();
    }));
  };
  const line = (name, key, low, high, step, digits) => {
    const number = el("span", {}, settings[key].toFixed(digits));
    return el("div", {}, el("label", {}, name, number), range(name, settings[key], low, high, step, (value) => {
      settings[key] = value;
      number.textContent = value.toFixed(digits);
      settingsChanged();
    }));
  };
  const pick = el("select", { "aria-label": "Try a test question", onchange: () => pick.value && go(pick.value) },
    el("option", { value: "" }, "Try a test question"),
    ...options.questions.map((question) => el("option", { value: question }, question.slice(0, 110))));
  if (options.questions.includes(query)) pick.value = query;

  $("#settings").replaceChildren(
    el("ul", {},
      ...settings.methods.map((method, i) => row(options.methods[i].label, method.on, COLORS[method.id], options.methods[i].help,
        method, "weight", () => { method.on = !method.on; })),
      row("Reranker", settings.rerank, COLORS.reranker,
        "A second model reads the question with the 10 first papers and sorts them again. It did not improve the results in our tests.",
        settings, "share", () => { settings.rerank = !settings.rerank; })),
    el("div", { class: "block" }, line("Threshold", "threshold", 0, 1, 0.05, 2), line("Papers at most", "top_k", 1, 5, 1, 0)),
    el("button", { id: "reset", class: "link", onclick: () => { settings = bestSettings(); redraw(); } }, "Best settings"),
    el("p", { id: "score", class: "small muted", "aria-live": "polite" }),
    el("div", { class: "block" }, pick));
  $("#reset").disabled = sameAsBest();
}

let waiting;
function settingsChanged() {
  $("#reset").disabled = sameAsBest();
  save();
  clearTimeout(waiting);
  waiting = setTimeout(() => {
    measure();
    if (query) search(false);
  }, 200);
}

async function measure() {
  const sent = sentSettings(), key = JSON.stringify(sent), place = $("#score");
  if (!Object.keys(sent.weights).length) return place.replaceChildren();
  if (sent.rerank !== null) return place.replaceChildren("The reranker is too slow to be measured on every question.");
  if (!measured[key]) place.replaceChildren("Measuring on the test questions");
  try {
    for (const [name, body] of [["best", options.best], [key, sent]]) measured[name] ??= await getJson("/api/measure", { settings: body });
  } catch (error) {
    if (key === JSON.stringify(sentSettings())) place.replaceChildren(explain(error));
    return;
  }
  if (key !== JSON.stringify(sentSettings()) || !expert) return;
  const { mrr, questions } = measured[key], change = mrr - measured.best.mrr;
  const against = sameAsBest() ? "" : `, ${change < 0 ? "−" : "+"}${Math.abs(change).toFixed(3)} against the best settings`;
  $("#score").replaceChildren(el("strong", {}, mrr.toFixed(3)), `MRR on the ${questions} questions used to choose the settings${against}`);
}

// the choices are kept when another page is opened
const save = () => sessionStorage.setItem("expert", JSON.stringify({ expert, settings }));

function setExpert(on) {
  expert = on;
  $("#expert").setAttribute("aria-checked", on);
  $("main").classList.toggle("expert", on);
  $("#settings").hidden = !on;
  if (on) {
    drawSettings();
    measure();
  }
  save();
}

// question

function go(text) {
  history.pushState(null, "", text ? `/?q=${encodeURIComponent(text)}` : "/");
  readAddress();
}

function readAddress() {
  query = (new URLSearchParams(location.search).get("q") || "").trim();
  result = null;
  turn++;
  stopWriting();
  document.title = query ? `${query.slice(0, 60)}, DeepQuery` : "DeepQuery";
  document.querySelectorAll(".bar input").forEach((input) => { input.value = ""; });
  $("#home").hidden = Boolean(query);
  $("#results").hidden = !query;
  $("#details").hidden = true;
  if (expert) drawSettings();
  if (expert) measure();
  if (!query) return map.show([]);
  const title = $("#results h1");
  title.textContent = query;
  title.classList.toggle("long", query.length > LONG);
  $("#papers").replaceChildren();
  $("#answer").replaceChildren(el("p", { class: "muted" }, `Searching ${corpus.papers.length} papers`));
  scrollTo(0, 0);
  map.search();
  search(true);
}

async function search(write) {
  const mine = ++turn, sent = sentSettings();
  if (!Object.keys(sent.weights).length) return showProblem("Turn on at least one method.", "muted");
  try {
    const found = await getJson("/api/search", { query, settings: sent });
    if (mine !== turn) return;
    result = found;
  } catch (error) {
    if (mine === turn) showProblem(explain(error), "error");
    return;
  }
  map.show(result.kept.map((paper) => paper.id));
  showPapers();
  showAnswer(write);
  showDetails();
}

function showProblem(text, kind) {
  result = null;
  stopWriting();
  map.show([]);
  $("#papers").replaceChildren();
  $("#details").hidden = true;
  $("#answer").replaceChildren(el("p", { class: kind }, text));
}

function showPapers() {
  $("#papers").replaceChildren(...result.kept.map(({ id, score, passages }, n) => {
    const { title, by } = papers.get(id);
    const row = el("div", {}, el("a", { href: arxiv(id), target: "_blank", rel: "noopener" }, title),
      el("p", { class: "small muted" }, by + (expert ? `, score ${score.toFixed(2)}` : "")));
    if (expert) {
      row.append(el("details", {}, el("summary", {}, "Passages read by the model"),
        el("div", { class: "passages" }, ...passages.map(({ section, text }) =>
          el("p", {}, el("strong", {}, section || "No section title"), text)))));
    }
    return el("li", { onmouseenter: () => map.focus(n), onmouseleave: () => map.focus(-1) }, el("b", {}, n + 1), row);
  }));
}

// answer

// arXiv ids become links with the number of the paper on the page
function withLinks(line, ids) {
  const parts = [];
  for (const part of line.split(/(\*\*.+?\*\*|\[?\d{4}\.\d{4,5}\]?)/)) {
    const id = part.match(/^\[?(\d{4}\.\d{4,5})\]?$/)?.[1], bold = part.match(/^\*\*(.+)\*\*$/)?.[1];
    if (ids.includes(id)) {
      if (parts.length && typeof parts.at(-1) === "string") parts.push(parts.pop().trimEnd());
      parts.push(el("a", { class: "cite", href: arxiv(id), target: "_blank", rel: "noopener" }, ids.indexOf(id) + 1));
    } else parts.push(bold ? el("strong", {}, ...withLinks(bold, ids)) : part);
  }
  return parts;
}

const paragraphs = (text, ids) => text.split("\n").filter((line) => line.trim()).map((line) => el("p", {}, ...withLinks(line, ids)));

function finished({ text, refused, cited, invented, tokens, seconds }, ids) {
  const lines = paragraphs(text, ids);
  if (refused) lines.unshift(el("p", { class: "muted" }, "The model did not find a full answer in these papers. They are the closest ones."));
  if (invented.length) lines.push(el("p", { class: "small error" }, `Cited but not given to the model: ${invented.join(", ")}`));
  if (expert) {
    lines.push(el("p", { class: "small muted" }, `Papers cited: ${cited} of the ${ids.length} given. Written in ${seconds} s from a prompt of ${tokens} tokens.`));
  }
  return lines;
}

// expected papers of a test question
function expectedLine() {
  if (!expert || !result.expected) return [];
  if (!result.expected.length) return [el("p", { class: "small muted" }, "Test question: no paper of the corpus answers it.")];
  const kept = new Set(result.kept.map((paper) => paper.id));
  const text = result.expected.map(({ id, rank }) => `${papers.get(id).title}, rank ${rank}`).join("; ");
  return [el("p", { class: result.expected.some(({ id }) => kept.has(id)) ? "small good" : "small error" }, `Test question. Expected: ${text}.`)];
}

function stopWriting() {
  writing?.stop.abort();
  writing = null;
}

function showAnswer(write) {
  const ids = result.kept.map((paper) => paper.id), key = JSON.stringify([query, ids]);
  const place = (...lines) => $("#answer").replaceChildren(...lines, ...expectedLine());
  if (writing?.key === key) return;
  stopWriting();
  if (answers.has(key)) place(...finished(answers.get(key), ids));
  else if (write) writeAnswer(ids, key, place);
  else place(el("button", { class: "link", onclick: () => writeAnswer(ids, key, place) }, "Write the answer with these papers"));
}

async function writeAnswer(ids, key, place) {
  const mine = writing = { key, stop: new AbortController() };
  let text = "";
  place(el("p", { class: "muted" }, "Reading the papers, this can take 30 seconds"));
  try {
    const response = await send("/api/answer", { query, papers: ids }, mine.stop.signal);
    const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
    for (let rest = ""; ;) {
      const { done, value } = await reader.read();
      if (done || writing !== mine) break;
      const lines = (rest + value).split("\n");
      rest = lines.pop();
      for (const message of lines.map(JSON.parse)) {
        if (message.error) throw new Error(message.error);
        if (message.done) answers.set(key, message);
        else text += message.text;
      }
      if (!answers.has(key)) place(...paragraphs(text, ids));
    }
    if (writing === mine) {
      if (!answers.has(key)) throw new Error("The answer was cut. Search again.");
      place(...finished(answers.get(key), ids));
    }
  } catch (error) {
    if (writing === mine) place(el("p", { class: "error" }, explain(error)));
  }
  if (writing === mine) writing = null;
}

// why these papers

function showDetails() {
  $("#details").hidden = !expert || !result;
  if ($("#details").hidden) return;
  $("#details .choice").replaceChildren(...TABS.map(([name], i) =>
    el("button", { role: "tab", "aria-selected": i === tab, onclick: () => { tab = i; showDetails(); } }, name)));
  $("#panel").replaceChildren(...TABS[tab][1]());
}

const paperTitle = (id) => el("span", { class: "cut", title: papers.get(id).title }, papers.get(id).title);

function showParts() {
  const { top, kept } = result, best = top[0].score || 1, limit = expert ? settings.threshold : options.best.threshold;
  const width = (score) => `${(100 * score) / (best * 1.03)}%`, chosen = new Set(kept.map((paper) => paper.id));
  const names = { hybrid: "Hybrid search", reranker: "Reranker" };
  return [
    el("ul", { class: "legend" }, ...Object.keys(top[0].parts).map((name) =>
      el("li", {}, el("span", { class: "dot", style: `background: ${COLORS[name]}` }), names[name] || label(name)))),
    ...top.map(({ id, score, parts }) => el("div", { class: chosen.has(id) ? "part kept" : "part" }, paperTitle(id),
      el("span", { class: "stack", style: `--limit: ${width(limit * top[0].score)}` }, ...Object.entries(parts).filter(([, part]) => part > 0.0005).map(([name, part]) =>
        el("i", { style: `width: ${width(part)}; background: ${COLORS[name]}`, title: `${names[name] || label(name)}: ${part.toFixed(3)}` }))),
      el("span", {}, score.toFixed(2)))),
    el("p", { class: "small muted" }, `The ${top.length} first papers, and what each method brings to their score. Dashed line: the threshold, ${Math.round(100 * limit)}% of the first score.`),
  ];
}

function showRanks() {
  const cells = (tag, values) => values.map((value) => el(tag, {}, value));
  return [
    el("div", { class: "wide" }, el("table", { id: "ranks" },
      el("thead", {}, el("tr", {}, ...cells("th", ["Paper", "Final", ...options.methods.map((method) => method.label)]))),
      el("tbody", {}, ...result.top.map(({ id, ranks }, n) => el("tr", {}, el("td", { class: "cut", title: papers.get(id).title }, papers.get(id).title),
        ...cells("td", [n + 1, ...options.methods.map((method) => ranks[method.id])])))))),
    el("p", { class: "small muted" }, `Rank of the paper if each method was alone, out of ${corpus.papers.length}. Papers with the same score get the worst rank.`),
  ];
}

function showPrompt() {
  return [el("pre", { id: "prompt", tabindex: 0 }, result.prompt)];
}

start(async () => {
  [corpus, options] = await Promise.all([getJson("/api/corpus"), getJson("/api/options")]);
  papers = new Map(corpus.papers.map((paper) => [paper.id, paper]));
  $(".count").textContent = corpus.papers.length;
  map = new PaperMap($(".map"), corpus);
  $(".map").after(legend());
  $("#examples").replaceChildren(...EXAMPLES.map((text) => el("a", { href: `/?q=${encodeURIComponent(text)}` }, text)));
  settings = bestSettings();
  const saved = JSON.parse(sessionStorage.getItem("expert") || "null");
  if (saved) settings = saved.settings;

  document.querySelectorAll(".bar").forEach((form) => form.addEventListener("submit", (event) => {
    event.preventDefault();
    const text = form.elements.q.value.trim();
    if (text) go(text);
  }));
  $("#expert").addEventListener("click", () => {
    setExpert(!expert);
    if (query) search(false);
  });
  addEventListener("popstate", readAddress);
  setExpert(Boolean(saved?.expert));
  readAddress();
});
