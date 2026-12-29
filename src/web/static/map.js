// map of the corpus: one point is one paper, larger when it is more cited

import { el } from "./common.js";

const TOPICS = [
  ["NLP", "104,146,240"],
  ["RAG and search", "244,184,84"],
  ["Computer vision", "92,192,170"],
  ["Machine learning", "240,136,136"],
];
const ACCENT = "38,84,214", INK = "27,36,52", FONT = "'Instrument Sans', system-ui, sans-serif";
const BLEED = 20, MARGIN = 14, REACH = 14, BADGE_GAP = 36;
const TURN = 2 * Math.PI;

const clamp = (value, low = 0, high = 1) => Math.min(high, Math.max(low, value));
const smooth = (t) => (t < 0.5 ? 4 * t ** 3 : 1 - (2 - 2 * t) ** 3 / 2);
const overlap = (a, b) =>
  Math.max(0, Math.min(a[2], b[2]) - Math.max(a[0], b[0])) * Math.max(0, Math.min(a[3], b[3]) - Math.max(a[1], b[1]));

export function legend() {
  return el("ul", { class: "legend" }, ...TOPICS.map(([name, color]) =>
    el("li", {}, el("span", { class: "dot", style: `background: rgb(${color})` }), name)));
}

export class PaperMap {
  constructor(stage, corpus) {
    this.stage = stage;
    this.papers = corpus.papers;
    this.position = new Map(corpus.papers.map((paper, i) => [paper.id, i]));
    this.names = corpus.names;
    this.target = this.current = corpus.map;
    this.mix = 1;
    this.born = 0;       // seconds since the points started to appear
    this.shown = 0;      // 0: whole map, 1: only the papers found
    this.sweep = null;   // seconds since the start of a search
    this.found = [];
    this.focused = -1;
    this.hovered = -1;
    this.busy = 0;
    this.canvas = el("canvas", { "aria-hidden": "true" });
    this.tip = el("div", { class: "tip", hidden: "" });
    stage.append(this.canvas, this.tip);
    this.context = this.canvas.getContext("2d");
    this.still = matchMedia("(prefers-reduced-motion: reduce)");
    this.sortPoints();
    for (const event of ["pointermove", "pointerdown"]) stage.addEventListener(event, (e) => this.look(e));
    stage.addEventListener("pointerleave", () => this.point(-1));
    new ResizeObserver(() => this.resize()).observe(stage);
    document.fonts.ready.then(() => this.refreshLabels());
    this.wake(2.5);
  }

  show(ids) {
    this.wanted = ids.length ? 1 : 0;
    if (ids.length) this.found = ids.map((id) => this.position.get(id));
    this.focused = -1;
    this.wake(2);
  }

  search() {
    this.wanted = 0;
    this.sweep = 0;
    this.wake(2);
  }

  change(drawn) {
    this.previous = this.current;
    this.target = drawn;
    this.mix = 0;
    this.point(-1);
    this.wake(1.5);
  }

  focus(n) {
    this.focused = n;
    this.wake(0.1);
  }

  point(i) {
    if (i === this.hovered) return;
    this.hovered = i;
    this.tip.hidden = i < 0;
    if (i >= 0) this.showTip(i);
    this.wake(0.1);
  }

  look(event) {
    const box = this.stage.getBoundingClientRect();
    const x = event.clientX - box.left, y = event.clientY - box.top;
    let nearest = -1, limit = REACH ** 2;
    this.papers.forEach((_, i) => {
      const [px, py] = this.place(i), distance = (px - x) ** 2 + (py - y) ** 2;
      if (distance < limit) [nearest, limit] = [i, distance];
    });
    this.point(nearest);
  }

  showTip(i) {
    const { title, topic } = this.papers[i], count = this.target.citations[i];
    this.tip.replaceChildren(title, el("span", {}, `${TOPICS[topic][0]}, ${count} ${count === 1 ? "citation" : "citations"}`));
    const [x, y] = this.place(i), { offsetWidth: width, offsetHeight: height } = this.tip, gap = this.radius(i) + 12;
    this.tip.style.left = clamp(x - width / 2, 0, Math.max(0, this.width - width)) + "px";
    this.tip.style.top = (y > height + gap ? y - height - gap : y + gap) + "px";
  }

  place(i) {
    const [x, y] = this.current.points[i];
    return [MARGIN + x * (this.width - 2 * MARGIN), MARGIN + y * (this.height - 2 * MARGIN)];
  }

  radius(i) {
    return this.current.radius[i] * clamp(this.width / 620, 0.72, 1.15);
  }

  // the most cited papers are drawn first, so that they never hide a small one
  sortPoints() {
    this.order = this.papers.map((_, i) => i).sort((a, b) => this.current.radius[b] - this.current.radius[a]);
  }

  refreshLabels() {
    this.labels = null;
    this.wake(0.1);
  }

  resize() {
    const ratio = Math.min(2, devicePixelRatio || 1);
    this.width = this.stage.clientWidth;
    this.height = this.stage.clientHeight;
    this.canvas.width = (this.width + 2 * BLEED) * ratio;
    this.canvas.height = (this.height + 2 * BLEED) * ratio;
    this.context.setTransform(ratio, 0, 0, ratio, BLEED * ratio, BLEED * ratio);
    this.labels = null;
    if (this.width) this.draw();
  }

  wake(seconds) {
    this.busy = Math.max(this.busy, seconds);
    if (this.frame) return;
    this.last = performance.now();
    this.frame = requestAnimationFrame((now) => this.tick(now));
  }

  tick(now) {
    const passed = this.still.matches ? 10 : Math.max(0, now - this.last) / 1000;
    this.last = now;
    this.busy -= passed;
    this.step(passed);
    if (this.width) this.draw();
    this.frame = this.busy > 0 ? requestAnimationFrame((next) => this.tick(next)) : null;
  }

  step(passed) {
    this.born += passed;
    this.shown += ((this.wanted || 0) - this.shown) * (1 - Math.exp(-4 * passed));
    if (Math.abs((this.wanted || 0) - this.shown) < 0.005) this.shown = this.wanted || 0;
    if (this.sweep !== null) this.sweep = this.sweep > 2 ? null : this.sweep + passed;
    if (this.mix < 1) this.blend(Math.min(1, this.mix + passed / 0.9));
  }

  blend(mix) {
    const share = smooth(mix), between = (a, b) => a + (b - a) * share;
    this.mix = mix;
    this.current = mix === 1 ? this.target : {
      radius: this.target.radius.map((r, i) => between(this.previous.radius[i], r)),
      points: this.target.points.map(([x, y], i) => [between(this.previous.points[i][0], x), between(this.previous.points[i][1], y)]),
    };
    if (mix === 1) {
      this.sortPoints();
      this.labels = null;
    }
  }

  draw() {
    this.context.clearRect(-BLEED, -BLEED, this.width + 2 * BLEED, this.height + 2 * BLEED);
    this.drawPoints();
    this.drawNames();
    this.drawFound();
    if (this.hovered >= 0) this.ring(this.hovered);
  }

  drawPoints() {
    const g = this.context, found = new Set(this.found), wave = this.sweep === null ? -1 : this.sweep / 1.3;
    g.lineWidth = 1;
    g.strokeStyle = "rgba(255,255,255,0.95)";
    for (const i of this.order) {
      const left = this.current.points[i][0];
      const grown = 1 - (1 - clamp((this.born - left / 2) / 0.6)) ** 3;
      const lit = wave < 0 ? 0 : clamp(1 - Math.abs(left - wave) / 0.09);
      if (!grown) continue;
      g.globalAlpha = grown * (1 - this.shown * (found.has(i) ? 1 : 0.7));
      g.fillStyle = `rgba(${TOPICS[this.papers[i].topic][1]},${0.62 + 0.38 * lit})`;
      g.beginPath();
      g.arc(...this.place(i), this.radius(i) * grown * (1 + 0.35 * lit), 0, TURN);
      g.fill();
      g.stroke();
    }
    g.globalAlpha = 1;
  }

  // every name takes the side of its point where it covers the other names the least
  placeNames() {
    const taken = [];
    return this.names.map(({ id, name, left }) => {
      const i = this.position.get(id), [x, y] = this.place(i), gap = this.radius(i) + 6, width = this.context.measureText(name).width;
      const sides = [[x + gap, y], [x - gap - width, y], [x - width / 2, y - gap - 6], [x - width / 2, y + gap + 7]];
      if (left) sides.unshift(sides[1]);
      const boxes = sides.map(([a, b]) => [a - 4, b - 10, a + width + 4, b + 10]);
      const costs = boxes.map((box) => (box[0] < -4 || box[2] > this.width + 4 ? 900 : 0) + taken.reduce((sum, other) => sum + overlap(box, other), 0));
      const chosen = costs.indexOf(Math.min(...costs));
      taken.push(boxes[chosen]);
      return [name, ...sides[chosen]];
    });
  }

  drawNames() {
    const g = this.context, visible = this.mix < 1 ? 0 : (1 - this.shown) * clamp((this.born - 0.9) / 0.5);
    if (visible < 0.01) return;
    g.font = `500 13px ${FONT}`;
    g.textAlign = "left";
    g.textBaseline = "middle";
    g.lineJoin = "round";
    g.lineWidth = 5;
    g.globalAlpha = visible;
    this.labels ||= this.placeNames();
    for (const [name, x, y] of this.labels) {
      g.strokeStyle = "rgba(255,255,255,0.92)";
      g.strokeText(name, x, y);
      g.fillStyle = `rgb(${INK})`;
      g.fillText(name, x, y);
    }
    g.globalAlpha = 1;
  }

  // the numbers of the papers found are moved away from each other
  placeFound() {
    const places = this.found.map((i) => this.place(i));
    for (let round = 0; round < 60; round++) {
      for (const a of places) for (const b of places) {
        const dx = a[0] - b[0] || 0.1, dy = a[1] - b[1], distance = Math.hypot(dx, dy);
        if (a === b || distance >= BADGE_GAP) continue;
        const push = (BADGE_GAP - distance) / 2 / distance;
        a[0] += dx * push; a[1] += dy * push;
        b[0] -= dx * push; b[1] -= dy * push;
      }
    }
    return places;
  }

  drawFound() {
    if (this.shown < 0.01) return;
    const g = this.context;
    g.globalAlpha = this.shown;
    g.font = `600 14px ${FONT}`;
    g.textAlign = "center";
    g.textBaseline = "middle";
    this.placeFound().forEach(([x, y], n) => {
      const focused = n === this.focused, radius = (focused ? 17 : 14) * (0.5 + 0.5 * this.shown);
      for (const [size, alpha] of [[radius + 9, focused ? 0.18 : 0.1], [radius, 1]]) {
        g.fillStyle = `rgba(${ACCENT},${alpha})`;
        g.beginPath();
        g.arc(x, y, size, 0, TURN);
        g.fill();
      }
      g.fillStyle = "#FFFFFF";
      g.fillText(n + 1, x, y + 0.5);
    });
    g.globalAlpha = 1;
  }

  ring(i) {
    const g = this.context;
    g.lineWidth = 1.5;
    g.strokeStyle = `rgb(${INK})`;
    g.beginPath();
    g.arc(...this.place(i), this.radius(i) + 2.5, 0, TURN);
    g.stroke();
  }
}
