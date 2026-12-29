// small helpers shared by the pages

export const $ = (selector) => document.querySelector(selector);

function fill(node, attributes, children) {
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value !== undefined) node.setAttribute(name, value);
  }
  node.append(...children);
  return node;
}

export const el = (tag, attributes = {}, ...children) => fill(document.createElement(tag), attributes, children);

export const svg = (tag, attributes = {}, ...children) =>
  fill(document.createElementNS("http://www.w3.org/2000/svg", tag), attributes, children);

export const arxiv = (id) => `https://arxiv.org/abs/${id}`;

export const path = (points) => "M" + points.map(([x, y]) => `${x.toFixed(1)} ${y.toFixed(1)}`).join("L");

export async function send(url, body, signal) {
  const options = body && { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body), signal };
  const response = await fetch(url, options);
  if (response.ok) return response;
  const answer = await response.json().catch(() => ({}));
  throw new Error(answer.error || "The app could not do this. The terminal shows why.");
}

export const getJson = async (url, body) => (await send(url, body)).json();

// a network error has a different text in every browser
export const explain = (error) => (error instanceof TypeError ? "The app does not answer. Start it again: python src/server.py" : error.message);

export async function start(build) {
  try {
    await build();
  } catch (error) {
    console.error(error);
    $("main").prepend(el("p", { class: "error", role: "alert" }, explain(error)));
  }
}
