import { h, f2, f3, SYS, STATUS_SYMBOL } from "./dom.js";

const STATUS_WORD = { answered: "Answered", abstained: "Abstained", rejected: "Rejected" };

export function badge(status) {
  return h("span", { class: `badge ${status}` }, h("span", { "aria-hidden": "true" }, STATUS_SYMBOL[status] || "?"), STATUS_WORD[status] || status);
}

export function miniStatus(system, status) {
  const sys = SYS[system];
  return h("span", { class: `mini ${status} ${sys.cls}`, title: `${sys.name}: ${status}` },
    h("span", { class: "dot", "aria-hidden": "true" }), h("span", { class: "sr-only" }, `${sys.name} `), `${STATUS_SYMBOL[status]} ${status}`);
}

function meter(label, value, min, ok, max) {
  const hi = max || 1;
  return h("div", { class: "meter" },
    h("div", { class: "row" }, h("span", {}, label), h("span", { class: "mono" }, `${f3(value)} ${ok ? "≥" : "<"} ${f2(min)}`), h("span", { class: `verdict ${ok ? "pass" : "stop"}` }, ok ? "✓ pass" : "✕ below")),
    h("div", { class: "track", role: "img", "aria-label": `${label} ${f3(value)}, threshold ${f2(min)}` },
      h("div", { class: "fill", "data-w": Math.min(1, value / hi) }), h("div", { class: "tick", "data-x": Math.min(1, min / hi) })));
}

/* Widths/positions are applied through the CSSOM (allowed under the strict CSP) after insertion. */
function applyMeters(root) {
  root.querySelectorAll(".fill").forEach((n) => { n.style.width = `${Number(n.dataset.w) * 100}%`; });
  root.querySelectorAll(".tick").forEach((n) => { n.style.left = `${Number(n.dataset.x) * 100}%`; });
}

export function gateBar(gate) {
  const bar = h("div", { class: "gate-bar" },
    meter("Dense: best cosine", gate.dense, gate.dense_min, gate.dense_ok, 1),
    meter("Lexical: best idf overlap", gate.lexical, gate.lexical_min, gate.lexical_ok, 1),
    h("div", { class: "meter" },
      h("div", { class: "row" }, h("span", {}, "Gate verdict")),
      h("p", { class: `verdict ${gate.answerable ? "pass" : "stop"}` }, gate.answerable ? "✓ Evidence sufficient: both systems answer" : "✕ Evidence insufficient: both abstain"),
      h("p", { class: "small muted" }, gate.reason)));
  queueMicrotask(() => applyMeters(bar));
  return bar;
}

export function hitCard(hit, index, expected) {
  const isExpected = expected && expected.includes(hit.document_id);
  return h("article", { class: `hit${index === 0 ? " first" : ""}` },
    h("h4", {}, hit.title),
    h("div", { class: "meta" },
      h("span", { class: "tag" }, `[${hit.document_id}]`),
      h("span", { class: "tag" }, `chunk ${hit.position}`),
      h("span", { class: "tag" }, `cosine ${f3(hit.score)}`),
      h("span", { class: "tag" }, `lexical ${f3(hit.lexical)}`),
      index === 0 ? h("span", { class: "tag" }, "rank 1") : null,
      isExpected ? h("span", { class: "tag" }, "expected source") : null),
    h("p", { class: "text" }, hit.text));
}

export function evidencePanel(ev, expected) {
  const panel = h("section", { class: "panel fade-in", "aria-labelledby": "ev-h" },
    h("header", {}, h("h3", { id: "ev-h" }, "Shared evidence"), h("span", { class: "muted small" }, `top ${ev.hits.length} chunks · retrieval ${ev.seconds != null ? `${f2(ev.seconds)} s` : "recorded"}`)),
    gateBar(ev.gate),
    h("div", { class: "hits" }, ev.hits.map((x, i) => hitCard(x, i, expected))));
  return panel;
}

export function answerCard(system, a, side) {
  const sys = SYS[system];
  const fallback = a.status !== "answered";
  const body = [];
  body.push(h("p", { class: `answer-text${fallback ? " fallback" : ""}` }, a.answer));
  body.push(h("p", { class: "why" }, a.status === "answered" ? "Every citation is a retrieved source." : `Why: ${a.reason}`));
  if (a.status === "rejected" && a.withheld) {
    body.push(h("div", { class: "withheld" }, h("span", { class: "label" }, "Withheld: the model's own text, not served"), h("p", {}, a.withheld)));
  }
  body.push(h("div", { class: "cites" }, h("span", { class: "muted" }, "Cited ids:"),
    a.citations && a.citations.length ? a.citations.map((c) => h("span", { class: "tag" }, `[${c}]`)) : h("span", { class: "muted" }, "none")));
  body.push(h("div", { class: "foot" }, h("span", {}, a.status === "abstained" && a.seconds === 0 ? "no model call" : `generation ${f2(a.seconds)} s`), h("span", {}, "greedy decoding")));
  return h("article", { class: `twin ${sys.cls} ${side === "l" ? "deal-left" : "deal-right"}` },
    h("header", {}, h("div", {}, h("h3", {}, h("span", { class: "dot", "aria-hidden": "true" }), sys.name, h("span", { class: "muted small" }, ` ${sys.blurb}`)), h("p", { class: "model" }, a.model)), badge(a.status)),
    body);
}

export function waitingCard(system, text) {
  const sys = SYS[system];
  return h("article", { class: `twin ${sys.cls}`, "aria-busy": "true" },
    h("header", {}, h("h3", {}, h("span", { class: "dot", "aria-hidden": "true" }), sys.name, h("span", { class: "muted small" }, ` ${sys.blurb}`))),
    h("p", { class: "small" }, h("span", { class: "swap", "aria-hidden": "true" }, h("i"), h("i")), h("span", { class: "wait-text" }, text)),
    h("div", {}, h("div", { class: "skel h" }), h("div", { class: "skel t" }), h("div", { class: "skel t" })));
}

export function skeletonEvidence() {
  return h("section", { class: "panel", "aria-hidden": "true" },
    h("header", {}, h("h3", {}, "Shared evidence")),
    h("div", { class: "hits" }, [0, 1, 2].map(() => h("div", { class: "hit" }, h("div", { class: "skel h" }), h("div", { class: "skel t" }), h("div", { class: "skel t" })))));
}
