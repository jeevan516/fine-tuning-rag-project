/* Tiny DOM helpers. Text is only ever added with textContent / createTextNode, never as HTML. */
export function h(tag, attrs, ...kids) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === false || v == null) continue;
    if (k === "class") el.className = v;
    else if (k === "text") el.textContent = v;
    else if (k.startsWith("on")) el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const kid of kids.flat()) {
    if (kid == null || kid === false) continue;
    el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  }
  return el;
}
const SVG = "http://www.w3.org/2000/svg";
export function s(tag, attrs, ...kids) {
  const el = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs || {})) if (v != null) el.setAttribute(k, v);
  for (const kid of kids.flat()) if (kid != null) el.append(kid.nodeType ? kid : document.createTextNode(String(kid)));
  return el;
}
export const clear = (el) => { while (el.firstChild) el.firstChild.remove(); return el; };
export const f2 = (v) => (v == null ? "n/a" : Number(v).toFixed(2));
export const f3 = (v) => (v == null ? "n/a" : Number(v).toFixed(3));
export const pct = (v) => (v == null ? "n/a" : Number(v).toFixed(3));
export const SYS = { "rag-base": { cls: "base", name: "rag-base", blurb: "baseline RAG" }, "rag-lora": { cls: "lora", name: "rag-lora", blurb: "RAG + LoRA" } };
export const STATUS_SYMBOL = { answered: "✓", abstained: "–", rejected: "✕" };
