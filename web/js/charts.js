import { s, h, f3, clear } from "./dom.js";

const W = 760, H = 460, M = { l: 56, r: 16, t: 16, b: 52 };

function scale(domain, range) {
  const [d0, d1] = domain, [r0, r1] = range;
  return (v) => r0 + ((v - d0) / (d1 - d0)) * (r1 - r0);
}

let tip;
function tooltip() {
  if (!tip) { tip = h("div", { class: "tip", role: "tooltip", hidden: true }); document.body.append(tip); }
  return tip;
}
function bindTip(el, text) {
  const t = tooltip();
  const show = (x, y) => { t.textContent = text; t.hidden = false; t.style.left = `${Math.min(x + 12, window.innerWidth - 330)}px`; t.style.top = `${y + 12}px`; };
  el.addEventListener("mousemove", (e) => show(e.clientX, e.clientY));
  el.addEventListener("mouseleave", () => { t.hidden = true; });
  el.addEventListener("focus", () => { const r = el.getBoundingClientRect(); show(r.left, r.bottom); });
  el.addEventListener("blur", () => { t.hidden = true; });
}

/* Gate evidence: every calibration question as dense vs lexical, plus the frozen cut lines.
   Shape and fill carry the class as well as colour (circle = supported, diamond = unsupported). */
export function scatter(cal) {
  const x = scale([0.1, 0.9], [M.l, W - M.r]);
  const y = scale([0, 1], [H - M.b, M.t]);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${W} ${H}`, role: "img", "aria-labelledby": "sc-t sc-d" },
    s("title", { id: "sc-t" }, "Gate calibration scatter"),
    s("desc", { id: "sc-d" }, `Each point is a question: dense cosine on the horizontal axis, lexical support on the vertical axis. The frozen thresholds are dense ${cal.dense_min} and lexical ${cal.lexical_min}. Supported and unsupported questions overlap, so no cut line separates them.`));
  for (let v = 0.1; v <= 0.901; v += 0.1) {
    svg.append(s("line", { class: "grid", x1: x(v), x2: x(v), y1: M.t, y2: H - M.b }), s("text", { x: x(v), y: H - M.b + 20, "text-anchor": "middle" }, v.toFixed(1)));
  }
  for (let v = 0; v <= 1.001; v += 0.2) {
    svg.append(s("line", { class: "grid", x1: M.l, x2: W - M.r, y1: y(v), y2: y(v) }), s("text", { x: M.l - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(1)));
  }
  svg.append(
    s("line", { class: "axis", x1: M.l, x2: W - M.r, y1: H - M.b, y2: H - M.b }),
    s("line", { class: "axis", x1: M.l, x2: M.l, y1: M.t, y2: H - M.b }),
    s("text", { x: (M.l + W - M.r) / 2, y: H - 8, "text-anchor": "middle" }, "dense: best cosine in top 3"),
    s("text", { x: 14, y: (M.t + H - M.b) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(M.t + H - M.b) / 2})` }, "lexical: best idf overlap"),
    s("rect", { class: "zone", x: x(cal.dense_min), y: M.t, width: W - M.r - x(cal.dense_min), height: y(cal.lexical_min) - M.t }),
    s("line", { class: "cut", x1: x(cal.dense_min), x2: x(cal.dense_min), y1: M.t, y2: H - M.b }),
    s("line", { class: "cut", x1: M.l, x2: W - M.r, y1: y(cal.lexical_min), y2: y(cal.lexical_min) }),
    s("text", { class: "lbl", x: x(cal.dense_min) + 6, y: M.t + 14 }, `dense ≥ ${cal.dense_min}`),
    s("text", { class: "lbl", x: M.l + 6, y: y(cal.lexical_min) - 6 }, `lexical ≥ ${cal.lexical_min}`));
  const mk = (p, kind) => {
    const cx = x(Math.max(0.1, Math.min(0.9, p.dense))), cy = y(Math.min(1, p.lexical));
    const label = `${p.id}: ${p.supported ? "supported" : "unsupported"}, cosine ${f3(p.dense)}, lexical ${f3(p.lexical)}`;
    let el;
    if (kind === "cal") {
      el = p.supported
        ? s("circle", { class: "pt pt-sup", cx, cy, r: 7, tabindex: 0, role: "img", "aria-label": label })
        : s("path", { class: "pt pt-unsup", d: `M${cx} ${cy - 9} L${cx + 9} ${cy} L${cx} ${cy + 9} L${cx - 9} ${cy} Z`, tabindex: 0, role: "img", "aria-label": label });
    } else {
      el = s("rect", { class: `pt pt-eval ${p.supported ? "sup" : "unsup"}`, x: cx - 6, y: cy - 6, width: 12, height: 12, tabindex: 0, role: "img", "aria-label": `held-out ${label}` });
    }
    bindTip(el, kind === "cal" ? label : `held-out ${label}`);
    return el;
  };
  const g = s("g", { class: "cal-points" }, cal.points.map((p) => mk(p, "cal")));
  const ge = s("g", { class: "eval-points" }, cal.eval_points.map((p) => mk(p, "eval")));
  svg.append(g, ge);
  return { svg, evalGroup: ge };
}

export function scatterLegend() {
  const icon = (shape) => s("svg", { viewBox: "0 0 16 16", "aria-hidden": "true" }, shape);
  return h("div", { class: "legend" },
    h("span", {}, icon(s("circle", { cx: 8, cy: 8, r: 6, class: "pt-sup" })), "calibration, supported"),
    h("span", {}, icon(s("path", { d: "M8 1 L15 8 L8 15 L1 8 Z", class: "pt-unsup" })), "calibration, unsupported"),
    h("span", {}, icon(s("rect", { x: 2, y: 2, width: 12, height: 12, class: "pt-eval sup" })), "held-out case (outline)"),
    h("span", {}, icon(s("line", { x1: 0, x2: 16, y1: 8, y2: 8, class: "cut" })), "frozen threshold"));
}

export function scatterTable(cal) {
  const rows = [...cal.points.map((p) => ({ ...p, set: "calibration" })), ...cal.eval_points.map((p) => ({ ...p, set: "held-out" }))];
  const tbl = h("table", {}, h("caption", { class: "sr-only" }, "Gate signals per question"),
    h("thead", {}, h("tr", {}, ["Question id", "Set", "Class", "Cosine", "Lexical", "Gate"].map((c) => h("th", { scope: "col" }, c)))),
    h("tbody", {}, rows.map((p) => {
      const pass = p.dense >= cal.dense_min && p.lexical >= cal.lexical_min;
      return h("tr", {}, h("td", {}, p.id), h("td", {}, p.set), h("td", {}, p.supported ? "supported" : "unsupported"), h("td", { class: "num" }, f3(p.dense)), h("td", { class: "num" }, f3(p.lexical)), h("td", {}, pass ? "pass" : "stop"));
    })));
  return h("div", { class: "table-wrap" }, tbl);
}

/* Training loss: mean loss per epoch (line) over every optimisation step (grey points). */
export function lossChart(tr) {
  const steps = tr.step_losses, epochs = tr.epoch_losses;
  const w = 620, hh = 340, m = { l: 52, r: 16, t: 16, b: 44 };
  const maxY = Math.ceil(Math.max(...steps) * 2) / 2;
  const x = scale([0, steps.length], [m.l, w - m.r]);
  const y = scale([0, maxY], [hh - m.b, m.t]);
  const svg = s("svg", { class: "chart", viewBox: `0 0 ${w} ${hh}`, role: "img", "aria-labelledby": "lc-t lc-d" },
    s("title", { id: "lc-t" }, "Training loss"),
    s("desc", { id: "lc-d" }, `Mean loss per epoch falls from ${f3(epochs[0])} to ${f3(epochs[epochs.length - 1])} over ${epochs.length} epochs; single steps are noisy.`));
  for (let v = 0; v <= maxY + 0.001; v += 0.5) {
    svg.append(s("line", { class: "grid", x1: m.l, x2: w - m.r, y1: y(v), y2: y(v) }), s("text", { x: m.l - 8, y: y(v) + 4, "text-anchor": "end" }, v.toFixed(1)));
  }
  const per = steps.length / epochs.length;
  epochs.forEach((_, i) => svg.append(s("text", { x: x((i + 0.5) * per), y: hh - m.b + 20, "text-anchor": "middle" }, String(i + 1))));
  svg.append(
    s("line", { class: "axis", x1: m.l, x2: w - m.r, y1: hh - m.b, y2: hh - m.b }),
    s("line", { class: "axis", x1: m.l, x2: m.l, y1: m.t, y2: hh - m.b }),
    s("text", { x: (m.l + w - m.r) / 2, y: hh - 6, "text-anchor": "middle" }, "epoch"),
    s("text", { x: 14, y: (m.t + hh - m.b) / 2, "text-anchor": "middle", transform: `rotate(-90 14 ${(m.t + hh - m.b) / 2})` }, "cross-entropy on answer tokens"));
  steps.forEach((v, i) => svg.append(s("circle", { class: "steps", cx: x(i + 0.5), cy: y(v), r: 2.5 })));
  const pts = epochs.map((v, i) => [x((i + 0.5) * per), y(v)]);
  svg.append(s("polyline", { class: "line", points: pts.map((p) => p.join(",")).join(" ") }));
  pts.forEach((p, i) => {
    const c = s("circle", { class: "mark pt", cx: p[0], cy: p[1], r: 5.5, tabindex: 0, role: "img", "aria-label": `epoch ${i + 1} mean loss ${f3(epochs[i])}` });
    bindTip(c, `epoch ${i + 1}: mean loss ${f3(epochs[i])}`);
    svg.append(c);
  });
  svg.append(s("text", { class: "lbl", x: pts[0][0] + 10, y: pts[0][1] - 10 }, f3(epochs[0])), s("text", { class: "lbl", x: pts[pts.length - 1][0] - 4, y: pts[pts.length - 1][1] - 12, "text-anchor": "end" }, f3(epochs[epochs.length - 1])));
  return svg;
}

export function lossTable(tr) {
  return h("div", { class: "table-wrap" }, h("table", {}, h("caption", { class: "sr-only" }, "Mean training loss per epoch"),
    h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Epoch"), h("th", { scope: "col" }, "Mean loss"))),
    h("tbody", {}, tr.epoch_losses.map((v, i) => h("tr", {}, h("td", {}, i + 1), h("td", { class: "num" }, f3(v)))))));
}
export { clear };
