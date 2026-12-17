import { api } from "./api.js";
import { h, clear, f2, f3 } from "./dom.js";
import { badge, miniStatus, answerCard, evidencePanel } from "./cards.js";
import { scatter, scatterLegend, scatterTable, lossChart, lossTable } from "./charts.js";

let loaded = false;

export async function initBenchmark() {
  if (loaded) return;
  const body = document.getElementById("bench-body");
  let data;
  try { data = await api.benchmark(); } catch (e) { clear(body); body.append(h("div", { class: "msg err", role: "alert" }, e.message)); return; }
  loaded = true;
  clear(body);
  body.append(recommendation(data), aggregate(data), cases(data), h("div", { class: "two-col" }, thresholds(data), training(data)));
}

function recommendation(d) {
  const r = d.recommendation;
  const cls = r.verdict === "KEEP" ? "keep" : r.verdict === "REJECT" ? "reject" : "";
  return h("section", { class: "panel verdict-card fade-in", "aria-labelledby": "rec-h" },
    h("div", { class: `verdict-pill ${cls}`, role: "img", "aria-label": `Recommendation ${r.verdict}` }, r.verdict),
    h("div", { class: "body" }, h("h2", { id: "rec-h" }, "Is the adapter worth it?"),
      h("p", {}, r.summary),
      h("p", { class: "small muted" }, h("b", {}, "Measured: "), r.measured),
      h("p", { class: "small muted" }, h("b", {}, "Decision rule (fixed before the run): "), r.rule)));
}

const METRICS = [
  ["coverage", "Served coverage", "required terms present in the served answer", 3],
  ["raw_coverage", "Raw coverage", "before the citation check withholds anything", 3],
  ["faithfulness", "Faithfulness", "answered with valid, retrieved citations", 3],
  ["style", "Style (served)", "concise first sentence, short, no hedge", 3],
  ["decision_accuracy", "Decision accuracy", "right call: answer supported, abstain unsupported", 3],
  ["mean_latency_seconds", "Mean latency (s)", "CPU, noisy; follows answer length", 1],
];

function aggregate(d) {
  const b = d.aggregate["rag-base"], l = d.aggregate["rag-lora"];
  const rows = METRICS.map(([k, name, hint, dp]) => {
    const dv = l[k] - b[k];
    const good = k !== "mean_latency_seconds";
    const cls = Math.abs(dv) < 1e-9 || !good ? "" : dv > 0 ? "win" : "loss";
    return h("tr", {}, h("td", {}, h("b", {}, name), h("br"), h("span", { class: "small muted" }, hint)),
      h("td", { class: "num" }, Number(b[k]).toFixed(dp)), h("td", { class: "num" }, Number(l[k]).toFixed(dp)),
      h("td", { class: `num ${cls}` }, `${dv > 0 ? "+" : ""}${dv.toFixed(dp)}`));
  });
  const sc = (n) => `${d.aggregate[n].status_counts.answered} / ${d.aggregate[n].status_counts.abstained} / ${d.aggregate[n].status_counts.rejected}`;
  rows.push(h("tr", {}, h("td", {}, h("b", {}, "Answered / abstained / rejected"), h("br"), h("span", { class: "small muted" }, "14 shared held-out cases")), h("td", { class: "num" }, sc("rag-base")), h("td", { class: "num" }, sc("rag-lora")), h("td", { class: "num" }, "")));
  const r = d.retrieval;
  const judge = d.judge && d.judge.scores["rag-base"] ? h("p", { class: "small muted" }, `Separate LLM judge (${d.judge.model}, 1 to 5, 10 supported cases): grounded ${d.judge.scores["rag-base"].grounded_mean.toFixed(1)} vs ${d.judge.scores["rag-lora"].grounded_mean.toFixed(1)}, helpful ${d.judge.scores["rag-base"].helpful_mean.toFixed(1)} vs ${d.judge.scores["rag-lora"].helpful_mean.toFixed(1)}. It scores raw text, so it is a different question from the served metrics above.`) : null;
  return h("section", { class: "panel", "aria-labelledby": "agg-h" },
    h("header", {}, h("h3", { id: "agg-h" }, "Aggregate, same 14 held-out cases"), h("span", { class: "muted small" }, `Retrieval is shared: recall@${r.top_k} ${f3(r.recall_at_k)}, MRR ${f3(r.mrr)}. Gate passed ${r.gate_supported_passed}/${r.gate_supported_total} supported and stopped ${r.gate_unsupported_abstained}/${r.gate_unsupported_total} unsupported.`)),
    h("div", { class: "table-wrap" }, h("table", {},
      h("caption", { class: "sr-only" }, "Aggregate metrics, rag-base versus rag-lora"),
      h("thead", {}, h("tr", {}, h("th", { scope: "col" }, "Metric"), h("th", { scope: "col", class: "th-base" }, h("span", { class: "dot", "aria-hidden": "true" }), "rag-base"), h("th", { scope: "col", class: "th-lora" }, h("span", { class: "dot", "aria-hidden": "true" }), "rag-lora"), h("th", { scope: "col" }, "Change"))),
      h("tbody", {}, rows))), judge);
}

const FILTERS = [
  ["all", "All 14"],
  ["supported", "Supported"],
  ["unsupported", "Unsupported"],
  ["differs", "Systems differ"],
  ["base-rej", "rag-base rejected"],
  ["lora-rej", "rag-lora rejected"],
  ["gate-miss", "Gate let an unsupported one through"],
];
const TEST = {
  all: () => true,
  supported: (c) => c.supported,
  unsupported: (c) => !c.supported,
  differs: (c) => c["rag-base"].status !== c["rag-lora"].status || c["rag-base"].answer !== c["rag-lora"].answer,
  "base-rej": (c) => c["rag-base"].status === "rejected",
  "lora-rej": (c) => c["rag-lora"].status === "rejected",
  "gate-miss": (c) => !c.supported && c.gate.answerable,
};

function cases(d) {
  const list = h("div", { class: "cases" });
  const count = h("span", { class: "muted small", role: "status" });
  let filter = "all", term = "";
  const chips = h("div", { class: "chips", role: "group", "aria-label": "Filter cases" });
  const search = h("input", { type: "search", "aria-label": "Search questions", placeholder: "Search questions", oninput: (e) => { term = e.target.value.toLowerCase(); draw(); } });
  FILTERS.forEach(([k, label]) => chips.append(h("button", { class: "chip", type: "button", "aria-pressed": String(k === filter), "data-k": k, onclick: () => { filter = k; chips.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", String(c.dataset.k === k))); draw(); } }, label)));
  function draw() {
    clear(list);
    const shown = d.cases.filter((c) => TEST[filter](c) && (!term || c.question.toLowerCase().includes(term) || c.id.includes(term)));
    count.textContent = `${shown.length} of ${d.cases.length} cases`;
    if (!shown.length) list.append(h("p", { class: "muted" }, "No case matches this filter."));
    for (const c of shown) {
      const differs = TEST.differs(c);
      const det = h("details", { class: "case" },
        h("summary", {},
          h("div", {}, h("div", { class: "q" }, c.question), h("div", { class: "sub" }, `${c.id} · ${c.supported ? "supported" : "unsupported"} · gate ${c.gate.answerable ? "passed" : "stopped"}`)),
          differs ? h("span", { class: "diff hide-sm" }, "differs") : h("span", { class: "hide-sm" }),
          miniStatus("rag-base", c["rag-base"].status), miniStatus("rag-lora", c["rag-lora"].status)));
      det.addEventListener("toggle", () => {
        if (det.open && !det.querySelector(".inner")) {
          const ev = { hits: c.evidence, gate: { ...c.gate, dense_min: d.calibration.dense_min, lexical_min: d.calibration.lexical_min, dense_ok: c.gate.dense >= d.calibration.dense_min, lexical_ok: c.gate.lexical >= d.calibration.lexical_min }, seconds: null };
          const ans = (sys) => ({ ...c[sys], model: sys === "rag-lora" ? "SmolLM2-135M-Instruct with LoRA adapter" : "SmolLM2-135M-Instruct, unchanged base model" });
          det.append(h("div", { class: "inner" }, evidencePanel(ev, c.expected_sources), h("div", { class: "twins" }, answerCard("rag-base", ans("rag-base"), "l"), answerCard("rag-lora", ans("rag-lora"), "r"))));
        }
      });
      list.append(det);
    }
  }
  draw();
  return h("section", { class: "panel", "aria-labelledby": "cases-h" },
    h("header", {}, h("h3", { id: "cases-h" }, "Per-case comparison"), count),
    h("div", { class: "toolbar" }, search, chips), list);
}

function thresholds(d) {
  const cal = d.calibration;
  const { svg, evalGroup } = scatter(cal);
  const toggle = h("button", { class: "chip", type: "button", "aria-pressed": "true", onclick: (e) => { const on = e.currentTarget.getAttribute("aria-pressed") !== "true"; e.currentTarget.setAttribute("aria-pressed", String(on)); evalGroup.setAttribute("display", on ? "inline" : "none"); } }, "Show held-out cases");
  const view = h("div", {}, svg);
  const tableBtn = h("button", { class: "chip", type: "button", "aria-pressed": "false", onclick: (e) => {
    const on = e.currentTarget.getAttribute("aria-pressed") !== "true";
    e.currentTarget.setAttribute("aria-pressed", String(on));
    clear(view); view.append(on ? scatterTable(cal) : svg);
  } }, "Show as table");
  const sd = cal.single_signal.dense, sl = cal.single_signal.lexical;
  return h("section", { class: "panel", "aria-labelledby": "th-h" },
    h("header", {}, h("h3", { id: "th-h" }, "Threshold evidence"), h("span", { class: "muted small" }, "26 calibration questions, thresholds frozen before the benchmark")),
    h("p", { class: "small muted" }, "Neither signal alone separates supported from unsupported questions: the weakest supported dense score is below the strongest unsupported one, and the same holds for lexical support. The gate needs both, and still misses near-domain questions."),
    h("div", { class: "toolbar" }, toggle, tableBtn), view, scatterLegend(),
    h("div", { class: "facts" },
      fact(`${cal.dense_min} / ${cal.lexical_min}`, "frozen dense / lexical thresholds"),
      fact(`${(cal.accuracy * 100).toFixed(1)}%`, "calibration decision accuracy"),
      fact(`${(sd.best_single_threshold_accuracy * 100).toFixed(1)}% / ${(sl.best_single_threshold_accuracy * 100).toFixed(1)}%`, "best dense-only / lexical-only accuracy"),
      fact(`${f3(sd.gap)}`, "dense gap (negative = overlap)")));
}
const fact = (b, t) => h("div", { class: "fact" }, h("b", {}, b), h("span", {}, t));

function training(d) {
  const t = d.training;
  const view = h("div", {}, lossChart(t));
  const btn = h("button", { class: "chip", type: "button", "aria-pressed": "false", onclick: (e) => { const on = e.currentTarget.getAttribute("aria-pressed") !== "true"; e.currentTarget.setAttribute("aria-pressed", String(on)); clear(view); view.append(on ? lossTable(t) : lossChart(t)); } }, "Show as table");
  return h("section", { class: "panel", "aria-labelledby": "tr-h" },
    h("header", {}, h("h3", { id: "tr-h" }, "Training loss"), h("span", { class: "muted small" }, "not used in the decision")),
    h("p", { class: "small muted" }, "Loss on answer tokens only, 8 epochs, batch size 1. It fell from " + f3(t.epoch_losses[0]) + " to " + f3(t.epoch_losses[t.epoch_losses.length - 1]) + ", yet raw coverage moved only from 0.600 to 0.650: lower loss on 15 examples is not better answers on new questions."),
    h("div", { class: "toolbar" }, btn), view,
    h("div", { class: "facts" },
      fact(t.trainable_parameters.toLocaleString("en-US"), `trainable of ${t.total_parameters.toLocaleString("en-US")} (${t.trainable_percentage}%)`),
      fact(`r ${t.rank}, alpha ${t.alpha}`, `LoRA on ${t.targets.join(", ")}`),
      fact(`${t.examples}`, `training examples (${t.excluded.length} near-duplicate of an eval case removed)`),
      fact(`${Math.round(t.seconds / 60)} min`, `on ${t.device}`)));
}
