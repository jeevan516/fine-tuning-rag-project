import { api } from "./api.js";
import { h, clear } from "./dom.js";
import { evidencePanel, answerCard, waitingCard, skeletonEvidence } from "./cards.js";

const PHASE_TEXT = {
  "loading-retriever": "Loading the retriever (MiniLM + Qdrant). This only happens on the first live question and can take up to two minutes on CPU.",
  "loading-model": "Loading the language model and the adapter. First live answer only.",
  generating: "Generating on CPU. A 135M model needs about 10 to 30 seconds per answer.",
};

export function initAsk(boot) {
  const form = document.getElementById("ask-form");
  const input = document.getElementById("q");
  const go = document.getElementById("go");
  const count = document.getElementById("q-count");
  const chips = document.getElementById("chips");
  const out = document.getElementById("ask-out");
  const msg = document.getElementById("ask-msg");
  const max = boot.max_chars;
  let running = false;

  document.getElementById("q-hint").textContent = api.demo
    ? "Recorded demo: pick one of the recorded questions. Typing a new question needs the live app, which runs the models on your machine."
    : "Models load on your first question and unload after about " + Math.round(boot.idle_unload_seconds / 60) + " minutes without use. One answer is generated at a time.";
  if (api.demo) input.setAttribute("placeholder", "Pick a recorded question below");

  function updateCount() {
    const n = [...input.value].length;
    count.textContent = `${n} / ${max}`;
    count.classList.toggle("over", n > max);
    go.disabled = running || n > max;
  }
  input.addEventListener("input", updateCount);
  updateCount();

  for (const ex of boot.examples) {
    chips.append(h("button", { class: "chip", type: "button", "aria-pressed": "false", onclick: (e) => { input.value = ex.question; updateCount(); mark(e.currentTarget); run(); } },
      ex.question, ex.note ? h("span", { class: "note" }, `(${ex.note})`) : null));
  }
  function mark(btn) { chips.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", String(c === btn))); }

  form.addEventListener("submit", (e) => { e.preventDefault(); chips.querySelectorAll(".chip").forEach((c) => c.setAttribute("aria-pressed", "false")); run(); });

  function showMsg(text, kind) { clear(msg); if (text) msg.append(h("div", { class: `msg ${kind || "info"}`, role: kind === "err" ? "alert" : "status" }, text)); }

  let poll = null;
  function startPoll(waitEls) {
    stopPoll();
    if (api.demo) return;
    const tick = async () => {
      try {
        const st = await api.status();
        const text = PHASE_TEXT[st.phase];
        if (text) showMsg(text, "info");
        waitEls.forEach((n) => { if (n.isConnected && text) n.textContent = text.split(".")[0] + "."; });
      } catch { /* ignore */ }
    };
    tick();
    poll = setInterval(tick, 2000);
  }
  function stopPoll() { if (poll) clearInterval(poll); poll = null; }

  async function run() {
    const question = input.value.trim();
    if (running || !question || [...question].length > max) return;
    running = true; updateCount(); go.textContent = "Working…";
    out.setAttribute("aria-busy", "true");
    showMsg("");
    clear(out);
    out.append(skeletonEvidence());
    const twins = h("div", { class: "twins" });
    const slotBase = h("div", {}, waitingCard("rag-base", "Waiting for the evidence…"));
    const slotLora = h("div", {}, waitingCard("rag-lora", "Queued behind rag-base…"));
    twins.append(slotBase, slotLora);
    out.append(twins);
    startPoll([...twins.querySelectorAll(".wait-text")]);
    let shown = false;
    try {
      const ev = await api.evidence(question);
      out.firstChild.replaceWith(evidencePanel(ev, ev.expected_sources));
      shown = true;
      for (const [system, slot, side] of [["rag-base", slotBase, "l"], ["rag-lora", slotLora, "r"]]) {
        const w = slot.querySelector(".wait-text");
        if (w) w.textContent = system === "rag-base" ? "Writing the answer…" : "Writing the answer (after rag-base)…";
        const a = await api.answer(system, question);
        slot.replaceChildren(answerCard(system, a, side));
      }
      showMsg("");
    } catch (error) {
      if (!shown) clear(out);
      else out.querySelectorAll(".twin[aria-busy]").forEach((n) => n.remove());
      const retry = error.status === 429 ? " You can try again in a moment." : "";
      showMsg(error.message + (error.status === 429 && !error.message.includes("try again") ? retry : ""), "err");
    } finally {
      stopPoll();
      running = false; go.textContent = "Ask both"; updateCount();
      out.setAttribute("aria-busy", "false");
    }
  }
  return { run };
}
