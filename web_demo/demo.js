"use strict";
/* Static demo backend: answers the app's API calls from JSON recorded off the real running app and the stored
   benchmark (data/*.json). Loaded only by the demo build, before app.js. No model runs here; unrecorded
   questions are refused with a clear message. */
window.TWIN_DEMO = (() => {
  const cache = {};
  const load = (name) => (cache[name] ||= fetch(`data/${name}.json`).then((r) => {
    if (!r.ok) throw new Error(`demo data ${name}.json is missing`);
    return r.json();
  }));
  const norm = (q) => String(q).toLowerCase().replace(/\s+/g, " ").trim();
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const fail = (msg, status = 404) => { const e = new Error(msg); e.status = status; throw e; };
  const NOT_RECORDED = "Recorded demo: this question was not recorded. Pick one of the recorded questions, or run the app locally to ask anything.";
  async function record(question) {
    const asks = await load("asks");
    const rec = asks[norm(question)];
    if (!rec) fail(NOT_RECORDED);
    return rec;
  }
  return {
    demo: true,
    bootstrap: () => load("bootstrap"),
    status: async () => ({ phase: "idle", retriever_loaded: false, generator_loaded: false }),
    benchmark: () => load("benchmark"),
    async evidence(question) {
      const rec = await record(question);
      await sleep(450);
      return { question: rec.question, ...rec.evidence };
    },
    async answer(system, question) {
      const rec = await record(question);
      await sleep(rec.answers[system].status === "abstained" ? 250 : 900);
      return rec.answers[system];
    },
  };
})();
