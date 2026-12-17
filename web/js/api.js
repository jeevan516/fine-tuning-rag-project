/* One place for every request. The static demo defines window.TWIN_DEMO with the same four methods. */
async function call(path, body) {
  let res;
  try {
    res = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : undefined);
  } catch {
    const e = new Error("Cannot reach the server. Is it running?");
    e.status = 0;
    throw e;
  }
  if (!res.ok) {
    let detail = `Request failed (${res.status}).`;
    try { const j = await res.json(); if (typeof j.detail === "string") detail = j.detail; else if (Array.isArray(j.detail)) detail = "That input is not valid."; } catch { /* keep default */ }
    const e = new Error(detail);
    e.status = res.status;
    e.retryAfter = Number(res.headers.get("Retry-After")) || 0;
    throw e;
  }
  return res.json();
}

const live = {
  demo: false,
  bootstrap: () => call("api/bootstrap"),
  status: () => call("api/status"),
  benchmark: () => call("api/benchmark"),
  evidence: (question) => call("api/evidence", { question }),
  answer: (system, question) => call("api/answer", { system, question }),
};
export const api = window.TWIN_DEMO || live;
