import { api } from "./api.js";
import { h } from "./dom.js";
import { initAsk } from "./ask.js";
import { initBenchmark } from "./bench.js";

const LIMITS = [
  ["A tiny model.", "SmolLM2-135M is far smaller than anything you would ship. Many of its answers are cited but off target; a valid citation is not a correct answer."],
  ["15 training examples.", "The adapter saw 15 examples. Falling loss on them says little about new questions, and the benchmark shows raw coverage barely moved (0.600 to 0.650)."],
  ["14 held-out cases, one seed.", "One win and no loss is a signal, not a proof. The recommendation is REVISE, not KEEP, for exactly this reason."],
  ["The gate is not perfect.", "2 of 4 unsupported questions pass the gate because they share vocabulary with the policies. Both systems then answer from the nearest weak match."],
  ["The citation check is strict, not smart.", "It checks that cited ids were retrieved. It cannot tell whether the text is right. Most answers from both systems are withheld by it."],
  ["Fictional data.", "Northstar and its policies are made up for the course. Do not use these answers for real customers."],
];

function route() {
  const name = (location.hash.match(/^#\/(\w+)/) || [])[1] || "ask";
  const tab = ["ask", "benchmark", "about"].includes(name) ? name : "ask";
  for (const id of ["ask", "benchmark", "about"]) document.getElementById(`view-${id}`).hidden = id !== tab;
  document.querySelectorAll(".tabs a").forEach((a) => { if (a.dataset.tab === tab) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  document.title = `${{ ask: "Ask", benchmark: "Benchmark", about: "How it works" }[tab]} · Twin Desk`;
  if (tab === "benchmark") initBenchmark();
}

function theme() {
  const btn = document.getElementById("theme-btn");
  const dark = () => (document.documentElement.getAttribute("data-theme") || (matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light")) === "dark";
  const paint = () => { btn.setAttribute("aria-pressed", String(dark())); btn.textContent = dark() ? "Light" : "Dark"; btn.setAttribute("aria-label", dark() ? "Switch to light theme" : "Switch to dark theme"); };
  btn.addEventListener("click", () => {
    const next = dark() ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    try { localStorage.setItem("twin-theme", next); } catch { /* ignore */ }
    paint();
  });
  paint();
}

async function main() {
  theme();
  document.getElementById("limits").append(...LIMITS.map(([b, t]) => h("div", { class: "limit" }, h("b", {}, b), t)));
  const chip = document.getElementById("mode-chip"), text = document.getElementById("mode-text");
  let boot;
  try { boot = await api.bootstrap(); } catch (e) {
    text.textContent = "Offline";
    document.getElementById("ask-msg").append(h("div", { class: "msg err", role: "alert" }, e.message));
    window.addEventListener("hashchange", route); route();
    return;
  }
  if (api.demo) {
    const banner = document.getElementById("demo-banner");
    banner.hidden = false;
    banner.append(h("strong", {}, "Recorded demo."), h("span", {}, boot.demo_note || "These are real answers recorded from the running app. No model and no server run here."),
      boot.portfolio ? h("a", { href: boot.portfolio }, "Back to the portfolio") : null);
    chip.classList.remove("idle"); text.textContent = "Recorded demo";
  } else {
    const refresh = async () => {
      try { const st = await api.status(); const loaded = st.retriever_loaded || st.generator_loaded; chip.classList.toggle("idle", !loaded); text.textContent = loaded ? (st.phase === "generating" ? "Generating" : "Models loaded") : "Live, models idle"; } catch { chip.classList.add("idle"); text.textContent = "Offline"; }
    };
    refresh(); setInterval(refresh, 10000);
  }
  initAsk(boot);
  window.addEventListener("hashchange", route);
  route();
}
main();
