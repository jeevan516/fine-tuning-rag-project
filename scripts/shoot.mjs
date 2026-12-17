// Headless Chrome over CDP (no dependencies): screenshots Twin Desk views, reports console errors, CSP violations
// and horizontal overflow. usage: node scripts/shoot.mjs <baseUrl> <outDir> [theme=light] [views=ask,benchmark,chart,about]
// env: SIZES=1440,390  FORMAT=webp|png  ASK="question text"  WAIT_MS=300000 (live answer wait)  FULL=0 (viewport only)
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";

const [base, outArg, theme = "light", onlyViews] = process.argv.slice(2);
const out = resolve(outArg);
mkdirSync(out, { recursive: true });
const CHROME = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
const FORMAT = process.env.FORMAT || "png";
const port = 9350 + Math.floor(Math.random() * 40);
const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${port}`, "--disable-gpu", "--hide-scrollbars", "--user-data-dir=" + out + "/.profile-" + port, "about:blank"], { stdio: "ignore" });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
let targets;
for (let i = 0; i < 60; i++) { try { targets = await (await fetch(`http://127.0.0.1:${port}/json`)).json(); if (targets.length) break; } catch {} await sleep(200); }
const ws = new WebSocket(targets.find((t) => t.type === "page").webSocketDebuggerUrl);
await new Promise((r) => (ws.onopen = r));
let id = 0; const pending = new Map(); const problems = [];
ws.onmessage = (m) => {
  const d = JSON.parse(m.data);
  if (d.id && pending.has(d.id)) { pending.get(d.id)(d.result ?? d.error); pending.delete(d.id); return; }
  if (d.method === "Runtime.exceptionThrown") problems.push("exception: " + d.params.exceptionDetails.text + " " + (d.params.exceptionDetails.exception?.description ?? ""));
  if (d.method === "Runtime.consoleAPICalled" && ["error", "warning"].includes(d.params.type)) problems.push("console." + d.params.type + ": " + d.params.args.map((a) => a.value ?? a.description).join(" "));
  if (d.method === "Log.entryAdded" && ["error", "warning"].includes(d.params.entry.level)) problems.push("log." + d.params.entry.level + ": " + d.params.entry.text + " " + (d.params.entry.url ?? ""));
};
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
await send("Page.enable"); await send("Runtime.enable"); await send("Log.enable");
const ev = async (expr) => { const r = await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true }); return r?.result?.value; };
const waitFor = async (cond, ms = 30000) => { const t = Date.now(); while (Date.now() - t < ms) { if (await ev(cond)) return true; await sleep(250); } console.log("  timeout waiting for", cond.slice(0, 100)); return false; };

const ALL = [[1920, 1080, "1920"], [1440, 900, "1440"], [1366, 768, "1366"], [390, 844, "390"]];
const SIZES = process.env.SIZES ? ALL.filter((x) => process.env.SIZES.split(",").includes(x[2])) : ALL;
const VIEWS = (onlyViews || "ask,benchmark,chart,about").split(",");
const ASK = process.env.ASK || "What is the usual standard shipping time?";
const WAIT = Number(process.env.WAIT_MS || 300000);
const report = [];
const ext = FORMAT === "webp" ? "webp" : "png";

async function shoot(name, w, hgt, clipSel) {
  const overflow = await ev(`document.documentElement.scrollWidth - window.innerWidth`);
  if (process.env.PROBE) console.log(name, await ev(`(()=>{const w=390;return [...document.querySelectorAll('body *')].filter(e=>e.getBoundingClientRect().width>390).slice(0,8).map(e=>e.tagName+'.'+e.className+' '+Math.round(e.getBoundingClientRect().right)).join(' | ')+' vw='+w+' sw='+document.documentElement.scrollWidth})()`));
  let clip;
  if (clipSel) {
    const r = await ev(`(()=>{const e=document.querySelector(${JSON.stringify(clipSel)});if(!e)return null;e.scrollIntoView({block:"start"});const b=e.getBoundingClientRect();return {x:b.left+scrollX,y:b.top+scrollY,w:b.width,h:b.height}})()`);
    if (r) { await send("Emulation.setDeviceMetricsOverride", { width: w, height: Math.max(hgt, Math.ceil(r.y + r.h + 40)), deviceScaleFactor: 1, mobile: w < 500 }); await sleep(300); clip = { x: r.x, y: r.y, width: r.w, height: r.h, scale: 1 }; }
  } else if (process.env.FULL !== "0") {
    const height = await ev(`Math.ceil(document.documentElement.scrollHeight)`);
    await send("Emulation.setDeviceMetricsOverride", { width: w, height: Math.min(height, 8000), deviceScaleFactor: 1, mobile: w < 500 });
    await sleep(300);
  }
  const shot = await send("Page.captureScreenshot", { format: FORMAT, quality: 88, ...(clip ? { clip } : {}) });
  writeFileSync(`${out}/${name}.${ext}`, Buffer.from(shot.data, "base64"));
  await send("Emulation.setDeviceMetricsOverride", { width: w, height: hgt, deviceScaleFactor: 1, mobile: w < 500 });
  report.push(`${name}: overflow ${overflow}px`);
}

for (const [w, hgt, tag] of SIZES) {
  await send("Emulation.setDeviceMetricsOverride", { width: w, height: hgt, deviceScaleFactor: 1, mobile: w < 500 });
  await send("Page.navigate", { url: `${base}/#/about` });
  await sleep(400);
  await ev(`localStorage.setItem('twin-theme','${theme}');true`);
  for (const view of VIEWS) {
    const route = view === "chart" ? "benchmark" : view;
    await send("Page.navigate", { url: `${base}/?t=${Date.now()}#/${route}` });
    await sleep(600);
    if (view === "ask") {
      await waitFor(`!!document.querySelector('#chips .chip')`);
      await ev(`(()=>{const c=[...document.querySelectorAll('#chips .chip')].find(x=>x.textContent.startsWith(${JSON.stringify(ASK)}));c.click();return true})()`);
      await waitFor(`document.querySelectorAll('#ask-out .twin:not([aria-busy])').length===2`, WAIT);
      await sleep(1000);
      await shoot(`ask-${tag}-${theme}`, w, hgt);
    } else if (view === "benchmark") {
      await waitFor(`!!document.querySelector('.verdict-pill')`);
      await sleep(500);
      await shoot(`benchmark-${tag}-${theme}`, w, hgt);
    } else if (view === "chart") {
      await waitFor(`!!document.querySelector('svg.chart')`);
      await sleep(500);
      await shoot(`chart-${tag}-${theme}`, w, hgt, "section[aria-labelledby=th-h]");
    } else if (view === "about") {
      await sleep(500);
      await shoot(`about-${tag}-${theme}`, w, hgt);
    } else if (view === "cases") {
      await waitFor(`!!document.querySelector('.case')`);
      await ev(`(()=>{const d=[...document.querySelectorAll('.case')].find(x=>x.textContent.includes('eval-standard-shipping'));d.open=true;return true})()`);
      await sleep(600);
      await shoot(`cases-${tag}-${theme}`, w, hgt);
    }
  }
}
console.log(report.join("\n"));
console.log(problems.length ? "PROBLEMS:\n" + [...new Set(problems)].join("\n") : "no console errors, warnings or CSP violations");
ws.close(); chrome.kill();
process.exit(0);
