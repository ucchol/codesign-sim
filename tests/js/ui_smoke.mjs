// Browser smoke test of the site through the Chrome DevTools Protocol.
// Usage: serve site/ on :8123, start Chrome with --remote-debugging-port=9222, then
//   node tests/js/ui_smoke.mjs [outdir]
import { writeFileSync } from "node:fs";

const out = process.argv[2] || "/tmp";
const targets = await (await fetch("http://127.0.0.1:9222/json")).json();
const page = targets.find((t) => t.type === "page");
const ws = new WebSocket(page.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r));
let id = 0;
const pending = new Map();
const errors = [];
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); }
  if (msg.method === "Runtime.exceptionThrown") errors.push(msg.params.exceptionDetails.exception?.description || "exception");
  if (msg.method === "Runtime.consoleAPICalled" && msg.params.type === "error") errors.push(msg.params.args.map((a) => a.value).join(" "));
});
const send = (method, params = {}) => new Promise((r) => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });
const evaluate = async (expr) => (await send("Runtime.evaluate", { expression: expr, awaitPromise: true, returnByValue: true })).result?.result?.value;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
async function shot(name) {
  const r = await send("Page.captureScreenshot", { format: "png", captureBeyondViewport: true });
  writeFileSync(`${out}/ui_${name}.png`, Buffer.from(r.result.data, "base64"));
}
await send("Runtime.enable");
await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1360, height: 1900, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url: "http://127.0.0.1:8123/index.html" });
await sleep(2500);

const checks = [];
const check = (name, ok) => { checks.push([name, !!ok]); };

check("simulate readout", await evaluate(`document.querySelectorAll('#sim-out .readout dd').length >= 5`));
check("moe control hidden for dense model", await evaluate(`getComputedStyle(document.querySelector('.moe-only')).display === 'none'`));
await evaluate(`(() => { const f = document.querySelector('#sim-form'); f.mode.value = 'train'; f.dispatchEvent(new Event('change')); })()`);
check("train readout", await evaluate(`document.querySelector('#sim-out').textContent.includes('Model FLOPs utilisation')`));

await evaluate(`document.querySelector('#t-whatif').click()`);
await evaluate(`(() => { const f = document.querySelector('#wi-form'); f.bandwidth.value = 1; f.dispatchEvent(new Event('input')); })()`);
await sleep(300);
check("what-if speedup", await evaluate(`/\\d\\.\\d\\dx/.test(document.querySelector('#wi-out').textContent)`));
await shot("whatif");

await evaluate(`document.querySelector('#t-game').click()`);
await evaluate(`document.querySelector('#g-run').click()`);
for (let i = 0; i < 60 && !(await evaluate(`document.querySelector('#g-out').textContent.includes('Work per dollar')`)); i++) await sleep(500);
check("game solved", await evaluate(`document.querySelector('#g-out').textContent.includes('Each follower')`));
check("game value", await evaluate(`document.querySelector('#g-out .readout dd').textContent`) === "1.42x");
await shot("game");

await evaluate(`document.querySelector('#t-shard').click()`);
await evaluate(`document.querySelector('#s-opt').click()`);
await sleep(300);
check("sharding optimum", await evaluate(`document.querySelector('#s-out').textContent.includes('Exact optimum')`));
await shot("shard");

await evaluate(`document.querySelector('#t-verify').click()`);
await sleep(500);
check("verification loaded", await evaluate(`document.querySelectorAll('#v-out .checks li').length >= 6`));

await send("Emulation.setDeviceMetricsOverride", { width: 390, height: 1800, deviceScaleFactor: 1, mobile: true });
await evaluate(`document.querySelector('#t-sim').click(); window.scrollTo(0,0)`);
await sleep(400);
check("no horizontal overflow on mobile", await evaluate(`document.documentElement.scrollWidth <= 392`));
await shot("mobile");

for (const [n, ok] of checks) console.log(`${ok ? "pass" : "FAIL"}  ${n}`);
if (errors.length) console.log("console errors:", errors);
ws.close();
process.exit(checks.every((c) => c[1]) && !errors.length ? 0 : 1);
