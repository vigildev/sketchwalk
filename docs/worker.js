// Runs the engine off the main thread, so typing and the map never stutter.
import { start } from "./engine.js"; import { words } from "./words.js";
const total = {}, got = {};
const report = () => postMessage({ type: "load", got, total });
async function get(name, bytes, want) {
  total[want] = (total[want] || 0) + bytes;
  const r = await fetch("data/" + name);
  if (!r.ok) throw new Error(name + " did not download (" + r.status + ")");
  const reader = r.body.getReader(), parts = []; let n = 0, last = 0;
  for (;;) { const { done, value } = await reader.read(); if (done) break; parts.push(value); n += value.length; got[want] = (got[want] || 0) + value.length; if (performance.now() - last > 120) { last = performance.now(); report(); } }
  report();
  const b = new Blob(parts), head = new Uint8Array(await b.slice(0, 2).arrayBuffer());
  if (head[0] !== 0x1f || head[1] !== 0x8b) return new Uint8Array(await b.arrayBuffer());   // the host already unpacked it
  return new Uint8Array(await new Response(b.stream().pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
}
let engine, titles, sharp = false; const texts = {}, dec = new TextDecoder();
const text = (c) => texts[c] || (texts[c] = fetch(`data/text/${c}.gz`).then(async (r) => { if (!r.ok) throw 0; const b = await r.blob(), h = new Uint8Array(await b.slice(0, 2).arrayBuffer()); return (h[0] === 0x1f ? await new Response(b.stream().pipeThrough(new DecompressionStream("gzip"))).text() : await b.text()).split("\n"); }).catch(() => { delete texts[c]; return []; }));
let latest = 0, bm = null;
onmessage = async ({ data }) => {
  if (data.type === "words") {                                // the whole text, so that ordinary word search can be run next to ours
    try { if (!bm) { const n = Math.ceil(titles.length / 2048), b = words(titles); let got = 0, next = 0; await Promise.all(Array.from({ length: 6 }, async () => { while (next < n) { const c = next++, t = await text(c); if (!t.length) throw 0; b.add(c, t); postMessage({ type: "text-load", got: ++got, of: n }); } })); bm = b; } postMessage({ type: "plain", n: data.n, q: data.q, ids: bm.ask(data.q).ids }); } catch { postMessage({ type: "text-failed" }); } return;
  }
  if (data.type === "ask") {
    if (!engine) return; latest = data.n; await 0; if (data.n !== latest) return;
    const r = engine.ask(data.q, 10), heat = engine.glow(titles.length);
    postMessage({ type: "answer", n: data.n, q: data.q, words: r.words, think: r.think, compare: r.compare, sharp, heat, hits: r.ids.map((id, i) => ({ id, title: titles[id], score: r.scores[i] })) }, [heat.buffer]);
    const snips = await Promise.all(r.ids.map(async (id) => (await text(id >> 11))[id & 2047] || ""));
    postMessage({ type: "text", n: data.n, snips });
    if (bm && data.n === latest) postMessage({ type: "plain", n: data.n, q: data.q, ids: bm.ask(data.q).ids });
  }
};
(async () => {
  try {
    const mb = (x) => x * 1e6;
    const first = (async () => { const [p, t] = await Promise.all([get("map.bin.gz", mb(.8), "map"), get("titles.txt.gz", mb(1.94), "map")]); titles = dec.decode(t).split("\n"); postMessage({ type: "map", points: p, titles }, [p.buffer]); })();
    const [w, m, s] = await Promise.all([get("engine.wasm", 55891, "engine"), get("model.bin.gz", mb(21.05), "model"), get("sketches.bin.gz", mb(13.55), "sketches"), first]);
    const e = await start(w); e.model(m); e.sketches(s); engine = e; postMessage({ type: "ready" });
    const half = 17060632, plan = e.planesBuffer(half * 2); plan.set(await get("sharpen-0.bin.gz", mb(17.07), "sharpen"), 0); plan.set(await get("sharpen-1.bin.gz", mb(17.07), "sharpen"), half); plan.done(); sharp = true; postMessage({ type: "sharp" });
  } catch (err) { postMessage({ type: "error", ready: !!engine, message: String(err && err.message || err) }); }
})();
