const $ = (s) => document.querySelector(s), map = $("#map"), cv = $("canvas"), tags = $("#tags"), hits = $("#hits"), input = $("#q"), stat = $("#stat"), bar = $("#bar");
const EX = ["waking up but unable to move", "the smell after it rains", "being unable to recognise faces", "fear of small spaces", "person who walks in their sleep", "feeling homesick for the past"];
const vs = $("#vs"); let plain = {}, full = false, fetching = false; fetch("data/words.json").then((r) => r.json()).then((d) => { plain = d; compare(); }).catch(() => {});
let N = 0, titles = [], XY = null, areas = [], ready = false, asked = 0, last = null, view = { x: .5, y: .5, z: 1 }, over = null;

const from = new URLSearchParams(location.search).get("q"); if (from) input.value = from.slice(0, 300);
$("#try").append(...EX.map((t) => { const b = document.createElement("button"); b.type = "button"; b.textContent = t; b.onclick = () => { input.value = t; ask(); }; return b; }));

// ---- engine ----
const worker = new Worker("worker.js", { type: "module" });
const nf = new Intl.NumberFormat("en-GB"), ms = (t) => t < 10 ? t.toFixed(1) : Math.round(t);
const say = (...parts) => stat.replaceChildren(...parts.map((p) => { if (typeof p === "string") return p; const b = document.createElement("b"); b.textContent = p[0]; return b; }));
function ask() { const q = input.value.trim(); if (!ready) return; if (!q) { hits.replaceChildren(); last = null; glow(null); vs.hidden = true; say("Type anything: a question, a feeling, half a memory."); return; } worker.postMessage({ type: "ask", q, n: ++asked }); }
let wait; input.addEventListener("input", () => { clearTimeout(wait); wait = setTimeout(ask, 60); });
$("#f").addEventListener("submit", (e) => { e.preventDefault(); ask(); input.blur(); });
const stop = new Set("a an the of in on at to for and or is are was were be been that this it its by with from who what why how do does you your i we they have has had as not".split(" "));
const wordsOf = (s) => s.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "").match(/[\p{L}\p{N}]+/gu) || [], stem = (w) => w.replace(/(ing|ies|ed|s)$/, "").replace(/e$/, "");
worker.onmessage = ({ data: d }) => {
  if (d.type === "load") {
    const need = ["map", "engine", "model", "sketches"], sum = (o) => need.reduce((a, k) => a + (o[k] || 0), 0), a = sum(d.got), b = Math.max(sum(d.total), a);
    if (!ready) { bar.hidden = false; bar.firstElementChild.style.width = 100 * a / b + "%"; say("Downloading the language model and the index: ", [(a / 1e6).toFixed(0) + " of " + (b / 1e6).toFixed(0) + " MB"], ". After that it needs no server."); }
  } else if (d.type === "plain") { full = true; fetching = false; if (last && d.n === asked) { last.plain = d; } compare(); }
  else if (d.type === "text-load") { vs.querySelector("button")?.replaceChildren(`Getting the text: ${d.got} of ${d.of}`); }
  else if (d.type === "text-failed") { fetching = false; compare(); }
  else if (d.type === "map") { titles = d.titles; N = titles.length; setMap(d.points); }
  else if (d.type === "ready") { ready = true; bar.hidden = true; ask(); }
  else if (d.type === "sharp") { if (last && !last.sharp) ask(); }
  else if (d.type === "error") { if (!d.ready) { bar.hidden = true; say("This did not load: " + d.message + ". Reloading the page usually fixes it."); } }
  else if (d.type === "answer" && d.n === asked) {
    last = d; const qs = new Set(wordsOf(d.q).filter((w) => !stop.has(w)).map(stem));
    stat.replaceChildren(); const big = document.createElement("span"); big.className = "ms"; big.textContent = ms(d.compare) + " ms"; const line = document.createElement("span"); line.textContent = `to compare your words with all ${nf.format(N)} articles, on this device. A blink takes over 100 ms.` + (d.sharp ? "" : " Finer detail is still downloading."); stat.append(big, line); compare();
    hits.replaceChildren(...d.hits.map((h) => { const li = document.createElement("li"), a = document.createElement("a"), p = document.createElement("p"); a.textContent = h.title; a.href = "https://simple.wikipedia.org/wiki/" + encodeURIComponent(h.title.replace(/ /g, "_")); a.target = "_blank"; a.rel = "noopener"; p.textContent = "\u00a0"; li.append(a, p); li.onmouseenter = () => { over = h.id; place(); }; li.onmouseleave = () => { over = null; place(); }; return li; }));
    hits.scrollTop = 0; hits.dataset.words = [...qs].join(" "); glow(d.heat);
  } else if (d.type === "text" && d.n === asked && last) {
    const qs = (hits.dataset.words || "").split(" ").filter(Boolean);
    [...hits.children].forEach((li, i) => { li.children[1].textContent = d.snips[i] || ""; const have = new Set(wordsOf(last.hits[i].title + " " + d.snips[i]).map(stem)); if (qs.length && d.snips[i] && !qs.some((w) => have.has(w))) { const s = document.createElement("small"); s.textContent = "Shares no words with your search"; li.append(s); } });
  }
};
worker.onerror = () => { bar.hidden = true; say("Your browser could not start the engine. It needs a version from 2023 or later."); };

// ---- next to ordinary word search ----
function compare() {
  if (!last || !titles.length) { vs.hidden = true; return; } const el = (t, x, c) => { const e = document.createElement(t); if (x) e.textContent = x; if (c) e.className = c; return e; }, known = last.plain?.ids || plain[last.q.toLowerCase()];
  vs.hidden = false; const col = (name, ids, c) => { const d = el("div", "", c), o = el("ol"); d.append(el("b", name), o); o.append(...(ids.length ? ids.slice(0, 3).map((id) => el("li", titles[id])) : [el("li", "Nothing")])); return d; };
  const ours = col("By meaning", last.hits.map((h) => h.id), "ours");
  if (known) { vs.replaceChildren(ours, col("Ordinary word search", known, "theirs")); if (full) vs.append(el("p", "Everything is on your device now. Turn off your wifi and keep searching.")); return; }
  const d = el("div", "", "theirs"), b = el("button", fetching ? "Getting the text…" : "See what it finds (19 MB)"); b.type = "button"; b.disabled = fetching; b.onclick = () => { fetching = true; b.disabled = true; b.textContent = "Getting the text…"; worker.postMessage({ type: "words", q: last.q, n: asked }); }; d.append(el("b", "Ordinary word search"), full ? el("p", "…") : b); vs.replaceChildren(ours, d);
}

// ---- map ----
const gl = cv.getContext("webgl", { antialias: false, alpha: true, premultipliedAlpha: true });
let prog, bufP, bufH, U = {}, frame = 0;
if (gl) {
  const sh = (t, s) => { const o = gl.createShader(t); gl.shaderSource(o, s); gl.compileShader(o); return o; };
  prog = gl.createProgram();
  gl.attachShader(prog, sh(gl.VERTEX_SHADER, "attribute vec2 p;attribute float h;uniform vec2 c,s;uniform float size,big;uniform mediump float hot;varying mediump float v;void main(){v=h;gl_Position=vec4((p-c)*s*2.,0,1);gl_Position.y*=-1.;gl_PointSize=hot>.5?size+big*h:size;if(hot>.5&&h<.02)gl_Position=vec4(9,9,9,1);}"));
  gl.attachShader(prog, sh(gl.FRAGMENT_SHADER, "precision mediump float;uniform vec3 ink,red;uniform float a,hot;varying float v;void main(){if(hot>.5){float d=length(gl_PointCoord-.5);if(d>.5)discard;float k=.12+.88*v*v;gl_FragColor=vec4(red*k,k);}else gl_FragColor=vec4(ink*a,a);}"));
  gl.bindAttribLocation(prog, 0, "p"); gl.bindAttribLocation(prog, 1, "h"); gl.linkProgram(prog); gl.useProgram(prog); for (const n of ["c", "s", "size", "hot", "big", "ink", "red", "a"]) U[n] = gl.getUniformLocation(prog, n);
  gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); bufP = gl.createBuffer(); bufH = gl.createBuffer();
}
function setMap(bytes) {
  const v = new DataView(bytes.buffer, bytes.byteOffset), k = v.getUint32(0, true); areas = JSON.parse(new TextDecoder().decode(bytes.subarray(4, 4 + k))); XY = new Uint16Array(bytes.slice(4 + k).buffer);
  if (gl) { gl.bindBuffer(gl.ARRAY_BUFFER, bufP); gl.bufferData(gl.ARRAY_BUFFER, XY, gl.STATIC_DRAW); gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.UNSIGNED_SHORT, true, 0, 0); }
  glow(null);
}
function glow(h) { if (gl && N) { gl.bindBuffer(gl.ARRAY_BUFFER, bufH); gl.bufferData(gl.ARRAY_BUFFER, h || new Uint8Array(N), gl.DYNAMIC_DRAW); gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 1, gl.UNSIGNED_BYTE, true, 0, 0); } place(); }
const scale = () => { const r = map.getBoundingClientRect(), m = Math.min(r.width, r.height) * .98 * view.z; return { r, sx: m, sy: m }; };
const at = (x, y, s) => [(x - view.x) * s.sx + s.r.width / 2, (y - view.y) * s.sy + s.r.height / 2], pos = (id) => [XY[id * 2] / 65535, XY[id * 2 + 1] / 65535];
const colour = (n) => { const c = document.createElement("canvas").getContext("2d", { willReadFrequently: true }); c.fillStyle = getComputedStyle(n).color; c.fillRect(0, 0, 1, 1); return [...c.getImageData(0, 0, 1, 1).data].slice(0, 3).map((x) => x / 255); };
const probe = document.createElement("i"); probe.style.color = "var(--hot)"; document.body.append(probe);
function place() { if (!frame) frame = requestAnimationFrame(draw); }
function draw() {
  frame = 0; if (!XY) return; const s = scale(), dpr = Math.min(devicePixelRatio || 1, 2), W = Math.round(s.r.width * dpr), H = Math.round(s.r.height * dpr);
  if (cv.width !== W || cv.height !== H) { cv.width = W; cv.height = H; }
  if (gl) {
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT); gl.uniform2f(U.c, view.x, view.y); gl.uniform2f(U.s, s.sx / s.r.width, s.sy / s.r.height); gl.uniform3fv(U.ink, colour(document.body)); gl.uniform3fv(U.red, colour(probe));
    const z = Math.sqrt(view.z); gl.uniform1f(U.hot, 0); gl.uniform1f(U.size, Math.max(1, dpr * .8 * z)); gl.uniform1f(U.a, Math.min(.75, (last ? .16 : .24) * Math.max(.6, s.sx / 800) * z)); gl.drawArrays(gl.POINTS, 0, N);
    if (last) { gl.uniform1f(U.hot, 1); gl.uniform1f(U.size, dpr * 1.2 * z); gl.uniform1f(U.big, dpr * 7 * z); gl.drawArrays(gl.POINTS, 0, N); }
  }
  const taken = [], out = [], put = (text, cls, x, y, force) => {
    const w = text.length * (cls === "area" ? 10 : 7.4) + 16, h = 24; x = Math.max(4, Math.min(s.r.width - w - 4, x)); if (y < 2 || y > s.r.height - 26 || x < 0) return; if (!force && taken.some((t) => x < t[0] + t[2] && x + w > t[0] && y < t[1] + h && y + h > t[1])) return;
    taken.push([x, y, w]); const e = document.createElement("span"); e.className = cls; e.textContent = text; e.style.transform = `translate(${x | 0}px,${y | 0}px)`; out.push(e); };
  if (over != null) { const p = at(...pos(over), s); put(titles[over], "over", p[0] + 9, p[1] - 12, true); }
  if (last) last.hits.slice(0, view.z > 2 ? 10 : 6).forEach((h) => { const p = at(...pos(h.id), s); if (h.id !== over && p[0] > 0 && p[0] < s.r.width) put(h.title.length > 34 ? h.title.slice(0, 32) + "…" : h.title, "hit", p[0] + 9, p[1] - 12); });
  for (const [t, x, y] of areas) { const p = at(x, y, s); if (p[0] > 0 && p[0] < s.r.width) put(t, "area", p[0] - t.length * 5, p[1] - 12); }
  tags.replaceChildren(...out);
}
new ResizeObserver(place).observe(map); matchMedia("(prefers-color-scheme:dark)").addEventListener("change", place); new MutationObserver(place).observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] });
function zoom(f, cx, cy) { const s = scale(), z = Math.min(60, Math.max(1, view.z * f)); if (cx == null) { cx = s.r.width / 2; cy = s.r.height / 2; } const dx = (cx - s.r.width / 2) / s.sx, dy = (cy - s.r.height / 2) / s.sy; view.x += dx * (1 - view.z / z); view.y += dy * (1 - view.z / z); view.z = z; if (z === 1) view.x = view.y = .5; place(); }
$("#in").onclick = () => { if (view.z === 1 && last) { const p = pos(last.hits[0].id); view.x = p[0]; view.y = p[1]; } zoom(2); }; $("#out").onclick = () => zoom(.5);
map.addEventListener("wheel", (e) => { e.preventDefault(); const r = map.getBoundingClientRect(); zoom(Math.exp(-e.deltaY * .0018), e.clientX - r.left, e.clientY - r.top); }, { passive: false });
let drag = null;
map.addEventListener("pointerdown", (e) => { if (e.target.closest("button")) return; drag = [e.clientX, e.clientY]; if (e.pointerType === "mouse") map.setPointerCapture(e.pointerId); });
map.addEventListener("pointerup", () => drag = null); map.addEventListener("pointercancel", () => drag = null);
map.addEventListener("pointermove", (e) => {
  if (!XY) return; const s = scale(); if (drag) { view.x -= (e.clientX - drag[0]) / s.sx; view.y -= (e.clientY - drag[1]) / s.sy; drag = [e.clientX, e.clientY]; place(); return; }
  const x = ((e.clientX - s.r.left - s.r.width / 2) / s.sx + view.x) * 65535, y = ((e.clientY - s.r.top - s.r.height / 2) / s.sy + view.y) * 65535, lim = 12 / s.sx * 65535; let best = lim * lim, id = null;
  for (let i = 0; i < N; i++) { const a = XY[2 * i] - x, b = XY[2 * i + 1] - y, t = a * a + b * b; if (t < best) best = t, id = i; } if (id !== over) { over = id; place(); } });
map.addEventListener("pointerleave", () => { over = null; place(); });
