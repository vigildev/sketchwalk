// A thin wrapper around engine.wasm. No libraries.
export async function start(wasmBytes) {
  let mem; const no = () => 52;
  const wasi = new Proxy({ proc_exit(c) { throw new Error("engine stopped: " + c); } }, { get: (t, k) => t[k] || no });
  const { instance } = await WebAssembly.instantiate(wasmBytes, { wasi_snapshot_preview1: wasi });
  const x = instance.exports; mem = x.memory; x._initialize && x._initialize();
  const put = (b) => { const p = x.alloc(b.length); if (!p) throw new Error("not enough memory"); new Uint8Array(mem.buffer, p, b.length).set(b); return p; };
  const text = (s) => put(new TextEncoder().encode(s.normalize("NFD").replace(/\p{M}/gu, "").toLowerCase().slice(0, 600) + "\0"));
  return {
    model(b) { const p = put(b); x.set_model(p, b.length); },
    sketches(b) { x.set_sketches(put(b)); },
    planesBuffer(n) { const p = x.alloc(n); if (!p) throw new Error("not enough memory"); return { set: (b, o) => new Uint8Array(mem.buffer, p + o, b.length).set(b), done: () => x.set_planes(p) }; },
    glow(n) { const p = x.glow(); return new Uint8Array(mem.buffer, p, n).slice(); },
    ask(s, k) {
      const p = text(s), words = x.tokens(p), t0 = performance.now(); x.embed(p); const t1 = performance.now(), n = x.compare(k), t2 = performance.now();
      return { words, think: t1 - t0, compare: t2 - t1, ids: [...new Int32Array(mem.buffer, x.ids(), n)], scores: [...new Float32Array(mem.buffer, x.scores(), n)] };
    },
  };
}
