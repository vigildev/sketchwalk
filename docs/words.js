// Ordinary ranked word search (BM25) over the same articles, for comparison. It reads the text straight through for each search, so it needs no index.
const STOP = new Set("a an the of in on at to for and or is are was were be been that this it its by with from who what why how when where which do does did you your i me my we our they them their he she his her have has had as not no so but if then than there can could would should will just about into after before up down out".split(" "));
const plain = (s) => s.toLowerCase().normalize("NFD").replace(/\p{M}/gu, "");
const stem = (w) => w.length > 4 ? w.replace(/(ies|ing|ed|es|s|y|e)$/, "") : w.length > 3 ? w.replace(/s$/, "") : w, TAIL = /^(?:y|e|s|es|ed|ing|ies|er|ers)?(?![\p{L}\p{N}])/u, LETTER = /[\p{L}\p{N}]/u;
export function words(titles) {
  const parts = []; let n = 0, chars = 0;
  return {
    add(c, lines) { const at = new Uint32Array(lines.length + 1); let s = ""; const all = []; let o = 0; lines.forEach((l, i) => { const t = plain((titles[c * 2048 + i] || "") + " " + l) + "\n"; at[i] = o; o += t.length; all.push(t); }); s = all.join(""); at[lines.length] = o; parts.push({ c, s, at }); n += lines.length; chars += o; },
    ask(q, k = 5) {
      const terms = [...new Set((plain(q).match(/[\p{L}\p{N}]+/gu) || []).filter((w) => !STOP.has(w)).map(stem))], t0 = performance.now(), score = new Map(), avg = chars / Math.max(1, n);
      for (const t of terms) {
        const seen = new Map();
        for (const { c, s, at } of parts) { let line = 0; for (let p = s.indexOf(t); p >= 0; p = s.indexOf(t, p + t.length)) { if (p && LETTER.test(s[p - 1]) || !TAIL.test(s.substr(p + t.length, 6))) continue; while (at[line + 1] <= p) line++; const id = c * 2048 + line, v = seen.get(id); if (v) v[0]++; else seen.set(id, [1, at[line + 1] - at[line]]); } }
        const idf = Math.log(1 + (n - seen.size + .5) / (seen.size + .5)); for (const [id, [f, len]] of seen) score.set(id, (score.get(id) || 0) + idf * f * 2.2 / (f + 1.2 * (.25 + .75 * len / avg)));
      }
      return { terms, took: performance.now() - t0, ids: [...score].sort((a, b) => b[1] - a[1]).slice(0, k).map((x) => x[0]) };
    },
  };
}
