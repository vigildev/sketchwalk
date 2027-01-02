// Sketchwalk 2: approximate nearest-neighbour search on a graph whose nodes carry their own map.
#pragma once
#include <sys/mman.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "kernels.hpp"

namespace sw {
using std::vector;

template <class T> struct Buf {                       // zeroed, 64-byte aligned, huge pages when large
  T* p = nullptr; size_t n = 0;
  Buf() {} Buf(const Buf&) = delete; Buf& operator=(const Buf&) = delete;
  static T* make(size_t m) {
    size_t b = m * sizeof(T), al = b > (1u << 21) ? 1u << 21 : 64; b = (b + al) / al * al;
    T* q = (T*)aligned_alloc(al, b); if (!q) throw std::bad_alloc();
#ifdef MADV_HUGEPAGE
    if (al > 64) madvise(q, b, MADV_HUGEPAGE);
#endif
    memset((void*)q, 0, b); return q;
  }
  void alloc(size_t m) { free(p); p = make(m); n = m; }
  void grow(size_t m) { if (m <= n) return; T* q = make(m); if (n) memcpy((void*)q, p, n * sizeof(T)); free(p); p = q; n = m; }
  void fit(size_t m) { if (n < m) alloc(m); }
  ~Buf() { free(p); }
};

template <class F> void parallel(int n, int T, F f, int grain = 64) {   // f(i, thread)
  if (T <= 1 || n <= grain) { for (int i = 0; i < n; i++) f(i, 0); return; }
  std::atomic<int> nx{0}; vector<std::thread> th;
  for (int t = 0; t < T; t++) th.emplace_back([&, t] {
    for (;;) { int a = nx.fetch_add(grain); if (a >= n) break; for (int i = a; i < std::min(n, a + grain); i++) f(i, t); } });
  for (auto& t : th) t.join();
}

struct Cand { float d; uint32_t id; bool operator<(const Cand& o) const { return d < o.d || (d == o.d && id < o.id); } };

struct Index {
  // ---- shape ----
  int d = 0, dp = 0;               // dimension, and padded to a multiple of 64
  int H = 0, bits = 1, G = 0;      // sketch: H projected dimensions, bits each, G = 4-bit groups
  int R = 32;                      // links per node, a multiple of 32
  uint32_t n = 0, entry = 0;
  size_t B = 0, S = 0;             // bytes per node block, bytes per group of 32 links
  float scale = 1; bool lossless = false; float err = 0;     // 8-bit codes: step, exactness, typical error
  vector<float> off, mean, M;      // code offset, data mean, H x d projection
  Buf<int8_t> Mq; vector<float> Ms, Mc; vector<int32_t> Msum;                     // the same projection in 8 bits
  float hs = 1;                    // head step
  Buf<uint8_t> blk;                // node blocks: [norm, code sum, finer norm, step, ...64B][8-bit code][groups of 32: ids, a, b, sketches]
  Buf<int8_t> fine;                // next 8 bits of every value, read only for ties at the very end
  Buf<int8_t> head;                // projected vectors, needed only when links are (re)encoded
  Buf<float> len; vector<uint64_t> own;   // squared length of every link; which slots the pruning rule chose (the rest are spare)
  vector<uint8_t> dead;            // deleted flags

  uint8_t* at(uint32_t u) const { return blk.p + size_t(u) * B; }
  float& norm(uint32_t u) const { return *(float*)at(u); }
  int32_t& csum(uint32_t u) const { return *(int32_t*)(at(u) + 4); }
  float& step_of(uint32_t u) const { return ((float*)at(u))[3]; }      // size of this vector's 8-bit step: `scale`, unless its values are far too large or small for that
  int8_t* code(uint32_t u) const { return (int8_t*)at(u) + 64; }
  uint8_t* group(uint32_t u, int g) const { return at(u) + 64 + dp + g * S; }
  uint32_t& link(uint32_t u, int i) const { return ((uint32_t*)group(u, i / 32))[i % 32]; }

  void shape() { dp = (d + 63) / 64 * 64; G = H * bits / 4; S = 384 + size_t(G) * 16; B = 64 + dp + (R / 32) * S; }

  // ---- distances between stored vectors, by 8-bit codes ----
  void lift(uint32_t u, uint8_t* o) const { const int8_t* c = code(u); for (int i = 0; i < dp; i++) o[i] = uint8_t(c[i] + 128); }
  float dist(const uint8_t* lifted, float nq, float sq, uint32_t v) const {
    return std::max(0.f, nq + norm(v) - 2 * sq * step_of(v) * float(dot(lifted, code(v), dp, csum(v))));
  }

  // ---- learn the coding from a sample ----
  void train(const float* x, size_t N, int d_, int R_, int H_, int bits_, const float* basis) {
    d = d_; R = R_; H = H_; bits = bits_; shape();
    std::mt19937_64 g(1); size_t m = std::min<size_t>(N, 50000); mean.assign(d, 0); off.assign(d, 0);
    vector<size_t> pick(m); for (size_t i = 0; i < m; i++) pick[i] = N <= m ? i : g() % N;
    auto centre = [&] { vector<double> s(d, 0); for (size_t i : pick) for (int k = 0; k < d; k++) s[k] += x[i * d + k]; for (int k = 0; k < d; k++) mean[k] = float(s[k] / m); };
    centre();                                          // then learn only from vectors of ordinary length: a few wild ones must not set the scale for all
    { vector<float> r(m); for (size_t i = 0; i < m; i++) { double t = 0; for (int k = 0; k < d; k++) { double z = double(x[pick[i] * d + k]) - mean[k]; t += z * z; } r[i] = float(std::sqrt(t)); }
      vector<float> o = r; std::nth_element(o.begin(), o.begin() + m / 2, o.end()); float cut = 10 * o[m / 2]; size_t j = 0;
      for (size_t i = 0; i < m; i++) if (r[i] <= cut) pick[j++] = pick[i]; if (j && j < m) { pick.resize(m = j); centre(); } }
    bool ints = true; for (size_t i = 0; i < m && ints; i++) for (int k = 0; k < d; k++) { float v = x[pick[i] * d + k]; if (v != std::nearbyint(v) || v < 0 || v > 255) { ints = false; break; } }
    lossless = ints;
    if (ints) { std::fill(off.begin(), off.end(), 128.f); scale = 1; }
    else { off = mean; vector<float> a; for (int i = 0; i < 400000; i++) { size_t r = pick[g() % m]; int k = g() % d; a.push_back(std::fabs(x[r * d + k] - mean[k])); }
      auto it = a.begin() + a.size() * 9999 / 10000; std::nth_element(a.begin(), it, a.end()); float hi = 0; for (size_t i : pick) for (int k = 0; k < d; k++) hi = std::max(hi, std::fabs(x[i * d + k] - mean[k]));
      scale = std::max(std::min(hi * 1.02f, *it * 1.6f), 1e-12f) / 127; }   // cover everything, unless a few wild values would waste the range
    M.assign(basis, basis + size_t(H) * d);
    quantise_basis();
    float hm = 0; vector<float> h(H); for (size_t i = 0; i < std::min<size_t>(m, 2000); i++) { project(x + pick[i] * d, h.data()); for (float v : h) hm = std::max(hm, std::fabs(v)); } hs = hm / 127;
    double e = 0; for (size_t i = 0; i < std::min<size_t>(m, 2000); i++) for (int k = 0; k < d; k++) { float z = x[pick[i] * d + k] - off[k]; e += z * z; }
    err = lossless ? 0 : 2.45f * scale * float(std::sqrt(e / std::min<size_t>(m, 2000)));   // three standard deviations of an 8-bit distance's rounding error
  }
  void quantise_basis() {                              // 8-bit copy of the projection for queries
    Mq.alloc(size_t(H) * dp); Ms.assign(H, 0); Mc.assign(H, 0); Msum.assign(H, 0);
    for (int r = 0; r < H; r++) { const float* w = &M[size_t(r) * d]; float mx = 1e-12f, c = 0, st = 0; int sum = 0; for (int k = 0; k < d; k++) mx = std::max(mx, std::fabs(w[k]));
      const float top = PROJ_TOP; auto q = [&](float v, float t) { return std::min(top, std::max(-top, std::nearbyint(v / t))); }; double best = 1e300;
      for (float f : {1.f, .85f, .72f, .61f, .52f, .44f, .37f}) {   // with few levels, cutting off the largest values loses less than a coarse step does
        float t = mx * f / top; double e = 0; for (int k = 0; k < d; k++) { float z = w[k] - q(w[k], t) * t; e += z * z; } if (e < best) best = e, st = t; if (PROJ_TOP == 127) break; }
      for (int k = 0; k < d; k++) { int v = int(q(w[k], st)); Mq.p[size_t(r) * dp + k] = int8_t(v); sum += v; c += (PROJ_TOP < 127 ? v * st : w[k]) * (off[k] - mean[k]); }   // coarse weights: use them here too, so that their error only meets the centred query
      Ms[r] = st; Mc[r] = c; Msum[r] = sum; }
  }
  void project(const float* x, float* o) const {
    for (int r = 0; r < H; r++) { const float* w = &M[size_t(r) * d]; float s = 0; for (int k = 0; k < d; k++) s += w[k] * (x[k] - mean[k]); o[r] = s; }
  }
  size_t cap = 0;
  void reserve(size_t m) {
    if (m <= cap) return; cap = cap ? std::max(m, cap * 3 / 2) : m;
    blk.grow(cap * B); head.grow(cap * H); if (!lossless) fine.grow(cap * dp); len.grow(cap * R); own.resize(cap, 0); dead.resize(cap, 0);
  }

  void put(uint32_t u, const float* x) {               // store one vector's codes, no links yet
    int8_t* c = code(u); float nn = 0, e1 = 0, e2 = 0; int32_t cs = 0; float mx = 0; for (int k = 0; k < d; k++) mx = std::max(mx, std::fabs(x[k] - off[k]));
    // a vector far longer than the rest gets a wider step of its own, so nothing is ever cut off; a far shorter one gets a finer step
    float st = scale; if (mx > (lossless ? 128.f : 127.5f) * scale || (!lossless && mx > 0 && mx < 32 * scale)) st = std::max(mx / 127, 1e-18f); step_of(u) = st; float inv = 1 / st; int8_t* f = lossless ? nullptr : fine.p + size_t(u) * dp;
    for (int k = 0; k < d; k++) { float v = x[k] - off[k]; float t = std::nearbyint(v * inv); t = std::min(127.f, std::max(lossless ? -128.f : -127.f, t)); c[k] = int8_t(t); cs += int(t); nn += v * v; float w = v * inv - t; e1 += v * (v - t * st);
      if (f) { f[k] = int8_t(std::min(127.f, std::max(-128.f, std::nearbyint(w * 256)))); e2 += v * (v - (t + f[k] / 256.f) * st); } }
    // |x|^2 with the rounding error folded in: distances are then wrong by <q-x, error> rather than <q, error>, far less for close pairs
    norm(u) = nn - 2 * e1; csum(u) = cs; ((float*)at(u))[2] = nn - 2 * e2;
    vector<float> h(H); project(x, h.data()); float hx = 127 * hs; for (float z : h) hx = std::max(hx, std::fabs(z)); hx = 127 / std::max(hx, 1e-30f);
    for (int k = 0; k < H; k++) head.p[size_t(u) * H + k] = int8_t(std::nearbyint(h[k] * hx));   // too long for the range: keep its direction
    for (int i = 0; i < R; i++) set_slot(u, i, ~0u, 0); own[u] = 0;
  }

  // ---- write u's links into its block, each as a tiny sketch of the step from u to that neighbour ----
  // Slot i of a group: the step from a centre (head C) to neighbour v, `full` = its true squared length.
  void encode_slot(uint8_t* p, int i, const int8_t* C, float full) const {
    float *a = (float*)(p + 128), *b = (float*)(p + 256); uint8_t *s = p + 384 + i % 16, t[2048]; const int8_t* X = head.p + size_t(((uint32_t*)p)[i]) * H;
    int l2 = 0, l1 = 0, cs = 0, l1b = 0, csb = 0; const int sh = i >= 16 ? 4 : 0, H_ = H;
    if (bits == 1) { for (int k = 0; k < H_; k++) { int r = X[k] - C[k], g = r > 0 ? 1 : -1; l1 += g * r; cs += g * C[k]; t[k] = r > 0; }
      for (int g = 0; g < G; g++) { uint8_t z = t[g * 4] | t[g * 4 + 1] << 1 | t[g * 4 + 2] << 2 | t[g * 4 + 3] << 3; s[g * 16] = (s[g * 16] & (0xF0 >> sh)) | (z << sh); } }
    else { for (int k = 0; k < H_; k++) { int r = X[k] - C[k]; l2 += r * r; } const int cut = int(std::sqrt(float(l2) / H_));
      for (int k = 0; k < H_; k++) { int r = X[k] - C[k], g = r > 0 ? 1 : -1, big = std::abs(r) > cut ? 1 : 0; l1 += g * r; cs += g * C[k]; l1b += big * g * r; csb += big * g * C[k]; t[k] = (r > 0) | big << 1; }
      for (int g = 0; g < G; g++) { uint8_t z = t[g * 2] | t[g * 2 + 1] << 2; s[g * 16] = (s[g * 16] & (0xF0 >> sh)) | (z << sh); } }
    // <q-u, v-u> is estimated by <head(q)-head(u), levels> * |v-u|^2 / <head(v-u), levels>
    float f1 = bits == 1 ? float(l1) : .45f * l1 + 1.05f * l1b, f2 = bits == 1 ? float(cs) : .45f * cs + 1.05f * csb;
    float be = f1 > 0 ? full / (f1 * hs) : 0; a[i] = full + 2 * be * f2 * hs; b[i] = -2 * be;
  }
  void set_slot(uint32_t u, int j, uint32_t v, float l) {
    uint8_t* p = group(u, j / 32); link(u, j) = v; len.p[size_t(u) * R + j] = l;
    if (v == ~0u) { ((float*)(p + 128))[j % 32] = 1e38f; ((float*)(p + 256))[j % 32] = 0; } else encode_slot(p, j % 32, head.p + size_t(u) * H, l);
  }

  // ---- search ----
  struct Lane {                                        // everything one running query needs
    Buf<uint8_t> q8, lut; vector<float> h; const float* x; Buf<float> od, rd, fd; Buf<uint32_t> oi, ri, fi; vector<uint32_t> set, used; vector<float> top; uint32_t mask = 0;
    float qn, qx, qs, inv, lo, thr, reach, piv; bool solo = false; int k, no, nf, nr, nt, calm;   // open nodes: `no` near ones, all closer than `piv`, and `nf` far ones
     uint32_t cur; const uint8_t* allow; int64_t* ids; float* ds; long hops = 0; int patience = 1 << 30;
    void init(const Index& ix, int k_) {
      k = k_; q8.fit(3 * ix.dp); lut.fit(size_t(ix.G) * 16); memset(q8.p, 128, ix.dp); h.resize(ix.H); top.resize(k + 1);
      od.fit(NEAR + 2 * ix.R + 64); oi.fit(NEAR + 2 * ix.R + 64); fd.fit(4096); fi.fit(4096); if (set.size() < 1024) { set.assign(1024, ~0u); mask = 1023; used.clear(); } rd.fit(512); ri.fit(512);
    }
    bool first(uint32_t u) {                           // true the first time u is seen
      uint32_t i = (u * 2654435769u >> 7) & mask; while (set[i] != ~0u) { if (set[i] == u) return false; i = (i + 1) & mask; }
      if (used.size() * 2 >= mask) { vector<uint32_t> old; for (uint32_t j : used) old.push_back(set[j]);
        size_t t = set.size() * 4; set.assign(t, ~0u); mask = uint32_t(t - 1); used.clear(); rd.grow(t); ri.grow(t); for (uint32_t w : old) first(w); return first(u); }
      set[i] = u; used.push_back(i); return true; }
    bool seen(uint32_t u) const { uint32_t i = (u * 2654435769u >> 7) & mask; while (set[i] != ~0u) { if (set[i] == u) return true; i = (i + 1) & mask; } return false; }
    void clear() { for (uint32_t i : used) set[i] = ~0u; used.clear(); }
    void found(uint32_t u, float dd) {                 // record a measured distance and tighten the cut-off
      rd.p[nr] = dd; ri.p[nr++] = u; calm++; if (nt == k && dd >= top[k - 1]) return;
      calm = 0;
      int m = nt < k ? nt++ : k - 1, j = int(std::upper_bound(top.begin(), top.begin() + m, dd) - top.begin()); memmove(&top[j] + 1, &top[j], (m - j) * sizeof(float)); top[j] = dd; if (nt == k) thr = top[k - 1] * reach; }
  };
  void fetch(uint32_t u) const { const char* p = (const char*)at(u); for (size_t b = 0; b < B; b += 64) SW_PREFETCH(p + b); }

  void lower(Lane& s, const float* x) const {          // query to 8 bits, centred like the data
    float mx; int fits = lossless; s.x = x; stats(x, off.data(), d, s.qn, mx, fits); s.qs = fits ? 1.f : std::max(mx, 1e-12f) / 127;
    s.qx = s.qn; s.qn -= 2 * to_u8(x, off.data(), d, s.qs, s.q8.p); split4(s.q8.p, dp);
  }
  void begin(Lane& s, float reach, const uint8_t* allow, int64_t* ids, float* ds) const {
    s.reach = reach; s.allow = allow; s.ids = ids; s.ds = ds; s.no = s.nf = s.nr = s.nt = s.calm = 0; s.thr = s.piv = 1e30f; s.clear();
    s.qs *= 2; make_lut(s.h.data(), H, bits, s.lut.p, s.inv, s.lo);
    s.od.p[0] = 0; s.oi.p[0] = entry; s.no = 1;
    next(s);
  }
  static constexpr int NEAR = 384, KEEP = 96;
  // The open list can hold thousands of nodes when many results are wanted, and only the closest few matter soon.
  // So it is kept in two parts: a short near list that is searched at every step, and a far list that is left alone until the near one runs out.
  static void split(Lane& s, float* d, uint32_t* id, int n) {     // the best KEEP of these become the near list, the rest join the far one
    static thread_local vector<float> t; t.assign(d, d + n); std::nth_element(t.begin(), t.begin() + KEEP, t.end()); s.piv = t[KEEP];
    int a = 0, f = 0; if (d != s.fd.p) { f = s.nf; if (size_t(f + n + 16) > s.fd.n) s.fd.grow(2 * (f + n) + 16), s.fi.grow(2 * (f + n) + 16); }      // the far list may also be split in place
    for (int i = 0; i < n; i++) { float x = d[i]; uint32_t v = id[i]; if (x < s.piv) s.od.p[a] = x, s.oi.p[a++] = v; else s.fd.p[f] = x, s.fi.p[f++] = v; }
    s.no = a; s.nf = f;
  }
  bool refill(Lane& s) const {
    int m = 0; for (int i = 0; i < s.nf; i++) { float x = s.fd.p[i]; uint32_t v = s.fi.p[i]; s.fd.p[m] = x; s.fi.p[m] = v; m += x <= s.thr; }
    int o = 0; for (int i = 0; i < m; i++) { uint32_t v = s.fi.p[i]; s.fd.p[o] = s.fd.p[i]; s.fi.p[o] = v; o += !s.seen(v); }
    s.nf = o; if (!o) return false;
    if (o <= KEEP) { memcpy(s.od.p, s.fd.p, o * 4); memcpy(s.oi.p, s.fi.p, o * 4); s.no = o; s.nf = 0; s.piv = 1e30f; }
    else { split(s, s.fd.p, s.fi.p, o); if (!s.no) { s.no = std::min(s.nf, NEAR); s.nf -= s.no; memcpy(s.od.p, s.fd.p + s.nf, s.no * 4); memcpy(s.oi.p, s.fi.p + s.nf, s.no * 4); } }   // only ties left
    return true;
  }
  bool next(Lane& s) const {                           // choose the most promising unvisited node
    for (;;) {
      while (s.no) {
        int j = argmin(s.od.p, s.no); if (s.od.p[j] > s.thr) return false;
        uint32_t v = s.oi.p[j]; s.no = take_out(s.od.p, s.oi.p, s.no, v);      // every copy of v, it may have been reached from several sides
        if (s.first(v)) { s.cur = v; fetch(v); if (s.solo && s.no) { int w = argmin(s.od.p, s.no); if (s.od.p[w] < s.thr) fetch(s.oi.p[w]);   // alone: fetch the likely next one too, there is no other search to fill the wait
          } return true; }
      }
      if (!s.nf || !refill(s)) return false;
    }
  }
  bool step(Lane& s) const {                           // expand one node; false when the search is over
    uint32_t u = s.cur; s.hops++;
    float dq = s.qn + norm(u) - s.qs * step_of(u) * float(dot_q(s.q8.p, code(u), dp, csum(u)));
    if (!dead[u] && (!s.allow || (s.allow[u >> 3] >> (u & 7) & 1))) s.found(u, dq);
    alignas(64) float nd[64 + 16]; alignas(64) uint32_t ni[64 + 16]; int c = 0; for (int g = 0; g < R / 32; g++) c += scan32(group(u, g), G, s.lut.p, s.inv, s.lo, dq, s.thr, nd + c, ni + c);
    if (size_t(s.nf + c + 16) > s.fd.n) { s.fd.grow(2 * (s.nf + c) + 16); s.fi.grow(2 * (s.nf + c) + 16); }
    int a = s.no, f = s.nf, i = 0; const float piv = s.piv;
#if SW_AVX512
    for (const __m512i mul = _mm512_set1_epi32(int(2654435769u)), mk = _mm512_set1_epi32(int(s.mask)), none = _mm512_set1_epi32(-1); i < c; i += 16) {   // look up 16 at once; the few that hit a full slot are looked up singly
      __mmask16 r = c - i >= 16 ? 0xFFFF : __mmask16((1u << (c - i)) - 1), k = _mm512_mask_cmp_ps_mask(r, _mm512_load_ps(nd + i), _mm512_set1_ps(piv), _CMP_LT_OQ), far = r & ~k; __m512i v = _mm512_load_si512(ni + i); __m512 x = _mm512_load_ps(nd + i);
      if (far) { _mm512_storeu_ps(s.fd.p + f, _mm512_maskz_compress_ps(far, x)); _mm512_storeu_si512(s.fi.p + f, _mm512_maskz_compress_epi32(far, v)); f += __builtin_popcount(far); }
      __m512i got = _mm512_mask_i32gather_epi32(none, k, _mm512_and_si512(_mm512_srli_epi32(_mm512_mullo_epi32(v, mul), 7), mk), s.set.data(), 4); __mmask16 open = _mm512_mask_cmpeq_epi32_mask(k, got, none), other = k & ~open & _mm512_cmpneq_epi32_mask(got, v);
      for (unsigned z = other; z; z &= z - 1) { int j = __builtin_ctz(z); if (!s.seen(ni[i + j])) open |= __mmask16(1u << j); }
      _mm512_storeu_ps(s.od.p + a, _mm512_maskz_compress_ps(open, x)); _mm512_storeu_si512(s.oi.p + a, _mm512_maskz_compress_epi32(open, v)); a += __builtin_popcount(open); }
#endif
    for (; i < c; i++) { float x = nd[i]; uint32_t v = ni[i]; if (x < piv) { s.od.p[a] = x; s.oi.p[a] = v; a += !s.seen(v); } else { s.fd.p[f] = x; s.fi.p[f++] = v; } }
    s.no = a; s.nf = f; if (a > NEAR) { s.no = a = keep_less(s.od.p, s.oi.p, a, s.thr); if (a > NEAR * 3 / 4) split(s, s.od.p, s.oi.p, a); }
    return s.calm < s.patience && next(s);
  }
  void end(Lane& s, int sharp) const {                 // sharp: 1 settles near-ties, 2 also re-measures everything returned
    static thread_local vector<Cand> c; c.resize(s.nr); for (int i = 0; i < s.nr; i++) c[i] = {s.rd.p[i], s.ri.p[i]};
    int k = std::min(s.k, s.nr), m = s.nr;
    if (!lossless && k && (sharp > 1 || (sharp && s.nr > k))) {              // settle the k-th place: only what is too close to call is measured again, at 16 bits
      float t = s.top[k - 1]; auto sure = std::partition(c.begin(), c.end(), [&](const Cand& z) { return sharp < 2 && z.d < t - err; });
      auto maybe = std::partition(sure, c.end(), [&](const Cand& z) { return z.d <= t + err; }); int in = int(sure - c.begin());
      if (maybe - c.begin() > k || sharp > 1) {
        for (auto z = sure; z < maybe; ++z) { const char* f = (const char*)fine.p + size_t(z->id) * dp; for (int b = 0; b < dp; b += 64) SW_PREFETCH(f + b); }
        for (auto z = sure; z < maybe; ++z) z->d = s.qx + ((float*)at(z->id))[2] - 2 * step_of(z->id) * dot_fine(s.x, off.data(), code(z->id), fine.p + size_t(z->id) * dp, d);
        std::partial_sort(sure, sure + (k - in), maybe); m = k;
      } else m = int(maybe - c.begin());
    }
    std::partial_sort(c.begin(), c.begin() + k, c.begin() + m);
    for (int i = 0; i < s.k; i++) { s.ids[i] = i < k ? int64_t(c[i].id) : -1; if (s.ds) s.ds[i] = i < k ? std::max(0.f, c[i].d) : INFINITY; }
  }
  void scan_all(Lane& s, const vector<uint32_t>& ids) const { for (size_t i = 0; i < ids.size(); i++) { uint32_t u = ids[i]; if (i + 4 < ids.size()) for (int b = 0; b < 256; b += 64) SW_PREFETCH(at(ids[i + 4]) + b);
    if (s.nr + 1 >= (int)s.rd.n) s.rd.grow(2 * s.rd.n), s.ri.grow(2 * s.ri.n); float dq = s.qn + norm(u) - 2 * s.qs * step_of(u) * float(dot_q(s.q8.p, code(u), dp, csum(u))); if (s.nt < s.k || dq < s.top[s.k - 1] + err) s.found(u, dq); } }
  // Answer many queries. `slack` is the one knob: stop once the best guess left is (1+slack) times further than the
  // k-th result. Each thread keeps `lanes` searches in flight, so one computes while the others wait for memory.
  long search(const float* x, int N, int k, float slack, int64_t* ids, float* ds, int T, int lanes, const uint8_t* allow, int sharp) const {
    std::atomic<int> nx{0}; std::atomic<long> hops{0}; const int C = 32; vector<uint32_t> few; bool narrow = false;
    if (allow) { size_t c = 0; for (uint32_t i = 0; i < (n + 7) / 8; i++) c += __builtin_popcount(allow[i]); narrow = c <= std::max<size_t>(1000, n / 50); }   // a filter this tight is quicker to check directly
    if (narrow || live <= 64) { narrow = true; for (uint32_t u = 0; u < n; u++) if (!dead[u] && (!allow || (allow[u >> 3] >> (u & 7) & 1))) few.push_back(u); }
    auto work = [&](int, int) {
      static thread_local vector<Lane> S; if ((int)S.size() < C) S = vector<Lane>(C); for (int i = 0; i < std::min(C, N); i++) S[i].init(*this, k), S[i].patience = int(40 + 800 * std::max(slack, 0.f)); for (auto& s : S) s.hops = 0;
      for (;;) { int a = nx.fetch_add(C), m = std::min(C, N - a); if (m <= 0) break;
        if (narrow) { for (int i = 0; i < m; i++) { Lane& s = S[i]; lower(s, x + size_t(a + i) * d); s.reach = 1; s.ids = ids + size_t(a + i) * k; s.ds = ds ? ds + size_t(a + i) * k : nullptr; s.nr = s.nt = s.calm = 0; scan_all(s, few); end(s, sharp); } continue; }
        const uint8_t* q[C]; float* h[C]; for (int i = 0; i < m; i++) { lower(S[i], x + size_t(a + i) * d); q[i] = S[i].q8.p; h[i] = S[i].h.data(); }
        for (int i = 0; i < m; i += 16) project_many(q + i, std::min(16, m - i), Mq.p, dp, H, Msum.data(), h + i);
        for (int i = 0; i < m; i++) for (int r = 0; r < H; r++) h[i][r] = h[i][r] * Ms[r] * S[i].qs + Mc[r];
        int run[C], live = 0, nq = 0; auto start = [&] { int i = nq++; begin(S[i], 1 + slack, allow, ids + size_t(a + i) * k, ds ? ds + size_t(a + i) * k : nullptr); return i; };
        for (int i = 0; i < m; i++) S[i].solo = m == 1; while (nq < m && live < lanes) run[live] = start(), live++;
        while (live) for (int w = 0; w < live; w++) if (!step(S[run[w]])) { end(S[run[w]], sharp); if (nq < m) run[w] = start(); else run[w--] = run[--live]; } }
      for (auto& s : S) hops += s.hops; };
    if (T <= 1) work(0, 0); else parallel(T, T, work, 1);
    return hops;
  }

  // ---- building ----
  static constexpr int WEAVE = 3;                      // searches each thread keeps in flight while building, as when answering
  struct Work { Lane s[WEAVE]; vector<Cand> c; vector<uint8_t> gone; vector<float> near; vector<int> upto; vector<Cand> out; };
  float build_slack = .15f, first_slack = .04f, alpha = 1.1f; int max_c = 200, build_patience = 100, build_k = 60;

  // Keep a candidate only if it is not much closer to a link already kept (Vamana's rule). Spare slots take the
  // nearest rejects: they cost nothing to scan, because slots are always scored 32 at a time.
  // Neighbours are compared with each other by their projected heads alone, a quarter of the memory for long vectors.
  int prune(uint32_t u, Work& w) const {
    auto& c = w.c; std::sort(c.begin(), c.end(), [u](const Cand& x, const Cand& y) { return x.d != y.d ? x.d < y.d : ((x.id ^ u * 40503u) * 2654435769u) < ((y.id ^ u * 40503u) * 2654435769u); });   // ties in a different order for every u, or copies would all link to the same few
    int twins = 0; c.erase(std::unique(c.begin(), c.end(), [](const Cand& x, const Cand& y) { return x.id == y.id; }), c.end());
    c.erase(std::remove_if(c.begin(), c.end(), [&](const Cand& z) { return z.id == u; }), c.end()); if ((int)c.size() > max_c) c.resize(max_c);
    size_t C = c.size(); w.gone.assign(C, 0); w.near.assign(C, 1e30f); w.upto.assign(C, 0); w.out.clear(); const int8_t* hu = head.p + size_t(u) * H;
    for (auto& z : c) for (int b = 0; b < H; b += 64) SW_PREFETCH(head.p + size_t(z.id) * H + b);
    for (float al : {1.f, alpha}) for (size_t i = 0; i < C && (int)w.out.size() < R; i++) {
      if (w.gone[i]) continue; const int8_t* hc = head.p + size_t(c[i].id) * H; float t = float(sqdiff(hu, hc, H));
      while (w.upto[i] < (int)w.out.size() && al * w.near[i] >= t) w.near[i] = std::min(w.near[i], float(sqdiff(hc, head.p + size_t(w.out[w.upto[i]++].id) * H, H)));
      if (al * w.near[i] >= t && (w.near[i] > 0 || twins++ < 8)) w.out.push_back(c[i]), w.gone[i] = 1; }
    int m = int(w.out.size()); for (size_t i = 0; i < C && (int)w.out.size() < R; i++) if (!w.gone[i]) w.out.push_back(c[i]);
    return m;
  }
  // Links that stay keep their slot, so only real changes are sketched again. The first `dg` are the chosen ones.
  void set_links(uint32_t u, const vector<Cand>& l, int dg) {
    int at_[256]; uint64_t kept = 0, mine = 0; for (size_t i = 0; i < l.size(); i++) { at_[i] = -1; for (int j = 0; j < R; j++) if (link(u, j) == l[i].id) { at_[i] = j; kept |= 1ull << j; break; } }
    int j = 0; for (size_t i = 0; i < l.size(); i++) { if (at_[i] < 0) { while (kept >> j & 1) j++; set_slot(u, j, l[i].id, l[i].d); at_[i] = j; kept |= 1ull << j; } if ((int)i < dg) mine |= 1ull << at_[i]; }
    for (j = 0; j < R; j++) if (!(kept >> j & 1) && link(u, j) != ~0u) set_slot(u, j, ~0u, 0);
    own[u] = mine;
  }
  void lane_from(Lane& s, uint32_t u) const { s.init(*this, build_k); lift(u, s.q8.p); split4(s.q8.p, dp); s.qn = norm(u); s.qs = step_of(u); s.x = nullptr; for (int r = 0; r < H; r++) s.h[r] = head.p[size_t(u) * H + r] * hs; }

  // Link a batch of stored vectors into the graph, using the engine's own search to find their neighbours.
  void weave(const uint32_t* ids, int m, vector<Work>& W, int T, float slack) {
    struct Back { uint32_t v, u; float d; bool operator<(const Back& o) const { return v < o.v || (v == o.v && u < o.u); } };
    vector<std::mutex> mu(64); vector<vector<Back>> part(64); vector<vector<Cand>> nl(m); vector<int> nd(m); Index* self = this;
    parallel((m + 31) / 32, T, [&](int blk, int t) { Work& w = W[t]; int nq = blk * 32, e = std::min(m, nq + 32), run[WEAVE], it[WEAVE], live = 0;
      auto start = [&](int k) { Lane& s = w.s[k]; it[k] = nq++; lane_from(s, ids[it[k]]); s.patience = build_patience; begin(s, 1 + slack, nullptr, nullptr, nullptr); };
      auto finish = [&](int k) { Lane& s = w.s[k]; int i = it[k]; uint32_t u = ids[i]; w.c.clear(); for (int j = 0; j < s.nr; j++) w.c.push_back({std::max(0.f, s.rd.p[j]), s.ri.p[j]});
        for (int j = 0; j < R; j++) { uint32_t v = link(u, j); if (v != ~0u && !dead[v]) w.c.push_back({len.p[size_t(u) * R + j], v}); }
        nd[i] = prune(u, w); nl[i] = w.out; };
      while (nq < e && live < WEAVE) run[live] = live, start(live), live++;
      while (live) for (int z = 0; z < live; z++) if (!step(w.s[run[z]])) { finish(run[z]); if (nq < e) start(run[z]); else run[z--] = run[--live]; } }, 1);
    parallel(m, T, [&](int i, int) { self->set_links(ids[i], nl[i], nd[i]); for (int j = 0; j < nd[i]; j++) { uint32_t v = nl[i][j].id; int b = v * 2654435769u >> 26; std::lock_guard<std::mutex> g(mu[b]); part[b].push_back({v, ids[i], nl[i][j].d}); } });
    parallel(64, T, [&](int b, int t) { auto& p = part[b]; std::sort(p.begin(), p.end()); Work& w = W[t]; auto& c = w.c;
      for (size_t i = 0; i < p.size();) { uint32_t v = p[i].v; c.clear(); auto has = [&](uint32_t u) { for (auto& z : c) if (z.id == u) return true; return false; };
        for (int j = 0; j < R; j++) if (own[v] >> j & 1) c.push_back({len.p[size_t(v) * R + j], link(v, j)});
        size_t old = c.size(); for (; i < p.size() && p[i].v == v; i++) if (!has(p[i].u)) c.push_back({p[i].d, p[i].u});
        if (c.size() == old) continue;
        if ((int)c.size() <= R) { int dg = int(c.size()); for (int j = 0; j < R && (int)c.size() < R; j++) if (!(own[v] >> j & 1) && link(v, j) != ~0u && !has(link(v, j))) c.push_back({len.p[size_t(v) * R + j], link(v, j)}); self->set_links(v, c, dg); }
        else { int dg = prune(v, w); self->set_links(v, w.out, dg); } } }, 1);
  }
  // Add vectors. Slots of deleted vectors are reused once compact() has unlinked them. ids[i] is where x_i went.
  void add(const float* x, uint32_t m, int T, int passes, int64_t* ids) {
    if (!m) return; uint32_t a = n; size_t before = live; size_t reuse = std::min<size_t>(spare.size(), m); reserve(size_t(a) + m - reuse); vector<uint32_t> o(m);
    for (uint32_t i = 0; i < m; i++) { if (i < reuse) { o[i] = spare.back(); spare.pop_back(); dead[o[i]] = 0; } else o[i] = n++; ids[i] = o[i]; }
    live += m; parallel(m, T, [&](int i, int) { put(o[i], x + size_t(i) * d); }); vector<Work> W(T); std::shuffle(o.begin(), o.end(), std::mt19937(2)); size_t i = 0;
    if (!before) { float best = 1e30f; size_t j = 0; for (uint32_t t = 0; t < std::min<uint32_t>(m, 100000); t++) { float z = spread(o[t]); if (z < best) best = z, j = t; } std::swap(o[0], o[j]); entry = o[0]; i = 1; }
    for (int p = 0; p < passes; p++, i = 0) while (i < m) {
      size_t have = p ? n : before + i, b = std::min<size_t>(m - i, std::max<size_t>(1, std::min<size_t>(have / 2, std::max<size_t>(n / 10, 1000)))); weave(&o[i], int(b), W, T, p + 1 < passes ? first_slack : build_slack); i += b; }
    unseen += m; if (unseen * 8 >= live || size_t(m) * 20 >= live) adopt();
  }
  // Pruning can leave a vector with no link pointing at it, or only links from others that cannot be reached either, and then no
  // search can ever return it. Walk the graph from the entry point and, for every live vector the walk misses, have its nearest
  // reachable neighbour point at it, in place of that neighbour's longest link to a vector that others point at too.
  // Moving a link can now and then cut off something else, so it walks again until a walk misses nothing.
  // It runs after a build, after compact(), at the end of any add of a twentieth or more, and whenever the index has grown by an eighth. Returns how many vectors were out of reach.
  size_t unseen = 0;
  size_t adopt() { size_t lost = adopt_once(); for (int i = 0; i < 8 && lost && adopt_once(); i++) {} return lost; }
  size_t adopt_once() {
    unseen = 0; if (!live) return 0; vector<uint32_t> in(n, 0), todo; vector<uint8_t> seen(n, 0); size_t lost = 0;
    for (uint32_t u = 0; u < n; u++) for (int j = 0; j < R; j++) { uint32_t v = link(u, j); if (v != ~0u) in[v]++; }
    auto walk = [&](uint32_t s) { todo.assign(1, s); seen[s] = 1; while (!todo.empty()) { uint32_t u = todo.back(); todo.pop_back(); for (int j = 0; j < R; j++) { uint32_t v = link(u, j); if (v != ~0u && !seen[v]) seen[v] = 1, todo.push_back(v); } } };
    walk(entry);
    for (int round = 0; round < 4; round++) { size_t left = 0;
      for (uint32_t v = 0; v < n; v++) { if (seen[v] || dead[v]) continue; if (!round) lost++;
        int order[256], m = 0; for (int j = 0; j < R; j++) { uint32_t u = link(v, j); if (u != ~0u && seen[u] && !dead[u]) order[m++] = j; }
        std::sort(order, order + m, [&](int a, int b) { return len.p[size_t(v) * R + a] < len.p[size_t(v) * R + b]; }); bool done = false;
        for (int i = 0; i < m && !done; i++) { uint32_t u = link(v, order[i]); int best = -1;
          for (int j = 0; j < R; j++) { uint32_t t = link(u, j); if (t == ~0u) { best = j; break; } if (in[t] >= 2 && (best < 0 || len.p[size_t(u) * R + j] > len.p[size_t(u) * R + best])) best = j; }
          if (best < 0) continue; uint32_t t = link(u, best); if (t != ~0u) in[t]--;
          set_slot(u, best, v, len.p[size_t(v) * R + order[i]]); own[u] |= 1ull << best; in[v]++; done = true; }
        if (done) walk(v); else left++; }
      if (!left) break; }
    return lost;
  }
  float spread(uint32_t u) const { const int8_t* c = code(u); float t = 0, st = step_of(u); for (int k = 0; k < d; k++) { float z = c[k] * st + off[k] - mean[k]; t += z * z; } return t; }

  // ---- deleting: a deleted vector stops being returned at once, but keeps its links until compact() repairs around it ----
  size_t live = 0; vector<uint32_t> spare;
  bool remove(uint32_t u) { if (u >= n || dead[u]) return false; dead[u] = 1; live--; return true; }
  size_t compact(int T) {
    vector<uint8_t> was(dead.begin(), dead.begin() + n); for (uint32_t u : spare) was[u] = 0; size_t cut = 0; for (uint32_t u = 0; u < n; u++) cut += was[u]; if (!cut) return 0;
    vector<Work> W(T); vector<vector<Cand>> nl(n); vector<int> nd(n, -1);
    parallel(n, T, [&](int u, int t) { if (dead[u]) return; bool hit = false; for (int j = 0; j < R; j++) { uint32_t v = link(u, j); hit |= v != ~0u && dead[v]; } if (!hit) return;
      Work& w = W[t]; w.c.clear(); vector<uint8_t> lu(dp); lift(u, lu.data());                  // inherit the links of each deleted neighbour
      for (int j = 0; j < R; j++) { uint32_t v = link(u, j); if (v == ~0u) continue; if (!dead[v]) { w.c.push_back({len.p[size_t(u) * R + j], v}); continue; }
        for (int i = 0; i < R; i++) { uint32_t z = link(v, i); if (z != ~0u && !dead[z] && z != (uint32_t)u) w.c.push_back({dist(lu.data(), norm(u), step_of(u), z), z}); } }
      nd[u] = prune(u, w); nl[u] = w.out; });
    Index* self = this; parallel(n, T, [&](int u, int) { if (nd[u] >= 0) self->set_links(u, nl[u], nd[u]); });
    for (uint32_t u = 0; u < n; u++) if (was[u]) { for (int j = 0; j < R; j++) set_slot(u, j, ~0u, 0); own[u] = 0; spare.push_back(u); }
    if (dead[entry] && live) { float best = 1e30f; for (uint32_t u = 0; u < n; u++) if (!dead[u]) { float z = spread(u); if (z < best) best = z, entry = u; } }
    adopt();
    return cut;
  }

  // ---- files ----
  template <class F> void stream(F io) {
    int head_[8] = {d, H, bits, R, lossless, int(n), int(entry), int(live)}; io(head_, sizeof head_); d = head_[0]; H = head_[1]; bits = head_[2]; R = head_[3]; lossless = head_[4]; n = head_[5]; entry = head_[6]; live = head_[7];
    if (d <= 0 || d > 8192 || H <= 0 || H > 2048 || R <= 0 || R > 64 || R % 32 || bits < 1 || bits > 2) throw std::runtime_error("not a Sketchwalk index"); shape();
    float f[3] = {scale, hs, err}; io(f, sizeof f); scale = f[0]; hs = f[1]; err = f[2]; off.resize(d); mean.resize(d); M.resize(size_t(H) * d); io(off.data(), 4 * off.size()); io(mean.data(), 4 * mean.size()); io(M.data(), 4 * M.size());
    reserve(n); io(blk.p, n * B); io(head.p, size_t(n) * H); if (!lossless) io(fine.p, size_t(n) * dp); io(len.p, size_t(n) * R * 4); io(own.data(), size_t(n) * 8); io(dead.data(), n);
    uint64_t c = spare.size(); io(&c, 8); if (c > n) throw std::runtime_error("damaged index file"); spare.resize(c); io(spare.data(), 4 * c);
  }
  static constexpr char MAGIC[9] = "SKWALK03";
  void save(const std::string& path) { std::string tmp = path + ".part"; FILE* f = fopen(tmp.c_str(), "wb"); if (!f) throw std::runtime_error("cannot write " + path); bool ok = fwrite(MAGIC, 1, 8, f) == 8;
    stream([&](void* p, size_t b) { ok = ok && (!b || fwrite(p, 1, b, f) == b); }); ok = !fclose(f) && ok; if (!ok || rename(tmp.c_str(), path.c_str())) { ::remove(tmp.c_str()); throw std::runtime_error("could not finish writing " + path); } }
  void load(const std::string& path) { FILE* f = fopen(path.c_str(), "rb"); if (!f) throw std::runtime_error("cannot open " + path); char m[8]; bool ok = fread(m, 1, 8, f) == 8 && !memcmp(m, MAGIC, 8);
    try { if (!ok) throw std::runtime_error("not a Sketchwalk index"); stream([&](void* p, size_t b) { if (b && fread(p, 1, b, f) != b) throw std::runtime_error("damaged index file"); }); } catch (...) { fclose(f); throw; }
    fclose(f); quantise_basis();
    for (uint32_t u = 0; u < n; u++) for (int j = 0; j < R; j++) if (link(u, j) != ~0u && link(u, j) >= n) throw std::runtime_error("damaged index file"); if (n && entry >= n) throw std::runtime_error("damaged index file"); }
};
constexpr char Index::MAGIC[9];
}  // namespace sw
