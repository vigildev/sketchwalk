// The all-MiniLM-L6-v2 text encoder, written from scratch: WordPiece tokenizer, six transformer layers, 8-bit weights.
#pragma once
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "../sketchwalk/kernels.hpp"

struct MiniLM {
  static constexpr int D = 384, F = 1536, HEADS = 12, K = D / HEADS, LAYERS = 6, MAXT = 256;
  struct Mat { const int8_t* w; const float* s; const float* b; int out, in; std::vector<int32_t> sum; };   // rows of 8-bit weights, one scale each
  Mat word, pos, q[LAYERS], k[LAYERS], v[LAYERS], o[LAYERS], up[LAYERS], down[LAYERS]; const float *type0, *n0g, *n0b, *n1g[LAYERS], *n1b[LAYERS], *n2g[LAYERS], *n2b[LAYERS];
  std::unordered_map<std::string, int> vocab; std::vector<uint8_t> file;

  explicit MiniLM(std::vector<uint8_t> data) : file(std::move(data)) {        // file: every float array, then every 8-bit matrix, then the vocabulary
    const uint8_t* p = file.data(); auto f = [&](int n) { auto* r = (const float*)p; p += n * 4; return r; };
    std::vector<Mat*> all; auto mat = [&](Mat& m, int out, int in, bool bias) { m.out = out; m.in = in; m.s = f(out); m.b = bias ? f(out) : nullptr; all.push_back(&m); };
    mat(word, 30522, D, false); mat(pos, 512, D, false); type0 = f(D); n0g = f(D); n0b = f(D);
    for (int l = 0; l < LAYERS; l++) { mat(q[l], D, D, true); mat(k[l], D, D, true); mat(v[l], D, D, true); mat(o[l], D, D, true); n1g[l] = f(D); n1b[l] = f(D); mat(up[l], F, D, true); mat(down[l], D, F, true); n2g[l] = f(D); n2b[l] = f(D); }
    for (Mat* m : all) { m->w = (const int8_t*)p; p += size_t(m->out) * m->in; if (m->b) { m->sum.resize(m->out); for (int r = 0; r < m->out; r++) for (int i = 0; i < m->in; i++) m->sum[r] += m->w[size_t(r) * m->in + i]; } }
    const char *c = (const char*)p, *e = (const char*)file.data() + file.size(); int id = 0; while (c < e) { const char* z = (const char*)memchr(c, '\n', e - c); if (!z) z = e; vocab.emplace(std::string(c, z), id++); c = z + 1; }
  }

  // ---- text to tokens ----
  static uint32_t next_char(const std::string& s, size_t& i) { uint8_t a = s[i++]; int n = a >= 0xF0 ? 3 : a >= 0xE0 ? 2 : a >= 0xC0 ? 1 : 0; uint32_t c = n == 3 ? a & 7 : n == 2 ? a & 15 : n ? a & 31 : a; while (n-- && i < s.size()) c = c << 6 | (uint8_t(s[i++]) & 63); return c; }
  static void put_char(std::string& s, uint32_t c) { if (c < 0x80) s += char(c); else if (c < 0x800) { s += char(0xC0 | c >> 6); s += char(0x80 | (c & 63)); } else if (c < 0x10000) { s += char(0xE0 | c >> 12); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); } else { s += char(0xF0 | c >> 18); s += char(0x80 | (c >> 12 & 63)); s += char(0x80 | (c >> 6 & 63)); s += char(0x80 | (c & 63)); } }
  static uint32_t fold(uint32_t c) {                                          // lower case, accents removed (Latin; the page folds the rest)
    if (c < 0x80) return c >= 'A' && c <= 'Z' ? c + 32 : c;
    static const char* t = "aaaaaa\0ceeeeiiii\0nooooo\0\0uuuuy\0\0aaaaaa\0ceeeeiiii\0nooooo\0\0uuuuy\0y";
    if (c >= 0xC0 && c <= 0xFF) { char r = t[c - 0xC0]; if (r) return r; return c < 0xE0 && c != 0xD7 && c != 0xDF ? c + 32 : c; }
    if (c >= 0x391 && c <= 0x3A9) return c + 32; if (c >= 0x410 && c <= 0x42F) return c + 32; if (c >= 0x400 && c <= 0x40F) return c + 80; return c; }
  static bool punct(uint32_t c) { return (c >= 33 && c <= 47) || (c >= 58 && c <= 64) || (c >= 91 && c <= 96) || (c >= 123 && c <= 126) || (c >= 0x2010 && c <= 0x2027) || (c >= 0x2030 && c <= 0x205E) || c == 0xA1 || c == 0xA7 || c == 0xAB || c == 0xB6 || c == 0xB7 || c == 0xBB || c == 0xBF || (c >= 0x3001 && c <= 0x3003) || (c >= 0x3008 && c <= 0x3011); }
  static bool cjk(uint32_t c) { return (c >= 0x4E00 && c <= 0x9FFF) || (c >= 0x3400 && c <= 0x4DBF) || (c >= 0xF900 && c <= 0xFAFF) || (c >= 0x20000 && c <= 0x2CEAF); }
  std::vector<int> tokens(const std::string& s, int maxt) const {
    std::vector<int> out{101}; std::string w; auto flush = [&] { if (w.empty()) return; size_t a = 0; std::vector<int> piece; if (w.size() > 400) piece.push_back(100), a = w.size();
      while (a < w.size()) { size_t b = w.size(); int id = -1; for (; b > a; b--) { if (b < w.size() && (uint8_t(w[b]) & 0xC0) == 0x80) continue; auto it = vocab.find((a ? "##" : "") + w.substr(a, b - a)); if (it != vocab.end()) { id = it->second; break; } } if (id < 0) { piece.assign(1, 100); break; } piece.push_back(id); a = b; }
      out.insert(out.end(), piece.begin(), piece.end()); w.clear(); };
    for (size_t i = 0; i < s.size();) { uint32_t c = next_char(s, i); if (c == 0 || c == 0xFFFD || (c >= 0x300 && c <= 0x36F) || c == 0xAD || (c >= 0x200B && c <= 0x200F)) continue;
      if (c <= 32 || c == 0xA0 || c == 0x3000 || (c >= 0x2000 && c <= 0x200A)) { flush(); continue; } c = fold(c); if (punct(c) || cjk(c)) { flush(); put_char(w, c); flush(); } else put_char(w, c); if ((int)out.size() > maxt) break; }
    flush(); if ((int)out.size() > maxt - 1) out.resize(maxt - 1); out.push_back(102); return out;
  }

  // ---- the network ----
  static void norm(float* x, const float* g, const float* b) { float m = 0, v = 0; for (int i = 0; i < D; i++) m += x[i]; m /= D; for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m); v = 1 / std::sqrt(v / D + 1e-12f); for (int i = 0; i < D; i++) x[i] = (x[i] - m) * v * g[i] + b[i]; }
  static void apply(const Mat& m, const float* x, float* y) {                 // y = W x + b, with x rounded to 8 bits on the way in
    alignas(64) uint8_t u[F]; float mx = 1e-9f; for (int i = 0; i < m.in; i++) mx = std::max(mx, std::fabs(x[i])); float st = mx / 127, inv = 1 / st; for (int i = 0; i < m.in; i++) u[i] = uint8_t(int(x[i] * inv + 128.5f));
    for (int r = 0; r < m.out; r++) y[r] = sw::dot(u, m.w + size_t(r) * m.in, m.in, m.sum[r]) * m.s[r] * st + m.b[r]; }
  void encode(const std::string& text, float* out, int maxt = MAXT) const {
    std::vector<int> t = tokens(text, maxt); int n = int(t.size()); std::vector<float> x(n * D), Q(n * D), Kk(n * D), V(n * D), a(n), h(F), y(D), z(D);
    for (int i = 0; i < n; i++) { for (int j = 0; j < D; j++) x[i * D + j] = word.w[size_t(t[i]) * D + j] * word.s[t[i]] + pos.w[i * D + j] * pos.s[i] + type0[j]; norm(&x[i * D], n0g, n0b); }
    for (int l = 0; l < LAYERS; l++) {
      for (int i = 0; i < n; i++) { apply(q[l], &x[i * D], &Q[i * D]); apply(k[l], &x[i * D], &Kk[i * D]); apply(v[l], &x[i * D], &V[i * D]); }
      for (int i = 0; i < n; i++) { std::fill(y.begin(), y.end(), 0.f);
        for (int c = 0; c < HEADS; c++) { const float* qi = &Q[i * D + c * K]; float mx = -1e30f, sm = 0; for (int j = 0; j < n; j++) { float s = 0; const float* kj = &Kk[j * D + c * K]; for (int e = 0; e < K; e++) s += qi[e] * kj[e]; a[j] = s / std::sqrt(float(K)); mx = std::max(mx, a[j]); }
          for (int j = 0; j < n; j++) sm += a[j] = std::exp(a[j] - mx); for (int j = 0; j < n; j++) { float g = a[j] / sm; const float* vj = &V[j * D + c * K]; for (int e = 0; e < K; e++) y[c * K + e] += g * vj[e]; } }
        apply(o[l], y.data(), z.data()); float* xi = &x[i * D]; for (int j = 0; j < D; j++) xi[j] += z[j]; }
      for (int i = 0; i < n; i++) { float* xi = &x[i * D]; norm(xi, n1g[l], n1b[l]); apply(up[l], xi, h.data()); for (int j = 0; j < F; j++) h[j] = .5f * h[j] * (1 + std::erf(h[j] * .70710678f)); apply(down[l], h.data(), z.data()); for (int j = 0; j < D; j++) xi[j] += z[j]; norm(xi, n2g[l], n2b[l]); }
    }
    float s = 0; for (int j = 0; j < D; j++) { float m = 0; for (int i = 0; i < n; i++) m += x[i * D + j]; out[j] = m; s += m * m; } s = 1 / std::sqrt(s); for (int j = 0; j < D; j++) out[j] *= s;
  }
};
