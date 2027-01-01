// What the page calls: load the encoder and the sketches, then ask(text) -> the best articles.
#include <algorithm>
#include <cstdlib>
#include "minilm.hpp"
#define API(name) extern "C" __attribute__((export_name(#name), used))
static MiniLM* model; static const uint8_t *blocks, *planes; static int n; static const float *mean, *turn; static float vec[384], h[384]; static uint8_t lut[96 * 16]; static int32_t out_id[64]; static float out_s[64];
API(alloc) void* w_alloc(size_t b) { return aligned_alloc(64, (b + 127) / 64 * 64); }
API(set_model) void set_model(const uint8_t* p, size_t b) { model = new MiniLM(std::vector<uint8_t>(p, p + b)); }
API(set_sketches) void set_sketches(const uint8_t* p) {   // [n][mean][rotation][blocks of 32: ids, a, b, signs]
  n = *(const int32_t*)p; mean = (const float*)(p + 64); turn = mean + 384; blocks = p + 64 + 4 * 384 * 385; }
API(set_planes) void set_planes(const uint8_t* p) { planes = p; }        // per article: a scale, then three more bits per dimension
API(tokens) int count_tokens(const char* s) { return int(model->tokens(s, 256).size()) - 2; }
API(embed) const float* embed(const char* s) { model->encode(s, vec, 128); return vec; }
API(ids) const int32_t* r_ids() { return out_id; }
API(scores) const float* r_scores() { return out_s; }
API(compare) int compare(int k) {                          // score every article by its 1-bit sketch, then sharpen the best 200
  float qm = 0, inv, lo; for (int r = 0; r < 384; r++) { float s = 0; for (int i = 0; i < 384; i++) s += turn[r * 384 + i] * (vec[i] - mean[i]); h[r] = s; } for (int i = 0; i < 384; i++) qm += mean[i] * (vec[i] - mean[i]);
  sw::make_lut(h, 384, 1, lut, inv, lo);
  static float od[1024]; static uint32_t oi[1024]; struct C { float d; uint32_t i; }; static C c[1024]; int m = 0; float thr = 1e30f; const int P = 200;
  for (int b = 0; b * 32 < n; b++) { m += sw::scan32(blocks + size_t(b) * 1920, 96, lut, inv, lo, 0, thr, od + m, oi + m);
    if (m > 900) { for (int i = 0; i < m; i++) c[i] = {od[i], oi[i]}; std::nth_element(c, c + P, c + m, [](const C& x, const C& y) { return x.d < y.d; }); thr = c[P].d; m = P; for (int i = 0; i < m; i++) od[i] = c[i].d, oi[i] = c[i].i; } }
  for (int i = 0; i < m; i++) c[i] = {od[i], oi[i]}; auto less = [](const C& x, const C& y) { return x.d < y.d; };
  if (m > P) { std::nth_element(c, c + P, c + m, less); m = P; }
  if (planes) for (int j = 0; j < m; j++) { uint32_t u = c[j].i; const uint8_t* bl = blocks + size_t(u / 32) * 1920; const uint8_t* q = planes + size_t(u) * 152; float f = ((const float*)q)[0], base = ((const float*)q)[1], s = 0; q += 8; int w = u % 32;
    for (int i = 0; i < 384; i++) { int t = bl[384 + i / 4 * 16 + w % 16] >> (w >= 16 ? 4 : 0) >> (i % 4) & 1, v = 0; for (int p = 0; p < 3; p++) v |= (q[p * 48 + i / 8] >> (i % 8) & 1) << p; s += h[i] * (float(t ? v : v - 8) + .5f); } c[j].d = -(s * f + base); }
  k = std::min(std::min(k, m), 64); std::partial_sort(c, c + k, c + m, less); for (int i = 0; i < k; i++) out_id[i] = c[i].i, out_s[i] = -c[i].d - 0 * qm + qm; return k; }
static uint8_t* heat; API(glow) const uint8_t* glow() {   // how close every article is to the question, 0 to 255, for the map
  if (!heat) heat = (uint8_t*)w_alloc(n + 32); float inv, lo; sw::make_lut(h, 384, 1, lut, inv, lo); static float od[64]; static uint32_t oi[64]; double sum = 0, sq = 0; float* s = (float*)w_alloc(4 * (n + 32));
  for (int b = 0; b * 32 < n; b++) { int m = sw::scan32(blocks + size_t(b) * 1920, 96, lut, inv, lo, 0, 1e30f, od, oi); for (int i = 0; i < m; i++) { float v = -od[i]; s[b * 32 + i] = v; sum += v; sq += double(v) * v; } }
  float mu = float(sum / n), sd = float(std::sqrt(std::max(1e-12, sq / n - double(mu) * mu))), top = -1e9f; for (int i = 0; i < n; i++) top = std::max(top, s[i]); float from = mu + 3.2f * sd, f = 255 / std::max(1e-6f, top - from);
  for (int i = 0; i < n; i++) heat[i] = uint8_t(std::min(255.f, std::max(0.f, (s[i] - from) * f))); free(s); return heat; }
