// The few inner loops that decide the speed, written once per instruction set.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512VBMI2__) && defined(__AVX512VL__)
#define SW_AVX512 1
#endif
#if defined(__AVX2__)
#include <immintrin.h>
#endif
#define SW_PREFETCH(p) __builtin_prefetch((const void*)(p))
namespace sw {
#if SW_AVX512
inline int32_t dot_u8s8(const uint8_t* a, const int8_t* b, int d) {
  __m512i s = _mm512_setzero_si512(), t = s; int i = 0;
  for (; i + 128 <= d; i += 128) { s = _mm512_dpbusd_epi32(s, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i)); t = _mm512_dpbusd_epi32(t, _mm512_loadu_si512(a + i + 64), _mm512_loadu_si512(b + i + 64)); }
  for (; i < d; i += 64) s = _mm512_dpbusd_epi32(s, _mm512_loadu_si512(a + i), _mm512_loadu_si512(b + i));
  return _mm512_reduce_add_epi32(_mm512_add_epi32(s, t));
}
inline float dot_fine(const float* q, const float* o, const int8_t* hi, const int8_t* lo, int d) {   // <q - o, hi + lo/256>
  __m512 s = _mm512_setzero_ps(), t = s;
  for (int i = 0; i < d; i += 32) { __mmask32 r = d - i >= 32 ? ~0u : (1u << (d - i)) - 1;
    __m512i v = _mm512_add_epi16(_mm512_slli_epi16(_mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(hi + i))), 8), _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(lo + i))));
    s = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_castsi512_si256(v))), _mm512_sub_ps(_mm512_maskz_loadu_ps(__mmask16(r), q + i), _mm512_maskz_loadu_ps(__mmask16(r), o + i)), s);
    t = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(v, 1))), _mm512_sub_ps(_mm512_maskz_loadu_ps(__mmask16(r >> 16), q + i + 16), _mm512_maskz_loadu_ps(__mmask16(r >> 16), o + i + 16)), t); }
  return _mm512_reduce_add_ps(_mm512_add_ps(s, t)) / 256;
}
// Estimate the distance to 32 neighbours at once and append those below thr. Returns how many.
inline int scan32(const uint8_t* p, int G, const uint8_t* lut, float inv, float lo, float dq, float thr, float* od, uint32_t* oi) {
  const __m512i lm = _mm512_set1_epi8(15); __m512i A = _mm512_setzero_si512(), B = A, C = A, D = A; const uint8_t* c = p + 384;
  for (int g = 0; g < G; g += 4) { __m512i z = _mm512_loadu_si512(c + g * 16), l = _mm512_loadu_si512(lut + g * 16);
    __m512i r = _mm512_shuffle_epi8(l, _mm512_and_si512(z, lm)), h = _mm512_shuffle_epi8(l, _mm512_and_si512(_mm512_srli_epi16(z, 4), lm));
    A = _mm512_add_epi16(A, r); B = _mm512_add_epi16(B, _mm512_srli_epi16(r, 8)); C = _mm512_add_epi16(C, h); D = _mm512_add_epi16(D, _mm512_srli_epi16(h, 8)); }
  auto red = [](__m512i a, __m512i b) { a = _mm512_sub_epi16(a, _mm512_slli_epi16(b, 8));
    auto f = [](__m512i v) { __m256i y = _mm256_add_epi16(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1)); return _mm_add_epi16(_mm256_castsi256_si128(y), _mm256_extracti128_si256(y, 1)); };
    __m128i e = f(a), o = f(b); return _mm256_set_m128i(_mm_unpackhi_epi16(e, o), _mm_unpacklo_epi16(e, o)); };
  __m256i s[2] = {red(A, B), red(C, D)}; const float *a = (const float*)(p + 128), *b = (const float*)(p + 256); int m = 0;
  for (int w = 0; w < 2; w++) { __m512 v = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(s[w])), _mm512_set1_ps(inv), _mm512_set1_ps(lo));
    v = _mm512_add_ps(_mm512_set1_ps(dq), _mm512_fmadd_ps(v, _mm512_loadu_ps(b + w * 16), _mm512_loadu_ps(a + w * 16)));
    __mmask16 k = _mm512_cmp_ps_mask(v, _mm512_set1_ps(thr), _CMP_LT_OQ);
    _mm512_storeu_ps(od + m, _mm512_maskz_compress_ps(k, v)); _mm512_storeu_si512(oi + m, _mm512_maskz_compress_epi32(k, _mm512_loadu_si512(p + w * 64))); m += __builtin_popcount(k); }
  return m;
}
inline int argmin(const float* a, int n) {
  __m512 b = _mm512_set1_ps(3e38f); int i = 0; for (; i + 16 <= n; i += 16) b = _mm512_min_ps(b, _mm512_loadu_ps(a + i));
  __mmask16 r = __mmask16((1u << (n - i)) - 1); b = _mm512_mask_min_ps(b, r, b, _mm512_maskz_loadu_ps(r, a + i)); b = _mm512_set1_ps(_mm512_reduce_min_ps(b));
  for (i = 0; i < n; i += 16) { unsigned k = _mm512_cmp_ps_mask(b, _mm512_loadu_ps(a + i), _CMP_EQ_OQ); if (k) return std::min(n - 1, i + __builtin_ctz(k)); } return 0;
}
inline int32_t dot(const uint8_t* a, const int8_t* b, int d, int32_t sum_b) { return dot_u8s8(a, b, d) - 128 * sum_b; }
#elif defined(__AVX2__)
#define SW_AVX2 1
inline int32_t sum8(__m256i v) { __m128i x = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); x = _mm_add_epi32(x, _mm_shuffle_epi32(x, 0x4E)); return _mm_cvtsi128_si32(_mm_add_epi32(x, _mm_shuffle_epi32(x, 0xB1))); }
// AVX2 cannot pack the chosen lanes of a register together, so a table says how to shuffle them to the front.
struct Pack8 { alignas(32) uint32_t t[256][8]; Pack8() { for (int m = 0; m < 256; m++) { int o = 0; for (int j = 0; j < 8; j++) if (m >> j & 1) t[m][o++] = j; for (; o < 8; o++) t[m][o] = 0; } } };
inline const Pack8 pack8;
inline int put8(__m256 x, __m256i y, unsigned k, float* a, uint32_t* b) {   // write the lanes in k, packed; returns how many
  __m256i p = _mm256_load_si256((const __m256i*)pack8.t[k]); _mm256_storeu_ps(a, _mm256_permutevar8x32_ps(x, p)); _mm256_storeu_si256((__m256i*)b, _mm256_permutevar8x32_epi32(y, p)); return __builtin_popcount(k);
}
// <a - 128, b>, where a is the vector stored shifted up by 128 and sum_b is the sum of b
inline int32_t dot(const uint8_t* a, const int8_t* b, int d, int32_t sum_b) {
  __m256i s = _mm256_setzero_si256(), t = s; const __m256i lo = _mm256_set1_epi16(255), one = _mm256_set1_epi16(1); (void)lo; (void)one; (void)t;
  for (int i = 0; i < d; i += 32) { __m256i x = _mm256_loadu_si256((const __m256i*)(a + i)), y = _mm256_loadu_si256((const __m256i*)(b + i));
#if defined(__AVXVNNI__)
    s = _mm256_dpbusd_avx_epi32(s, x, y);
#else
    // split a into its low and high 4 bits so that the 16-bit sums cannot overflow
    const __m256i m = _mm256_set1_epi8(15); s = _mm256_add_epi32(s, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(x, m), y), one)); t = _mm256_add_epi32(t, _mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(x, 4), m), y), one));
#endif
  }
  return sum8(_mm256_add_epi32(s, _mm256_slli_epi32(t, 4))) - 128 * sum_b;
}
inline int scan32(const uint8_t* p, int G, const uint8_t* lut, float inv, float lo, float dq, float thr, float* od, uint32_t* oi) {
  const __m256i lm = _mm256_set1_epi8(15); __m256i A = _mm256_setzero_si256(), B = A, C = A, D = A; const uint8_t* c = p + 384;
  for (int g = 0; g < G; g += 2) { __m256i z = _mm256_loadu_si256((const __m256i*)(c + g * 16)), l = _mm256_loadu_si256((const __m256i*)(lut + g * 16));
    __m256i r = _mm256_shuffle_epi8(l, _mm256_and_si256(z, lm)), h = _mm256_shuffle_epi8(l, _mm256_and_si256(_mm256_srli_epi16(z, 4), lm));
    A = _mm256_add_epi16(A, r); B = _mm256_add_epi16(B, _mm256_srli_epi16(r, 8)); C = _mm256_add_epi16(C, h); D = _mm256_add_epi16(D, _mm256_srli_epi16(h, 8)); }
  auto red = [](__m256i a, __m256i b) { a = _mm256_sub_epi16(a, _mm256_slli_epi16(b, 8)); __m128i e = _mm_add_epi16(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1)), o = _mm_add_epi16(_mm256_castsi256_si128(b), _mm256_extracti128_si256(b, 1)); return _mm256_set_m128i(_mm_unpackhi_epi16(e, o), _mm_unpacklo_epi16(e, o)); };
  alignas(32) uint16_t s[32]; _mm256_store_si256((__m256i*)s, red(A, B)); _mm256_store_si256((__m256i*)(s + 16), red(C, D));
  const float *a = (const float*)(p + 128), *b = (const float*)(p + 256); const uint32_t* id = (const uint32_t*)p; int m = 0;
  for (int w = 0; w < 32; w += 8) { __m256 v = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_load_si128((const __m128i*)(s + w)))), _mm256_set1_ps(inv)), _mm256_set1_ps(lo));
    v = _mm256_add_ps(_mm256_set1_ps(dq), _mm256_add_ps(_mm256_mul_ps(v, _mm256_loadu_ps(b + w)), _mm256_loadu_ps(a + w)));
    m += put8(v, _mm256_loadu_si256((const __m256i*)(id + w)), _mm256_movemask_ps(_mm256_cmp_ps(v, _mm256_set1_ps(thr), _CMP_LT_OQ)), od + m, oi + m); }
  return m;
}
inline int argmin(const float* a, int n) {
  __m256 b = _mm256_set1_ps(3e38f), c = b; int i = 0; for (; i + 16 <= n; i += 16) { b = _mm256_min_ps(b, _mm256_loadu_ps(a + i)); c = _mm256_min_ps(c, _mm256_loadu_ps(a + i + 8)); }
  b = _mm256_min_ps(b, c); __m128 h = _mm_min_ps(_mm256_castps256_ps128(b), _mm256_extractf128_ps(b, 1)); h = _mm_min_ps(h, _mm_movehl_ps(h, h)); float m = std::min(_mm_cvtss_f32(h), _mm_cvtss_f32(_mm_shuffle_ps(h, h, 1)));
  for (; i < n; i++) m = a[i] < m ? a[i] : m;
  for (i = 0; i + 8 <= n; i += 8) { unsigned k = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_set1_ps(m), _mm256_loadu_ps(a + i), _CMP_EQ_OQ)); if (k) return i + __builtin_ctz(k); }
  for (; i < n; i++) if (a[i] == m) return i;
  return 0;
}
#if !defined(__AVXVNNI__)
// No byte dot-product instruction here. So the query also keeps its low and high 4 bits apart, and the projection is held in 4 bits:
// sums of such small products fit 16 bits for 8 steps in a row, which halves the work of the two busiest loops.
#define SW_SPLIT 1
inline void split4(uint8_t* a, int d) {                    // a[0..d) -> low halves at a + d, high halves at a + 2d
  const __m256i m = _mm256_set1_epi8(15);
  for (int i = 0; i < d; i += 32) { __m256i x = _mm256_loadu_si256((const __m256i*)(a + i)); _mm256_storeu_si256((__m256i*)(a + d + i), _mm256_and_si256(x, m)); _mm256_storeu_si256((__m256i*)(a + 2 * d + i), _mm256_and_si256(_mm256_srli_epi16(x, 4), m)); }
}
inline int32_t dot_q(const uint8_t* a, const int8_t* b, int d, int32_t sum_b) {   // the same value as dot, for a query that split4 has prepared
  const uint8_t *lo = a + d, *hi = lo + d; const __m256i one = _mm256_set1_epi16(1); __m256i s = _mm256_setzero_si256(), t = s;
  for (int i = 0; i < d;) { __m256i u = _mm256_setzero_si256(), v = u;
    for (int e = std::min(d, i + 256); i < e; i += 32) { __m256i y = _mm256_loadu_si256((const __m256i*)(b + i)); u = _mm256_add_epi16(u, _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(lo + i)), y)); v = _mm256_add_epi16(v, _mm256_maddubs_epi16(_mm256_loadu_si256((const __m256i*)(hi + i)), y)); }
    s = _mm256_add_epi32(s, _mm256_madd_epi16(u, one)); t = _mm256_add_epi32(t, _mm256_madd_epi16(v, one)); }
  return sum8(_mm256_add_epi32(s, _mm256_slli_epi32(t, 4))) - 128 * sum_b;
}
inline void project4(const uint8_t* const* q, int m, const int8_t* M, int dp, int H, const int32_t* sum, float* const* o) {   // M holds -7..7; four rows at a time, for every query, so the rows stay in the nearest cache
  const __m256i one = _mm256_set1_epi16(1);
  for (int r = 0; r < H; r += 4) { const int8_t* w = M + size_t(r) * dp;
    for (int j = 0; j < m; j++) { const uint8_t* x = q[j]; __m256i s[4] = {_mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256(), _mm256_setzero_si256()};
      for (int i = 0; i < dp;) { __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
        for (int e = std::min(dp, i + 256); i < e; i += 32) { __m256i a = _mm256_loadu_si256((const __m256i*)(x + i));
          a0 = _mm256_add_epi16(a0, _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i*)(w + i)))); a1 = _mm256_add_epi16(a1, _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i*)(w + dp + i))));
          a2 = _mm256_add_epi16(a2, _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i*)(w + 2 * dp + i)))); a3 = _mm256_add_epi16(a3, _mm256_maddubs_epi16(a, _mm256_loadu_si256((const __m256i*)(w + 3 * dp + i)))); }
        s[0] = _mm256_add_epi32(s[0], _mm256_madd_epi16(a0, one)); s[1] = _mm256_add_epi32(s[1], _mm256_madd_epi16(a1, one)); s[2] = _mm256_add_epi32(s[2], _mm256_madd_epi16(a2, one)); s[3] = _mm256_add_epi32(s[3], _mm256_madd_epi16(a3, one)); }
      for (int t = 0; t < 4; t++) o[j][r + t] = float(sum8(s[t]) - 128 * sum[r + t]); } }
}
#endif
#else
// 128-bit version: ARM NEON, WebAssembly, or plain C++ when neither is there
#if defined(__ARM_NEON)
}
#include <arm_neon.h>
namespace sw {
typedef uint8x16_t v16; typedef uint16x8_t v8;
inline v16 ld(const void* p) { return vld1q_u8((const uint8_t*)p); }
inline v16 pick(v16 t, v16 i) { return vqtbl1q_u8(t, i); }
inline v16 low4(v16 a) { return vandq_u8(a, vdupq_n_u8(15)); } inline v16 high4(v16 a) { return vshrq_n_u8(a, 4); }
inline v8 addlo(v8 s, v16 a) { return vaddw_u8(s, vget_low_u8(a)); } inline v8 addhi(v8 s, v16 a) { return vaddw_high_u8(s, a); }
inline void st(uint16_t* p, v8 a) { vst1q_u16(p, a); }
#define SW_128 1
#elif defined(__wasm_simd128__)
}
#include <wasm_simd128.h>
namespace sw {
typedef v128_t v16; typedef v128_t v8;
inline v16 ld(const void* p) { return wasm_v128_load(p); }
inline v16 pick(v16 t, v16 i) { return wasm_i8x16_swizzle(t, i); }
inline v16 low4(v16 a) { return wasm_v128_and(a, wasm_i8x16_splat(15)); } inline v16 high4(v16 a) { return wasm_u8x16_shr(a, 4); }
inline v8 addlo(v8 s, v16 a) { return wasm_i16x8_add(s, wasm_u16x8_extend_low_u8x16(a)); } inline v8 addhi(v8 s, v16 a) { return wasm_i16x8_add(s, wasm_u16x8_extend_high_u8x16(a)); }
inline void st(uint16_t* p, v8 a) { wasm_v128_store(p, a); }
#define SW_128 1
#endif
inline int32_t dot(const uint8_t* a, const int8_t* b, int d, int32_t sum_b) {
#if defined(__ARM_FEATURE_DOTPROD)
  (void)sum_b; int32x4_t s = vdupq_n_s32(0), t = s; const uint8x16_t f = vdupq_n_u8(128);
  for (int i = 0; i < d; i += 32) { s = vdotq_s32(s, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a + i), f)), vld1q_s8(b + i)); t = vdotq_s32(t, vreinterpretq_s8_u8(veorq_u8(vld1q_u8(a + i + 16), f)), vld1q_s8(b + i + 16)); }
  return vaddvq_s32(vaddq_s32(s, t));
#elif defined(__wasm_simd128__)
  (void)sum_b; v128_t s = wasm_i32x4_splat(0); const v128_t f = wasm_i8x16_splat(-128);
  for (int i = 0; i < d; i += 16) { v128_t x = wasm_v128_xor(wasm_v128_load(a + i), f), y = wasm_v128_load(b + i);
    s = wasm_i32x4_add(s, wasm_i32x4_add(wasm_i32x4_dot_i16x8(wasm_i16x8_extend_low_i8x16(x), wasm_i16x8_extend_low_i8x16(y)), wasm_i32x4_dot_i16x8(wasm_i16x8_extend_high_i8x16(x), wasm_i16x8_extend_high_i8x16(y)))); }
  return wasm_i32x4_extract_lane(s, 0) + wasm_i32x4_extract_lane(s, 1) + wasm_i32x4_extract_lane(s, 2) + wasm_i32x4_extract_lane(s, 3);
#else
  int32_t s = 0; for (int i = 0; i < d; i++) s += int32_t(a[i]) * b[i]; return s - 128 * sum_b;
#endif
}
inline int scan32(const uint8_t* p, int G, const uint8_t* lut, float inv, float lo, float dq, float thr, float* od, uint32_t* oi) {
  alignas(16) uint16_t s[32] = {0}; const uint8_t* c = p + 384;
#if SW_128
  v8 A = {}, B = A, C = A, D = A;
  for (int g = 0; g < G; g++) { v16 z = ld(c + g * 16), l = ld(lut + g * 16), r = pick(l, low4(z)), h = pick(l, high4(z)); A = addlo(A, r); B = addhi(B, r); C = addlo(C, h); D = addhi(D, h); }
  st(s, A); st(s + 8, B); st(s + 16, C); st(s + 24, D);
#else
  for (int g = 0; g < G; g++) for (int i = 0; i < 16; i++) { uint8_t z = c[g * 16 + i]; s[i] += lut[g * 16 + (z & 15)]; s[i + 16] += lut[g * 16 + (z >> 4)]; }
#endif
  const uint32_t* id = (const uint32_t*)p; const float *a = (const float*)(p + 128), *b = (const float*)(p + 256); int m = 0; float v[32];
  for (int i = 0; i < 32; i++) v[i] = dq + a[i] + b[i] * (s[i] * inv + lo);
  for (int i = 0; i < 32; i++) { od[m] = v[i]; oi[m] = id[i]; m += v[i] < thr; } return m;
}
#endif
#if SW_SPLIT
constexpr int PROJ_TOP = 7;                                // largest value in the small copy of the projection
#else
constexpr int PROJ_TOP = 127;
inline void split4(uint8_t*, int) {}
inline int32_t dot_q(const uint8_t* a, const int8_t* b, int d, int32_t sum_b) { return dot(a, b, d, sum_b); }
#endif
#if !SW_AVX512
inline float dot_fine(const float* q, const float* o, const int8_t* hi, const int8_t* lo, int d) { float s = 0; for (int i = 0; i < d; i++) s += (q[i] - o[i]) * float(hi[i] * 256 + lo[i]); return s / 256; }
#if !SW_AVX2
inline int argmin(const float* a, int n) { float b = a[0]; for (int i = 1; i < n; i++) b = a[i] < b ? a[i] : b; for (int i = 0; i < n; i++) if (a[i] == b) return i; return 0; }
#endif
#endif

inline void stats(const float* x, const float* o, int d, float& qn, float& mx, int& ints) {   // |x-o|^2, max |x-o|, and whether it fits int8 exactly
#if SW_AVX512
  __m512 n = _mm512_setzero_ps(), m = n; __mmask16 bad = 0;
  for (int i = 0; i < d; i += 16) { __mmask16 r = d - i >= 16 ? 0xFFFF : __mmask16((1u << (d - i)) - 1); __m512 z = _mm512_sub_ps(_mm512_maskz_loadu_ps(r, x + i), _mm512_maskz_loadu_ps(r, o + i)); n = _mm512_fmadd_ps(z, z, n); m = _mm512_max_ps(m, _mm512_abs_ps(z));
    if (ints) bad |= _mm512_cmp_ps_mask(z, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(z)))), _CMP_NEQ_UQ); }
  qn = _mm512_reduce_add_ps(n); mx = _mm512_reduce_max_ps(m); ints = ints && !bad;
#else
  qn = mx = 0; int i = 0;
#if SW_AVX2
  __m256 n = _mm256_setzero_ps(), m = n; const __m256 pos = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  for (; i + 8 <= d; i += 8) { __m256 z = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(o + i)); n = _mm256_add_ps(n, _mm256_mul_ps(z, z)); m = _mm256_max_ps(m, _mm256_and_ps(z, pos)); }
  alignas(32) float t[8]; _mm256_store_ps(t, n); for (float v : t) qn += v; _mm256_store_ps(t, m); for (float v : t) mx = v > mx ? v : mx;
#endif
  for (; i < d; i++) { float z = x[i] - o[i], a = std::fabs(z); qn += z * z; mx = a > mx ? a : mx; }
  if (ints) { int bad = 0; for (int i = 0; i < d; i++) { float z = x[i] - o[i]; bad += z != float(int(z)) || z < -128 || z > 127; } ints = !bad; }
#endif
}
// Round x-o to steps of st, stored shifted up by 128. Returns <x-o, rounding error>.
inline float to_u8(const float* x, const float* o, int d, float st, uint8_t* q) {
  const float inv = 1 / st;
#if SW_AVX512
  __m512 e = _mm512_setzero_ps();
  for (int i = 0; i < d; i += 16) { __mmask16 r = d - i >= 16 ? 0xFFFF : __mmask16((1u << (d - i)) - 1); __m512 z = _mm512_sub_ps(_mm512_maskz_loadu_ps(r, x + i), _mm512_maskz_loadu_ps(r, o + i));
    __m512i t = _mm512_cvtps_epi32(_mm512_mul_ps(z, _mm512_set1_ps(inv))); e = _mm512_fmadd_ps(z, _mm512_fnmadd_ps(_mm512_cvtepi32_ps(t), _mm512_set1_ps(st), z), e);
    _mm_storeu_si128((__m128i*)(q + i), _mm_xor_si128(_mm512_cvtsepi32_epi8(t), _mm_set1_epi8(-128))); }
  return _mm512_reduce_add_ps(e);
#else
  float e = 0; int i = 0;
#if SW_AVX2
  __m256 s = _mm256_setzero_ps();
  for (; i + 8 <= d; i += 8) { __m256 z = _mm256_sub_ps(_mm256_loadu_ps(x + i), _mm256_loadu_ps(o + i)); __m256i t = _mm256_cvtps_epi32(_mm256_mul_ps(z, _mm256_set1_ps(inv)));
    s = _mm256_add_ps(s, _mm256_mul_ps(z, _mm256_sub_ps(z, _mm256_mul_ps(_mm256_cvtepi32_ps(t), _mm256_set1_ps(st))))); __m128i w = _mm_packs_epi32(_mm256_castsi256_si128(t), _mm256_extracti128_si256(t, 1));
    _mm_storel_epi64((__m128i*)(q + i), _mm_xor_si128(_mm_packs_epi16(w, w), _mm_set1_epi8(-128))); }
  alignas(32) float r[8]; _mm256_store_ps(r, s); for (float v : r) e += v;
#endif
  for (; i < d; i++) { float z = x[i] - o[i]; int t = int(z * inv + 128.5f); q[i] = uint8_t(t); e += z * (z - (t - 128) * st); } return e;
#endif
}
inline int32_t sqdiff(const int8_t* a, const int8_t* b, int d) {
#if SW_AVX512
  __m512i s = _mm512_setzero_si512(); for (int i = 0; i < d; i += 32) { __mmask32 r = d - i >= 32 ? ~0u : (1u << (d - i)) - 1; __m512i z = _mm512_sub_epi16(_mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(r, a + i)), _mm512_cvtepi8_epi16(_mm256_maskz_loadu_epi8(r, b + i))); s = _mm512_dpwssd_epi32(s, z, z); }
  return _mm512_reduce_add_epi32(s);
#else
  int32_t s = 0; for (int i = 0; i < d; i++) { int z = a[i] - b[i]; s += z * z; } return s;
#endif
}
inline int take_out(float* a, uint32_t* b, int n, uint32_t u) {       // remove every entry for u, keeping the rest packed
#if SW_AVX512
  const __m512i v = _mm512_set1_epi32(int(u)); int o = 0;
  for (int i = 0; i < n; i += 16) { __m512i y = _mm512_loadu_si512(b + i); __m512 x = _mm512_loadu_ps(a + i); __mmask16 k = _mm512_mask_cmpneq_epi32_mask(n - i >= 16 ? 0xFFFF : __mmask16((1u << (n - i)) - 1), v, y);
    _mm512_storeu_ps(a + o, _mm512_maskz_compress_ps(k, x)); _mm512_storeu_si512(b + o, _mm512_maskz_compress_epi32(k, y)); o += __builtin_popcount(k); }
  return o;
#elif SW_AVX2
  const __m256i v = _mm256_set1_epi32(int(u)); int at[64], c = 0;          // find where u is, usually once or twice, then fill each gap with the last entry
  for (int i = 0; i < n; i += 32) { __m256i e0 = _mm256_cmpeq_epi32(v, _mm256_loadu_si256((const __m256i*)(b + i))), e1 = _mm256_cmpeq_epi32(v, _mm256_loadu_si256((const __m256i*)(b + i + 8))), e2 = _mm256_cmpeq_epi32(v, _mm256_loadu_si256((const __m256i*)(b + i + 16))), e3 = _mm256_cmpeq_epi32(v, _mm256_loadu_si256((const __m256i*)(b + i + 24)));
    __m256i any = _mm256_or_si256(_mm256_or_si256(e0, e1), _mm256_or_si256(e2, e3)); if (_mm256_testz_si256(any, any)) continue;
    unsigned k = unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(e0))) | unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(e1))) << 8 | unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(e2))) << 16 | unsigned(_mm256_movemask_ps(_mm256_castsi256_ps(e3))) << 24;
    for (; k; k &= k - 1) { int j = i + __builtin_ctz(k); if (j < n && c < 64) at[c++] = j; } }
  while (c) { int j = at[--c]; n--; a[j] = a[n]; b[j] = b[n]; }
  return n;
#else
  int o = 0; for (int i = 0; i < n; i++) { float x = a[i]; uint32_t w = b[i]; a[o] = x; b[o] = w; o += w != u; } return o;
#endif
}
inline int keep_less(float* a, uint32_t* b, int n, float t) {
#if SW_AVX512
  int o = 0; const __m512 v = _mm512_set1_ps(t);
  for (int i = 0; i < n; i += 16) { __m512 x = _mm512_loadu_ps(a + i); __mmask16 k = _mm512_mask_cmp_ps_mask(n - i >= 16 ? 0xFFFF : __mmask16((1u << (n - i)) - 1), x, v, _CMP_LE_OQ); __m512i y = _mm512_loadu_si512(b + i);
    _mm512_storeu_ps(a + o, _mm512_maskz_compress_ps(k, x)); _mm512_storeu_si512(b + o, _mm512_maskz_compress_epi32(k, y)); o += __builtin_popcount(k); }
  return o;
#elif SW_AVX2
  int o = 0; const __m256 v = _mm256_set1_ps(t);
  for (int i = 0; i < n; i += 8) { __m256 x = _mm256_loadu_ps(a + i); o += put8(x, _mm256_loadu_si256((const __m256i*)(b + i)), _mm256_movemask_ps(_mm256_cmp_ps(x, v, _CMP_LE_OQ)) & (n - i >= 8 ? 255u : (1u << (n - i)) - 1), a + o, b + o); }
  return o;
#else
  int m = 0; for (int i = 0; i < n; i++) { a[m] = a[i]; b[m] = b[i]; m += a[i] <= t; } return m;
#endif
}
// Project m <= 16 queries onto H rows of M at once.
#if defined(__AMX_INT8__) && defined(__linux__)
}
#include <sys/syscall.h>
#include <unistd.h>
namespace sw {
inline bool amx_ok() { static const bool ok = syscall(SYS_arch_prctl, 0x1023, 18) == 0; return ok; }
inline void project_amx(const uint8_t* const* q, const int8_t* M, int dp, int H, const int32_t* sum, float* const* o) {   // exactly 16 queries
  static thread_local std::vector<uint32_t> t; t.resize(dp / 4 * 16 + 16); uint32_t* z = (uint32_t*)((uintptr_t(t.data()) + 63) / 64 * 64);
  for (int j = 0; j < 16; j++) for (int i = 0; i < dp / 4; i++) memcpy(z + i * 16 + j, q[j] + i * 4, 4);
  alignas(64) struct { uint8_t pal, row, pad[14]; uint16_t cols[16]; uint8_t rows[16]; } c = {}; c.pal = 1; for (int i = 0; i < 4; i++) c.cols[i] = 64, c.rows[i] = 16; _tile_loadconfig(&c);
  alignas(64) int32_t r[2][256];
  for (int h = 0; h < H; h += 32) { _tile_zero(0); _tile_zero(1);
    for (int i = 0; i < dp; i += 64) { _tile_loadd(3, z + i / 4 * 16, 64); _tile_loadd(2, M + size_t(h) * dp + i, dp); _tile_dpbsud(0, 2, 3); _tile_loadd(2, M + size_t(h + 16) * dp + i, dp); _tile_dpbsud(1, 2, 3); }
    _tile_stored(0, r[0], 64); _tile_stored(1, r[1], 64);
    for (int j = 0; j < 16; j++) for (int i = 0; i < 32; i++) o[j][h + i] = float(r[i / 16][i % 16 * 16 + j] - 128 * sum[h + i]); }
  _tile_release();
}
#else
inline bool amx_ok() { return false; }
inline void project_amx(const uint8_t* const*, const int8_t*, int, int, const int32_t*, float* const*) {}
#endif
inline void project_many(const uint8_t* const* q, int m, const int8_t* M, int dp, int H, const int32_t* sum, float* const* o) {
  if (m == 16 && amx_ok() && H % 32 == 0) return project_amx(q, M, dp, H, sum, o);
#if SW_SPLIT
  if (H % 4 == 0) return project4(q, m, M, dp, H, sum, o);
#endif
  for (int r = 0; r < H; r++) for (int j = 0; j < m; j++) o[j][r] = float(dot(q[j], M + size_t(r) * dp, dp, sum[r]));
}
// One 16-entry table per 4-bit group: the contribution of every possible pattern, in 8 bits.
inline void make_lut(const float* h, int H, int bits, uint8_t* o, float& inv, float& lo) {
  alignas(64) static const float S1[4][16] = {{-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1,-1,1},{-1,-1,1,1,-1,-1,1,1,-1,-1,1,1,-1,-1,1,1},{-1,-1,-1,-1,1,1,1,1,-1,-1,-1,-1,1,1,1,1},{-1,-1,-1,-1,-1,-1,-1,-1,1,1,1,1,1,1,1,1}};
  alignas(64) static const float S2[2][16] = {{-.45f,.45f,-1.5f,1.5f,-.45f,.45f,-1.5f,1.5f,-.45f,.45f,-1.5f,1.5f,-.45f,.45f,-1.5f,1.5f},{-.45f,-.45f,-.45f,-.45f,.45f,.45f,.45f,.45f,-1.5f,-1.5f,-1.5f,-1.5f,1.5f,1.5f,1.5f,1.5f}};
#if SW_AVX512
  if (bits == 1) { const int G = H / 4; __m512 mx = _mm512_setzero_ps(), sm = mx;
    for (int i = 0; i < H; i += 16) { __m512 z = _mm512_abs_ps(_mm512_loadu_ps(h + i)); z = _mm512_add_ps(z, _mm512_permute_ps(z, 0xB1)); z = _mm512_add_ps(z, _mm512_permute_ps(z, 0x4E)); mx = _mm512_max_ps(mx, z); sm = _mm512_add_ps(sm, z); }
    float m = std::max(1e-20f, _mm512_reduce_max_ps(mx)), t = std::max(1e-20f, _mm512_reduce_add_ps(sm) / 4), sc = std::min(255 / (2 * m), 65000 / (2 * t)); inv = 1 / sc; lo = -t;
    const __m512 vs = _mm512_set1_ps(sc), hf = _mm512_set1_ps(.5f), a = _mm512_load_ps(S1[0]), b = _mm512_load_ps(S1[1]), c = _mm512_load_ps(S1[2]), e = _mm512_load_ps(S1[3]);
    for (int g = 0; g < G; g++) { __m512 v = _mm512_mul_ps(_mm512_broadcast_f32x4(_mm_loadu_ps(h + g * 4)), vs), y = _mm512_abs_ps(v); y = _mm512_add_ps(y, _mm512_permute_ps(y, 0xB1)); y = _mm512_add_ps(y, _mm512_permute_ps(y, 0x4E));
      y = _mm512_add_ps(y, hf); y = _mm512_fmadd_ps(_mm512_permute_ps(v, 0), a, y); y = _mm512_fmadd_ps(_mm512_permute_ps(v, 0x55), b, y); y = _mm512_fmadd_ps(_mm512_permute_ps(v, 0xAA), c, y); y = _mm512_fmadd_ps(_mm512_permute_ps(v, 0xFF), e, y);
      _mm_storeu_si128((__m128i*)(o + g * 16), _mm512_cvtusepi32_epi8(_mm512_cvttps_epi32(y))); }
    return; }
#endif
  int nd = 4 / bits, G = H / nd; float mx = 1e-20f, sm = 1e-20f, top = bits == 2 ? 1.5f : 1.f;
  for (int g = 0; g < G; g++) { float m = 0; for (int j = 0; j < nd; j++) m += std::fabs(h[g * nd + j]); mx = m > mx ? m : mx; sm += m; }
  mx *= top; sm *= top; float sc = std::min(255 / (2 * mx), 65000 / (2 * sm)); inv = 1 / sc; lo = -sm;
  for (int g = 0; g < G; g++) { const float* v = h + g * nd; float m = 0; for (int j = 0; j < nd; j++) m += std::fabs(v[j]); m = m * top * sc + .5f; float a = v[0] * sc, b = v[1] * sc;
    if (bits == 1) { float c = v[2] * sc, e = v[3] * sc; for (int j = 0; j < 16; j++) o[g * 16 + j] = uint8_t(int(m + a * S1[0][j] + b * S1[1][j] + c * S1[2][j] + e * S1[3][j])); }
    else for (int j = 0; j < 16; j++) o[g * 16 + j] = uint8_t(int(m + a * S2[0][j] + b * S2[1][j])); }
}
}  // namespace sw
