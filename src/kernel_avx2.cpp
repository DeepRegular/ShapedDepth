// SPDX-License-Identifier: GPL-2.0-or-later
// AVX2 versions of kernel.cpp. The output is bit for bit that of the plain code:
// the same operations in the same order, so this file must be built without FMA
// and without fast-math. No standard templates here: the linker could pick their
// AVX2 copies for the rest of the plugin.
#include "kernel.h"
#include <immintrin.h>
#include <cstring>

namespace {
inline int imin(int a, int b) { return a < b ? a : b; }
inline int imax(int a, int b) { return a > b ? a : b; }

struct Coef { float a, b, c, d, e; };
const Coef kCoef[3] = {
  {-0.0317f, -0.1267f, -0.1900f, 0.2406f, 0.7345f},
  {-0.0249f, -0.0996f, -0.1494f, 0.2248f, 0.6487f},
  {-0.0397f, -0.1586f, -0.2379f, 0.2592f, 0.8356f},
};

inline void transpose8(__m256 r[8]) {
  __m256 a0 = _mm256_unpacklo_ps(r[0], r[1]), a1 = _mm256_unpackhi_ps(r[0], r[1]);
  __m256 a2 = _mm256_unpacklo_ps(r[2], r[3]), a3 = _mm256_unpackhi_ps(r[2], r[3]);
  __m256 a4 = _mm256_unpacklo_ps(r[4], r[5]), a5 = _mm256_unpackhi_ps(r[4], r[5]);
  __m256 a6 = _mm256_unpacklo_ps(r[6], r[7]), a7 = _mm256_unpackhi_ps(r[6], r[7]);
  __m256 b0 = _mm256_shuffle_ps(a0, a2, 0x44), b1 = _mm256_shuffle_ps(a0, a2, 0xEE);
  __m256 b2 = _mm256_shuffle_ps(a1, a3, 0x44), b3 = _mm256_shuffle_ps(a1, a3, 0xEE);
  __m256 b4 = _mm256_shuffle_ps(a4, a6, 0x44), b5 = _mm256_shuffle_ps(a4, a6, 0xEE);
  __m256 b6 = _mm256_shuffle_ps(a5, a7, 0x44), b7 = _mm256_shuffle_ps(a5, a7, 0xEE);
  r[0] = _mm256_permute2f128_ps(b0, b4, 0x20); r[1] = _mm256_permute2f128_ps(b1, b5, 0x20);
  r[2] = _mm256_permute2f128_ps(b2, b6, 0x20); r[3] = _mm256_permute2f128_ps(b3, b7, 0x20);
  r[4] = _mm256_permute2f128_ps(b0, b4, 0x31); r[5] = _mm256_permute2f128_ps(b1, b5, 0x31);
  r[6] = _mm256_permute2f128_ps(b2, b6, 0x31); r[7] = _mm256_permute2f128_ps(b3, b7, 0x31);
}

// ------------------------------------------------------------------ shaping
// A pixel needs the errors of the row above up to x+2, so eight rows can run at
// once when each trails the one above by three pixels or more. Four leaves the
// errors a step to travel, which shortens the chain of waiting operations. At
// time t lane j is at column t - 4j of row y0 + j.
const int LAG = 4, SKEW = 7 * LAG, PAD = 48;

// What later rows need of one step: errors and corrected inputs, moved one row (A)
// and two rows (B) down.
struct Past { __m256 ea, fa, eb, fb; };
const int BACK = 10, CHUNK = 64;   // steps looked back; steps between moves of the history

struct Loop {
  __m256 a, b, c, d, e, amp, peak;
  __m256i seed, ymul;
  int w;
  float *e1, *e2, *f1, *f2;   // rows y0-1 and y0-2
  __m256 q1, q2, p1, p2;      // errors and corrected inputs one and two pixels back
  Past hist[BACK + CHUNK];    // hist[BACK] is step `base`
  int base;

  static __m256 down(__m256 v, const float* above) {
    const __m256i idx = _mm256_setr_epi32(7, 0, 1, 2, 3, 4, 5, 6);
    return _mm256_blend_ps(_mm256_permutevar8x32_ps(v, idx), _mm256_castps128_ps256(_mm_load_ss(above)), 1);
  }
  void begin(const float* const* s) {
    const __m256 z = _mm256_setzero_ps();
    q1 = q2 = z;
    p1 = p2 = _mm256_setr_ps(s[0][0], s[1][0], s[2][0], s[3][0], s[4][0], s[5][0], s[6][0], s[7][0]);
    for (int t = -BACK; t < 0; t++) {
      Past& n = hist[BACK + t];
      n.ea = down(z, e1 + t + LAG); n.fa = down(z, f1 + t + LAG);
      n.eb = down(n.ea, e2 + t + 2 * LAG); n.fb = down(n.fa, f2 + t + 2 * LAG);
    }
    base = 0;
  }
  template <bool EDGE> void run(int t0, int t1, const float* S, int32_t* O) {
    while (t0 < t1) {
      if (t0 - base == CHUNK) { memcpy(hist, hist + CHUNK, sizeof(Past) * BACK); base = t0; }
      const int n = imin(t1 - t0, CHUNK - (t0 - base));
      steps<EDGE>(t0, n, S, O);
      t0 += n;
    }
  }

  template <bool EDGE> void steps(int t0, int count, const float* S, int32_t* O) {
    const __m256 one = _mm256_set1_ps(1.0f), mone = _mm256_set1_ps(-1.0f), zero = _mm256_setzero_ps();
    const __m256i lag = _mm256_setr_epi32(0, LAG, 2 * LAG, 3 * LAG, 4 * LAG, 5 * LAG, 6 * LAG, 7 * LAG);
    const __m256 ka = a, kb = b, kc = c, kd = d, ke = e, top = peak;
    __m256 lq1 = q1, lq2 = q2, lp1 = p1, lp2 = p2;
    float *const r1e = e1, *const r2e = e2, *const r1f = f1, *const r2f = f2;
    Past* h = hist + BACK + (t0 - base);
    for (int t = t0; t < t0 + count; t++, h++) {
      const __m256 in = _mm256_loadu_ps(S + size_t(t) * 8);
      // The row above from x-2 to x+2 is 6..2 steps back, the one before it 10..6.
      __m256 above = _mm256_add_ps(_mm256_mul_ps(ka, _mm256_add_ps(h[-10].eb, h[-6].eb)), _mm256_mul_ps(kb, _mm256_add_ps(h[-9].eb, h[-7].eb)));
      above = _mm256_add_ps(above, _mm256_mul_ps(kc, h[-8].eb));
      above = _mm256_add_ps(above, _mm256_mul_ps(kb, _mm256_add_ps(h[-6].ea, h[-2].ea)));
      above = _mm256_add_ps(above, _mm256_mul_ps(kd, _mm256_add_ps(h[-5].ea, h[-3].ea)));
      above = _mm256_add_ps(above, _mm256_mul_ps(ke, h[-4].ea));

      auto eq = [&](__m256 v) { return _mm256_cmp_ps(in, v, _CMP_EQ_OQ); };
      const __m256i X = _mm256_sub_epi32(_mm256_set1_epi32(t), lag);
      __m256 f = in, still = zero;
      __m256 same = _mm256_and_ps(eq(lp1), eq(lp2));
      if (_mm256_movemask_ps(same)) {
        __m256 m2 = _mm256_and_ps(eq(h[-6].fa), eq(h[-10].fb)), m1 = _mm256_and_ps(eq(h[-5].fa), eq(h[-9].fb));
        __m256 r1 = _mm256_and_ps(eq(h[-3].fa), eq(h[-7].fb)), r2 = _mm256_and_ps(eq(h[-2].fa), eq(h[-6].fb));
        if (EDGE) {
          // Beyond the frame the rows above repeat their end pixel, which is compared anyway.
          auto lt = [&](int v) { return _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_set1_epi32(v), X)); };
          auto gt = [&](int v) { return _mm256_castsi256_ps(_mm256_cmpgt_epi32(X, _mm256_set1_epi32(v))); };
          m2 = _mm256_or_ps(m2, lt(2)); m1 = _mm256_or_ps(m1, lt(1));
          r2 = _mm256_or_ps(r2, gt(w - 3)); r1 = _mm256_or_ps(r1, gt(w - 2));
        }
        same = _mm256_and_ps(same, _mm256_and_ps(eq(h[-4].fa), eq(h[-8].fb)));
        same = _mm256_and_ps(same, _mm256_and_ps(_mm256_and_ps(m2, m1), _mm256_and_ps(r1, r2)));
        still = _mm256_and_ps(same, eq(_mm256_cvtepi32_ps(_mm256_cvttps_epi32(in))));
        const __m256 stir = _mm256_andnot_ps(still, same);
        if (_mm256_movemask_ps(stir)) {
          __m256i v = _mm256_xor_si256(_mm256_xor_si256(_mm256_mullo_epi32(X, _mm256_set1_epi32(int(0x9E3779B1u))), ymul), seed);
          v = _mm256_xor_si256(v, _mm256_srli_epi32(v, 15)); v = _mm256_mullo_epi32(v, _mm256_set1_epi32(0x2C1B3C6D));
          v = _mm256_xor_si256(v, _mm256_srli_epi32(v, 12)); v = _mm256_mullo_epi32(v, _mm256_set1_epi32(0x297A2D39));
          v = _mm256_xor_si256(v, _mm256_srli_epi32(v, 15));
          const __m256 nz = _mm256_mul_ps(_mm256_cvtepi32_ps(v), _mm256_set1_ps(1.0f / 2147483648.0f));
          f = _mm256_blendv_ps(in, _mm256_add_ps(in, _mm256_mul_ps(amp, nz)), stir);
        }
      }
      const __m256 u = _mm256_add_ps(_mm256_add_ps(_mm256_add_ps(f, above), _mm256_mul_ps(ke, lq1)), _mm256_mul_ps(kc, lq2));
      __m256 o = _mm256_round_ps(u, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      o = _mm256_min_ps(_mm256_max_ps(o, zero), top);
      __m256 q = _mm256_min_ps(_mm256_max_ps(_mm256_sub_ps(u, o), mone), one);
      q = _mm256_andnot_ps(still, q);
      const __m256 lev = _mm256_blendv_ps(o, _mm256_min_ps(in, top), still);
      if (EDGE) {
        const __m256 inside = _mm256_castsi256_ps(_mm256_and_si256(_mm256_cmpgt_epi32(X, _mm256_set1_epi32(-1)), _mm256_cmpgt_epi32(_mm256_set1_epi32(w), X)));
        q = _mm256_and_ps(q, inside); f = _mm256_blendv_ps(in, f, inside);
      }
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(O + size_t(t) * 8), _mm256_cvttps_epi32(lev));
      const __m256 ea = down(q, r1e + t + LAG), fa = down(f, r1f + t + LAG);
      h->ea = ea; h->fa = fa;
      h->eb = down(ea, r2e + t + 2 * LAG); h->fb = down(fa, r2f + t + 2 * LAG);
      lq2 = lq1; lq1 = q; lp2 = lp1; lp1 = f;
      // The last two rows feed the next eight; their columns were read long ago.
      const int c7 = t - SKEW, c6 = c7 + LAG;
      const __m128 qh = _mm256_extractf128_ps(q, 1), fh = _mm256_extractf128_ps(f, 1);
      if (!EDGE || (c7 >= 0 && c7 < w)) { _mm_store_ss(r1e + c7, _mm_shuffle_ps(qh, qh, 3)); _mm_store_ss(r1f + c7, _mm_shuffle_ps(fh, fh, 3)); }
      if (!EDGE || (c6 >= 0 && c6 < w)) { _mm_store_ss(r2e + c6, _mm_movehl_ps(qh, qh)); _mm_store_ss(r2f + c6, _mm_movehl_ps(fh, fh)); }
    }
    q1 = lq1; q2 = lq2; p1 = lp1; p2 = lp2;
  }
};

template <class T>
void shape(const float* src, int w, int h, uint8_t* dst, ptrdiff_t pitch, const ShapeParams& p, float* work) {
  const int peak = (1 << p.bits) - 1;
  if (p.filter == 0) {
    for (int y = 0; y < h; y++, src += w, dst += pitch) {
      T* d = reinterpret_cast<T*>(dst);
      for (int x = 0; x < w; x++) d[x] = T(imin(imax(int(src[x] + 0.5f), 0), peak));
    }
    return;
  }
  const Coef k = kCoef[p.filter - 1];
  const int T1 = w + SKEW, stride = w + 2 * PAD;
  Loop L;
  L.a = _mm256_set1_ps(k.a); L.b = _mm256_set1_ps(k.b); L.c = _mm256_set1_ps(k.c); L.d = _mm256_set1_ps(k.d); L.e = _mm256_set1_ps(k.e);
  L.amp = _mm256_set1_ps(p.noise); L.peak = _mm256_set1_ps(float(peak)); L.seed = _mm256_set1_epi32(int(p.seed)); L.w = w;
  memset(work, 0, size_t(stride) * 4 * sizeof(float));
  L.e1 = work + PAD; L.e2 = L.e1 + stride; L.f1 = L.e2 + stride; L.f2 = L.f1 + stride;
  memcpy(L.f1, src, w * sizeof(float)); memcpy(L.f2, src, w * sizeof(float));
  float* S = work + size_t(stride) * 4;
  int32_t* O = reinterpret_cast<int32_t*>(S + size_t(T1 + 8) * 8);

  for (int y0 = 0; y0 < h; y0 += 8) {
    const float* s[8]; T* d[8];
    const int rows = imin(8, h - y0);
    for (int j = 0; j < 8; j++) {
      const int y = imin(y0 + j, h - 1);
      s[j] = src + size_t(y) * w; d[j] = reinterpret_cast<T*>(dst + ptrdiff_t(y) * pitch);
    }
    L.ymul = _mm256_mullo_epi32(_mm256_add_epi32(_mm256_set1_epi32(y0), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7)), _mm256_set1_epi32(int(0x85EBCA77u)));
    for (int t = 0; t < T1; t += 8) {   // lean the rows
      if (t >= SKEW && t + 8 <= w) {
        __m256 r[8];
        for (int j = 0; j < 8; j++) r[j] = _mm256_loadu_ps(s[j] + t - LAG * j);
        transpose8(r);
        for (int j = 0; j < 8; j++) _mm256_storeu_ps(S + size_t(t + j) * 8, r[j]);
      } else {
        for (int i = t; i < t + 8; i++) for (int j = 0; j < 8; j++) S[size_t(i) * 8 + j] = s[j][imin(imax(i - LAG * j, 0), w - 1)];
      }
    }
    L.begin(s);
    const int m0 = imin(SKEW + 2, T1), m1 = imax(m0, w - 2);
    L.run<true>(0, m0, S, O);
    L.run<false>(m0, m1, S, O);
    L.run<true>(m1, T1, S, O);
    for (int t = 0; t < T1; t += 8) {   // and straighten them
      if (t >= SKEW && t + 8 <= w) {
        __m256 r[8];
        for (int j = 0; j < 8; j++) r[j] = _mm256_loadu_ps(reinterpret_cast<const float*>(O + size_t(t + j) * 8));
        transpose8(r);
        for (int j = 0; j < rows; j++) {
          const __m256i v = _mm256_castps_si256(r[j]);
          const __m128i v16 = _mm_packus_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
          T* to = d[j] + t - LAG * j;
          if (sizeof(T) == 1) _mm_storel_epi64(reinterpret_cast<__m128i*>(to), _mm_packus_epi16(v16, v16));
          else _mm_storeu_si128(reinterpret_cast<__m128i*>(to), v16);
        }
      } else {
        for (int i = t; i < imin(t + 8, T1); i++) for (int j = 0; j < rows; j++) {
          const int x = i - LAG * j;
          if (x >= 0 && x < w) d[j][x] = T(O[size_t(i) * 8 + j]);
        }
      }
    }
  }
}

// --------------------------------------------------------------- ShapedDeband
inline __m256d to_double(__m256i v) {   // 0 <= v < 2^52
  const __m256d m = _mm256_set1_pd(4503599627370496.0);
  return _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(v, _mm256_castpd_si256(m))), m);
}
inline __m256i running(__m256i v, __m256i& run) {
  v = _mm256_add_epi64(v, _mm256_slli_si256(v, 8));
  v = _mm256_add_epi64(v, _mm256_blend_epi32(_mm256_setzero_si256(), _mm256_permute4x64_epi64(v, 0x55), 0xF0));
  v = _mm256_add_epi64(v, run);
  run = _mm256_permute4x64_epi64(v, 0xFF);
  return v;
}

inline __m256i ldi(const void* p) { return _mm256_loadu_si256((const __m256i*)p); }

// Summed area table, built one row of fixed point values at a time. Only the last
// `keep` rows are held, so that the table stays in the cache. T is int64_t with 16
// fraction bits, or int32_t where the values have so few that window sums fit.
template <class T> struct Sat {
  int w, h, next;
  T** row;
  float scale; double unit;   // 2^fraction bits and its inverse
  void start(void* mem, size_t stride, int keep, void** table, int w_, int h_, int frac) {
    w = w_; h = h_; row = reinterpret_cast<T**>(table); next = 0;
    scale = float(1 << frac); unit = 1.0 / double(1 << frac);
    for (int y = 0, k = 0; y <= h; y++) { row[y] = static_cast<T*>(mem) + stride * k; if (++k == keep) k = 0; }
    memset(row[0], 0, stride * sizeof(T));
  }
  void add_row(const float* v, bool wide);

  // Mean over a window of radius r, cut down evenly on both sides at the frame edge.
  double mean(int x, int y, int r, const double* inv) const {
    const int rx = imin(r, imin(x, w - 1 - x)), ry = imin(r, imin(y, h - 1 - y));
    const T *t = row[y - ry], *b = row[y + ry + 1];   // unsigned: 32-bit totals wrap, their differences do not
    return double(T(uint64_t(b[x + rx + 1]) - uint64_t(b[x - rx]) - uint64_t(t[x + rx + 1]) + uint64_t(t[x - rx]))) * inv[2 * rx + 1] * inv[2 * ry + 1] * unit;
  }
  // For each radius the four corners as seen from column 0.
  struct Corner { const T *br, *bl, *tr, *tl; };
  void corners(int y, int from, int to, Corner* c) const {
    for (int r = from; r <= to; r++) {
      const int ry = imin(r, imin(y, h - 1 - y));
      const T *t = row[y - ry], *b = row[y + ry + 1];
      c[r] = {b + r + 1, b - r, t + r + 1, t - r};
    }
  }
  struct Sum8 { __m256i lo, hi; };   // int32: all in lo
  static Sum8 sum8(const Corner& c, int x);
  static void to_double8(Sum8 s, __m256d& lo, __m256d& hi);
  // Sums to means. 1/(2r+1) is computed on the spot: same value as in the table.
  __m256 weigh(Sum8 s, __m128i r, int y, int rmax) const {
    __m256d lo, hi;
    to_double8(s, lo, hi);
    const __m256d one = _mm256_set1_pd(1.0), u = _mm256_set1_pd(unit);
    auto inverse = [&](__m128i q, __m256d& a, __m256d& b) {
      const __m256i n = _mm256_cvtepu16_epi32(_mm_add_epi16(_mm_add_epi16(q, q), _mm_set1_epi16(1)));
      a = _mm256_div_pd(one, _mm256_cvtepi32_pd(_mm256_castsi256_si128(n))); b = _mm256_div_pd(one, _mm256_cvtepi32_pd(_mm256_extracti128_si256(n, 1)));
    };
    __m256d xl, xh, yl, yh;
    inverse(r, xl, xh); yl = xl; yh = xh;
    const int most = imin(y, h - 1 - y);
    if (most < rmax) inverse(_mm_min_epu16(r, _mm_set1_epi16(short(most))), yl, yh);
    lo = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(lo, xl), yl), u); hi = _mm256_mul_pd(_mm256_mul_pd(_mm256_mul_pd(hi, xh), yh), u);
    return _mm256_set_m128(_mm256_cvtpd_ps(hi), _mm256_cvtpd_ps(lo));
  }
  // Means for x..x+7 with radius r[i]; where r[i] is 0 the value is of no interest.
  template <int AT_LEAST> __m256 mean8(int x, int y, const uint16_t* r, int rmax, const double* inv, const Corner* c) const {
    if (x < rmax || x + 8 + rmax > w) {
      alignas(32) float o[8];
      for (int i = 0; i < 8; i++) o[i] = r[i] ? float(mean(x + i, y, r[i], inv)) : 0.0f;
      return _mm256_load_ps(o);
    }
    // Neighbouring radii are close, so few different ones occur: do each for all eight.
    const __m128i rv = _mm_loadu_si128((const __m128i*)r);
    unsigned left = ~unsigned(_mm_movemask_epi8(_mm_cmpeq_epi16(rv, _mm_set1_epi16(short(r[0]))))) & 0xFFFF;
    Sum8 s = sum8(c[r[0]], x);
    auto next = [&] {
      const int k = r[__builtin_ctz(left | 0x8000) >> 1];   // with none left this repeats the last one
      const __m128i is = _mm_cmpeq_epi16(rv, _mm_set1_epi16(short(k)));
      left &= ~unsigned(_mm_movemask_epi8(is));
      const Sum8 t = sum8(c[k], x);
      if (sizeof(T) == 4) s.lo = _mm256_blendv_epi8(s.lo, t.lo, _mm256_cvtepi16_epi32(is));
      else {
        s.lo = _mm256_blendv_epi8(s.lo, t.lo, _mm256_cvtepi16_epi64(is));
        s.hi = _mm256_blendv_epi8(s.hi, t.hi, _mm256_cvtepi16_epi64(_mm_unpackhi_epi64(is, is)));
      }
    };
    if (left) {   // a fixed number first: the exact count is hard to predict
      for (int i = 0; i < AT_LEAST; i++) next();
      while (left) next();
    }
    else {   // one radius: the table will do
      __m256d lo, hi;
      to_double8(s, lo, hi);
      const __m256d wx = _mm256_set1_pd(inv[2 * r[0] + 1]), wy = _mm256_set1_pd(inv[2 * imin(r[0], imin(y, h - 1 - y)) + 1] * unit);
      return _mm256_set_m128(_mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(hi, wx), wy)), _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_mul_pd(lo, wx), wy)));
    }
    return weigh(s, rv, y, rmax);
  }
};

template <> inline Sat<int64_t>::Sum8 Sat<int64_t>::sum8(const Corner& c, int x) {
  auto four = [&](int at) { return _mm256_sub_epi64(_mm256_sub_epi64(ldi(c.br + at), ldi(c.bl + at)), _mm256_sub_epi64(ldi(c.tr + at), ldi(c.tl + at))); };
  return {four(x), four(x + 4)};
}
template <> inline Sat<int32_t>::Sum8 Sat<int32_t>::sum8(const Corner& c, int x) {
  return {_mm256_sub_epi32(_mm256_sub_epi32(ldi(c.br + x), ldi(c.bl + x)), _mm256_sub_epi32(ldi(c.tr + x), ldi(c.tl + x))), _mm256_setzero_si256()};
}
template <> inline void Sat<int64_t>::to_double8(Sum8 s, __m256d& lo, __m256d& hi) { lo = to_double(s.lo); hi = to_double(s.hi); }
template <> inline void Sat<int32_t>::to_double8(Sum8 s, __m256d& lo, __m256d& hi) {
  lo = _mm256_cvtepi32_pd(_mm256_castsi256_si128(s.lo)); hi = _mm256_cvtepi32_pd(_mm256_extracti128_si256(s.lo, 1));
}

template <> void Sat<int64_t>::add_row(const float* v, bool wide) {
  const int64_t* up = row[next]; int64_t* to = row[++next];
  to[0] = 0;
  __m256i run = _mm256_setzero_si256();
  const __m256 k = _mm256_set1_ps(65536.0f), half = _mm256_set1_ps(0.5f);
  int64_t r = 0; int x = 0;
  if (!wide) {
    for (; x + 8 <= w; x += 8) {
      const __m256i i = _mm256_cvttps_epi32(_mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(v + x), k), half));
      const __m256i a = running(_mm256_cvtepu32_epi64(_mm256_castsi256_si128(i)), run);
      const __m256i b = running(_mm256_cvtepu32_epi64(_mm256_extracti128_si256(i, 1)), run);
      _mm256_storeu_si256((__m256i*)(to + x + 1), _mm256_add_epi64(a, ldi(up + x + 1)));
      _mm256_storeu_si256((__m256i*)(to + x + 5), _mm256_add_epi64(b, ldi(up + x + 5)));
    }
    r = _mm_cvtsi128_si64(_mm256_castsi256_si128(run));
  }
  for (; x < w; x++) { r += int64_t(v[x] * 65536.0f + 0.5f); to[x + 1] = up[x + 1] + r; }
}
template <> void Sat<int32_t>::add_row(const float* v, bool) {   // the totals may wrap, window sums do not
  const uint32_t* up = reinterpret_cast<const uint32_t*>(row[next]); uint32_t* to = reinterpret_cast<uint32_t*>(row[++next]);
  to[0] = 0;
  __m256i run = _mm256_setzero_si256();
  const __m256 k = _mm256_set1_ps(scale);
  int x = 0;
  for (; x + 8 <= w; x += 8) {
    __m256i i = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(v + x), k));
    i = _mm256_add_epi32(i, _mm256_slli_si256(i, 4));
    i = _mm256_add_epi32(i, _mm256_slli_si256(i, 8));
    const __m256i low = _mm256_permutevar8x32_epi32(i, _mm256_set1_epi32(3));
    i = _mm256_add_epi32(i, _mm256_blend_epi32(_mm256_setzero_si256(), low, 0xF0));
    i = _mm256_add_epi32(i, run);
    run = _mm256_permutevar8x32_epi32(i, _mm256_set1_epi32(7));
    _mm256_storeu_si256((__m256i*)(to + x + 1), _mm256_add_epi32(i, ldi(up + x + 1)));
  }
  uint32_t r = uint32_t(_mm_cvtsi128_si32(_mm256_castsi256_si128(run)));
  for (; x < w; x++) { r += uint32_t(int(v[x] * scale)); to[x + 1] = up[x + 1] + r; }
}

const uint16_t FAR_ = 60000;

inline __m256i ld16(const uint16_t* p) { return _mm256_loadu_si256((const __m256i*)p); }
inline void st16(uint16_t* p, __m256i v) { _mm256_storeu_si256((__m256i*)p, v); }

// Chebyshev distance to the nearest non-zero pixel, capped. d has 16 spare elements
// on either side of each row.
void distance(const uint8_t* m, size_t ms, int w, int h, int cap, uint16_t* d, size_t ds) {
  const __m256i one = _mm256_set1_epi16(1), far = _mm256_set1_epi16(short(FAR_)), vcap = _mm256_set1_epi16(short(cap));
  const __m256i two = _mm256_set1_epi16(2), four = _mm256_set1_epi16(4), eight = _mm256_set1_epi16(8);
  const __m256i up = _mm256_setr_epi16(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16);
  const __m256i dn = _mm256_setr_epi16(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
  auto fence = [&](uint16_t* r) { st16(r - 16, far); st16(r + w, far); };
  for (int y = 0; y < h; y++) {
    uint16_t* r = d + ds * y; const uint16_t* a = r - ds; const uint8_t* mm = m + ms * y;
    __m256i carry = far;
    for (int x = 0; x < w; x += 16) {
      const __m256i on = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(mm + x)));
      __m256i v = _mm256_and_si256(_mm256_cmpeq_epi16(on, _mm256_setzero_si256()), vcap);
      if (y) {
        const __m256i n = _mm256_min_epu16(ld16(a + x), _mm256_min_epu16(ld16(a + x - 1), ld16(a + x + 1)));
        v = _mm256_min_epu16(v, _mm256_add_epi16(n, one));
      }
      auto pull = [&](__m256i s, __m256i k) { v = _mm256_min_epu16(v, _mm256_add_epi16(s, k)); };
      pull(_mm256_alignr_epi8(v, _mm256_permute2x128_si256(far, v, 0x20), 14), one);
      pull(_mm256_alignr_epi8(v, _mm256_permute2x128_si256(far, v, 0x20), 12), two);
      pull(_mm256_alignr_epi8(v, _mm256_permute2x128_si256(far, v, 0x20), 8), four);
      pull(_mm256_permute2x128_si256(far, v, 0x20), eight);
      pull(carry, up);
      st16(r + x, v);
      carry = _mm256_broadcastw_epi16(_mm_srli_si128(_mm256_extracti128_si256(v, 1), 14));
    }
    fence(r);
  }
  for (int y = h - 1; y >= 0; y--) {
    uint16_t* r = d + ds * y; const uint16_t* b = r + ds;
    __m256i carry = far;
    for (int x = (w - 1) & ~15; x >= 0; x -= 16) {
      __m256i v = ld16(r + x);
      if (y + 1 < h) {
        const __m256i n = _mm256_min_epu16(ld16(b + x), _mm256_min_epu16(ld16(b + x - 1), ld16(b + x + 1)));
        v = _mm256_min_epu16(v, _mm256_add_epi16(n, one));
      }
      auto pull = [&](__m256i s, __m256i k) { v = _mm256_min_epu16(v, _mm256_add_epi16(s, k)); };
      pull(_mm256_alignr_epi8(_mm256_permute2x128_si256(v, far, 0x21), v, 2), one);
      pull(_mm256_alignr_epi8(_mm256_permute2x128_si256(v, far, 0x21), v, 4), two);
      pull(_mm256_alignr_epi8(_mm256_permute2x128_si256(v, far, 0x21), v, 8), four);
      pull(_mm256_permute2x128_si256(v, far, 0x21), eight);
      pull(carry, dn);
      st16(r + x, v);
      carry = _mm256_broadcastw_epi16(_mm256_castsi256_si128(v));
    }
    fence(r);
  }
}

// The same with eight bits, for caps up to 250; 32 spare elements on either side.
void distance(const uint8_t* m, size_t ms, int w, int h, int cap, uint8_t* d, size_t ds) {
  const __m256i one = _mm256_set1_epi8(1), far = _mm256_set1_epi8(-1), vcap = _mm256_set1_epi8(char(cap));
  const __m256i two = _mm256_set1_epi8(2), four = _mm256_set1_epi8(4), eight = _mm256_set1_epi8(8), sixteen = _mm256_set1_epi8(16);
  const __m256i up = _mm256_setr_epi8(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32);
  const __m256i dn = _mm256_setr_epi8(32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
  auto st = [](uint8_t* p, __m256i v) { _mm256_storeu_si256((__m256i*)p, v); };
  auto fence = [&](uint8_t* r) { st(r - 32, far); st(r + w, far); };
  __m256i v;
  auto pull = [&](__m256i s, __m256i k) { v = _mm256_min_epu8(v, _mm256_adds_epu8(s, k)); };
  auto near = [&](const uint8_t* a) { pull(_mm256_min_epu8(ldi(a), _mm256_min_epu8(ldi(a - 1), ldi(a + 1))), one); };
  for (int y = 0; y < h; y++) {
    uint8_t* r = d + ds * y; const uint8_t* mm = m + ms * y;
    __m256i carry = far;
    for (int x = 0; x < w; x += 32) {
      v = _mm256_and_si256(_mm256_cmpeq_epi8(ldi(mm + x), _mm256_setzero_si256()), vcap);
      if (y) near(r - ds + x);
      pull(_mm256_alignr_epi8(v, _mm256_permute2x128_si256(far, v, 0x20), 15), one);
      pull(_mm256_alignr_epi8(v, _mm256_permute2x128_si256(far, v, 0x20), 14), two);
      pull(_mm256_alignr_epi8(v, _mm256_permute2x128_si256(far, v, 0x20), 12), four);
      pull(_mm256_alignr_epi8(v, _mm256_permute2x128_si256(far, v, 0x20), 8), eight);
      pull(_mm256_permute2x128_si256(far, v, 0x20), sixteen);
      pull(carry, up);
      st(r + x, v);
      carry = _mm256_broadcastb_epi8(_mm_srli_si128(_mm256_extracti128_si256(v, 1), 15));
    }
    fence(r);
  }
  for (int y = h - 1; y >= 0; y--) {
    uint8_t* r = d + ds * y;
    __m256i carry = far;
    for (int x = (w - 1) & ~31; x >= 0; x -= 32) {
      v = ldi(r + x);
      if (y + 1 < h) near(r + ds + x);
      pull(_mm256_alignr_epi8(_mm256_permute2x128_si256(v, far, 0x21), v, 1), one);
      pull(_mm256_alignr_epi8(_mm256_permute2x128_si256(v, far, 0x21), v, 2), two);
      pull(_mm256_alignr_epi8(_mm256_permute2x128_si256(v, far, 0x21), v, 4), four);
      pull(_mm256_alignr_epi8(_mm256_permute2x128_si256(v, far, 0x21), v, 8), eight);
      pull(_mm256_permute2x128_si256(v, far, 0x21), sixteen);
      pull(carry, dn);
      st(r + x, v);
      carry = _mm256_broadcastb_epi8(_mm256_castsi256_si128(v));
    }
    fence(r);
  }
}

inline __m256 ramp_down(__m256 v, __m256 one, __m256 zero) {
  const __m256 full = _mm256_cmp_ps(v, one, _CMP_LE_OQ);
  if (_mm256_movemask_ps(full) == 0xFF) return _mm256_set1_ps(1.0f);
  __m256 r = _mm256_div_ps(_mm256_sub_ps(zero, v), _mm256_sub_ps(zero, one));
  r = _mm256_andnot_ps(_mm256_cmp_ps(v, zero, _CMP_GE_OQ), r);
  return _mm256_blendv_ps(r, _mm256_set1_ps(1.0f), full);
}

// Layout of the work area. Rows are padded so that whole vectors can run over the end.
struct Layout {
  // A window of radius r around row y reads table rows y-r and y+r+1.
  static int keep1(int R) { return 2 * imax(R, 2) + 2; }
  static int keep2(int R) { return 2 * ((R + 1) / 2) + 2; }
  size_t rs, sat, total;
  size_t o_orig, o_once, o_tab, o_lev, o_dp, o_ds, o_step, o_pict, o_row;
  Layout(int w, int h, int R) {
    rs = (size_t(w) + 15) / 16 * 16 + 64;
    sat = size_t(w) + 16;
    size_t at = 0; auto take = [&](size_t b) { size_t r = at; at += (b + 63) & ~size_t(63); return r; };
    o_orig = take(sat * keep1(R) * 8); o_once = take(sat * keep2(R) * 8); o_tab = take(size_t(h + 1) * 2 * sizeof(int64_t*));
    o_lev = take(rs * h * 2); o_dp = take(rs * h * 2); o_ds = take(rs * h * 2);
    o_step = take(rs * (h + 1)); o_pict = take(rs * (h + 1)); o_row = take(rs * 32);
    total = at;
  }
};

template <class T>
void extend(float* img, int w, int h, const ExtendParams& p, bool wide, int value_bits, int frac, float* mask, void* work) {
  if (mask) memset(mask, 0, size_t(w) * h * sizeof(float));
  if (w < 8 || h < 8) return;
  const Layout L(w, h, p.radius);
  uint8_t* base = static_cast<uint8_t*>(work);
  const size_t rs = L.rs; const int R = p.radius;
  Sat<T> orig; Sat<int64_t> once;
  void** table = reinterpret_cast<void**>(base + L.o_tab);
  auto restart = [&] { orig.start(base + L.o_orig, L.sat, Layout::keep1(R), table, w, h, frac); };
  uint16_t *lev = reinterpret_cast<uint16_t*>(base + L.o_lev) + 16, *dp = reinterpret_cast<uint16_t*>(base + L.o_dp) + 16, *ds = reinterpret_cast<uint16_t*>(base + L.o_ds) + 16;
  uint8_t *step = base + L.o_step + 16, *pict = base + L.o_pict + 16;
  uint8_t* row = base + L.o_row;
  double inv[2 * 256 + 2];
  for (int i = 1; i < 2 * imax(R, 2) + 2; i++) inv[i] = 1.0 / double(i);

  // 1. 5x5 mean, rounded to levels.
  const __m256d half = _mm256_set1_pd(0.5);
  const double orig_unit = 1.0 / double(1 << frac);
  // With few enough bits the 25 values add up in 16 bits. floor((s + round) / 2^frac / 25)
  // equals the double arithmetic for every possible sum (checked exhaustively).
  const bool tiny = sizeof(T) == 4 && value_bits <= 10 && value_bits + frac <= 10;
  if (tiny) {
    uint16_t* five = reinterpret_cast<uint16_t*>(row);       // the last five rows as integers
    uint16_t* sum = reinterpret_cast<uint16_t*>(row + rs * 12) + 16;
    const __m256 k = _mm256_set1_ps(float(1 << frac));
    const __m256i add = _mm256_set1_epi16(short(frac ? 25 << (frac - 1) : 12));
    const __m128i shift = _mm_cvtsi32_si128(frac);
    auto line = [&](int y) { return five + rs * (y % 5) + 16; };
    int have = 0;
    for (int y = 0; y < h; y++) {
      for (; have < imin(y + 3, h); have++) {
        const float* s = img + size_t(have) * w; uint16_t* q = line(have);
        int x = 0;
        for (; x + 8 <= w; x += 8) {
          const __m256i i = _mm256_cvtps_epi32(_mm256_mul_ps(_mm256_loadu_ps(s + x), k));
          _mm_storeu_si128((__m128i*)(q + x), _mm_packus_epi32(_mm256_castsi256_si128(i), _mm256_extracti128_si256(i, 1)));
        }
        for (; x < w; x++) q[x] = uint16_t(int(s[x] * float(1 << frac)));
      }
      uint16_t* l = lev + rs * y;
      auto slow = [&](int x) {
        const int rx = imin(2, imin(x, w - 1 - x)), ry = imin(2, imin(y, h - 1 - y));
        int t = 0;
        for (int j = y - ry; j <= y + ry; j++) for (int i = x - rx; i <= x + rx; i++) t += line(j)[i];
        l[x] = uint16_t(int(double(t) * inv[2 * rx + 1] * inv[2 * ry + 1] * orig_unit + 0.5));
      };
      if (y < 2 || y >= h - 2) { for (int x = 0; x < w; x++) slow(x); }
      else {
        const uint16_t *a = line(y - 2), *b = line(y - 1), *c = line(y), *d = line(y + 1), *e = line(y + 2);
        for (int x = 0; x < w; x += 16)
          st16(sum + x, _mm256_add_epi16(_mm256_add_epi16(_mm256_add_epi16(ld16(a + x), ld16(b + x)), _mm256_add_epi16(ld16(c + x), ld16(d + x))), ld16(e + x)));
        for (int x = 0; x < w; x += 16) {
          __m256i v = _mm256_add_epi16(_mm256_add_epi16(ld16(sum + x - 2), ld16(sum + x - 1)), _mm256_add_epi16(ld16(sum + x + 1), ld16(sum + x + 2)));
          v = _mm256_srl_epi16(_mm256_add_epi16(_mm256_add_epi16(v, ld16(sum + x)), add), shift);
          st16(l + x, _mm256_srli_epi16(_mm256_mulhi_epu16(v, _mm256_set1_epi16(5243)), 1));
        }
        slow(0); slow(1); slow(w - 2); slow(w - 1);
      }
      l[-1] = l[0]; for (int i = 0; i < 17; i++) l[w + i] = l[w - 1];
    }
  } else {
  restart();
  for (int y = 0; y < h; y++) {
    while (orig.next < imin(y + 3, h)) orig.add_row(img + size_t(orig.next) * w, wide);
    uint16_t* l = lev + rs * y;
    int x = 0;
    for (; x < 2; x++) l[x] = uint16_t(int(orig.mean(x, y, 2, inv) + 0.5));
    typename Sat<T>::Corner c5[3];
    orig.corners(y, 2, 2, c5);
    const __m256d fx = _mm256_set1_pd(inv[5]), fy = _mm256_set1_pd(inv[2 * imin(2, imin(y, h - 1 - y)) + 1] * orig.unit);   // unit is a power of two: exact
    for (; x + 8 <= w - 2; x += 8) {
      __m256d lo, hi;
      Sat<T>::to_double8(Sat<T>::sum8(c5[2], x), lo, hi);
      lo = _mm256_mul_pd(_mm256_mul_pd(lo, fx), fy); hi = _mm256_mul_pd(_mm256_mul_pd(hi, fx), fy);
      _mm_storeu_si128((__m128i*)(l + x), _mm_packus_epi32(_mm256_cvttpd_epi32(_mm256_add_pd(lo, half)), _mm256_cvttpd_epi32(_mm256_add_pd(hi, half))));
    }
    for (; x < w; x++) l[x] = uint16_t(int(orig.mean(x, y, 2, inv) + 0.5));
    l[-1] = l[0]; for (int i = 0; i < 17; i++) l[w + i] = l[w - 1];
  }
  }

  // 2. Steps and picture. A pair of pixels is judged with the pixel on either side of it.
  uint8_t* fromup = row;
  memset(fromup, 0, rs);
  const __m256i one16 = _mm256_set1_epi16(1), z = _mm256_setzero_si256();
  auto pair = [&](__m256i lo, __m256i a, __m256i b, __m256i hi, __m256i& stp) {
    auto dist = [](__m256i p, __m256i q) { return _mm256_or_si256(_mm256_subs_epu16(p, q), _mm256_subs_epu16(q, p)); };
    const __m256i d = dist(a, b), flat = _mm256_cmpeq_epi16(d, z);
    const __m256i mild = _mm256_and_si256(_mm256_cmpeq_epi16(_mm256_subs_epu16(d, one16), z), _mm256_cmpeq_epi16(_mm256_subs_epu16(dist(hi, lo), one16), z));
    stp = _mm256_andnot_si256(flat, mild);
    return _mm256_andnot_si256(_mm256_or_si256(flat, mild), _mm256_set1_epi16(-1));
  };
  for (int y = 0; y < h; y++) {
    const uint16_t *l = lev + rs * y, *a = y ? l - rs : l, *b = y + 1 < h ? l + rs : l, *c = y + 2 < h ? b + rs : b;
    uint8_t *s = step + rs * y, *q = pict + rs * y;
    __m128i held = _mm_setzero_si128();
    for (int x = 0; x < w; x += 16) {
      __m256i sh, sv;
      const __m256i ph = pair(ld16(l + x - 1), ld16(l + x), ld16(l + x + 1), ld16(l + x + 2), sh);
      const __m256i pv = pair(ld16(a + x), ld16(l + x), ld16(b + x), ld16(c + x), sv);
      auto pack = [&](__m256i v) { v = _mm256_and_si256(v, one16); return _mm_packus_epi16(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1)); };
      _mm_storeu_si128((__m128i*)(s + x), pack(_mm256_or_si256(sh, sv)));
      const __m128i bh = pack(ph), bv = pack(pv);
      // The horizontal pair marks both its pixels, the vertical one this row and the next.
      const __m128i right = _mm_alignr_epi8(bh, held, 15);
      held = bh;
      __m128i v = _mm_or_si128(_mm_or_si128(bh, bv), right);
      v = _mm_or_si128(v, _mm_loadu_si128((const __m128i*)(fromup + x)));
      _mm_storeu_si128((__m128i*)(fromup + x), bv);
      _mm_storeu_si128((__m128i*)(q + x), v);
    }
    memset(s + w, 0, 24); memset(s - 16, 0, 16);
  }

  // 3. Distances give the radii.
  const bool narrow = 2 * R + 2 <= 250;
  uint8_t *dp8 = base + L.o_dp + 32, *ds8 = base + L.o_ds + 32;
  if (narrow) { distance(pict, rs, w, h, R + 1, dp8, rs); distance(step, rs, w, h, 2 * R + 2, ds8, rs); }
  else { distance(pict, rs, w, h, R + 1, dp, rs); distance(step, rs, w, h, 2 * R + 2, ds, rs); }
  const __m256i vr = _mm256_set1_epi16(short(R));
  auto radii = [&](int y, uint16_t* to) {
    for (int x = 0; x < w; x += 16) {
      const __m256i v = narrow ? _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(dp8 + rs * y + x))) : ld16(dp + rs * y + x);
      st16(to + x, _mm256_min_epu16(_mm256_subs_epu16(v, one16), vr));
    }
  };
  uint16_t *radius1 = reinterpret_cast<uint16_t*>(row + rs * 24), *radius2 = reinterpret_cast<uint16_t*>(row + rs * 26);
  // The first pass of the variable mean runs ahead of the gain by what the second reads.
  float* low = reinterpret_cast<float*>(row + rs * 28);
  restart();
  once.start(base + L.o_once, L.sat, Layout::keep2(R), table + h + 1, w, h, 16);
  typename Sat<T>::Corner corner1[256 + 1];
  Sat<int64_t>::Corner corner2[128 + 1];
  auto first_pass = [&](int y) {
    while (orig.next < imin(y + R + 1, h)) orig.add_row(img + size_t(orig.next) * w, wide);
    orig.corners(y, 0, R, corner1);
    const uint16_t* r = radius1; const float* s = img + size_t(y) * w;
    radii(y, radius1);
    int x = 0;
    for (; x + 8 <= w; x += 8) {
      const __m128i r8 = _mm_loadu_si128((const __m128i*)(r + x)), none = _mm_cmpeq_epi16(r8, _mm_setzero_si128());
      const __m256 v = _mm256_loadu_ps(s + x);
      if (_mm_movemask_epi8(none) == 0xFFFF) { _mm256_storeu_ps(low + x, v); continue; }
      _mm256_storeu_ps(low + x, _mm256_blendv_ps(orig.template mean8<3>(x, y, r + x, R, inv, corner1), v, _mm256_castsi256_ps(_mm256_cvtepi16_epi32(none))));
    }
    for (; x < w; x++) low[x] = r[x] ? float(orig.mean(x, y, r[x], inv)) : s[x];
    once.add_row(low, wide);
  };

  // 4. Gain and blend.
  const int c = 8;
  uint16_t* col = reinterpret_cast<uint16_t*>(row) + 16;       // steps per column, rows y-8..y+8
  uint16_t *t1 = col + rs, *t2 = t1 + rs, *t3 = t2 + rs;       // and over 2, 4, 8 columns
  float* area = reinterpret_cast<float*>(row + rs * 16);   // 4 bytes each, up to row + rs * 20
  uint16_t* half_r = reinterpret_cast<uint16_t*>(row + rs * 22);
  memset(row, 0, rs * 10);
  auto column = [&](int y, bool add) {
    const uint8_t* s = step + rs * y;
    for (int x = 0; x < w; x += 16) {
      const __m256i v = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(s + x))), o = ld16(col + x);
      st16(col + x, add ? _mm256_add_epi16(o, v) : _mm256_sub_epi16(o, v));
    }
  };
  for (int y = 0; y < imin(c, h); y++) column(y, true);
  int last_h = -1;
  const __m256 k15 = _mm256_set1_ps(1.5f), k134 = _mm256_set1_ps(1.34f), k1 = _mm256_set1_ps(1.0f), absm = _mm256_castsi256_ps(_mm256_set1_epi32(0x7FFFFFFF));
  const __m256 den1 = _mm256_set1_ps(p.density), den0 = _mm256_set1_ps(1.5f * p.density), thr1 = _mm256_set1_ps(p.thr), thr0 = _mm256_set1_ps(2 * p.thr);
  for (int y = 0; y < h; y++) {
    if (y + c < h) column(y + c, true);
    if (y - c - 1 >= 0) column(y - c - 1, false);
    while (once.next < imin(y + (R + 1) / 2 + 1, h)) first_pass(once.next);
    once.corners(y, 0, (R + 1) / 2, corner2);
    const int wh = imin(y + c, h - 1) - imax(y - c, 0) + 1;
    if (wh != last_h) { last_h = wh; for (int x = 0; x < w; x++) area[x] = float((imin(x + c, w - 1) - imax(x - c, 0) + 1) * wh); }
    auto widen = [&](const uint16_t* from, uint16_t* to, int by) {
      for (int x = -c; x < w + c; x += 16) st16(to + x, _mm256_add_epi16(ld16(from + x), ld16(from + x + by)));
    };
    widen(col, t1, 1); widen(t1, t2, 2); widen(t2, t3, 4);
    radii(y, radius2);
    const uint16_t *r = radius2, *sd = ds + rs * y;
    const uint8_t* sd8 = ds8 + rs * y;
    float *s = img + size_t(y) * w, *mk = mask ? mask + size_t(y) * w : nullptr;
    for (int x = 0; x < w; x += 16) st16(half_r + x, _mm256_srli_epi16(_mm256_add_epi16(ld16(r + x), one16), 1));
    for (int x0 = 0; x0 < w; x0 += 8) {
      const int x = imin(x0, w - 8);   // the last group overlaps: done pixels are masked out
      const __m128i r8 = _mm_loadu_si128((const __m128i*)(r + x));
      __m256 on = _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_cvtepu16_epi32(r8), z));
      if (x != x0) on = _mm256_and_ps(on, _mm256_castsi256_ps(_mm256_cmpgt_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(x0 - x - 1))));
      if (!_mm256_movemask_ps(on)) continue;
      const __m256 reach = _mm256_add_ps(_mm256_mul_ps(k15, _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(r8))), k1);
      __m256 g = ramp_down(_mm256_cvtepi32_ps(narrow ? _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(sd8 + x))) : _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(sd + x)))), reach, _mm256_mul_ps(reach, k134));
      on = _mm256_and_ps(on, _mm256_cmp_ps(g, _mm256_setzero_ps(), _CMP_GT_OQ));
      if (!_mm256_movemask_ps(on)) continue;
      const __m128i cnt = _mm_add_epi16(_mm_add_epi16(_mm_loadu_si128((const __m128i*)(t3 + x - 8)), _mm_loadu_si128((const __m128i*)(t3 + x))), _mm_loadu_si128((const __m128i*)(col + x + 8)));
      const __m256 dn = _mm256_div_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(cnt)), _mm256_loadu_ps(area + x));
      g = _mm256_mul_ps(g, ramp_down(dn, den1, den0));
      if (!_mm256_movemask_ps(_mm256_and_ps(on, _mm256_cmp_ps(g, _mm256_setzero_ps(), _CMP_GT_OQ)))) {   // nothing to blend
        if (mk) _mm256_storeu_ps(mk + x, _mm256_blendv_ps(_mm256_loadu_ps(mk + x), g, on));
        continue;
      }
      const __m256 v = once.mean8<1>(x, y, half_r + x, (R + 1) / 2, inv, corner2);
      const __m256 im = _mm256_loadu_ps(s + x), df = _mm256_sub_ps(v, im);
      g = _mm256_mul_ps(g, ramp_down(_mm256_and_ps(df, absm), thr1, thr0));
      _mm256_storeu_ps(s + x, _mm256_blendv_ps(im, _mm256_add_ps(im, _mm256_mul_ps(g, df)), on));
      if (mk) _mm256_storeu_ps(mk + x, _mm256_blendv_ps(_mm256_loadu_ps(mk + x), g, on));
    }
  }
}
}

size_t shape_work_avx2(int w) { return (size_t(w + 2 * PAD) * 4 + size_t(w + SKEW + 8) * 16) * 4; }
size_t extend_work_avx2(int w, int h, int radius) { return Layout(w, h, radius).total; }

void shape_plane_avx2(const float* src, int w, int h, void* dst, ptrdiff_t pitch, const ShapeParams& p, void* work) {
  if (p.bits == 8) shape<uint8_t>(src, w, h, static_cast<uint8_t*>(dst), pitch, p, static_cast<float*>(work));
  else shape<uint16_t>(src, w, h, static_cast<uint8_t*>(dst), pitch, p, static_cast<float*>(work));
}

void extend_plane_avx2(float* img, int w, int h, const ExtendParams& p, int value_bits, int frac, float* mask, void* work) {
  const int side = 2 * p.radius + 1;
  // Every value is a multiple of 2^-frac: 32 bits do if the largest window sum fits.
  if (frac >= 0 && double(side) * side * double(1u << (value_bits + frac)) < 2147483648.0) extend<int32_t>(img, w, h, p, value_bits > 14, value_bits, frac, mask, work);
  else extend<int64_t>(img, w, h, p, value_bits > 14, value_bits, 16, mask, work);
}
