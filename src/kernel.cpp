// SPDX-License-Identifier: GPL-2.0-or-later
#include "kernel.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <emmintrin.h>

LevelMap level_map(int bi, int bo, bool full, bool chroma) {
  if (!full) return {std::ldexp(1.0, bo - bi), 0.0};
  const double s = double((1 << bo) - 1) / double((1 << bi) - 1);
  // Full range chroma: the centre stays the centre, as in ConvertBits.
  return {s, chroma ? (1 << (bo - 1)) - (1 << (bi - 1)) * s : 0.0};
}

// JP2009-081848A figs. 15A, 16A, 17A. Weights of the quantization errors of the
// 12 pixels already done in the 5x5 window around the current one:
//   a b c b a
//   b d e d b
//   c e *
struct Coef { float a, b, c, d, e; };
static const Coef kCoef[3] = {
  {-0.0317f, -0.1267f, -0.1900f, 0.2406f, 0.7345f},
  {-0.0249f, -0.0996f, -0.1494f, 0.2248f, 0.6487f},
  {-0.0397f, -0.1586f, -0.2379f, 0.2592f, 0.8356f},
};

static inline int nearest(float v) { return _mm_cvtss_si32(_mm_set_ss(v)); }
static inline int64_t fixed(float v) { return int64_t(v * 65536.0f + 0.5f); }   // v >= 0

static inline float noise_at(uint32_t x, uint32_t y, uint32_t seed) {   // -1..1, white
  uint32_t v = x * 0x9E3779B1u ^ y * 0x85EBCA77u ^ seed;
  v ^= v >> 15; v *= 0x2C1B3C6Du; v ^= v >> 12; v *= 0x297A2D39u; v ^= v >> 15;
  return float(int32_t(v)) * (1.0f / 2147483648.0f);
}

template <class T>
static void shape(const float* src, int w, int h, uint8_t* dst, ptrdiff_t pitch, const ShapeParams& p) {
  const int peak = (1 << p.bits) - 1;
  if (p.filter == 0) {
    for (int y = 0; y < h; y++, src += w, dst += pitch) {
      T* d = reinterpret_cast<T*>(dst);
      for (int x = 0; x < w; x++) d[x] = T(std::min(std::max(int(src[x] + 0.5f), 0), peak));
    }
    return;
  }
  const Coef k = kCoef[p.filter - 1];
  const int pad = 2, stride = w + 2 * pad;
  std::vector<float> err(size_t(stride) * 3, 0.0f), above(w);
  std::vector<float> fix(size_t(stride) * 3);   // corrected input F of the last rows
  float *e0 = &err[pad], *e1 = e0 + stride, *e2 = e1 + stride;   // current, y-1, y-2
  float *f0 = &fix[pad], *f1 = f0 + stride, *f2 = f1 + stride;
  // Outside the frame the picture counts as continuing.
  auto edges = [&](float* f, float l, float r) { f[-2] = f[-1] = l; f[w] = f[w + 1] = r; };
  for (float* f : {f1, f2}) { std::copy(src, src + w, f); edges(f, src[0], src[w - 1]); }
  for (int y = 0; y < h; y++, src += w, dst += pitch) {
    T* d = reinterpret_cast<T*>(dst);
    for (int x = 0; x < w; x++)
      above[x] = k.a * (e2[x - 2] + e2[x + 2]) + k.b * (e2[x - 1] + e2[x + 1]) + k.c * e2[x]
               + k.b * (e1[x - 2] + e1[x + 2]) + k.d * (e1[x - 1] + e1[x + 1]) + k.e * e1[x];
    edges(f0, src[0], src[w - 1]);
    float q1 = 0, q2 = 0;
    for (int x = 0; x < w; x++) {
      const float in = src[x];
      float f = in;
      // Same value as the pixels around it: a constant input makes the loop ring.
      if (in == f0[x - 1] && in == f0[x - 2] &&
          in == f1[x - 2] && in == f1[x - 1] && in == f1[x] && in == f1[x + 1] && in == f1[x + 2] &&
          in == f2[x - 2] && in == f2[x - 1] && in == f2[x] && in == f2[x + 1] && in == f2[x + 2]) {
        if (in == float(int(in))) {   // already an output level, nothing to express
          d[x] = T(std::min(std::max(int(in), 0), peak));
          e0[x] = 0; f0[x] = in; q2 = q1; q1 = 0;
          continue;
        }
        f += p.noise * noise_at(x, y, p.seed);
      }
      f0[x] = f;
      const float u = f + above[x] + k.e * q1 + k.c * q2;
      const int o = std::min(std::max(nearest(u), 0), peak);
      d[x] = T(o);
      const float q = std::min(std::max(u - float(o), -1.0f), 1.0f);  // bounded when o clips
      e0[x] = q; q2 = q1; q1 = q;
    }
    edges(f0, f0[0], f0[w - 1]);
    float* t = e2; e2 = e1; e1 = e0; e0 = t;
    t = f2; f2 = f1; f1 = f0; f0 = t;
  }
}

void shape_plane(const float* src, int w, int h, void* dst, ptrdiff_t pitch, const ShapeParams& p) {
  if (p.bits == 8) shape<uint8_t>(src, w, h, static_cast<uint8_t*>(dst), pitch, p);
  else shape<uint16_t>(src, w, h, static_cast<uint8_t*>(dst), pitch, p);
}

// ---------------------------------------------------------------- ShapedDeband

namespace {
// Summed area table over fixed point values.
struct Sat {
  int w = 0; std::vector<int64_t> s;
  template <class F> void build(int w_, int h, F at) {
    w = w_; s.resize(size_t(w + 1) * (h + 1));
    std::fill(s.begin(), s.begin() + w + 1, 0);
    for (int y = 0; y < h; y++) {
      const int64_t* up = &s[size_t(w + 1) * y]; int64_t* to = &s[size_t(w + 1) * (y + 1)];
      int64_t run = 0; to[0] = 0;
      for (int x = 0; x < w; x++) { run += at(x, y); to[x + 1] = up[x + 1] + run; }
    }
  }
  int64_t sum(int x0, int y0, int x1, int y1) const {   // inclusive
    const int64_t *t = &s[size_t(w + 1) * y0], *b = &s[size_t(w + 1) * (y1 + 1)];
    return b[x1 + 1] - b[x0] - t[x1 + 1] + t[x0];
  }
};

// Chebyshev distance to the nearest non-zero pixel, capped.
void distance(const std::vector<uint8_t>& m, int w, int h, int cap, std::vector<int>& d) {
  d.resize(size_t(w) * h);
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
    size_t i = size_t(y) * w + x; int v = m[i] ? 0 : cap;
    if (v) {
      if (x) v = std::min(v, d[i - 1] + 1);
      if (y) { v = std::min(v, d[i - w] + 1); if (x) v = std::min(v, d[i - w - 1] + 1); if (x + 1 < w) v = std::min(v, d[i - w + 1] + 1); }
    }
    d[i] = v;
  }
  for (int y = h - 1; y >= 0; y--) for (int x = w - 1; x >= 0; x--) {
    size_t i = size_t(y) * w + x; int v = d[i];
    if (x + 1 < w) v = std::min(v, d[i + 1] + 1);
    if (y + 1 < h) { v = std::min(v, d[i + w] + 1); if (x) v = std::min(v, d[i + w - 1] + 1); if (x + 1 < w) v = std::min(v, d[i + w + 1] + 1); }
    d[i] = v;
  }
}
// Work buffers, kept per thread: allocating them anew costs more than filling them.
struct Work {
  Sat orig, once, dens;
  std::vector<int> lev, dp, ds;
  std::vector<uint8_t> step, pict;
  std::vector<float> low;
};
inline float ramp_down(float v, float one, float zero) {   // 1 up to `one`, 0 from `zero`
  return v <= one ? 1.0f : v >= zero ? 0.0f : (zero - v) / (zero - one);
}
}

void extend_plane(std::vector<float>& img, int w, int h, const ExtendParams& p, std::vector<float>* mask) {
  const size_t n = size_t(w) * h;
  if (mask) mask->assign(n, 0.0f);
  if (w < 8 || h < 8) return;
  const double fx = 65536.0;
  static thread_local Work wk;
  Sat &orig = wk.orig, &once = wk.once, &dens = wk.dens;
  orig.build(w, h, [&](int x, int y) { return fixed(img[size_t(y) * w + x]); });

  std::vector<double> inv(2 * std::max(p.radius, 2) + 2);
  for (size_t i = 1; i < inv.size(); i++) inv[i] = 1.0 / double(i);

  // 1. Fixed low-pass (5x5) takes the noise off the contours; rounding leaves clean stairs.
  std::vector<int>& lev = wk.lev; lev.resize(n);
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
    const int rx = std::min(2, std::min(x, w - 1 - x)), ry = std::min(2, std::min(y, h - 1 - y));
    const double m = double(orig.sum(x - rx, y - ry, x + rx, y + ry)) * inv[2 * rx + 1] * inv[2 * ry + 1] * (1 / fx);
    lev[size_t(y) * w + x] = int(m + 0.5);
  }

  // 2. A change of one level with level ground around it is a step; faster change is picture.
  std::vector<uint8_t> &step = wk.step, &pict = wk.pict;
  step.assign(n, 0); pict.assign(n, 0);
  auto look = [&](size_t i, ptrdiff_t s, int pos, int len) {
    const int d = lev[i + s] - lev[i];
    const int lo = pos >= 1 ? lev[i - s] : lev[i], hi = pos + 2 < len ? lev[i + 2 * s] : lev[i + s];
    if (std::abs(d) > 1 || std::abs(hi - lo) > 1) { pict[i] = pict[i + s] = 1; } else step[i] = 1;
  };
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
    const size_t i = size_t(y) * w + x;
    if (x + 1 < w && lev[i + 1] != lev[i]) look(i, 1, x, w);
    if (y + 1 < h && lev[i + w] != lev[i]) look(i, w, y, h);
  }

  // 3. How dense the changes are decides the size of the variable low-pass.
  const int R = p.radius;
  std::vector<int> &dp = wk.dp, &ds = wk.ds;
  distance(pict, w, h, R + 1, dp);
  distance(step, w, h, 2 * R + 2, ds);
  dens.build(w, h, [&](int x, int y) { return int64_t(step[size_t(y) * w + x]); });

  auto box = [&](const Sat& s, int x, int y, int r) {
    const int rx = std::min(r, std::min(x, w - 1 - x)), ry = std::min(r, std::min(y, h - 1 - y));
    return double(s.sum(x - rx, y - ry, x + rx, y + ry)) * inv[2 * rx + 1] * inv[2 * ry + 1] * (1 / fx);
  };
  std::vector<float>& low = wk.low; low.resize(n);
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
    const size_t i = size_t(y) * w + x;
    const int r = std::min(R, dp[i] - 1);
    low[i] = r > 0 ? float(box(orig, x, y, r)) : img[i];
  }
  // Second pass at half size: a single box leaves kinks where its rim meets a step.
  once.build(w, h, [&](int x, int y) { return fixed(low[size_t(y) * w + x]); });

  // 4. Gain from the density, corrected by the difference from the original.
  for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
    const size_t i = size_t(y) * w + x;
    const int r = std::min(R, dp[i] - 1);
    if (r <= 0) continue;
    const float reach = 1.5f * r + 1;   // no step can touch the result beyond this
    float g = ramp_down(float(ds[i]), reach, reach * 1.34f);
    if (g <= 0) continue;
    const float v = float(box(once, x, y, (r + 1) / 2));
    const int c = 8, x0 = std::max(x - c, 0), x1 = std::min(x + c, w - 1), y0 = std::max(y - c, 0), y1 = std::min(y + c, h - 1);
    const float dn = float(dens.sum(x0, y0, x1, y1)) / float((x1 - x0 + 1) * (y1 - y0 + 1));
    g *= ramp_down(dn, p.density, 1.5f * p.density);
    const float df = v - img[i];
    g *= ramp_down(std::fabs(df), p.thr, 2 * p.thr);
    img[i] += g * df;
    if (mask) (*mask)[i] = g;
  }
}
