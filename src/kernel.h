// SPDX-License-Identifier: GPL-2.0-or-later
// Pixel arithmetic of ShapedDepth / ShapedDeband. Knows nothing about AviSynth.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

// Linear map between the code values of two bit depths: out = in * scale + offset.
struct LevelMap { double scale, offset; };
LevelMap level_map(int bits_in, int bits_out, bool full, bool chroma);

struct ShapeParams {
  int bits;         // output depth, 8..16
  int filter;       // 0: plain rounding, 1..3: coefficient sets of the patent
  float noise;      // stabilizer noise, peak amplitude in output LSB
  uint32_t seed;
};

// Quantizes src (in units of the output LSB) with 2-D error feedback.
void shape_plane(const float* src, int w, int h, void* dst, ptrdiff_t pitch, const ShapeParams& p);

struct ExtendParams {
  int radius;       // largest smoothing radius
  float thr;        // change allowed in full, in band LSB; gone at twice this
  float density;    // step density above which smoothing fades out
};

// Smooths the false contours of src (in units of the band LSB), in place.
// mask, if given, receives per pixel: 0 untouched .. 1 fully smoothed.
void extend_plane(std::vector<float>& img, int w, int h, const ExtendParams& p, std::vector<float>* mask);

// Vector versions with the same output, bit for bit. work: a buffer of the size given by
// the *_work functions. Values are below 2^value_bits; frac: all of them are multiples of
// 2^-frac, or -1 if that is not known.
struct SimdKernel {
  size_t (*shape_work)(int w);
  size_t (*extend_work)(int w, int h, int radius);
  void (*shape_plane)(const float* src, int w, int h, void* dst, ptrdiff_t pitch, const ShapeParams& p, void* work);
  void (*extend_plane)(float* img, int w, int h, const ExtendParams& p, int value_bits, int frac, float* mask, void* work);
};
extern const SimdKernel kernel_sse41, kernel_avx, kernel_avx2;
