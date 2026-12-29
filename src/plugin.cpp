// SPDX-License-Identifier: GPL-2.0-or-later
// ShapedDepth / ShapedDeband for AviSynth+.
#include <avisynth.h>
#include <algorithm>
#include <cstring>
#include <vector>
#include "kernel.h"

const AVS_Linkage* AVS_linkage = nullptr;

class ShapedFilter : public GenericVideoFilter {
  ShapeParams sp; ExtendParams ep;
  bool extend, chroma, temporal, props, show;
  const SimdKernel* simd;   // null: plain code
  int band, full, seed, bits_in;

public:
  ShapedFilter(PClip c, const ShapeParams& s, const ExtendParams& e, bool ext, int band_, bool chroma_, bool temporal_,
       int seed_, int full_, bool show_, bool props_, const SimdKernel* simd_)
      : GenericVideoFilter(c), sp(s), ep(e), extend(ext), chroma(chroma_), temporal(temporal_), props(props_),
        show(show_), simd(simd_), band(band_), full(full_), seed(seed_), bits_in(vi.BitsPerComponent()) {
    static const int code[] = {VideoInfo::CS_Sample_Bits_8, VideoInfo::CS_Sample_Bits_10, VideoInfo::CS_Sample_Bits_12,
                               VideoInfo::CS_Sample_Bits_14, VideoInfo::CS_Sample_Bits_16};
    vi.pixel_type = (vi.pixel_type & ~VideoInfo::CS_Sample_Bits_Mask) | code[(sp.bits - 8) / 2];
  }

  int __stdcall SetCacheHints(int h, int) override { return h == CACHE_GET_MTMODE ? MT_NICE_FILTER : 0; }

  template <class T>
  static void load(const PVideoFrame& f, int plane, int w, int h, LevelMap m, std::vector<float>& out) {
    out.resize(size_t(w) * h);
    const BYTE* s = f->GetReadPtr(plane); const int pitch = f->GetPitch(plane);
    const float a = float(m.scale), b = float(m.offset);
    for (int y = 0; y < h; y++, s += pitch) {
      const T* r = reinterpret_cast<const T*>(s); float* o = &out[size_t(y) * w];
      for (int x = 0; x < w; x++) o[x] = std::max(float(r[x]) * a + b, 0.0f);
    }
  }

  PVideoFrame __stdcall GetFrame(int n, IScriptEnvironment* env) override {
    PVideoFrame src = child->GetFrame(n, env);
    PVideoFrame dst = props ? env->NewVideoFrameP(vi, &src) : env->NewVideoFrame(vi);
    bool fr = vi.IsRGB();
    if (full >= 0) fr = full != 0;
    else if (props) {
      int err = 0;
      const auto v = env->propGetInt(env->getFramePropsRO(src), "_ColorRange", 0, &err);
      if (!err) fr = v == 0;   // 0 = full, 1 = limited
    }
    static const int yuv[] = {PLANAR_Y, PLANAR_U, PLANAR_V, PLANAR_A}, rgb[] = {PLANAR_G, PLANAR_B, PLANAR_R, PLANAR_A};
    // Kept per thread: allocating them for every frame costs more than filling them.
    static thread_local std::vector<float> img, mask;
    static thread_local std::vector<uint8_t> work;
    auto room = [&](size_t bytes) -> void* {
      bytes += 63;
      if (work.size() < bytes) work.resize(bytes);
      return reinterpret_cast<void*>((reinterpret_cast<uintptr_t>(work.data()) + 63) & ~uintptr_t(63));
    };
    for (int i = 0; i < vi.NumComponents(); i++) {
      const int pl = vi.IsRGB() ? rgb[i] : yuv[i];
      const bool alpha = i == 3, uv = !vi.IsRGB() && (i == 1 || i == 2);
      const int w = src->GetRowSize(pl) / (bits_in > 8 ? 2 : 1), h = src->GetHeight(pl);
      const bool work = !alpha && (!uv || chroma);
      const bool ex = extend && work;
      // ShapedDeband works in units of the depth the bands were made at.
      const LevelMap m = level_map(bits_in, ex ? band : sp.bits, alpha || fr, uv);
      if (bits_in > 8) load<uint16_t>(src, pl, w, h, m, img); else load<uint8_t>(src, pl, w, h, m, img);
      if (ex) {
        ExtendParams e = ep;
        if (uv) e.radius = std::max(1, e.radius >> std::max(vi.GetPlaneWidthSubsampling(pl), vi.GetPlaneHeightSubsampling(pl)));
        if (simd) {
          if (show) mask.resize(img.size());
          simd->extend_plane(img.data(), w, h, e, band, fr ? (band == bits_in ? 0 : -1) : bits_in - band, show ? mask.data() : nullptr, room(simd->extend_work(w, h, e.radius)));
        } else extend_plane(img, w, h, e, show ? &mask : nullptr);
        if (show) {
          const float pk = float((1 << sp.bits) - 1);
          for (size_t k = 0; k < img.size(); k++) img[k] = mask[k] * pk;
        } else {
          const LevelMap o = level_map(band, sp.bits, fr, uv);
          const float a = float(o.scale), b = float(o.offset);
          for (float& v : img) v = v * a + b;
        }
      }
      ShapeParams s = sp;
      if (!work || (ex && show)) s.filter = 0;
      s.seed = uint32_t(seed) * 0x27D4EB2Fu + uint32_t(i) * 0x165667B1u + (temporal ? uint32_t(n) * 0xC2B2AE3Du : 0u);
      if (simd) simd->shape_plane(img.data(), w, h, dst->GetWritePtr(pl), dst->GetPitch(pl), s, room(simd->shape_work(w)));
      else shape_plane(img.data(), w, h, dst->GetWritePtr(pl), dst->GetPitch(pl), s);
    }
    return dst;
  }
};

static const SimdKernel* pick(IScriptEnvironment* env) {
  const int cpu = env->GetCPUFlags();
  return cpu & CPUF_AVX2 ? &kernel_avx2 : cpu & CPUF_AVX ? &kernel_avx : cpu & CPUF_SSE4_1 ? &kernel_sse41 : nullptr;
}

static AVSValue __cdecl create(AVSValue a, void* user, IScriptEnvironment* env) {
  const bool ext = user != nullptr;
  const char* name = ext ? "ShapedDeband" : "ShapedDepth";
  PClip c = a[0].AsClip();
  if (!c->GetVideoInfo().HasVideo()) env->ThrowError("%s: the clip has no video", name);
  if (!c->GetVideoInfo().IsPlanar()) env->ThrowError("%s: planar formats only (use ConvertToPlanarRGB, ConvertToYV16 ...)", name);
  if (c->GetVideoInfo().BitsPerComponent() == 32) {
    AVSValue v[2] = {c, 16};
    c = env->Invoke("ConvertBits", AVSValue(v, 2)).AsClip();
  }
  ShapeParams s; s.seed = 0;
  s.bits = a[1].AsInt(8);
  s.filter = a[2].AsInt(1);
  s.noise = a[3].AsFloatf(0.25f);
  const bool chroma = a[4].AsBool(true), temporal = a[5].AsBool(false);
  const int seed = a[6].AsInt(0), full = a[7].Defined() ? int(a[7].AsBool()) : -1;
  if (s.bits < 8 || s.bits > 16 || (s.bits & 1)) env->ThrowError("%s: bits must be 8, 10, 12, 14 or 16", name);
  if (s.filter < 0 || s.filter > 3) env->ThrowError("%s: filter must be 0 to 3", name);
  if (!(s.noise >= 0 && s.noise <= 1)) env->ThrowError("%s: noise must be 0 to 1", name);
  ExtendParams e = {32, 1.0f, 0.5f};
  int band = 8; bool show = false;
  if (ext) {
    e.radius = a[8].AsInt(32); e.thr = a[9].AsFloatf(1.0f); e.density = a[10].AsFloatf(0.5f);
    band = a[11].AsInt(8); show = a[12].AsBool(false);
    if (e.radius < 1 || e.radius > 256) env->ThrowError("%s: radius must be 1 to 256", name);
    if (!(e.thr > 0 && e.thr <= 16)) env->ThrowError("%s: thr must be above 0, up to 16", name);
    if (!(e.density > 0 && e.density <= 1)) env->ThrowError("%s: density must be above 0, up to 1", name);
    if (band < 6 || band > c->GetVideoInfo().BitsPerComponent())
      env->ThrowError("%s: band must be 6 up to the bit depth of the clip", name);
  }
  bool props = true;
  try { env->CheckVersion(8); } catch (const AvisynthError&) { props = false; }
  return new ShapedFilter(c, s, e, ext, band, chroma, temporal, seed, full, show, props, pick(env));
}

extern "C" __declspec(dllexport) const char* __stdcall AvisynthPluginInit3(IScriptEnvironment* env, const AVS_Linkage* const l) {
  AVS_linkage = l;
  env->AddFunction("ShapedDepth", "c[bits]i[filter]i[noise]f[chroma]b[temporal]b[seed]i[full]b", create, nullptr);
  env->AddFunction("ShapedDeband",
    "c[bits]i[filter]i[noise]f[chroma]b[temporal]b[seed]i[full]b[radius]i[thr]f[density]f[band]i[show]b", create, (void*)1);
  return "ShapedDepth: bit depth reduction with visually shaped noise";
}
