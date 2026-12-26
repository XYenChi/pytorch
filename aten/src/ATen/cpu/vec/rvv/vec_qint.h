#pragma once

// DO NOT DEFINE STATIC DATA IN THIS HEADER!
// See Note [Do not compile initializers with AVX]

#include <ATen/cpu/vec/rvv/rvv_helper.h>
#include <ATen/cpu/vec/rvv/vec_float.h>
#include <ATen/cpu/vec/rvv/vec_int.h>
#include <c10/util/qint32.h>
#include <c10/util/qint8.h>
#include <c10/util/quint8.h>

#include <array>

namespace at::vec {
inline namespace CPU_CAPABILITY {

#if defined(CPU_CAPABILITY_RVV)

namespace rvv_detail {

__FORCE_INLINE vfloat32_rvv rvv_rint_f32(vfloat32_rvv x) {
#if defined(__clang__)
  return __builtin_elementwise_rint(x);
#else
  return rvv_round_f32(x);
#endif
}

#if !defined(__clang__)
__FORCE_INLINE vint32_rvv rvv_cvt_rne_sadd_f32_i32(vfloat32_rvv x, int32_t zp) {
  vint32_rvv r;
  // Mask NaN lanes to 0 so GCC inline-asm quantization matches Clang/fallback
  // NaN semantics instead of saturating vfcvt.x.f.v(NaN) -> INT32_MAX -> qmax.
#if __riscv_v_min_vlen == 128
  __asm__(
      "vsetivli zero, 8, e32, m2, ta, ma\n\t"
      "vmfne.vv v0, %1, %1\n\t"
      "vfcvt.x.f.v %0, %1\n\t"
      "vsadd.vx %0, %0, %2\n\t"
      "vmerge.vim %0, %0, 0, v0"
      : "=&vr"(r)
      : "vr"(x), "r"(zp)
      : "v0", "vl", "vtype");
#elif __riscv_v_min_vlen == 256
  __asm__(
      "vsetivli zero, 8, e32, m1, ta, ma\n\t"
      "vmfne.vv v0, %1, %1\n\t"
      "vfcvt.x.f.v %0, %1\n\t"
      "vsadd.vx %0, %0, %2\n\t"
      "vmerge.vim %0, %0, 0, v0"
      : "=&vr"(r)
      : "vr"(x), "r"(zp)
      : "v0", "vl", "vtype");
#else
  __asm__(
      "vsetivli zero, 8, e32, mf2, ta, ma\n\t"
      "vmfne.vv v0, %1, %1\n\t"
      "vfcvt.x.f.v %0, %1\n\t"
      "vsadd.vx %0, %0, %2\n\t"
      "vmerge.vim %0, %0, 0, v0"
      : "=&vr"(r)
      : "vr"(x), "r"(zp)
      : "v0", "vl", "vtype");
#endif
  return r;
}

template <typename Underlying, typename Vec8T>
__FORCE_INLINE std::array<vint32_rvv, 4> rvv_unpack_8_to_i32x4(Vec8T a) {
  vint32_rvv o0, o1, o2, o3;
  Vec8T t1, t2, t3;
  const size_t vl32 = 32;
  if constexpr (std::is_signed_v<Underlying>) {
#if __riscv_v_min_vlen == 128
    __asm__(
        "vsetvli zero, %8, e8, m2, ta, ma\n\t"
        "vslidedown.vi %4, %7, 8\n\t"
        "vslidedown.vi %5, %7, 16\n\t"
        "vslidedown.vi %6, %7, 24\n\t"
        "vsetivli zero, 8, e32, m2, ta, ma\n\t"
        "vsext.vf4 %0, %7\n\t"
        "vsext.vf4 %1, %4\n\t"
        "vsext.vf4 %2, %5\n\t"
        "vsext.vf4 %3, %6"
        : "=&vr"(o0),
          "=&vr"(o1),
          "=&vr"(o2),
          "=&vr"(o3),
          "=&vr"(t1),
          "=&vr"(t2),
          "=&vr"(t3)
        : "vr"(a), "r"(vl32)
        : "vl", "vtype");
#elif __riscv_v_min_vlen == 256
    __asm__(
        "vsetvli zero, %8, e8, m1, ta, ma\n\t"
        "vslidedown.vi %4, %7, 8\n\t"
        "vslidedown.vi %5, %7, 16\n\t"
        "vslidedown.vi %6, %7, 24\n\t"
        "vsetivli zero, 8, e32, m1, ta, ma\n\t"
        "vsext.vf4 %0, %7\n\t"
        "vsext.vf4 %1, %4\n\t"
        "vsext.vf4 %2, %5\n\t"
        "vsext.vf4 %3, %6"
        : "=&vr"(o0),
          "=&vr"(o1),
          "=&vr"(o2),
          "=&vr"(o3),
          "=&vr"(t1),
          "=&vr"(t2),
          "=&vr"(t3)
        : "vr"(a), "r"(vl32)
        : "vl", "vtype");
#else
    __asm__(
        "vsetvli zero, %8, e8, mf2, ta, ma\n\t"
        "vslidedown.vi %4, %7, 8\n\t"
        "vslidedown.vi %5, %7, 16\n\t"
        "vslidedown.vi %6, %7, 24\n\t"
        "vsetivli zero, 8, e32, mf2, ta, ma\n\t"
        "vsext.vf4 %0, %7\n\t"
        "vsext.vf4 %1, %4\n\t"
        "vsext.vf4 %2, %5\n\t"
        "vsext.vf4 %3, %6"
        : "=&vr"(o0),
          "=&vr"(o1),
          "=&vr"(o2),
          "=&vr"(o3),
          "=&vr"(t1),
          "=&vr"(t2),
          "=&vr"(t3)
        : "vr"(a), "r"(vl32)
        : "vl", "vtype");
#endif
  } else {
#if __riscv_v_min_vlen == 128
    __asm__(
        "vsetvli zero, %8, e8, m2, ta, ma\n\t"
        "vslidedown.vi %4, %7, 8\n\t"
        "vslidedown.vi %5, %7, 16\n\t"
        "vslidedown.vi %6, %7, 24\n\t"
        "vsetivli zero, 8, e32, m2, ta, ma\n\t"
        "vzext.vf4 %0, %7\n\t"
        "vzext.vf4 %1, %4\n\t"
        "vzext.vf4 %2, %5\n\t"
        "vzext.vf4 %3, %6"
        : "=&vr"(o0),
          "=&vr"(o1),
          "=&vr"(o2),
          "=&vr"(o3),
          "=&vr"(t1),
          "=&vr"(t2),
          "=&vr"(t3)
        : "vr"(a), "r"(vl32)
        : "vl", "vtype");
#elif __riscv_v_min_vlen == 256
    __asm__(
        "vsetvli zero, %8, e8, m1, ta, ma\n\t"
        "vslidedown.vi %4, %7, 8\n\t"
        "vslidedown.vi %5, %7, 16\n\t"
        "vslidedown.vi %6, %7, 24\n\t"
        "vsetivli zero, 8, e32, m1, ta, ma\n\t"
        "vzext.vf4 %0, %7\n\t"
        "vzext.vf4 %1, %4\n\t"
        "vzext.vf4 %2, %5\n\t"
        "vzext.vf4 %3, %6"
        : "=&vr"(o0),
          "=&vr"(o1),
          "=&vr"(o2),
          "=&vr"(o3),
          "=&vr"(t1),
          "=&vr"(t2),
          "=&vr"(t3)
        : "vr"(a), "r"(vl32)
        : "vl", "vtype");
#else
    __asm__(
        "vsetvli zero, %8, e8, mf2, ta, ma\n\t"
        "vslidedown.vi %4, %7, 8\n\t"
        "vslidedown.vi %5, %7, 16\n\t"
        "vslidedown.vi %6, %7, 24\n\t"
        "vsetivli zero, 8, e32, mf2, ta, ma\n\t"
        "vzext.vf4 %0, %7\n\t"
        "vzext.vf4 %1, %4\n\t"
        "vzext.vf4 %2, %5\n\t"
        "vzext.vf4 %3, %6"
        : "=&vr"(o0),
          "=&vr"(o1),
          "=&vr"(o2),
          "=&vr"(o3),
          "=&vr"(t1),
          "=&vr"(t2),
          "=&vr"(t3)
        : "vr"(a), "r"(vl32)
        : "vl", "vtype");
#endif
  }
  return {o0, o1, o2, o3};
}

template <typename Underlying, typename Vec8T>
__FORCE_INLINE Vec8T rvv_pack_i32x4_to_8_sat(
    vint32_rvv q0,
    vint32_rvv q1,
    vint32_rvv q2,
    vint32_rvv q3) {
  Vec8T res, t1, t2, t3;
  const size_t vl32 = 32;
  if constexpr (std::is_signed_v<Underlying>) {
#if __riscv_v_min_vlen == 128
    __asm__(
        "vsetivli zero, 8, e16, m1, ta, ma\n\t"
        "vnclip.wi %0, %4, 0\n\t"
        "vnclip.wi %1, %5, 0\n\t"
        "vnclip.wi %2, %6, 0\n\t"
        "vnclip.wi %3, %7, 0\n\t"
        "vsetivli zero, 16, e16, m2, ta, ma\n\t"
        "vslideup.vi %0, %1, 8\n\t"
        "vslideup.vi %2, %3, 8\n\t"
        "vsetivli zero, 16, e8, m1, ta, ma\n\t"
        "vnclip.wi %1, %0, 0\n\t"
        "vnclip.wi %3, %2, 0\n\t"
        "vsetvli zero, %8, e8, m2, ta, ma\n\t"
        "vslideup.vi %1, %3, 16\n\t"
        "vmv.v.v %0, %1"
        : "=&vr"(res), "=&vr"(t1), "=&vr"(t2), "=&vr"(t3)
        : "vr"(q0), "vr"(q1), "vr"(q2), "vr"(q3), "r"(vl32)
        : "vl", "vtype");
#elif __riscv_v_min_vlen == 256
    __asm__(
        "vsetivli zero, 8, e16, mf2, ta, ma\n\t"
        "vnclip.wi %0, %4, 0\n\t"
        "vnclip.wi %1, %5, 0\n\t"
        "vnclip.wi %2, %6, 0\n\t"
        "vnclip.wi %3, %7, 0\n\t"
        "vsetivli zero, 16, e16, m1, ta, ma\n\t"
        "vslideup.vi %0, %1, 8\n\t"
        "vslideup.vi %2, %3, 8\n\t"
        "vsetivli zero, 16, e8, mf2, ta, ma\n\t"
        "vnclip.wi %1, %0, 0\n\t"
        "vnclip.wi %3, %2, 0\n\t"
        "vsetvli zero, %8, e8, m1, ta, ma\n\t"
        "vslideup.vi %1, %3, 16\n\t"
        "vmv.v.v %0, %1"
        : "=&vr"(res), "=&vr"(t1), "=&vr"(t2), "=&vr"(t3)
        : "vr"(q0), "vr"(q1), "vr"(q2), "vr"(q3), "r"(vl32)
        : "vl", "vtype");
#else
    __asm__(
        "vsetivli zero, 8, e16, mf4, ta, ma\n\t"
        "vnclip.wi %0, %4, 0\n\t"
        "vnclip.wi %1, %5, 0\n\t"
        "vnclip.wi %2, %6, 0\n\t"
        "vnclip.wi %3, %7, 0\n\t"
        "vsetivli zero, 16, e16, mf2, ta, ma\n\t"
        "vslideup.vi %0, %1, 8\n\t"
        "vslideup.vi %2, %3, 8\n\t"
        "vsetivli zero, 16, e8, mf4, ta, ma\n\t"
        "vnclip.wi %1, %0, 0\n\t"
        "vnclip.wi %3, %2, 0\n\t"
        "vsetvli zero, %8, e8, mf2, ta, ma\n\t"
        "vslideup.vi %1, %3, 16\n\t"
        "vmv.v.v %0, %1"
        : "=&vr"(res), "=&vr"(t1), "=&vr"(t2), "=&vr"(t3)
        : "vr"(q0), "vr"(q1), "vr"(q2), "vr"(q3), "r"(vl32)
        : "vl", "vtype");
#endif
  } else {
    const vint32_rvv z = rvv_splat_i32(0);
    q0 = (q0 < z) ? z : q0;
    q1 = (q1 < z) ? z : q1;
    q2 = (q2 < z) ? z : q2;
    q3 = (q3 < z) ? z : q3;
#if __riscv_v_min_vlen == 128
    __asm__(
        "vsetivli zero, 8, e16, m1, ta, ma\n\t"
        "vnclipu.wi %0, %4, 0\n\t"
        "vnclipu.wi %1, %5, 0\n\t"
        "vnclipu.wi %2, %6, 0\n\t"
        "vnclipu.wi %3, %7, 0\n\t"
        "vsetivli zero, 16, e16, m2, ta, ma\n\t"
        "vslideup.vi %0, %1, 8\n\t"
        "vslideup.vi %2, %3, 8\n\t"
        "vsetivli zero, 16, e8, m1, ta, ma\n\t"
        "vnclipu.wi %1, %0, 0\n\t"
        "vnclipu.wi %3, %2, 0\n\t"
        "vsetvli zero, %8, e8, m2, ta, ma\n\t"
        "vslideup.vi %1, %3, 16\n\t"
        "vmv.v.v %0, %1"
        : "=&vr"(res), "=&vr"(t1), "=&vr"(t2), "=&vr"(t3)
        : "vr"(q0), "vr"(q1), "vr"(q2), "vr"(q3), "r"(vl32)
        : "vl", "vtype");
#elif __riscv_v_min_vlen == 256
    __asm__(
        "vsetivli zero, 8, e16, mf2, ta, ma\n\t"
        "vnclipu.wi %0, %4, 0\n\t"
        "vnclipu.wi %1, %5, 0\n\t"
        "vnclipu.wi %2, %6, 0\n\t"
        "vnclipu.wi %3, %7, 0\n\t"
        "vsetivli zero, 16, e16, m1, ta, ma\n\t"
        "vslideup.vi %0, %1, 8\n\t"
        "vslideup.vi %2, %3, 8\n\t"
        "vsetivli zero, 16, e8, mf2, ta, ma\n\t"
        "vnclipu.wi %1, %0, 0\n\t"
        "vnclipu.wi %3, %2, 0\n\t"
        "vsetvli zero, %8, e8, m1, ta, ma\n\t"
        "vslideup.vi %1, %3, 16\n\t"
        "vmv.v.v %0, %1"
        : "=&vr"(res), "=&vr"(t1), "=&vr"(t2), "=&vr"(t3)
        : "vr"(q0), "vr"(q1), "vr"(q2), "vr"(q3), "r"(vl32)
        : "vl", "vtype");
#else
    __asm__(
        "vsetivli zero, 8, e16, mf4, ta, ma\n\t"
        "vnclipu.wi %0, %4, 0\n\t"
        "vnclipu.wi %1, %5, 0\n\t"
        "vnclipu.wi %2, %6, 0\n\t"
        "vnclipu.wi %3, %7, 0\n\t"
        "vsetivli zero, 16, e16, mf2, ta, ma\n\t"
        "vslideup.vi %0, %1, 8\n\t"
        "vslideup.vi %2, %3, 8\n\t"
        "vsetivli zero, 16, e8, mf4, ta, ma\n\t"
        "vnclipu.wi %1, %0, 0\n\t"
        "vnclipu.wi %3, %2, 0\n\t"
        "vsetvli zero, %8, e8, mf2, ta, ma\n\t"
        "vslideup.vi %1, %3, 16\n\t"
        "vmv.v.v %0, %1"
        : "=&vr"(res), "=&vr"(t1), "=&vr"(t2), "=&vr"(t3)
        : "vr"(q0), "vr"(q1), "vr"(q2), "vr"(q3), "r"(vl32)
        : "vl", "vtype");
#endif
  }
  return res;
}
#endif

template <typename Underlying>
__FORCE_INLINE vint32_rvv
rvv_quantize_f32x8_to_i32(vfloat32_rvv src, float inv_scale, int32_t zp) {
  // Match quantize_val<T>: zero_point + round_impl<float>(value * inv_scale)
  // performs the addition in float before converting and clamping to [qmin,
  // qmax].
  if constexpr (sizeof(Underlying) <= 2) {
    // 8-bit/16-bit integer bounds are exact in float32, avoiding double
    // widening and cross-width vector shuffles.
    constexpr float qmin_f =
        static_cast<float>(std::numeric_limits<Underlying>::min());
    constexpr float qmax_f =
        static_cast<float>(std::numeric_limits<Underlying>::max());
    vfloat32_rvv shifted = rvv_rint_f32(src * rvv_splat_f32(inv_scale)) +
        rvv_splat_f32(static_cast<float>(zp));
    const vfloat32_rvv zero_f = rvv_splat_f32(0.0f);
    const vfloat32_rvv vmin_f = rvv_splat_f32(qmin_f);
    const vfloat32_rvv vmax_f = rvv_splat_f32(qmax_f);
    shifted = ((shifted != shifted) < 0)
        ? zero_f
        : ((shifted < vmin_f) ? vmin_f
                              : ((shifted > vmax_f) ? vmax_f : shifted));
    return __builtin_convertvector(shifted, vint32_rvv);
  } else {
    constexpr double qmin =
        static_cast<double>(std::numeric_limits<Underlying>::min());
    constexpr double qmax =
        static_cast<double>(std::numeric_limits<Underlying>::max());
    vfloat32_rvv shifted = rvv_rint_f32(src * rvv_splat_f32(inv_scale)) +
        rvv_splat_f32(static_cast<float>(zp));
    vfloat32x4_rvv lo_f = __builtin_shufflevector(shifted, shifted, 0, 1, 2, 3);
    vfloat32x4_rvv hi_f = __builtin_shufflevector(shifted, shifted, 4, 5, 6, 7);
    vfloat64_rvv d0 = __builtin_convertvector(lo_f, vfloat64_rvv);
    vfloat64_rvv d1 = __builtin_convertvector(hi_f, vfloat64_rvv);
    const vfloat64_rvv zero_d = rvv_splat_f64(0.0);
    const vfloat64_rvv vmin = rvv_splat_f64(qmin);
    const vfloat64_rvv vmax = rvv_splat_f64(qmax);
    d0 = ((d0 != d0) < 0) ? zero_d
                          : ((d0 < vmin) ? vmin : ((d0 > vmax) ? vmax : d0));
    d1 = ((d1 != d1) < 0) ? zero_d
                          : ((d1 < vmin) ? vmin : ((d1 > vmax) ? vmax : d1));
    vint32x4_rvv n0 = __builtin_convertvector(d0, vint32x4_rvv);
    vint32x4_rvv n1 = __builtin_convertvector(d1, vint32x4_rvv);
    return __builtin_shufflevector(n0, n1, 0, 1, 2, 3, 4, 5, 6, 7);
  }
}

template <typename Underlying>
__FORCE_INLINE vint32_rvv
rvv_requantize_i32x8(vint32_rvv src, float multiplier, int32_t zp) {
  vfloat32_rvv f =
      __builtin_convertvector(src, vfloat32_rvv) * rvv_splat_f32(multiplier);
  return rvv_quantize_f32x8_to_i32<Underlying>(f, 1.0f, zp);
}

template <typename Underlying, typename Vec8T, typename Vec8x8T>
__FORCE_INLINE std::array<vint32_rvv, 4> rvv_unpack_qint8_to_i32(Vec8T vals) {
#if !defined(__clang__)
  return rvv_unpack_8_to_i32x4<Underlying, Vec8T>(vals);
#else
  Vec8x8T c0 = __builtin_shufflevector(vals, vals, 0, 1, 2, 3, 4, 5, 6, 7);
  Vec8x8T c1 =
      __builtin_shufflevector(vals, vals, 8, 9, 10, 11, 12, 13, 14, 15);
  Vec8x8T c2 =
      __builtin_shufflevector(vals, vals, 16, 17, 18, 19, 20, 21, 22, 23);
  Vec8x8T c3 =
      __builtin_shufflevector(vals, vals, 24, 25, 26, 27, 28, 29, 30, 31);
  return {
      __builtin_convertvector(c0, vint32_rvv),
      __builtin_convertvector(c1, vint32_rvv),
      __builtin_convertvector(c2, vint32_rvv),
      __builtin_convertvector(c3, vint32_rvv)};
#endif
}

template <typename Underlying, typename Vec8T, typename Vec8x8T>
__FORCE_INLINE Vec8T rvv_quantize_f32x32_to_qint8(
    vfloat32_rvv f0,
    vfloat32_rvv f1,
    vfloat32_rvv f2,
    vfloat32_rvv f3,
    float inv_scale,
    int32_t zp) {
#if !defined(__clang__)
  if (zp >= -1048576 && zp <= 1048576) {
    const vfloat32_rvv vs = rvv_splat_f32(inv_scale);
    vint32_rvv q0 = rvv_cvt_rne_sadd_f32_i32(f0 * vs, zp);
    vint32_rvv q1 = rvv_cvt_rne_sadd_f32_i32(f1 * vs, zp);
    vint32_rvv q2 = rvv_cvt_rne_sadd_f32_i32(f2 * vs, zp);
    vint32_rvv q3 = rvv_cvt_rne_sadd_f32_i32(f3 * vs, zp);
    return rvv_pack_i32x4_to_8_sat<Underlying, Vec8T>(q0, q1, q2, q3);
  }
#endif
  vint32_rvv q0 = rvv_quantize_f32x8_to_i32<Underlying>(f0, inv_scale, zp);
  vint32_rvv q1 = rvv_quantize_f32x8_to_i32<Underlying>(f1, inv_scale, zp);
  vint32_rvv q2 = rvv_quantize_f32x8_to_i32<Underlying>(f2, inv_scale, zp);
  vint32_rvv q3 = rvv_quantize_f32x8_to_i32<Underlying>(f3, inv_scale, zp);
#if !defined(__clang__)
  return rvv_pack_i32x4_to_8_sat<Underlying, Vec8T>(q0, q1, q2, q3);
#else
  Vec8x8T b0 = __builtin_convertvector(q0, Vec8x8T);
  Vec8x8T b1 = __builtin_convertvector(q1, Vec8x8T);
  Vec8x8T b2 = __builtin_convertvector(q2, Vec8x8T);
  Vec8x8T b3 = __builtin_convertvector(q3, Vec8x8T);
  auto lo = __builtin_shufflevector(
      b0, b1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  auto hi = __builtin_shufflevector(
      b2, b3, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
  return __builtin_shufflevector(
      lo,
      hi,
      0,
      1,
      2,
      3,
      4,
      5,
      6,
      7,
      8,
      9,
      10,
      11,
      12,
      13,
      14,
      15,
      16,
      17,
      18,
      19,
      20,
      21,
      22,
      23,
      24,
      25,
      26,
      27,
      28,
      29,
      30,
      31);
#endif
}

} // namespace rvv_detail

template <>
struct is_vec_specialized_for<c10::qint32> : std::bool_constant<true> {};

template <>
struct Vectorized<c10::qint32> {
  using size_type = int;
  static constexpr size_type size() {
    return 8;
  }
  static constexpr int float_num_vecs() {
    return 1;
  }
  static constexpr int int_num_vecs() {
    return 1;
  }
  using float_vec_return_type = std::array<Vectorized<float>, 1>;
  using int_vec_return_type = std::array<Vectorized<c10::qint32>, 1>;
  using value_type = c10::qint32::underlying;

  vint32_rvv vals;

  Vectorized() : vals(rvv_splat_i32(0)) {}
  Vectorized(vint32_rvv v) : vals(v) {}
  Vectorized(c10::qint32 val) : vals(rvv_splat_i32(val.val_)) {}
  Vectorized(const void* ptr)
      : vals(rvv_loadu<vint32_rvv, value_type>(ptr, size())) {}

  static Vectorized<c10::qint32> loadu(
      const void* ptr,
      int64_t count = size()) {
    return rvv_loadu<vint32_rvv, value_type>(ptr, count);
  }

  void store(void* ptr, int64_t count = size()) const {
    rvv_store<vint32_rvv, value_type>(ptr, vals, count);
  }

  float_vec_return_type dequantize(
      Vectorized<float> scale,
      Vectorized<float> /*zero_point*/,
      Vectorized<float> scale_zp_premul) const {
    vfloat32_rvv vf = __builtin_convertvector(vals, vfloat32_rvv);
    return {fmadd(Vectorized<float>(vf), scale, scale_zp_premul)};
  }

  float_vec_return_type dequantize(
      Vectorized<float> scale,
      Vectorized<float> zero_point) const {
    vfloat32_rvv vf = __builtin_convertvector(vals, vfloat32_rvv);
    return {(Vectorized<float>(vf) - zero_point) * scale};
  }

  static Vectorized<c10::qint32> quantize(
      const float_vec_return_type& rhs,
      float /*scale*/,
      int32_t zero_point,
      float inverse_scale) {
    return rvv_detail::rvv_quantize_f32x8_to_i32<value_type>(
        rhs[0], inverse_scale, zero_point);
  }

  Vectorized<c10::qint32> maximum(Vectorized<c10::qint32> b) const {
    return (vals > b.vals) ? vals : b.vals;
  }

  Vectorized<c10::qint32> minimum(Vectorized<c10::qint32> b) const {
    return (vals < b.vals) ? vals : b.vals;
  }

  Vectorized<c10::qint32> relu(Vectorized<c10::qint32> zero_point) const {
    return maximum(zero_point);
  }

  Vectorized<c10::qint32> relu6(
      Vectorized<c10::qint32> zero_point,
      Vectorized<c10::qint32> q_six) {
    return maximum(zero_point).minimum(q_six);
  }

  int_vec_return_type widening_subtract(Vectorized<c10::qint32> b) const {
    return {vals - b.vals};
  }

  static Vectorized<c10::qint32> requantize_from_int(
      const int_vec_return_type& inp,
      float multiplier,
      int32_t zero_point) {
    return rvv_detail::rvv_requantize_i32x8<value_type>(
        inp[0].vals, multiplier, zero_point);
  }
};

template <>
Vectorized<c10::qint32> inline maximum(
    const Vectorized<c10::qint32>& a,
    const Vectorized<c10::qint32>& b) {
  return a.maximum(b);
}

template <>
Vectorized<c10::qint32> inline minimum(
    const Vectorized<c10::qint32>& a,
    const Vectorized<c10::qint32>& b) {
  return a.minimum(b);
}

template <>
Vectorized<c10::qint32> inline operator*(
    const Vectorized<c10::qint32>& a,
    const Vectorized<c10::qint32>& b) {
  return a.vals * b.vals;
}

template <>
Vectorized<c10::qint32> inline operator+(
    const Vectorized<c10::qint32>& a,
    const Vectorized<c10::qint32>& b) {
  return a.vals + b.vals;
}

#define ATEN_RVV_DEFINE_VEC_QINT8(QType, Vec8T, Vec8x8T, Splat8Fn)            \
  template <>                                                                 \
  struct is_vec_specialized_for<QType> : std::bool_constant<true> {};         \
                                                                              \
  template <>                                                                 \
  struct Vectorized<QType> {                                                  \
    using size_type = int;                                                    \
    static constexpr size_type size() {                                       \
      return 32;                                                              \
    }                                                                         \
    static constexpr int float_num_vecs() {                                   \
      return 4;                                                               \
    }                                                                         \
    static constexpr int int_num_vecs() {                                     \
      return 4;                                                               \
    }                                                                         \
    using float_vec_return_type = std::array<Vectorized<float>, 4>;           \
    using int_vec_return_type = std::array<Vectorized<c10::qint32>, 4>;       \
    using value_type = typename QType::underlying;                            \
                                                                              \
    Vec8T vals;                                                               \
                                                                              \
    Vectorized() : vals(Splat8Fn(0)) {}                                       \
    Vectorized(Vec8T v) : vals(v) {}                                          \
    Vectorized(QType val) : vals(Splat8Fn(val.val_)) {}                       \
    Vectorized(const void* ptr)                                               \
        : vals(rvv_loadu<Vec8T, value_type>(ptr, size())) {}                  \
                                                                              \
    static Vectorized<QType> loadu(const void* ptr, int64_t count = size()) { \
      return rvv_loadu<Vec8T, value_type>(ptr, count);                        \
    }                                                                         \
                                                                              \
    void store(void* ptr, int64_t count = size()) const {                     \
      rvv_store<Vec8T, value_type>(ptr, vals, count);                         \
    }                                                                         \
                                                                              \
    std::array<vint32_rvv, 4> unpack_to_i32() const {                         \
      return rvv_detail::rvv_unpack_qint8_to_i32<value_type, Vec8T, Vec8x8T>( \
          vals);                                                              \
    }                                                                         \
                                                                              \
    float_vec_return_type dequantize(                                         \
        Vectorized<float> scale,                                              \
        Vectorized<float> /*zero_point*/,                                     \
        Vectorized<float> scale_zp_premul) const {                            \
      auto chunks = unpack_to_i32();                                          \
      float_vec_return_type rv;                                               \
      for (int i = 0; i < 4; ++i) {                                           \
        vfloat32_rvv vf = __builtin_convertvector(chunks[i], vfloat32_rvv);   \
        rv[i] = fmadd(Vectorized<float>(vf), scale, scale_zp_premul);         \
      }                                                                       \
      return rv;                                                              \
    }                                                                         \
                                                                              \
    float_vec_return_type dequantize(                                         \
        Vectorized<float> scale,                                              \
        Vectorized<float> zero_point) const {                                 \
      auto chunks = unpack_to_i32();                                          \
      float_vec_return_type rv;                                               \
      for (int i = 0; i < 4; ++i) {                                           \
        vfloat32_rvv vf = __builtin_convertvector(chunks[i], vfloat32_rvv);   \
        rv[i] = (Vectorized<float>(vf) - zero_point) * scale;                 \
      }                                                                       \
      return rv;                                                              \
    }                                                                         \
                                                                              \
    static Vectorized<QType> quantize(                                        \
        const float_vec_return_type& rhs,                                     \
        float /*scale*/,                                                      \
        int32_t zero_point,                                                   \
        float inverse_scale) {                                                \
      return rvv_detail::                                                     \
          rvv_quantize_f32x32_to_qint8<value_type, Vec8T, Vec8x8T>(           \
              rhs[0], rhs[1], rhs[2], rhs[3], inverse_scale, zero_point);     \
    }                                                                         \
                                                                              \
    Vectorized<QType> maximum(Vectorized<QType> b) const {                    \
      return (vals > b.vals) ? vals : b.vals;                                 \
    }                                                                         \
                                                                              \
    Vectorized<QType> minimum(Vectorized<QType> b) const {                    \
      return (vals < b.vals) ? vals : b.vals;                                 \
    }                                                                         \
                                                                              \
    Vectorized<QType> relu(Vectorized<QType> zero_point) const {              \
      return maximum(zero_point);                                             \
    }                                                                         \
                                                                              \
    Vectorized<QType> relu6(                                                  \
        Vectorized<QType> zero_point,                                         \
        Vectorized<QType> q_six) {                                            \
      return maximum(zero_point).minimum(q_six);                              \
    }                                                                         \
                                                                              \
    int_vec_return_type widening_subtract(Vectorized<QType> b) const {        \
      auto ca = unpack_to_i32();                                              \
      auto cb = b.unpack_to_i32();                                            \
      return {ca[0] - cb[0], ca[1] - cb[1], ca[2] - cb[2], ca[3] - cb[3]};    \
    }                                                                         \
                                                                              \
    static Vectorized<QType> requantize_from_int(                             \
        const int_vec_return_type& inp,                                       \
        float multiplier,                                                     \
        int32_t zero_point) {                                                 \
      vfloat32_rvv f0 = __builtin_convertvector(inp[0].vals, vfloat32_rvv);   \
      vfloat32_rvv f1 = __builtin_convertvector(inp[1].vals, vfloat32_rvv);   \
      vfloat32_rvv f2 = __builtin_convertvector(inp[2].vals, vfloat32_rvv);   \
      vfloat32_rvv f3 = __builtin_convertvector(inp[3].vals, vfloat32_rvv);   \
      return rvv_detail::                                                     \
          rvv_quantize_f32x32_to_qint8<value_type, Vec8T, Vec8x8T>(           \
              f0, f1, f2, f3, multiplier, zero_point);                        \
    }                                                                         \
  };                                                                          \
                                                                              \
  template <>                                                                 \
  Vectorized<QType> inline maximum(                                           \
      const Vectorized<QType>& a, const Vectorized<QType>& b) {               \
    return a.maximum(b);                                                      \
  }                                                                           \
  template <>                                                                 \
  Vectorized<QType> inline minimum(                                           \
      const Vectorized<QType>& a, const Vectorized<QType>& b) {               \
    return a.minimum(b);                                                      \
  }

ATEN_RVV_DEFINE_VEC_QINT8(c10::qint8, vint8_rvv, vint8x8_rvv, rvv_splat_i8)
ATEN_RVV_DEFINE_VEC_QINT8(c10::quint8, vuint8_rvv, vuint8x8_rvv, rvv_splat_u8)

#undef ATEN_RVV_DEFINE_VEC_QINT8

#endif // defined(CPU_CAPABILITY_RVV)

} // namespace CPU_CAPABILITY
} // namespace at::vec
