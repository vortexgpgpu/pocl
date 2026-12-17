/* Single-precision exp10 in float arithmetic, after SLEEF's xexp10f
 * (lib/kernel/sleef/libm/sleefsp.c, Boost Software License 1.0). The generic
 * builtin lowers to libm's exp10f, which errs by up to 3.88 ULP where OpenCL C
 * allows 3, and evaluates exp2 in double precision, in software on a device
 * without the D extension. This one errs by at most 1.01 ULP.
 *
 * Cody-Waite reduction by log10(2), a polynomial for (10^s - 1) / s on
 * [-log10(2)/2, log10(2)/2], then scaling by 2^q in two factors, as q reaches
 * beyond the normal exponents at both ends: a subnormal result is rounded once
 * and an overflow gives infinity. The fma that adds the leading 1 rounds once,
 * which SLEEF does with a double-float product and sum. */

#include "../templates.h"

static float vx_exp10f(float x) {
  /* 10^-50 rounds to +0 and 10^39 to infinity. */
  float t = fmin(fmax(x, -50.0f), 39.0f);
  int q = (int)rint(t * 0x1.a934f0p+1f);
  float fq = (float)q;
  float s = fma(fq, -0x1.344000p-2f, t);
  s = fma(fq, -0x1.3509f8p-18f, s);

  float u = 0x1.a6b54ep-3f;
  u = fma(u, s, 0x1.156534p-1f);
  u = fma(u, s, 0x1.2bd974p+0f);
  u = fma(u, s, 0x1.046f9cp+1f);
  u = fma(u, s, 0x1.53524ap+1f);
  u = fma(u, s, 0x1.26bb1cp+1f);
  u = fma(u, s, 1.0f);

  int q1 = q >> 1;
  u = u * as_float((q1 + 127) << 23) * as_float((q - q1 + 127) << 23);
  return isnan(x) ? x : u;
}

float _CL_OVERLOADABLE exp10(float a) { return vx_exp10f(a); }
IMPLEMENT_BUILTIN_V_V(exp10, float2, NAME1_2(vx_exp10f))
IMPLEMENT_BUILTIN_V_V(exp10, float3, NAME1_3(vx_exp10f))
IMPLEMENT_BUILTIN_V_V(exp10, float4, NAME1_4(vx_exp10f))
IMPLEMENT_BUILTIN_V_V(exp10, float8, NAME1_8(vx_exp10f))
IMPLEMENT_BUILTIN_V_V(exp10, float16, NAME1_16(vx_exp10f))

__IF_FP16(
half _CL_OVERLOADABLE exp10(half a) { return (half)vx_exp10f((float)a); }
IMPLEMENT_BUILTIN_V_V(exp10, half2, NAME1_2(exp10))
IMPLEMENT_BUILTIN_V_V(exp10, half3, NAME1_3(exp10))
IMPLEMENT_BUILTIN_V_V(exp10, half4, NAME1_4(exp10))
IMPLEMENT_BUILTIN_V_V(exp10, half8, NAME1_8(exp10))
IMPLEMENT_BUILTIN_V_V(exp10, half16, NAME1_16(exp10)))

__IF_FP64(
double _CL_OVERLOADABLE exp10(double a) { return __builtin_exp10(a); }
IMPLEMENT_BUILTIN_V_V(exp10, double2, NAME1_2(__builtin_exp10))
IMPLEMENT_BUILTIN_V_V(exp10, double3, NAME1_3(__builtin_exp10))
IMPLEMENT_BUILTIN_V_V(exp10, double4, NAME1_4(__builtin_exp10))
IMPLEMENT_BUILTIN_V_V(exp10, double8, NAME1_8(__builtin_exp10))
IMPLEMENT_BUILTIN_V_V(exp10, double16, NAME1_16(__builtin_exp10)))
