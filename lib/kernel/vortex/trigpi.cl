/* sinpi, cospi and tanpi with an exact argument reduction. The generic
 * versions evaluate sin(a * M_PI) and the like, whose rounded product takes the
 * result beyond OpenCL C's limits from |a| near 0.41 on, and leaves no correct
 * digit near the zeros.
 *
 * |x| = q / 2 + r with |r| <= 1/4 and an integer q, both exact, so that the
 * quadrant q mod 4 selects +-sin(pi r) or +-cos(pi r). f32 evaluates OCML's
 * polynomials (lib/kernel/ocml/src/sincospiredF.cl, University of Illinois Open
 * Source License) in float arithmetic; half goes through f32, and double calls
 * libm on the reduced argument.
 *
 * OpenCL C asks for a +0 from cospi at every half-integer and from sinpi at a
 * positive integer. Adding |x| * 0 turns the -0 of a negated zero into it, and
 * gives NaN for an infinity or a NaN. tanpi, the quotient of the two, then has
 * the signs of zero and infinity that the specification lists. */

#include "../templates.h"

/* From 2^24 on every f32 is an even integer. */
#define VX_REDUCE_F(x, q, r)                                                   \
  float ax = fabs(x);                                                          \
  float am = fmin(ax, 0x1p24f);                                                \
  int q = (int)rint(am + am);                                                  \
  float r = fma((float)q, -0.5f, am)

static inline float vx_sinpi_kernel(float r) {
  float t = r * r;
  float p = fma(t, 0x1.eb5482p-3f, -0x1.3e497cp-1f);
  p = fma(t, p, 0x1.468e6cp+1f);
  p = fma(t, p, -0x1.4abc1cp+2f);
  return fma(r, 0x1.921fb6p+1f, r * t * p);
}

static inline float vx_cospi_kernel(float r) {
  float t = r * r;
  float p = fma(t, 0x1.97ca88p-5f, 0x1.c85d3ap-3f);
  p = fma(t, p, -0x1.55a3b4p+0f);
  p = fma(t, p, 0x1.03c1a6p+2f);
  p = fma(t, p, -0x1.3bd3ccp+2f);
  return fma(t, p, 1.0f);
}

/* v with its sign flipped if bit 1 of q is set. The quadrants that negate are
 * 2 and 3 for sinpi, and 1 and 2 for cospi, which q + (q & 1) maps to bit 1. */
static inline float vx_flip(float v, int q) {
  return as_float(as_int(v) ^ ((q & 2) << 30));
}

static inline float vx_xor_sign(float v, float x) {
  return as_float(as_int(v) ^ (as_int(x) & (int)0x80000000));
}

static float vx_sinpif(float x) {
  VX_REDUCE_F(x, q, r);
  float s = vx_sinpi_kernel(r), c = vx_cospi_kernel(r);
  return vx_xor_sign(fma(ax, 0.0f, vx_flip(q & 1 ? c : s, q)), x);
}

static float vx_cospif(float x) {
  VX_REDUCE_F(x, q, r);
  float s = vx_sinpi_kernel(r), c = vx_cospi_kernel(r);
  return fma(ax, 0.0f, vx_flip(q & 1 ? s : c, q + (q & 1)));
}

static float vx_tanpif(float x) {
  VX_REDUCE_F(x, q, r);
  float s = vx_sinpi_kernel(r), c = vx_cospi_kernel(r);
  float n = fma(ax, 0.0f, vx_flip(q & 1 ? c : s, q));
  float d = fma(ax, 0.0f, vx_flip(q & 1 ? s : c, q + (q & 1)));
  return vx_xor_sign(n / d, x);
}

/* double: from 2^53 on every value is an even integer. |pi r| <= pi/4, so libm
 * needs no reduction of its own. r is NaN for an infinity or a NaN. */
#define VX_REDUCE_D(x, q, r)                                                   \
  double ax = fabs(x);                                                         \
  double am = fmin(ax, 0x1p53);                                                \
  double qd = rint(am + am);                                                   \
  int q = (int)((long)qd & 3);                                                 \
  double r = (am - 0.5 * qd) + (ax - ax)

#define VX_XOR_SIGN_D(v, x)                                                    \
  as_double(as_long(v) ^ (as_long(x) & (long)0x8000000000000000))

#define VX_PI_V_V(NAME)                                                        \
  float _CL_OVERLOADABLE NAME(float a) { return vx_##NAME##f(a); }             \
  IMPLEMENT_BUILTIN_V_V(NAME, float2, NAME1_2(vx_##NAME##f))                   \
  IMPLEMENT_BUILTIN_V_V(NAME, float3, NAME1_3(vx_##NAME##f))                   \
  IMPLEMENT_BUILTIN_V_V(NAME, float4, NAME1_4(vx_##NAME##f))                   \
  IMPLEMENT_BUILTIN_V_V(NAME, float8, NAME1_8(vx_##NAME##f))                   \
  IMPLEMENT_BUILTIN_V_V(NAME, float16, NAME1_16(vx_##NAME##f))                 \
  __IF_FP16(                                                                   \
  half _CL_OVERLOADABLE NAME(half a) { return (half)vx_##NAME##f((float)a); }  \
  IMPLEMENT_BUILTIN_V_V(NAME, half2, NAME1_2(NAME))                            \
  IMPLEMENT_BUILTIN_V_V(NAME, half3, NAME1_3(NAME))                            \
  IMPLEMENT_BUILTIN_V_V(NAME, half4, NAME1_4(NAME))                            \
  IMPLEMENT_BUILTIN_V_V(NAME, half8, NAME1_8(NAME))                            \
  IMPLEMENT_BUILTIN_V_V(NAME, half16, NAME1_16(NAME)))                         \
  __IF_FP64(                                                                   \
  double _CL_OVERLOADABLE NAME(double a) { return vx_##NAME(a); }              \
  IMPLEMENT_BUILTIN_V_V(NAME, double2, NAME1_2(vx_##NAME))                     \
  IMPLEMENT_BUILTIN_V_V(NAME, double3, NAME1_3(vx_##NAME))                     \
  IMPLEMENT_BUILTIN_V_V(NAME, double4, NAME1_4(vx_##NAME))                     \
  IMPLEMENT_BUILTIN_V_V(NAME, double8, NAME1_8(vx_##NAME))                     \
  IMPLEMENT_BUILTIN_V_V(NAME, double16, NAME1_16(vx_##NAME)))

__IF_FP64(
static double vx_sinpi(double x) {
  VX_REDUCE_D(x, q, r);
  double v = q & 1 ? __builtin_cos(M_PI * r) : __builtin_sin(M_PI * r);
  return VX_XOR_SIGN_D((q & 2 ? -v : v) + 0.0, x);
}

static double vx_cospi(double x) {
  VX_REDUCE_D(x, q, r);
  double v = q & 1 ? -__builtin_sin(M_PI * r) : __builtin_cos(M_PI * r);
  return (q & 2 ? -v : v) + 0.0;
}

static double vx_tanpi(double x) {
  VX_REDUCE_D(x, q, r);
  double v;
  if (r == 0.0) {
    v = q & 1 ? (double)INFINITY : 0.0;
    v = q & 2 ? -v : v;
  } else {
    v = __builtin_tan(M_PI * r);
    v = q & 1 ? -1.0 / v : v;
  }
  return VX_XOR_SIGN_D(v, x);
})

VX_PI_V_V(sinpi)
VX_PI_V_V(cospi)
VX_PI_V_V(tanpi)
