/* The f32 bodies of native_*, half_* and the relaxed tan, pow and powr on a
 * Vortex device with the TFU (VX_ISA_EXT_TFU): kernel-riscv{32,64}-tfu.bc,
 * through tfu_math.cl.
 *
 * Plain C over a few macros, so that a host program can evaluate the same
 * formulas against the TFU's bit-exact C model (vortex sw/common/tfu.cpp)
 * and sweep their error. The includer defines:
 *   VX_TFU(fn, x)       the TFU instruction: rcp, rsqrt, ex2, lg2, sinpi, cospi
 *   VX_FMA(a, b, c)     fused multiply-add
 *   VX_FABS(x)          |x|
 *   VX_AS_INT(x), VX_AS_FLOAT(i)   bit casts between float and int
 *   VX_FDIV_FAST(a, b)  a / b, on the TFU's rcp where the device allows it
 *   VX_FDIV_FAST_NORMAL(a, b)  the same for |b| in [2^-126, 2^126), or b = 0
 *   VX_LOG2(x), VX_SIN(x), VX_COS(x)   LLVM's log2, sin and cos, which it
 *                       lowers to the TFU with afn (the relaxed functions)
 * Products and sums must not be contracted: the error bounds below assume
 * every * and + rounds once.
 *
 * The TFU (vortex docs/designs/floating_point_unit.md §7.8): ex2 within 2 ULP
 * and lg2 within 2 ULP outside [0.5, 2], absolute 2^-22 inside; sinpi and
 * cospi absolute 2^-21. A subnormal input reads as zero.
 *
 * native_*: one TFU operation and a multiply, like CUDA's __expf, __logf,
 * __sinf (accuracy implementation-defined, OpenCL C §6.15.2).
 *
 * half_*: OpenCL bounds them by 8192 ULP, the sin/cos/tan family on
 * |x| <= 2^16 with a finite result beyond (CTS math_brute_force, FTZ allowed).
 * Two spots of the TFU fall outside that relative bound and are repaired:
 *   - lg2 near 1, where its absolute error is the whole result: ln(1 + u) as
 *     a series for |x - 1| < 2^-4;
 *   - sinpi near 0 and the argument x / pi for large x: Cody-Waite
 *     reduction by pi/2, the quadrant chosen by bit arithmetic, and the series
 *     r - r^3/6 for |r| < 2^-6.
 * Choices are made on bit patterns, never with an FP select, which Vortex
 * may turn into a divergent branch. */

#define VX_F_LOG2E    0x1.715476p+0f
#define VX_F_LOG2_10  0x1.a934f0p+1f
#define VX_F_LN2      0x1.62e430p-1f
#define VX_F_LOG10_2  0x1.344136p-2f
#define VX_F_LOG10_E  0x1.bcb7b2p-2f
#define VX_F_INV_PI   0x1.45f306p-2f
#define VX_F_2_OVER_PI 0x1.45f306p-1f
/* pi/2 = P1 + P2 + P3. P1 has 24 bits and k < 2^22, so x - k * P1 is exact
 * in an FMA (both are multiples of 2^-24 below |x| = 1, of ulp(x) above). */
#define VX_F_PIO2_1   0x1.921fb6p+0f
#define VX_F_PIO2_2  -0x1.777a5cp-25f
#define VX_F_PIO2_3  -0x1.ee59dap-50f
/* 1.5 * 2^23: adding it rounds a float below 2^22 to an integer, in the low
 * mantissa bits. */
#define VX_F_ROUNDER  0x1.8p23f

/* a where m is all ones, else b; m is 0 or -1. */
static inline float vx_tfu_pick(int m, float a, float b) {
  return VX_AS_FLOAT((VX_AS_INT(a) & m) | (VX_AS_INT(b) & ~m));
}

/* -1 where |x| < limit (limit a positive float), else 0. */
static inline int vx_tfu_below(float x, float limit) {
  return -(int)((unsigned)(VX_AS_INT(x) & 0x7fffffff)
                < (unsigned)VX_AS_INT(limit));
}

/* ---- native_* ------------------------------------------------------------ */

static inline float vx_native_exp2(float x) { return VX_TFU(ex2, x); }
static inline float vx_native_exp(float x) {
  return VX_TFU(ex2, x * VX_F_LOG2E);
}
static inline float vx_native_exp10(float x) {
  return VX_TFU(ex2, x * VX_F_LOG2_10);
}
static inline float vx_native_log2(float x) { return VX_TFU(lg2, x); }
static inline float vx_native_log(float x) { return VX_TFU(lg2, x) * VX_F_LN2; }
static inline float vx_native_log10(float x) {
  return VX_TFU(lg2, x) * VX_F_LOG10_2;
}
static inline float vx_native_sin(float x) {
  return VX_TFU(sinpi, x * VX_F_INV_PI);
}
static inline float vx_native_cos(float x) {
  return VX_TFU(cospi, x * VX_F_INV_PI);
}
static inline float vx_native_tan(float x) {
  float t = x * VX_F_INV_PI;
  return VX_FDIV_FAST(VX_TFU(sinpi, t), VX_TFU(cospi, t));
}
/* CUDA's __powf: x < 0 gives NaN, as powr requires. */
static inline float vx_native_powr(float x, float y) {
  return VX_TFU(ex2, y * VX_TFU(lg2, x));
}

/* ---- half_* -------------------------------------------------------------- */

/* ln(1 + u) for |u| < 2^-4: relative error below u^6 / 7 < 2^-26. */
static inline float vx_tfu_log1p_series(float u) {
  float p = VX_FMA(u, -1.0f / 6.0f, 1.0f / 5.0f);
  p = VX_FMA(u, p, -0.25f);
  p = VX_FMA(u, p, 1.0f / 3.0f);
  p = VX_FMA(u, p, -0.5f);
  p = VX_FMA(u, p, 1.0f);
  return u * p;
}

/* log_b(x) = lg2(x) * c2, or ln(1 + u) * ce near 1. u = x - 1 is exact on
 * [0.5, 2] (Sterbenz). */
static inline float vx_half_logb(float x, float c2, float ce) {
  float u = x - 1.0f;
  return vx_tfu_pick(vx_tfu_below(u, 0x1p-4f),
                     vx_tfu_log1p_series(u) * ce, VX_TFU(lg2, x) * c2);
}

static inline float vx_half_log2(float x) {
  return vx_half_logb(x, 1.0f, VX_F_LOG2E);
}
static inline float vx_half_log(float x) {
  return vx_half_logb(x, VX_F_LN2, 1.0f);
}
static inline float vx_half_log10(float x) {
  return vx_half_logb(x, VX_F_LOG10_2, VX_F_LOG10_E);
}

/* 2^(y * log2 x); log2 x is relative to 2^-19 or better, so the exponent is
 * off by at most |y log2 x| * 2^-19 < 2^-12 where the result is finite. */
static inline float vx_half_powr(float x, float y) {
  return VX_TFU(ex2, y * vx_half_log2(x));
}

/* sin(x + q * pi/2), q in {0, 1}. x = k * pi/2 + r with |r| <= pi/4:
 * sin(x) = (-1)^(k/2) * (k even ? sin(r) : cos(r)). cos(r) is
 * sinpi(1/2 - |r|/pi), which stays at or above 0.7; sin(r) is sinpi(r/pi), or
 * r - r^3/6 where sinpi's absolute error would dominate. */
static inline float vx_half_sin_q(float x, int q) {
  /* The reduction holds below 2^22; beyond half_*'s domain of 2^16 a finite x
   * only needs a finite result, so it is computed at 0, and inf - inf keeps
   * sin(inf) a NaN. */
  x = vx_tfu_pick(~vx_tfu_below(x, 0x1p22f), x - x, x);
  float s = VX_FMA(x, VX_F_2_OVER_PI, VX_F_ROUNDER);
  float k = s - VX_F_ROUNDER;
  float r = VX_FMA(-k, VX_F_PIO2_1, x);
  r = VX_FMA(-k, VX_F_PIO2_2, r);
  r = VX_FMA(-k, VX_F_PIO2_3, r);
  int quad = VX_AS_INT(s) + q;
  int odd = -(quad & 1);
  float t = r * VX_F_INV_PI;
  float y = VX_TFU(sinpi, vx_tfu_pick(odd, 0.5f - VX_FABS(t), t));
  float r2 = r * r;
  float series = VX_FMA(r * r2, -1.0f / 6.0f, r);
  y = vx_tfu_pick(vx_tfu_below(r, 0x1p-6f) & ~odd, series, y);
  return VX_AS_FLOAT(VX_AS_INT(y) ^ (int)(((unsigned)quad & 2u) << 30));
}

static inline float vx_half_sin(float x) { return vx_half_sin_q(x, 0); }
static inline float vx_half_cos(float x) { return vx_half_sin_q(x, 1); }
static inline float vx_half_tan(float x) {
  return VX_FDIV_FAST(vx_half_sin_q(x, 0), vx_half_sin_q(x, 1));
}

/* ---- relaxed ------------------------------------------------------------- */

/* tan, powr and pow under -cl-unsafe-math-optimizations, by the derivations
 * OpenCL C gives for them there (unsafe math table): sin(x) / cos(x),
 * 2^(y * log2 x) and 2^(y * log2 |x|) with the sign of x for an odd y. Unlike
 * half_powr, powr and pow also take a subnormal x. */

/* cospi has no nonzero result below 2^-24, so the divide needs no scaling. */
static inline float __vx_relaxed_tan(float x) {
  return VX_FDIV_FAST_NORMAL(VX_SIN(x), VX_COS(x));
}

/* With VX_LOG2 alone, the absolute error of lg2 near 1 times a large y would
 * be unbounded. */
static inline float __vx_relaxed_powr(float x, float y) {
  float u = x - 1.0f;
  float l = vx_tfu_pick(vx_tfu_below(u, 0x1p-4f),
                        vx_tfu_log1p_series(u) * VX_F_LOG2E, VX_LOG2(x));
  return VX_TFU(ex2, y * l);
}

/* cospi(y) is -1 for an odd y and 1 for an even one. OpenCL leaves pow of
 * x < 0 undefined for any other y. */
static inline float __vx_relaxed_pow(float x, float y) {
  int sign = VX_AS_INT(x) & VX_AS_INT(VX_TFU(cospi, y)) & (int)0x80000000;
  return VX_AS_FLOAT(VX_AS_INT(__vx_relaxed_powr(VX_FABS(x), y)) | sign);
}
