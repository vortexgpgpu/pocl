/* native_*, half_*, rsqrt and the relaxed math functions for the TFU variant of
 * the Vortex kernel library (kernel-riscv{32,64}-tfu.bc, loaded on a device
 * with VX_ISA_EXT_TFU).
 *
 * f32 runs the formulas of tfu_math.h on the TFU. A divide or reciprocal
 * square root calls one of the __vx_*_fast helpers below, whose IEEE body the
 * driver replaces with the TFU's rcp or rsqrt where the device's rates allow
 * it (vortex_utils.cc, vortex_tfu_lower). Square roots stay on the FPU:
 * rcp(rsqrt(x)) takes two TFU operations, and a TFU at the FPU's rate would
 * run it at half the rate of fsqrt.s. half and double keep the default
 * library's definitions. */

#include "../templates.h"

/* tfu_math.h's error bounds assume no contraction. */
#pragma OPENCL FP_CONTRACT OFF

/* Kept out of line until the driver has rewritten them (the library is built
 * at -O0, and run_passes inlines it later). */
float __vx_fdiv_fast (float a, float b) { return a / b; }
float __vx_fdiv_fast_normal (float a, float b) { return a / b; }
float __vx_rsqrt_fast (float x) { return 1.0f / __builtin_sqrtf (x); }

#define VX_TFU(fn, x) __builtin_riscv_vx_tfu_##fn##f (x)
#define VX_FMA(a, b, c) __builtin_fmaf ((a), (b), (c))
#define VX_FABS(x) __builtin_fabsf (x)
#define VX_AS_INT(x) as_int (x)
#define VX_AS_FLOAT(i) as_float (i)
#define VX_FDIV_FAST(a, b) __vx_fdiv_fast ((a), (b))
#define VX_FDIV_FAST_NORMAL(a, b) __vx_fdiv_fast_normal ((a), (b))
#define VX_LOG2(x) __builtin_log2f (x)
#define VX_SIN(x) __builtin_sinf (x)
#define VX_COS(x) __builtin_cosf (x)

#include "tfu_math.h"

static inline float vx_recip_fast (float x) { return __vx_fdiv_fast (1.0f, x); }

/* NAME over float and its vectors from the scalar SFN; half and double from
 * the default library's expression EXPR. */
#define VX_TFU_F_F(NAME, SFN, EXPR)                                           \
  __IF_FP16 (IMPLEMENT_EXPR_F_F (NAME, EXPR, half, half)                      \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, half2, half)                     \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, half3, half)                     \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, half4, half)                     \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, half8, half)                     \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, half16, half))                   \
  float _CL_OVERLOADABLE NAME (float a) { return SFN (a); }                   \
  float2 _CL_OVERLOADABLE NAME (float2 a)                                     \
  {                                                                           \
    return (float2)(NAME (a.lo), NAME (a.hi));                                \
  }                                                                           \
  float3 _CL_OVERLOADABLE NAME (float3 a)                                     \
  {                                                                           \
    return (float3)(NAME (a.s01), NAME (a.s2));                               \
  }                                                                           \
  float4 _CL_OVERLOADABLE NAME (float4 a)                                     \
  {                                                                           \
    return (float4)(NAME (a.lo), NAME (a.hi));                                \
  }                                                                           \
  float8 _CL_OVERLOADABLE NAME (float8 a)                                     \
  {                                                                           \
    return (float8)(NAME (a.lo), NAME (a.hi));                                \
  }                                                                           \
  float16 _CL_OVERLOADABLE NAME (float16 a)                                   \
  {                                                                           \
    return (float16)(NAME (a.lo), NAME (a.hi));                               \
  }                                                                           \
  __IF_FP64 (IMPLEMENT_EXPR_F_F (NAME, EXPR, double, double)                  \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, double2, double)                 \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, double3, double)                 \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, double4, double)                 \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, double8, double)                 \
             IMPLEMENT_EXPR_F_F (NAME, EXPR, double16, double))

#define VX_TFU_F_FF(NAME, SFN, EXPR)                                          \
  __IF_FP16 (IMPLEMENT_EXPR_F_FF (NAME, EXPR, half, half, short)              \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, half2, half, short2)            \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, half3, half, short3)            \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, half4, half, short4)            \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, half8, half, short8)            \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, half16, half, short16))         \
  float _CL_OVERLOADABLE NAME (float a, float b) { return SFN (a, b); }       \
  float2 _CL_OVERLOADABLE NAME (float2 a, float2 b)                           \
  {                                                                           \
    return (float2)(NAME (a.lo, b.lo), NAME (a.hi, b.hi));                    \
  }                                                                           \
  float3 _CL_OVERLOADABLE NAME (float3 a, float3 b)                           \
  {                                                                           \
    return (float3)(NAME (a.s01, b.s01), NAME (a.s2, b.s2));                  \
  }                                                                           \
  float4 _CL_OVERLOADABLE NAME (float4 a, float4 b)                           \
  {                                                                           \
    return (float4)(NAME (a.lo, b.lo), NAME (a.hi, b.hi));                    \
  }                                                                           \
  float8 _CL_OVERLOADABLE NAME (float8 a, float8 b)                           \
  {                                                                           \
    return (float8)(NAME (a.lo, b.lo), NAME (a.hi, b.hi));                    \
  }                                                                           \
  float16 _CL_OVERLOADABLE NAME (float16 a, float16 b)                        \
  {                                                                           \
    return (float16)(NAME (a.lo, b.lo), NAME (a.hi, b.hi));                   \
  }                                                                           \
  __IF_FP64 (IMPLEMENT_EXPR_F_FF (NAME, EXPR, double, double, long)           \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, double2, double, long2)         \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, double3, double, long3)         \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, double4, double, long4)         \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, double8, double, long8)         \
             IMPLEMENT_EXPR_F_FF (NAME, EXPR, double16, double, long16))

VX_TFU_F_F (native_exp, vx_native_exp, exp (a))
VX_TFU_F_F (native_exp2, vx_native_exp2, exp2 (a))
VX_TFU_F_F (native_exp10, vx_native_exp10, exp10 (a))
VX_TFU_F_F (native_log, vx_native_log, log (a))
VX_TFU_F_F (native_log2, vx_native_log2, log2 (a))
VX_TFU_F_F (native_log10, vx_native_log10, log10 (a))
VX_TFU_F_F (native_sin, vx_native_sin, sin (a))
VX_TFU_F_F (native_cos, vx_native_cos, cos (a))
VX_TFU_F_F (native_tan, vx_native_tan, tan (a))
VX_TFU_F_F (native_recip, vx_recip_fast, (stype)1 / a)
VX_TFU_F_F (native_rsqrt, __vx_rsqrt_fast, rsqrt (a))
VX_TFU_F_FF (native_divide, __vx_fdiv_fast, a / b)
VX_TFU_F_FF (native_powr, vx_native_powr, powr (a, b))

/* half_exp, half_exp2, half_exp10: the native forms are within 8192 ULP (the
 * reduced argument x * log2(b) costs at most |x log2 b| * 2^-24 * ln2). */
VX_TFU_F_F (half_exp, vx_native_exp, exp (a))
VX_TFU_F_F (half_exp2, vx_native_exp2, exp2 (a))
VX_TFU_F_F (half_exp10, vx_native_exp10, exp10 (a))
VX_TFU_F_F (half_log, vx_half_log, log (a))
VX_TFU_F_F (half_log2, vx_half_log2, log2 (a))
VX_TFU_F_F (half_log10, vx_half_log10, log10 (a))
VX_TFU_F_F (half_sin, vx_half_sin, sin (a))
VX_TFU_F_F (half_cos, vx_half_cos, cos (a))
VX_TFU_F_F (half_tan, vx_half_tan, tan (a))
VX_TFU_F_F (half_recip, vx_recip_fast, (stype)1 / a)
VX_TFU_F_F (half_rsqrt, __vx_rsqrt_fast, rsqrt (a))
VX_TFU_F_FF (half_divide, __vx_fdiv_fast, a / b)
VX_TFU_F_FF (half_powr, vx_half_powr, powr (a, b))

/* rsqrt is 2 ULP (OpenCL C Table 65): the TFU's, with its subnormal prescale,
 * is 1.257. */
static inline float vx_rsqrt_default (float x) { return __vx_rsqrt_fast (x); }
VX_TFU_F_F (rsqrt, vx_rsqrt_default, (stype)1 / sqrt (a))

/* The f32 math functions under -cl-unsafe-math-optimizations and
 * -cl-fast-relaxed-math: the linker redirects a relaxed call of NAME to
 * _cl_relaxed_NAME (linker.cpp, redirectRelaxedMath), and the driver lets LLVM
 * lower the math builtins inside to the TFU (vortex_tfu_lower). A scalar call
 * needs a variant only where LLVM has no TFU lowering for NAME; the driver
 * makes the others an LLVM intrinsic. */
#define VX_RELAXED_V_V(NAME, SFN)                                             \
  IMPLEMENT_BUILTIN_V_V (_cl_relaxed_##NAME, float2, NAME1_2 (SFN))           \
  IMPLEMENT_BUILTIN_V_V (_cl_relaxed_##NAME, float3, NAME1_3 (SFN))           \
  IMPLEMENT_BUILTIN_V_V (_cl_relaxed_##NAME, float4, NAME1_4 (SFN))           \
  IMPLEMENT_BUILTIN_V_V (_cl_relaxed_##NAME, float8, NAME1_8 (SFN))           \
  IMPLEMENT_BUILTIN_V_V (_cl_relaxed_##NAME, float16, NAME1_16 (SFN))

#define VX_RELAXED_F_FF(NAME, SFN)                                            \
  IMPLEMENT_BUILTIN_V_VV (_cl_relaxed_##NAME, float, SFN (a, b))              \
  IMPLEMENT_BUILTIN_V_VV (_cl_relaxed_##NAME, float2, NAME2_2 (SFN))          \
  IMPLEMENT_BUILTIN_V_VV (_cl_relaxed_##NAME, float3, NAME2_3 (SFN))          \
  IMPLEMENT_BUILTIN_V_VV (_cl_relaxed_##NAME, float4, NAME2_4 (SFN))          \
  IMPLEMENT_BUILTIN_V_VV (_cl_relaxed_##NAME, float8, NAME2_8 (SFN))          \
  IMPLEMENT_BUILTIN_V_VV (_cl_relaxed_##NAME, float16, NAME2_16 (SFN))

VX_RELAXED_V_V (exp, __builtin_expf)
VX_RELAXED_V_V (exp2, __builtin_exp2f)
VX_RELAXED_V_V (exp10, __builtin_exp10f)
VX_RELAXED_V_V (log, __builtin_logf)
VX_RELAXED_V_V (log2, __builtin_log2f)
VX_RELAXED_V_V (log10, __builtin_log10f)
VX_RELAXED_V_V (sin, __builtin_sinf)
VX_RELAXED_V_V (cos, __builtin_cosf)
VX_RELAXED_V_V (tanh, __builtin_tanhf)
IMPLEMENT_BUILTIN_V_V (_cl_relaxed_tan, float, __vx_relaxed_tan (a))
VX_RELAXED_V_V (tan, __vx_relaxed_tan)
VX_RELAXED_F_FF (pow, __vx_relaxed_pow)
VX_RELAXED_F_FF (powr, __vx_relaxed_powr)
