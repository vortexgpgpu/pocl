/* lgamma_r for float and double, from the device libm's reentrant lgamma. */

#include "../templates.h"

float __vx_lgammaf_r (float x, __private int *sign) __asm__ ("lgammaf_r");

float _CL_OVERLOADABLE
lgamma_r (float a, __private int *b)
{
  return __vx_lgammaf_r (a, b);
}
IMPLEMENT_BUILTIN_V_VPJ_ADDRSPACE (lgamma_r, float, int, __local)
IMPLEMENT_BUILTIN_V_VPJ_ADDRSPACE (lgamma_r, float, int, __global)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, float2, int2, int, int, lo, hi)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, float3, int3, int2, int, lo, s2)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, float4, int4, int2, int2, lo, hi)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, float8, int8, int4, int4, lo, hi)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, float16, int16, int8, int8, lo, hi)

#ifdef cl_khr_fp64
double __vx_lgamma_r (double x, __private int *sign) __asm__ ("lgamma_r");

double _CL_OVERLOADABLE
lgamma_r (double a, __private int *b)
{
  return __vx_lgamma_r (a, b);
}
IMPLEMENT_BUILTIN_V_VPJ_ADDRSPACE (lgamma_r, double, int, __local)
IMPLEMENT_BUILTIN_V_VPJ_ADDRSPACE (lgamma_r, double, int, __global)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, double2, int2, int, int, lo, hi)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, double3, int3, int2, int, lo, s2)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, double4, int4, int2, int2, lo, hi)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, double8, int8, int4, int4, lo, hi)
IMPLEMENT_BUILTIN_V_VPJ (lgamma_r, double16, int16, int8, int8, lo, hi)
#endif
