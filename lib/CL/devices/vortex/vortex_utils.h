#ifndef VORTEX_UTILS_H
#define VORTEX_UTILS_H

#include "config.h"

#ifdef __cplusplus
extern "C" {
#endif

void remove_extension(char* filename);

/* module_slot: index of this program within its device context. Slot 0 links
 * at the default STARTUP_ADDR; slot N>0 is shifted so multiple co-resident
 * programs (e.g. hybridsort's bucketsort + mergesort) get non-overlapping
 * device code regions. base_cflags, or NULL, goes before POCL_VORTEX_CFLAGS
 * (the device's defaults, which the variable may override); extra_cflags, or
 * NULL, is appended to it (target features); recip_estimates, or NULL, is the
 * "reciprocal-estimates" attribute (the -mrecip= equivalent) every function of
 * the program gets. */
int compile_vortex_program(char* sz_program_vxbin, void* llvm_module,
                           unsigned module_slot, const char* base_cflags,
                           const char* extra_cflags,
                           const char* recip_estimates);

/* On a TFU device, before the kernel library is inlined: puts the program's
 * fast-math math-builtin calls and the library's divide / rsqrt helpers
 * on the TFU as far as its rcp (rcp_fast) and rsqrt (rsqrt_fast) rates allow. */
void vortex_tfu_lower(void* llvm_module, int rcp_fast, int rsqrt_fast);

/* Non-zero if the program needs the RISC-V 'A' extension (LLVM atomics, or the
 * kernel library's inline amo/lr/sc asm, which -march cannot reject). The device
 * capability check lives in pocl_vortex_post_build_program. */
int vortex_module_uses_atomics(void* llvm_module);

/* Debug aid: llvm::verifyModule wrapper; returns non-zero and logs when the
 * module is invalid. tag names the call site in the log. */
int vortex_verify_module(void* llvm_module, const char* tag);

#ifdef __cplusplus
}
#endif

#endif