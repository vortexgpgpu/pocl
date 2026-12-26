#=============================================================================
#   CMake build system files
#
#   Copyright (c) 2014-2018 pocl developers
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in
#   all copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
#   THE SOFTWARE.
#
#=============================================================================

include("bitcode_rules")

# Vortex's FPU computes on the x registers (Zfinx; Zdinx on RV64): there are
# no f registers, and the ABI is ilp32 / lp64. The library is bitcode, compiled
# with the program for the device's register count.
set(LLVM_TARGET_64 riscv64)
set(TARGET_MARCH_64 rv64ima_zdinx)
set(TARGET_ABI_64 lp64)

set(LLVM_TARGET_32 riscv32)
set(TARGET_MARCH_32 rv32ima_zfinx)
set(TARGET_ABI_32 ilp32)

set(KERNEL_SOURCES ${SOURCES_GENERIC})

foreach(FILE printf.c printf_base.c
             get_work_dim.c get_num_groups.c get_local_size.c get_global_offset.c get_global_size.c
             get_group_id.c get_local_id.c get_global_id.c
             get_linear_id.cl
             barrier.ll
             atomics.cl)
  list(REMOVE_ITEM KERNEL_SOURCES "${FILE}")
endforeach()

foreach(FILE workitems.c printf.c barrier.c atomics.c)
  list(REMOVE_ITEM KERNEL_SOURCES "${FILE}")
  list(APPEND KERNEL_SOURCES "vortex/${FILE}")
endforeach()

# libm entry points clang lowers to calls (no Vortex instruction backs them),
# so they must resolve inside the kernel bitcode library.
list(APPEND KERNEL_SOURCES "vortex/vxlibm.c")

# Single-precision exp and exp10 in float arithmetic instead of libm's
# double-based expf and exp10f, the latter beyond OpenCL C's 3 ULP.
foreach(FN exp exp10)
  list(REMOVE_ITEM KERNEL_SOURCES "${FN}.cl")
  list(APPEND KERNEL_SOURCES "vortex/${FN}.cl")
endforeach()

# sinpi, cospi and tanpi with an exact argument reduction; the generic ones
# exceed OpenCL C's error limits.
list(REMOVE_ITEM KERNEL_SOURCES "sinpi.cl" "cospi.cl" "tanpi.cl")
list(APPEND KERNEL_SOURCES "vortex/trigpi.cl")

# half_*: the generic list leaves them to each target.
foreach(FN cos divide exp exp2 exp10 log log2 log10 powr recip rsqrt sin sqrt tan)
  list(APPEND KERNEL_SOURCES "half_${FN}.cl")
endforeach()

# The generic list has no lgamma_r either.
list(APPEND KERNEL_SOURCES "vortex/lgamma_r.cl")

# wait_group_events must be a real work-group barrier here: a Vortex work-group
# spans multiple hardware warps, so the generic empty stub (sound only for the
# work-item-loop model) lets non-copying warps read the data early.
list(REMOVE_ITEM KERNEL_SOURCES "wait_group_events.cl")
list(APPEND KERNEL_SOURCES "vortex/wait_group_events.cl")

# OpenCL image builtins (software). read_image/write_image use Vortex-specific
# scalar implementations (vortex/*.cl): the generic pocl versions rely on OpenCL
# vector arithmetic, which the no-vector Vortex backend (+xvortex) cannot select.
# The get_image_* queries are scalar and reuse the generic sources. Sampling runs
# in software over the dev_image_t descriptor; no fixed-function TEX hardware is
# required. See the pocl_image_support proposal.
foreach(FILE vortex/read_image.cl vortex/write_image.cl
             get_image_width.cl get_image_height.cl get_image_depth.cl
             get_image_dim.cl get_image_array_size.cl
             get_image_channel_data_type.cl get_image_channel_order.cl)
  list(APPEND KERNEL_SOURCES "${FILE}")
endforeach()

# The library serves every build, including -cl-fp32-correctly-rounded-divide-sqrt
# ones, so its divides and sqrts must not carry clang's !fpmath relaxation.
set(KERNEL_CL_FLAGS "-Xclang" "-cl-std=CL${VORTEX_DEVICE_CL_STD}" "-D__OPENCL_C_VERSION__=${VORTEX_DEVICE_CL_VERSION}" "-Xclang" "-cl-ext=all" "-cl-fp32-correctly-rounded-divide-sqrt" ${KERNEL_CL_FLAGS})

set(LLC_FLAGS "")

# The TFU variant (kernel-riscv{32,64}-tfu.bc), which the driver loads on a
# device with the TFU (VX_ISA_EXT_TFU): built for xvortextfu, with the f32
# native_* and half_* functions, rsqrt and variants of the math functions for
# relaxed math (_cl_relaxed_*) on the TFU (tfu_math.cl). Their
# divides and reciprocal square roots call helpers that the driver puts on the
# TFU only where the device's rates allow it; square roots stay on the FPU.
# Everything else is the same source as the default library, which stays as it
# is.
if(VORTEX_LLVM_HAS_TFU)
  set(KERNEL_SOURCES_TFU ${KERNEL_SOURCES})
  foreach(FN exp exp2 exp10 log log2 log10 sin cos tan divide recip rsqrt powr)
    list(REMOVE_ITEM KERNEL_SOURCES_TFU "native_${FN}.cl" "half_${FN}.cl")
  endforeach()
  list(REMOVE_ITEM KERNEL_SOURCES_TFU "rsqrt.cl")
  list(APPEND KERNEL_SOURCES_TFU "vortex/tfu_math.cl")
  set(TFU_CLANG_FLAGS "-Xclang" "-target-feature" "-Xclang" "+xvortextfu")
endif()

set(DEVICE_CL_FLAGS "-D__OPENCL_VERSION__=${VORTEX_DEVICE_CL_VERSION}")
separate_arguments(VORTEX_DEVICE_EXTENSIONS)
foreach(EXT ${VORTEX_DEVICE_EXTENSIONS})
  set(DEVICE_CL_FLAGS "${DEVICE_CL_FLAGS} -D${EXT}")
endforeach()
separate_arguments(DEVICE_CL_FLAGS)

# Device-side Vortex SDK is consumed through per-XLEN install trees.
# Vortex builds are per-XLEN (one build dir per --xlen={32,64}), and
# each `make install` populates its own install tree containing the
# generated VX_types.h and the matching libvortex2.a. Point
# VORTEX_PATH_32 / VORTEX_PATH_64 at those install trees; each
# resolves to <path>/kernel/include for headers.

# Build 32-bit kernel bitcode if VORTEX_PATH_32 is set and valid.
if(DEFINED VORTEX_PATH_32 AND EXISTS "${VORTEX_PATH_32}/kernel/include")
    set(CLANG_FLAGS "-ffreestanding" "-target" "${LLVM_TARGET_32}-unknown-unknown-elf" "-march=${TARGET_MARCH_32}" "-mabi=${TARGET_ABI_32}" "-emit-llvm" "-DPOCL_DEVICE_ADDRESS_BITS=32" "-I${VORTEX_PATH_32}/kernel/include")
    make_kernel_bc(KERNEL_BC_32 "${LLVM_TARGET_32}" "VX32-BCs" 0 0 0 ${KERNEL_SOURCES})
    if(VORTEX_LLVM_HAS_TFU)
        list(APPEND CLANG_FLAGS ${TFU_CLANG_FLAGS})
        make_kernel_bc(KERNEL_BC_32_TFU "${LLVM_TARGET_32}-tfu" "VX32-TFU-BCs" 0 0 0 ${KERNEL_SOURCES_TFU})
        add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/VX32-TFU-BCs/tfu_math.cl.bc"
                           APPEND DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tfu_math.h")
    endif()
else()
    message(STATUS "Skipping Vortex riscv32 kernel build: set -DVORTEX_PATH_32=<rv32-install-root> to enable")
endif()

# Build 64-bit kernel bitcode if VORTEX_PATH_64 is set and valid.
if(DEFINED VORTEX_PATH_64 AND EXISTS "${VORTEX_PATH_64}/kernel/include")
    set(CLANG_FLAGS "-ffreestanding" "-target" "${LLVM_TARGET_64}-unknown-unknown-elf" "-march=${TARGET_MARCH_64}" "-mabi=${TARGET_ABI_64}" "-emit-llvm" "-DPOCL_DEVICE_ADDRESS_BITS=64" "-I${VORTEX_PATH_64}/kernel/include")
    make_kernel_bc(KERNEL_BC_64 "${LLVM_TARGET_64}" "VX64-BCs" 0 0 0 ${KERNEL_SOURCES})
    if(VORTEX_LLVM_HAS_TFU)
        list(APPEND CLANG_FLAGS ${TFU_CLANG_FLAGS})
        make_kernel_bc(KERNEL_BC_64_TFU "${LLVM_TARGET_64}-tfu" "VX64-TFU-BCs" 0 0 0 ${KERNEL_SOURCES_TFU})
        add_custom_command(OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/VX64-TFU-BCs/tfu_math.cl.bc"
                           APPEND DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/tfu_math.h")
    endif()
else()
    message(STATUS "Skipping Vortex riscv64 kernel build: set -DVORTEX_PATH_64=<rv64-install-root> to enable")
endif()

set(KERNEL_BC_INSTALL_LIST)

if(KERNEL_BC_32)
    message(STATUS "${LLVM_TARGET_32} Kernel BC: ${KERNEL_BC_32}")
    list(APPEND KERNEL_BC_LIST "${KERNEL_BC_32}")
    add_custom_target("kernel_${LLVM_TARGET_32}" DEPENDS ${KERNEL_BC_32})
    list(APPEND KERNEL_TARGET_LIST "kernel_${LLVM_TARGET_32}")
    list(APPEND KERNEL_BC_INSTALL_LIST "${KERNEL_BC_32}")
    if(KERNEL_BC_32_TFU)
        list(APPEND KERNEL_BC_LIST "${KERNEL_BC_32_TFU}")
        list(APPEND KERNEL_BC_INSTALL_LIST "${KERNEL_BC_32_TFU}")
        add_custom_target("kernel_${LLVM_TARGET_32}-tfu" DEPENDS ${KERNEL_BC_32_TFU})
        list(APPEND KERNEL_TARGET_LIST "kernel_${LLVM_TARGET_32}-tfu")
    endif()
endif()

if(KERNEL_BC_64)
    message(STATUS "${LLVM_TARGET_64} Kernel BC: ${KERNEL_BC_64}")
    list(APPEND KERNEL_BC_LIST "${KERNEL_BC_64}")
    add_custom_target("kernel_${LLVM_TARGET_64}" DEPENDS ${KERNEL_BC_64})
    list(APPEND KERNEL_TARGET_LIST "kernel_${LLVM_TARGET_64}")
    list(APPEND KERNEL_BC_INSTALL_LIST "${KERNEL_BC_64}")
    if(KERNEL_BC_64_TFU)
        list(APPEND KERNEL_BC_LIST "${KERNEL_BC_64_TFU}")
        list(APPEND KERNEL_BC_INSTALL_LIST "${KERNEL_BC_64_TFU}")
        add_custom_target("kernel_${LLVM_TARGET_64}-tfu" DEPENDS ${KERNEL_BC_64_TFU})
        list(APPEND KERNEL_TARGET_LIST "kernel_${LLVM_TARGET_64}-tfu")
    endif()
endif()

set(KERNEL_BC_LIST "${KERNEL_BC_LIST}" PARENT_SCOPE)
set(KERNEL_TARGET_LIST "${KERNEL_TARGET_LIST}" PARENT_SCOPE)

if(KERNEL_BC_INSTALL_LIST)
    install(FILES ${KERNEL_BC_INSTALL_LIST} DESTINATION "${POCL_INSTALL_PRIVATE_DATADIR}" COMPONENT "lib")
endif()
