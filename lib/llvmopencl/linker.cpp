// Lightweight bitcode linker to replace llvm::Linker.
//
// Copyright (c) 2014 Kalle Raiskila
//               2016-2022 Pekka Jääskeläinen
//               2023-2024 Pekka Jääskeläinen / Intel Finland Oy
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

/* Lightweight bitcode linker to replace llvm::Linker. Unlike the LLVM default
   linker, this does not link in the entire given module, only the called
   functions are cloned from the input. This is to speed up the linking of the
   kernel lib which is so big, that it takes seconds to clone it,  even on
   top-of-the line current processors. */

#include <iostream>
#include <set>

#include "CompilerWarnings.h"
IGNORE_COMPILER_WARNING("-Wmaybe-uninitialized")
#include <llvm/ADT/Twine.h>
POP_COMPILER_DIAGS

IGNORE_COMPILER_WARNING("-Wunused-parameter")

#include "llvm/IR/DebugInfo.h"
#include "llvm/IR/DebugLoc.h"
#include <llvm/ADT/SmallSet.h>
#include <llvm/ADT/StringExtras.h>
#include <llvm/ADT/StringSet.h>
#include <llvm/ADT/StringSwitch.h>
#include <llvm/Demangle/Demangle.h>
#include <llvm/IR/DebugInfoMetadata.h>
#include <llvm/IR/Function.h>
#include <llvm/IR/GlobalValue.h>
#include <llvm/IR/IRBuilder.h>
#include <llvm/IR/InstIterator.h>
#include <llvm/IR/Instructions.h>
#include <llvm/IR/LegacyPassManager.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/Verifier.h>
#include <llvm/PassInfo.h>
#include <llvm/PassRegistry.h>
#include <llvm/Transforms/IPO/AlwaysInliner.h>
#include <llvm/Transforms/Utils/AMDGPUEmitPrintf.h>
#include <llvm/Transforms/Utils/ValueMapper.h>

#include "pocl_cl.h"
#include "pocl_llvm_api.h"

#include "Barrier.h"
#include "EmitPrintf.hh"
#include "KernelCompilerUtils.h"
#include "LLVMUtils.h"
#include "linker.h"
#include "pocl_spir.h"

using namespace llvm;

// #include <cstdio>
// #define DB_PRINT(...) fprintf(stderr, "linker:" __VA_ARGS__)
#define DB_PRINT(...)

namespace pocl {

// this whole class is only necessary for LLVM 14 and LLVM 15 with
// non-opaque-pointers; with opaque pointers it simply returns the same type
//
// The purpose is to remap "opencl.XYZ" opaque types when they're linked in from
// the builtin library. Without the remapping, the CloneFunctionInto will create
// a duplicate of the opaque type with the name "opencl.XYZ.number" but will not
// correct all of the instructions, resulting in broken bitcode.
// Note that this is mainly a problem with LLVM 14 and disabled optimization of
// the bitcode library; optimization at build time can almost completely remove
// the use of offending types, therefore the problem won't manifest.
// Newer LLVM versions don't use opaque types for OpenCL images/events etc.
class PoclTypeRemapper : public ValueMapTypeRemapper {
public:
  PoclTypeRemapper() {}
  virtual ~PoclTypeRemapper() {}

  virtual Type *remapType(Type *SrcTy) {
#ifndef LLVM_OPAQUE_POINTERS
    PointerType *PT = dyn_cast<PointerType>(SrcTy);
    if (PT) {
      auto PointedType = PT->getNonOpaquePointerElementType();
      Type *RemappedPT = remapType(PointedType);
      return PointerType::get(RemappedPT, PT->getAddressSpace());
    }
    if (!SrcTy->isStructTy())
      return SrcTy;
    StructType *ST = dyn_cast<StructType>(SrcTy);
    if (!ST->isOpaque())
      return SrcTy;
    if (!ST->hasName())
      return SrcTy;
    StringRef Name = ST->getName();
    // In theory, there could be >10 aliased names, but meh
    bool EndsWithDotNum = Name.size() > 2 && Name[Name.size() - 2] == '.' &&
                          isdigit(Name[Name.size() - 1]);
    if (Name.starts_with("opencl.") && EndsWithDotNum) {
      auto NameWithoutSuffix = Name.substr(0, Name.size() - 2);
      StructType *RetVal =
          StructType::getTypeByName(SrcTy->getContext(), NameWithoutSuffix);
      assert(RetVal);
      StringRef NewName = RetVal->getName();
      DB_PRINT("REMAPPING TYPE:   %s  TO:   %s\n", Name.data(), NewName.data());
      return RetVal;
    }
#endif
    return SrcTy;
  }
};

using ValueToSizeTMapTy = ValueMap<const Value *, size_t>;

// A workaround for issue #889. In some cases, functions seem
// to get multiple DISubprogram nodes attached. This causes
// the llvm::verifyModule to complain, and
// LLVM to segfault in some configurations (ARM, x86 in distro mode, ...)
// Erase the MD nodes if we detect the condition.
// TODO this needs further investigation & a proper fix
static bool removeDuplicateDbgInfo(Module *Mod) {

  bool Erased = false;

  for (Function &F : Mod->functions()) {

    bool EraseMdDbg = false;
    // Get the function metadata attachments.
    SmallVector<std::pair<unsigned, MDNode *>, 4> MDs;
    F.getAllMetadata(MDs);
    unsigned NumDebugAttachments = 0;

    for (const auto &I : MDs) {
      if (I.first == LLVMContext::MD_dbg) {
        if (isa<DISubprogram>(I.second)) {
          DISubprogram *DI = cast<DISubprogram>(I.second);
          if (!DI->isDistinct()) {
            EraseMdDbg = true;
          }
        }
      }
    }

    if (EraseMdDbg) {
      F.eraseMetadata(LLVMContext::MD_dbg);
      Erased = true;
    }
  }
  return Erased;
}

// fix mismatches between calling conv. This should not happen,
// but sometimes can, esp with SPIR(-V) input
static void fixCallingConv(llvm::Module *Mod, std::string &Log) {
#if LLVM_MAJOR > 18
  if (Mod->getTargetTriple().find("nvptx") != std::string::npos) {
    for (llvm::Module::iterator MI = Mod->begin(); MI != Mod->end(); ++MI) {
      llvm::Function *F = &*MI;
      if (F->isDeclaration())
        continue;

      if (!F->hasName())
        continue;
      if (F->getName().starts_with("printf"))
        continue;
      if (F->getName().starts_with("llvm."))
        continue;

      if (isKernelToProcess(*F))
        F->setCallingConv(llvm::CallingConv::PTX_Kernel);
      else
        F->setCallingConv(llvm::CallingConv::PTX_Device);
    }
  }
#endif

  for (llvm::Module::iterator MI = Mod->begin(); MI != Mod->end(); ++MI) {
    llvm::Function *F = &*MI;
    if (F->isDeclaration())
      continue;

    for (Function::iterator I = F->begin(), E = F->end(); I != E; ++I) {
      for (BasicBlock::iterator BI = I->begin(), BE = I->end(); BI != BE;
           ++BI) {
        Instruction *Instr = dyn_cast<Instruction>(BI);
        if (!llvm::isa<CallInst>(Instr))
          continue;
        CallInst *CallInstr = dyn_cast<CallInst>(Instr);
        Function *Callee = CallInstr->getCalledFunction();

        if ((Callee == nullptr) || Callee->isDeclaration())
          continue;
        // all functions should have name at this point
        assert(Callee->hasName());
        if (Callee->getName().starts_with("llvm."))
          continue;

        // Loosen the CC to the default one. It should be always the
        // preferred one to SPIR_FUNC at this stage.
        // note: this is necessary for working SPIR-V on Apple ARM64 target
        // note: must not change the SPIR_KERNEL CC because of MinLegalVecSize
        if (Callee->getCallingConv() == llvm::CallingConv::SPIR_FUNC ||
            CallInstr->getCallingConv() == llvm::CallingConv::SPIR_FUNC) {
          Callee->setCallingConv(llvm::CallingConv::C);
          CallInstr->setCallingConv(llvm::CallingConv::C);
        }

        // special handling for DebugInfo of SPIR-V from llvm-spirv translator
        if ((Callee->getName().starts_with("__anonymous_function")) &&
            (F->getCallingConv() == llvm::CallingConv::SPIR_KERNEL)) {
          // This is an SPIR-V entry point wrapper function: SPIR-V
          // translator generates these because OpenCL allows calling
          // kernels from kernels like they were device side functions
          // whereas SPIR-V entry points cannot call other entry points.
          std::string CalleeName("_spirv_wrapped_");
          CalleeName += F->getName().str();
          Callee->setName(CalleeName);

          // The SPIR-V translator loses the kernel's original DISubprogram
          // info, leaving it to the wrapper, thus even after inlining the
          // function to the kernel we do not get any debug info (LLVM checks
          // for DISubprogram for each function it generates the debug info
          // for). Just reuse the DISubprogram in the kernel here in that case.
          if (Callee->getSubprogram() != nullptr &&
            F->getSubprogram() == nullptr &&
            Callee->getSubprogram()->getName() == F->getName()) {
            F->setSubprogram(pocl::mimicDISubprogram(
              Callee->getSubprogram(), CalleeName, nullptr));
            CallInstr->setDebugLoc(llvm::DILocation::get(
              Callee->getContext(), Callee->getSubprogram()->getLine(), 0,
              F->getSubprogram(), nullptr, true));
          }
        }

        if (CallInstr->getCallingConv() != Callee->getCallingConv()) {
          std::string CalleeName, CallerName;
          assert(F->hasName());
          CallerName = F->getName().str();
          assert(Callee->hasName());
          CalleeName = Callee->getName().str();

          Log.append("Warning: CallingConv mismatch: \n Caller is: ");
          Log.append(CallerName);
          Log.append(" and Callee is: ");
          Log.append(CalleeName);
          Log.append("; fixing \n");
          CallInstr->setCallingConv(Callee->getCallingConv());
        }
      }
    }
  }
}

using SmallFunctionSet = llvm::SmallSet<llvm::Function *, 8>;

// Find all functions in the calltree of F, including declarations.
// Returns the list of Functions called in CalledFuncList,
// in depth-first order (to make cloning simpler);
// returns -1 on error (recursion), 0 on success
static int
find_called_functions(llvm::Function *F,
                      llvm::SmallVector<llvm::Function *> &CalledFuncList,
                      SmallFunctionSet &CallStack) {
  if (F->isDeclaration()) {
    DB_PRINT("it's a declaration, return\n");
    return 0;
  }

  CallStack.insert(F);

  assert(F->hasName());
  std::string FName = F->getName().str();

  for (auto &I : instructions(F)) {

    CallInst *CI = dyn_cast<CallInst>(&I);
    if (CI == nullptr)
      continue;

    llvm::Function *Callee = CI->getCalledFunction();
    // this happens with e.g. inline asm calls
    if (Callee == nullptr) {
      DB_PRINT("search: %s callee NULL\n", FName.c_str());
      continue;
    }

    assert(Callee->hasName());
    std::string CName = Callee->getName().str();

    if (CallStack.contains(Callee)) {
      DB_PRINT("Recursion detected: %s\n", CName.c_str());
      return -1;
    }
    DB_PRINT("Function %s calls %s\n", FName.c_str(), CName.c_str());

    auto It = std::find(CalledFuncList.begin(), CalledFuncList.end(), Callee);
    if (It != CalledFuncList.end()) {
      DB_PRINT("already contained in CalledList: %s\n", CName.c_str());
      continue;
    } else {
      DB_PRINT("function %s not seen before, recursing into it\n",
               CName.c_str());
      if (find_called_functions(Callee, CalledFuncList, CallStack))
        return -1;
      DB_PRINT("inserting %s into CalledList\n", CName.c_str());
      CalledFuncList.push_back(Callee);
    }
  }

  CallStack.erase(F);

  return 0;
}

// Copies one function from one module to another
// does not inspect it for callgraphs
static void CopyFunc(const llvm::StringRef Name, const llvm::Module *From,
                     llvm::Module *To, ValueToValueMapTy &VVMap,
                     PoclTypeRemapper *TypeMap) {

  llvm::Function *SrcFunc = From->getFunction(Name);
  // TODO: is this the linker error "not found", and not an assert?
  assert(SrcFunc && "Did not find function to copy in kernel library");
  llvm::Function *DstFunc = To->getFunction(Name);

  if (DstFunc == NULL) {
    DB_PRINT("   %s not found in destination module, creating\n", Name.data());
    DstFunc = Function::Create(cast<FunctionType>(SrcFunc->getValueType()),
                               SrcFunc->getLinkage(), SrcFunc->getName(), To);
    DstFunc->copyAttributesFrom(SrcFunc);
  } else if (DstFunc->size() > 0) {
    // We have already encountered and copied this function.
    return;
  }
  VVMap[SrcFunc] = DstFunc;

  Function::arg_iterator DstArgI = DstFunc->arg_begin();
  for (Function::const_arg_iterator SrcArgI = SrcFunc->arg_begin(),
                                    SrcArgE = SrcFunc->arg_end();
       SrcArgI != SrcArgE; ++SrcArgI) {
    DstArgI->setName(SrcArgI->getName());
    VVMap[&*SrcArgI] = &*DstArgI;
    ++DstArgI;
  }
  if (!SrcFunc->isDeclaration()) {
    SmallVector<ReturnInst *, 8> RI; // Ignore returns cloned.
    DB_PRINT("  cloning %s\n", Name.data());

    llvm::ClonedCodeInfo CodeInfo;
    CloneFunctionIntoAbs(DstFunc, SrcFunc, VVMap, RI,
                         false,     // same module
                         "",        // suffix
                         &CodeInfo, // codeInfo
                         TypeMap,   // type remapper
                         nullptr);  // materializer
  } else {
    DB_PRINT("  found %s, but its a declaration, do nothing\n", Name.data());
  }
}

/* Copy function F and all the functions in its call graph
 * that are defined in 'from', into 'to', adding the mappings to
 * 'vvm'.
 */
static int CopyFuncCallgraph(const llvm::StringRef FuncName,
                             const llvm::Module *From, llvm::Module *To,
                             ValueToValueMapTy &VVMap,
                             PoclTypeRemapper *TypeMapper) {
  llvm::Function *RootFunc = From->getFunction(FuncName);
  if (RootFunc == NULL) {
    return -1;
  }

  SmallFunctionSet CallStack;
  llvm::SmallVector<llvm::Function *> Callees;
  // error if recursion occurs
  if (find_called_functions(RootFunc, Callees, CallStack))
    return -2;

  DB_PRINT("copying function %s with callgraph\n", RootFunc->getName().data());

  // First copy the callees of func, then the function itself.
  for (auto F : Callees) {
    CopyFunc(F->getName(), From, To, VVMap, TypeMapper);
  }
  CopyFunc(FuncName, From, To, VVMap, TypeMapper);
  assert(To->getFunction(FuncName) != nullptr);

  return 0;
}

static int CopyFuncCallgraph(const llvm::StringRef FuncName,
                             const llvm::Module *From, llvm::Module *To,
                             ValueToValueMapTy &VVMap) {
#ifndef LLVM_OPAQUE_POINTERS
  PoclTypeRemapper TypeMapper;
  return CopyFuncCallgraph(FuncName, From, To, VVMap, &TypeMapper);
#else
  return CopyFuncCallgraph(FuncName, From, To, VVMap, nullptr);
#endif
}

/* Estimates the size of stack frame used by a function and all functions
 * it calls. Since OpenCL forbids recursion, we can error out if it happens.
 * The estimate should be the worst-case, since the code at this point
 * is not optimized at all, and the optimization should move some
 * variables to registers.
 */
static size_t estimateFunctionStackSize(llvm::Function *Func,
                                        const llvm::Module *Mod,
                                        std::vector<Function *> &CallChain,
                                        ValueToSizeTMapTy &StackSizesMap) {
  if (Func == nullptr)
    return 0;
  DB_PRINT("estimating function stack size of %s\n", Func->getName().data());
  size_t TotalSelfSize = 0;
  size_t TotalSubSize = 0;
  CallChain.push_back(Func);

  for (auto FIter = Func->begin(); FIter != Func->end(); FIter++) {
    for (auto BIter = FIter->begin(); BIter != FIter->end(); BIter++) {

      AllocaInst *AI = dyn_cast<AllocaInst>(BIter);
      if (AI) {
        auto AllocatedType = AI->getAllocatedType();
        const llvm::DataLayout &DL = Mod->getDataLayout();
#if LLVM_MAJOR > 15
        if (auto AllocaSize = AI->getAllocationSize(DL))
          TotalSelfSize += AllocaSize->getKnownMinValue();
#else
        if (auto AllocaSize = AI->getAllocationSizeInBits(DL))
          TotalSelfSize += AllocaSize->getKnownMinSize();
#endif
        continue;
      }

      CallInst *CI = dyn_cast<CallInst>(BIter);
      Function *Callee;
      if (CI && (Callee = CI->getCalledFunction())) {
        if (std::find(CallChain.begin(), CallChain.end(), Callee) !=
            CallChain.end()) {
          DB_PRINT("error: encountered recursion!\n");
          CallChain.pop_back();
          return 0;
        }

        auto It = StackSizesMap.find(Callee);
        if (It != StackSizesMap.end()) {
          TotalSubSize = std::max(It->second, TotalSubSize);
        } else {
          size_t SubSize =
              estimateFunctionStackSize(Callee, Mod, CallChain, StackSizesMap);
          StackSizesMap.insert(std::make_pair(Callee, SubSize));
          TotalSubSize = std::max(SubSize, TotalSubSize);
        }
      }
    }
  }

  size_t TotalSize = TotalSelfSize + TotalSubSize;
  CallChain.pop_back();
  StackSizesMap.insert(std::make_pair(Func, TotalSize));
  return TotalSize;
}

static void shared_copy(llvm::Module *program, const llvm::Module *lib,
                        std::string &log, ValueToValueMapTy &vvm) {

  llvm::Module::const_global_iterator gi,ge;

  // copy any aliases to program
  DB_PRINT("cloning the aliases:\n");
  llvm::Module::const_alias_iterator ai, ae;
  for (ai = lib->alias_begin(), ae = lib->alias_end(); ai != ae; ai++) {
    DB_PRINT(" %s\n", ai->getName().data());
    GlobalAlias *GA =
      GlobalAlias::create(
        ai->getType(), ai->getType()->getAddressSpace(), ai->getLinkage(),
        ai->getName(), NULL, program);

    GA->copyAttributesFrom(&*ai);
    vvm[&*ai]=GA;
  }

  // initialize the globals that were copied
  for (gi=lib->global_begin(), ge=lib->global_end();
       gi != ge;
       gi++) {
      GlobalVariable *GV=cast<GlobalVariable>(vvm[&*gi]);
      if (gi->hasInitializer())
        GV->setInitializer(MapValue(gi->getInitializer(), vvm));
  }

  // copy metadata
  DB_PRINT("cloning metadata:\n");
  llvm::Module::const_named_metadata_iterator mi,me;
  for (mi=lib->named_metadata_begin(), me=lib->named_metadata_end();
       mi != me; mi++) {
    const NamedMDNode &NMD = *mi;
    // This causes problems with NVidia, and is regenerated by pocl-ptx-gen
    // anyway.
    if (NMD.getName() == StringRef("nvvm.annotations"))
      continue;
    DB_PRINT(" %s:\n", NMD.getName().data());
    if (program->getNamedMetadata(NMD.getName())) {
      // Let's not overwrite existing metadata such as llvm.module.flags and
      // opencl.ocl.version.
      continue;
    }
    NamedMDNode *NewNMD = program->getOrInsertNamedMetadata(NMD.getName());
    for (unsigned i = 0, e = NMD.getNumOperands(); i != e; ++i)
      NewNMD->addOperand(MapMetadata(NMD.getOperand(i), vvm));
  }

  /* LLVM 1x complains about this being an invalid MDnode. */
  llvm::NamedMDNode *DebugCU = program->getNamedMetadata("llvm.dbg.cu");
  if (DebugCU && DebugCU->getNumOperands() == 0)
    program->eraseNamedMetadata(DebugCU);
}

// Special handling for the AS cast operators: They do not use
// type mangling, which complicates the implementation which
// can be called with pointer arguments with different AS based
// on compilation input (OpenCL C source vs SPIR-V).
//
// Here, we replace the calls directly with address
// space casts. This works for uniform address space targets (CPUs),
// while the disjoint AS targets can override the implementation
// as needed.
static bool convertAddrSpaceOperator(llvm::Function *Func, std::string &Log) {
  if (Func == nullptr) {
    return true;
  }

  if (!Func->isDeclaration()) {
    // If the builtin library provides an implementation, don't touch it
    return true;
  }

  for (auto *U : Func->users()) {
    if (llvm::CallInst *Call = dyn_cast<llvm::CallInst>(U)) {
      PointerType *ArgPT =
          dyn_cast<PointerType>(Call->getArgOperand(0)->getType());
      PointerType *RetPT =
          dyn_cast<PointerType>(Call->getFunctionType()->getReturnType());
      if (ArgPT == nullptr || RetPT == nullptr) {
        Log.append("Invalid use of operator __to_{local,global,private}");
        return false;
      }
      if (ArgPT->getAddressSpace() == RetPT->getAddressSpace()) {
        Value *V = Call->getArgOperand(0);
        Call->replaceAllUsesWith(V);
        Call->eraseFromParent();
      } else {
        llvm::AddrSpaceCastInst *AsCast = new llvm::AddrSpaceCastInst(
            Call->getArgOperand(0), Call->getFunctionType()->getReturnType(),
            Func->getName() + ".as_cast",
#if LLVM_MAJOR < 20
            Call);
#else
            Call->getIterator());
#endif
        Call->replaceAllUsesWith(AsCast);
        Call->eraseFromParent();
      }
    }
  }

  Func->eraseFromParent();
  return true;
}

/* Replace printf calls with generated bitcode that stores the format-string
 * and the arguments to a printf buffer. The replacement bitcode generated
 * by emitPrintfCall is:
 *
 * 1) get the format string length and argument sizes
 * 2) call pocl_printf_alloc_stub to allocate storage from device's printf buffer
 *    to allocate the size from 0)
 * 3) store the arguments using Store or Memcpy instructions
 * 4) optionally call pocl_flush_printf_buffer (if the device supports
 *    immediate flushing) to immediately print the buffer content
 *
 * At some point the host-side code in printf_buffer.c decodes
 * the printf buffer content and writes it to STDOUT.
 * Note that this gets rid of variadic arguments on the kernel side,
 * however, Clang still does printf() argument promotions when compiling
 * OpenCL C source code, and these promotions also depends on target device.
 * Currently this is solved by passing a bunch of flags here (from device
 * properties) to the emitPrintfCall, which stores them in the "control word"
 * in the printf buffer. The decoding code on the host side reads the flags
 * to know the promotions used for arguments. This could also be implemented
 * by storing each argument's size in the printf buffer, but that's TBD
*/
static void handleDeviceSidePrintf(
    llvm::Module *Program, const llvm::Module *Lib, std::string &Log,
    ValueToValueMapTy &vvm, cl_device_id ClDev) {

  // if a device supports immediate flush, a declaration must exist in the
  // the device's builtin library (the definition is on the host side in
  // libpocl)
  bool DeviceSupportsImmediateFlush =
      Lib->getFunction("pocl_flush_printf_buffer") != nullptr;

  PrintfCallFlags PFlags;
  PFlags.PrintfBufferAS = ClDev->global_as_id;
  PFlags.IsBuffered = true;
  PFlags.DontAlign = true;
  PFlags.FlushBuffer = DeviceSupportsImmediateFlush;
  PFlags.Pointers32Bit = ClDev->address_bits == 32;

  if (ClDev->type == CL_DEVICE_TYPE_CPU) {
    // for CPU, store constant format strings as simply a pointer
    // the original AMDGPU emitPrintfCall uses MD5 but that is
    // unnecessary complication for CPU devices
    PFlags.StorePtrInsteadOfMD5 = true;
    PFlags.AlwaysStoreFmtPtr = false;
  } else {
    // for non-CPU devices, always store the format string in the buffer,
    // even if it's a constant format string, since we cannot use pointers
    PFlags.StorePtrInsteadOfMD5 = false;
    PFlags.AlwaysStoreFmtPtr = true;
  }

  // C promotion of float -> double only if device supports double
  if (ClDev->double_fp_config == 0) {
    PFlags.ArgPromotionFP64 = false;
  }
  // big endian support is not implemented at all currently
  if (!ClDev->endian_little) {
    PFlags.IsBigEndian = true;
  }

  Function *CalledPrintf = Program->getFunction("printf");
  if (CalledPrintf) {

    Function *PrintfAlloc = Lib->getFunction("pocl_printf_alloc_stub");
    assert(PrintfAlloc != nullptr);
    CopyFuncCallgraph("pocl_printf_alloc_stub", Lib, Program, vvm);
    CopyFuncCallgraph("pocl_printf_alloc", Lib, Program, vvm);
    if (DeviceSupportsImmediateFlush)
      CopyFuncCallgraph("pocl_flush_printf_buffer", Lib, Program, vvm);

    std::set<CallInst *> Calls;
    for (auto U : CalledPrintf->users()) {
      CallInst *CI = dyn_cast<CallInst>(U);
      if (CI == nullptr)
        continue;
      if (CI->getCalledFunction() == nullptr)
        continue;
      if (CI->getCalledFunction() != CalledPrintf)
        continue;
      Calls.insert(CI);
    }

    for (CallInst *C : Calls) {
      llvm::IRBuilder<> Builder(C);
      llvm::SmallVector<llvm::Value *> Args(C->arg_begin(), C->arg_end());
      Value *Replacement = pocl::emitPrintfCall(Builder, Args, PFlags);
      C->replaceAllUsesWith(Replacement);
    }

    for (CallInst *C : Calls) {
      C->eraseFromParent();
    }

    if (CalledPrintf->getNumUses() == 0)
      CalledPrintf->eraseFromParent();
  }
}

static void replaceIntrinsics(llvm::Module *Program, const llvm::Module *Lib,
                              ValueToValueMapTy &vvm, cl_device_id ClDev) {
  llvm_intrin_replace_fn IntrinRepl = ClDev->llvm_intrin_replace;
  if (IntrinRepl == nullptr)
    return;
  std::map<Function *, Function *> EraseMap;
  llvm::Module::iterator FI, FE;
  StringRef LlvmIntrins("llvm.");
  for (FI = Program->begin(), FE = Program->end(); FI != FE; FI++) {
    if (FI->isDeclaration()) {
      if (FI->hasName() && FI->getName().starts_with(LlvmIntrins)) {
        const char *ReplacementName =
            IntrinRepl(FI->getName().data(), FI->getName().size());
        if (ReplacementName) {
          CopyFuncCallgraph(ReplacementName, Lib, Program, vvm);
          Function *Repl = Program->getFunction(ReplacementName);
          assert(Repl);
          EraseMap[&*FI] = Repl;
          continue;
        }
      }
    }
  }

  for (auto It : EraseMap) {
    llvm::Function *Intrin = It.first;
    llvm::Function *Repl = It.second;
    Intrin->replaceAllUsesWith(Repl);
    Intrin->eraseFromParent();
  }
}

static bool isFinalLinkFunction(cl_device_id ClDev, llvm::StringRef Name) {
  const char **Func = ClDev->final_link_functions;
  for (; Func != nullptr && *Func != nullptr; ++Func)
    if (Name == *Func)
      return true;
  return false;
}

// One parameter of a mangled OpenCL builtin.
struct BuiltinParam {
  std::string Type; // without const, volatile and, for a pointer, its AS
  bool IsPointer = false;
  unsigned AS = SPIR_ADDRESS_SPACE_PRIVATE;
};

// Parses the parameters of the builtin Name. Address spaces are mangled as
// numbers in SPIR names (PU3AS4f) and by name in a kernel library compiled for
// a target with a single address space (PU9CLprivatef).
static bool parseBuiltinParams(llvm::StringRef Name,
                               llvm::SmallVectorImpl<BuiltinParam> &Params) {
  std::string Demangled = llvm::demangle(Name);
  llvm::StringRef List(Demangled);
  size_t Open = List.find('(');
  if (Open == llvm::StringRef::npos || !List.consume_back(")"))
    return false;
  llvm::SmallVector<llvm::StringRef> Types;
  List.drop_front(Open + 1).split(Types, ", ");
  for (llvm::StringRef Type : Types) {
    BuiltinParam Param;
    Param.IsPointer = Type.consume_back("*");
    llvm::SmallVector<llvm::StringRef> Words;
    Type.split(Words, ' ');
    if (Param.IsPointer) {
      unsigned AS = llvm::StringSwitch<unsigned>(Words.back())
                        .Cases("AS1", "CLglobal", SPIR_ADDRESS_SPACE_GLOBAL)
                        .Cases("AS2", "CLconstant", SPIR_ADDRESS_SPACE_CONSTANT)
                        .Cases("AS3", "CLlocal", SPIR_ADDRESS_SPACE_LOCAL)
                        .Cases("AS4", "CLgeneric", SPIR_ADDRESS_SPACE_GENERIC)
                        .Case("CLprivate", SPIR_ADDRESS_SPACE_PRIVATE)
                        .Default(~0U);
      if (AS != ~0U) {
        Param.AS = AS;
        Words.pop_back();
      }
    }
    llvm::erase_if(Words, [](llvm::StringRef W) {
      return W == "const" || W == "volatile";
    });
    Param.Type = llvm::join(Words, " ");
    Params.push_back(Param);
  }
  return true;
}

// How a vector of SPIR-V input travels in the library's function, which clang
// compiled for the target's C ABI.
enum class VectorABI {
  None,    // not at all: the types do not correspond
  Direct,  // as itself
  Integer, // in the low bytes of an integer
  Memory   // through a pointer to it
};

static VectorABI getVectorABI(llvm::Type *Ty, llvm::Type *LibTy,
                              const llvm::DataLayout &DL) {
  if (Ty == LibTy)
    return VectorABI::Direct;
  if (!Ty->isVectorTy())
    return VectorABI::None;
  if (LibTy->isPointerTy() && LibTy->getPointerAddressSpace() == 0)
    return VectorABI::Memory;
  if (LibTy->isIntegerTy() &&
      DL.getTypeStoreSize(Ty) <= DL.getTypeStoreSize(LibTy))
    return VectorABI::Integer;
  return VectorABI::None;
}

static VectorABI getReturnABI(llvm::Type *Ty, const llvm::Function &Def,
                              const llvm::DataLayout &DL) {
  if (!Def.hasStructRetAttr())
    return getVectorABI(Ty, Def.getReturnType(), DL);
  return Def.getParamStructRetType(0) == Ty ? VectorABI::Memory
                                            : VectorABI::None;
}

// The pointee of vloadn or vstoren, which is the element type of the vector it
// returns or stores, or "" for any other builtin. Signedness does not matter.
static llvm::StringRef getVloadstorePointee(const llvm::Function *F,
                                            llvm::StringRef Prefix) {
  llvm::Type *Ty = nullptr;
  llvm::StringRef Name = Prefix.substr(Prefix.find("_cl_"));
  if (Name.consume_front("_cl_vload"))
    Ty = F->getReturnType();
  else if (Name.consume_front("_cl_vstore"))
    Ty = F->getArg(0)->getType();
  if (Ty == nullptr || !Ty->isVectorTy() || !llvm::all_of(Name, llvm::isDigit))
    return "";
  Ty = Ty->getScalarType();
  if (Ty->isFloatTy())
    return "float";
  if (Ty->isDoubleTy())
    return "double";
  if (Ty->isHalfTy())
    return "half";
  switch (Ty->getIntegerBitWidth()) {
  case 8:
    return "char";
  case 16:
    return "short";
  case 32:
    return "int";
  default:
    return "long";
  }
}

// Finds the library's definition of the builtin that SPIR-V input declares as
// F, whose mangled name is Prefix (_Z10_cl_sincos) plus its parameters. Those
// may differ from the library's in how a vector is passed, and in pointers:
//   - the address space, which the two names spell differently. A generic
//     pointer matches any overload if the library has no generic one;
//   - the pointee. SPV_KHR_untyped_pointers has none to give, and the SPIR-V
//     reader then mangles it as char. The library knows the pointee, unless it
//     has overloads that differ only in it: then there is no telling which one
//     was called, and F stays undefined.
// The library's pointers must be in address space 0, to which any pointer can
// be cast.
static const llvm::Function *findBuiltinByParams(const llvm::Function *F,
                                                 llvm::StringRef Prefix,
                                                 const llvm::Module *Lib) {
  llvm::SmallVector<BuiltinParam> Params;
  if (!parseBuiltinParams(F->getName(), Params) ||
      Params.size() != F->arg_size())
    return nullptr;
  llvm::StringRef Pointee = getVloadstorePointee(F, Prefix);
  for (BuiltinParam &Param : Params)
    if (Param.IsPointer && !Pointee.empty())
      Param.Type = Pointee.str();
  bool AnyPointee = Pointee.empty();

  const llvm::DataLayout &DL = Lib->getDataLayout();
  const llvm::Function *Best = nullptr;
  llvm::SmallVector<BuiltinParam> BestParams;
  unsigned BestInexact = ~0U;
  for (const llvm::Function &Def : *Lib) {
    llvm::SmallVector<BuiltinParam> DefParams;
    if (Def.isDeclaration() || !Def.getName().starts_with(Prefix))
      continue;
    unsigned FirstArg = Def.hasStructRetAttr();
    if (getReturnABI(F->getReturnType(), Def, DL) == VectorABI::None ||
        Def.arg_size() != F->arg_size() + FirstArg ||
        !parseBuiltinParams(Def.getName(), DefParams) ||
        DefParams.size() != Params.size())
      continue;

    bool Matches = true;
    unsigned Inexact = 0;
    for (unsigned I = 0; I < Params.size() && Matches; ++I) {
      const BuiltinParam &P = Params[I], &D = DefParams[I];
      llvm::Type *DefTy = Def.getArg(FirstArg + I)->getType();
      if (!P.IsPointer) {
        Matches =
            !D.IsPointer && P.Type == D.Type &&
            getVectorABI(F->getArg(I)->getType(), DefTy, DL) != VectorABI::None;
        continue;
      }
      Matches = D.IsPointer && DefTy->isPointerTy() &&
                DefTy->getPointerAddressSpace() == 0 &&
                (P.Type == D.Type || (AnyPointee && P.Type == "char")) &&
                (P.AS == D.AS || P.AS == SPIR_ADDRESS_SPACE_GENERIC);
      Inexact += P.AS != D.AS;
    }
    if (!Matches)
      continue;

    for (unsigned I = 0; Best != nullptr && I < Params.size(); ++I)
      if (DefParams[I].Type != BestParams[I].Type)
        return nullptr;
    if (Inexact < BestInexact) {
      Best = &Def;
      BestParams = DefParams;
      BestInexact = Inexact;
    }
  }
  return Best;
}

// Gives the declaration F a body that calls the library's Def, as a SPIR
// wrapper would: with F's pointers cast to the address spaces of Def's, and its
// vectors passed as Def's ABI has them.
static void defineAsCallTo(llvm::Function *F, const llvm::Function *Def) {
  const llvm::DataLayout &DL = Def->getParent()->getDataLayout();
  llvm::FunctionCallee Callee = F->getParent()->getOrInsertFunction(
      Def->getName(), Def->getFunctionType());
  llvm::IRBuilder<> Builder(llvm::BasicBlock::Create(F->getContext(), "", F));
  // A value of type From in memory that is also large enough for a To.
  auto CreateSlot = [&](llvm::Type *From, llvm::Type *To) {
    llvm::AllocaInst *Slot = Builder.CreateAlloca(
        DL.getTypeAllocSize(From) < DL.getTypeAllocSize(To) ? To : From, 0u);
    Slot->setAlignment(
        std::max(DL.getPrefTypeAlign(From), DL.getPrefTypeAlign(To)));
    return Slot;
  };

  llvm::Type *RetTy = F->getReturnType();
  VectorABI RetABI = getReturnABI(RetTy, *Def, DL);
  llvm::SmallVector<llvm::Value *> Args;
  if (RetABI == VectorABI::Memory)
    Args.push_back(CreateSlot(RetTy, RetTy));
  for (llvm::Argument &Arg : F->args()) {
    llvm::Type *Ty = Arg.getType();
    llvm::Type *DefTy = Def->getArg(Args.size())->getType();
    if (Ty->isPointerTy()) {
      Args.push_back(Builder.CreateAddrSpaceCast(&Arg, DefTy));
      continue;
    }
    VectorABI ABI = getVectorABI(Ty, DefTy, DL);
    if (ABI == VectorABI::Direct) {
      Args.push_back(&Arg);
      continue;
    }
    bool InMemory = ABI == VectorABI::Memory;
    llvm::AllocaInst *Slot = CreateSlot(Ty, InMemory ? Ty : DefTy);
    Builder.CreateStore(&Arg, Slot);
    Args.push_back(InMemory ? static_cast<llvm::Value *>(Slot)
                            : Builder.CreateLoad(DefTy, Slot));
  }

  llvm::CallInst *Call = Builder.CreateCall(Callee, Args);
  Call->setAttributes(Def->getAttributes().removeFnAttributes(F->getContext()));
  if (RetTy->isVoidTy()) {
    Builder.CreateRetVoid();
  } else if (RetABI == VectorABI::Direct) {
    Builder.CreateRet(Call);
  } else {
    llvm::Value *Slot = Args.empty() ? nullptr : Args[0];
    if (RetABI == VectorABI::Integer) {
      Slot = CreateSlot(RetTy, Call->getType());
      Builder.CreateStore(Call, Slot);
    }
    Builder.CreateRet(Builder.CreateLoad(RetTy, Slot));
  }
  F->setLinkage(llvm::GlobalValue::InternalLinkage);
  F->addFnAttr(llvm::Attribute::AlwaysInline);
}

// Splits the mangled name _Z<n><name><parameters> of a builtin.
static bool splitMangledName(llvm::StringRef Mangled, llvm::StringRef &Name,
                             llvm::StringRef &Params) {
  unsigned Len;
  if (!Mangled.consume_front("_Z") || Mangled.consumeInteger(10, Len) ||
      Len == 0 || Len > Mangled.size())
    return false;
  Name = Mangled.take_front(Len);
  Params = Mangled.drop_front(Len);
  return true;
}

// Whether the program allows an approximation for the builtin that Call calls.
// The call's own flags say so where it returns a floating-point value. The
// target's C ABI may return a vector as an integer or through memory instead,
// and then there are just the options the calling function was compiled with.
// Clang turns no-signed-zeros off, but not approx-func, in a function with a
// "#pragma float_control(precise, on)".
static bool isRelaxedMathCall(const llvm::CallInst &Call) {
  if (llvm::isa<llvm::FPMathOperator>(Call))
    return Call.hasApproxFunc();
  const llvm::Function *Caller = Call.getFunction();
  return Caller->getFnAttribute("approx-func-fp-math").getValueAsBool() &&
         Caller->getFnAttribute("no-signed-zeros-fp-math").getValueAsBool();
}

// Redirects the program's relaxed calls of a builtin to the variant
// _cl_relaxed_<name> where the kernel library has one for these parameters
// (Vortex, for its special function unit).
static void redirectRelaxedMath(llvm::Module *Program,
                                const llvm::Module *Lib) {
  llvm::SmallVector<llvm::Function *> Decls;
  for (llvm::Function &F : *Program)
    if (F.isDeclaration())
      Decls.push_back(&F);
  for (llvm::Function *F : Decls) {
    llvm::StringRef Name, Params;
    if (!splitMangledName(F->getName(), Name, Params))
      continue;
    // SPIR-V input lacks the prefix; resolveRenamedBuiltins adds it.
    llvm::StringRef Prefix = Name.consume_front("_cl_") ? "_cl_" : "";
    std::string Variant = ("relaxed_" + Name).str();
    auto Mangle = [&](const std::string &N) {
      return "_Z" + std::to_string(N.size()) + N + Params.str();
    };
    if (Lib->getFunction(Mangle("_cl_" + Variant)) == nullptr)
      continue;

    llvm::SmallVector<llvm::CallInst *> Calls;
    for (llvm::User *U : F->users()) {
      auto *Call = llvm::dyn_cast<llvm::CallInst>(U);
      if (Call != nullptr && Call->getCalledFunction() == F &&
          isRelaxedMathCall(*Call))
        Calls.push_back(Call);
    }
    if (Calls.empty())
      continue;
    auto *Decl = llvm::Function::Create(
        F->getFunctionType(), F->getLinkage(), F->getAddressSpace(),
        Mangle(Prefix.str() + Variant), Program);
    Decl->copyAttributesFrom(F);
    for (llvm::CallInst *Call : Calls)
      Call->setCalledFunction(Decl);
    if (F->use_empty())
      F->eraseFromParent();
  }
}

// SPIR-V input calls the OpenCL builtins by their plain mangled names
// (_Z10native_cosf), while the kernel library defines them under the names
// _builtin_renames.h gives them (_Z14_cl_native_cosf). A library without a
// SPIR wrapper (Vortex) has nothing under the plain name: point such a
// declaration at the renamed definition where the two function types are the
// same, or call it where the parameters correspond. Others are left undefined.
static void resolveRenamedBuiltins(llvm::Module *Program,
                                   const llvm::Module *Lib) {
  llvm::SmallVector<llvm::Function *> Decls;
  for (llvm::Function &F : *Program)
    if (F.isDeclaration() && F.getName().starts_with("_Z") &&
        Lib->getFunction(F.getName()) == nullptr)
      Decls.push_back(&F);
  for (llvm::Function *F : Decls) {
    llvm::StringRef Name, Params;
    if (!splitMangledName(F->getName(), Name, Params))
      continue;
    std::string Prefix =
        "_Z" + std::to_string(Name.size() + 4) + "_cl_" + Name.str();
    std::string Renamed = Prefix + Params.str();
    const llvm::Function *Def = Lib->getFunction(Renamed);
    if (Def == nullptr || Def->getFunctionType() != F->getFunctionType()) {
      Def = findBuiltinByParams(F, Prefix, Lib);
      if (Def != nullptr)
        defineAsCallTo(F, Def);
      continue;
    }
    if (llvm::Function *Existing = Program->getFunction(Renamed)) {
      F->replaceAllUsesWith(Existing);
      F->eraseFromParent();
    } else {
      F->setName(Renamed);
    }
  }
}
}

using namespace pocl;

int link(llvm::Module *Program, const llvm::Module *Lib, std::string &Log,
         cl_device_id ClDev, bool StripAllDebugInfo) {

  assert(Program);
  assert(Lib);
  ValueToValueMapTy vvm;
  llvm::StringSet<> DeclaredFunctions;

  // Include auxiliary functions required by the device at hand.
  if (ClDev->device_aux_functions) {
    const char **Func = ClDev->device_aux_functions;
    while (*Func != nullptr) {
      DeclaredFunctions.insert(*Func++);
    }
  }

  llvm::Module::iterator FI, FE;

  redirectRelaxedMath(Program, Lib);
  resolveRenamedBuiltins(Program, Lib);

  // assign names to all functions
  for (FI = Program->begin(), FE = Program->end(); FI != FE; FI++) {
    // anonymous functions have no name, which breaks the algorithm later
    // when it searches for undefined functions in the kernel library.
    // assign a name here, this should be made unique by setName()
    if (!FI->hasName()) {
      FI->setName("__anonymous_function");
    }
  }

  // Inspect the program, find undefined functions
  for (FI = Program->begin(), FE = Program->end(); FI != FE; FI++) {
    std::string FName = FI->getName().str();
    if (FI->isDeclaration()) {
      DB_PRINT("Pre-link: %s is not defined\n", FName.c_str());
      DeclaredFunctions.insert(FI->getName());
      continue;
    }
    DB_PRINT("Function '%s' is defined, checking which funcs it calls\n",
             FName.c_str());

    SmallFunctionSet CallStack;
    llvm::SmallVector<llvm::Function *> Callees;
    if (find_called_functions(&*FI, Callees, CallStack)) {
      Log.append("Recursion detected in function: '");
      Log.append(FName.c_str());
      Log.append("'\n");
      return -1;
    }
    for (auto F : Callees) {
      DB_PRINT("Adding function '%s' to list of called funcs\n", FName.c_str());
      DeclaredFunctions.insert(F->getName());
    }
  }

  // Copy all the globals from lib to program.
  // It probably is faster to just copy them all, than to inspect
  // both program and lib to find which actually are used.
  DB_PRINT("cloning the global variables:\n");
  llvm::Module::const_global_iterator gi,ge;
  for (gi = Lib->global_begin(), ge = Lib->global_end(); gi != ge; gi++) {
    DB_PRINT(" %s\n", gi->getName().data());
    GlobalVariable *GV = new GlobalVariable(
      *Program, gi->getValueType(), gi->isConstant(),
      gi->getLinkage(), (Constant*)0, gi->getName(), (GlobalVariable*)0,
      gi->getThreadLocalMode(), gi->getType()->getAddressSpace());
    GV->copyAttributesFrom(&*gi);
    vvm[&*gi]=GV;
  }

  // For each undefined function in program,
  // clone it from the lib to the program module,
  // if found in lib
  for (auto &DeclIter : DeclaredFunctions) {
    llvm::StringRef FName = DeclIter.getKey();
    int Res = CopyFuncCallgraph(FName, Lib, Program, vvm);
    if (Res == -2) {
      Log.append("Recursion detected while copying function: '");
      Log.append(FName.str());
      Log.append("'\n");
      return -1;
    }
  }

  convertAddrSpaceOperator(Program->getFunction("__to_local"), Log);
  convertAddrSpaceOperator(Program->getFunction("__to_private"), Log);
  convertAddrSpaceOperator(Program->getFunction("__to_global"), Log);

  // check all function declarations in the program
  // *after* we have linked functions from the library
  DeclaredFunctions.clear();
  for (auto &F : *Program) {
    if (F.isDeclaration()) {
      DB_PRINT("Post-link: %s is not defined\n", F.getName().data());
      DeclaredFunctions.insert(F.getName());
      continue;
    }
  }

  bool FoundAllUndefined = true;
  // this one is a handled with a special pocl LLVM pass
  StringRef pocl_sampler_handler("__translate_sampler_initializer");

  if (Program->getTargetTriple().compare(0, 5, "nvptx") != 0) {
    for (auto &DeclIter : DeclaredFunctions) {
      llvm::StringRef FName = DeclIter.getKey();
      Function *F = Program->getFunction(FName);

      if ((F == NULL) ||
          (F->isDeclaration() &&
           // A target might want to expose the C99 printf in
           // case not supporting the OpenCL 1.2 printf.
           F->getName() != "printf" && F->getName() != pocl_sampler_handler &&
           !F->getName().starts_with("llvm.") &&
           // Vortex device intrinsics: vx_vprintf, vx_barrier, vx_fence,
           // etc. are device-only builtins defined in libvortex2.a and
           // resolved at the final RISC-V link step by pocl-vortex's
           // compile_vortex_program(); they are intentionally unresolved
           // in the OpenCL BC link.
           !F->getName().starts_with("vx_") &&
           !isFinalLinkFunction(ClDev, F->getName()) &&
           F->getName() != BARRIER_FUNCTION_NAME &&
           F->getName() != "__pocl_local_mem_alloca" &&
           F->getName() != "__pocl_work_group_alloca")) {
        Log.append("Cannot find symbol ");
        Log.append(FName.str());
        Log.append(" in kernel library\n");
        FoundAllUndefined = false;
      }
    }
  }

  if (!FoundAllUndefined)
    return -1;

  shared_copy(Program, Lib, Log, vvm);

  if (StripAllDebugInfo)
    llvm::StripDebugInfo(*Program);
  else
    removeDuplicateDbgInfo(Program);

  fixCallingConv(Program, Log);

  if (ClDev->device_side_printf)
    handleDeviceSidePrintf(Program, Lib, Log, vvm, ClDev);

  replaceIntrinsics(Program, Lib, vvm, ClDev);

  // If we prefer to use compiler expansion of ID functions instead of the
  // software-defined ones (with switch...cases for dim), replace the functions
  // with declarations so they act as markers for the kernel compiler.
  // This can be done only if the dim is static.
  if (!ClDev->spmd) {
    for (auto &F : *Program) {
      if (!isWorkitemFunctionWithOnlyCompilerExpandableCalls(F))
        continue;
      F.deleteBody();
    }
  }

  std::vector<Function *> CallChain;
  ValueToSizeTMapTy FuncStackSizeMap;
  for (auto &F : *Program) {
    if (F.isDeclaration())
      continue;
    if (!F.hasName()) {
      F.setName("__anonymous_function");
    }
    if (isKernelToProcess(F)) {
      size_t EstStackSize =
          estimateFunctionStackSize(&F, Program, CallChain, FuncStackSizeMap);
      DB_PRINT("Kernel %s Estimated stack size: %zu \n", F.getName().data(),
               EstStackSize);
      if (EstStackSize > 0) {
        std::string MetadataKey = F.getName().str();
        MetadataKey.append(".meta.est.stack.size");
        setModuleIntMetadata(Program, MetadataKey.c_str(), EstStackSize);
      }
    }
  }

  return 0;
}

int copyKernelFromBitcode(const char* Name, llvm::Module *ParallelBC,
                          const llvm::Module *Program,
                          const char **DevAuxFuncs) {
  ValueToValueMapTy vvm;

  // Copy all the globals from lib to program.
  // It probably is faster to just copy them all, than to inspect
  // both program and lib to find which actually are used.
  DB_PRINT("cloning the global variables:\n");
  llvm::Module::const_global_iterator gi,ge;
  for (gi=Program->global_begin(), ge=Program->global_end(); gi != ge; gi++) {
    DB_PRINT(" %s\n", gi->getName().data());
    GlobalVariable *GV = new GlobalVariable(
      *ParallelBC, gi->getValueType(), gi->isConstant(),
      gi->getLinkage(), (Constant*)0, gi->getName(), (GlobalVariable*)0,
      gi->getThreadLocalMode(), gi->getType()->getAddressSpace());
    GV->copyAttributesFrom(&*gi);
    vvm[&*gi]=GV;
  }

  if (DevAuxFuncs) {
    const char **Func = DevAuxFuncs;
    while (*Func != nullptr) {
      CopyFuncCallgraph(*Func++, Program, ParallelBC, vvm);
    }
  }

  const StringRef KernelName(Name);
  if (CopyFuncCallgraph(KernelName, Program, ParallelBC, vvm)) {
    POCL_MSG_ERR("Failed to copy kernel %s from bitcode\n", Name);
    return -1;
  }

  std::string Log;
  shared_copy(ParallelBC, Program, Log, vvm);

  if (pocl_get_bool_option("POCL_LLVM_ALWAYS_INLINE", 0)) {
    llvm::Module::iterator MI, ME;
    for (MI = ParallelBC->begin(), ME = ParallelBC->end(); MI != ME; ++MI) {
      Function *F = &*MI;
      if (F->isDeclaration())
          continue;
      // inline all except the kernel
      if (F->getName() != Name) {
          F->addFnAttr(Attribute::AlwaysInline);
      }
    }

    llvm::legacy::PassManager Passes;
    Passes.add(createAlwaysInlinerLegacyPass());
    Passes.run(*ParallelBC);
  }
  return 0;
}

bool moveProgramScopeVarsOutOfProgramBc(llvm::LLVMContext *Context,
                                        llvm::Module *ProgramBC,
                                        llvm::Module *OutputBC,
                                        unsigned DeviceLocalAS) {

  ValueToValueMapTy VVM;
  llvm::Module::global_iterator GI, GE;

  // Copy all the globals from input to output module.
  DB_PRINT("cloning the global variables:\n");
  for (GI = ProgramBC->global_begin(), GE = ProgramBC->global_end(); GI != GE;
       GI++) {
    DB_PRINT(" %s\n", GI->getName().data());
    GlobalVariable *GV = new GlobalVariable(
        *OutputBC, GI->getValueType(), GI->isConstant(), GI->getLinkage(),
        (Constant *)0, GI->getName(), (GlobalVariable *)0,
        GI->getThreadLocalMode(), GI->getType()->getAddressSpace());
    GV->copyAttributesFrom(&*GI);
    // for program scope vars, change linkage to external
    if (isProgramScopeVariable(*GV, DeviceLocalAS)) {
      GV->setDSOLocal(false);
      GV->setLinkage(GlobalValue::LinkageTypes::ExternalLinkage);
    }
    VVM[&*GI] = GV;
  }

  // add initializers to global vars, copy aliases & MD
  std::string log;
  shared_copy(OutputBC, ProgramBC, log, VVM);

  // change program-scope variables in Input module to references
  std::list<GlobalVariable *> GVarsToErase;
  std::list<GlobalVariable *> ProgramGVars;
  for (GI = ProgramBC->global_begin(), GE = ProgramBC->global_end(); GI != GE;
       GI++) {
    ProgramGVars.push_back(&*GI);
  }

  // we can't use iteration over ProgramBC->global_begin/end here, because we're
  // adding new GVars into the Module during iteration
  for (auto GI : ProgramGVars) {
    DB_PRINT(" %s\n", GI->getName().data());
    if (isProgramScopeVariable(*GI, DeviceLocalAS)) {
      std::string OrigName = GI->getName().str();
      GI->setName(Twine(OrigName, "__old"));
      GlobalVariable *NewGV = new GlobalVariable(
          *ProgramBC, GI->getValueType(), GI->isConstant(),
          GlobalValue::LinkageTypes::ExternalLinkage,
          (Constant *)nullptr, // initializer
          OrigName,
          (GlobalVariable *)nullptr, // insert-before
          GI->getThreadLocalMode(), GI->getType()->getAddressSpace());

      NewGV->copyAttributesFrom(GI);
      NewGV->setDSOLocal(false);
      GI->replaceAllUsesWith(NewGV);
      GVarsToErase.push_back(GI);
    }
  }
  for (auto GV : GVarsToErase) {
    GV->eraseFromParent();
  }

  // copy functions to the output.bc, then replace them with references
  // in the original program.bc.
  // This can be useful in combination with enabled JIT, if the user program's
  // kernels call a lot of subroutines, and those subroutines are shared
  // (called) by multiple kernels.
  // With this enabled, subroutines are separated & compiled to ZE module only
  // once (together with program-scope variables), and then linked (with ZE
  // linker). If disabled, subroutines are copied & compiled for each kernel
  // separately.
  if (pocl_get_bool_option("POCL_LLVM_MOVE_NONKERNELS", 0)) {
    std::list<llvm::Function *> FunctionsToErase;
    llvm::Module::iterator MI, ME;
    for (MI = ProgramBC->begin(), ME = ProgramBC->end(); MI != ME; ++MI) {
      Function *F = &*MI;
      if (F->isDeclaration())
          continue;

      if (!F->hasName()) {
          F->setName("anonymous_func__");
      }

      std::string FName = F->getName().str();
      if (F->getCallingConv() == llvm::CallingConv::SPIR_KERNEL) {
          // POCL_MSG_WARN("NOT copying kernel function %s\n", FName.c_str());
      } else {
          if (F->getCallingConv() == llvm::CallingConv::SPIR_FUNC)
            POCL_MSG_PRINT_LLVM("Copying non-kernel function %s\n",
                                FName.c_str());
          CopyFuncCallgraph(F->getName(), ProgramBC, OutputBC, VVM);
          Function *DestF = OutputBC->getFunction(FName);
          assert(DestF);
          DestF->setDSOLocal(false);
          DestF->setVisibility(GlobalValue::VisibilityTypes::DefaultVisibility);
          DestF->setLinkage(llvm::GlobalValue::ExternalLinkage);
          Twine TempName(FName, "__decl");
          Function *NewFDecl =
              Function::Create(F->getFunctionType(), Function::ExternalLinkage,
                               F->getAddressSpace(), TempName, ProgramBC);
          assert(NewFDecl);
          F->setName(Twine(FName, "___old"));
          F->replaceAllUsesWith(NewFDecl);
          NewFDecl->setName(FName);
          FunctionsToErase.push_back(F);
      }
    }

    for (auto FF : FunctionsToErase) {
      FF->eraseFromParent();
    }
  }

  return true;
}

/* vim: set expandtab ts=4 : */

