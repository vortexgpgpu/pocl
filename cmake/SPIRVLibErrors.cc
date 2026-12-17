// Links if libLLVMSPIRVLib exports its error handling switch and the function
// that PoCL asks for an instruction set with (pocl_llvm_spirv.cc).

#include <sstream>
#include <string>

namespace SPIRV {
enum class SPIRVDbgErrorHandlingKinds { Abort, Exit, Ignore };
extern SPIRVDbgErrorHandlingKinds SPIRVDbgError;
bool convertSpirv(std::istream &, std::ostream &, std::string &, bool, bool);
} // namespace SPIRV

int main() {
  SPIRV::SPIRVDbgError = SPIRV::SPIRVDbgErrorHandlingKinds::Ignore;
  std::stringstream In, Out;
  std::string Error;
  return SPIRV::convertSpirv(In, Out, Error, false, false);
}
