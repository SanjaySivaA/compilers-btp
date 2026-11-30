add_mlir_dialect_library(CoralDialect
  CoralDialect.cpp
  LinalgToCoralPass.cpp
  CoralToLLVMPass.cpp

  DEPENDS
  CoralOpsIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRBufferizationDialect
  MLIRBytecodeOpInterface
  MLIRFuncDialect
  MLIRIR
  MLIRLinalgDialect
  MLIRLLVMDialect
  MLIRMemRefDialect
  MLIRPass
  MLIRSideEffectInterfaces
  MLIRSupport
  MLIRTensorDialect
  MLIRTransforms
)
