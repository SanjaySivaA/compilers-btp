cmake_minimum_required(VERSION 3.20.0)

if(POLICY CMP0116)
  cmake_policy(SET CMP0116 NEW)
endif()

project(compilers-btp LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

option(CORAL_BUILD_COMPILER "Build the coral-mlir compiler and coral-opt tool" ON)
option(CORAL_BUILD_RUNTIME "Build the Coral NPU runtime library and tests" ON)

if(CORAL_BUILD_COMPILER)
  if(NOT DEFINED MLIR_DIR)
    foreach(_candidate
      "$ENV{HOME}/llvm-dev/lib/cmake/mlir"
      "$ENV{HOME}/llvm-project/build/lib/cmake/mlir"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llvm-project/build/lib/cmake/mlir"
    )
      if(EXISTS "${_candidate}/MLIRConfig.cmake")
        set(MLIR_DIR "${_candidate}" CACHE PATH "Path to MLIR CMake config")
        break()
      endif()
    endforeach()
  endif()

  if(NOT DEFINED LLVM_DIR)
    foreach(_candidate
      "$ENV{HOME}/llvm-dev/lib/cmake/llvm"
      "$ENV{HOME}/llvm-project/build/lib/cmake/llvm"
      "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llvm-project/build/lib/cmake/llvm"
    )
      if(EXISTS "${_candidate}/LLVMConfig.cmake")
        set(LLVM_DIR "${_candidate}" CACHE PATH "Path to LLVM CMake config")
        break()
      endif()
    endforeach()
  endif()

  find_package(MLIR REQUIRED CONFIG)

  message(STATUS "Using MLIRConfig.cmake in: ${MLIR_DIR}")
  message(STATUS "Using LLVMConfig.cmake in: ${LLVM_DIR}")

  list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
  list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")

  include(TableGen)
  include(AddLLVM)
  include(AddMLIR)
  include(HandleLLVMOptions)

  separate_arguments(LLVM_DEFINITIONS_LIST NATIVE_COMMAND ${LLVM_DEFINITIONS})
  add_definitions(${LLVM_DEFINITIONS_LIST})
  link_directories(${LLVM_BUILD_LIBRARY_DIR})

  add_subdirectory(coral-mlir)
endif()

if(CORAL_BUILD_RUNTIME)
  enable_testing()
  add_subdirectory(runtime)
endif()
