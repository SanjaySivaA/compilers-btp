cmake_minimum_required(VERSION 3.20.0)
project(coral_npu_runtime LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(CORAL_RUNTIME_ENABLE_TESTS "Build and register Coral NPU runtime tests" ON)

# ============================================================================
# Host-Side Runtime Library (C ABI & Kernel Implementations)
# ============================================================================
add_library(coral_runtime STATIC
  src/dispatcher.c
  kernels/matmul.c
  kernels/conv2d.c
  kernels/add.c
  kernels/add_relu.c
  kernels/bn_relu.c
  kernels/dma_pad.c
)

target_compile_definitions(coral_runtime PRIVATE CORAL_HOST_BUILD)
target_include_directories(coral_runtime PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/include
)
target_compile_options(coral_runtime PRIVATE -Wall -Wextra)

# ============================================================================
# Bare-Metal RISC-V Kernel Build Target (8KB ITCM / 32KB DTCM)
# ============================================================================
add_custom_target(coral_kernels
  COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/build_kernels.sh
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
  COMMENT "Building Coral NPU bare-metal RISC-V kernels and resident dispatcher..."
)

# ============================================================================
# Tests (CTest)
# ============================================================================
if(CORAL_RUNTIME_ENABLE_TESTS)
  enable_testing()

  add_executable(coral_runtime_host_test
    test/test_host_abi.c
  )
  target_link_libraries(coral_runtime_host_test PRIVATE coral_runtime)
  target_compile_options(coral_runtime_host_test PRIVATE -Wall -Wextra)
  add_test(NAME coral_runtime_host_abi COMMAND coral_runtime_host_test)

  set(_coral_venv_python "${CMAKE_CURRENT_SOURCE_DIR}/../venv/bin/python3")
  if(EXISTS "${_coral_venv_python}")
    set(CORAL_PYTHON_EXECUTABLE "${_coral_venv_python}")
  else()
    find_package(Python3 COMPONENTS Interpreter)
    if(Python3_Interpreter_FOUND)
      set(CORAL_PYTHON_EXECUTABLE "${Python3_EXECUTABLE}")
    endif()
  endif()

  if(DEFINED CORAL_PYTHON_EXECUTABLE)
    add_test(
      NAME coral_runtime_python_suite
      COMMAND ${CORAL_PYTHON_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test/test_runtime_library.py
      WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
    )
  endif()
endif()
