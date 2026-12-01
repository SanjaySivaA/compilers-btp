# Compilers BTP

## Project Status

[![CI Pipeline](https://github.com/SanjaySivaA/compilers-btp/actions/workflows/ci.yml/badge.svg)](https://github.com/SanjaySivaA/compilers-btp/actions/workflows/ci.yml)

---

## Dependencies

### Host Build Tools
- **CMake** (`>= 3.20`)
- **Ninja** (`ninja-build`) or **Make**
- **C11 / C++17 Compiler**: `clang` / `clang++` (recommended) or `gcc` / `g++`
- **LLD** (`lld`, recommended when building LLVM/MLIR)
- **Bazel** (required to build the Coral NPU simulator in `third_party/coral-mpact`)

### LLVM & MLIR
Required to build the `coral-mlir` compiler and `coral-opt` tool:
- **LLVM / MLIR** built from `third_party/llvm-project` with `-DLLVM_ENABLE_PROJECTS="mlir"`.
- The root `CMakeLists.txt` automatically searches for `MLIRConfig.cmake` and `LLVMConfig.cmake` in:
  - `~/llvm-dev/lib/cmake/{mlir,llvm}`
  - `~/llvm-project/build/lib/cmake/{mlir,llvm}`
  - `third_party/llvm-project/build/lib/cmake/{mlir,llvm}`

### RISC-V Bare-Metal Toolchain
Required to compile Coral NPU kernels and firmware (`rv32imf`, `ilp32` ABI). Any of the following are supported by `runtime/scripts/build_kernels.sh`:
- **xPack RISC-V GCC** (`riscv-none-elf-gcc`, tested with `v13.2.0-2`)
- **RISC-V GNU Toolchain** (`riscv32-unknown-elf-gcc` or `riscv64-unknown-elf-gcc`)
- **Clang + LLD** (`clang` with `--target=riscv32-unknown-elf` and `ld.lld`)

### Python & ML Frontend
- **Python 3** with **NumPy** (`python3-numpy`) for the host runtime and test suite.
- **PyTorch**, **TorchVision**, and **torch-mlir** (required for importing PyTorch models to Linalg MLIR):
  ```bash
  pip install torch torchvision
  pip install torch-mlir -f https://llvm.github.io/torch-mlir/package-index/ --extra-index-url https://download.pytorch.org/whl/cpu
  ```

---

## Getting Started (Clone & Patch Submodules)

1. **Clone the repository with submodules:**
   Either clone using the `--recursive` flag or get the submodules manually
   ```bash
   git submodule update --init --recursive
   ```

2. **Apply the custom runtime patch to `third_party/coral-mpact`:**
   ```bash
   cd third_party/coral-mpact
   git apply ../../coral-runtime.patch
   cd ../..
   ```

---

## Building the Project

### 1. Build LLVM & MLIR (if not already installed)
```bash
mkdir -p third_party/llvm-project/build
cd third_party/llvm-project/build
cmake -G Ninja ../llvm \
  -DLLVM_ENABLE_PROJECTS="mlir" \
  -DLLVM_TARGETS_TO_BUILD="X86;RISCV" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DCMAKE_C_COMPILER=clang \
  -DCMAKE_CXX_COMPILER=clang++ \
  -DLLVM_USE_LINKER=lld
ninja
cd ../../..
```

### 2. Build the Coral NPU Simulator (`coral-mpact`)
```bash
cd third_party/coral-mpact
bazel build //sim:coral_runtime
cd ../..
```

### 3. Build the Compiler (`coral-opt`) and Host Runtime (`coral_runtime`)
From the repository root:
```bash
cmake -S . -B build -G Ninja \
  -DMLIR_DIR=third_party/llvm-project/build/lib/cmake/mlir \
  -DLLVM_DIR=third_party/llvm-project/build/lib/cmake/llvm
cmake --build build -j$(nproc)
```
> **Note:** `-DMLIR_DIR` and `-DLLVM_DIR` can be omitted if LLVM/MLIR is located in one of the auto-discovered paths listed in [Dependencies](#llvm--mlir). To build only the runtime without the compiler, pass `-DCORAL_BUILD_COMPILER=OFF`.

### 4. Build the RISC-V Kernels & Firmware
```bash
bash runtime/scripts/build_kernels.sh
# Or via CMake:
# cmake --build build --target coral_kernels
```
This builds all standalone kernel ELFs, `libcoral_kernels.a`, `resident_dispatcher.elf`, and `firmware.elf` into `runtime/build/kernels/`, and verifies that every ELF's `.text` section fits within the 8 KB ITCM limit.

### 5. Run Tests
```bash
# Run host C ABI tests and Python runtime suite via CTest
ctest --test-dir build --output-on-failure

# Or run the Python runtime test suite directly
python3 runtime/test/test_runtime_library.py
```

---

## Usage: Compiling a Model

1. **Export a PyTorch model to Linalg-on-Tensors MLIR:**
   Use `torch-mlir` as shown in `coral-mlir/examples/import_resnet.py`:
   ```bash
   python3 coral-mlir/examples/import_resnet.py
   ```
   This exports a ResNet-18 model to `resnet_linalg.mlir`.

2. **Lower Linalg MLIR to LLVM Dialect with `coral-opt`:**
   `coral-opt` provides three passes that lower Linalg operations to the `coral` dialect, bufferize tensors to memrefs, and emit calls to the `coral_runtime_exec_*` C ABI:
   ```bash
   ./build/coral-mlir/tools/coral-opt/coral-opt resnet_linalg.mlir \
     --convert-linalg-to-coral \
     --bufferize-coral \
     --convert-coral-to-llvm \
     -o resnet_llvm.mlir
   ```

3. **Translate to LLVM IR and Compile/Link for RISC-V:**
   Translate the lowered MLIR to LLVM IR, compile to a RISC-V (`rv32imf` / `ilp32`) object file, and link against `runtime/build/kernels/libcoral_kernels.a` using `runtime/linker.ld` and `runtime/start.s`:
   ```bash
   mlir-translate --mlir-to-llvmir resnet_llvm.mlir -o resnet.ll
   llc -march=riscv32 -mattr=+m,+f -filetype=obj resnet.ll -o resnet.o
   riscv-none-elf-gcc -march=rv32imf -mabi=ilp32 -O2 -T runtime/linker.ld \
     runtime/build/kernels/start.o resnet.o runtime/build/kernels/libcoral_kernels.a \
     -o model.elf -nostdlib
   ```
