#!/usr/bin/env bash
set -euo pipefail

# Resolve paths
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNTIME_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
BUILD_DIR="${RUNTIME_DIR}/build"
KERNELS_OUT="${BUILD_DIR}/kernels"

mkdir -p "${KERNELS_OUT}"

echo "=================================================="
echo "  Building Coral NPU Runtime Library & Kernels"
echo "=================================================="

# 1. Toolchain Resolution
CC=""
LLD=""
AR=""
SIZE=""
TARGET_FLAGS=""
USE_LLD=0

resolve_llvm_toolchain() {
    local bin_dir="$1"
    if [ -x "${bin_dir}/clang" ] && "${bin_dir}/clang" --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 -x c -c /dev/null -o /dev/null >/dev/null 2>&1; then
        CC="${bin_dir}/clang"
        LLD="${bin_dir}/ld.lld"
        AR="${bin_dir}/llvm-ar"
        SIZE="${bin_dir}/llvm-size"
        TARGET_FLAGS="-target riscv32-unknown-elf -march=rv32imf -mabi=ilp32"
        if [ -x "${LLD}" ]; then
            USE_LLD=1
        fi
        return 0
    fi
    return 1
}

if [ -n "${CORAL_RISCV_CC:-}" ]; then
    CC="${CORAL_RISCV_CC}"
    AR="${CORAL_RISCV_AR:-ar}"
    SIZE="${CORAL_RISCV_SIZE:-size}"
    TARGET_FLAGS="${CORAL_RISCV_FLAGS:--march=rv32imf -mabi=ilp32}"
elif [ -n "${LLVM_BIN:-}" ] && resolve_llvm_toolchain "${LLVM_BIN}"; then
    :
elif resolve_llvm_toolchain "/usr/lib/llvm-18/bin"; then
    :
elif resolve_llvm_toolchain "/usr/lib/llvm-19/bin"; then
    :
elif resolve_llvm_toolchain "/usr/lib/llvm-20/bin"; then
    :
elif command -v clang >/dev/null 2>&1 && clang --target=riscv32-unknown-elf -march=rv32imf -mabi=ilp32 -x c -c /dev/null -o /dev/null >/dev/null 2>&1; then
    CC="$(command -v clang)"
    LLD="$(command -v ld.lld || true)"
    AR="$(command -v llvm-ar || command -v ar)"
    SIZE="$(command -v llvm-size || command -v size)"
    TARGET_FLAGS="-target riscv32-unknown-elf -march=rv32imf -mabi=ilp32"
    if [ -n "${LLD}" ]; then
        USE_LLD=1
    fi
elif command -v riscv-none-elf-gcc >/dev/null 2>&1; then
    CC="riscv-none-elf-gcc"
    LLD="riscv-none-elf-ld"
    AR="riscv-none-elf-ar"
    SIZE="riscv-none-elf-size"
    TARGET_FLAGS="-march=rv32imf -mabi=ilp32"
elif command -v riscv32-unknown-elf-gcc >/dev/null 2>&1; then
    CC="riscv32-unknown-elf-gcc"
    LLD="riscv32-unknown-elf-ld"
    AR="riscv32-unknown-elf-ar"
    SIZE="riscv32-unknown-elf-size"
    TARGET_FLAGS="-march=rv32imf -mabi=ilp32"
elif command -v riscv64-unknown-elf-gcc >/dev/null 2>&1; then
    CC="riscv64-unknown-elf-gcc"
    LLD="riscv64-unknown-elf-ld"
    AR="riscv64-unknown-elf-ar"
    SIZE="riscv64-unknown-elf-size"
    TARGET_FLAGS="-march=rv32imf -mabi=ilp32"
else
    echo "[Error] No compatible RISC-V compiler toolchain found." >&2
    exit 1
fi

echo "[Toolchain] CC:    ${CC}"
echo "[Toolchain] LLD:   ${LLD:-<via CC>}"
echo "[Toolchain] Flags: ${TARGET_FLAGS}"

CFLAGS="${TARGET_FLAGS} -O2 -fno-builtin -ffreestanding -Wall -Wextra -I${RUNTIME_DIR}/include"
LINKER_SCRIPT="${RUNTIME_DIR}/linker.ld"

link_elf() {
    local out_elf="$1"
    shift
    if [ "${USE_LLD}" -eq 1 ]; then
        "${LLD}" -T "${LINKER_SCRIPT}" "$@" -o "${out_elf}"
    else
        "${CC}" ${CFLAGS} -T "${LINKER_SCRIPT}" -nostdlib "$@" -o "${out_elf}"
    fi
}

# 2. Build Startup and Libc Objects
${CC} ${TARGET_FLAGS} -c "${RUNTIME_DIR}/kernels/kernel_entry.s" -o "${KERNELS_OUT}/kernel_entry.o"
${CC} ${TARGET_FLAGS} -c "${RUNTIME_DIR}/start.s" -o "${KERNELS_OUT}/start.o"
${CC} ${CFLAGS} -c "${RUNTIME_DIR}/src/baremetal_libc.c" -o "${KERNELS_OUT}/baremetal_libc.o"

# 3. Compile Standalone Kernel ELFs
KERNELS=("conv2d" "matmul" "add" "add_relu" "bn_relu" "dma_pad")

for KERNEL in "${KERNELS[@]}"; do
    echo "[Compiling] Standalone kernel: ${KERNEL}..."
    ${CC} ${CFLAGS} -DCORAL_STANDALONE_KERNEL -c "${RUNTIME_DIR}/kernels/${KERNEL}.c" \
        -o "${KERNELS_OUT}/${KERNEL}_standalone.o"

    link_elf "${KERNELS_OUT}/kernel_${KERNEL}.elf" \
        "${KERNELS_OUT}/kernel_entry.o" \
        "${KERNELS_OUT}/${KERNEL}_standalone.o" \
        "${KERNELS_OUT}/baremetal_libc.o"
done

# 4. Compile Library Objects (Without standalone main)
for KERNEL in "${KERNELS[@]}"; do
    ${CC} ${CFLAGS} -c "${RUNTIME_DIR}/kernels/${KERNEL}.c" \
        -o "${KERNELS_OUT}/${KERNEL}.o"
done

# 5. Build Static Library libcoral_kernels.a
echo "[Archiving] Static library: libcoral_kernels.a..."
${AR} rcs "${KERNELS_OUT}/libcoral_kernels.a" \
    "${KERNELS_OUT}/conv2d.o" \
    "${KERNELS_OUT}/matmul.o" \
    "${KERNELS_OUT}/add.o" \
    "${KERNELS_OUT}/add_relu.o" \
    "${KERNELS_OUT}/bn_relu.o" \
    "${KERNELS_OUT}/dma_pad.o" \
    "${KERNELS_OUT}/baremetal_libc.o"

# 6. Build Resident Dispatcher ELF
echo "[Linking] Resident dispatcher: resident_dispatcher.elf..."
${CC} ${CFLAGS} -c "${RUNTIME_DIR}/src/dispatcher.c" -o "${KERNELS_OUT}/dispatcher.o"

link_elf "${KERNELS_OUT}/resident_dispatcher.elf" \
    "${KERNELS_OUT}/start.o" \
    "${KERNELS_OUT}/dispatcher.o" \
    "${KERNELS_OUT}/conv2d.o" \
    "${KERNELS_OUT}/matmul.o" \
    "${KERNELS_OUT}/add.o" \
    "${KERNELS_OUT}/add_relu.o" \
    "${KERNELS_OUT}/bn_relu.o" \
    "${KERNELS_OUT}/dma_pad.o" \
    "${KERNELS_OUT}/baremetal_libc.o"

# 7. Build Smoke Firmware ELF (target_main.c)
echo "[Linking] Smoke test firmware: firmware.elf..."
${CC} ${CFLAGS} -c "${RUNTIME_DIR}/target_main.c" -o "${KERNELS_OUT}/target_main.o"
link_elf "${KERNELS_OUT}/firmware.elf" \
    "${KERNELS_OUT}/start.o" \
    "${KERNELS_OUT}/target_main.o"

echo "=================================================="
echo "  Coral NPU Memory Layout Verification Summary"
echo "  Max ITCM Capacity: 8192 Bytes (8 KB)"
echo "=================================================="
printf "%-25s %-12s %-12s %-10s\n" "Kernel Target" "Text (Bytes)" "ITCM %" "Status"
echo "--------------------------------------------------"

OVERFLOW=0
for ELF in "${KERNELS_OUT}"/*.elf; do
    FNAME=$(basename "${ELF}")
    TEXT_SIZE=$(${SIZE} -A -d "${ELF}" | awk '/^\.text[[:space:]]/ {s += $2} END {print s+0}')
    if [ "${TEXT_SIZE}" -eq 0 ]; then
        TEXT_SIZE=$(${SIZE} "${ELF}" | tail -n 1 | awk '{print $1+0}')
    fi
    PCT=$(awk "BEGIN {printf \"%.1f%%\", (${TEXT_SIZE} / 8192) * 100}")
    if [ "${TEXT_SIZE}" -le 8192 ]; then
        STATUS="PASS"
    else
        STATUS="FAIL (OVERFLOW)"
        OVERFLOW=1
    fi
    printf "%-25s %-12s %-12s %-10s\n" "${FNAME}" "${TEXT_SIZE}" "${PCT}" "${STATUS}"
done
echo "=================================================="

if [ "${OVERFLOW}" -ne 0 ]; then
    echo "[Error] One or more ELFs exceeded the 8KB ITCM limit!" >&2
    exit 1
fi

echo "Build complete. All artifacts saved to ${KERNELS_OUT}"
