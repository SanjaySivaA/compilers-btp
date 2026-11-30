#!/usr/bin/env bash
set -e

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
if [ -x "/usr/lib/llvm-18/bin/clang" ]; then
    CC="/usr/lib/llvm-18/bin/clang"
    LLD="/usr/lib/llvm-18/bin/ld.lld"
    AR="/usr/lib/llvm-18/bin/llvm-ar"
    SIZE="/usr/lib/llvm-18/bin/llvm-size"
    TARGET_FLAGS="-target riscv32-unknown-elf -march=rv32imf -mabi=ilp32"
elif which riscv-none-elf-gcc >/dev/null 2>&1; then
    CC="riscv-none-elf-gcc"
    LLD="riscv-none-elf-ld"
    AR="riscv-none-elf-ar"
    SIZE="riscv-none-elf-size"
    TARGET_FLAGS="-march=rv32imf -mabi=ilp32"
elif which riscv64-unknown-elf-gcc >/dev/null 2>&1; then
    CC="riscv64-unknown-elf-gcc"
    LLD="riscv64-unknown-elf-ld"
    AR="riscv64-unknown-elf-ar"
    SIZE="riscv64-unknown-elf-size"
    TARGET_FLAGS="-march=rv32imf -mabi=ilp32"
else
    echo "[Error] No compatible RISC-V compiler toolchain found."
    exit 1
fi

echo "[Toolchain] CC:   ${CC}"
echo "[Toolchain] LLD:  ${LLD}"
echo "[Toolchain] Flags: ${TARGET_FLAGS}"

CFLAGS="${TARGET_FLAGS} -O2 -fno-builtin -Wall -I${RUNTIME_DIR}/include"
LINKER_SCRIPT="${RUNTIME_DIR}/linker.ld"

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

    if [ -x "/usr/lib/llvm-18/bin/ld.lld" ] && [ "${LLD}" = "/usr/lib/llvm-18/bin/ld.lld" ]; then
        ${LLD} -T "${LINKER_SCRIPT}" \
            "${KERNELS_OUT}/kernel_entry.o" \
            "${KERNELS_OUT}/${KERNEL}_standalone.o" \
            "${KERNELS_OUT}/baremetal_libc.o" \
            -o "${KERNELS_OUT}/kernel_${KERNEL}.elf"
    else
        ${CC} ${CFLAGS} -T "${LINKER_SCRIPT}" -nostdlib \
            "${KERNELS_OUT}/kernel_entry.o" \
            "${KERNELS_OUT}/${KERNEL}_standalone.o" \
            "${KERNELS_OUT}/baremetal_libc.o" \
            -o "${KERNELS_OUT}/kernel_${KERNEL}.elf"
    fi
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

if [ -x "/usr/lib/llvm-18/bin/ld.lld" ] && [ "${LLD}" = "/usr/lib/llvm-18/bin/ld.lld" ]; then
    ${LLD} -T "${LINKER_SCRIPT}" \
        "${KERNELS_OUT}/start.o" \
        "${KERNELS_OUT}/dispatcher.o" \
        "${KERNELS_OUT}/conv2d.o" \
        "${KERNELS_OUT}/matmul.o" \
        "${KERNELS_OUT}/add.o" \
        "${KERNELS_OUT}/add_relu.o" \
        "${KERNELS_OUT}/bn_relu.o" \
        "${KERNELS_OUT}/dma_pad.o" \
        "${KERNELS_OUT}/baremetal_libc.o" \
        -o "${KERNELS_OUT}/resident_dispatcher.elf"
else
    ${CC} ${CFLAGS} -T "${LINKER_SCRIPT}" -nostdlib \
        "${KERNELS_OUT}/start.o" \
        "${KERNELS_OUT}/dispatcher.o" \
        "${KERNELS_OUT}/conv2d.o" \
        "${KERNELS_OUT}/matmul.o" \
        "${KERNELS_OUT}/add.o" \
        "${KERNELS_OUT}/add_relu.o" \
        "${KERNELS_OUT}/bn_relu.o" \
        "${KERNELS_OUT}/dma_pad.o" \
        "${KERNELS_OUT}/baremetal_libc.o" \
        -o "${KERNELS_OUT}/resident_dispatcher.elf"
fi

echo "=================================================="
echo "  Coral NPU Memory Layout Verification Summary"
echo "  Max ITCM Capacity: 8192 Bytes (8 KB)"
echo "=================================================="
printf "%-25s %-12s %-12s %-10s\n" "Kernel Target" "Text (Bytes)" "ITCM %" "Status"
echo "--------------------------------------------------"

for ELF in "${KERNELS_OUT}"/*.elf; do
    FNAME=$(basename "${ELF}")
    TEXT_SIZE=$(${SIZE} -A -d "${ELF}" | grep "\.text" | awk '{print $2}')
    if [ -z "${TEXT_SIZE}" ]; then
        TEXT_SIZE=$(${SIZE} "${ELF}" | tail -n 1 | awk '{print $1}')
    fi
    PCT=$(awk "BEGIN {printf \"%.1f%%\", (${TEXT_SIZE} / 8192) * 100}")
    if [ "${TEXT_SIZE}" -le 8192 ]; then
        STATUS="PASS"
    else
        STATUS="FAIL (OVERFLOW)"
    fi
    printf "%-25s %-12s %-12s %-10s\n" "${FNAME}" "${TEXT_SIZE}" "${PCT}" "${STATUS}"
done
echo "=================================================="
echo "Build complete. All artifacts saved to ${KERNELS_OUT}"
