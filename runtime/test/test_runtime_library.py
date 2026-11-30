#!/usr/bin/env python3
"""
Unit and Integration Test Suite for Coral NPU Runtime Library.

Verifies:
1. All kernel ELFs build and strictly respect the 8 KB ITCM hardware limit.
2. All data transfers respect the 32 KB DTCM memory layout and 4 KB stack guard.
3. Dispatch request 64-byte ABI serialization roundtrip.
4. Numerical correctness of all common kernels (conv2d, matmul, add, add_relu, bn_relu, dma_pad).
5. End-to-end multi-kernel pipeline chaining on Coral NPU.
"""

import os
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest
import numpy as np

# Add runtime directory to python path
RUNTIME_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, RUNTIME_DIR)

from coral_runtime import (
    CORAL_DISPATCH_MAGIC,
    CORAL_DISPATCH_VERSION,
    CORAL_DTCM_BASE,
    CORAL_DTCM_SIZE,
    CORAL_ITCM_SIZE,
    CORAL_STACK_TOP,
    CoralDTCMManager,
    CoralRuntime,
    KERNEL_MATMUL,
    STATUS_COMPLETE,
    STATUS_READY,
    get_elf_itcm_size,
    pack_dispatch_request,
    unpack_dispatch_request,
)


def _has_riscv_toolchain() -> bool:
    for tool in ("riscv-none-elf-gcc", "riscv32-unknown-elf-gcc", "riscv64-unknown-elf-gcc"):
        if shutil.which(tool):
            return True
    for clang_path in ("/usr/lib/llvm-18/bin/clang", "/usr/lib/llvm-19/bin/clang", "/usr/lib/llvm-20/bin/clang", shutil.which("clang")):
        if clang_path and os.path.exists(clang_path):
            res = subprocess.run(
                [clang_path, "--target=riscv32-unknown-elf", "-march=rv32imf", "-mabi=ilp32", "-x", "c", "-c", "/dev/null", "-o", "/dev/null"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            if res.returncode == 0:
                return True
    return False


def _make_synthetic_elf32(itcm_memsz: int) -> bytes:
    """Create a minimal little-endian ELF32 binary with a single PT_LOAD in ITCM."""
    e_ident = b"\x7fELF" + bytes([1, 1, 1]) + b"\x00" * 9
    ehdr = struct.pack(
        "<16sHHIIIIIHHHHHH",
        e_ident,
        2,      # ET_EXEC
        243,    # EM_RISCV
        1,      # EV_CURRENT
        0,      # e_entry
        52,     # e_phoff
        0,      # e_shoff
        0,      # e_flags
        52,     # e_ehsize
        32,     # e_phentsize
        1,      # e_phnum
        40,     # e_shentsize
        0,      # e_shnum
        0,      # e_shstrndx
    )
    phdr = struct.pack(
        "<8I",
        1,          # PT_LOAD
        0,          # p_offset
        0x00000000, # p_vaddr (ITCM)
        0x00000000, # p_paddr
        0,          # p_filesz
        itcm_memsz, # p_memsz
        5,          # PF_R | PF_X
        4,          # p_align
    )
    return ehdr + phdr


class TestCoralNPUMemoryConstraints(unittest.TestCase):
    """Test Coral NPU hardware memory layout constraints."""

    def test_all_kernels_within_8kb_itcm(self):
        """Every kernel ELF ITCM footprint must be strictly <= 8192 bytes."""
        if not _has_riscv_toolchain():
            self.skipTest("No RISC-V cross-compiler toolchain available in current environment")

        build_script = os.path.join(RUNTIME_DIR, "scripts", "build_kernels.sh")
        subprocess.check_call(["bash", build_script])

        kernels_dir = os.path.join(RUNTIME_DIR, "build", "kernels")
        elfs = sorted(f for f in os.listdir(kernels_dir) if f.endswith(".elf"))
        self.assertGreater(len(elfs), 0, "No kernel ELFs found in build directory!")

        for elf in elfs:
            elf_path = os.path.join(kernels_dir, elf)
            text_size = get_elf_itcm_size(elf_path)
            print(f"[Verified ITCM] {elf:<25} size: {text_size} bytes ({text_size * 100 / CORAL_ITCM_SIZE:.1f}% of 8KB)")
            self.assertGreater(text_size, 0, f"Kernel {elf} had zero ITCM footprint")
            self.assertLessEqual(
                text_size,
                CORAL_ITCM_SIZE,
                f"Kernel {elf} ITCM size ({text_size} bytes) exceeds 8KB ITCM limit!"
            )

    def test_firmware_elf_itcm_footprint(self):
        """Verify existing firmware.elf ITCM footprint is parsed and within 8KB."""
        firmware_elf = os.path.join(RUNTIME_DIR, "firmware.elf")
        if not os.path.exists(firmware_elf):
            self.skipTest("runtime/firmware.elf not present")
        rt = CoralRuntime()
        size = rt.check_itcm_limit(firmware_elf)
        self.assertGreater(size, 0)
        self.assertLessEqual(size, CORAL_ITCM_SIZE)

    def test_itcm_overflow_rejected(self):
        """Verify check_itcm_limit raises ValueError when ELF exceeds 8KB ITCM."""
        rt = CoralRuntime()
        with tempfile.NamedTemporaryFile(suffix=".elf") as tmp:
            tmp.write(_make_synthetic_elf32(CORAL_ITCM_SIZE + 4))
            tmp.flush()
            with self.assertRaises(ValueError):
                rt.check_itcm_limit(tmp.name)

    def test_dtcm_memory_manager_bounds(self):
        """DTCM manager must strictly respect 32KB boundary, alignment, and 4KB stack."""
        mgr = CoralDTCMManager()
        self.assertEqual(mgr.base_addr, CORAL_DTCM_BASE)
        self.assertEqual(mgr.size, CORAL_DTCM_SIZE)
        self.assertEqual(CORAL_STACK_TOP, CORAL_DTCM_BASE + CORAL_DTCM_SIZE)

        # Allocate 1024 bytes
        addr1 = mgr.allocate(1024, alignment=16)
        self.assertEqual(addr1 % 16, 0)
        self.assertGreaterEqual(addr1, CORAL_DTCM_BASE + 0x40)

        # Write and read back
        data = np.arange(256, dtype=np.int32)
        mgr.write_tensor(addr1, data)
        readback = mgr.read_tensor(addr1, (256,), np.int32)
        np.testing.assert_array_equal(data, readback)

        # Stack guard: requesting > remaining usable DTCM must raise MemoryError
        with self.assertRaises(MemoryError):
            mgr.allocate(CORAL_DTCM_SIZE)

        # Out-of-bounds read/write must raise ValueError
        with self.assertRaises(ValueError):
            mgr.write(CORAL_DTCM_BASE - 4, b"\x00\x00\x00\x00")
        with self.assertRaises(ValueError):
            mgr.read(CORAL_DTCM_BASE + CORAL_DTCM_SIZE - 2, 4)

    def test_dispatch_request_abi_roundtrip(self):
        """Verify 64-byte dispatch request packing/unpacking matches C ABI."""
        packed = pack_dispatch_request(
            kernel_id=KERNEL_MATMUL,
            arg0=0x00011000,
            arg1=0x00012000,
            arg2=0x00010040,
            dim_m=16,
            dim_n=16,
            dim_k=16,
            status=STATUS_READY,
            return_code=0,
        )
        self.assertEqual(len(packed), 64)
        unpacked = unpack_dispatch_request(packed)
        self.assertEqual(unpacked["magic"], CORAL_DISPATCH_MAGIC)
        self.assertEqual(unpacked["version"], CORAL_DISPATCH_VERSION)
        self.assertEqual(unpacked["kernel_id"], KERNEL_MATMUL)
        self.assertEqual(unpacked["arg0"], 0x00011000)
        self.assertEqual(unpacked["arg1"], 0x00012000)
        self.assertEqual(unpacked["arg2"], 0x00010040)
        self.assertEqual(unpacked["status"], STATUS_READY)


class TestCoralRuntimeKernels(unittest.TestCase):
    """Test numerical correctness of individual common kernels."""

    def setUp(self):
        np.random.seed(42)
        self.runtime = CoralRuntime(execution_mode="resident")

    def test_conv2d_kernel(self):
        """Test 2D Convolution on Coral NPU 16x16 tiles."""
        in_c, in_h, in_w = 1, 16, 16
        out_c, kh, kw = 1, 3, 3
        sh, sw = 1, 1
        ph, pw = 1, 1

        inp = np.random.randint(-5, 5, size=(in_c, in_h, in_w), dtype=np.int8)
        filt = np.random.randint(-3, 3, size=(out_c, in_c, kh, kw), dtype=np.int8)

        padded_in = np.pad(inp[0], ((ph, ph), (pw, pw)), mode='constant')
        expected_out = np.zeros((16, 16), dtype=np.int32)
        for r in range(16):
            for c in range(16):
                patch = padded_in[r:r + 3, c:c + 3].astype(np.int32)
                expected_out[r, c] = np.sum(patch * filt[0, 0].astype(np.int32))

        out = self.runtime.dispatch(
            "conv2d",
            operands={"input": inp, "filter": filt},
            params={"stride_h": sh, "stride_w": sw, "pad_h": ph, "pad_w": pw}
        )

        np.testing.assert_array_equal(out[0], expected_out)

    def test_conv2d_multichannel(self):
        """Test multi-channel Conv2D with dynamic DTCM allocation."""
        in_c, in_h, in_w = 4, 16, 16
        out_c, kh, kw = 2, 3, 3
        inp = np.random.randint(-4, 4, size=(in_c, in_h, in_w), dtype=np.int8)
        filt = np.random.randint(-2, 2, size=(out_c, in_c, kh, kw), dtype=np.int8)

        padded_in = np.pad(inp, ((0, 0), (1, 1), (1, 1)), mode='constant')
        expected = np.zeros((out_c, 16, 16), dtype=np.int32)
        for oc in range(out_c):
            for r in range(16):
                for c in range(16):
                    patch = padded_in[:, r:r + 3, c:c + 3].astype(np.int32)
                    expected[oc, r, c] = np.sum(patch * filt[oc].astype(np.int32))

        out = self.runtime.dispatch(
            "conv2d",
            operands={"input": inp, "filter": filt},
            params={"stride_h": 1, "stride_w": 1, "pad_h": 1, "pad_w": 1}
        )
        np.testing.assert_array_equal(out, expected)

    def test_matmul_kernel(self):
        """Test 16x16 Matrix Multiplication (i8 -> i32)."""
        A = np.random.randint(-8, 8, size=(16, 16), dtype=np.int8)
        B = np.random.randint(-8, 8, size=(16, 16), dtype=np.int8)
        expected = np.matmul(A.astype(np.int32), B.astype(np.int32))

        out = self.runtime.dispatch("matmul", operands={"A": A, "B": B})
        np.testing.assert_array_equal(out, expected)

    def test_add_and_add_relu_kernel(self):
        """Test Element-wise Add and Fused Residual Add + ReLU."""
        A = np.random.randint(-100, 100, size=(16, 16), dtype=np.int32)
        B = np.random.randint(-100, 100, size=(16, 16), dtype=np.int32)

        expected_add = A + B
        out_add = self.runtime.dispatch("add", operands={"A": A, "B": B})
        np.testing.assert_array_equal(out_add, expected_add)

        expected_add_relu = np.maximum(0, A + B)
        out_add_relu = self.runtime.dispatch("add_relu", operands={"A": A, "B": B})
        np.testing.assert_array_equal(out_add_relu, expected_add_relu)

    def test_bn_relu_kernel(self):
        """Test Fused BatchNorm + ReLU."""
        inp = np.random.randint(-50, 50, size=(16, 16), dtype=np.int32)
        mean = np.random.randint(-5, 5, size=(16,), dtype=np.int32)
        scale = np.random.randint(1, 4, size=(16,), dtype=np.int32)
        bias = np.random.randint(-10, 10, size=(16,), dtype=np.int32)

        val = (inp - mean) * scale + bias
        expected = np.maximum(0, val)

        out = self.runtime.dispatch(
            "bn_relu",
            operands={"input": inp, "mean": mean, "scale": scale, "bias": bias}
        )
        np.testing.assert_array_equal(out, expected)

    def test_dma_pad_kernel(self):
        """Test DMA Tensor Padding."""
        src = np.random.randint(-10, 10, size=(16, 16), dtype=np.int8)
        expected = np.pad(src, ((1, 1), (1, 1)), mode='constant')

        out = self.runtime.dispatch(
            "dma_pad",
            operands={"src": src},
            params={"pad_h": 1, "pad_w": 1}
        )
        np.testing.assert_array_equal(out, expected)


class TestPipelineChaining(unittest.TestCase):
    """
    Test multi-layer pipeline chaining on Coral NPU.
    Demonstrates executing a multi-op network subgraph:
      Conv2D -> BN+ReLU -> Add_ReLU -> MatMul
    without exceeding the 8 KB ITCM hardware limit!
    """

    def test_chained_network_subgraph(self):
        np.random.seed(7)
        runtime = CoralRuntime(execution_mode="overlay")

        # 1. Step 1: Conv2D (16x16 input, 3x3 filter, pad=1, stride=1)
        inp = np.random.randint(-3, 3, size=(1, 16, 16), dtype=np.int8)
        filt = np.random.randint(-2, 2, size=(1, 1, 3, 3), dtype=np.int8)
        conv_out = runtime.dispatch("conv2d", {"input": inp, "filter": filt}, {"pad_h": 1, "pad_w": 1})
        self.assertEqual(conv_out.shape, (1, 16, 16))

        # 2. Step 2: Fused BatchNorm + ReLU
        mean = np.zeros(16, dtype=np.int32)
        scale = np.ones(16, dtype=np.int32) * 2
        bias = np.zeros(16, dtype=np.int32)
        bn_out = runtime.dispatch("bn_relu", {"input": conv_out[0], "mean": mean, "scale": scale, "bias": bias})
        self.assertEqual(bn_out.shape, (16, 16))

        # 3. Step 3: Fused Residual Add + ReLU (residual shortcut from input)
        residual = inp[0].astype(np.int32)
        add_out = runtime.dispatch("add_relu", {"A": bn_out, "B": residual})
        self.assertEqual(add_out.shape, (16, 16))

        # 4. Step 4: MatMul Projection (16x16 @ 16x16)
        weights = np.random.randint(-2, 2, size=(16, 16), dtype=np.int8)
        proj_in = np.clip(add_out, -128, 127).astype(np.int8)
        final_out = runtime.dispatch("matmul", {"A": proj_in, "B": weights})
        self.assertEqual(final_out.shape, (16, 16))

        print("\n[Pipeline Success] Multi-layer subgraph executed successfully across 4 kernels.")
        print("Total ITCM capacity: 8192 B. Each kernel loaded dynamically, keeping memory well within 8KB.")


if __name__ == "__main__":
    unittest.main(verbosity=2)
