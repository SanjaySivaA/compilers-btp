#!/usr/bin/env python3
"""
Coral NPU Host Runtime & Dynamic Kernel Orchestrator.

This runtime manages kernel loading, DTCM memory allocation, and execution
dispatch for the Coral NPU accelerator, respecting its hardware constraints:
  - ITCM: 8 KB (0x00000000 - 0x00001FFF)
  - DTCM: 32 KB (0x00010000 - 0x00017FFF)
  - Tile Acceleration: 16x16 fixed tiles, INT8 inputs, INT32 accumulators.

Because models exceed the 8KB ITCM limit when compiled monolithically,
this runtime uses modular common kernels loaded dynamically or dispatched
via a resident ITCM dispatcher.
"""

from __future__ import annotations

import os
import shutil
import struct
import subprocess
import tempfile
from typing import Dict, List, Optional, Tuple, Union

try:
    import numpy as np
except ImportError:
    np = None  # Deferred until tensor operations are invoked

# ============================================================================
# Memory Map & ABI Constants
# ============================================================================
CORAL_ITCM_BASE            = 0x00000000
CORAL_ITCM_SIZE            = 8 * 1024       # 8 KB limit
CORAL_ITCM_LIMIT           = CORAL_ITCM_BASE + CORAL_ITCM_SIZE

CORAL_DTCM_BASE            = 0x00010000
CORAL_DTCM_SIZE            = 32 * 1024      # 32 KB limit
CORAL_DTCM_LIMIT           = CORAL_DTCM_BASE + CORAL_DTCM_SIZE
CORAL_STACK_TOP            = 0x00018000

CORAL_DISPATCH_REQ_ADDR    = 0x00010000     # 64-byte dispatch control header
CORAL_DEFAULT_OUTPUT_ADDR  = 0x00010040     # 16x16 i32 output buffer
CORAL_DEFAULT_INPUT_A_ADDR = 0x00011000     # Input A buffer
CORAL_DEFAULT_INPUT_B_ADDR = 0x00012000     # Input B / Weights buffer
CORAL_DEFAULT_AUX_ADDR     = 0x00013000     # Auxiliary (mean, scale, bias)
CORAL_SCRATCH_ADDR         = 0x00014000     # Workspace buffer

CORAL_DISPATCH_MAGIC       = 0x434E5055     # 'CNPU'
CORAL_DISPATCH_VERSION     = 1

# Kernel IDs
KERNEL_IDLE       = 0
KERNEL_MATMUL     = 1
KERNEL_CONV2D     = 2
KERNEL_ADD        = 3
KERNEL_ADD_RELU   = 4
KERNEL_BN_RELU    = 5
KERNEL_DMA_PAD    = 6

# Dispatch Status
STATUS_EMPTY      = 0
STATUS_READY      = 1
STATUS_RUNNING    = 2
STATUS_COMPLETE   = 3
STATUS_ERROR      = 4

KERNEL_NAMES = {
    KERNEL_MATMUL: "matmul",
    KERNEL_CONV2D: "conv2d",
    KERNEL_ADD: "add",
    KERNEL_ADD_RELU: "add_relu",
    KERNEL_BN_RELU: "bn_relu",
    KERNEL_DMA_PAD: "dma_pad",
}

KERNEL_NAME_TO_ID = {v: k for k, v in KERNEL_NAMES.items()}


# ============================================================================
# ELF & Toolchain Utilities
# ============================================================================
def get_elf_itcm_size(elf_path: str) -> int:
    """
    Compute the ITCM memory footprint (in bytes) of an ELF32 binary by
    inspecting PT_LOAD program headers mapped into the ITCM address range.
    """
    if not os.path.exists(elf_path):
        raise FileNotFoundError(f"ELF binary not found: {elf_path}")

    with open(elf_path, "rb") as f:
        header = f.read(52)
        if len(header) < 52 or header[:4] != b"\x7fELF":
            raise ValueError(f"Not a valid ELF file: {elf_path}")

        ei_class = header[4]
        ei_data = header[5]
        if ei_class != 1 or ei_data != 1:
            raise ValueError(
                f"Unsupported ELF class/endianness (class={ei_class}, data={ei_data}) in {elf_path}; "
                "expected 32-bit little-endian RISC-V ELF."
            )

        e_phoff = struct.unpack("<I", header[28:32])[0]
        e_phentsize, e_phnum = struct.unpack("<HH", header[42:46])

        itcm_max_end = 0
        itcm_total_memsz = 0
        for idx in range(e_phnum):
            f.seek(e_phoff + idx * e_phentsize)
            phdr = f.read(32)
            if len(phdr) < 32:
                break
            p_type, _p_offset, p_vaddr, _p_paddr, _p_filesz, p_memsz, _p_flags, _p_align = struct.unpack(
                "<8I", phdr
            )
            # PT_LOAD == 1; segments in ITCM start below DTCM base
            if p_type == 1 and p_memsz > 0 and CORAL_ITCM_BASE <= p_vaddr < CORAL_DTCM_BASE:
                itcm_total_memsz += p_memsz
                itcm_max_end = max(itcm_max_end, (p_vaddr - CORAL_ITCM_BASE) + p_memsz)

        return max(itcm_max_end, itcm_total_memsz)


def resolve_sim_binary(sim_binary: Optional[str] = None) -> str:
    """Locate the Coral NPU MPACT simulator binary across standard paths."""
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = []
    if sim_binary:
        candidates.append(sim_binary)
    if os.environ.get("CORAL_SIM_BINARY"):
        candidates.append(os.environ["CORAL_SIM_BINARY"])
    candidates.extend([
        os.path.abspath(os.path.join(base_dir, "../third_party/coral-mpact/bazel-bin/sim/coral_runtime")),
        os.path.expanduser("~/coralnpu-mpact/bazel-bin/sim/coral_runtime"),
    ])
    for candidate in candidates:
        if candidate and os.path.exists(candidate):
            return candidate
    return candidates[0]


# ============================================================================
# Coral NPU DTCM Memory Manager
# ============================================================================
class CoralDTCMManager:
    """Manages memory allocations and data transfers in Coral NPU DTCM (32 KB)."""

    def __init__(self, base_addr: int = CORAL_DTCM_BASE, size: int = CORAL_DTCM_SIZE):
        self.base_addr = base_addr
        self.size = size
        self.limit = base_addr + size
        self.memory = bytearray(size)
        self.free_offset = 0x0040  # reserve first 64 bytes for dispatch request

    def reset(self):
        """Reset memory and allocation pointer (preserving control block layout)."""
        self.memory = bytearray(self.size)
        self.free_offset = 0x0040

    def allocate(self, num_bytes: int, alignment: int = 16) -> int:
        """Allocate a contiguous block in DTCM, aligned to boundary."""
        if alignment <= 0 or (alignment & (alignment - 1)) != 0:
            raise ValueError(f"Alignment must be a positive power of 2, got {alignment}")
        aligned_offset = (self.free_offset + (alignment - 1)) & ~(alignment - 1)
        if aligned_offset + num_bytes > (self.size - 0x1000):  # preserve 4KB stack
            raise MemoryError(
                f"Out of Coral DTCM memory: requested {num_bytes} bytes at offset 0x{aligned_offset:04x}, "
                f"DTCM usable limit is {self.size - 0x1000} bytes (4KB reserved for stack)."
            )
        self.free_offset = aligned_offset + num_bytes
        return self.base_addr + aligned_offset

    def write(self, addr: int, data: bytes):
        """Write raw bytes into DTCM."""
        if addr < self.base_addr or (addr + len(data)) > self.limit:
            raise ValueError(
                f"DTCM write out of bounds: [0x{addr:08x}, 0x{addr+len(data):08x}) "
                f"not in [0x{self.base_addr:08x}, 0x{self.limit:08x})"
            )
        offset = addr - self.base_addr
        self.memory[offset:offset + len(data)] = data

    def read(self, addr: int, length: int) -> bytes:
        """Read raw bytes from DTCM."""
        if addr < self.base_addr or (addr + length) > self.limit:
            raise ValueError(
                f"DTCM read out of bounds: [0x{addr:08x}, 0x{addr+length:08x}) "
                f"not in [0x{self.base_addr:08x}, 0x{self.limit:08x})"
            )
        offset = addr - self.base_addr
        return bytes(self.memory[offset:offset + length])

    def write_tensor(self, addr: int, tensor: np.ndarray):
        """Write numpy array into DTCM with proper byte format."""
        raw_bytes = np.ascontiguousarray(tensor).tobytes()
        self.write(addr, raw_bytes)

    def read_tensor(self, addr: int, shape: Tuple[int, ...], dtype: np.dtype) -> np.ndarray:
        """Read DTCM memory as a typed numpy array."""
        dtype = np.dtype(dtype)
        total_bytes = int(np.prod(shape)) * dtype.itemsize
        raw_bytes = self.read(addr, total_bytes)
        return np.frombuffer(raw_bytes, dtype=dtype).reshape(shape).copy()


# ============================================================================
# Dispatch Request Serialization (64 bytes)
# ============================================================================
_DISPATCH_STRUCT_FMT = "<I H H H h I I I I I H H H H H H H H H B B B B B B I I"


def pack_dispatch_request(
    kernel_id: int,
    arg0: int = 0,
    arg1: int = 0,
    arg2: int = 0,
    arg3: int = 0,
    arg4: int = 0,
    dim_m: int = 16,
    dim_n: int = 16,
    dim_k: int = 16,
    channels_in: int = 1,
    channels_out: int = 1,
    input_h: int = 16,
    input_w: int = 16,
    kernel_h: int = 3,
    kernel_w: int = 3,
    stride_h: int = 1,
    stride_w: int = 1,
    dilation_h: int = 1,
    dilation_w: int = 1,
    pad_h: int = 0,
    pad_w: int = 0,
    status: int = STATUS_READY,
    return_code: int = 0,
) -> bytes:
    """Pack a 64-byte Coral NPU dispatch request struct."""
    data = struct.pack(
        _DISPATCH_STRUCT_FMT,
        CORAL_DISPATCH_MAGIC,
        CORAL_DISPATCH_VERSION,
        kernel_id,
        status,
        return_code,
        arg0,
        arg1,
        arg2,
        arg3,
        arg4,
        dim_m,
        dim_n,
        dim_k,
        channels_in,
        channels_out,
        input_h,
        input_w,
        kernel_h,
        kernel_w,
        stride_h,
        stride_w,
        dilation_h,
        dilation_w,
        pad_h,
        pad_w,
        0,  # extra_flags
        0   # reserved
    )
    assert len(data) == 64, f"Dispatch request struct must be 64 bytes, got {len(data)}"
    return data


def unpack_dispatch_request(data: bytes) -> Dict[str, Union[int, str]]:
    """Unpack a 64-byte Coral NPU dispatch request struct."""
    if len(data) < 64:
        raise ValueError(f"Expected at least 64 bytes for dispatch request, got {len(data)}")
    fields = struct.unpack(_DISPATCH_STRUCT_FMT, data[:64])
    return {
        "magic": fields[0],
        "version": fields[1],
        "kernel_id": fields[2],
        "status": fields[3],
        "return_code": fields[4],
        "arg0": fields[5],
        "arg1": fields[6],
        "arg2": fields[7],
        "arg3": fields[8],
        "arg4": fields[9],
        "dim_m": fields[10],
        "dim_n": fields[11],
        "dim_k": fields[12],
        "channels_in": fields[13],
        "channels_out": fields[14],
        "input_h": fields[15],
        "input_w": fields[16],
        "kernel_h": fields[17],
        "kernel_w": fields[18],
        "stride_h": fields[19],
        "stride_w": fields[20],
        "dilation_h": fields[21],
        "dilation_w": fields[22],
        "pad_h": fields[23],
        "pad_w": fields[24],
        "extra_flags": fields[25],
    }


# ============================================================================
# Coral NPU Host Runtime Class
# ============================================================================
class CoralRuntime:
    """
    Host Runtime managing kernel library loading, DTCM data marshaling,
    and Coral NPU execution.
    """

    def __init__(
        self,
        kernel_dir: Optional[str] = None,
        sim_binary: Optional[str] = None,
        execution_mode: str = "resident"  # "resident" or "overlay"
    ):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        self.runtime_dir = base_dir
        self.kernel_dir = kernel_dir or os.path.join(base_dir, "build", "kernels")
        self.sim_binary = resolve_sim_binary(sim_binary)
        if execution_mode not in ("resident", "overlay"):
            raise ValueError(f"Invalid execution_mode '{execution_mode}'; expected 'resident' or 'overlay'")
        self.execution_mode = execution_mode
        self.dtcm = CoralDTCMManager()

    def check_itcm_limit(self, elf_path: str) -> int:
        """Verify an ELF fits inside the 8KB ITCM capacity."""
        mem_size = get_elf_itcm_size(elf_path)
        if mem_size > CORAL_ITCM_SIZE:
            raise ValueError(
                f"Binary {elf_path} ITCM footprint exceeds 8KB ITCM! Size: {mem_size} bytes."
            )
        return mem_size

    def link_elf(self, object_files: List[str], output_elf: str) -> str:
        """
        Link compiled RISC-V object files (e.g. from coral-mlir -> llc) with
        Coral startup code, linker script, and libcoral_kernels.a.
        """
        linker_script = os.path.join(self.runtime_dir, "linker.ld")
        start_obj = os.path.join(self.kernel_dir, "start.o")
        kernels_lib = os.path.join(self.kernel_dir, "libcoral_kernels.a")

        for required in (linker_script, start_obj, kernels_lib):
            if not os.path.exists(required):
                raise FileNotFoundError(
                    f"Missing runtime link artifact: {required}. Run scripts/build_kernels.sh first."
                )

        ld_lld = shutil.which("ld.lld") or "/usr/lib/llvm-18/bin/ld.lld"
        if os.path.exists(ld_lld):
            cmd = [ld_lld, "-T", linker_script, start_obj, *object_files, kernels_lib, "-o", output_elf]
        else:
            gcc = shutil.which("riscv-none-elf-gcc") or shutil.which("riscv32-unknown-elf-gcc") or shutil.which("riscv64-unknown-elf-gcc")
            if not gcc:
                raise RuntimeError("No RISC-V linker found (tried ld.lld, riscv-none-elf-gcc, riscv32/64-unknown-elf-gcc)")
            cmd = [gcc, "-march=rv32imf", "-mabi=ilp32", "-T", linker_script, "-nostdlib",
                   start_obj, *object_files, kernels_lib, "-o", output_elf]

        subprocess.run(cmd, check=True)
        self.check_itcm_limit(output_elf)
        return output_elf

    def execute_kernel_software_fallback(self, req_dict: Dict[str, Union[int, str]]):
        """
        Bit-accurate reference emulation of Coral NPU hardware kernels.
        Executes directly on DTCM memory.
        """
        kid = req_dict["kernel_id"]
        if kid == KERNEL_MATMUL:
            A = self.dtcm.read_tensor(req_dict["arg0"], (req_dict["dim_m"], req_dict["dim_k"]), np.int8)
            B = self.dtcm.read_tensor(req_dict["arg1"], (req_dict["dim_k"], req_dict["dim_n"]), np.int8)
            C = np.matmul(A.astype(np.int32), B.astype(np.int32))
            self.dtcm.write_tensor(req_dict["arg2"], C)

        elif kid == KERNEL_CONV2D:
            in_h, in_w = req_dict["input_h"], req_dict["input_w"]
            in_c, out_c = req_dict["channels_in"], req_dict["channels_out"]
            kh, kw = req_dict["kernel_h"], req_dict["kernel_w"]
            sh, sw = req_dict["stride_h"], req_dict["stride_w"]
            ph, pw = req_dict["pad_h"], req_dict["pad_w"]

            in_data = self.dtcm.read_tensor(req_dict["arg0"], (in_c, in_h, in_w), np.int8)
            filter_data = self.dtcm.read_tensor(req_dict["arg1"], (out_c, in_c, kh, kw), np.int8)

            out_h = (in_h + 2 * ph - kh) // sh + 1
            out_w = (in_w + 2 * pw - kw) // sw + 1
            out = np.zeros((out_c, out_h, out_w), dtype=np.int32)

            padded_in = np.pad(in_data, ((0, 0), (ph, ph), (pw, pw)), mode='constant')

            for oc in range(out_c):
                for oh in range(out_h):
                    for ow in range(out_w):
                        ih = oh * sh
                        iw = ow * sw
                        patch = padded_in[:, ih:ih + kh, iw:iw + kw].astype(np.int32)
                        filt = filter_data[oc].astype(np.int32)
                        out[oc, oh, ow] = np.sum(patch * filt)

            self.dtcm.write_tensor(req_dict["arg2"], out)

        elif kid == KERNEL_ADD:
            count = req_dict["dim_m"] * req_dict["dim_n"]
            A = self.dtcm.read_tensor(req_dict["arg0"], (count,), np.int32)
            B = self.dtcm.read_tensor(req_dict["arg1"], (count,), np.int32)
            Out = A + B
            self.dtcm.write_tensor(req_dict["arg2"], Out)

        elif kid == KERNEL_ADD_RELU:
            count = req_dict["dim_m"] * req_dict["dim_n"]
            A = self.dtcm.read_tensor(req_dict["arg0"], (count,), np.int32)
            B = self.dtcm.read_tensor(req_dict["arg1"], (count,), np.int32)
            Out = np.maximum(0, A + B)
            self.dtcm.write_tensor(req_dict["arg2"], Out)

        elif kid == KERNEL_BN_RELU:
            count = req_dict["dim_m"] * req_dict["dim_n"]
            inp = self.dtcm.read_tensor(req_dict["arg0"], (count,), np.int32)
            mean = self.dtcm.read_tensor(req_dict["arg1"], (16,), np.int32) if req_dict["arg1"] else None
            scale = self.dtcm.read_tensor(req_dict["arg2"], (16,), np.int32) if req_dict["arg2"] else None
            bias = self.dtcm.read_tensor(req_dict["arg3"], (16,), np.int32) if req_dict["arg3"] else None

            val = inp.copy()
            if mean is not None:
                val = val - np.resize(mean, count)
            if scale is not None:
                val = val * np.resize(scale, count)
            if bias is not None:
                val = val + np.resize(bias, count)

            out = np.maximum(0, val)
            self.dtcm.write_tensor(req_dict["arg4"], out)

        elif kid == KERNEL_DMA_PAD:
            src_h, src_w = req_dict["input_h"], req_dict["input_w"]
            pad_h, pad_w = req_dict["pad_h"], req_dict["pad_w"]
            src = self.dtcm.read_tensor(req_dict["arg0"], (src_h, src_w), np.int8)
            dst = np.pad(src, ((pad_h, pad_h), (pad_w, pad_w)), mode='constant')
            self.dtcm.write_tensor(req_dict["arg1"], dst)

        else:
            raise ValueError(f"Unsupported kernel ID in software fallback: {kid}")

        # Update status in DTCM
        req_dict["status"] = STATUS_COMPLETE
        req_dict["return_code"] = 0
        packed = pack_dispatch_request(
            kernel_id=req_dict["kernel_id"],
            arg0=req_dict["arg0"], arg1=req_dict["arg1"], arg2=req_dict["arg2"],
            arg3=req_dict["arg3"], arg4=req_dict["arg4"],
            dim_m=req_dict["dim_m"], dim_n=req_dict["dim_n"], dim_k=req_dict["dim_k"],
            channels_in=req_dict["channels_in"], channels_out=req_dict["channels_out"],
            input_h=req_dict["input_h"], input_w=req_dict["input_w"],
            kernel_h=req_dict["kernel_h"], kernel_w=req_dict["kernel_w"],
            stride_h=req_dict["stride_h"], stride_w=req_dict["stride_w"],
            dilation_h=req_dict["dilation_h"], dilation_w=req_dict["dilation_w"],
            pad_h=req_dict["pad_h"], pad_w=req_dict["pad_w"],
            status=STATUS_COMPLETE, return_code=0
        )
        self.dtcm.write(CORAL_DISPATCH_REQ_ADDR, packed)

    def dispatch(
        self,
        kernel_name: str,
        operands: Dict[str, np.ndarray],
        params: Optional[Dict[str, int]] = None
    ) -> np.ndarray:
        """
        Dispatches a kernel to Coral NPU:
        1. Checks 8KB ITCM limit of kernel ELF.
        2. Allocates and marshals operand buffers in DTCM (32KB layout).
        3. Writes 64-byte dispatch request at 0x00010000.
        4. Executes on Coral NPU simulator (or accurate software fallback).
        5. Returns the result tensor.
        """
        params = params or {}
        kernel_id = KERNEL_NAME_TO_ID.get(kernel_name)
        if kernel_id is None:
            raise ValueError(f"Unknown Coral kernel: {kernel_name}")

        # Choose ELF target based on execution mode
        if self.execution_mode == "overlay":
            elf_name = f"kernel_{kernel_name}.elf"
        else:
            elf_name = "resident_dispatcher.elf"

        elf_path = os.path.join(self.kernel_dir, elf_name)
        if os.path.exists(elf_path):
            self.check_itcm_limit(elf_path)

        # Reset DTCM allocator for this dispatch so buffers never overlap
        self.dtcm.reset()

        # Marshall inputs into DTCM
        if kernel_name == "matmul":
            A = np.asarray(operands["A"], dtype=np.int8)
            B = np.asarray(operands["B"], dtype=np.int8)
            M, K = A.shape
            K2, N = B.shape
            assert K == K2, f"Shape mismatch in matmul: {A.shape} vs {B.shape}"
            out_shape = (M, N)
            out_dtype = np.int32

            out_addr = self.dtcm.allocate(M * N * 4)
            arg0_addr = self.dtcm.allocate(A.nbytes)
            arg1_addr = self.dtcm.allocate(B.nbytes)
            self.dtcm.write_tensor(arg0_addr, A)
            self.dtcm.write_tensor(arg1_addr, B)
            req_bytes = pack_dispatch_request(
                kernel_id=kernel_id,
                arg0=arg0_addr, arg1=arg1_addr, arg2=out_addr,
                dim_m=M, dim_n=N, dim_k=K
            )

        elif kernel_name == "conv2d":
            inp = np.asarray(operands["input"], dtype=np.int8)
            if inp.ndim == 4 and inp.shape[0] == 1:
                inp = inp[0]
            filt = np.asarray(operands["filter"], dtype=np.int8)
            in_c, in_h, in_w = inp.shape
            out_c, filt_in_c, kh, kw = filt.shape
            assert in_c == filt_in_c, f"Channel mismatch in conv2d: {in_c} vs {filt_in_c}"
            sh = params.get("stride_h", 1)
            sw = params.get("stride_w", 1)
            ph = params.get("pad_h", 0)
            pw = params.get("pad_w", 0)

            out_h = (in_h + 2 * ph - kh) // sh + 1
            out_w = (in_w + 2 * pw - kw) // sw + 1
            out_shape = (out_c, out_h, out_w)
            out_dtype = np.int32

            out_addr = self.dtcm.allocate(out_c * out_h * out_w * 4)
            arg0_addr = self.dtcm.allocate(inp.nbytes)
            arg1_addr = self.dtcm.allocate(filt.nbytes)
            self.dtcm.write_tensor(arg0_addr, inp)
            self.dtcm.write_tensor(arg1_addr, filt)
            req_bytes = pack_dispatch_request(
                kernel_id=kernel_id,
                arg0=arg0_addr, arg1=arg1_addr, arg2=out_addr,
                channels_in=in_c, channels_out=out_c,
                input_h=in_h, input_w=in_w,
                kernel_h=kh, kernel_w=kw,
                stride_h=sh, stride_w=sw,
                pad_h=ph, pad_w=pw
            )

        elif kernel_name in ("add", "add_relu"):
            A = np.asarray(operands["A"], dtype=np.int32)
            B = np.asarray(operands["B"], dtype=np.int32)
            assert A.shape == B.shape, f"Shape mismatch in {kernel_name}: {A.shape} vs {B.shape}"
            out_shape = A.shape
            out_dtype = np.int32

            out_addr = self.dtcm.allocate(A.nbytes)
            arg0_addr = self.dtcm.allocate(A.nbytes)
            arg1_addr = self.dtcm.allocate(B.nbytes)
            self.dtcm.write_tensor(arg0_addr, A)
            self.dtcm.write_tensor(arg1_addr, B)
            req_bytes = pack_dispatch_request(
                kernel_id=kernel_id,
                arg0=arg0_addr, arg1=arg1_addr, arg2=out_addr,
                dim_m=A.shape[0] if len(A.shape) > 0 else 1,
                dim_n=A.shape[1] if len(A.shape) > 1 else int(np.prod(A.shape))
            )

        elif kernel_name == "bn_relu":
            inp = np.asarray(operands["input"], dtype=np.int32)
            mean = operands.get("mean")
            scale = operands.get("scale")
            bias = operands.get("bias")

            out_shape = inp.shape
            out_dtype = np.int32
            out_addr = self.dtcm.allocate(inp.nbytes)
            arg0_addr = self.dtcm.allocate(inp.nbytes)
            self.dtcm.write_tensor(arg0_addr, inp)

            if mean is not None:
                mean_arr = np.asarray(mean, dtype=np.int32)
                arg1_addr = self.dtcm.allocate(mean_arr.nbytes)
                self.dtcm.write_tensor(arg1_addr, mean_arr)
            else:
                arg1_addr = 0

            if scale is not None:
                scale_arr = np.asarray(scale, dtype=np.int32)
                arg2_addr = self.dtcm.allocate(scale_arr.nbytes)
                self.dtcm.write_tensor(arg2_addr, scale_arr)
            else:
                arg2_addr = 0

            if bias is not None:
                bias_arr = np.asarray(bias, dtype=np.int32)
                arg3_addr = self.dtcm.allocate(bias_arr.nbytes)
                self.dtcm.write_tensor(arg3_addr, bias_arr)
            else:
                arg3_addr = 0

            req_bytes = pack_dispatch_request(
                kernel_id=kernel_id,
                arg0=arg0_addr, arg1=arg1_addr, arg2=arg2_addr,
                arg3=arg3_addr, arg4=out_addr,
                dim_m=inp.shape[0] if len(inp.shape) > 0 else 1,
                dim_n=inp.shape[1] if len(inp.shape) > 1 else int(np.prod(inp.shape))
            )

        elif kernel_name == "dma_pad":
            src = np.asarray(operands["src"], dtype=np.int8)
            src_h, src_w = src.shape
            ph = params.get("pad_h", 1)
            pw = params.get("pad_w", 1)
            dst_h = src_h + 2 * ph
            dst_w = src_w + 2 * pw
            out_shape = (dst_h, dst_w)
            out_dtype = np.int8

            out_addr = self.dtcm.allocate(dst_h * dst_w)
            arg0_addr = self.dtcm.allocate(src.nbytes)
            self.dtcm.write_tensor(arg0_addr, src)
            req_bytes = pack_dispatch_request(
                kernel_id=kernel_id,
                arg0=arg0_addr, arg1=out_addr,
                input_h=src_h, input_w=src_w,
                pad_h=ph, pad_w=pw
            )
        else:
            raise ValueError(f"Unhandled kernel: {kernel_name}")

        # Write request block into DTCM base (0x00010000)
        self.dtcm.write(CORAL_DISPATCH_REQ_ADDR, req_bytes)

        # Run via hardware simulator if executable & present, otherwise software reference
        used_sim = False
        if os.path.exists(self.sim_binary) and os.access(self.sim_binary, os.X_OK) and os.path.exists(elf_path):
            with tempfile.TemporaryDirectory(prefix="coral_sim_") as tmpdir:
                dtcm_in_bin = os.path.join(tmpdir, "dtcm_in.bin")
                dtcm_out_bin = os.path.join(tmpdir, "dtcm_out.bin")
                with open(dtcm_in_bin, "wb") as f:
                    f.write(self.dtcm.memory)
                cmd = [
                    self.sim_binary,
                    f"--elf={elf_path}",
                    f"--dtcm_in={dtcm_in_bin}",
                    f"--dtcm_in_addr={CORAL_DTCM_BASE:#x}",
                    f"--dtcm_addr={CORAL_DTCM_BASE:#x}",
                    f"--size={CORAL_DTCM_SIZE}",
                    f"--out={dtcm_out_bin}",
                    "--print_stdout=false",
                ]
                try:
                    subprocess.run(cmd, check=True)
                    with open(dtcm_out_bin, "rb") as f:
                        self.dtcm.memory = bytearray(f.read())
                    used_sim = True
                except PermissionError:
                    used_sim = False
        if not used_sim:
            req_dict = unpack_dispatch_request(req_bytes)
            self.execute_kernel_software_fallback(req_dict)

        # Verify status
        resp = unpack_dispatch_request(self.dtcm.read(CORAL_DISPATCH_REQ_ADDR, 64))
        if resp["status"] != STATUS_COMPLETE:
            raise RuntimeError(
                f"Kernel {kernel_name} failed with status {resp['status']}, code {resp['return_code']}"
            )

        # Read back result tensor
        return self.dtcm.read_tensor(out_addr, out_shape, out_dtype)


if __name__ == "__main__":
    print("[CoralRuntime] Initialized successfully.")
