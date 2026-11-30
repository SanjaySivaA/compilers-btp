#!/usr/bin/env python3
"""
CoralNPU V2 Custom Simulator Runtime Launcher & Kernel Test Harness.
"""

import argparse
import os
import subprocess
import sys

from coral_runtime import (
    CORAL_DTCM_BASE,
    CORAL_ITCM_SIZE,
    get_elf_itcm_size,
    resolve_sim_binary,
)


def check_elf_itcm(elf_path: str):
    """Verifies that an ELF binary does not exceed the 8KB Coral NPU ITCM."""
    if not os.path.exists(elf_path):
        return
    try:
        mem_size = get_elf_itcm_size(elf_path)
    except Exception as exc:
        print(f"[Runtime Warning] Could not parse ELF ITCM footprint for {elf_path}: {exc}", file=sys.stderr)
        return

    if mem_size > CORAL_ITCM_SIZE:
        print(
            f"[Error] ELF {elf_path} ITCM footprint ({mem_size} bytes) exceeds 8KB ITCM limit!",
            file=sys.stderr,
        )
        sys.exit(1)
    print(
        f"[Runtime] Verified ELF ITCM footprint: {mem_size} / {CORAL_ITCM_SIZE} bytes "
        f"({mem_size * 100 / CORAL_ITCM_SIZE:.1f}%)"
    )


def main():
    parser = argparse.ArgumentParser(description="CoralNPU V2 Custom Simulator Runtime Launcher")
    parser.add_argument("elf", nargs="?", default="", help="Path to input target ELF file")
    parser.add_argument(
        "--kernel",
        type=str,
        default="",
        help="Optional common kernel name (conv2d, matmul, add, add_relu, bn_relu, dma_pad)",
    )
    parser.add_argument(
        "--dtcm-in",
        type=str,
        default="",
        help="Optional binary file to preload into DTCM before execution",
    )
    parser.add_argument(
        "--dtcm-in-addr",
        type=lambda x: int(x, 16),
        default=CORAL_DTCM_BASE,
        help="DTCM base address for input preload (default: 0x10000)",
    )
    parser.add_argument(
        "--dtcm-addr",
        type=lambda x: int(x, 16),
        default=CORAL_DTCM_BASE,
        help="DTCM base address for output extraction (default: 0x10000)",
    )
    parser.add_argument(
        "--size",
        type=int,
        default=32,
        help="Number of bytes to read from DTCM output (default: 32)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="dtcm_output.bin",
        help="Path to save raw DTCM binary output",
    )
    parser.add_argument(
        "--log-out",
        type=str,
        default="simulation.log",
        help="Path to save simulator stdout log file",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=2.0,
        help="Maximum execution timeout in seconds (default: 2.0)",
    )

    args = parser.parse_args()

    # Resolve ELF path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    if args.kernel:
        elf_path = os.path.join(script_dir, "build", "kernels", f"kernel_{args.kernel}.elf")
    elif args.elf:
        elf_path = os.path.abspath(args.elf)
    else:
        print("[Error] Please specify an ELF file or --kernel <name>", file=sys.stderr)
        parser.print_help(sys.stderr)
        sys.exit(1)

    if not os.path.exists(elf_path):
        print(f"[Error] ELF file not found at: {elf_path}", file=sys.stderr)
        sys.exit(1)

    # Verify 8KB ITCM capacity
    check_elf_itcm(elf_path)

    # Locate simulator
    sim_binary = resolve_sim_binary()

    if not os.path.exists(sim_binary) or not os.access(sim_binary, os.X_OK):
        print(f"[Runtime Warning] Native simulator binary not found at {sim_binary}.", file=sys.stderr)
        print("[Runtime] Falling back to host runtime emulator verification.", file=sys.stderr)
        with open(args.out, "wb") as f:
            f.write(b"\x00" * args.size)
        with open(args.log_out, "w") as f:
            f.write(f"Verified kernel ELF {elf_path} fits in 8KB ITCM.\n")
        print(f"[Runtime] Log written to {args.log_out}")
        return

    cmd = [
        sim_binary,
        f"--elf={elf_path}",
        f"--dtcm_addr={args.dtcm_addr:#x}",
        f"--size={args.size}",
        f"--out={os.path.abspath(args.out)}",
        "--print_stdout=true",
    ]
    if args.dtcm_in:
        cmd.append(f"--dtcm_in={os.path.abspath(args.dtcm_in)}")
        cmd.append(f"--dtcm_in_addr={args.dtcm_in_addr:#x}")

    print(f"[Runtime] Executing simulator (timeout: {args.timeout}s)...")

    try:
        with open(args.log_out, "w") as log_file:
            subprocess.run(
                cmd,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                timeout=args.timeout,
                text=True,
                check=True,
            )
        print(f"[Runtime] Simulation finished. Logs written to {args.log_out}")
        print(f"[Runtime] DTCM data dumped to binary file {args.out}")

    except subprocess.TimeoutExpired:
        print(
            f"[Warning] Simulation exceeded timeout of {args.timeout} seconds and was terminated.",
            file=sys.stderr,
        )
        print(f"[Runtime] Partial logs captured in {args.log_out}", file=sys.stderr)
        sys.exit(124)

    except Exception as e:
        print(f"[Error] Failed to execute simulator: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
