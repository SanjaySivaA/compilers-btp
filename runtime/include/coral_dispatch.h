#ifndef CORAL_DISPATCH_H
#define CORAL_DISPATCH_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Coral NPU Hardware Memory Layout Specification
// ============================================================================
// Instruction Tightly Coupled Memory (ITCM): 8 KB (0x00000000 - 0x00001FFF)
#define CORAL_ITCM_BASE            0x00000000u
#define CORAL_ITCM_SIZE            (8u * 1024u)  // 8192 bytes
#define CORAL_ITCM_LIMIT           (CORAL_ITCM_BASE + CORAL_ITCM_SIZE)

// Data Tightly Coupled Memory (DTCM): 32 KB (0x00010000 - 0x00017FFF)
#define CORAL_DTCM_BASE            0x00010000u
#define CORAL_DTCM_SIZE            (32u * 1024u) // 32768 bytes
#define CORAL_DTCM_LIMIT           (CORAL_DTCM_BASE + CORAL_DTCM_SIZE)

// Top of DTCM used for Stack Pointer (grows downwards)
#define CORAL_STACK_TOP            0x00018000u

// Standard DTCM Partitions for Runtime Library Dispatch
#define CORAL_DISPATCH_REQ_ADDR    0x00010000u   // 64-byte Dispatch Control Block
#define CORAL_DEFAULT_OUTPUT_ADDR  0x00010040u   // Output tile buffer (16x16 i32 = 1024 bytes)
#define CORAL_DEFAULT_INPUT_A_ADDR 0x00011000u   // Primary input buffer (16x16 i8 or i32)
#define CORAL_DEFAULT_INPUT_B_ADDR 0x00012000u   // Secondary input / weights buffer
#define CORAL_DEFAULT_AUX_ADDR     0x00013000u   // Auxiliary parameters (scale, bias, mean, pad)
#define CORAL_SCRATCH_ADDR         0x00014000u   // Intermediate scratch workspace

// Alignment constraints
#define CORAL_BEAT_ALIGNMENT       16u  // 128-bit DMA / Vector beat alignment
#define CORAL_TILE_SIZE            16u  // Hardware accelerator tile dimension: 16x16

// ============================================================================
// Dispatch Protocol Definitions
// ============================================================================
#define CORAL_DISPATCH_MAGIC       0x434E5055u   // ASCII 'CNPU'
#define CORAL_DISPATCH_VERSION     1u

typedef enum coral_kernel_id {
    CORAL_KERNEL_IDLE       = 0,
    CORAL_KERNEL_MATMUL     = 1,
    CORAL_KERNEL_CONV2D     = 2,
    CORAL_KERNEL_ADD        = 3,
    CORAL_KERNEL_ADD_RELU   = 4,
    CORAL_KERNEL_BN_RELU    = 5,
    CORAL_KERNEL_DMA_PAD    = 6,
    CORAL_KERNEL_MAX
} coral_kernel_id_t;

typedef enum coral_dispatch_status {
    CORAL_STATUS_EMPTY      = 0,
    CORAL_STATUS_READY      = 1,
    CORAL_STATUS_RUNNING    = 2,
    CORAL_STATUS_COMPLETE   = 3,
    CORAL_STATUS_ERROR      = 4
} coral_dispatch_status_t;

// ============================================================================
// Standardized Coral NPU Dispatch Request Block (64 bytes, 16-byte aligned)
// ============================================================================
typedef struct __attribute__((aligned(16))) coral_dispatch_request {
    uint32_t magic;                 // 0x00: Magic header (CORAL_DISPATCH_MAGIC)
    uint16_t version;               // 0x04: Protocol version (1)
    uint16_t kernel_id;             // 0x06: Target kernel ID (coral_kernel_id_t)

    uint16_t status;                // 0x08: Current execution status
    int16_t  return_code;           // 0x0A: Kernel execution return code (0 = success)

    // Operand pointers (in DTCM address space: 0x00010000 - 0x00017FFF)
    uint32_t arg0;                  // 0x0C: Buffer 0 (e.g. Input A / LHS / Src)
    uint32_t arg1;                  // 0x10: Buffer 1 (e.g. Input B / RHS / Filter / Dst)
    uint32_t arg2;                  // 0x14: Buffer 2 (e.g. Output / Bias)
    uint32_t arg3;                  // 0x18: Buffer 3 (e.g. Mean / Low pad)
    uint32_t arg4;                  // 0x1C: Buffer 4 (e.g. Scale / High pad)

    // Tensor Dimensions & Tiling Parameters
    uint16_t dim_m;                 // 0x20: M dimension (rows of LHS / Output)
    uint16_t dim_n;                 // 0x22: N dimension (columns of RHS / Output)
    uint16_t dim_k;                 // 0x24: K reduction dimension
    uint16_t channels_in;           // 0x26: Input channels (for Conv2D)

    uint16_t channels_out;          // 0x28: Output channels / filters (for Conv2D)
    uint16_t input_h;               // 0x2A: Input spatial height
    uint16_t input_w;               // 0x2C: Input spatial width
    uint16_t kernel_h;              // 0x2E: Filter kernel height

    uint16_t kernel_w;              // 0x30: Filter kernel width
    uint8_t  stride_h;              // 0x32: Spatial stride H
    uint8_t  stride_w;              // 0x33: Spatial stride W
    uint8_t  dilation_h;            // 0x34: Spatial dilation H
    uint8_t  dilation_w;            // 0x35: Spatial dilation W
    uint8_t  pad_h;                 // 0x36: Spatial padding H
    uint8_t  pad_w;                 // 0x37: Spatial padding W

    uint32_t extra_flags;           // 0x38: Reserved / precision flags (e.g. 0=i8/i32, 1=fp32)
    uint32_t reserved;              // 0x3C: Alignment padding to exactly 64 bytes
} coral_dispatch_request_t;

#if defined(__cplusplus)
static_assert(sizeof(coral_dispatch_request_t) == 64, "coral_dispatch_request_t must be 64 bytes");
#else
_Static_assert(sizeof(coral_dispatch_request_t) == 64, "coral_dispatch_request_t must be 64 bytes");
#endif

#ifdef __cplusplus
}
#endif

#endif // CORAL_DISPATCH_H
