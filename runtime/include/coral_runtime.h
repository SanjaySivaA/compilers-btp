#ifndef CORAL_RUNTIME_H
#define CORAL_RUNTIME_H

#include "coral_dispatch.h"
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// ============================================================================
// Direct C Runtime API (Matches CoralToLLVMPass lowering signatures)
// ============================================================================
// 1. MatMul: 16x16 Coral hardware tile matrix multiplication (i8 inputs -> i32 accum)
void coral_runtime_exec_matmul(const void *ptrA, const void *ptrB, void *ptrC);

// 2. Conv2D: 2D Convolution on Coral NPU 16x16 tiles
void coral_runtime_exec_conv2d(const void *ptrInput, const void *ptrFilter, void *ptrOutput);

// 3. Add: Element-wise tile addition
void coral_runtime_exec_add(const void *ptrA, const void *ptrB, void *ptrOut);

// 4. BN + ReLU: Fused Batch Normalization + ReLU
void coral_runtime_exec_bn_relu(const void *ptrInput, const void *ptrMean,
                                const void *ptrScale, const void *ptrBias,
                                void *ptrOut);

// 5. Add + ReLU: Fused Residual Add + ReLU
void coral_runtime_exec_add_relu(const void *ptrA, const void *ptrB, void *ptrOut);

// 6. DMA Pad: Beat-aligned memory padding & tensor copy
void coral_runtime_exec_dma_pad(const void *ptrSrc, void *ptrDst,
                                int64_t lowH, int64_t highH,
                                int64_t lowW, int64_t highW);

// ============================================================================
// Parameterized Device Kernel Implementations
// ============================================================================
// MatMul on M x K by K x N tiles (default 16x16)
int coral_kernel_matmul_impl(const int8_t *A, const int8_t *B, int32_t *C,
                            uint16_t M, uint16_t N, uint16_t K);

// Conv2D on (N, C, H, W) input with (F, C, KH, KW) filter -> (N, F, OH, OW)
int coral_kernel_conv2d_impl(const int8_t *input, const int8_t *filter, int32_t *output,
                            uint16_t in_h, uint16_t in_w, uint16_t in_c,
                            uint16_t out_c, uint16_t k_h, uint16_t k_w,
                            uint8_t stride_h, uint8_t stride_w,
                            uint8_t pad_h, uint8_t pad_w);

// Element-wise addition of 16x16 tiles
int coral_kernel_add_impl(const int32_t *A, const int32_t *B, int32_t *Out, uint32_t count);

// Fused residual add + ReLU
int coral_kernel_add_relu_impl(const int32_t *A, const int32_t *B, int32_t *Out, uint32_t count);

// Fused BatchNorm + ReLU
int coral_kernel_bn_relu_impl(const int32_t *input, const int32_t *mean,
                              const int32_t *scale, const int32_t *bias,
                              int32_t *output, uint32_t count);

// DMA Tensor padding
int coral_kernel_dma_pad_impl(const int8_t *src, int8_t *dst,
                              uint16_t src_h, uint16_t src_w,
                              uint8_t low_h, uint8_t high_h,
                              uint8_t low_w, uint8_t high_w);

// Unified Dispatch Entry Point for Hardware/Simulator
int coral_dispatch_execute(coral_dispatch_request_t *req);

#ifdef __cplusplus
}
#endif

#endif // CORAL_RUNTIME_H
