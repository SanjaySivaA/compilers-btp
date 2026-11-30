#include "coral_runtime.h"

int coral_dispatch_execute(coral_dispatch_request_t *req) {
    if (!req) return -1;
    if (req->magic != CORAL_DISPATCH_MAGIC) return -2;
    if (req->version != CORAL_DISPATCH_VERSION) return -3;

    req->status = CORAL_STATUS_RUNNING;
    int ret = 0;

    switch (req->kernel_id) {
        case CORAL_KERNEL_MATMUL: {
            const int8_t *A = (const int8_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
            const int8_t *B = (const int8_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_INPUT_B_ADDR);
            int32_t *C = (int32_t *)(uintptr_t)(req->arg2 ? req->arg2 : CORAL_DEFAULT_OUTPUT_ADDR);
            uint16_t M = req->dim_m ? req->dim_m : 16;
            uint16_t N = req->dim_n ? req->dim_n : 16;
            uint16_t K = req->dim_k ? req->dim_k : 16;
            ret = coral_kernel_matmul_impl(A, B, C, M, N, K);
            break;
        }
        case CORAL_KERNEL_CONV2D: {
            const int8_t *in = (const int8_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
            const int8_t *flt = (const int8_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_INPUT_B_ADDR);
            int32_t *out = (int32_t *)(uintptr_t)(req->arg2 ? req->arg2 : CORAL_DEFAULT_OUTPUT_ADDR);
            uint16_t in_h = req->input_h ? req->input_h : 16;
            uint16_t in_w = req->input_w ? req->input_w : 16;
            uint16_t in_c = req->channels_in ? req->channels_in : 1;
            uint16_t out_c = req->channels_out ? req->channels_out : 1;
            uint16_t k_h = req->kernel_h ? req->kernel_h : 3;
            uint16_t k_w = req->kernel_w ? req->kernel_w : 3;
            uint8_t s_h = req->stride_h ? req->stride_h : 1;
            uint8_t s_w = req->stride_w ? req->stride_w : 1;
            uint8_t p_h = req->pad_h;
            uint8_t p_w = req->pad_w;
            ret = coral_kernel_conv2d_impl(in, flt, out, in_h, in_w, in_c, out_c, k_h, k_w, s_h, s_w, p_h, p_w);
            break;
        }
        case CORAL_KERNEL_ADD: {
            const int32_t *A = (const int32_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
            const int32_t *B = (const int32_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_INPUT_B_ADDR);
            int32_t *Out = (int32_t *)(uintptr_t)(req->arg2 ? req->arg2 : CORAL_DEFAULT_OUTPUT_ADDR);
            uint32_t count = (req->dim_m && req->dim_n) ? ((uint32_t)req->dim_m * (uint32_t)req->dim_n) : (CORAL_TILE_SIZE * CORAL_TILE_SIZE);
            ret = coral_kernel_add_impl(A, B, Out, count);
            break;
        }
        case CORAL_KERNEL_ADD_RELU: {
            const int32_t *A = (const int32_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
            const int32_t *B = (const int32_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_INPUT_B_ADDR);
            int32_t *Out = (int32_t *)(uintptr_t)(req->arg2 ? req->arg2 : CORAL_DEFAULT_OUTPUT_ADDR);
            uint32_t count = (req->dim_m && req->dim_n) ? ((uint32_t)req->dim_m * (uint32_t)req->dim_n) : (CORAL_TILE_SIZE * CORAL_TILE_SIZE);
            ret = coral_kernel_add_relu_impl(A, B, Out, count);
            break;
        }
        case CORAL_KERNEL_BN_RELU: {
            const int32_t *in = (const int32_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
            const int32_t *mean = (const int32_t *)(uintptr_t)req->arg1;
            const int32_t *scale = (const int32_t *)(uintptr_t)req->arg2;
            const int32_t *bias = (const int32_t *)(uintptr_t)req->arg3;
            int32_t *out = (int32_t *)(uintptr_t)(req->arg4 ? req->arg4 : CORAL_DEFAULT_OUTPUT_ADDR);
            uint32_t count = (req->dim_m && req->dim_n) ? ((uint32_t)req->dim_m * (uint32_t)req->dim_n) : (CORAL_TILE_SIZE * CORAL_TILE_SIZE);
            ret = coral_kernel_bn_relu_impl(in, mean, scale, bias, out, count);
            break;
        }
        case CORAL_KERNEL_DMA_PAD: {
            const int8_t *src = (const int8_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
            int8_t *dst = (int8_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_OUTPUT_ADDR);
            uint16_t src_h = req->input_h ? req->input_h : 16;
            uint16_t src_w = req->input_w ? req->input_w : 16;
            uint8_t low_h = (uint8_t)req->pad_h;
            uint8_t high_h = (uint8_t)req->pad_h;
            uint8_t low_w = (uint8_t)req->pad_w;
            uint8_t high_w = (uint8_t)req->pad_w;
            ret = coral_kernel_dma_pad_impl(src, dst, src_h, src_w, low_h, high_h, low_w, high_w);
            break;
        }
        default:
            ret = -4; // Unknown kernel
            break;
    }

    req->return_code = (int16_t)ret;
    req->status = (ret == 0) ? CORAL_STATUS_COMPLETE : CORAL_STATUS_ERROR;
    return ret;
}

#ifndef CORAL_HOST_BUILD
// Target entry point when running as resident dispatcher
int main(void) {
    coral_dispatch_request_t *req = (coral_dispatch_request_t *)(uintptr_t)CORAL_DISPATCH_REQ_ADDR;
    return coral_dispatch_execute(req);
}
#endif
