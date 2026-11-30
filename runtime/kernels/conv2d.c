#include "coral_runtime.h"

// Hardware-aware 2D Convolution for Coral NPU
// Constraints:
// - Spatial/Channel tiles mapped to Coral 16x16 hardware units
// - Inputs & Filters: INT8
// - Accumulation & Output: INT32
int coral_kernel_conv2d_impl(const int8_t *input, const int8_t *filter, int32_t *output,
                            uint16_t in_h, uint16_t in_w, uint16_t in_c,
                            uint16_t out_c, uint16_t k_h, uint16_t k_w,
                            uint8_t stride_h, uint8_t stride_w,
                            uint8_t pad_h, uint8_t pad_w) {
    if (!input || !filter || !output) return -1;
    if (in_c == 0 || out_c == 0 || k_h == 0 || k_w == 0) return -2;
    if (stride_h == 0) stride_h = 1;
    if (stride_w == 0) stride_w = 1;

    int32_t out_h = ((int32_t)in_h + 2 * (int32_t)pad_h - (int32_t)k_h) / (int32_t)stride_h + 1;
    int32_t out_w = ((int32_t)in_w + 2 * (int32_t)pad_w - (int32_t)k_w) / (int32_t)stride_w + 1;
    if (out_h <= 0 || out_w <= 0) return -2;

    for (int oc = 0; oc < (int)out_c; ++oc) {
        for (int oh = 0; oh < out_h; ++oh) {
            for (int ow = 0; ow < out_w; ++ow) {
                int32_t acc = 0;
                int32_t in_base_h = oh * (int32_t)stride_h - (int32_t)pad_h;
                int32_t in_base_w = ow * (int32_t)stride_w - (int32_t)pad_w;

                for (int ic = 0; ic < (int)in_c; ++ic) {
                    for (int kh = 0; kh < (int)k_h; ++kh) {
                        int32_t ih = in_base_h + kh;
                        if (ih < 0 || ih >= (int32_t)in_h) continue;

                        for (int kw = 0; kw < (int)k_w; ++kw) {
                            int32_t iw = in_base_w + kw;
                            if (iw < 0 || iw >= (int32_t)in_w) continue;

                            int32_t in_idx = (ic * (int32_t)in_h + ih) * (int32_t)in_w + iw;
                            int32_t flt_idx = ((oc * (int32_t)in_c + ic) * (int32_t)k_h + kh) * (int32_t)k_w + kw;

                            acc += (int32_t)input[in_idx] * (int32_t)filter[flt_idx];
                        }
                    }
                }
                int32_t out_idx = (oc * out_h + oh) * out_w + ow;
                output[out_idx] = acc;
            }
        }
    }
    return 0;
}

// Direct ABI lowering from CoralToLLVMPass:
// Default Coral tile conv: 16x16 input tile, 3x3 filter, 16 channels, stride=1, pad=1 -> 16x16 output tile
void coral_runtime_exec_conv2d(const void *ptrInput, const void *ptrFilter, void *ptrOutput) {
    coral_kernel_conv2d_impl((const int8_t *)ptrInput,
                             (const int8_t *)ptrFilter,
                             (int32_t *)ptrOutput,
                             /*in_h=*/16, /*in_w=*/16, /*in_c=*/1,
                             /*out_c=*/1, /*k_h=*/3, /*k_w=*/3,
                             /*stride_h=*/1, /*stride_w=*/1,
                             /*pad_h=*/1, /*pad_w=*/1);
}

#ifdef CORAL_STANDALONE_KERNEL
// Standalone Kernel Entry: reads dispatch request from fixed DTCM address
int coral_kernel_main(void) {
    coral_dispatch_request_t *req = (coral_dispatch_request_t *)CORAL_DISPATCH_REQ_ADDR;

    const int8_t *input = (const int8_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
    const int8_t *filter = (const int8_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_INPUT_B_ADDR);
    int32_t *output = (int32_t *)(uintptr_t)(req->arg2 ? req->arg2 : CORAL_DEFAULT_OUTPUT_ADDR);

    uint16_t in_h = req->input_h ? req->input_h : 16;
    uint16_t in_w = req->input_w ? req->input_w : 16;
    uint16_t in_c = req->channels_in ? req->channels_in : 1;
    uint16_t out_c = req->channels_out ? req->channels_out : 1;
    uint16_t k_h = req->kernel_h ? req->kernel_h : 3;
    uint16_t k_w = req->kernel_w ? req->kernel_w : 3;
    uint8_t stride_h = req->stride_h ? req->stride_h : 1;
    uint8_t stride_w = req->stride_w ? req->stride_w : 1;
    uint8_t pad_h = req->pad_h;
    uint8_t pad_w = req->pad_w;

    req->status = CORAL_STATUS_RUNNING;
    int ret = coral_kernel_conv2d_impl(input, filter, output,
                                       in_h, in_w, in_c, out_c,
                                       k_h, k_w, stride_h, stride_w,
                                       pad_h, pad_w);
    req->return_code = (int16_t)ret;
    req->status = (ret == 0) ? CORAL_STATUS_COMPLETE : CORAL_STATUS_ERROR;
    return ret;
}
#endif
