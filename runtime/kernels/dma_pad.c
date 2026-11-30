#include "coral_runtime.h"

// Hardware-aware DMA Tensor Padding for Coral NPU
// Constraints:
// - Padded memory buffers must respect beat alignment (16-byte boundary)
// - Destination shape = (src_h + low_h + high_h) x (src_w + low_w + high_w)
int coral_kernel_dma_pad_impl(const int8_t *src, int8_t *dst,
                              uint16_t src_h, uint16_t src_w,
                              uint8_t low_h, uint8_t high_h,
                              uint8_t low_w, uint8_t high_w) {
    if (!src || !dst) return -1;

    uint32_t dst_h = (uint32_t)src_h + (uint32_t)low_h + (uint32_t)high_h;
    uint32_t dst_w = (uint32_t)src_w + (uint32_t)low_w + (uint32_t)high_w;

    // Zero out the entire destination padded region first
    for (uint32_t i = 0; i < dst_h * dst_w; ++i) {
        dst[i] = 0;
    }

    // Copy source elements into the unpadded inner area
    for (uint32_t r = 0; r < (uint32_t)src_h; ++r) {
        uint32_t dst_row = r + (uint32_t)low_h;
        for (uint32_t c = 0; c < (uint32_t)src_w; ++c) {
            uint32_t dst_col = c + (uint32_t)low_w;
            dst[dst_row * dst_w + dst_col] = src[r * src_w + c];
        }
    }
    return 0;
}

// Direct ABI lowering from CoralToLLVMPass:
void coral_runtime_exec_dma_pad(const void *ptrSrc, void *ptrDst,
                                int64_t lowH, int64_t highH,
                                int64_t lowW, int64_t highW) {
    coral_kernel_dma_pad_impl((const int8_t *)ptrSrc,
                              (int8_t *)ptrDst,
                              /*src_h=*/16, /*src_w=*/16,
                              (uint8_t)lowH, (uint8_t)highH,
                              (uint8_t)lowW, (uint8_t)highW);
}

#ifdef CORAL_STANDALONE_KERNEL
// Standalone Kernel Entry
int coral_kernel_main(void) {
    coral_dispatch_request_t *req = (coral_dispatch_request_t *)CORAL_DISPATCH_REQ_ADDR;

    const int8_t *src = (const int8_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
    int8_t *dst       = (int8_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_OUTPUT_ADDR);

    uint16_t src_h = req->input_h ? req->input_h : 16;
    uint16_t src_w = req->input_w ? req->input_w : 16;
    uint8_t low_h  = (uint8_t)req->pad_h;
    uint8_t high_h = (uint8_t)req->pad_h;
    uint8_t low_w  = (uint8_t)req->pad_w;
    uint8_t high_w = (uint8_t)req->pad_w;

    req->status = CORAL_STATUS_RUNNING;
    int ret = coral_kernel_dma_pad_impl(src, dst, src_h, src_w, low_h, high_h, low_w, high_w);
    req->return_code = (int16_t)ret;
    req->status = (ret == 0) ? CORAL_STATUS_COMPLETE : CORAL_STATUS_ERROR;
    return ret;
}
#endif
