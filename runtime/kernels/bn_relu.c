#include "coral_runtime.h"

// Hardware-aware Fused BatchNorm + ReLU for Coral NPU
// Normalizes and activates 16x16 tiles: Out = max(0, (Input - Mean) * Scale + Bias)
int coral_kernel_bn_relu_impl(const int32_t *input, const int32_t *mean,
                              const int32_t *scale, const int32_t *bias,
                              int32_t *output, uint32_t count) {
    if (!input || !output) return -1;

    for (uint32_t i = 0; i < count; ++i) {
        int32_t val = input[i];
        if (mean) val -= mean[i % CORAL_TILE_SIZE];
        if (scale) val *= scale[i % CORAL_TILE_SIZE];
        if (bias) val += bias[i % CORAL_TILE_SIZE];

        output[i] = (val > 0) ? val : 0;
    }
    return 0;
}

// Direct ABI lowering from CoralToLLVMPass:
void coral_runtime_exec_bn_relu(const void *ptrInput, const void *ptrMean,
                                const void *ptrScale, const void *ptrBias,
                                void *ptrOut) {
    coral_kernel_bn_relu_impl((const int32_t *)ptrInput,
                              (const int32_t *)ptrMean,
                              (const int32_t *)ptrScale,
                              (const int32_t *)ptrBias,
                              (int32_t *)ptrOut,
                              CORAL_TILE_SIZE * CORAL_TILE_SIZE);
}

#ifdef CORAL_STANDALONE_KERNEL
// Standalone Kernel Entry
int coral_kernel_main(void) {
    coral_dispatch_request_t *req = (coral_dispatch_request_t *)CORAL_DISPATCH_REQ_ADDR;

    const int32_t *input = (const int32_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
    const int32_t *mean  = (const int32_t *)(uintptr_t)req->arg1;
    const int32_t *scale = (const int32_t *)(uintptr_t)req->arg2;
    const int32_t *bias  = (const int32_t *)(uintptr_t)req->arg3;
    int32_t *output      = (int32_t *)(uintptr_t)(req->arg4 ? req->arg4 : CORAL_DEFAULT_OUTPUT_ADDR);

    uint32_t count = (req->dim_m && req->dim_n) ? ((uint32_t)req->dim_m * (uint32_t)req->dim_n) : (CORAL_TILE_SIZE * CORAL_TILE_SIZE);

    req->status = CORAL_STATUS_RUNNING;
    int ret = coral_kernel_bn_relu_impl(input, mean, scale, bias, output, count);
    req->return_code = (int16_t)ret;
    req->status = (ret == 0) ? CORAL_STATUS_COMPLETE : CORAL_STATUS_ERROR;
    return ret;
}
#endif
