#include "coral_runtime.h"

// Hardware-aware Fused Residual Add + ReLU for Coral NPU
// Operates on 16x16 tiles (256 elements)
int coral_kernel_add_relu_impl(const int32_t *A, const int32_t *B, int32_t *Out, uint32_t count) {
    if (!A || !B || !Out) return -1;
    for (uint32_t i = 0; i < count; ++i) {
        int32_t sum = A[i] + B[i];
        Out[i] = (sum > 0) ? sum : 0;
    }
    return 0;
}

// Direct ABI lowering from CoralToLLVMPass:
void coral_runtime_exec_add_relu(const void *ptrA, const void *ptrB, void *ptrOut) {
    coral_kernel_add_relu_impl((const int32_t *)ptrA,
                               (const int32_t *)ptrB,
                               (int32_t *)ptrOut,
                               CORAL_TILE_SIZE * CORAL_TILE_SIZE);
}

#ifdef CORAL_STANDALONE_KERNEL
// Standalone Kernel Entry
int coral_kernel_main(void) {
    coral_dispatch_request_t *req = (coral_dispatch_request_t *)CORAL_DISPATCH_REQ_ADDR;

    const int32_t *A = (const int32_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
    const int32_t *B = (const int32_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_INPUT_B_ADDR);
    int32_t *Out = (int32_t *)(uintptr_t)(req->arg2 ? req->arg2 : CORAL_DEFAULT_OUTPUT_ADDR);

    uint32_t count = (req->dim_m && req->dim_n) ? ((uint32_t)req->dim_m * (uint32_t)req->dim_n) : (CORAL_TILE_SIZE * CORAL_TILE_SIZE);

    req->status = CORAL_STATUS_RUNNING;
    int ret = coral_kernel_add_relu_impl(A, B, Out, count);
    req->return_code = (int16_t)ret;
    req->status = (ret == 0) ? CORAL_STATUS_COMPLETE : CORAL_STATUS_ERROR;
    return ret;
}
#endif
