#include "coral_runtime.h"

// Hardware-aware 16x16 Matrix Multiplication for Coral NPU
// Constraints:
// - Coral NPU Fixed 16x16 tile accelerator units
// - Inputs: INT8
// - Accumulation / Output: INT32
int coral_kernel_matmul_impl(const int8_t *A, const int8_t *B, int32_t *C,
                            uint16_t M, uint16_t N, uint16_t K) {
    if (!A || !B || !C) return -1;
    if (M == 0 || N == 0 || K == 0) return -2;

    for (int i = 0; i < (int)M; ++i) {
        for (int j = 0; j < (int)N; ++j) {
            int32_t sum = 0;
            for (int k = 0; k < (int)K; ++k) {
                sum += (int32_t)A[i * K + k] * (int32_t)B[k * N + j];
            }
            C[i * N + j] = sum;
        }
    }
    return 0;
}

// Direct ABI lowering from CoralToLLVMPass:
// Evaluates 16x16 @ 16x16 tile multiplication
void coral_runtime_exec_matmul(const void *ptrA, const void *ptrB, void *ptrC) {
    coral_kernel_matmul_impl((const int8_t *)ptrA,
                             (const int8_t *)ptrB,
                             (int32_t *)ptrC,
                             /*M=*/16, /*N=*/16, /*K=*/16);
}

#ifdef CORAL_STANDALONE_KERNEL
// Standalone Kernel Entry: reads dispatch request from fixed DTCM address
int coral_kernel_main(void) {
    coral_dispatch_request_t *req = (coral_dispatch_request_t *)CORAL_DISPATCH_REQ_ADDR;

    const int8_t *A = (const int8_t *)(uintptr_t)(req->arg0 ? req->arg0 : CORAL_DEFAULT_INPUT_A_ADDR);
    const int8_t *B = (const int8_t *)(uintptr_t)(req->arg1 ? req->arg1 : CORAL_DEFAULT_INPUT_B_ADDR);
    int32_t *C = (int32_t *)(uintptr_t)(req->arg2 ? req->arg2 : CORAL_DEFAULT_OUTPUT_ADDR);

    uint16_t M = req->dim_m ? req->dim_m : 16;
    uint16_t N = req->dim_n ? req->dim_n : 16;
    uint16_t K = req->dim_k ? req->dim_k : 16;

    req->status = CORAL_STATUS_RUNNING;
    int ret = coral_kernel_matmul_impl(A, B, C, M, N, K);
    req->return_code = (int16_t)ret;
    req->status = (ret == 0) ? CORAL_STATUS_COMPLETE : CORAL_STATUS_ERROR;
    return ret;
}
#endif
