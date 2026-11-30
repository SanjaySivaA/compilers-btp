#include "coral_runtime.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static int test_matmul_abi(void) {
    int8_t A[16 * 16];
    int8_t B[16 * 16];
    int32_t C[16 * 16];

    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            A[i * 16 + j] = (int8_t)((i + j) % 7 - 3);
            B[i * 16 + j] = (int8_t)(i == j ? 2 : 0);
        }
    }
    memset(C, 0, sizeof(C));

    coral_runtime_exec_matmul(A, B, C);

    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            int32_t expected = 2 * (int32_t)A[i * 16 + j];
            if (C[i * 16 + j] != expected) {
                fprintf(stderr, "matmul mismatch at (%d,%d): got %d expected %d\n",
                        i, j, C[i * 16 + j], expected);
                return 1;
            }
        }
    }
    return 0;
}

static int test_add_and_add_relu_abi(void) {
    int32_t A[256];
    int32_t B[256];
    int32_t Out[256];

    for (int i = 0; i < 256; ++i) {
        A[i] = i - 128;
        B[i] = -10;
    }

    coral_runtime_exec_add(A, B, Out);
    for (int i = 0; i < 256; ++i) {
        if (Out[i] != A[i] + B[i]) {
            fprintf(stderr, "add mismatch at %d\n", i);
            return 1;
        }
    }

    coral_runtime_exec_add_relu(A, B, Out);
    for (int i = 0; i < 256; ++i) {
        int32_t sum = A[i] + B[i];
        int32_t expected = sum > 0 ? sum : 0;
        if (Out[i] != expected) {
            fprintf(stderr, "add_relu mismatch at %d\n", i);
            return 1;
        }
    }
    return 0;
}

static int test_bn_relu_abi(void) {
    int32_t inp[256];
    int32_t mean[16];
    int32_t scale[16];
    int32_t bias[16];
    int32_t out[256];

    for (int c = 0; c < 16; ++c) {
        mean[c] = c - 4;
        scale[c] = 3;
        bias[c] = -5;
    }
    for (int i = 0; i < 256; ++i) {
        inp[i] = (i % 32) - 10;
    }

    coral_runtime_exec_bn_relu(inp, mean, scale, bias, out);
    for (int i = 0; i < 256; ++i) {
        int32_t v = (inp[i] - mean[i % 16]) * scale[i % 16] + bias[i % 16];
        int32_t expected = v > 0 ? v : 0;
        if (out[i] != expected) {
            fprintf(stderr, "bn_relu mismatch at %d\n", i);
            return 1;
        }
    }
    return 0;
}

static int test_conv2d_abi(void) {
    int8_t inp[16 * 16];
    int8_t flt[3 * 3];
    int32_t out[16 * 16];

    memset(inp, 1, sizeof(inp));
    memset(flt, 1, sizeof(flt));

    coral_runtime_exec_conv2d(inp, flt, out);
    // Corner pixel (0,0) with 3x3 ones and pad=1 has 4 valid neighbors
    if (out[0] != 4) {
        fprintf(stderr, "conv2d corner mismatch: got %d expected 4\n", out[0]);
        return 1;
    }
    // Center pixel (8,8) has all 9 neighbors
    if (out[8 * 16 + 8] != 9) {
        fprintf(stderr, "conv2d center mismatch: got %d expected 9\n", out[8 * 16 + 8]);
        return 1;
    }
    return 0;
}

static int test_dma_pad_abi(void) {
    int8_t src[16 * 16];
    int8_t dst[18 * 18];

    for (int i = 0; i < 256; ++i) {
        src[i] = (int8_t)(i & 0x7f);
    }

    coral_runtime_exec_dma_pad(src, dst, 1, 1, 1, 1);
    if (dst[0] != 0 || dst[18 * 17 + 17] != 0) {
        fprintf(stderr, "dma_pad border not zero\n");
        return 1;
    }
    if (dst[1 * 18 + 1] != src[0] || dst[16 * 18 + 16] != src[255]) {
        fprintf(stderr, "dma_pad interior mismatch\n");
        return 1;
    }
    return 0;
}

static int test_dispatch_validation(void) {
    coral_dispatch_request_t req;
    memset(&req, 0, sizeof(req));

    if (coral_dispatch_execute(NULL) != -1) return 1;
    if (coral_dispatch_execute(&req) != -2) return 1; // bad magic

    req.magic = CORAL_DISPATCH_MAGIC;
    req.version = 99;
    if (coral_dispatch_execute(&req) != -3) return 1; // bad version

    req.version = CORAL_DISPATCH_VERSION;
    req.kernel_id = 999;
    if (coral_dispatch_execute(&req) != -4) return 1; // unknown kernel
    if (req.status != CORAL_STATUS_ERROR) return 1;

    return 0;
}

int main(void) {
    if (test_matmul_abi() != 0) return 1;
    if (test_add_and_add_relu_abi() != 0) return 1;
    if (test_bn_relu_abi() != 0) return 1;
    if (test_conv2d_abi() != 0) return 1;
    if (test_dma_pad_abi() != 0) return 1;
    if (test_dispatch_validation() != 0) return 1;

    printf("All Coral runtime host ABI tests passed.\n");
    return 0;
}
