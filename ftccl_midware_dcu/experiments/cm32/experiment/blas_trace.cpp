// SPDX-License-Identifier: BSD-3-Clause
// Copyright (c) 2026, Institute of Computing Technology, Chinese Academy of Sciences
// Per-thread observations for the instrumented weight-gradient call only.
// The original arguments, selected algorithm and return value are passed through.
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblas/hipblas.h>
#include <dlfcn.h>
#include <cstdlib>

static thread_local bool enabled;
static thread_local int lt_calls, lt_index, ex_calls, ex_algo;

extern "C" void ws_begin() {
    lt_calls = ex_calls = 0;
    lt_index = ex_algo = -1;
    enabled = true;
}
extern "C" void ws_end(int *out) {
    enabled = false;
    out[0] = lt_calls; out[1] = lt_index;
    out[2] = ex_calls; out[3] = ex_algo;
}

template <class T> static T resolve(const char *name, const char *library) {
    void *fn = dlsym(RTLD_NEXT, name);
    if (!fn) {
        void *h = dlopen(library, RTLD_LOCAL | RTLD_LAZY | RTLD_NOLOAD);
        if (h) fn = dlsym(h, name);
    }
    if (!fn) std::abort();
    return reinterpret_cast<T>(fn);
}

extern "C" hipblasStatus_t hipblasLtMatmul(
    hipblasLtHandle_t h, hipblasLtMatmulDesc_t op, const void *alpha,
    const void *a, hipblasLtMatrixLayout_t ad, const void *b, hipblasLtMatrixLayout_t bd,
    const void *beta, const void *c, hipblasLtMatrixLayout_t cd, void *d,
    hipblasLtMatrixLayout_t dd, const hipblasLtMatmulAlgo_t *algo, void *workspace,
    size_t size, hipStream_t stream) {
    static auto real = resolve<decltype(&hipblasLtMatmul)>("hipblasLtMatmul", "libhipblaslt.so");
    auto result = real(h, op, alpha, a, ad, b, bd, beta, c, cd, d, dd, algo, workspace, size, stream);
    if (enabled && result == HIPBLAS_STATUS_SUCCESS) {
        ++lt_calls;
        if (algo) {
            auto copy = *algo;
            lt_index = hipblaslt_ext::getIndexFromAlgo(copy);
        }
    }
    return result;
}

extern "C" hipblasStatus_t hipblasGemmEx(
    hipblasHandle_t h, hipblasOperation_t ta, hipblasOperation_t tb, int m, int n, int k,
    const void *alpha, const void *a, hipDataType at, int lda, const void *b, hipDataType bt,
    int ldb, const void *beta, void *c, hipDataType ct, int ldc, hipblasComputeType_t comp,
    hipblasGemmAlgo_t algo) {
    static auto real = resolve<decltype(&hipblasGemmEx)>("hipblasGemmEx", "libhipblas.so");
    auto result = real(h, ta, tb, m, n, k, alpha, a, at, lda, b, bt, ldb, beta, c, ct, ldc, comp, algo);
    if (enabled && result == HIPBLAS_STATUS_SUCCESS) {
        ++ex_calls;
        ex_algo = static_cast<int>(algo);
    }
    return result;
}
