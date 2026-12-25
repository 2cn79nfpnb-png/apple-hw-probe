/* SPDX-License-Identifier: GPL-2.0-or-later */
/* RTX 5070 (CUDA) port of the AArch64 GPU pre-decoder benchmark.
 * Build: nvcc -O3 -arch=native -o cuda_bench cuda_bench.cu decode_ref.h
 * NOTE: authored for Windows/Linux CUDA hosts; not runnable on the CPU-only cloud host. */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include "decode_ref.h"

__global__ void decode_kernel(const uint32_t *in, GpuDec *out, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = decode_one(in[i]);
}

int main(int argc, char **argv) {
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    printf("CUDA_DEVICE %s sm_%d%d\n", prop.name, prop.major, prop.minor);
    size_t N = 1u << 22;
    uint32_t *h_in = (uint32_t *)malloc(N * 4);
    GpuDec *h_out = (GpuDec *)malloc(N * sizeof(GpuDec));
    GpuDec *h_ref = (GpuDec *)malloc(N * sizeof(GpuDec));
    uint64_t s = 0x123456789abcdefULL;
    for (size_t i = 0; i < N; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; h_in[i] = (uint32_t)s; }
    for (size_t i = 0; i < N; i++) h_ref[i] = decode_one(h_in[i]);

    size_t sizes[] = {64, 1024, 65536, 1048576, 4194304};
    for (int si = 0; si < 5; si++) {
        size_t n = sizes[si];
        uint32_t *d_in = nullptr; GpuDec *d_out = nullptr;
        cudaMalloc(&d_in, n * 4); cudaMalloc(&d_out, n * sizeof(GpuDec));
        cudaMemcpy(d_in, h_in, n * 4, cudaMemcpyHostToDevice);
        int threads = 256; int blocks = (int)((n + threads - 1) / threads);
        for (int r = 0; r < 3; r++) decode_kernel<<<blocks, threads>>>(d_in, d_out, (uint32_t)n);
        cudaDeviceSynchronize();
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        double best_k = 1e9, best_w = 1e9;
        for (int r = 0; r < 9; r++) {
            auto t0 = std::chrono::high_resolution_clock::now();
            cudaEventRecord(e0);
            decode_kernel<<<blocks, threads>>>(d_in, d_out, (uint32_t)n);
            cudaEventRecord(e1);
            cudaEventSynchronize(e1);
            float ms = 0; cudaEventElapsedTime(&ms, e0, e1);
            auto t1 = std::chrono::high_resolution_clock::now();
            double w = std::chrono::duration<double>(t1 - t0).count();
            if (ms < best_k) best_k = ms;
            if (w < best_w) best_w = w;
        }
        cudaMemcpy(h_out, d_out, n * sizeof(GpuDec), cudaMemcpyDeviceToHost);
        size_t bad = 0;
        for (size_t i = 0; i < n; i++) if (memcmp(&h_out[i], &h_ref[i], sizeof(GpuDec))) bad++;
        printf("CUDA_BATCH n=%zu kernel_min_us=%.2f kernel_ns_per_insn=%.2f wall_min_us=%.2f mismatches=%zu\n",
               n, best_k * 1000.0, best_k * 1e6 / n, best_w * 1e6, bad);
        cudaFree(d_in); cudaFree(d_out);
        cudaEventDestroy(e0); cudaEventDestroy(e1);
    }
    return 0;
}
