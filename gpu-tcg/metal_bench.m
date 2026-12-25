/* SPDX-License-Identifier: GPL-2.0-or-later */
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <mach/mach_time.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>
#include "decode_ref.h"

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    @autoreleasepool {
        size_t N = 1u << 20;
        uint32_t *in = malloc(N * 4);
        uint64_t s = 0x123456789abcdefULL;
        for (size_t i = 0; i < N; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; in[i] = (uint32_t)s; }
        if (argc > 1) {
            FILE *f = fopen(argv[1], "rb");
            if (f) {
                uint8_t *buf = malloc(1 << 20); size_t got = fread(buf, 1, 1 << 20, f); fclose(f);
                size_t nw = got / 4;
                for (size_t i = 0; i < N / 2 && nw; i++) {
                    uint32_t w; memcpy(&w, buf + (i % nw) * 4, 4); in[N / 2 + i] = w;
                }
                free(buf);
            }
        }
        GpuDec *ref = malloc(N * sizeof(GpuDec));
        for (size_t i = 0; i < N; i++) ref[i] = decode_one(in[i]);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) { printf("NO_METAL_DEVICE\n"); return 1; }
        printf("METAL_DEVICE %s unified=%d\n", dev.name.UTF8String, (int)dev.hasUnifiedMemory);
        NSError *err = nil;
        NSString *src = [NSString stringWithContentsOfFile:@"gpu-tcg/decode.metal" encoding:NSUTF8StringEncoding error:&err];
        if (!src) { printf("SHADER_READ_FAIL %s\n", err.description.UTF8String); return 1; }
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) { printf("SHADER_COMPILE_FAIL %s\n", err.description.UTF8String); return 1; }
        id<MTLFunction> fn = [lib newFunctionWithName:@"decode_kernel"];
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) { printf("PSO_FAIL %s\n", err.description.UTF8String); return 1; }
        NSUInteger tg = 64, maxtg = pso.maxTotalThreadsPerThreadgroup;
        if (tg > maxtg) tg = maxtg;

        /* correctness over full N */
        id<MTLBuffer> bi = [dev newBufferWithBytes:in length:N * 4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:N * sizeof(GpuDec) options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [dev newCommandQueue];
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:pso]; [enc setBuffer:bi offset:0 atIndex:0]; [enc setBuffer:bo offset:0 atIndex:1];
            uint32_t n32 = (uint32_t)N; [enc setBytes:&n32 length:4 atIndex:2];
            [enc dispatchThreads:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
            [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        }
        GpuDec *out = (GpuDec *)bo.contents;
        size_t bad = 0, first = 0;
        for (size_t i = 0; i < N; i++) {
            if (out[i].cls != ref[i].cls || out[i].flags != ref[i].flags || out[i].imm != ref[i].imm || out[i].regs != ref[i].regs) {
                if (bad == 0) first = i;
                bad++;
            }
        }
        printf("VERIFY n=%zu mismatches=%zu\n", N, bad);
        if (bad) {
            printf("FIRST_MISMATCH idx=%zu in=%08x cpu=(%u,%u,%d,%08x) gpu=(%u,%u,%d,%08x)\n",
                   first, in[first], ref[first].cls, ref[first].flags, ref[first].imm, ref[first].regs,
                   out[first].cls, out[first].flags, out[first].imm, out[first].regs);
        }

        /* latency/throughput for several batch sizes */
        size_t sizes[] = {64, 1024, 65536, 1048576};
        for (int si = 0; si < 4; si++) {
            size_t n = sizes[si];
            id<MTLBuffer> xb = [dev newBufferWithBytes:in length:n * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> yb = [dev newBufferWithLength:n * sizeof(GpuDec) options:MTLResourceStorageModeShared];
            double best_wall = 1e9, best_gpu = 1e9;
            for (int r = 0; r < 9; r++) {
                uint32_t n32 = (uint32_t)n;
                double t0 = now_s();
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [q commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                    [enc setComputePipelineState:pso];
                    [enc setBuffer:xb offset:0 atIndex:0]; [enc setBuffer:yb offset:0 atIndex:1];
                    [enc setBytes:&n32 length:4 atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
                    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    double t1 = now_s();
                    double g = cb.GPUEndTime - cb.GPUStartTime;
                    if (r >= 2) { if (t1 - t0 < best_wall) best_wall = t1 - t0; if (g < best_gpu) best_gpu = g; }
                }
            }
            printf("GPU_BATCH n=%zu wall_min_us=%.2f wall_ns_per_insn=%.2f gpu_min_us=%.2f gpu_ns_per_insn=%.2f\n",
                   n, best_wall * 1e6, best_wall * 1e9 / n, best_gpu * 1e6, best_gpu * 1e9 / n);
        }
    }
    return 0;
}
