/* SPDX-License-Identifier: GPL-2.0-or-later */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "decode_ref.h"

static double now_s(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

int main(int argc, char **argv) {
    size_t n = 1u << 20;
    uint32_t *in = malloc(n * 4);
    uint64_t s = 0x123456789abcdefULL;
    for (size_t i = 0; i < n; i++) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; in[i] = (uint32_t)s; }
    if (argc > 1) {
        FILE *f = fopen(argv[1], "rb");
        if (f) {
            uint8_t *buf = malloc(1 << 20); size_t got = fread(buf, 1, 1 << 20, f); fclose(f);
            size_t nw = got / 4;
            /* replace second half with real guest code words */
            for (size_t i = 0; i < n / 2 && nw; i++) {
                uint32_t w; memcpy(&w, buf + (i % nw) * 4, 4); in[n / 2 + i] = w;
            }
            free(buf);
        }
    }
    uint64_t *sink = malloc(n * sizeof(uint64_t));
    double best = 1e9;
    for (int r = 0; r < 7; r++) {
        double a = now_s();
        uint64_t acc = 0;
        for (size_t i = 0; i < n; i++) {
            GpuDec d = decode_one(in[i]);
            acc += d.cls + d.flags + (uint32_t)d.imm + d.regs;
        }
        double b = now_s();
        sink[r] = acc;
        if (b - a < best) best = b - a;
    }
    printf("CPU_DECODE n=%zu best_s=%.6f ns_per_insn=%.2f minstr_per_s=%.1f sink=%llu\n",
           n, best, best * 1e9 / n, n / best / 1e6, (unsigned long long)sink[0]);
    /* class histogram for sanity */
    uint64_t hist[C_NR] = {0};
    for (size_t i = 0; i < n; i++) { GpuDec d = decode_one(in[i]); if (d.cls < C_NR) hist[d.cls]++; }
    printf("CPU_HIST"); for (int i = 0; i < C_NR; i++) printf(" %d:%llu", i, (unsigned long long)hist[i]); printf("\n");
    return 0;
}
