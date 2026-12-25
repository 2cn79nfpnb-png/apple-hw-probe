/* SPDX-License-Identifier: GPL-2.0-or-later */
#include <metal_stdlib>
using namespace metal;

enum {
    C_UNKNOWN = 0, C_ALU_IMM, C_ALU_REG, C_LOGIC_IMM, C_LOGIC_REG,
    C_MOVW, C_ADR, C_BITFIELD, C_LOADSTORE, C_LDST_PAIR,
    C_B_IMM, C_B_COND, C_B_REG, C_CBZ, C_TBZ, C_FP_SIMD, C_SYSTEM,
    C_NR
};
#define DF_VALID 1u
#define DF_SF    2u
#define DF_ENDS  4u
#define DF_LINK  8u
#define DF_LOAD  16u
#define DF_SUB   32u
#define DF_S     64u
#define DF_REG   128u

typedef struct {
    uint cls;
    uint flags;
    int  imm;
    uint regs;
} GpuDec;

static inline uint gpu_regs(uint rd, uint rn, uint rm, uint rt)
{
    return (rd & 0xffu) | ((rn & 0xffu) << 8) | ((rm & 0xffu) << 16) | ((rt & 0xffu) << 24);
}
static inline int gpu_sext(uint v, int bits)
{
    uint m = 1u << (bits - 1);
    v &= (bits == 32) ? 0xffffffffu : ((1u << bits) - 1u);
    return (int)((v ^ m) - m);
}
static inline GpuDec decode_one(uint insn)
{
    GpuDec d;
    uint rd = 255, rn = 255, rm = 255, rt = 255;
    uint sf = (insn >> 31) & 1u;
    d.cls = C_UNKNOWN; d.flags = 0; d.imm = 0; d.regs = 0xffffffffu;

    if ((insn & 0xff000000u) == 0xd4000000u || (insn & 0xff000000u) == 0xd5000000u) {
        d.cls = C_SYSTEM;
        d.flags = DF_VALID | DF_ENDS | (sf ? DF_SF : 0);
        d.imm = (int)(insn & 0xffffu);
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x7c000000u) == 0x14000000u) {
        d.cls = C_B_IMM;
        d.flags = DF_VALID | DF_ENDS | (sf ? DF_LINK : 0);
        d.imm = gpu_sext(insn & 0x03ffffffu, 26) * 4;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0xff000010u) == 0x54000000u) {
        d.cls = C_B_COND;
        d.flags = DF_VALID | DF_ENDS | ((insn & 0xfu) << 8);
        d.imm = gpu_sext((insn >> 5) & 0x7ffffu, 19) * 4;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0xfe000000u) == 0xd6000000u) {
        uint opc = (insn >> 21) & 0xfu;
        if (opc <= 2u) {
            d.cls = C_B_REG;
            d.flags = DF_VALID | DF_ENDS | (opc == 1u ? DF_LINK : 0);
            d.imm = (int)opc;
            rn = (insn >> 5) & 0x1fu;
            d.regs = gpu_regs(rd, rn, rm, rt);
            return d;
        }
    }
    if ((insn & 0x7e000000u) == 0x34000000u) {
        d.cls = C_CBZ;
        d.flags = DF_VALID | DF_ENDS | (sf ? DF_SF : 0) | (((insn >> 24) & 1u) << 8);
        d.imm = gpu_sext((insn >> 5) & 0x7ffffu, 19) * 4;
        rt = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x7e000000u) == 0x36000000u) {
        d.cls = C_TBZ;
        d.flags = DF_VALID | DF_ENDS | (((insn >> 31) & 1u) << 9) | (((insn >> 24) & 1u) << 8);
        d.imm = gpu_sext((insn >> 5) & 0x3fffu, 14) * 4;
        rt = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x1f000000u) == 0x11000000u) {
        uint sh = (insn >> 22) & 1u;
        uint imm12 = (insn >> 10) & 0xfffu;
        d.cls = C_ALU_IMM;
        d.flags = DF_VALID | (sf ? DF_SF : 0) | (((insn >> 30) & 1u) ? DF_SUB : 0) |
                  (((insn >> 29) & 1u) ? DF_S : 0);
        d.imm = (int)(imm12 << (sh * 12));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x1f800000u) == 0x12000000u) {
        uint opc = (insn >> 29) & 3u;
        uint N = (insn >> 22) & 1u;
        uint immr = (insn >> 16) & 0x3fu;
        uint imms = (insn >> 10) & 0x3fu;
        d.cls = C_LOGIC_IMM;
        d.flags = DF_VALID | (sf ? DF_SF : 0) | ((opc == 3u) ? DF_S : 0);
        d.imm = (int)(immr | (imms << 6) | (N << 12) | (opc << 13));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x1f200000u) == 0x0b000000u) {
        uint shift = (insn >> 22) & 3u;
        uint imm6 = (insn >> 10) & 0x3fu;
        d.cls = C_ALU_REG;
        d.flags = DF_VALID | DF_REG | (sf ? DF_SF : 0) | (((insn >> 30) & 1u) ? DF_SUB : 0) |
                  (((insn >> 29) & 1u) ? DF_S : 0);
        d.imm = (int)(imm6 | (shift << 8));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu; rm = (insn >> 16) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x1f000000u) == 0x0a000000u) {
        uint opc = (insn >> 29) & 3u;
        uint N = (insn >> 21) & 1u;
        uint shift = (insn >> 22) & 3u;
        uint imm6 = (insn >> 10) & 0x3fu;
        d.cls = C_LOGIC_REG;
        d.flags = DF_VALID | DF_REG | (sf ? DF_SF : 0) | ((opc == 3u) ? DF_S : 0);
        d.imm = (int)(imm6 | (shift << 8) | (opc << 12) | (N << 16));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu; rm = (insn >> 16) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x1f800000u) == 0x12800000u) {
        uint opc = (insn >> 29) & 3u;
        uint hw = (insn >> 21) & 3u;
        uint imm16 = (insn >> 5) & 0xffffu;
        d.cls = C_MOVW;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.imm = (int)(imm16 | (hw << 16) | (opc << 18));
        rd = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x9f000000u) == 0x10000000u) {
        uint immlo = (insn >> 29) & 3u;
        uint immhi = (insn >> 5) & 0x7ffffu;
        int imm21 = gpu_sext((immhi << 2) | immlo, 21);
        d.cls = C_ADR;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.imm = sf ? (int)((uint)imm21 << 12) : imm21;
        rd = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x1f800000u) == 0x13000000u) {
        uint opc = (insn >> 29) & 3u;
        uint N = (insn >> 22) & 1u;
        uint immr = (insn >> 16) & 0x3fu;
        uint imms = (insn >> 10) & 0x3fu;
        d.cls = C_BITFIELD;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.imm = (int)(immr | (imms << 6) | (N << 12) | (opc << 13));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x3a000000u) == 0x28000000u) {
        uint opc = (insn >> 30) & 3u;
        uint load = (insn >> 22) & 1u;
        int imm7 = gpu_sext((insn >> 15) & 0x7fu, 7);
        uint scale = (opc == 2u) ? 3u : 2u;
        d.cls = C_LDST_PAIR;
        d.flags = DF_VALID | (load ? DF_LOAD : 0) | (sf ? DF_SF : 0) | ((insn & 0x3000000u) ? 0 : DF_SF);
        d.imm = imm7 << scale;
        rt = insn & 0x1fu; rn = (insn >> 5) & 0x1fu; rm = (insn >> 10) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x3b000000u) == 0x39000000u) {
        uint size = (insn >> 30) & 3u;
        uint opc = (insn >> 22) & 3u;
        uint imm12 = (insn >> 10) & 0xfffu;
        d.cls = C_LOADSTORE;
        d.flags = DF_VALID | ((opc != 0u) ? DF_LOAD : 0) | (size << 8) | (opc << 12);
        d.imm = (int)(imm12 << size);
        rt = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    if ((insn & 0x0e000000u) == 0x0e000000u) {
        d.cls = C_FP_SIMD;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    return d;
}

kernel void decode_kernel(device const uint *in [[buffer(0)]],
                          device GpuDec *out [[buffer(1)]],
                          constant uint &n [[buffer(2)]],
                          uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    out[gid] = decode_one(in[gid]);
}
