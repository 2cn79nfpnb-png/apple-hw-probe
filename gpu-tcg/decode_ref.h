/* SPDX-License-Identifier: GPL-2.0-or-later */
/* GPU-assisted AArch64 pre-decoder prototype: shared descriptor + CPU reference.
 * Descriptor is 16 bytes; identical layout is produced by Metal/CUDA kernels. */
#ifndef GPU_TCG_DECODE_REF_H
#define GPU_TCG_DECODE_REF_H
#include <stdint.h>
#ifndef GPU_HD
#ifdef __CUDACC__
#define GPU_HD __host__ __device__
#else
#define GPU_HD
#endif
#endif

enum {
    C_UNKNOWN = 0, C_ALU_IMM, C_ALU_REG, C_LOGIC_IMM, C_LOGIC_REG,
    C_MOVW, C_ADR, C_BITFIELD, C_LOADSTORE, C_LDST_PAIR,
    C_B_IMM, C_B_COND, C_B_REG, C_CBZ, C_TBZ, C_FP_SIMD, C_SYSTEM,
    C_NR
};

#define DF_VALID 1u
#define DF_SF    2u
#define DF_ENDS  4u   /* ends the translation block */
#define DF_LINK  8u   /* BL / BLR */
#define DF_LOAD  16u
#define DF_SUB   32u
#define DF_S     64u
#define DF_REG   128u /* rm operand / register form */

GPU_HD static inline uint32_t gpu_regs(uint32_t rd, uint32_t rn, uint32_t rm, uint32_t rt)
{
    return (rd & 0xffu) | ((rn & 0xffu) << 8) | ((rm & 0xffu) << 16) | ((rt & 0xffu) << 24);
}

GPU_HD static inline int32_t gpu_sext(uint32_t v, int bits)
{
    uint32_t m = 1u << (bits - 1);
    v &= (bits == 32) ? 0xffffffffu : ((1u << bits) - 1u);
    return (int32_t)((v ^ m) - m);
}

typedef struct {
    uint32_t cls;
    uint32_t flags; /* low 8 bits flags; bits 8..15 extra: cond / size / opc */
    int32_t  imm;
    uint32_t regs;  /* rd | rn<<8 | rm<<16 | rt<<24, 255 = absent */
} GpuDec;

GPU_HD static inline GpuDec decode_one(uint32_t insn)
{
    GpuDec d;
    uint32_t rd = 255, rn = 255, rm = 255, rt = 255;
    uint32_t sf = (insn >> 31) & 1u;

    d.cls = C_UNKNOWN; d.flags = 0; d.imm = 0; d.regs = 0xffffffffu;

    /* Exception generation / system */
    if ((insn & 0xff000000u) == 0xd4000000u || (insn & 0xff000000u) == 0xd6000000u) {
        /* note: 0xd6 is branch-reg, handled below; 0xd5 system, 0xd4 exception */
    }
    if ((insn & 0xff000000u) == 0xd4000000u || (insn & 0xff000000u) == 0xd5000000u) {
        d.cls = C_SYSTEM;
        d.flags = DF_VALID | DF_ENDS | (sf ? DF_SF : 0);
        d.imm = (int32_t)(insn & 0xffffu);
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* B / BL */
    if ((insn & 0x7c000000u) == 0x14000000u) {
        d.cls = C_B_IMM;
        d.flags = DF_VALID | DF_ENDS | (sf ? DF_LINK : 0);
        d.imm = gpu_sext(insn & 0x03ffffffu, 26) * 4;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* B.cond */
    if ((insn & 0xff000010u) == 0x54000000u) {
        d.cls = C_B_COND;
        d.flags = DF_VALID | DF_ENDS | ((insn & 0xfu) << 8);
        d.imm = gpu_sext((insn >> 5) & 0x7ffffu, 19) * 4;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* BR / BLR / RET */
    if ((insn & 0xfe000000u) == 0xd6000000u) {
        uint32_t opc = (insn >> 21) & 0xfu;
        if (opc <= 2u) {
            d.cls = C_B_REG;
            d.flags = DF_VALID | DF_ENDS | (opc == 1u ? DF_LINK : 0);
            d.imm = (int32_t)opc;
            rn = (insn >> 5) & 0x1fu;
            d.regs = gpu_regs(rd, rn, rm, rt);
            return d;
        }
    }
    /* CBZ / CBNZ */
    if ((insn & 0x7e000000u) == 0x34000000u) {
        d.cls = C_CBZ;
        d.flags = DF_VALID | DF_ENDS | (sf ? DF_SF : 0) | (((insn >> 24) & 1u) << 8);
        d.imm = gpu_sext((insn >> 5) & 0x7ffffu, 19) * 4;
        rt = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* TBZ / TBNZ */
    if ((insn & 0x7e000000u) == 0x36000000u) {
        d.cls = C_TBZ;
        d.flags = DF_VALID | DF_ENDS | (((insn >> 31) & 1u) << 9) | (((insn >> 24) & 1u) << 8);
        d.imm = gpu_sext((insn >> 5) & 0x3fffu, 14) * 4;
        rt = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* ADD / SUB (immediate) */
    if ((insn & 0x1f000000u) == 0x11000000u) {
        uint32_t sh = (insn >> 22) & 1u;
        uint32_t imm12 = (insn >> 10) & 0xfffu;
        d.cls = C_ALU_IMM;
        d.flags = DF_VALID | (sf ? DF_SF : 0) | (((insn >> 30) & 1u) ? DF_SUB : 0) |
                  (((insn >> 29) & 1u) ? DF_S : 0);
        d.imm = (int32_t)(imm12 << (sh * 12));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* Logical (immediate) */
    if ((insn & 0x1f800000u) == 0x12000000u) {
        uint32_t opc = (insn >> 29) & 3u;
        uint32_t N = (insn >> 22) & 1u;
        uint32_t immr = (insn >> 16) & 0x3fu;
        uint32_t imms = (insn >> 10) & 0x3fu;
        d.cls = C_LOGIC_IMM;
        d.flags = DF_VALID | (sf ? DF_SF : 0) | ((opc == 3u) ? DF_S : 0);
        d.imm = (int32_t)(immr | (imms << 6) | (N << 12) | (opc << 13));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* ADD / SUB (shifted register) */
    if ((insn & 0x1f200000u) == 0x0b000000u) {
        uint32_t shift = (insn >> 22) & 3u;
        uint32_t imm6 = (insn >> 10) & 0x3fu;
        d.cls = C_ALU_REG;
        d.flags = DF_VALID | DF_REG | (sf ? DF_SF : 0) | (((insn >> 30) & 1u) ? DF_SUB : 0) |
                  (((insn >> 29) & 1u) ? DF_S : 0);
        d.imm = (int32_t)(imm6 | (shift << 8));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu; rm = (insn >> 16) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* Logical (shifted register) */
    if ((insn & 0x1f000000u) == 0x0a000000u) {
        uint32_t opc = (insn >> 29) & 3u;
        uint32_t N = (insn >> 21) & 1u;
        uint32_t shift = (insn >> 22) & 3u;
        uint32_t imm6 = (insn >> 10) & 0x3fu;
        d.cls = C_LOGIC_REG;
        d.flags = DF_VALID | DF_REG | (sf ? DF_SF : 0) | ((opc == 3u) ? DF_S : 0);
        d.imm = (int32_t)(imm6 | (shift << 8) | (opc << 12) | (N << 16));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu; rm = (insn >> 16) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* MOVN / MOVZ / MOVK */
    if ((insn & 0x1f800000u) == 0x12800000u) {
        uint32_t opc = (insn >> 29) & 3u;
        uint32_t hw = (insn >> 21) & 3u;
        uint32_t imm16 = (insn >> 5) & 0xffffu;
        d.cls = C_MOVW;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.imm = (int32_t)(imm16 | (hw << 16) | (opc << 18));
        rd = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* ADR / ADRP */
    if ((insn & 0x9f000000u) == 0x10000000u) {
        uint32_t immlo = (insn >> 29) & 3u;
        uint32_t immhi = (insn >> 5) & 0x7ffffu;
        int32_t imm21 = gpu_sext((immhi << 2) | immlo, 21);
        d.cls = C_ADR;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.imm = sf ? (int32_t)((uint32_t)imm21 << 12) : imm21;
        rd = insn & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* SBFM / BFM / UBFM */
    if ((insn & 0x1f800000u) == 0x13000000u) {
        uint32_t opc = (insn >> 29) & 3u;
        uint32_t N = (insn >> 22) & 1u;
        uint32_t immr = (insn >> 16) & 0x3fu;
        uint32_t imms = (insn >> 10) & 0x3fu;
        d.cls = C_BITFIELD;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.imm = (int32_t)(immr | (imms << 6) | (N << 12) | (opc << 13));
        rd = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* LDP / STP (integer, signed offset / pre / post forms) */
    if ((insn & 0x3a000000u) == 0x28000000u) {
        uint32_t opc = (insn >> 30) & 3u;
        uint32_t load = (insn >> 22) & 1u;
        int32_t imm7 = gpu_sext((insn >> 15) & 0x7fu, 7);
        uint32_t scale = (opc == 2u) ? 3u : 2u;
        d.cls = C_LDST_PAIR;
        d.flags = DF_VALID | (load ? DF_LOAD : 0) | (sf ? DF_SF : 0) | ((insn & 0x3000000u) ? 0 : DF_SF);
        d.imm = imm7 << scale;
        rt = insn & 0x1fu; rn = (insn >> 5) & 0x1fu; rm = (insn >> 10) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* LDR / STR (unsigned immediate) */
    if ((insn & 0x3b000000u) == 0x39000000u) {
        uint32_t size = (insn >> 30) & 3u;
        uint32_t opc = (insn >> 22) & 3u;
        uint32_t imm12 = (insn >> 10) & 0xfffu;
        d.cls = C_LOADSTORE;
        d.flags = DF_VALID | ((opc != 0u) ? DF_LOAD : 0) | (size << 8) | (opc << 12);
        d.imm = (int32_t)(imm12 << size);
        rt = insn & 0x1fu; rn = (insn >> 5) & 0x1fu;
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    /* FP / SIMD */
    if ((insn & 0x0e000000u) == 0x0e000000u) {
        d.cls = C_FP_SIMD;
        d.flags = DF_VALID | (sf ? DF_SF : 0);
        d.regs = gpu_regs(rd, rn, rm, rt);
        return d;
    }
    return d;
}
#endif
