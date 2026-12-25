/* ARM64 fixed-work benchmark suite, same machine code on QEMU TCG (bare metal)
   and on native Linux arm64 (-DNATIVE). Timing via cntvct_el0. */
.text
.global _start
_start:
#ifndef NATIVE
        adrp    x0, stack_top
        add     x0, x0, :lo12:stack_top
        mov     sp, x0
        mrs     x0, cpacr_el1
        orr     x0, x0, #(3 << 20)      /* CPACR_EL1.FPEN = 0b11: enable FP/SIMD at EL1/EL0 */
        msr     cpacr_el1, x0
        isb
#endif
        mrs     x19, cntfrq_el0
        adrp    x0, s_freq
        add     x0, x0, :lo12:s_freq
        bl      puts
        mov     x0, x19
        bl      put_dec
        bl      put_nl

/* ---------------- 1. alu_chain: dependent ALU chain, 200M iters ------- */
        adrp    x0, s_alu_chain
        add     x0, x0, :lo12:s_alu_chain
        bl      puts
        mov     x1, #0
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        movz    x5, #0xC200
        movk    x5, #0xBEB, lsl #16
        mrs     x20, cntvct_el0
1:      add     x1, x1, #1
        add     x2, x2, #3
        eor     x3, x3, x1
        add     x4, x4, x2
        add     x1, x1, x3, lsr #1
        subs    x5, x5, #1
        b.ne    1b
        mrs     x21, cntvct_el0
        sub     x0, x21, x20
        bl      put_dec
        bl      put_nl

/* ---------------- 2. alu_ilp: 4 independent adds, 200M iters --------- */
        adrp    x0, s_alu_ilp
        add     x0, x0, :lo12:s_alu_ilp
        bl      puts
        mov     x1, #0
        mov     x2, #0
        mov     x3, #0
        mov     x4, #0
        movz    x5, #0xC200
        movk    x5, #0xBEB, lsl #16
        mrs     x20, cntvct_el0
2:      add     x1, x1, #1
        add     x2, x2, #3
        add     x3, x3, #5
        add     x4, x4, #7
        subs    x5, x5, #1
        b.ne    2b
        mrs     x21, cntvct_el0
        sub     x0, x21, x20
        bl      put_dec
        bl      put_nl

/* ---------------- 3. branch: xorshift + data-dependent branch, 100M -- */
        adrp    x0, s_branch
        add     x0, x0, :lo12:s_branch
        bl      puts
        movz    x1, #0x567
        movk    x1, #0x1234, lsl #16
        movz    x2, #0xBEEF
        movk    x2, #0xDEAD, lsl #16
        mov     x3, #0
        movz    x5, #0x86A0          /* 100,000,000 = 0x05F5E100 */
        movk    x5, #0x5F5, lsl #16
        mrs     x20, cntvct_el0
3:      eor     x1, x1, x1, lsl #13
        eor     x1, x1, x1, lsr #7
        eor     x1, x1, x1, lsl #17
        tst     x1, #1
        b.eq    4f
        eor     x2, x2, x1
        b       5f
4:      add     x3, x3, #1
5:      subs    x5, x5, #1
        b.ne    3b
        mrs     x21, cntvct_el0
        sub     x0, x21, x20
        bl      put_dec
        bl      put_nl

/* ---------------- 4. neon: 4x integer mla per iter, 100M ------------ */
        adrp    x0, s_neon
        add     x0, x0, :lo12:s_neon
        bl      puts
        movi    v0.4s, #0
        movi    v1.4s, #3
        movi    v2.4s, #5
        movi    v3.4s, #0
        movi    v4.4s, #0
        movi    v5.4s, #0
        movz    x5, #0x86A0
        movk    x5, #0x5F5, lsl #16
        mrs     x20, cntvct_el0
6:      mla     v0.4s, v1.4s, v2.4s
        mla     v3.4s, v1.4s, v2.4s
        mla     v4.4s, v1.4s, v2.4s
        mla     v5.4s, v1.4s, v2.4s
        subs    x5, x5, #1
        b.ne    6b
        mrs     x21, cntvct_el0
        sub     x0, x21, x20
        bl      put_dec
        bl      put_nl

/* ---------------- 5. fp: 4 independent scalar double adds, 50M ------- */
        adrp    x0, s_fp
        add     x0, x0, :lo12:s_fp
        bl      puts
        movz    x1, #0x0000
        movk    x1, #0x3FF0, lsl #48     /* 1.0 */
        fmov    d1, x1
        fmov    d2, x1
        fmov    d3, x1
        fmov    d4, x1
        movz    x1, #0x0000
        movk    x1, #0x3FE0, lsl #48     /* 0.5 */
        fmov    d5, x1
        movz    x5, #0x4B40              /* 5,000,000 = 0x004C4B40 */
        movk    x5, #0x004C, lsl #16
        mrs     x20, cntvct_el0
7:      fadd    d1, d1, d5
        fadd    d2, d2, d5
        fadd    d3, d3, d5
        fadd    d4, d4, d5
        subs    x5, x5, #1
        b.ne    7b
        mrs     x21, cntvct_el0
        sub     x0, x21, x20
        bl      put_dec
        bl      put_nl

/* ---------------- 6. memcpy: 32KB block x 16384 = 512MB ------------- */
        adrp    x0, s_memcpy
        add     x0, x0, :lo12:s_memcpy
        bl      puts
        adrp    x10, buf_a
        add     x10, x10, :lo12:buf_a
        adrp    x11, buf_b
        add     x11, x11, :lo12:buf_b
        movz    x6, #0x4000              /* outer 16384 */
        mrs     x20, cntvct_el0
8:      mov     x12, x10
        mov     x13, x11
        mov     x14, #512                /* 512 x 64B = 32KB */
9:      ldp     q0, q1, [x12]
        ldp     q2, q3, [x12, #32]
        stp     q0, q1, [x13]
        stp     q2, q3, [x13, #32]
        add     x12, x12, #64
        add     x13, x13, #64
        subs    x14, x14, #1
        b.ne    9b
        subs    x6, x6, #1
        b.ne    8b
        mrs     x21, cntvct_el0
        sub     x0, x21, x20
        bl      put_dec
        bl      put_nl

        adrp    x0, s_end
        add     x0, x0, :lo12:s_end
        bl      puts
#ifdef NATIVE
        mov     x0, #0
        mov     x8, #93
        svc     #0
#else
        mov     x0, #0x18
        movz    x1, #0x0026
        movk    x1, #0x2, lsl #16
        hlt     #0xf000
10:     wfi
        b       10b
#endif

/* ---- output helpers ---- */
puts:
        mov     x9, x0
        movz    x10, #0x0900, lsl #16    /* PL011 DR */
        movz    x11, #0x0901, lsl #16    /* PL011 FR */
11:     ldrb    w12, [x9], #1
        cbz     w12, 12f
#ifndef NATIVE
13:     ldr     w13, [x11]
        tst     w13, #0x20
        b.eq    13b
        str     w12, [x10]
#else
        mov     x0, #1
        mov     x1, x9
        sub     x1, x1, #1
        mov     x2, #1
        mov     x8, #64
        svc     #0
#endif
        b       11b
12:     ret

put_nl:
        adrp    x0, s_nl
        add     x0, x0, :lo12:s_nl
        b       puts

put_dec:
        adrp    x1, numbuf
        add     x1, x1, :lo12:numbuf
        add     x2, x1, #24
        mov     x3, #10
14:     udiv    x4, x0, x3
        msub    x5, x4, x3, x0
        add     x5, x5, #'0'
        strb    w5, [x2, #-1]!
        mov     x0, x4
        cbnz    x0, 14b
        mov     x0, x2
        b       puts

.section .rodata
s_freq:     .asciz "freq "
s_alu_chain:.asciz "alu_chain "
s_alu_ilp:  .asciz "alu_ilp "
s_branch:   .asciz "branch "
s_neon:     .asciz "neon "
s_fp:       .asciz "fp "
s_memcpy:   .asciz "memcpy "
s_end:      .asciz "suite_done\n"
s_nl:       .asciz "\n"

.section .bss
.balign 64
numbuf: .space 32
.balign 4096
buf_a:  .space 32768
buf_b:  .space 32768
.balign 16
        .space 16384
stack_top:
