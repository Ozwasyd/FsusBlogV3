// Hand-written ARM64 NEON ML-DSA-65 (FIPS 204, q=8380417, n=256) NTT, InvNTT, and PointwiseMul kernels.
// Uses 4-instruction 32-bit signed Montgomery multiplication (mul/sqdmulh/sqdmulh/shsub).
// Fuses layers len=32..1 in NEON registers v0..v15 (64 int32_t per block = zero memory traffic across 6 layers!).
// Strictly constant-time (zero secret-dependent branches or memory accesses).

#if defined(__aarch64__)

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .text
    .p2align 4

// 32-bit signed Montgomery multiply: dst.4s = (va.4s * z) * 2^-32 mod q (q = 8380417 in v30.s[0])
.macro DSA_MONT_LANE dst, va, z_reg, zq_reg, lane
    mul     v24.4s, \va\().4s, \zq_reg\().s[\lane]
    sqdmulh v25.4s, \va\().4s, \z_reg\().s[\lane]
    sqdmulh v26.4s, v24.4s, v30.s[0]
    shsub   \dst\().4s, v25.4s, v26.4s
.endm

// 32-bit signed Montgomery multiply by vector vb.4s with pre-twisted vb_qinv.4s
.macro DSA_MONT_VEC dst, va, vb, vb_qinv
    mul     v24.4s, \va\().4s, \vb_qinv\().4s
    sqdmulh v25.4s, \va\().4s, \vb\().4s
    sqdmulh v26.4s, v24.4s, v30.s[0]
    shsub   \dst\().4s, v25.4s, v26.4s
.endm

.macro DSA_CT_BFLY a, b, z_reg, zq_reg, lane
    DSA_MONT_LANE v27, \b, \z_reg, \zq_reg, \lane
    sub     \b\().4s, \a\().4s, v27.4s
    add     \a\().4s, \a\().4s, v27.4s
.endm

// Pipelined 2-butterfly CT macro: saturates 4-wide NEON mul/sqdmulh pipes (clobbers v16, v24..v29, v31)
.macro DSA_CT_BFLY2 a0, b0, a1, b1, z_reg, zq_reg, lane0, lane1
    mul     v24.4s, \b0\().4s, \zq_reg\().s[\lane0]
    mul     v28.4s, \b1\().4s, \zq_reg\().s[\lane1]
    sqdmulh v25.4s, \b0\().4s, \z_reg\().s[\lane0]
    sqdmulh v29.4s, \b1\().4s, \z_reg\().s[\lane1]
    sqdmulh v26.4s, v24.4s, v30.s[0]
    sqdmulh v31.4s, v28.4s, v30.s[0]
    shsub   v27.4s, v25.4s, v26.4s
    shsub   v16.4s, v29.4s, v31.4s
    sub     \b0\().4s, \a0\().4s, v27.4s
    add     \a0\().4s, \a0\().4s, v27.4s
    sub     \b1\().4s, \a1\().4s, v16.4s
    add     \a1\().4s, \a1\().4s, v16.4s
.endm

.macro DSA_GS_BFLY a, b, z_reg, zq_reg, lane
    sub     v28.4s, \a\().4s, \b\().4s
    add     \a\().4s, \a\().4s, \b\().4s
    DSA_MONT_LANE \b, v28, \z_reg, \zq_reg, \lane
.endm

// Pipelined 2-butterfly GS macro: saturates 4-wide NEON mul/sqdmulh pipes (clobbers v16, v17, v24..v29, v31)
.macro DSA_GS_BFLY2 a0, b0, a1, b1, z_reg, zq_reg, lane0, lane1
    sub     v16.4s, \a0\().4s, \b0\().4s
    sub     v17.4s, \a1\().4s, \b1\().4s
    add     \a0\().4s, \a0\().4s, \b0\().4s
    add     \a1\().4s, \a1\().4s, \b1\().4s
    mul     v24.4s, v16.4s, \zq_reg\().s[\lane0]
    mul     v28.4s, v17.4s, \zq_reg\().s[\lane1]
    sqdmulh v25.4s, v16.4s, \z_reg\().s[\lane0]
    sqdmulh v29.4s, v17.4s, \z_reg\().s[\lane1]
    sqdmulh v26.4s, v24.4s, v30.s[0]
    sqdmulh v31.4s, v28.4s, v30.s[0]
    shsub   \b0\().4s, v25.4s, v26.4s
    shsub   \b1\().4s, v29.4s, v31.4s
.endm

// -----------------------------------------------------------------------------
// void fsus_mldsa_ntt_arm64(int32_t a[256], const int32_t* zetas, const int32_t* zetas_qinv)
//   x0 = a[256], x1 = zetas[256] (FIPS 204 standard order, zetas[1..255]),
//   x2 = zetas_qinv[256] ((int32_t)((uint32_t)zetas[k] * 58728449u))
// -----------------------------------------------------------------------------
    .globl SYM(fsus_mldsa_ntt_arm64)
SYM(fsus_mldsa_ntt_arm64):
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    // Load q = 8380417 = 0x7FE001 into v30.4s
    movz    w9, #0xE001
    movk    w9, #0x007F, lsl #16
    dup     v30.4s, w9

    // Layer 1 (len = 128): zeta = zetas[1]
    ldr     s20, [x1, #4]
    ldr     s21, [x2, #4]
    mov     x3, x0
    add     x4, x0, #512
    mov     w5, #16                     // 32 vectors = 128 int32_t (2 vecs/iter)
L_dsa_ntt_l1:
    ld1     {v0.4s, v1.4s}, [x3]
    ld1     {v2.4s, v3.4s}, [x4]
    DSA_CT_BFLY2 v0, v2, v1, v3, v20, v21, 0, 0
    st1     {v0.4s, v1.4s}, [x3], #32
    st1     {v2.4s, v3.4s}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_dsa_ntt_l1

    // Layer 2 (len = 64): zetas[2..3]
    add     x6, x1, #8
    add     x7, x2, #8
    mov     x3, x0
    mov     w11, #2
L_dsa_ntt_l2_blk:
    ldr     s20, [x6], #4
    ldr     s21, [x7], #4
    add     x4, x3, #256
    mov     w5, #8
L_dsa_ntt_l2_in:
    ld1     {v0.4s, v1.4s}, [x3]
    ld1     {v2.4s, v3.4s}, [x4]
    DSA_CT_BFLY2 v0, v2, v1, v3, v20, v21, 0, 0
    st1     {v0.4s, v1.4s}, [x3], #32
    st1     {v2.4s, v3.4s}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_dsa_ntt_l2_in
    add     x3, x3, #256
    subs    w11, w11, #1
    b.ne    L_dsa_ntt_l2_blk

    // Layers 3..8 (len = 32, 16, 8, 4, 2, 1) fused IN-REGISTERS v0..v15 per 64-coeff block (4 blocks)!
    // Block b in {0..3} starts at a + 256*b bytes (64 int32_t = 16 NEON regs v0..v15)
    mov     x3, x0
    mov     w11, #0
L_dsa_ntt_fused:
    mov     x4, x3
    ld1     {v0.4s,  v1.4s,  v2.4s,  v3.4s},  [x4], #64
    ld1     {v4.4s,  v5.4s,  v6.4s,  v7.4s},  [x4], #64
    ld1     {v8.4s,  v9.4s,  v10.4s, v11.4s}, [x4], #64
    ld1     {v12.4s, v13.4s, v14.4s, v15.4s}, [x4]

    // Layer 3 (len = 32): zetas[4 + b]
    add     w12, w11, #4
    ldr     s20, [x1, w12, uxtw #2]
    ldr     s21, [x2, w12, uxtw #2]
    DSA_CT_BFLY2 v0, v8,  v1, v9,  v20, v21, 0, 0
    DSA_CT_BFLY2 v2, v10, v3, v11, v20, v21, 0, 0
    DSA_CT_BFLY2 v4, v12, v5, v13, v20, v21, 0, 0
    DSA_CT_BFLY2 v6, v14, v7, v15, v20, v21, 0, 0

    // Layer 4 (len = 16): zetas[8 + 2*b .. +1]
    lsl     w12, w11, #1
    add     w12, w12, #8
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2
    ldr     d20, [x6]
    ldr     d21, [x7]
    DSA_CT_BFLY2 v0, v4,  v1, v5,  v20, v21, 0, 0
    DSA_CT_BFLY2 v2, v6,  v3, v7,  v20, v21, 0, 0
    DSA_CT_BFLY2 v8, v12, v9, v13, v20, v21, 1, 1
    DSA_CT_BFLY2 v10, v14, v11, v15, v20, v21, 1, 1

    // Layer 5 (len = 8): zetas[16 + 4*b .. +3]
    lsl     w12, w11, #2
    add     w12, w12, #16
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2
    ldr     q20, [x6]
    ldr     q21, [x7]
    DSA_CT_BFLY2 v0, v2,   v1, v3,   v20, v21, 0, 0
    DSA_CT_BFLY2 v4, v6,   v5, v7,   v20, v21, 1, 1
    DSA_CT_BFLY2 v8, v10,  v9, v11,  v20, v21, 2, 2
    DSA_CT_BFLY2 v12, v14, v13, v15, v20, v21, 3, 3

    // Layer 6 (len = 4): zetas[32 + 8*b .. +7]
    lsl     w12, w11, #3
    add     w12, w12, #32
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2
    ld1     {v20.4s, v21.4s}, [x6]
    ld1     {v22.4s, v23.4s}, [x7]
    DSA_CT_BFLY2 v0,  v1,  v2,  v3,  v20, v22, 0, 1
    DSA_CT_BFLY2 v4,  v5,  v6,  v7,  v20, v22, 2, 3
    DSA_CT_BFLY2 v8,  v9,  v10, v11, v21, v23, 0, 1
    DSA_CT_BFLY2 v12, v13, v14, v15, v21, v23, 2, 3

    // Layer 7 (len = 2): 16 zetas at zetas[64 + 16*b .. +15]
    // Across each pair (va, vb): trn1.2d = [va[0,1], vb[0,1]], trn2.2d = [va[2,3], vb[2,3]]
    lsl     w12, w11, #4
    add     w12, w12, #64
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2

    .macro DSA_NTT_L7_PAIR va, vb, zvec, zqvec, half
        trn1    v16.2d, \va\().2d, \vb\().2d
        trn2    v17.2d, \va\().2d, \vb\().2d
        .if \half == 0
        zip1    v18.4s, \zvec\().4s, \zvec\().4s
        zip1    v19.4s, \zqvec\().4s, \zqvec\().4s
        .else
        zip2    v18.4s, \zvec\().4s, \zvec\().4s
        zip2    v19.4s, \zqvec\().4s, \zqvec\().4s
        .endif
        DSA_MONT_VEC v27, v17, v18, v19
        sub     v17.4s, v16.4s, v27.4s
        add     v16.4s, v16.4s, v27.4s
        trn1    \va\().2d, v16.2d, v17.2d
        trn2    \vb\().2d, v16.2d, v17.2d
    .endm

    ld1     {v20.4s, v21.4s}, [x6], #32
    ld1     {v22.4s, v23.4s}, [x7], #32
    DSA_NTT_L7_PAIR v0,  v1,  v20, v22, 0
    DSA_NTT_L7_PAIR v2,  v3,  v20, v22, 1
    DSA_NTT_L7_PAIR v4,  v5,  v21, v23, 0
    DSA_NTT_L7_PAIR v6,  v7,  v21, v23, 1
    ld1     {v20.4s, v21.4s}, [x6]
    ld1     {v22.4s, v23.4s}, [x7]
    DSA_NTT_L7_PAIR v8,  v9,  v20, v22, 0
    DSA_NTT_L7_PAIR v10, v11, v20, v22, 1
    DSA_NTT_L7_PAIR v12, v13, v21, v23, 0
    DSA_NTT_L7_PAIR v14, v15, v21, v23, 1

    // Layer 8 (len = 1): 32 zetas at zetas[128 + 32*b .. +31]
    // Across each pair (va, vb): uzp1.4s = [va[0], va[2], vb[0], vb[2]], uzp2.4s = [va[1], va[3], vb[1], vb[3]]
    // Matches sequential 4 zetas directly! zip1.4s / zip2.4s restores va, vb!
    lsl     w12, w11, #5
    add     w12, w12, #128
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2

    .macro DSA_NTT_L8_PAIR va, vb
        ldr     q20, [x6], #16
        ldr     q21, [x7], #16
        uzp1    v16.4s, \va\().4s, \vb\().4s
        uzp2    v17.4s, \va\().4s, \vb\().4s
        DSA_MONT_VEC v27, v17, v20, v21
        sub     v17.4s, v16.4s, v27.4s
        add     v16.4s, v16.4s, v27.4s
        zip1    \va\().4s, v16.4s, v17.4s
        zip2    \vb\().4s, v16.4s, v17.4s
    .endm

    DSA_NTT_L8_PAIR v0,  v1
    DSA_NTT_L8_PAIR v2,  v3
    DSA_NTT_L8_PAIR v4,  v5
    DSA_NTT_L8_PAIR v6,  v7
    DSA_NTT_L8_PAIR v8,  v9
    DSA_NTT_L8_PAIR v10, v11
    DSA_NTT_L8_PAIR v12, v13
    DSA_NTT_L8_PAIR v14, v15

    mov     x4, x3
    st1     {v0.4s,  v1.4s,  v2.4s,  v3.4s},  [x4], #64
    st1     {v4.4s,  v5.4s,  v6.4s,  v7.4s},  [x4], #64
    st1     {v8.4s,  v9.4s,  v10.4s, v11.4s}, [x4], #64
    st1     {v12.4s, v13.4s, v14.4s, v15.4s}, [x4]
    add     x3, x3, #256
    add     w11, w11, #1
    cmp     w11, #4
    b.ne    L_dsa_ntt_fused

    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_invntt_arm64(int32_t a[256], const int32_t* inv_zetas, const int32_t* inv_zetas_qinv)
//   inv_zetas[256] holds FIPS 204 InvNTT negated zetas (-zetas[255..1]) in sequential layer order:
//     [0..127]   = len=1  (-zetas[255..128], 32 per 64-coeff block)
//     [128..191] = len=2  (-zetas[127..64],  16 per block)
//     [192..223] = len=4  (-zetas[63..32],   8 per block)
//     [224..239] = len=8  (-zetas[31..16],   4 per block)
//     [240..247] = len=16 (-zetas[15..8],    2 per block)
//     [248..251] = len=32 (-zetas[7..4],     1 per block)
//     [252..253] = len=64 (-zetas[3..2])
//     [254]      = len=128(-zetas[1])
//     [255]      = f = 41978 (256^-1 * R^2 mod 8380417)
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_invntt_arm64)
SYM(fsus_mldsa_invntt_arm64):
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    movz    w9, #0xE001
    movk    w9, #0x007F, lsl #16
    dup     v30.4s, w9

    // Fused layers len=1, 2, 4, 8, 16, 32 in v0..v15 per 64-coeff block
    mov     x3, x0
    mov     w11, #0
L_dsa_intt_fused:
    mov     x4, x3
    ld1     {v0.4s,  v1.4s,  v2.4s,  v3.4s},  [x4], #64
    ld1     {v4.4s,  v5.4s,  v6.4s,  v7.4s},  [x4], #64
    ld1     {v8.4s,  v9.4s,  v10.4s, v11.4s}, [x4], #64
    ld1     {v12.4s, v13.4s, v14.4s, v15.4s}, [x4]

    // Layer len = 1: 32 zetas at [32*b .. 32*b+31]
    lsl     w12, w11, #5
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2

    .macro DSA_INTT_L1_PAIR va, vb
        ldr     q20, [x6], #16
        ldr     q21, [x7], #16
        uzp1    v16.4s, \va\().4s, \vb\().4s
        uzp2    v17.4s, \va\().4s, \vb\().4s
        sub     v28.4s, v16.4s, v17.4s
        add     v16.4s, v16.4s, v17.4s
        DSA_MONT_VEC v17, v28, v20, v21
        zip1    \va\().4s, v16.4s, v17.4s
        zip2    \vb\().4s, v16.4s, v17.4s
    .endm

    DSA_INTT_L1_PAIR v0,  v1
    DSA_INTT_L1_PAIR v2,  v3
    DSA_INTT_L1_PAIR v4,  v5
    DSA_INTT_L1_PAIR v6,  v7
    DSA_INTT_L1_PAIR v8,  v9
    DSA_INTT_L1_PAIR v10, v11
    DSA_INTT_L1_PAIR v12, v13
    DSA_INTT_L1_PAIR v14, v15

    // Layer len = 2: 16 zetas at [128 + 16*b]
    lsl     w12, w11, #4
    add     w12, w12, #128
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2

    .macro DSA_INTT_L2_PAIR va, vb, zvec, zqvec, half
        trn1    v16.2d, \va\().2d, \vb\().2d
        trn2    v17.2d, \va\().2d, \vb\().2d
        .if \half == 0
        zip1    v18.4s, \zvec\().4s, \zvec\().4s
        zip1    v19.4s, \zqvec\().4s, \zqvec\().4s
        .else
        zip2    v18.4s, \zvec\().4s, \zvec\().4s
        zip2    v19.4s, \zqvec\().4s, \zqvec\().4s
        .endif
        sub     v28.4s, v16.4s, v17.4s
        add     v16.4s, v16.4s, v17.4s
        DSA_MONT_VEC v17, v28, v18, v19
        trn1    \va\().2d, v16.2d, v17.2d
        trn2    \vb\().2d, v16.2d, v17.2d
    .endm

    ld1     {v20.4s, v21.4s}, [x6], #32
    ld1     {v22.4s, v23.4s}, [x7], #32
    DSA_INTT_L2_PAIR v0,  v1,  v20, v22, 0
    DSA_INTT_L2_PAIR v2,  v3,  v20, v22, 1
    DSA_INTT_L2_PAIR v4,  v5,  v21, v23, 0
    DSA_INTT_L2_PAIR v6,  v7,  v21, v23, 1
    ld1     {v20.4s, v21.4s}, [x6]
    ld1     {v22.4s, v23.4s}, [x7]
    DSA_INTT_L2_PAIR v8,  v9,  v20, v22, 0
    DSA_INTT_L2_PAIR v10, v11, v20, v22, 1
    DSA_INTT_L2_PAIR v12, v13, v21, v23, 0
    DSA_INTT_L2_PAIR v14, v15, v21, v23, 1

    // Layer len = 4: 8 zetas at [192 + 8*b]
    lsl     w12, w11, #3
    add     w12, w12, #192
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2
    ld1     {v20.4s, v21.4s}, [x6]
    ld1     {v22.4s, v23.4s}, [x7]
    DSA_GS_BFLY2 v0,  v1,  v2,  v3,  v20, v22, 0, 1
    DSA_GS_BFLY2 v4,  v5,  v6,  v7,  v20, v22, 2, 3
    DSA_GS_BFLY2 v8,  v9,  v10, v11, v21, v23, 0, 1
    DSA_GS_BFLY2 v12, v13, v14, v15, v21, v23, 2, 3

    // Layer len = 8: 4 zetas at [224 + 4*b]
    lsl     w12, w11, #2
    add     w12, w12, #224
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2
    ldr     q20, [x6]
    ldr     q21, [x7]
    DSA_GS_BFLY2 v0, v2,   v1, v3,   v20, v21, 0, 0
    DSA_GS_BFLY2 v4, v6,   v5, v7,   v20, v21, 1, 1
    DSA_GS_BFLY2 v8, v10,  v9, v11,  v20, v21, 2, 2
    DSA_GS_BFLY2 v12, v14, v13, v15, v20, v21, 3, 3

    // Layer len = 16: 2 zetas at [240 + 2*b]
    lsl     w12, w11, #1
    add     w12, w12, #240
    add     x6, x1, w12, uxtw #2
    add     x7, x2, w12, uxtw #2
    ldr     d20, [x6]
    ldr     d21, [x7]
    DSA_GS_BFLY2 v0, v4,   v1, v5,   v20, v21, 0, 0
    DSA_GS_BFLY2 v2, v6,   v3, v7,   v20, v21, 0, 0
    DSA_GS_BFLY2 v8, v12,  v9, v13,  v20, v21, 1, 1
    DSA_GS_BFLY2 v10, v14, v11, v15, v20, v21, 1, 1

    // Layer len = 32: 1 zeta at [248 + b]
    add     w12, w11, #248
    ldr     s20, [x1, w12, uxtw #2]
    ldr     s21, [x2, w12, uxtw #2]
    DSA_GS_BFLY2 v0, v8,  v1, v9,  v20, v21, 0, 0
    DSA_GS_BFLY2 v2, v10, v3, v11, v20, v21, 0, 0
    DSA_GS_BFLY2 v4, v12, v5, v13, v20, v21, 0, 0
    DSA_GS_BFLY2 v6, v14, v7, v15, v20, v21, 0, 0

    mov     x4, x3
    st1     {v0.4s,  v1.4s,  v2.4s,  v3.4s},  [x4], #64
    st1     {v4.4s,  v5.4s,  v6.4s,  v7.4s},  [x4], #64
    st1     {v8.4s,  v9.4s,  v10.4s, v11.4s}, [x4], #64
    st1     {v12.4s, v13.4s, v14.4s, v15.4s}, [x4]
    add     x3, x3, #256
    add     w11, w11, #1
    cmp     w11, #4
    b.ne    L_dsa_intt_fused

    // Layer len = 64: zetas at [252..253]
    add     x6, x1, #1008
    add     x7, x2, #1008
    mov     x3, x0
    mov     w11, #2
L_dsa_intt_l7_blk:
    ldr     s20, [x6], #4
    ldr     s21, [x7], #4
    add     x4, x3, #256
    mov     w5, #8
L_dsa_intt_l7_in:
    ld1     {v0.4s, v1.4s}, [x3]
    ld1     {v2.4s, v3.4s}, [x4]
    DSA_GS_BFLY2 v0, v2, v1, v3, v20, v21, 0, 0
    st1     {v0.4s, v1.4s}, [x3], #32
    st1     {v2.4s, v3.4s}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_dsa_intt_l7_in
    add     x3, x3, #256
    subs    w11, w11, #1
    b.ne    L_dsa_intt_l7_blk

    // Layer len = 128 fused with final scale by f = inv_zetas[255] = 41978!
    // inv_zetas[254] = mont_reduce((-zetas[1]) * f), eliminating 128 Mont muls per InvNTT!
    ldr     s20, [x1, #1016]
    ldr     s21, [x2, #1016]
    ldr     s22, [x1, #1020]
    ldr     s23, [x2, #1020]
    mov     x3, x0
    add     x4, x0, #512
    mov     w5, #16
L_dsa_intt_l8:
    ld1     {v0.4s, v1.4s}, [x3]
    ld1     {v2.4s, v3.4s}, [x4]
    sub     v16.4s, v0.4s, v2.4s
    sub     v18.4s, v1.4s, v3.4s
    add     v0.4s,  v0.4s, v2.4s
    add     v1.4s,  v1.4s, v3.4s
    // Pipelined 4-way fused Mont mul: (u+v)*f and (u-v)*f_z1
    mul     v24.4s, v0.4s,  v23.s[0]
    mul     v28.4s, v1.4s,  v23.s[0]
    mul     v26.4s, v16.4s, v21.s[0]
    mul     v31.4s, v18.4s, v21.s[0]
    sqdmulh v25.4s, v0.4s,  v22.s[0]
    sqdmulh v29.4s, v1.4s,  v22.s[0]
    sqdmulh v17.4s, v16.4s, v20.s[0]
    sqdmulh v19.4s, v18.4s, v20.s[0]
    sqdmulh v24.4s, v24.4s, v30.s[0]
    sqdmulh v28.4s, v28.4s, v30.s[0]
    sqdmulh v26.4s, v26.4s, v30.s[0]
    sqdmulh v31.4s, v31.4s, v30.s[0]
    shsub   v0.4s,  v25.4s, v24.4s
    shsub   v1.4s,  v29.4s, v28.4s
    shsub   v2.4s,  v17.4s, v26.4s
    shsub   v3.4s,  v19.4s, v31.4s
    st1     {v0.4s, v1.4s}, [x3], #32
    st1     {v2.4s, v3.4s}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_dsa_intt_l8

    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_pointwise_acc_arm64(int32_t r[256], const int32_t a[256], const int32_t b[256], int accumulate)
//   Computes r[i] = (accumulate ? r[i] : 0) + mont_mul(a[i], b[i]), 16 coeffs/iter!
//   Zero callee-saved spills!
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_pointwise_acc_arm64)
SYM(fsus_mldsa_pointwise_acc_arm64):
    movz    w9, #0xE001
    movk    w9, #0x007F, lsl #16
    dup     v30.4s, w9                  // q = 8380417
    movz    w10, #0x2001
    movk    w10, #0x0380, lsl #16       // qinv = 58728449 = 0x03802001
    dup     v31.4s, w10
    mov     w11, #16                    // 16 * 16 = 256 coeffs

    .p2align 4
L_dsa_pw_loop:
    ld1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x1], #64
    ld1     {v4.4s, v5.4s, v6.4s, v7.4s}, [x2], #64

    mul     v16.4s, v4.4s, v31.4s
    mul     v17.4s, v5.4s, v31.4s
    mul     v18.4s, v6.4s, v31.4s
    mul     v19.4s, v7.4s, v31.4s

    DSA_MONT_VEC v0, v0, v4, v16
    DSA_MONT_VEC v1, v1, v5, v17
    DSA_MONT_VEC v2, v2, v6, v18
    DSA_MONT_VEC v3, v3, v7, v19

    cbz     w3, L_dsa_pw_store
    ld1     {v20.4s, v21.4s, v22.4s, v23.4s}, [x0]
    add     v0.4s, v0.4s, v20.4s
    add     v1.4s, v1.4s, v21.4s
    add     v2.4s, v2.4s, v22.4s
    add     v3.4s, v3.4s, v23.4s
L_dsa_pw_store:
    st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    subs    w11, w11, #1
    b.ne    L_dsa_pw_loop
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_pointwise_premul_arm64(int32_t r[256], const int32_t a[256],
//                                        const int32_t c[256], const int32_t c_qinv[256])
//   Computes r[i] = mont_mul(a[i], c[i]) using pre-twisted c_qinv[i] = c[i] * qinv!
//   Eliminates 64 NEON mul(..., qinv) + branch per polynomial across all c*s1, c*s2, c*t0!
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_pointwise_premul_arm64)
SYM(fsus_mldsa_pointwise_premul_arm64):
    movz    w9, #0xE001
    movk    w9, #0x007F, lsl #16
    dup     v30.4s, w9                  // q = 8380417
    mov     w11, #16                    // 16 * 16 = 256 coeffs

    .p2align 4
L_dsa_pw_pre_loop:
    ld1     {v0.4s,  v1.4s,  v2.4s,  v3.4s},  [x1], #64
    ld1     {v4.4s,  v5.4s,  v6.4s,  v7.4s},  [x2], #64
    ld1     {v16.4s, v17.4s, v18.4s, v19.4s}, [x3], #64

    mul     v20.4s, v0.4s, v16.4s
    mul     v21.4s, v1.4s, v17.4s
    mul     v22.4s, v2.4s, v18.4s
    mul     v23.4s, v3.4s, v19.4s
    sqdmulh v24.4s, v0.4s, v4.4s
    sqdmulh v25.4s, v1.4s, v5.4s
    sqdmulh v26.4s, v2.4s, v6.4s
    sqdmulh v27.4s, v3.4s, v7.4s
    sqdmulh v20.4s, v20.4s, v30.s[0]
    sqdmulh v21.4s, v21.4s, v30.s[0]
    sqdmulh v22.4s, v22.4s, v30.s[0]
    sqdmulh v23.4s, v23.4s, v30.s[0]
    shsub   v0.4s,  v24.4s, v20.4s
    shsub   v1.4s,  v25.4s, v21.4s
    shsub   v2.4s,  v26.4s, v22.4s
    shsub   v3.4s,  v27.4s, v23.4s

    st1     {v0.4s, v1.4s, v2.4s, v3.4s}, [x0], #64
    subs    w11, w11, #1
    b.ne    L_dsa_pw_pre_loop
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_polyvec_dot5_arm64(int32_t r[256], const int32_t a[5][256], const int32_t b[5][256])
//   Fused 5-way lazy 64-bit dot product: r[i] = mont_reduce(sum_{j=0..4} (int64)a[j][i] * b[j][i]).
//   Only 1 Montgomery reduction per coeff (5x reduction vs pointwise_acc!), 0 intermediate r load/stores,
//   output strictly in (-q, q) -> eliminates post-dot dsa_poly_reduce()! Zero callee-saved spills!
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_polyvec_dot5_arm64)
SYM(fsus_mldsa_polyvec_dot5_arm64):
    movz    w9, #0xE001
    movk    w9, #0x007F, lsl #16
    dup     v30.4s, w9                  // q = 8380417
    movz    w10, #0x2001
    movk    w10, #0x0380, lsl #16       // qinv = 58728449
    dup     v31.4s, w10

    add     x3,  x1, #1024              // a[1]
    add     x4,  x1, #2048              // a[2]
    add     x5,  x1, #3072              // a[3]
    add     x6,  x1, #4096              // a[4]
    add     x7,  x2, #1024              // b[1]
    add     x8,  x2, #2048              // b[2]
    add     x9,  x2, #3072              // b[3]
    add     x10, x2, #4096              // b[4]
    mov     w11, #32                    // 32 * 8 = 256 coeffs

    .p2align 4
L_dsa_dot5_loop:
    ld1     {v4.4s, v5.4s}, [x1], #32
    ld1     {v6.4s, v7.4s}, [x2], #32
    smull   v0.2d,  v4.2s, v6.2s
    smull2  v1.2d,  v4.4s, v6.4s
    smull   v2.2d,  v5.2s, v7.2s
    smull2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x3], #32
    ld1     {v6.4s, v7.4s}, [x7], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x4], #32
    ld1     {v6.4s, v7.4s}, [x8], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x5], #32
    ld1     {v6.4s, v7.4s}, [x9], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x6], #32
    ld1     {v6.4s, v7.4s}, [x10], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    // Exact 64-bit signed Montgomery reduction across all 8 lanes
    uzp1    v16.4s, v0.4s, v1.4s
    uzp1    v17.4s, v2.4s, v3.4s
    mul     v16.4s, v16.4s, v31.4s
    mul     v17.4s, v17.4s, v31.4s
    smlsl   v0.2d,  v16.2s, v30.2s
    smlsl2  v1.2d,  v16.4s, v30.4s
    smlsl   v2.2d,  v17.2s, v30.2s
    smlsl2  v3.2d,  v17.4s, v30.4s
    uzp2    v0.4s,  v0.4s, v1.4s
    uzp2    v1.4s,  v2.4s, v3.4s
    st1     {v0.4s, v1.4s}, [x0], #32

    subs    w11, w11, #1
    b.ne    L_dsa_dot5_loop
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_polyvec_dot5_sub_arm64(
//     int32_t r[256], const int32_t a[5][256], const int32_t b[5][256],
//     const int32_t c[256], const int32_t t1[256])
//   Fused 6-term verify row: r[i] = mont_reduce(sum_{j=0..4} a[j][i]*b[j][i] - c[i]*t1[i]).
//   Zero callee-saved spills; output strictly in (-q, q)!
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_polyvec_dot5_sub_arm64)
SYM(fsus_mldsa_polyvec_dot5_sub_arm64):
    mov     x12, x3                     // c[256]
    mov     x13, x4                     // t1[256]
    movz    w9, #0xE001
    movk    w9, #0x007F, lsl #16
    dup     v30.4s, w9                  // q = 8380417
    movz    w10, #0x2001
    movk    w10, #0x0380, lsl #16       // qinv = 58728449
    dup     v31.4s, w10

    add     x3,  x1, #1024
    add     x4,  x1, #2048
    add     x5,  x1, #3072
    add     x6,  x1, #4096
    add     x7,  x2, #1024
    add     x8,  x2, #2048
    add     x9,  x2, #3072
    add     x10, x2, #4096
    mov     w11, #32

    .p2align 4
L_dsa_dot5s_loop:
    ld1     {v4.4s, v5.4s}, [x1], #32
    ld1     {v6.4s, v7.4s}, [x2], #32
    smull   v0.2d,  v4.2s, v6.2s
    smull2  v1.2d,  v4.4s, v6.4s
    smull   v2.2d,  v5.2s, v7.2s
    smull2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x3], #32
    ld1     {v6.4s, v7.4s}, [x7], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x4], #32
    ld1     {v6.4s, v7.4s}, [x8], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x5], #32
    ld1     {v6.4s, v7.4s}, [x9], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x6], #32
    ld1     {v6.4s, v7.4s}, [x10], #32
    smlal   v0.2d,  v4.2s, v6.2s
    smlal2  v1.2d,  v4.4s, v6.4s
    smlal   v2.2d,  v5.2s, v7.2s
    smlal2  v3.2d,  v5.4s, v7.4s

    ld1     {v4.4s, v5.4s}, [x12], #32
    ld1     {v6.4s, v7.4s}, [x13], #32
    smlsl   v0.2d,  v4.2s, v6.2s
    smlsl2  v1.2d,  v4.4s, v6.4s
    smlsl   v2.2d,  v5.2s, v7.2s
    smlsl2  v3.2d,  v5.4s, v7.4s

    uzp1    v16.4s, v0.4s, v1.4s
    uzp1    v17.4s, v2.4s, v3.4s
    mul     v16.4s, v16.4s, v31.4s
    mul     v17.4s, v17.4s, v31.4s
    smlsl   v0.2d,  v16.2s, v30.2s
    smlsl2  v1.2d,  v16.4s, v30.4s
    smlsl   v2.2d,  v17.2s, v30.2s
    smlsl2  v3.2d,  v17.4s, v30.4s
    uzp2    v0.4s,  v0.4s, v1.4s
    uzp2    v1.4s,  v2.4s, v3.4s
    st1     {v0.4s, v1.4s}, [x0], #32

    subs    w11, w11, #1
    b.ne    L_dsa_dot5s_loop
    ret

#endif // __aarch64__

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
