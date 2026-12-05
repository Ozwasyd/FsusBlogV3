// Hand-written ARM64 NEON ML-KEM-768 (FIPS 203, q=3329, n=256) NTT, InvNTT, and BaseMul kernels.
// Uses Becker-Hwang-Kannwischer 4-instruction signed Montgomery multiplication (mul/sqdmulh/sqdmulh/shsub).
// Note: AArch64 indexed 16-bit element ops (.h[idx]) require operand register in v0..v15 -> twiddles use v12..v15,
// while q=3329 (v30.8h) and barrett=20159 (v29.8h) use full vector-vector ops.
// Strictly constant-time (zero secret-dependent branches or memory accesses).

#if defined(__aarch64__)

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .text
    .p2align 4

// Signed Montgomery multiply of vector va.8h by scalar lane (z_reg.h[lane], zq_reg.h[lane]) with z_reg, zq_reg in v0..v15.
// v30.8h = dup(3329); clobbers v24, v25, v26; output in dst.8h
.macro FQMUL_LANE dst, va, z_reg, zq_reg, lane
    mul     v24.8h, \va\().8h, \zq_reg\().h[\lane]
    sqdmulh v25.8h, \va\().8h, \z_reg\().h[\lane]
    sqdmulh v26.8h, v24.8h, v30.8h
    shsub   \dst\().8h, v25.8h, v26.8h
.endm

// Signed Montgomery multiply of vector va.8h by vector vb.8h (vb_qinv = vb * (-3327) mod 2^16)
.macro FQMUL_VEC dst, va, vb, vb_qinv
    mul     v24.8h, \va\().8h, \vb_qinv\().8h
    sqdmulh v25.8h, \va\().8h, \vb\().8h
    sqdmulh v26.8h, v24.8h, v30.8h
    shsub   \dst\().8h, v25.8h, v26.8h
.endm

// Barrett reduction on va.8h (v30.8h=dup(3329), v29.8h=dup(20159))
.macro BARRETT_REDUCE va
    sqdmulh v24.8h, \va\().8h, v29.8h
    srshr   v24.8h, v24.8h, #11
    mls     \va\().8h, v24.8h, v30.8h
.endm

.macro BARRETT_REDUCE2 va, vb
    sqdmulh v24.8h, \va\().8h, v29.8h
    sqdmulh v25.8h, \vb\().8h, v29.8h
    srshr   v24.8h, v24.8h, #11
    srshr   v25.8h, v25.8h, #11
    mls     \va\().8h, v24.8h, v30.8h
    mls     \vb\().8h, v25.8h, v30.8h
.endm

.macro CT_BFLY a, b, z_reg, zq_reg, lane
    FQMUL_LANE v27, \b, \z_reg, \zq_reg, \lane
    sub     \b\().8h, \a\().8h, v27.8h
    add     \a\().8h, \a\().8h, v27.8h
.endm

// Pipelined 2-butterfly CT macro (clobbers v20..v27)
.macro CT_BFLY2 a0, b0, a1, b1, z_reg, zq_reg, lane0, lane1
    mul     v24.8h, \b0\().8h, \zq_reg\().h[\lane0]
    mul     v20.8h, \b1\().8h, \zq_reg\().h[\lane1]
    sqdmulh v25.8h, \b0\().8h, \z_reg\().h[\lane0]
    sqdmulh v21.8h, \b1\().8h, \z_reg\().h[\lane1]
    sqdmulh v26.8h, v24.8h, v30.8h
    sqdmulh v22.8h, v20.8h, v30.8h
    shsub   v27.8h, v25.8h, v26.8h
    shsub   v23.8h, v21.8h, v22.8h
    sub     \b0\().8h, \a0\().8h, v27.8h
    add     \a0\().8h, \a0\().8h, v27.8h
    sub     \b1\().8h, \a1\().8h, v23.8h
    add     \a1\().8h, \a1\().8h, v23.8h
.endm

.macro GS_BFLY a, b, z_reg, zq_reg, lane
    sub     v28.8h, \b\().8h, \a\().8h
    add     \a\().8h, \a\().8h, \b\().8h
    FQMUL_LANE \b, v28, \z_reg, \zq_reg, \lane
.endm

// Pipelined 2-butterfly GS macro (clobbers v20..v28, v31)
.macro GS_BFLY2 a0, b0, a1, b1, z_reg, zq_reg, lane0, lane1
    sub     v28.8h, \b0\().8h, \a0\().8h
    sub     v31.8h, \b1\().8h, \a1\().8h
    add     \a0\().8h, \a0\().8h, \b0\().8h
    add     \a1\().8h, \a1\().8h, \b1\().8h
    mul     v24.8h, v28.8h, \zq_reg\().h[\lane0]
    mul     v20.8h, v31.8h, \zq_reg\().h[\lane1]
    sqdmulh v25.8h, v28.8h, \z_reg\().h[\lane0]
    sqdmulh v21.8h, v31.8h, \z_reg\().h[\lane1]
    sqdmulh v26.8h, v24.8h, v30.8h
    sqdmulh v22.8h, v20.8h, v30.8h
    shsub   \b0\().8h, v25.8h, v26.8h
    shsub   \b1\().8h, v21.8h, v22.8h
.endm

// -----------------------------------------------------------------------------
// void fsus_mlkem_ntt_arm64(int16_t a[256], const int16_t* zetas, const int16_t* zetas_qinv)
// -----------------------------------------------------------------------------
    .globl SYM(fsus_mlkem_ntt_arm64)
SYM(fsus_mlkem_ntt_arm64):
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    mov     w9, #3329
    mov     w10, #20159
    dup     v30.8h, w9
    dup     v29.8h, w10

    // Layer 1 (len = 128): zeta = zetas[1] in v12.h[0], zetas_qinv[1] in v13.h[0]
    ldr     h12, [x1, #2]
    ldr     h13, [x2, #2]
    mov     x3, x0
    add     x4, x0, #256
    mov     w5, #8
L_kem_ntt_l1:
    ld1     {v0.8h, v1.8h}, [x3]
    ld1     {v2.8h, v3.8h}, [x4]
    CT_BFLY2 v0, v2, v1, v3, v12, v13, 0, 0
    st1     {v0.8h, v1.8h}, [x3], #32
    st1     {v2.8h, v3.8h}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_kem_ntt_l1

    // Layer 2 (len = 64): zetas[2..3]
    add     x6, x1, #4
    add     x7, x2, #4
    mov     x3, x0
    mov     w11, #2
L_kem_ntt_l2_blk:
    ldr     h12, [x6], #2
    ldr     h13, [x7], #2
    add     x4, x3, #128
    mov     w5, #4
L_kem_ntt_l2_in:
    ld1     {v0.8h, v1.8h}, [x3]
    ld1     {v2.8h, v3.8h}, [x4]
    CT_BFLY2 v0, v2, v1, v3, v12, v13, 0, 0
    st1     {v0.8h, v1.8h}, [x3], #32
    st1     {v2.8h, v3.8h}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_kem_ntt_l2_in
    add     x3, x3, #128
    subs    w11, w11, #1
    b.ne    L_kem_ntt_l2_blk

    // Layers 3..7 (len = 32, 16, 8, 4, 2) fused IN-REGISTERS v0..v7 per 64-coeff block (4 blocks)
    mov     x3, x0
    mov     w11, #0
L_kem_ntt_fused:
    ld1     {v0.8h, v1.8h, v2.8h, v3.8h}, [x3]
    add     x4, x3, #64
    ld1     {v4.8h, v5.8h, v6.8h, v7.8h}, [x4]

    // Layer 3 (len = 32): zetas[4 + b]
    add     w12, w11, #4
    ldr     h12, [x1, w12, uxtw #1]
    ldr     h13, [x2, w12, uxtw #1]
    CT_BFLY2 v0, v4, v1, v5, v12, v13, 0, 0
    CT_BFLY2 v2, v6, v3, v7, v12, v13, 0, 0

    // Layer 4 (len = 16): zetas[8 + 2*b .. +1]
    lsl     w12, w11, #1
    add     w12, w12, #8
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ldr     s12, [x6]
    ldr     s13, [x7]
    CT_BFLY2 v0, v2, v1, v3, v12, v13, 0, 0
    CT_BFLY2 v4, v6, v5, v7, v12, v13, 1, 1

    // Layer 5 (len = 8): zetas[16 + 4*b .. +3]
    lsl     w12, w11, #2
    add     w12, w12, #16
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ldr     d12, [x6]
    ldr     d13, [x7]
    CT_BFLY2 v0, v1, v2, v3, v12, v13, 0, 1
    CT_BFLY2 v4, v5, v6, v7, v12, v13, 2, 3

    // Layer 6 (len = 4): zetas[32 + 8*b .. +7]
    lsl     w12, w11, #3
    add     w12, w12, #32
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ldr     q12, [x6]
    ldr     q13, [x7]

    .macro KEM_NTT_L6 va, vb, idx0, idx1
        trn1    v8.2d,  \va\().2d, \vb\().2d
        trn2    v9.2d,  \va\().2d, \vb\().2d
        dup     v16.4h, v12.h[\idx0]
        dup     v17.4h, v12.h[\idx1]
        ins     v16.d[1], v17.d[0]
        dup     v18.4h, v13.h[\idx0]
        dup     v19.4h, v13.h[\idx1]
        ins     v18.d[1], v19.d[0]
        FQMUL_VEC v27, v9, v16, v18
        sub     v9.8h, v8.8h, v27.8h
        add     v8.8h, v8.8h, v27.8h
        trn1    \va\().2d, v8.2d, v9.2d
        trn2    \vb\().2d, v8.2d, v9.2d
    .endm

    KEM_NTT_L6 v0, v1, 0, 1
    KEM_NTT_L6 v2, v3, 2, 3
    KEM_NTT_L6 v4, v5, 4, 5
    KEM_NTT_L6 v6, v7, 6, 7

    // Layer 7 (len = 2): 16 zetas at zetas[64 + 16*b .. +15]
    lsl     w12, w11, #4
    add     w12, w12, #64
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ld1     {v12.8h, v13.8h}, [x6]      // zetas[0..7], zetas[8..15]
    ld1     {v14.8h, v15.8h}, [x7]      // zetas_qinv[0..7], zetas_qinv[8..15]

    .macro KEM_NTT_L7 va, vb, zdup, zqdup
        uzp1    v8.4s, \va\().4s, \vb\().4s
        uzp2    v9.4s, \va\().4s, \vb\().4s
        FQMUL_VEC v27, v9, \zdup, \zqdup
        sub     v9.8h, v8.8h, v27.8h
        add     v8.8h, v8.8h, v27.8h
        zip1    \va\().4s, v8.4s, v9.4s
        zip2    \vb\().4s, v8.4s, v9.4s
    .endm

    zip1    v16.8h, v12.8h, v12.8h
    zip1    v18.8h, v14.8h, v14.8h
    KEM_NTT_L7 v0, v1, v16, v18

    zip2    v16.8h, v12.8h, v12.8h
    zip2    v18.8h, v14.8h, v14.8h
    KEM_NTT_L7 v2, v3, v16, v18

    zip1    v16.8h, v13.8h, v13.8h
    zip1    v18.8h, v15.8h, v15.8h
    KEM_NTT_L7 v4, v5, v16, v18

    zip2    v16.8h, v13.8h, v13.8h
    zip2    v18.8h, v15.8h, v15.8h
    KEM_NTT_L7 v6, v7, v16, v18

    BARRETT_REDUCE2 v0, v1
    BARRETT_REDUCE2 v2, v3
    BARRETT_REDUCE2 v4, v5
    BARRETT_REDUCE2 v6, v7

    st1     {v0.8h, v1.8h, v2.8h, v3.8h}, [x3]
    st1     {v4.8h, v5.8h, v6.8h, v7.8h}, [x4]
    add     x3, x3, #128
    add     w11, w11, #1
    cmp     w11, #4
    b.ne    L_kem_ntt_fused

    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret

// -----------------------------------------------------------------------------
// void fsus_mlkem_invntt_arm64(int16_t a[256], const int16_t* inv_zetas, const int16_t* inv_zetas_qinv)
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mlkem_invntt_arm64)
SYM(fsus_mlkem_invntt_arm64):
    stp     d8,  d9,  [sp, #-64]!
    stp     d10, d11, [sp, #16]
    stp     d12, d13, [sp, #32]
    stp     d14, d15, [sp, #48]

    mov     w9, #3329
    mov     w10, #20159
    dup     v30.8h, w9
    dup     v29.8h, w10

    mov     x3, x0
    mov     w11, #0
L_kem_intt_fused:
    ld1     {v0.8h, v1.8h, v2.8h, v3.8h}, [x3]
    add     x4, x3, #64
    ld1     {v4.8h, v5.8h, v6.8h, v7.8h}, [x4]

    // Layer len = 2: 16 zetas at inv_zetas[16*b .. +15]
    lsl     w12, w11, #4
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ld1     {v12.8h, v13.8h}, [x6]
    ld1     {v14.8h, v15.8h}, [x7]

    .macro KEM_INTT_L1 va, vb, zdup, zqdup
        uzp1    v8.4s, \va\().4s, \vb\().4s
        uzp2    v9.4s, \va\().4s, \vb\().4s
        sub     v28.8h, v9.8h, v8.8h
        add     v8.8h,  v8.8h, v9.8h
        FQMUL_VEC v9, v28, \zdup, \zqdup
        zip1    \va\().4s, v8.4s, v9.4s
        zip2    \vb\().4s, v8.4s, v9.4s
    .endm

    zip1    v16.8h, v12.8h, v12.8h
    zip1    v18.8h, v14.8h, v14.8h
    KEM_INTT_L1 v0, v1, v16, v18

    zip2    v16.8h, v12.8h, v12.8h
    zip2    v18.8h, v14.8h, v14.8h
    KEM_INTT_L1 v2, v3, v16, v18

    zip1    v16.8h, v13.8h, v13.8h
    zip1    v18.8h, v15.8h, v15.8h
    KEM_INTT_L1 v4, v5, v16, v18

    zip2    v16.8h, v13.8h, v13.8h
    zip2    v18.8h, v15.8h, v15.8h
    KEM_INTT_L1 v6, v7, v16, v18

    // Layer len = 4: 8 zetas at inv_zetas[64 + 8*b]
    lsl     w12, w11, #3
    add     w12, w12, #64
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ldr     q12, [x6]
    ldr     q13, [x7]

    .macro KEM_INTT_L2 va, vb, idx0, idx1
        trn1    v8.2d,  \va\().2d, \vb\().2d
        trn2    v9.2d,  \va\().2d, \vb\().2d
        dup     v16.4h, v12.h[\idx0]
        dup     v17.4h, v12.h[\idx1]
        ins     v16.d[1], v17.d[0]
        dup     v18.4h, v13.h[\idx0]
        dup     v19.4h, v13.h[\idx1]
        ins     v18.d[1], v19.d[0]
        sub     v28.8h, v9.8h, v8.8h
        add     v8.8h,  v8.8h, v9.8h
        FQMUL_VEC v9, v28, v16, v18
        trn1    \va\().2d, v8.2d, v9.2d
        trn2    \vb\().2d, v8.2d, v9.2d
    .endm

    KEM_INTT_L2 v0, v1, 0, 1
    KEM_INTT_L2 v2, v3, 2, 3
    KEM_INTT_L2 v4, v5, 4, 5
    KEM_INTT_L2 v6, v7, 6, 7

    // Layer len = 8: 4 zetas at inv_zetas[96 + 4*b]
    lsl     w12, w11, #2
    add     w12, w12, #96
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ldr     d12, [x6]
    ldr     d13, [x7]
    GS_BFLY2 v0, v1, v2, v3, v12, v13, 0, 1
    GS_BFLY2 v4, v5, v6, v7, v12, v13, 2, 3

    BARRETT_REDUCE2 v0, v2
    BARRETT_REDUCE2 v4, v6

    // Layer len = 16: 2 zetas at inv_zetas[112 + 2*b]
    lsl     w12, w11, #1
    add     w12, w12, #112
    add     x6, x1, w12, uxtw #1
    add     x7, x2, w12, uxtw #1
    ldr     s12, [x6]
    ldr     s13, [x7]
    GS_BFLY2 v0, v2, v1, v3, v12, v13, 0, 0
    GS_BFLY2 v4, v6, v5, v7, v12, v13, 1, 1

    // Layer len = 32: 1 zeta at inv_zetas[120 + b]
    add     w12, w11, #120
    ldr     h12, [x1, w12, uxtw #1]
    ldr     h13, [x2, w12, uxtw #1]
    GS_BFLY2 v0, v4, v1, v5, v12, v13, 0, 0
    GS_BFLY2 v2, v6, v3, v7, v12, v13, 0, 0

    BARRETT_REDUCE2 v0, v1
    BARRETT_REDUCE2 v2, v3

    st1     {v0.8h, v1.8h, v2.8h, v3.8h}, [x3]
    st1     {v4.8h, v5.8h, v6.8h, v7.8h}, [x4]
    add     x3, x3, #128
    add     w11, w11, #1
    cmp     w11, #4
    b.ne    L_kem_intt_fused

    // Layer len = 64: zetas at inv_zetas[124..125]
    add     x6, x1, #248
    add     x7, x2, #248
    mov     x3, x0
    mov     w11, #2
L_kem_intt_l6_blk:
    ldr     h12, [x6], #2
    ldr     h13, [x7], #2
    add     x4, x3, #128
    mov     w5, #4
L_kem_intt_l6_in:
    ld1     {v0.8h, v1.8h}, [x3]
    ld1     {v2.8h, v3.8h}, [x4]
    GS_BFLY2 v0, v2, v1, v3, v12, v13, 0, 0
    BARRETT_REDUCE2 v0, v1
    st1     {v0.8h, v1.8h}, [x3], #32
    st1     {v2.8h, v3.8h}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_kem_intt_l6_in
    add     x3, x3, #128
    subs    w11, w11, #1
    b.ne    L_kem_intt_l6_blk

    // Layer len = 128 fused with final Montgomery scale by f = inv_zetas[127] (1441)
    // inv_zetas[126] = mont_reduce(zetas[1] * f), eliminating 128 Mont muls per InvNTT!
    ldr     h12, [x1, #252]
    ldr     h13, [x2, #252]
    ldr     h14, [x1, #254]
    ldr     h15, [x2, #254]
    mov     x3, x0
    add     x4, x0, #256
    mov     w5, #8
L_kem_intt_l7:
    ld1     {v0.8h, v1.8h}, [x3]
    ld1     {v2.8h, v3.8h}, [x4]
    sub     v16.8h, v2.8h, v0.8h
    sub     v18.8h, v3.8h, v1.8h
    add     v0.8h,  v0.8h, v2.8h
    add     v1.8h,  v1.8h, v3.8h
    // Pipelined 4-way fused final scale: (u+v)*f and (v-u)*f_z1
    mul     v24.8h, v0.8h,  v15.h[0]
    mul     v20.8h, v1.8h,  v15.h[0]
    mul     v26.8h, v16.8h, v13.h[0]
    mul     v22.8h, v18.8h, v13.h[0]
    sqdmulh v25.8h, v0.8h,  v14.h[0]
    sqdmulh v21.8h, v1.8h,  v14.h[0]
    sqdmulh v17.8h, v16.8h, v12.h[0]
    sqdmulh v19.8h, v18.8h, v12.h[0]
    sqdmulh v24.8h, v24.8h, v30.8h
    sqdmulh v20.8h, v20.8h, v30.8h
    sqdmulh v26.8h, v26.8h, v30.8h
    sqdmulh v22.8h, v22.8h, v30.8h
    shsub   v0.8h,  v25.8h, v24.8h
    shsub   v1.8h,  v21.8h, v20.8h
    shsub   v2.8h,  v17.8h, v26.8h
    shsub   v3.8h,  v19.8h, v22.8h
    st1     {v0.8h, v1.8h}, [x3], #32
    st1     {v2.8h, v3.8h}, [x4], #32
    subs    w5, w5, #1
    b.ne    L_kem_intt_l7

    ldp     d14, d15, [sp, #48]
    ldp     d12, d13, [sp, #32]
    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #64
    ret

// -----------------------------------------------------------------------------
// void fsus_mlkem_basemul_acc_arm64(
//     int16_t r[256], const int16_t a[256], const int16_t b[256],
//     const int16_t* bm_zetas, const int16_t* bm_zetas_qinv, int accumulate)
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mlkem_basemul_acc_arm64)
SYM(fsus_mlkem_basemul_acc_arm64):
    stp     d8,  d9,  [sp, #-32]!
    stp     d10, d11, [sp, #16]

    mov     w9, #3329
    mov     w10, #-3327
    dup     v30.8h, w9
    dup     v31.8h, w10
    mov     w11, #16

    .p2align 4
L_kem_bm_loop:
    ld1     {v0.8h, v1.8h}, [x1], #32
    ld1     {v2.8h, v3.8h}, [x2], #32
    ld1     {v20.8h}, [x3], #16
    ld1     {v21.8h}, [x4], #16

    uzp1    v4.8h, v0.8h, v1.8h         // a0[0..7]
    uzp2    v5.8h, v0.8h, v1.8h         // a1[0..7]
    uzp1    v6.8h, v2.8h, v3.8h         // b0[0..7]
    uzp2    v7.8h, v2.8h, v3.8h         // b1[0..7]

    mul     v8.8h, v6.8h, v31.8h        // b0_qinv
    mul     v9.8h, v7.8h, v31.8h        // b1_qinv

    FQMUL_VEC v10, v5, v7, v9           // fqmul(a1, b1)
    FQMUL_VEC v10, v10, v20, v21        // * zeta
    FQMUL_VEC v11, v4, v6, v8           // + fqmul(a0, b0)
    add     v10.8h, v10.8h, v11.8h

    FQMUL_VEC v11, v4, v7, v9           // fqmul(a0, b1)
    FQMUL_VEC v22, v5, v6, v8           // + fqmul(a1, b0)
    add     v11.8h, v11.8h, v22.8h

    zip1    v0.8h, v10.8h, v11.8h
    zip2    v1.8h, v10.8h, v11.8h

    cbz     w5, L_kem_bm_store
    ld1     {v2.8h, v3.8h}, [x0]
    add     v0.8h, v0.8h, v2.8h
    add     v1.8h, v1.8h, v3.8h
L_kem_bm_store:
    st1     {v0.8h, v1.8h}, [x0], #32
    subs    w11, w11, #1
    b.ne    L_kem_bm_loop

    ldp     d10, d11, [sp, #16]
    ldp     d8,  d9,  [sp], #32
    ret

// -----------------------------------------------------------------------------
// void fsus_mlkem_polyvec_dot3_arm64(
//     int16_t r[256], const int16_t a[3][256], const int16_t b[3][256],
//     const int16_t* bm_zetas)
//   Fused 3-way lazy 32-bit basemul dot product: only 3 Montgomery reductions per 3-term pair
//   (vs 15 in 3x basemul_acc!), zero intermediate loads/stores, zero callee-saved spills!
//   Output coefficients are strictly in (-q, q).
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mlkem_polyvec_dot3_arm64)
SYM(fsus_mlkem_polyvec_dot3_arm64):
    mov     w9, #3329
    mov     w10, #-3327
    dup     v30.8h, w9                  // q = 3329
    dup     v31.8h, w10                 // qinv = -3327

    add     x4, x1, #512                // a[1]
    add     x5, x1, #1024               // a[2]
    add     x6, x2, #512                // b[1]
    add     x7, x2, #1024               // b[2]
    mov     w11, #16                    // 16 * 8 pairs = 128 pairs (256 coeffs)

    .p2align 4
L_kem_dot3_loop:
    // k = 0
    ld1     {v6.8h,  v7.8h},  [x1], #32
    ld1     {v16.8h, v17.8h}, [x2], #32
    uzp1    v18.8h, v6.8h,  v7.8h       // a0
    uzp2    v19.8h, v6.8h,  v7.8h       // a1
    uzp1    v20.8h, v16.8h, v17.8h      // b0
    uzp2    v21.8h, v16.8h, v17.8h      // b1
    smull   v0.4s,  v18.4h, v20.4h      // a0 * b0 (lo)
    smull2  v1.4s,  v18.8h, v20.8h      // a0 * b0 (hi)
    smull   v2.4s,  v19.4h, v21.4h      // a1 * b1 (lo)
    smull2  v3.4s,  v19.8h, v21.8h      // a1 * b1 (hi)
    smull   v4.4s,  v18.4h, v21.4h      // a0 * b1 (lo)
    smull2  v5.4s,  v18.8h, v21.8h      // a0 * b1 (hi)
    smlal   v4.4s,  v19.4h, v20.4h      // + a1 * b0 (lo)
    smlal2  v5.4s,  v19.8h, v20.8h      // + a1 * b0 (hi)

    // k = 1
    ld1     {v6.8h,  v7.8h},  [x4], #32
    ld1     {v16.8h, v17.8h}, [x6], #32
    uzp1    v18.8h, v6.8h,  v7.8h
    uzp2    v19.8h, v6.8h,  v7.8h
    uzp1    v20.8h, v16.8h, v17.8h
    uzp2    v21.8h, v16.8h, v17.8h
    smlal   v0.4s,  v18.4h, v20.4h
    smlal2  v1.4s,  v18.8h, v20.8h
    smlal   v2.4s,  v19.4h, v21.4h
    smlal2  v3.4s,  v19.8h, v21.8h
    smlal   v4.4s,  v18.4h, v21.4h
    smlal2  v5.4s,  v18.8h, v21.8h
    smlal   v4.4s,  v19.4h, v20.4h
    smlal2  v5.4s,  v19.8h, v20.8h

    // k = 2
    ld1     {v6.8h,  v7.8h},  [x5], #32
    ld1     {v16.8h, v17.8h}, [x7], #32
    uzp1    v18.8h, v6.8h,  v7.8h
    uzp2    v19.8h, v6.8h,  v7.8h
    uzp1    v20.8h, v16.8h, v17.8h
    uzp2    v21.8h, v16.8h, v17.8h
    smlal   v0.4s,  v18.4h, v20.4h
    smlal2  v1.4s,  v18.8h, v20.8h
    smlal   v2.4s,  v19.4h, v21.4h
    smlal2  v3.4s,  v19.8h, v21.8h
    smlal   v4.4s,  v18.4h, v21.4h
    smlal2  v5.4s,  v18.8h, v21.8h
    smlal   v4.4s,  v19.4h, v20.4h
    smlal2  v5.4s,  v19.8h, v20.8h

    // 1. Reduce sum(a1*b1) -> t1, then accumulate t1 * bm_zetas into sum(a0*b0)
    uzp1    v23.8h, v2.8h, v3.8h
    ld1     {v22.8h}, [x3], #16
    mul     v23.8h, v23.8h, v31.8h
    smlsl   v2.4s,  v23.4h, v30.4h
    smlsl2  v3.4s,  v23.8h, v30.8h
    uzp2    v23.8h, v2.8h, v3.8h
    smlal   v0.4s,  v23.4h, v22.4h
    smlal2  v1.4s,  v23.8h, v22.8h

    // 2. Parallel Montgomery reduction of c0 = (v0,v1) and c1 = (v4,v5)
    uzp1    v23.8h, v0.8h, v1.8h
    uzp1    v24.8h, v4.8h, v5.8h
    mul     v23.8h, v23.8h, v31.8h
    mul     v24.8h, v24.8h, v31.8h
    smlsl   v0.4s,  v23.4h, v30.4h
    smlsl2  v1.4s,  v23.8h, v30.8h
    smlsl   v4.4s,  v24.4h, v30.4h
    smlsl2  v5.4s,  v24.8h, v30.8h
    uzp2    v23.8h, v0.8h, v1.8h
    uzp2    v24.8h, v4.8h, v5.8h

    zip1    v0.8h,  v23.8h, v24.8h
    zip2    v1.8h,  v23.8h, v24.8h
    st1     {v0.8h, v1.8h}, [x0], #32

    subs    w11, w11, #1
    b.ne    L_kem_dot3_loop
    ret

#endif // __aarch64__

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
