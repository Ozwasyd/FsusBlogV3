// =============================================================================
// FsusBlogV3 — ARM64 Constant-Time SafeGCD + Zero-Spill NIST P-256 Curve ASM
//   - fsus_safegcd_divsteps62_arm64: 62-step branchless Bernstein-Yang divsteps
//   - fsus_p256_jac_dbl_n_arm64:     zero-spill in-place multi-doubling (a = -3)
//   - fsus_p256_jac_madd_arm64:      zero-spill in-place mixed addition (verify)
//   - fsus_p256_jac_madd_ct_arm64:   zero-spill 100% CT mixed addition (sign/keygen)
//   - Strictly avoids x18 (Apple Darwin platform register).
// =============================================================================

#if defined(__aarch64__)

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .text

// =============================================================================
// 1. Constant-Time 62-Step Bernstein-Yang SafeGCD Inner Loop (100% Leaf, 0 Spills)
// int64_t fsus_safegcd_divsteps62_arm64(
//     int64_t zeta, uint64_t f0, uint64_t g0, int64_t out_uvqr[4])
//   x0 = zeta (-delta), x1 = f0, x2 = g0, x3 = out_uvqr
//   Returns updated zeta in x0; stores {u, v, q, r} to out_uvqr[0..3].
// =============================================================================
    .p2align 4
    .globl SYM(fsus_safegcd_divsteps62_arm64)
SYM(fsus_safegcd_divsteps62_arm64):
    mov     x4, #1                  // u = 1
    mov     x5, #0                  // v = 0
    mov     x6, #0                  // q = 0
    mov     x7, #1                  // r = 1
    mov     w8, #62

    .p2align 4
L_divsteps62_loop:
    sbfx    x12, x2, #0, #1         // c2 = -(g & 1): -1 if g odd, 0 if g even
    tst     x2,  #1                 // ne iff g odd
    ccmp    x0,  #0, #0, ne         // lt iff (g odd && zeta < 0), i.e., swap!
    neg     x9,  x1                 // -f
    neg     x10, x4                 // -u
    neg     x11, x5                 // -v
    csel    x13, x9,  x2, lt        // g1 = swap ? -f : g
    csel    x1,  x2,  x1, lt        // f  = swap ?  g : f
    csel    x14, x10, x6, lt        // q1 = swap ? -u : q
    csel    x4,  x6,  x4, lt        // u  = swap ?  q : u
    csel    x15, x11, x7, lt        // r1 = swap ? -v : r
    csel    x5,  x7,  x5, lt        // v  = swap ?  r : v
    mvn     x16, x0                 // ~zeta = -1 - zeta
    sub     x17, x0,  #1            // zeta - 1
    csel    x0,  x16, x17, lt       // zeta = swap ? (~zeta) : (zeta - 1)
    and     x9,  x1,  x12           // c2 & f
    add     x2,  x13, x9            // g1 + (c2 & f)
    lsr     x2,  x2,  #1            // g = (g1 + (c2 & f)) >> 1
    and     x10, x4,  x12           // c2 & u
    add     x6,  x14, x10           // q = q1 + (c2 & u)
    and     x11, x5,  x12           // c2 & v
    add     x7,  x15, x11           // r = r1 + (c2 & v)
    lsl     x4,  x4,  #1            // u <<= 1
    lsl     x5,  x5,  #1            // v <<= 1
    subs    w8,  w8,  #1
    b.ne    L_divsteps62_loop

    stp     x4, x5, [x3, #0]
    stp     x6, x7, [x3, #16]
    ret

// =============================================================================
// 2. Internal Zero-Spill Register-ABI NIST P-256 Montgomery Field Subroutines
//    Permanent constants held by callers:
//      x27 = kP256P[1] = 0x00000000FFFFFFFF
//      x28 = kP256P[3] = 0xFFFFFFFF00000001
//    Preserved across calls: x21..x29, sp (clobbers x0..x3, x12..x17, x19, x20)
// =============================================================================

.macro P256_LOAD_P_CONSTS
    mov     w27, #0xFFFFFFFF        // x27 = 0x00000000FFFFFFFF
    mov     x28, #-0xFFFFFFFF       // x28 = 0xFFFFFFFF00000001
.endm

// (x4..x7) = (x4..x7) + (x8..x11) mod P
.macro P256_ADD_REGS
    adds    x4,  x4,  x8
    adcs    x5,  x5,  x9
    adcs    x6,  x6,  x10
    adcs    x7,  x7,  x11
    adc     x0,  xzr, xzr
    adds    x1,  x4,  #1
    sbcs    x2,  x5,  x27
    sbcs    x3,  x6,  xzr
    sbcs    x12, x7,  x28
    sbcs    xzr, x0,  xzr
    csel    x4,  x1,  x4,  cs
    csel    x5,  x2,  x5,  cs
    csel    x6,  x3,  x6,  cs
    csel    x7,  x12, x7,  cs
.endm

// (x4..x7) = 2 * (x4..x7) mod P
.macro P256_DBL_REGS
    adds    x4,  x4,  x4
    adcs    x5,  x5,  x5
    adcs    x6,  x6,  x6
    adcs    x7,  x7,  x7
    adc     x0,  xzr, xzr
    adds    x1,  x4,  #1
    sbcs    x2,  x5,  x27
    sbcs    x3,  x6,  xzr
    sbcs    x12, x7,  x28
    sbcs    xzr, x0,  xzr
    csel    x4,  x1,  x4,  cs
    csel    x5,  x2,  x5,  cs
    csel    x6,  x3,  x6,  cs
    csel    x7,  x12, x7,  cs
.endm

// (x4..x7) = (x4..x7) - (x8..x11) mod P
.macro P256_SUB_REGS
    subs    x4,  x4,  x8
    sbcs    x5,  x5,  x9
    sbcs    x6,  x6,  x10
    sbcs    x7,  x7,  x11
    sbc     x0,  xzr, xzr
    and     x1,  x27, x0
    and     x2,  x28, x0
    adds    x4,  x4,  x0
    adcs    x5,  x5,  x1
    adcs    x6,  x6,  xzr
    adc     x7,  x7,  x2
.endm

// (x4..x7) = - (x4..x7) mod P (branchless, returns 0 if input == 0)
.macro P256_NEG_REGS
    subs    x4,  xzr, x4
    sbcs    x5,  xzr, x5
    sbcs    x6,  xzr, x6
    sbcs    x7,  xzr, x7
    sbc     x0,  xzr, xzr
    and     x1,  x27, x0
    and     x2,  x28, x0
    adds    x4,  x4,  x0
    adcs    x5,  x5,  x1
    adcs    x6,  x6,  xzr
    adc     x7,  x7,  x2
.endm

// Internal: (x4..x7) = mont_mul(x4..x7, x8..x11) mod P
    .p2align 4
L_p256_mul_regs:
    // Row 0: a0 * b[0..3] -> t0..t4 (x12..x16)
    mul     x12, x4,  x8
    umulh   x2,  x4,  x8
    mul     x0,  x4,  x9
    umulh   x1,  x4,  x9
    adds    x13, x0,  x2
    mul     x0,  x4,  x10
    umulh   x2,  x4,  x10
    adcs    x14, x0,  x1
    mul     x0,  x4,  x11
    umulh   x1,  x4,  x11
    adcs    x15, x0,  x2
    adc     x16, x1,  xzr

    // Row 1: + a1 * b[0..3] -> t1..t5 (x13..x17)
    mul     x0,  x5,  x8
    mul     x1,  x5,  x9
    mul     x2,  x5,  x10
    mul     x3,  x5,  x11
    adds    x13, x13, x0
    adcs    x14, x14, x1
    adcs    x15, x15, x2
    adcs    x16, x16, x3
    adc     x17, xzr, xzr
    umulh   x0,  x5,  x8
    umulh   x1,  x5,  x9
    umulh   x2,  x5,  x10
    umulh   x3,  x5,  x11
    adds    x14, x14, x0
    adcs    x15, x15, x1
    adcs    x16, x16, x2
    adc     x17, x17, x3

    // Row 2: + a2 * b[0..3] -> t2..t6 (x14..x17, x19)
    mul     x0,  x6,  x8
    mul     x1,  x6,  x9
    mul     x2,  x6,  x10
    mul     x3,  x6,  x11
    adds    x14, x14, x0
    adcs    x15, x15, x1
    adcs    x16, x16, x2
    adcs    x17, x17, x3
    adc     x19, xzr, xzr
    umulh   x0,  x6,  x8
    umulh   x1,  x6,  x9
    umulh   x2,  x6,  x10
    umulh   x3,  x6,  x11
    adds    x15, x15, x0
    adcs    x16, x16, x1
    adcs    x17, x17, x2
    adc     x19, x19, x3

    // Row 3: + a3 * b[0..3] -> t3..t7 (x15..x17, x19, x20)
    mul     x0,  x7,  x8
    mul     x1,  x7,  x9
    mul     x2,  x7,  x10
    mul     x3,  x7,  x11
    adds    x15, x15, x0
    adcs    x16, x16, x1
    adcs    x17, x17, x2
    adcs    x19, x19, x3
    adc     x20, xzr, xzr
    umulh   x0,  x7,  x8
    umulh   x1,  x7,  x9
    umulh   x2,  x7,  x10
    umulh   x3,  x7,  x11
    adds    x16, x16, x0
    adcs    x17, x17, x1
    adcs    x19, x19, x2
    adc     x20, x20, x3

    // Fall through into shared P-256 shift-only Montgomery reduction!
L_p256_mont_red_regs:
    // Inputs: t0..t3 in x12..x15, t4..t7 in x16, x17, x19, x20; x27 = p1, x28 = p3.
    // Round 0 (x12)
    lsl     x0,  x12, #32
    lsr     x1,  x12, #32
    subs    x2,  x12, x0
    sbc     x3,  x12, x1
    adds    x13, x13, x0
    adcs    x14, x14, x1
    adcs    x15, x15, x2
    adc     x12, x3,  xzr
    // Round 1 (x13)
    lsl     x0,  x13, #32
    lsr     x1,  x13, #32
    subs    x2,  x13, x0
    sbc     x3,  x13, x1
    adds    x14, x14, x0
    adcs    x15, x15, x1
    adcs    x12, x12, x2
    adc     x13, x3,  xzr
    // Round 2 (x14)
    lsl     x0,  x14, #32
    lsr     x1,  x14, #32
    subs    x2,  x14, x0
    sbc     x3,  x14, x1
    adds    x15, x15, x0
    adcs    x12, x12, x1
    adcs    x13, x13, x2
    adc     x14, x3,  xzr
    // Round 3 (x15)
    lsl     x0,  x15, #32
    lsr     x1,  x15, #32
    subs    x2,  x15, x0
    sbc     x3,  x15, x1
    adds    x12, x12, x0
    adcs    x13, x13, x1
    adcs    x14, x14, x2
    adc     x15, x3,  xzr

    // Add upper 256 bits (x16, x17, x19, x20) + branchless conditional sub P -> (x4..x7)
    adds    x4,  x12, x16
    adcs    x5,  x13, x17
    adcs    x6,  x14, x19
    adcs    x7,  x15, x20
    adc     x0,  xzr, xzr
    adds    x1,  x4,  #1
    sbcs    x2,  x5,  x27
    sbcs    x3,  x6,  xzr
    sbcs    x12, x7,  x28
    sbcs    xzr, x0,  xzr
    csel    x4,  x1,  x4,  cs
    csel    x5,  x2,  x5,  cs
    csel    x6,  x3,  x6,  cs
    csel    x7,  x12, x7,  cs
    ret

// Internal: (x4..x7) = mont_sqr(x4..x7) mod P (10-mul symmetric squaring; preserves x8..x11 too!)
    .p2align 4
L_p256_sqr_regs:
    mul     x13, x4,  x5            // lo(a0*a1) -> t1
    umulh   x2,  x4,  x5
    mul     x0,  x4,  x6
    umulh   x1,  x4,  x6
    adds    x14, x0,  x2            // t2
    mul     x0,  x4,  x7
    umulh   x2,  x4,  x7
    adcs    x15, x0,  x1            // t3
    adc     x16, x2,  xzr           // t4

    mul     x0,  x5,  x6
    mul     x1,  x5,  x7
    adds    x15, x15, x0
    adcs    x16, x16, x1
    adc     x17, xzr, xzr           // t5
    umulh   x0,  x5,  x6
    umulh   x1,  x5,  x7
    adds    x16, x16, x0
    adc     x17, x17, x1

    mul     x0,  x6,  x7
    umulh   x1,  x6,  x7
    adds    x17, x17, x0
    adc     x19, x1,  xzr           // t6

    adds    x13, x13, x13
    adcs    x14, x14, x14
    adcs    x15, x15, x15
    adcs    x16, x16, x16
    adcs    x17, x17, x17
    adcs    x19, x19, x19
    adc     x20, xzr, xzr           // t7

    mul     x12, x4,  x4            // t0
    umulh   x0,  x4,  x4
    mul     x1,  x5,  x5
    umulh   x2,  x5,  x5
    adds    x13, x13, x0
    adcs    x14, x14, x1
    mul     x0,  x6,  x6
    umulh   x1,  x6,  x6
    adcs    x15, x15, x2
    adcs    x16, x16, x0
    mul     x2,  x7,  x7
    umulh   x3,  x7,  x7
    adcs    x17, x17, x1
    adcs    x19, x19, x2
    adc     x20, x20, x3

    b       L_p256_mont_red_regs

// =============================================================================
// 3. void fsus_p256_jac_dbl_n_arm64(uint64_t R[12], uint64_t count)
//    In-place Jacobian point multi-doubling for a = -3 (3M + 5S per doubling).
//    Zero register-pressure spills; R[0..3]=X, R[4..7]=Y, R[8..11]=Z.
// =============================================================================
    .equ DBL_DELTA, 0               // 32 B
    .equ DBL_GAMMA, 32              // 32 B
    .equ DBL_BETA4, 64              // 32 B
    .equ DBL_ALPHA, 96              // 32 B
    .equ DBL_SAVE,  128             // 80 B (x19..x28, x30) -> total 224 B

    .p2align 4
    .globl SYM(fsus_p256_jac_dbl_n_arm64)
SYM(fsus_p256_jac_dbl_n_arm64):
    cbz     x1,  L_p256_dbl_early_ret
    // Fast skip if Z == 0 (point at infinity)
    ldp     x4,  x5,  [x0, #64]
    ldp     x6,  x7,  [x0, #80]
    orr     x2,  x4,  x5
    orr     x3,  x6,  x7
    orr     x2,  x2,  x3
    cbz     x2,  L_p256_dbl_early_ret

    sub     sp,  sp,  #224
    stp     x19, x20, [sp, #128]
    stp     x21, x22, [sp, #144]
    stp     x23, x24, [sp, #160]
    stp     x25, x26, [sp, #176]
    stp     x27, x28, [sp, #192]
    str     x30,      [sp, #208]

    mov     x23, x0                 // x23 = R
    mov     x24, x1                 // x24 = count
    P256_LOAD_P_CONSTS

    .p2align 4
L_p256_dbl_loop:
    // 1. delta = Z^2 (Z already in x4..x7 on first iter; reload on subsequent? No, Z3 ends in x4..x7? Let's load Z cleanly or keep!)
    ldp     x4,  x5,  [x23, #64]
    ldp     x6,  x7,  [x23, #80]
    bl      L_p256_sqr_regs
    stp     x4,  x5,  [sp, #DBL_DELTA]
    stp     x6,  x7,  [sp, #DBL_DELTA + 16]

    // 2. gamma = Y^2
    ldp     x4,  x5,  [x23, #32]
    ldp     x6,  x7,  [x23, #48]
    bl      L_p256_sqr_regs
    stp     x4,  x5,  [sp, #DBL_GAMMA]
    stp     x6,  x7,  [sp, #DBL_GAMMA + 16]

    // 3. beta = X * gamma (gamma still in x4..x7!) -> beta4 = 4*beta
    ldp     x8,  x9,  [x23, #0]
    ldp     x10, x11, [x23, #16]
    bl      L_p256_mul_regs
    P256_DBL_REGS                   // 2*beta
    P256_DBL_REGS                   // 4*beta
    stp     x4,  x5,  [sp, #DBL_BETA4]
    stp     x6,  x7,  [sp, #DBL_BETA4 + 16]

    // 4. alpha = 3 * (X - delta) * (X + delta)
    ldp     x4,  x5,  [x23, #0]
    ldp     x6,  x7,  [x23, #16]
    ldp     x8,  x9,  [sp, #DBL_DELTA]
    ldp     x10, x11, [sp, #DBL_DELTA + 16]
    P256_SUB_REGS                   // X - delta in x4..x7
    stp     x4,  x5,  [sp, #DBL_ALPHA]
    stp     x6,  x7,  [sp, #DBL_ALPHA + 16]
    ldp     x4,  x5,  [x23, #0]
    ldp     x6,  x7,  [x23, #16]
    ldp     x8,  x9,  [sp, #DBL_DELTA]
    ldp     x10, x11, [sp, #DBL_DELTA + 16]
    P256_ADD_REGS                   // X + delta in x4..x7
    ldp     x8,  x9,  [sp, #DBL_ALPHA]
    ldp     x10, x11, [sp, #DBL_ALPHA + 16]
    bl      L_p256_mul_regs         // (X - delta)*(X + delta) in x4..x7
    mov     x8,  x4
    mov     x9,  x5
    mov     x10, x6
    mov     x11, x7
    P256_DBL_REGS                   // 2*t
    P256_ADD_REGS                   // 3*t = alpha
    stp     x4,  x5,  [sp, #DBL_ALPHA]
    stp     x6,  x7,  [sp, #DBL_ALPHA + 16]

    // 5. Z3 = (Y + Z)^2 - gamma - delta (compute before overwriting Y, Z!)
    ldp     x4,  x5,  [x23, #32]
    ldp     x6,  x7,  [x23, #48]
    ldp     x8,  x9,  [x23, #64]
    ldp     x10, x11, [x23, #80]
    P256_ADD_REGS                   // Y + Z
    bl      L_p256_sqr_regs         // (Y + Z)^2
    ldp     x8,  x9,  [sp, #DBL_GAMMA]
    ldp     x10, x11, [sp, #DBL_GAMMA + 16]
    P256_SUB_REGS                   // - gamma
    ldp     x8,  x9,  [sp, #DBL_DELTA]
    ldp     x10, x11, [sp, #DBL_DELTA + 16]
    P256_SUB_REGS                   // - delta = Z3
    stp     x4,  x5,  [x23, #64]
    stp     x6,  x7,  [x23, #80]

    // 6. X3 = alpha^2 - 8*beta (beta8 = 2*beta4)
    ldp     x4,  x5,  [sp, #DBL_BETA4]
    ldp     x6,  x7,  [sp, #DBL_BETA4 + 16]
    P256_DBL_REGS                   // beta8
    stp     x4,  x5,  [sp, #DBL_DELTA]        // reuse DBL_DELTA slot for beta8
    stp     x6,  x7,  [sp, #DBL_DELTA + 16]
    ldp     x4,  x5,  [sp, #DBL_ALPHA]
    ldp     x6,  x7,  [sp, #DBL_ALPHA + 16]
    bl      L_p256_sqr_regs         // alpha^2
    ldp     x8,  x9,  [sp, #DBL_DELTA]
    ldp     x10, x11, [sp, #DBL_DELTA + 16]
    P256_SUB_REGS                   // X3 in x4..x7
    stp     x4,  x5,  [x23, #0]
    stp     x6,  x7,  [x23, #16]

    // 7. Y3 = alpha * (beta4 - X3) - 8 * gamma^2 (X3 still in x4..x7!)
    mov     x8,  x4
    mov     x9,  x5
    mov     x10, x6
    mov     x11, x7
    ldp     x4,  x5,  [sp, #DBL_BETA4]
    ldp     x6,  x7,  [sp, #DBL_BETA4 + 16]
    P256_SUB_REGS                   // beta4 - X3
    ldp     x8,  x9,  [sp, #DBL_ALPHA]
    ldp     x10, x11, [sp, #DBL_ALPHA + 16]
    bl      L_p256_mul_regs         // alpha * (beta4 - X3)
    stp     x4,  x5,  [sp, #DBL_ALPHA]
    stp     x6,  x7,  [sp, #DBL_ALPHA + 16]

    ldp     x4,  x5,  [sp, #DBL_GAMMA]
    ldp     x6,  x7,  [sp, #DBL_GAMMA + 16]
    bl      L_p256_sqr_regs         // gamma^2
    P256_DBL_REGS                   // 2*gamma^2
    P256_DBL_REGS                   // 4*gamma^2
    P256_DBL_REGS                   // 8*gamma^2
    mov     x8,  x4
    mov     x9,  x5
    mov     x10, x6
    mov     x11, x7
    ldp     x4,  x5,  [sp, #DBL_ALPHA]
    ldp     x6,  x7,  [sp, #DBL_ALPHA + 16]
    P256_SUB_REGS                   // Y3
    stp     x4,  x5,  [x23, #32]
    stp     x6,  x7,  [x23, #48]

    subs    x24, x24, #1
    b.ne    L_p256_dbl_loop

    ldr     x30,      [sp, #208]
    ldp     x27, x28, [sp, #192]
    ldp     x25, x26, [sp, #176]
    ldp     x23, x24, [sp, #160]
    ldp     x21, x22, [sp, #144]
    ldp     x19, x20, [sp, #128]
    add     sp,  sp,  #224
L_p256_dbl_early_ret:
    ret

// =============================================================================
// 4. void fsus_p256_jac_madd_arm64(uint64_t R[12], const uint64_t Q[8], int neg_y)
//    Public-input in-place mixed addition R += (neg_y ? -Q : Q) (7M + 4S).
//    Handles R == O, R == Q (doubling), and R == -Q (infinity).
// =============================================================================
    .equ MADD_Z1Z1, 0               // 32 B
    .equ MADD_H,    32              // 32 B
    .equ MADD_R,    64              // 32 B
    .equ MADD_HH,   96              // 32 B
    .equ MADD_J,    128             // 32 B
    .equ MADD_V,    160             // 32 B
    .equ MADD_QY,   192             // 32 B
    .equ MADD_SAVE, 224             // 96 B (x19..x28, x30) -> total 320 B

    .p2align 4
    .globl SYM(fsus_p256_jac_madd_arm64)
SYM(fsus_p256_jac_madd_arm64):
    sub     sp,  sp,  #320
    stp     x19, x20, [sp, #224]
    stp     x21, x22, [sp, #240]
    stp     x23, x24, [sp, #256]
    stp     x25, x26, [sp, #272]
    stp     x27, x28, [sp, #288]
    str     x30,      [sp, #304]

    mov     x23, x0                 // R
    mov     x24, x1                 // Q
    P256_LOAD_P_CONSTS

    // Load Q.y and conditionally negate if neg_y != 0
    ldp     x4,  x5,  [x24, #32]
    ldp     x6,  x7,  [x24, #48]
    cbz     w2,  L_madd_qy_ready
    P256_NEG_REGS
L_madd_qy_ready:
    stp     x4,  x5,  [sp, #MADD_QY]
    stp     x6,  x7,  [sp, #MADD_QY + 16]

    // Check if R.Z == 0 (R == infinity -> R = {Q.x, qy, OneMont})
    ldp     x4,  x5,  [x23, #64]
    ldp     x6,  x7,  [x23, #80]
    orr     x0,  x4,  x5
    orr     x1,  x6,  x7
    orr     x0,  x0,  x1
    cbnz    x0,  L_madd_not_inf

    ldp     x8,  x9,  [x24, #0]
    ldp     x10, x11, [x24, #16]
    stp     x8,  x9,  [x23, #0]
    stp     x10, x11, [x23, #16]
    ldp     x8,  x9,  [sp, #MADD_QY]
    ldp     x10, x11, [sp, #MADD_QY + 16]
    stp     x8,  x9,  [x23, #32]
    stp     x10, x11, [x23, #48]
    // kP256OneMont = {1, 0xFFFFFFFF00000000, 0xFFFFFFFFFFFFFFFF, 0x00000000FFFFFFFE}
    mov     x8,  #1
    lsl     x9,  x27, #32           // 0xFFFFFFFF00000000
    mov     x10, #-1                // 0xFFFFFFFFFFFFFFFF
    sub     x11, x27, #1            // 0x00000000FFFFFFFE
    stp     x8,  x9,  [x23, #64]
    stp     x10, x11, [x23, #80]
    b       L_madd_ret

L_madd_not_inf:
    // 1. z1z1 = Z^2 (Z already in x4..x7!)
    bl      L_p256_sqr_regs
    stp     x4,  x5,  [sp, #MADD_Z1Z1]
    stp     x6,  x7,  [sp, #MADD_Z1Z1 + 16]

    // 2. u2 = Q.x * z1z1; h = u2 - R.X
    ldp     x8,  x9,  [x24, #0]
    ldp     x10, x11, [x24, #16]
    bl      L_p256_mul_regs
    ldp     x8,  x9,  [x23, #0]
    ldp     x10, x11, [x23, #16]
    P256_SUB_REGS                   // h in x4..x7
    stp     x4,  x5,  [sp, #MADD_H]
    stp     x6,  x7,  [sp, #MADD_H + 16]
    orr     x25, x4,  x5
    orr     x0,  x6,  x7
    orr     x25, x25, x0            // x25 == 0 iff h == 0

    // 3. s2 = qy * (R.Z * z1z1); diff_y = s2 - R.Y; r = 2 * diff_y
    ldp     x4,  x5,  [x23, #64]
    ldp     x6,  x7,  [x23, #80]
    ldp     x8,  x9,  [sp, #MADD_Z1Z1]
    ldp     x10, x11, [sp, #MADD_Z1Z1 + 16]
    bl      L_p256_mul_regs         // R.Z * z1z1
    ldp     x8,  x9,  [sp, #MADD_QY]
    ldp     x10, x11, [sp, #MADD_QY + 16]
    bl      L_p256_mul_regs         // s2
    ldp     x8,  x9,  [x23, #32]
    ldp     x10, x11, [x23, #48]
    P256_SUB_REGS                   // diff_y
    orr     x26, x4,  x5
    orr     x0,  x6,  x7
    orr     x26, x26, x0            // x26 == 0 iff diff_y == 0

    cbz     x25, L_madd_h_zero

    P256_DBL_REGS                   // r = 2 * diff_y
    stp     x4,  x5,  [sp, #MADD_R]
    stp     x6,  x7,  [sp, #MADD_R + 16]

    // 4. hh = h^2; i = 4 * hh; j = h * i; v = R.X * i
    ldp     x4,  x5,  [sp, #MADD_H]
    ldp     x6,  x7,  [sp, #MADD_H + 16]
    bl      L_p256_sqr_regs         // hh
    stp     x4,  x5,  [sp, #MADD_HH]
    stp     x6,  x7,  [sp, #MADD_HH + 16]
    P256_DBL_REGS                   // 2*hh
    P256_DBL_REGS                   // i = 4*hh
    stp     x4,  x5,  [sp, #MADD_QY]          // reuse QY slot for i
    stp     x6,  x7,  [sp, #MADD_QY + 16]
    ldp     x8,  x9,  [sp, #MADD_H]
    ldp     x10, x11, [sp, #MADD_H + 16]
    bl      L_p256_mul_regs         // j = h * i
    stp     x4,  x5,  [sp, #MADD_J]
    stp     x6,  x7,  [sp, #MADD_J + 16]

    ldp     x4,  x5,  [x23, #0]
    ldp     x6,  x7,  [x23, #16]
    ldp     x8,  x9,  [sp, #MADD_QY]
    ldp     x10, x11, [sp, #MADD_QY + 16]
    bl      L_p256_mul_regs         // v = R.X * i
    stp     x4,  x5,  [sp, #MADD_V]
    stp     x6,  x7,  [sp, #MADD_V + 16]

    // 5. Z3 = (R.Z + h)^2 - z1z1 - hh
    ldp     x4,  x5,  [x23, #64]
    ldp     x6,  x7,  [x23, #80]
    ldp     x8,  x9,  [sp, #MADD_H]
    ldp     x10, x11, [sp, #MADD_H + 16]
    P256_ADD_REGS
    bl      L_p256_sqr_regs
    ldp     x8,  x9,  [sp, #MADD_Z1Z1]
    ldp     x10, x11, [sp, #MADD_Z1Z1 + 16]
    P256_SUB_REGS
    ldp     x8,  x9,  [sp, #MADD_HH]
    ldp     x10, x11, [sp, #MADD_HH + 16]
    P256_SUB_REGS
    stp     x4,  x5,  [x23, #64]
    stp     x6,  x7,  [x23, #80]

    // 6. X3 = r^2 - j - 2*v
    ldp     x4,  x5,  [sp, #MADD_V]
    ldp     x6,  x7,  [sp, #MADD_V + 16]
    P256_DBL_REGS                   // 2*v
    stp     x4,  x5,  [sp, #MADD_QY]          // reuse QY slot for 2*v
    stp     x6,  x7,  [sp, #MADD_QY + 16]
    ldp     x4,  x5,  [sp, #MADD_R]
    ldp     x6,  x7,  [sp, #MADD_R + 16]
    bl      L_p256_sqr_regs         // r^2
    ldp     x8,  x9,  [sp, #MADD_J]
    ldp     x10, x11, [sp, #MADD_J + 16]
    P256_SUB_REGS                   // r^2 - j
    ldp     x8,  x9,  [sp, #MADD_QY]
    ldp     x10, x11, [sp, #MADD_QY + 16]
    P256_SUB_REGS                   // X3
    stp     x4,  x5,  [x23, #0]
    stp     x6,  x7,  [x23, #16]

    // 7. Y3 = r * (v - X3) - 2 * R.Y * j (X3 still in x4..x7!)
    mov     x8,  x4
    mov     x9,  x5
    mov     x10, x6
    mov     x11, x7
    ldp     x4,  x5,  [sp, #MADD_V]
    ldp     x6,  x7,  [sp, #MADD_V + 16]
    P256_SUB_REGS                   // v - X3
    ldp     x8,  x9,  [sp, #MADD_R]
    ldp     x10, x11, [sp, #MADD_R + 16]
    bl      L_p256_mul_regs         // r * (v - X3)
    stp     x4,  x5,  [sp, #MADD_R]
    stp     x6,  x7,  [sp, #MADD_R + 16]

    ldp     x4,  x5,  [x23, #32]
    ldp     x6,  x7,  [x23, #48]
    ldp     x8,  x9,  [sp, #MADD_J]
    ldp     x10, x11, [sp, #MADD_J + 16]
    bl      L_p256_mul_regs         // R.Y * j
    P256_DBL_REGS                   // 2 * R.Y * j
    mov     x8,  x4
    mov     x9,  x5
    mov     x10, x6
    mov     x11, x7
    ldp     x4,  x5,  [sp, #MADD_R]
    ldp     x6,  x7,  [sp, #MADD_R + 16]
    P256_SUB_REGS                   // Y3
    stp     x4,  x5,  [x23, #32]
    stp     x6,  x7,  [x23, #48]
    b       L_madd_ret

L_madd_h_zero:
    cbnz    x26, L_madd_set_inf
    // R == Q -> double R once!
    mov     x0,  x23
    mov     x1,  #1
    bl      SYM(fsus_p256_jac_dbl_n_arm64)
    b       L_madd_ret

L_madd_set_inf:
    stp     xzr, xzr, [x23, #64]
    stp     xzr, xzr, [x23, #80]

L_madd_ret:
    ldr     x30,      [sp, #304]
    ldp     x27, x28, [sp, #288]
    ldp     x25, x26, [sp, #272]
    ldp     x23, x24, [sp, #256]
    ldp     x21, x22, [sp, #240]
    ldp     x19, x20, [sp, #224]
    add     sp,  sp,  #320
    ret

// =============================================================================
// 5. void fsus_p256_jac_madd_ct_arm64(uint64_t R[12], const uint64_t Q[8], uint64_t nz)
//    100% Constant-Time in-place mixed addition (incomplete: requires R != +/-Q unless R == O).
//    Zero secret-dependent branches! When nz == 0, R is unchanged (branchless csel).
//    When R.Z == 0 and nz == 1, R becomes {Q.x, Q.y, OneMont} (branchless csel).
// =============================================================================
    .equ CT_Z1Z1, 0
    .equ CT_H,    32
    .equ CT_R,    64
    .equ CT_HH,   96
    .equ CT_J,    128
    .equ CT_V,    160
    .equ CT_TMP,  192
    .equ CT_X3,   224
    .equ CT_Y3,   256
    .equ CT_Z3,   288
    .equ CT_SAVE, 320               // 96 B -> total 416 B

    .p2align 4
    .globl SYM(fsus_p256_jac_madd_ct_arm64)
SYM(fsus_p256_jac_madd_ct_arm64):
    sub     sp,  sp,  #416
    stp     x19, x20, [sp, #320]
    stp     x21, x22, [sp, #336]
    stp     x23, x24, [sp, #352]
    stp     x25, x26, [sp, #368]
    stp     x27, x28, [sp, #384]
    str     x30,      [sp, #400]

    mov     x23, x0                 // R
    mov     x24, x1                 // Q
    mov     x25, x2                 // nz (0 or 1)
    P256_LOAD_P_CONSTS

    // Compute p_inf_nz = (R.Z == 0) in x26 (1 if R.Z == 0 else 0)
    ldp     x4,  x5,  [x23, #64]
    ldp     x6,  x7,  [x23, #80]
    orr     x0,  x4,  x5
    orr     x1,  x6,  x7
    orr     x0,  x0,  x1
    cmp     x0,  #0
    cset    x26, eq                 // x26 = 1 iff R.Z == 0

    // 1. z1z1 = Z^2
    bl      L_p256_sqr_regs
    stp     x4,  x5,  [sp, #CT_Z1Z1]
    stp     x6,  x7,  [sp, #CT_Z1Z1 + 16]

    // 2. u2 = Q.x * z1z1; h = u2 - R.X
    ldp     x8,  x9,  [x24, #0]
    ldp     x10, x11, [x24, #16]
    bl      L_p256_mul_regs
    ldp     x8,  x9,  [x23, #0]
    ldp     x10, x11, [x23, #16]
    P256_SUB_REGS
    stp     x4,  x5,  [sp, #CT_H]
    stp     x6,  x7,  [sp, #CT_H + 16]

    // 3. s2 = Q.y * (R.Z * z1z1); r = 2 * (s2 - R.Y)
    ldp     x4,  x5,  [x23, #64]
    ldp     x6,  x7,  [x23, #80]
    ldp     x8,  x9,  [sp, #CT_Z1Z1]
    ldp     x10, x11, [sp, #CT_Z1Z1 + 16]
    bl      L_p256_mul_regs
    ldp     x8,  x9,  [x24, #32]
    ldp     x10, x11, [x24, #48]
    bl      L_p256_mul_regs
    ldp     x8,  x9,  [x23, #32]
    ldp     x10, x11, [x23, #48]
    P256_SUB_REGS
    P256_DBL_REGS
    stp     x4,  x5,  [sp, #CT_R]
    stp     x6,  x7,  [sp, #CT_R + 16]

    // 4. hh = h^2; i = 4*hh; j = h*i; v = R.X * i
    ldp     x4,  x5,  [sp, #CT_H]
    ldp     x6,  x7,  [sp, #CT_H + 16]
    bl      L_p256_sqr_regs
    stp     x4,  x5,  [sp, #CT_HH]
    stp     x6,  x7,  [sp, #CT_HH + 16]
    P256_DBL_REGS
    P256_DBL_REGS
    stp     x4,  x5,  [sp, #CT_TMP]
    stp     x6,  x7,  [sp, #CT_TMP + 16]
    ldp     x8,  x9,  [sp, #CT_H]
    ldp     x10, x11, [sp, #CT_H + 16]
    bl      L_p256_mul_regs
    stp     x4,  x5,  [sp, #CT_J]
    stp     x6,  x7,  [sp, #CT_J + 16]

    ldp     x4,  x5,  [x23, #0]
    ldp     x6,  x7,  [x23, #16]
    ldp     x8,  x9,  [sp, #CT_TMP]
    ldp     x10, x11, [sp, #CT_TMP + 16]
    bl      L_p256_mul_regs
    stp     x4,  x5,  [sp, #CT_V]
    stp     x6,  x7,  [sp, #CT_V + 16]

    // 5. Z3 = (R.Z + h)^2 - z1z1 - hh
    ldp     x4,  x5,  [x23, #64]
    ldp     x6,  x7,  [x23, #80]
    ldp     x8,  x9,  [sp, #CT_H]
    ldp     x10, x11, [sp, #CT_H + 16]
    P256_ADD_REGS
    bl      L_p256_sqr_regs
    ldp     x8,  x9,  [sp, #CT_Z1Z1]
    ldp     x10, x11, [sp, #CT_Z1Z1 + 16]
    P256_SUB_REGS
    ldp     x8,  x9,  [sp, #CT_HH]
    ldp     x10, x11, [sp, #CT_HH + 16]
    P256_SUB_REGS
    stp     x4,  x5,  [sp, #CT_Z3]
    stp     x6,  x7,  [sp, #CT_Z3 + 16]

    // 6. X3 = r^2 - j - 2*v
    ldp     x4,  x5,  [sp, #CT_V]
    ldp     x6,  x7,  [sp, #CT_V + 16]
    P256_DBL_REGS
    stp     x4,  x5,  [sp, #CT_TMP]
    stp     x6,  x7,  [sp, #CT_TMP + 16]
    ldp     x4,  x5,  [sp, #CT_R]
    ldp     x6,  x7,  [sp, #CT_R + 16]
    bl      L_p256_sqr_regs
    ldp     x8,  x9,  [sp, #CT_J]
    ldp     x10, x11, [sp, #CT_J + 16]
    P256_SUB_REGS
    ldp     x8,  x9,  [sp, #CT_TMP]
    ldp     x10, x11, [sp, #CT_TMP + 16]
    P256_SUB_REGS
    stp     x4,  x5,  [sp, #CT_X3]
    stp     x6,  x7,  [sp, #CT_X3 + 16]

    // 7. Y3 = r * (v - X3) - 2 * R.Y * j
    mov     x8,  x4
    mov     x9,  x5
    mov     x10, x6
    mov     x11, x7
    ldp     x4,  x5,  [sp, #CT_V]
    ldp     x6,  x7,  [sp, #CT_V + 16]
    P256_SUB_REGS
    ldp     x8,  x9,  [sp, #CT_R]
    ldp     x10, x11, [sp, #CT_R + 16]
    bl      L_p256_mul_regs
    stp     x4,  x5,  [sp, #CT_R]
    stp     x6,  x7,  [sp, #CT_R + 16]

    ldp     x4,  x5,  [x23, #32]
    ldp     x6,  x7,  [x23, #48]
    ldp     x8,  x9,  [sp, #CT_J]
    ldp     x10, x11, [sp, #CT_J + 16]
    bl      L_p256_mul_regs
    P256_DBL_REGS
    mov     x8,  x4
    mov     x9,  x5
    mov     x10, x6
    mov     x11, x7
    ldp     x4,  x5,  [sp, #CT_R]
    ldp     x6,  x7,  [sp, #CT_R + 16]
    P256_SUB_REGS                   // Y3 in x4..x7

    // Branchless select: first (p_inf ? Q : added), then (nz ? res : R)
    // Y3 is in x4..x7
    ldp     x8,  x9,  [x24, #32]    // Q.y
    ldp     x10, x11, [x24, #48]
    cmp     x26, #0                 // ne iff p_inf
    csel    x4,  x8,  x4,  ne
    csel    x5,  x9,  x5,  ne
    csel    x6,  x10, x6,  ne
    csel    x7,  x11, x7,  ne
    ldp     x8,  x9,  [x23, #32]    // old R.Y
    ldp     x10, x11, [x23, #48]
    cmp     x25, #0                 // ne iff nz
    csel    x4,  x4,  x8,  ne
    csel    x5,  x5,  x9,  ne
    csel    x6,  x6,  x10, ne
    csel    x7,  x7,  x11, ne
    stp     x4,  x5,  [x23, #32]
    stp     x6,  x7,  [x23, #48]

    // X3
    ldp     x4,  x5,  [sp, #CT_X3]
    ldp     x6,  x7,  [sp, #CT_X3 + 16]
    ldp     x8,  x9,  [x24, #0]     // Q.x
    ldp     x10, x11, [x24, #16]
    cmp     x26, #0
    csel    x4,  x8,  x4,  ne
    csel    x5,  x9,  x5,  ne
    csel    x6,  x10, x6,  ne
    csel    x7,  x11, x7,  ne
    ldp     x8,  x9,  [x23, #0]     // old R.X
    ldp     x10, x11, [x23, #16]
    cmp     x25, #0
    csel    x4,  x4,  x8,  ne
    csel    x5,  x5,  x9,  ne
    csel    x6,  x6,  x10, ne
    csel    x7,  x7,  x11, ne
    stp     x4,  x5,  [x23, #0]
    stp     x6,  x7,  [x23, #16]

    // Z3 (OneMont = {1, x27<<32, -1, x27-1})
    ldp     x4,  x5,  [sp, #CT_Z3]
    ldp     x6,  x7,  [sp, #CT_Z3 + 16]
    mov     x8,  #1
    lsl     x9,  x27, #32
    mov     x10, #-1
    sub     x11, x27, #1
    cmp     x26, #0
    csel    x4,  x8,  x4,  ne
    csel    x5,  x9,  x5,  ne
    csel    x6,  x10, x6,  ne
    csel    x7,  x11, x7,  ne
    ldp     x8,  x9,  [x23, #64]    // old R.Z
    ldp     x10, x11, [x23, #80]
    cmp     x25, #0
    csel    x4,  x4,  x8,  ne
    csel    x5,  x5,  x9,  ne
    csel    x6,  x6,  x10, ne
    csel    x7,  x7,  x11, ne
    stp     x4,  x5,  [x23, #64]
    stp     x6,  x7,  [x23, #80]

    ldr     x30,      [sp, #400]
    ldp     x27, x28, [sp, #384]
    ldp     x25, x26, [sp, #368]
    ldp     x23, x24, [sp, #352]
    ldp     x21, x22, [sp, #336]
    ldp     x19, x20, [sp, #320]
    add     sp,  sp,  #416
    ret

#endif // __aarch64__

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
