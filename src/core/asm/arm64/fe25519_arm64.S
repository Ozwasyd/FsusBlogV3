// =============================================================================
// FsusBlogV3 — ARM64 Radix-2^64 GF(2^255 - 19) Field Arithmetic ASM
//   - fsus_fe25519_mul_arm64: 16+4 mul/umulh + 2^256 == 38 reduction
//   - fsus_fe25519_sq_arm64:  10+4 mul/umulh symmetric squaring (ZERO spills!)
//   - fsus_fe25519_sqn_arm64: repeated in-register squaring (ZERO spills!)
//   - Strictly avoids x18 (Apple Darwin platform register), 100% constant-time.
// =============================================================================

#if defined(__aarch64__)

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .text

// -----------------------------------------------------------------------------
// void fsus_fe25519_mul_arm64(uint64_t out[4], const uint64_t a[4], const uint64_t b[4])
//   x0 = out, x1 = a, x2 = b. Computes out = a * b mod (2^255 - 19) in [0, 2^256 - 1].
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_fe25519_mul_arm64)
SYM(fsus_fe25519_mul_arm64):
    stp     x19, x20, [sp, #-32]!
    stp     x21, x22, [sp, #16]

    ldp     x3,  x4,  [x1, #0]      // a0, a1
    ldp     x5,  x6,  [x1, #16]     // a2, a3
    ldp     x19, x20, [x2, #0]      // b0, b1
    ldp     x21, x22, [x2, #16]     // b2, b3

    // Row 0: a0 * b[0..3] -> t0..t4 (x7..x11)
    mul     x7,  x3, x19
    umulh   x15, x3, x19
    mul     x12, x3, x20
    umulh   x16, x3, x20
    adds    x8,  x12, x15
    mul     x12, x3, x21
    umulh   x15, x3, x21
    adcs    x9,  x12, x16
    mul     x12, x3, x22
    umulh   x16, x3, x22
    adcs    x10, x12, x15
    adc     x11, x16, xzr

    // Row 1: + a1 * b[0..3] -> t1..t5 (x8..x11, x1)
    mul     x12, x4, x19
    mul     x13, x4, x20
    mul     x14, x4, x21
    mul     x15, x4, x22
    adds    x8,  x8,  x12
    adcs    x9,  x9,  x13
    adcs    x10, x10, x14
    adcs    x11, x11, x15
    adc     x1,  xzr, xzr
    umulh   x12, x4, x19
    umulh   x13, x4, x20
    umulh   x14, x4, x21
    umulh   x15, x4, x22
    adds    x9,  x9,  x12
    adcs    x10, x10, x13
    adcs    x11, x11, x14
    adc     x1,  x1,  x15

    // Row 2: + a2 * b[0..3] -> t2..t6 (x9..x11, x1, x2)
    mul     x12, x5, x19
    mul     x13, x5, x20
    mul     x14, x5, x21
    mul     x15, x5, x22
    adds    x9,  x9,  x12
    adcs    x10, x10, x13
    adcs    x11, x11, x14
    adcs    x1,  x1,  x15
    adc     x2,  xzr, xzr
    umulh   x12, x5, x19
    umulh   x13, x5, x20
    umulh   x14, x5, x21
    umulh   x15, x5, x22
    adds    x10, x10, x12
    adcs    x11, x11, x13
    adcs    x1,  x1,  x14
    adc     x2,  x2,  x15

    // Row 3: + a3 * b[0..3] -> t3..t7 (x10, x11, x1, x2, x16)
    mul     x12, x6, x19
    mul     x13, x6, x20
    mul     x14, x6, x21
    mul     x15, x6, x22
    adds    x10, x10, x12
    adcs    x11, x11, x13
    adcs    x1,  x1,  x14
    adcs    x2,  x2,  x15
    adc     x16, xzr, xzr
    umulh   x12, x6, x19
    umulh   x13, x6, x20
    umulh   x14, x6, x21
    umulh   x15, x6, x22
    adds    x11, x11, x12
    adcs    x1,  x1,  x13
    adcs    x2,  x2,  x14
    adc     x16, x16, x15

    // Fold upper 256 bits (x11, x1, x2, x16) * 38 into lower 256 bits (x7, x8, x9, x10)
    mov     x17, #38
    mul     x12, x11, x17
    mul     x13, x1,  x17
    mul     x14, x2,  x17
    mul     x15, x16, x17
    adds    x7,  x7,  x12
    adcs    x8,  x8,  x13
    adcs    x9,  x9,  x14
    adcs    x10, x10, x15
    adc     x3,  xzr, xzr           // carry_lo in {0, 1}
    umulh   x12, x11, x17
    umulh   x13, x1,  x17
    umulh   x14, x2,  x17
    umulh   x15, x16, x17
    adds    x8,  x8,  x12
    adcs    x9,  x9,  x13
    adcs    x10, x10, x14
    adc     x3,  x3,  x15           // total top carry <= 39

    // Fold top carry * 38 (<= 1482) back into (x7..x10), then single branchless +38 if carry
    mul     x3,  x3,  x17
    adds    x7,  x7,  x3
    adcs    x8,  x8,  xzr
    adcs    x9,  x9,  xzr
    adcs    x10, x10, xzr
    csel    x3,  x17, xzr, cs
    add     x7,  x7,  x3

    stp     x7,  x8,  [x0, #0]
    stp     x9,  x10, [x0, #16]

    ldp     x21, x22, [sp, #16]
    ldp     x19, x20, [sp], #32
    ret

// -----------------------------------------------------------------------------
// void fsus_fe25519_sq_arm64(uint64_t out[4], const uint64_t a[4])
// void fsus_fe25519_sqn_arm64(uint64_t out[4], const uint64_t a[4], uint64_t count)
//   100% leaf function: ZERO callee-saved spills, ZERO stack frame!
//   Uses only x0..x17 (never touches x18).
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_fe25519_sq_arm64)
SYM(fsus_fe25519_sq_arm64):
    mov     x2, #1
    .globl SYM(fsus_fe25519_sqn_arm64)
SYM(fsus_fe25519_sqn_arm64):
    ldp     x3, x4, [x1, #0]        // a0, a1
    ldp     x5, x6, [x1, #16]       // a2, a3
    mov     x17, #38

    .p2align 4
L_fe25519_sq_loop:
    // 6 off-diagonal products -> t1..t6 (x8..x13)
    mul     x8,  x3, x4             // lo(a0*a1) -> t1
    umulh   x15, x3, x4
    mul     x1,  x3, x5             // lo(a0*a2)
    umulh   x16, x3, x5
    adds    x9,  x1, x15            // t2
    mul     x1,  x3, x6             // lo(a0*a3)
    umulh   x15, x3, x6
    adcs    x10, x1, x16            // t3
    adc     x11, x15, xzr           // t4

    mul     x1,  x4, x5
    mul     x15, x4, x6
    adds    x10, x10, x1
    adcs    x11, x11, x15
    adc     x12, xzr, xzr           // t5
    umulh   x1,  x4, x5
    umulh   x15, x4, x6
    adds    x11, x11, x1
    adc     x12, x12, x15

    mul     x1,  x5, x6
    umulh   x15, x5, x6
    adds    x12, x12, x1
    adc     x13, x15, xzr           // t6

    // Double off-diagonal t1..t6 -> t1..t7 (x8..x14)
    adds    x8,  x8,  x8
    adcs    x9,  x9,  x9
    adcs    x10, x10, x10
    adcs    x11, x11, x11
    adcs    x12, x12, x12
    adcs    x13, x13, x13
    adc     x14, xzr, xzr           // t7

    // Add 4 diagonal squares a[0..3]^2
    mul     x7,  x3, x3             // t0
    umulh   x1,  x3, x3
    mul     x15, x4, x4
    umulh   x16, x4, x4
    adds    x8,  x8,  x1
    adcs    x9,  x9,  x15
    mul     x1,  x5, x5
    umulh   x15, x5, x5
    adcs    x10, x10, x16
    adcs    x11, x11, x1
    mul     x16, x6, x6
    umulh   x1,  x6, x6
    adcs    x12, x12, x15
    adcs    x13, x13, x16
    adc     x14, x14, x1

    // Fold upper 256 bits (x11..x14) * 38 into lower 256 bits (x7..x10)
    mul     x3,  x11, x17
    mul     x4,  x12, x17
    mul     x5,  x13, x17
    mul     x6,  x14, x17
    adds    x7,  x7,  x3
    adcs    x8,  x8,  x4
    adcs    x9,  x9,  x5
    adcs    x10, x10, x6
    adc     x1,  xzr, xzr
    umulh   x3,  x11, x17
    umulh   x4,  x12, x17
    umulh   x5,  x13, x17
    umulh   x6,  x14, x17
    adds    x8,  x8,  x3
    adcs    x9,  x9,  x4
    adcs    x10, x10, x5
    adc     x1,  x1,  x6

    // Fold carry * 38 directly into (x3..x6) for next iteration or final store!
    mul     x1,  x1,  x17
    adds    x3,  x7,  x1
    adcs    x4,  x8,  xzr
    adcs    x5,  x9,  xzr
    adcs    x6,  x10, xzr
    csel    x1,  x17, xzr, cs
    add     x3,  x3,  x1

    subs    x2,  x2,  #1
    b.ne    L_fe25519_sq_loop

    stp     x3, x4, [x0, #0]
    stp     x5, x6, [x0, #16]
    ret

#endif // __aarch64__

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
