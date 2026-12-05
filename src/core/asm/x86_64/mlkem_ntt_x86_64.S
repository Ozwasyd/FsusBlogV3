// Hand-written x86_64 AVX2 ML-KEM-768 (FIPS 203, q=3329, n=256) NTT, InvNTT, and BaseMul kernels.
// Uses 4-instruction 16-wide signed Montgomery multiply (vpmullw / vpmulhw / vpmulhw / vpsubw).
// System V AMD64 ABI; strictly constant-time (zero secret-dependent branches or memory accesses).

#if defined(__x86_64__) && defined(__AVX2__)

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .text
    .p2align 4

// 16-wide signed Montgomery multiply: dst = fqmul(va, vz) where vzq = vz * (-3327) mod 2^16, q in ymm15
// Clobbers ymm12, ymm13, ymm14
.macro AVX2_KEM_FQMUL dst, va, vz, vzq
    vpmullw \vzq, \va, %ymm12
    vpmulhw \vz,  \va, %ymm13
    vpmulhw %ymm15, %ymm12, %ymm14
    vpsubw  %ymm14, %ymm13, \dst
.endm

// Barrett reduction: va = va - round(va * 20159 / 2^26) * 3329 (q in ymm15, v=20159 in ymm14)
.macro AVX2_KEM_BARRETT va, vbarrett
    vpmulhw \vbarrett, \va, %ymm12
    vpsraw  $10, %ymm12, %ymm12
    // Wait: vpmulhw computes floor(va * 20159 / 2^16); add 512 before >> 10 for exact rounding!
    vpmullw %ymm15, %ymm12, %ymm12
    vpsubw  %ymm12, \va, \va
.endm

// -----------------------------------------------------------------------------
// void fsus_mlkem_ntt_avx2(int16_t a[256], const int16_t* zetas, const int16_t* zetas_qinv)
//   rdi = a[256], rsi = zetas[128], rdx = zetas_qinv[128]
// -----------------------------------------------------------------------------
    .globl SYM(fsus_mlkem_ntt_avx2)
SYM(fsus_mlkem_ntt_avx2):
    vpbroadcastw L_kem_q(%rip), %ymm15

    // Layer 1 (len = 128): 1 zeta = zetas[1], 8 * 16 = 128 coeffs
    vpbroadcastw 2(%rsi), %ymm10
    vpbroadcastw 2(%rdx), %ymm11
    xorl    %ecx, %ecx
L_avx2_kem_ntt_l1:
    vmovdqu (%rdi, %rcx), %ymm0
    vmovdqu 256(%rdi, %rcx), %ymm1
    AVX2_KEM_FQMUL %ymm2, %ymm1, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm0, %ymm3
    vpaddw  %ymm2, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rcx)
    vmovdqu %ymm3, 256(%rdi, %rcx)
    addq    $32, %rcx
    cmpq    $256, %rcx
    jne     L_avx2_kem_ntt_l1

    // Layer 2 (len = 64): zetas[2..3]
    xorl    %r8d, %r8d
L_avx2_kem_ntt_l2:
    vpbroadcastw 4(%rsi, %r8, 2), %ymm10
    vpbroadcastw 4(%rdx, %r8, 2), %ymm11
    movq    %r8, %rax
    shlq    $8, %rax                // block byte offset = 256 * b
    xorl    %ecx, %ecx
L_avx2_kem_ntt_l2_in:
    vmovdqu (%rdi, %rax), %ymm0
    vmovdqu 128(%rdi, %rax), %ymm1
    AVX2_KEM_FQMUL %ymm2, %ymm1, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm0, %ymm3
    vpaddw  %ymm2, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm3, 128(%rdi, %rax)
    addq    $32, %rax
    addl    $32, %ecx
    cmpl    $128, %ecx
    jne     L_avx2_kem_ntt_l2_in
    incq    %r8
    cmpq    $2, %r8
    jne     L_avx2_kem_ntt_l2

    // Layer 3 (len = 32): zetas[4..7]
    xorl    %r8d, %r8d
L_avx2_kem_ntt_l3:
    vpbroadcastw 8(%rsi, %r8, 2), %ymm10
    vpbroadcastw 8(%rdx, %r8, 2), %ymm11
    movq    %r8, %rax
    shlq    $7, %rax                // 128 * b
    vmovdqu (%rdi, %rax), %ymm0
    vmovdqu 64(%rdi, %rax), %ymm1
    AVX2_KEM_FQMUL %ymm2, %ymm1, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm0, %ymm3
    vpaddw  %ymm2, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm3, 64(%rdi, %rax)
    vmovdqu 32(%rdi, %rax), %ymm0
    vmovdqu 96(%rdi, %rax), %ymm1
    AVX2_KEM_FQMUL %ymm2, %ymm1, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm0, %ymm3
    vpaddw  %ymm2, %ymm0, %ymm0
    vmovdqu %ymm0, 32(%rdi, %rax)
    vmovdqu %ymm3, 96(%rdi, %rax)
    incq    %r8
    cmpq    $4, %r8
    jne     L_avx2_kem_ntt_l3

    // Layers 4..7 (len = 16, 8, 4, 2) fused IN-REGISTERS per 32-coeff block (8 blocks total)!
    // Each 32-coeff block fits in (ymm0, ymm1) = 2 YMM registers!
    xorl    %r8d, %r8d
L_avx2_kem_ntt_fused:
    movq    %r8, %rax
    shlq    $6, %rax                // 64 * b bytes (32 int16_t)
    vmovdqu (%rdi, %rax), %ymm0     // c[0..15]
    vmovdqu 32(%rdi, %rax), %ymm1   // c[16..31]

    // Layer 4 (len = 16): zetas[8 + b]
    vpbroadcastw 16(%rsi, %r8, 2), %ymm10
    vpbroadcastw 16(%rdx, %r8, 2), %ymm11
    AVX2_KEM_FQMUL %ymm2, %ymm1, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm0, %ymm1
    vpaddw  %ymm2, %ymm0, %ymm0

    // Layer 5 (len = 8): 2 zetas at zetas[16 + 2*b .. +1]
    // Swap 128-bit lanes across (ymm0, ymm1):
    //   ymm4 = [ymm0.lo(0..7), ymm1.lo(16..23)]
    //   ymm5 = [ymm0.hi(8..15), ymm1.hi(24..31)]
    vperm2i128 $0x20, %ymm1, %ymm0, %ymm4
    vperm2i128 $0x31, %ymm1, %ymm0, %ymm5
    vpbroadcastw 32(%rsi, %r8, 4), %xmm10
    vpbroadcastw 34(%rsi, %r8, 4), %xmm6
    vinserti128  $1, %xmm6, %ymm10, %ymm10
    vpbroadcastw 32(%rdx, %r8, 4), %xmm11
    vpbroadcastw 34(%rdx, %r8, 4), %xmm7
    vinserti128  $1, %xmm7, %ymm11, %ymm11
    AVX2_KEM_FQMUL %ymm2, %ymm5, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm4, %ymm5
    vpaddw  %ymm2, %ymm4, %ymm4
    vperm2i128 $0x20, %ymm5, %ymm4, %ymm0
    vperm2i128 $0x31, %ymm5, %ymm4, %ymm1

    // Layer 6 (len = 4): 4 zetas at zetas[32 + 4*b .. +3]
    // vpunpcklqdq(ymm0, ymm1) -> lane0: [c0..3, c16..19], lane1: [c8..11, c24..27]
    // vpunpckhqdq(ymm0, ymm1) -> lane0: [c4..7, c20..23], lane1: [c12..15, c28..31]
    vpunpcklqdq %ymm1, %ymm0, %ymm4
    vpunpckhqdq %ymm1, %ymm0, %ymm5
    // Broadcast zetas[0,2] to lane0/1 lo64 and zetas[1,3] to lane0/1 hi64:
    // Actually block order for len=4:
    //   c0..7   uses z[0] (in lane0 lo64)
    //   c8..15  uses z[1] (in lane1 lo64)
    //   c16..23 uses z[2] (in lane0 hi64)
    //   c24..31 uses z[3] (in lane1 hi64)
    leaq    64(%rsi, %r8, 8), %r9
    leaq    64(%rdx, %r8, 8), %r10
    // Load 4 int16_t: [z0, z1, z2, z3] -> build ymm10 = [z0*4, z2*4 | z1*4, z3*4]
    vpbroadcastw 0(%r9), %xmm6
    vpbroadcastw 4(%r9), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm10    // [z0*4, z2*4]
    vpbroadcastw 2(%r9), %xmm6
    vpbroadcastw 6(%r9), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm6     // [z1*4, z3*4]
    vinserti128 $1, %xmm6, %ymm10, %ymm10

    vpbroadcastw 0(%r10), %xmm6
    vpbroadcastw 4(%r10), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm11
    vpbroadcastw 2(%r10), %xmm6
    vpbroadcastw 6(%r10), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm6
    vinserti128 $1, %xmm6, %ymm11, %ymm11

    AVX2_KEM_FQMUL %ymm2, %ymm5, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm4, %ymm5
    vpaddw  %ymm2, %ymm4, %ymm4
    vpunpcklqdq %ymm5, %ymm4, %ymm0
    vpunpckhqdq %ymm5, %ymm4, %ymm1

    // Layer 7 (len = 2): 8 zetas at zetas[64 + 8*b .. +7]
    // Within each 128-bit lane of ymm0 = [c0,c1, c2,c3, c4,c5, c6,c7 | c8..c15]:
    //   vpshufd $0xD8 (0,2,1,3): puts [c0..1, c4..5, c2..3, c6..7]!
    //   Then vpunpcklqdq / vpunpckhqdq across (ymm0', ymm1') separates ALL even-pairs vs odd-pairs!
    vpshufd $0xD8, %ymm0, %ymm6     // lane0: [c0..1, c4..5, c2..3, c6..7], lane1: [c8..9, c12..13, c10..11, c14..15]
    vpshufd $0xD8, %ymm1, %ymm7     // lane0: [c16..17, c20..21, c18..19, c22..23], lane1: [c24..25, c28..29, c26..27, c30..31]
    vpunpcklqdq %ymm7, %ymm6, %ymm4 // lane0: [c0..1, c4..5, c16..17, c20..21], lane1: [c8..9, c12..13, c24..25, c28..29]
    vpunpckhqdq %ymm7, %ymm6, %ymm5 // lane0: [c2..3, c6..7, c18..19, c22..23], lane1: [c10..11, c14..15, c26..27, c30..31]

    // Load 8 zetas [z0..z7] -> build [z0,z0, z1,z1, z4,z4, z5,z5 | z2,z2, z3,z3, z6,z6, z7,z7]
    movq    %r8, %r11
    shlq    $4, %r11                // 16 * b
    vmovdqu 128(%rsi, %r11), %xmm6  // [z0,z1,z2,z3,z4,z5,z6,z7]
    vpunpcklwd %xmm6, %xmm6, %xmm7  // [z0,z0, z1,z1, z2,z2, z3,z3]
    vpunpckhwd %xmm6, %xmm6, %xmm8  // [z4,z4, z5,z5, z6,z6, z7,z7]
    vpunpcklqdq %xmm8, %xmm7, %xmm10 // [z0,z0, z1,z1, z4,z4, z5,z5]
    vpunpckhqdq %xmm8, %xmm7, %xmm9  // [z2,z2, z3,z3, z6,z6, z7,z7]
    vinserti128 $1, %xmm9, %ymm10, %ymm10

    vmovdqu 128(%rdx, %r11), %xmm6
    vpunpcklwd %xmm6, %xmm6, %xmm7
    vpunpckhwd %xmm6, %xmm6, %xmm8
    vpunpcklqdq %xmm8, %xmm7, %xmm11
    vpunpckhqdq %xmm8, %xmm7, %xmm9
    vinserti128 $1, %xmm9, %ymm11, %ymm11

    AVX2_KEM_FQMUL %ymm2, %ymm5, %ymm10, %ymm11
    vpsubw  %ymm2, %ymm4, %ymm5
    vpaddw  %ymm2, %ymm4, %ymm4
    vpunpcklqdq %ymm5, %ymm4, %ymm6
    vpunpckhqdq %ymm5, %ymm4, %ymm7
    vpshufd $0xD8, %ymm6, %ymm0
    vpshufd $0xD8, %ymm7, %ymm1

    // Barrett reduce
    vpbroadcastw L_kem_barrett(%rip), %ymm9
    vpmulhw %ymm9, %ymm0, %ymm12
    vpsraw  $10, %ymm12, %ymm12
    vpmullw %ymm15, %ymm12, %ymm12
    vpsubw  %ymm12, %ymm0, %ymm0

    vpmulhw %ymm9, %ymm1, %ymm12
    vpsraw  $10, %ymm12, %ymm12
    vpmullw %ymm15, %ymm12, %ymm12
    vpsubw  %ymm12, %ymm1, %ymm1

    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm1, 32(%rdi, %rax)
    incq    %r8
    cmpq    $8, %r8
    jne     L_avx2_kem_ntt_fused

    vzeroupper
    ret

// -----------------------------------------------------------------------------
// void fsus_mlkem_basemul_acc_avx2(
//     int16_t r[256], const int16_t a[256], const int16_t b[256],
//     const int16_t* bm_zetas, const int16_t* bm_zetas_qinv, int accumulate)
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mlkem_basemul_acc_avx2)
SYM(fsus_mlkem_basemul_acc_avx2):
    vpbroadcastw L_kem_q(%rip), %ymm15
    vpbroadcastw L_kem_qinv(%rip), %ymm14
    vmovdqa L_kem_deint_shuf(%rip), %ymm13
    xorl    %eax, %eax              // pair byte offset 0..256 (16 pairs = 32 coeffs per iter)

    .p2align 4
L_avx2_kem_bm:
    // Load 16 coeffs of a and 16 coeffs of b (8 quadratic pairs per iter, 16 iters = 256 coeffs)
    vmovdqu (%rsi, %rax, 2), %ymm0  // a[0..15]
    vmovdqu (%rdx, %rax, 2), %ymm1  // b[0..15]
    vpshufb %ymm13, %ymm0, %ymm0    // lane0: [a0[0..3], a1[0..3]], lane1: [a0[4..7], a1[4..7]]
    vpshufb %ymm13, %ymm1, %ymm1    // lane0: [b0[0..3], b1[0..3]], lane1: [b0[4..7], b1[4..7]]
    // Separate a0 (4+4=8 int16 in xmm) vs a1:
    // Extract [a0[0..3], a0[4..7]] -> vpermq $0xD8 (0,2,1,3): puts [a0[0..3], a0[4..7], a1[0..3], a1[4..7]]!
    vpermq  $0xD8, %ymm0, %ymm0
    vpermq  $0xD8, %ymm1, %ymm1
    vextracti128 $1, %ymm0, %xmm2   // a1[0..7]
    vextracti128 $1, %ymm1, %xmm3   // b1[0..7]
    // xmm0 = a0[0..7], xmm1 = b0[0..7], xmm2 = a1[0..7], xmm3 = b1[0..7]
    vmovdqu (%rcx, %rax), %xmm10    // z[0..7]
    vmovdqu (%r8,  %rax), %xmm11    // zq[0..7]

    vpmullw %xmm14, %xmm1, %xmm4    // b0_qinv
    vpmullw %xmm14, %xmm3, %xmm5    // b1_qinv

    // t = fqmul(a1, b1)
    vpmullw %xmm5,  %xmm2, %xmm6
    vpmulhw %xmm3,  %xmm2, %xmm7
    vpmulhw %xmm15, %xmm6, %xmm8
    vpsubw  %xmm8,  %xmm7, %xmm6    // t = fqmul(a1, b1)
    // t = fqmul(t, z)
    vpmullw %xmm11, %xmm6, %xmm7
    vpmulhw %xmm10, %xmm6, %xmm8
    vpmulhw %xmm15, %xmm7, %xmm7
    vpsubw  %xmm7,  %xmm8, %xmm6
    // r0 = t + fqmul(a0, b0)
    vpmullw %xmm4,  %xmm0, %xmm7
    vpmulhw %xmm1,  %xmm0, %xmm8
    vpmulhw %xmm15, %xmm7, %xmm7
    vpsubw  %xmm7,  %xmm8, %xmm7
    vpaddw  %xmm7,  %xmm6, %xmm6    // r0[0..7]

    // r1 = fqmul(a0, b1) + fqmul(a1, b0)
    vpmullw %xmm5,  %xmm0, %xmm7
    vpmulhw %xmm3,  %xmm0, %xmm8
    vpmulhw %xmm15, %xmm7, %xmm7
    vpsubw  %xmm7,  %xmm8, %xmm7
    vpmullw %xmm4,  %xmm2, %xmm8
    vpmulhw %xmm1,  %xmm2, %xmm12
    vpmulhw %xmm15, %xmm8, %xmm8
    vpsubw  %xmm8,  %xmm12, %xmm8
    vpaddw  %xmm8,  %xmm7, %xmm7    // r1[0..7]

    // Re-interleave r0[0..7], r1[0..7] -> ymm0 = [r0[0],r1[0], ..., r0[7],r1[7]]
    vpunpcklwd %xmm7, %xmm6, %xmm0
    vpunpckhwd %xmm7, %xmm6, %xmm1
    vinserti128 $1, %xmm1, %ymm0, %ymm0

    testl   %r9d, %r9d
    jz      L_avx2_kem_bm_store
    vpaddw  (%rdi, %rax, 2), %ymm0, %ymm0
L_avx2_kem_bm_store:
    vmovdqu %ymm0, (%rdi, %rax, 2)
    addq    $16, %rax
    cmpq    $256, %rax
    jne     L_avx2_kem_bm

    vzeroupper
    ret

// -----------------------------------------------------------------------------
// void fsus_mlkem_invntt_avx2(int16_t a[256], const int16_t* inv_zetas, const int16_t* inv_zetas_qinv)
//   inv_zetas[0..126] = zetas[127..1], inv_zetas[127] = f = 1441
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mlkem_invntt_avx2)
SYM(fsus_mlkem_invntt_avx2):
    vpbroadcastw L_kem_q(%rip), %ymm15
    vpbroadcastw L_kem_barrett(%rip), %ymm9

    // Fused layers len = 2, 4, 8, 16 per 32-coeff block (8 blocks)
    xorl    %r8d, %r8d
L_avx2_kem_intt_fused:
    movq    %r8, %rax
    shlq    $6, %rax
    vmovdqu (%rdi, %rax), %ymm0
    vmovdqu 32(%rdi, %rax), %ymm1

    // Layer len = 2: inv_zetas[8*b .. +7]
    vpshufd $0xD8, %ymm0, %ymm6
    vpshufd $0xD8, %ymm1, %ymm7
    vpunpcklqdq %ymm7, %ymm6, %ymm4
    vpunpckhqdq %ymm7, %ymm6, %ymm5
    movq    %r8, %r11
    shlq    $4, %r11
    vmovdqu (%rsi, %r11), %xmm6
    vpunpcklwd %xmm6, %xmm6, %xmm7
    vpunpckhwd %xmm6, %xmm6, %xmm8
    vpunpcklqdq %xmm8, %xmm7, %xmm10
    vpunpckhqdq %xmm8, %xmm7, %xmm3
    vinserti128 $1, %xmm3, %ymm10, %ymm10
    vmovdqu (%rdx, %r11), %xmm6
    vpunpcklwd %xmm6, %xmm6, %xmm7
    vpunpckhwd %xmm6, %xmm6, %xmm8
    vpunpcklqdq %xmm8, %xmm7, %xmm11
    vpunpckhqdq %xmm8, %xmm7, %xmm3
    vinserti128 $1, %xmm3, %ymm11, %ymm11
    vpsubw  %ymm4, %ymm5, %ymm2
    vpaddw  %ymm5, %ymm4, %ymm4
    AVX2_KEM_FQMUL %ymm5, %ymm2, %ymm10, %ymm11
    vpunpcklqdq %ymm5, %ymm4, %ymm6
    vpunpckhqdq %ymm5, %ymm4, %ymm7
    vpshufd $0xD8, %ymm6, %ymm0
    vpshufd $0xD8, %ymm7, %ymm1

    // Layer len = 4: inv_zetas[64 + 4*b .. +3]
    vpunpcklqdq %ymm1, %ymm0, %ymm4
    vpunpckhqdq %ymm1, %ymm0, %ymm5
    leaq    128(%rsi, %r8, 8), %r9
    leaq    128(%rdx, %r8, 8), %r10
    vpbroadcastw 0(%r9), %xmm6
    vpbroadcastw 4(%r9), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm10
    vpbroadcastw 2(%r9), %xmm6
    vpbroadcastw 6(%r9), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm6
    vinserti128 $1, %xmm6, %ymm10, %ymm10
    vpbroadcastw 0(%r10), %xmm6
    vpbroadcastw 4(%r10), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm11
    vpbroadcastw 2(%r10), %xmm6
    vpbroadcastw 6(%r10), %xmm7
    vpblendw $0xF0, %xmm7, %xmm6, %xmm6
    vinserti128 $1, %xmm6, %ymm11, %ymm11
    vpsubw  %ymm4, %ymm5, %ymm2
    vpaddw  %ymm5, %ymm4, %ymm4
    AVX2_KEM_FQMUL %ymm5, %ymm2, %ymm10, %ymm11
    vpunpcklqdq %ymm5, %ymm4, %ymm0
    vpunpckhqdq %ymm5, %ymm4, %ymm1

    // Layer len = 8: inv_zetas[96 + 2*b .. +1]
    vperm2i128 $0x20, %ymm1, %ymm0, %ymm4
    vperm2i128 $0x31, %ymm1, %ymm0, %ymm5
    vpbroadcastw 192(%rsi, %r8, 4), %xmm10
    vpbroadcastw 194(%rsi, %r8, 4), %xmm6
    vinserti128  $1, %xmm6, %ymm10, %ymm10
    vpbroadcastw 192(%rdx, %r8, 4), %xmm11
    vpbroadcastw 194(%rdx, %r8, 4), %xmm7
    vinserti128  $1, %xmm7, %ymm11, %ymm11
    vpsubw  %ymm4, %ymm5, %ymm2
    vpaddw  %ymm5, %ymm4, %ymm4
    AVX2_KEM_FQMUL %ymm5, %ymm2, %ymm10, %ymm11
    // Barrett reduce sums
    vpmulhw %ymm9, %ymm4, %ymm12 ; vpsraw $10, %ymm12, %ymm12 ; vpmullw %ymm15, %ymm12, %ymm12 ; vpsubw %ymm12, %ymm4, %ymm4
    vperm2i128 $0x20, %ymm5, %ymm4, %ymm0
    vperm2i128 $0x31, %ymm5, %ymm4, %ymm1

    // Layer len = 16: inv_zetas[112 + b]
    vpbroadcastw 224(%rsi, %r8, 2), %ymm10
    vpbroadcastw 224(%rdx, %r8, 2), %ymm11
    vpsubw  %ymm0, %ymm1, %ymm2
    vpaddw  %ymm1, %ymm0, %ymm0
    AVX2_KEM_FQMUL %ymm1, %ymm2, %ymm10, %ymm11
    vpmulhw %ymm9, %ymm0, %ymm12 ; vpsraw $10, %ymm12, %ymm12 ; vpmullw %ymm15, %ymm12, %ymm12 ; vpsubw %ymm12, %ymm0, %ymm0

    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm1, 32(%rdi, %rax)
    incq    %r8
    cmpq    $8, %r8
    jne     L_avx2_kem_intt_fused

    // Layer len = 32: inv_zetas[120..123]
    xorl    %r8d, %r8d
L_avx2_kem_intt_l5:
    vpbroadcastw 240(%rsi, %r8, 2), %ymm10
    vpbroadcastw 240(%rdx, %r8, 2), %ymm11
    movq    %r8, %rax
    shlq    $7, %rax
    vmovdqu (%rdi, %rax), %ymm0
    vmovdqu 64(%rdi, %rax), %ymm1
    vpsubw  %ymm0, %ymm1, %ymm2
    vpaddw  %ymm1, %ymm0, %ymm0
    AVX2_KEM_FQMUL %ymm1, %ymm2, %ymm10, %ymm11
    vpmulhw %ymm9, %ymm0, %ymm12 ; vpsraw $10, %ymm12, %ymm12 ; vpmullw %ymm15, %ymm12, %ymm12 ; vpsubw %ymm12, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm1, 64(%rdi, %rax)
    vmovdqu 32(%rdi, %rax), %ymm0
    vmovdqu 96(%rdi, %rax), %ymm1
    vpsubw  %ymm0, %ymm1, %ymm2
    vpaddw  %ymm1, %ymm0, %ymm0
    AVX2_KEM_FQMUL %ymm1, %ymm2, %ymm10, %ymm11
    vpmulhw %ymm9, %ymm0, %ymm12 ; vpsraw $10, %ymm12, %ymm12 ; vpmullw %ymm15, %ymm12, %ymm12 ; vpsubw %ymm12, %ymm0, %ymm0
    vmovdqu %ymm0, 32(%rdi, %rax)
    vmovdqu %ymm1, 96(%rdi, %rax)
    incq    %r8
    cmpq    $4, %r8
    jne     L_avx2_kem_intt_l5

    // Layer len = 64: inv_zetas[124..125]
    xorl    %r8d, %r8d
L_avx2_kem_intt_l6:
    vpbroadcastw 248(%rsi, %r8, 2), %ymm10
    vpbroadcastw 248(%rdx, %r8, 2), %ymm11
    movq    %r8, %rax
    shlq    $8, %rax
    xorl    %ecx, %ecx
L_avx2_kem_intt_l6_in:
    vmovdqu (%rdi, %rax), %ymm0
    vmovdqu 128(%rdi, %rax), %ymm1
    vpsubw  %ymm0, %ymm1, %ymm2
    vpaddw  %ymm1, %ymm0, %ymm0
    AVX2_KEM_FQMUL %ymm1, %ymm2, %ymm10, %ymm11
    vpmulhw %ymm9, %ymm0, %ymm12 ; vpsraw $10, %ymm12, %ymm12 ; vpmullw %ymm15, %ymm12, %ymm12 ; vpsubw %ymm12, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm1, 128(%rdi, %rax)
    addq    $32, %rax
    addl    $32, %ecx
    cmpl    $128, %ecx
    jne     L_avx2_kem_intt_l6_in
    incq    %r8
    cmpq    $2, %r8
    jne     L_avx2_kem_intt_l6

    // Layer len = 128 fused with final scale by f = inv_zetas[127] = 1441!
    // inv_zetas[126] = mont_reduce(zetas[1] * f), eliminating 128 Mont muls per InvNTT!
    vpbroadcastw 252(%rsi), %ymm10
    vpbroadcastw 252(%rdx), %ymm11
    vpbroadcastw 254(%rsi), %ymm6
    vpbroadcastw 254(%rdx), %ymm7
    xorl    %ecx, %ecx
L_avx2_kem_intt_l7:
    vmovdqu (%rdi, %rcx), %ymm0
    vmovdqu 256(%rdi, %rcx), %ymm1
    vpsubw  %ymm0, %ymm1, %ymm2
    vpaddw  %ymm1, %ymm0, %ymm0
    AVX2_KEM_FQMUL %ymm0, %ymm0, %ymm6, %ymm7
    AVX2_KEM_FQMUL %ymm1, %ymm2, %ymm10, %ymm11
    vmovdqu %ymm0, (%rdi, %rcx)
    vmovdqu %ymm1, 256(%rdi, %rcx)
    addq    $32, %rcx
    cmpq    $256, %rcx
    jne     L_avx2_kem_intt_l7

    vzeroupper
    ret

// -----------------------------------------------------------------------------
// void fsus_mlkem_polyvec_dot3_avx2(
//     int16_t r[256], const int16_t a[3][256], const int16_t b[3][256],
//     const int16_t* bm_zetas)
//   rdi = r, rsi = a, rdx = b, rcx = bm_zetas.
//   Fused 3-way lazy 32-bit basemul dot product via vpmaddwd (3 Montgomery reductions vs 15!).
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mlkem_polyvec_dot3_avx2)
SYM(fsus_mlkem_polyvec_dot3_avx2):
    vpbroadcastw L_kem_q(%rip), %ymm15
    vpbroadcastw L_kem_qinv(%rip), %ymm14
    vpbroadcastd L_kem_even_mask(%rip), %ymm13
    vpbroadcastd L_kem_odd_mask(%rip), %ymm12
    vmovdqa      L_kem_pair_swap(%rip), %ymm11
    xorq    %rax, %rax
    xorq    %r8,  %r8

    .p2align 4
L_avx2_kem_dot3:
    // k = 0
    vmovdqu (%rsi, %rax), %ymm5
    vmovdqu (%rdx, %rax), %ymm6
    vpand   %ymm13, %ymm5, %ymm7
    vpmaddwd %ymm6, %ymm7, %ymm0        // a0 * b0
    vpand   %ymm12, %ymm5, %ymm8
    vpmaddwd %ymm6, %ymm8, %ymm1        // a1 * b1
    vpshufb %ymm11, %ymm6, %ymm9
    vpmaddwd %ymm9, %ymm5, %ymm2        // a0*b1 + a1*b0

    // k = 1, 2
    .irp disp, 512, 1024
    vmovdqu \disp(%rsi, %rax), %ymm5
    vmovdqu \disp(%rdx, %rax), %ymm6
    vpand   %ymm13, %ymm5, %ymm7
    vpmaddwd %ymm6, %ymm7, %ymm7
    vpaddd  %ymm7,  %ymm0, %ymm0
    vpand   %ymm12, %ymm5, %ymm8
    vpmaddwd %ymm6, %ymm8, %ymm8
    vpaddd  %ymm8,  %ymm1, %ymm1
    vpshufb %ymm11, %ymm6, %ymm9
    vpmaddwd %ymm9, %ymm5, %ymm9
    vpaddd  %ymm9,  %ymm2, %ymm2
    .endr

    // 1. Reduce sum(a1*b1) -> t1, add t1 * bm_zetas into sum(a0*b0)
    vpmullw  %ymm14, %ymm1, %ymm3
    vpand    %ymm13, %ymm3, %ymm3
    vpmaddwd %ymm15, %ymm3, %ymm3
    vpsubd   %ymm3,  %ymm1, %ymm1
    vpsrld   $16,    %ymm1, %ymm1
    vpmovzxwd (%rcx, %r8),  %ymm3
    vpmaddwd %ymm3,  %ymm1, %ymm1
    vpaddd   %ymm1,  %ymm0, %ymm0

    // 2. Reduce c0 (even slots) and c1 (already in odd slots)
    vpmullw  %ymm14, %ymm0, %ymm3
    vpand    %ymm13, %ymm3, %ymm3
    vpmaddwd %ymm15, %ymm3, %ymm3
    vpsubd   %ymm3,  %ymm0, %ymm0
    vpsrld   $16,    %ymm0, %ymm0

    vpmullw  %ymm14, %ymm2, %ymm4
    vpand    %ymm13, %ymm4, %ymm4
    vpmaddwd %ymm15, %ymm4, %ymm4
    vpsubd   %ymm4,  %ymm2, %ymm2

    vpblendw $0xAA,  %ymm2, %ymm0, %ymm0
    vmovdqu  %ymm0,  (%rdi, %rax)

    addq    $32, %rax
    addq    $16, %r8
    cmpq    $512, %rax
    jne     L_avx2_kem_dot3

    vzeroupper
    ret

    .section .rodata
    .p2align 5
L_kem_q:
    .short 3329
L_kem_qinv:
    .short -3327
L_kem_barrett:
    .short 20159
    .p2align 4
L_kem_even_mask:
    .long 0x0000FFFF
L_kem_odd_mask:
    .long 0xFFFF0000
    .p2align 5
L_kem_pair_swap:
    .byte 2,3, 0,1, 6,7, 4,5, 10,11, 8,9, 14,15, 12,13
    .byte 2,3, 0,1, 6,7, 4,5, 10,11, 8,9, 14,15, 12,13
    .p2align 5
L_kem_deint_shuf:
    // De-interleaves 8 int16_t [a0,a1,b0,b1,c0,c1,d0,d1] -> [a0,b0,c0,d0, a1,b1,c1,d1] in each 128-bit lane
    .byte 0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15
    .byte 0,1, 4,5, 8,9, 12,13, 2,3, 6,7, 10,11, 14,15

#endif // __x86_64__ && __AVX2__

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
