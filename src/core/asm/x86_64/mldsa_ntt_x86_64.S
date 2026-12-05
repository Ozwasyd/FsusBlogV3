// Hand-written x86_64 AVX2 ML-DSA-65 (FIPS 204, q=8380417, n=256) PointwiseMulAcc & NTT/InvNTT kernels.
// Uses 8-wide AVX2 32x32->64 signed Montgomery reduction (vpmuldq / vpsubq / vpblendd).
// System V AMD64 ABI; strictly constant-time (zero secret-dependent branches or memory accesses).

#if defined(__x86_64__) && defined(__AVX2__)

#if defined(__APPLE__)
#define SYM(name) _##name
#else
#define SYM(name) name
#endif

    .text
    .p2align 4

// 8-wide 32-bit signed Montgomery multiply: dst = mont_mul(va, vb)
// q = 8380417 in ymm15, qinv = 58728449 in ymm14; clobbers ymm10..ymm13
.macro AVX2_DSA_MONTMUL dst, va, vb
    // Even lanes (0, 2, 4, 6)
    vpmuldq \vb, \va, %ymm10
    vpmuldq %ymm14, %ymm10, %ymm11
    vpmuldq %ymm15, %ymm11, %ymm11
    vpsubq  %ymm11, %ymm10, %ymm10  // result in bits [63:32] of each 64-bit lane
    vpsrlq  $32, %ymm10, %ymm10     // move even results to lanes 0, 2, 4, 6

    // Odd lanes (1, 3, 5, 7)
    vpsrlq  $32, \va, %ymm12
    vpsrlq  $32, \vb, %ymm13
    vpmuldq %ymm13, %ymm12, %ymm12
    vpmuldq %ymm14, %ymm12, %ymm13
    vpmuldq %ymm15, %ymm13, %ymm13
    vpsubq  %ymm13, %ymm12, %ymm12  // odd results already sit in lanes 1, 3, 5, 7!

    vpblendd $0xAA, %ymm12, %ymm10, \dst
.endm

// -----------------------------------------------------------------------------
// void fsus_mldsa_pointwise_acc_avx2(int32_t r[256], const int32_t a[256], const int32_t b[256], int accumulate)
//   rdi = r, rsi = a, rdx = b, ecx = accumulate
// -----------------------------------------------------------------------------
    .globl SYM(fsus_mldsa_pointwise_acc_avx2)
SYM(fsus_mldsa_pointwise_acc_avx2):
    vpbroadcastd L_dsa_q(%rip), %ymm15
    vpbroadcastd L_dsa_qinv(%rip), %ymm14
    xorl    %eax, %eax

    .p2align 4
L_avx2_dsa_pw:
    vmovdqu (%rsi, %rax), %ymm0
    vmovdqu (%rdx, %rax), %ymm1
    AVX2_DSA_MONTMUL %ymm2, %ymm0, %ymm1

    vmovdqu 32(%rsi, %rax), %ymm3
    vmovdqu 32(%rdx, %rax), %ymm4
    AVX2_DSA_MONTMUL %ymm5, %ymm3, %ymm4

    testl   %ecx, %ecx
    jz      L_avx2_dsa_pw_store
    vpaddd  (%rdi, %rax), %ymm2, %ymm2
    vpaddd  32(%rdi, %rax), %ymm5, %ymm5
L_avx2_dsa_pw_store:
    vmovdqu %ymm2, (%rdi, %rax)
    vmovdqu %ymm5, 32(%rdi, %rax)
    addq    $64, %rax
    cmpq    $1024, %rax
    jne     L_avx2_dsa_pw

    vzeroupper
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_ntt_avx2(int32_t a[256], const int32_t* zetas)
//   rdi = a[256], rsi = zetas[256] (FIPS 204 standard order zetas[1..255])
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_ntt_avx2)
SYM(fsus_mldsa_ntt_avx2):
    vpbroadcastd L_dsa_q(%rip), %ymm15
    vpbroadcastd L_dsa_qinv(%rip), %ymm14

    // Layers len = 128, 64, 32, 16, 8 (vector-aligned 8-wide butterflies!)
    // k starts at 1; len starts at 128 bytes*4 = 512 bytes down to 32 bytes
    movl    $1, %r8d                // k = 1
    movq    $512, %r9               // byte_len = len * 4 (512, 256, 128, 64, 32)
L_avx2_dsa_ntt_outer:
    xorq    %r10, %r10              // start_byte = 0
L_avx2_dsa_ntt_blk:
    vpbroadcastd (%rsi, %r8, 4), %ymm9
    incq    %r8
    movq    %r10, %rax
    leaq    (%r10, %r9), %r11       // end_byte = start_byte + byte_len
L_avx2_dsa_ntt_inner:
    vmovdqu (%rdi, %rax), %ymm0
    movq    %rax, %rcx
    addq    %r9, %rcx
    vmovdqu (%rdi, %rcx), %ymm1
    AVX2_DSA_MONTMUL %ymm2, %ymm1, %ymm9
    vpsubd  %ymm2, %ymm0, %ymm3
    vpaddd  %ymm2, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm3, (%rdi, %rcx)
    addq    $32, %rax
    cmpq    %r11, %rax
    jne     L_avx2_dsa_ntt_inner

    leaq    (%r10, %r9, 2), %r10
    cmpq    $1024, %r10
    jne     L_avx2_dsa_ntt_blk

    shrq    $1, %r9
    cmpq    $16, %r9                // stop after byte_len = 32 (len = 8)
    jne     L_avx2_dsa_ntt_outer

    // Layers len = 4, 2, 1 fused IN-REGISTERS per 16-coeff block (16 blocks, 2 YMM regs each!)
    xorq    %r10, %r10              // block b = 0..15
L_avx2_dsa_ntt_tail:
    movq    %r10, %rax
    shlq    $6, %rax                // 64 * b bytes (16 int32_t)
    vmovdqu (%rdi, %rax), %ymm0     // [c0..c7]
    vmovdqu 32(%rdi, %rax), %ymm1   // [c8..c15]

    // Layer len = 4: zetas[32 + 2*b .. +1]
    vperm2i128 $0x20, %ymm1, %ymm0, %ymm4  // [c0..c3, c8..c11]
    vperm2i128 $0x31, %ymm1, %ymm0, %ymm5  // [c4..c7, c12..c15]
    vpbroadcastd 128(%rsi, %r10, 8), %xmm9
    vpbroadcastd 132(%rsi, %r10, 8), %xmm6
    vinserti128  $1, %xmm6, %ymm9, %ymm9
    AVX2_DSA_MONTMUL %ymm2, %ymm5, %ymm9
    vpsubd  %ymm2, %ymm4, %ymm5
    vpaddd  %ymm2, %ymm4, %ymm4
    vperm2i128 $0x20, %ymm5, %ymm4, %ymm0
    vperm2i128 $0x31, %ymm5, %ymm4, %ymm1

    // Layer len = 2: 4 zetas at zetas[64 + 4*b .. +3]
    // vpunpcklqdq(ymm0, ymm1) -> lane0: [c0,c1, c8,c9], lane1: [c4,c5, c12,c13]
    // vpunpckhqdq(ymm0, ymm1) -> lane0: [c2,c3, c10,c11], lane1: [c6,c7, c14,c15]
    vpunpcklqdq %ymm1, %ymm0, %ymm4
    vpunpckhqdq %ymm1, %ymm0, %ymm5
    movq    %r10, %rcx
    shlq    $4, %rcx                // 16 * b
    vmovdqu 256(%rsi, %rcx), %xmm6  // [z0, z1, z2, z3]
    // Build ymm9 = [z0,z0, z2,z2 | z1,z1, z3,z3]
    vpshufd $0xA0, %xmm6, %xmm7     // [z0,z0, z2,z2]? Wait: 0xA0 = (0,0,2,2)! YES!
    vpshufd $0xF5, %xmm6, %xmm8     // (1,1,3,3) = [z1,z1, z3,z3]! YES!
    vinserti128 $1, %xmm8, %ymm7, %ymm9
    AVX2_DSA_MONTMUL %ymm2, %ymm5, %ymm9
    vpsubd  %ymm2, %ymm4, %ymm5
    vpaddd  %ymm2, %ymm4, %ymm4
    vpunpcklqdq %ymm5, %ymm4, %ymm0
    vpunpckhqdq %ymm5, %ymm4, %ymm1

    // Layer len = 1: 8 zetas at zetas[128 + 8*b .. +7]
    // Within each 128-bit lane: vpshufd $0xD8 -> [c0,c2, c1,c3]
    // vpunpcklqdq(y0', y1') -> lane0: [c0,c2, c8,c10], lane1: [c4,c6, c12,c14]
    // vpunpckhqdq(y0', y1') -> lane0: [c1,c3, c9,c11], lane1: [c5,c7, c13,c15]
    vpshufd $0xD8, %ymm0, %ymm6
    vpshufd $0xD8, %ymm1, %ymm7
    vpunpcklqdq %ymm7, %ymm6, %ymm4
    vpunpckhqdq %ymm7, %ymm6, %ymm5
    movq    %r10, %rcx
    shlq    $5, %rcx                // 32 * b
    vmovdqu 512(%rsi, %rcx), %xmm6  // [z0,z1,z2,z3]
    vmovdqu 528(%rsi, %rcx), %xmm7  // [z4,z5,z6,z7]
    vpunpcklqdq %xmm7, %xmm6, %xmm9 // [z0,z1, z4,z5]
    vpunpckhqdq %xmm7, %xmm6, %xmm8 // [z2,z3, z6,z7]
    vinserti128 $1, %xmm8, %ymm9, %ymm9
    AVX2_DSA_MONTMUL %ymm2, %ymm5, %ymm9
    vpsubd  %ymm2, %ymm4, %ymm5
    vpaddd  %ymm2, %ymm4, %ymm4
    vpunpcklqdq %ymm5, %ymm4, %ymm6
    vpunpckhqdq %ymm5, %ymm4, %ymm7
    vpshufd $0xD8, %ymm6, %ymm0
    vpshufd $0xD8, %ymm7, %ymm1

    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm1, 32(%rdi, %rax)
    incq    %r10
    cmpq    $16, %r10
    jne     L_avx2_dsa_ntt_tail

    vzeroupper
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_invntt_avx2(int32_t a[256], const int32_t* inv_zetas)
//   inv_zetas[0..254] = -zetas[255..1], inv_zetas[255] = 41978
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_invntt_avx2)
SYM(fsus_mldsa_invntt_avx2):
    vpbroadcastd L_dsa_q(%rip), %ymm15
    vpbroadcastd L_dsa_qinv(%rip), %ymm14

    // Fused layers len = 1, 2, 4 per 16-coeff block (16 blocks)
    xorq    %r10, %r10
L_avx2_dsa_intt_head:
    movq    %r10, %rax
    shlq    $6, %rax
    vmovdqu (%rdi, %rax), %ymm0
    vmovdqu 32(%rdi, %rax), %ymm1

    // Layer len = 1: inv_zetas[8*b .. +7]
    vpshufd $0xD8, %ymm0, %ymm6
    vpshufd $0xD8, %ymm1, %ymm7
    vpunpcklqdq %ymm7, %ymm6, %ymm4
    vpunpckhqdq %ymm7, %ymm6, %ymm5
    movq    %r10, %rcx
    shlq    $5, %rcx
    vmovdqu (%rsi, %rcx), %xmm6
    vmovdqu 16(%rsi, %rcx), %xmm7
    vpunpcklqdq %xmm7, %xmm6, %xmm9
    vpunpckhqdq %xmm7, %xmm6, %xmm8
    vinserti128 $1, %xmm8, %ymm9, %ymm9
    vpsubd  %ymm5, %ymm4, %ymm2
    vpaddd  %ymm5, %ymm4, %ymm4
    AVX2_DSA_MONTMUL %ymm5, %ymm2, %ymm9
    vpunpcklqdq %ymm5, %ymm4, %ymm6
    vpunpckhqdq %ymm5, %ymm4, %ymm7
    vpshufd $0xD8, %ymm6, %ymm0
    vpshufd $0xD8, %ymm7, %ymm1

    // Layer len = 2: inv_zetas[128 + 4*b .. +3]
    vpunpcklqdq %ymm1, %ymm0, %ymm4
    vpunpckhqdq %ymm1, %ymm0, %ymm5
    movq    %r10, %rcx
    shlq    $4, %rcx
    vmovdqu 512(%rsi, %rcx), %xmm6
    vpshufd $0xA0, %xmm6, %xmm7
    vpshufd $0xF5, %xmm6, %xmm8
    vinserti128 $1, %xmm8, %ymm7, %ymm9
    vpsubd  %ymm5, %ymm4, %ymm2
    vpaddd  %ymm5, %ymm4, %ymm4
    AVX2_DSA_MONTMUL %ymm5, %ymm2, %ymm9
    vpunpcklqdq %ymm5, %ymm4, %ymm0
    vpunpckhqdq %ymm5, %ymm4, %ymm1

    // Layer len = 4: inv_zetas[192 + 2*b .. +1]
    vperm2i128 $0x20, %ymm1, %ymm0, %ymm4
    vperm2i128 $0x31, %ymm1, %ymm0, %ymm5
    vpbroadcastd 768(%rsi, %r10, 8), %xmm9
    vpbroadcastd 772(%rsi, %r10, 8), %xmm6
    vinserti128  $1, %xmm6, %ymm9, %ymm9
    vpsubd  %ymm5, %ymm4, %ymm2
    vpaddd  %ymm5, %ymm4, %ymm4
    AVX2_DSA_MONTMUL %ymm5, %ymm2, %ymm9
    vperm2i128 $0x20, %ymm5, %ymm4, %ymm0
    vperm2i128 $0x31, %ymm5, %ymm4, %ymm1

    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm1, 32(%rdi, %rax)
    incq    %r10
    cmpq    $16, %r10
    jne     L_avx2_dsa_intt_head

    // Layers len = 8, 16, 32, 64 (inv_zetas[224..253])
    movl    $224, %r8d
    movq    $32, %r9                // byte_len = 32, 64, 128, 256
L_avx2_dsa_intt_outer:
    xorq    %r10, %r10
L_avx2_dsa_intt_blk:
    vpbroadcastd (%rsi, %r8, 4), %ymm9
    incq    %r8
    movq    %r10, %rax
    leaq    (%r10, %r9), %r11
L_avx2_dsa_intt_inner:
    vmovdqu (%rdi, %rax), %ymm0
    movq    %rax, %rcx
    addq    %r9, %rcx
    vmovdqu (%rdi, %rcx), %ymm1
    vpsubd  %ymm1, %ymm0, %ymm2
    vpaddd  %ymm1, %ymm0, %ymm0
    AVX2_DSA_MONTMUL %ymm3, %ymm2, %ymm9
    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm3, (%rdi, %rcx)
    addq    $32, %rax
    cmpq    %r11, %rax
    jne     L_avx2_dsa_intt_inner

    leaq    (%r10, %r9, 2), %r10
    cmpq    $1024, %r10
    jne     L_avx2_dsa_intt_blk

    shlq    $1, %r9
    cmpq    $512, %r9
    jne     L_avx2_dsa_intt_outer

    // Layer len = 128 fused with final scale by f = inv_zetas[255] = 41978!
    // inv_zetas[254] = mont_reduce((-zetas[1]) * f) -> saves 128 Mont muls + 1 KiB pass!
    vpbroadcastd 1016(%rsi), %ymm8
    vpbroadcastd 1020(%rsi), %ymm9
    xorq    %rax, %rax
L_avx2_dsa_intt_l8:
    vmovdqu (%rdi, %rax), %ymm0
    vmovdqu 512(%rdi, %rax), %ymm1
    vpsubd  %ymm1, %ymm0, %ymm2
    vpaddd  %ymm1, %ymm0, %ymm0
    AVX2_DSA_MONTMUL %ymm0, %ymm0, %ymm9
    AVX2_DSA_MONTMUL %ymm3, %ymm2, %ymm8
    vmovdqu %ymm0, (%rdi, %rax)
    vmovdqu %ymm3, 512(%rdi, %rax)
    addq    $32, %rax
    cmpq    $512, %rax
    jne     L_avx2_dsa_intt_l8

    vzeroupper
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_polyvec_dot5_avx2(int32_t r[256], const int32_t a[5][256], const int32_t b[5][256])
//   rdi = r, rsi = a, rdx = b. Fused 5-way lazy 64-bit dot product with 1 Montgomery reduction!
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_polyvec_dot5_avx2)
SYM(fsus_mldsa_polyvec_dot5_avx2):
    vpbroadcastd L_dsa_q(%rip), %ymm15
    vpbroadcastd L_dsa_qinv(%rip), %ymm14
    xorq    %rax, %rax

    .p2align 4
L_avx2_dsa_dot5:
    vmovdqu (%rsi, %rax), %ymm2
    vmovdqu (%rdx, %rax), %ymm3
    vpmuldq %ymm3, %ymm2, %ymm0
    vpsrlq  $32, %ymm2, %ymm2
    vpsrlq  $32, %ymm3, %ymm3
    vpmuldq %ymm3, %ymm2, %ymm1

    .irp disp, 1024, 2048, 3072, 4096
    vmovdqu \disp(%rsi, %rax), %ymm2
    vmovdqu \disp(%rdx, %rax), %ymm3
    vpmuldq %ymm3, %ymm2, %ymm4
    vpaddq  %ymm4, %ymm0, %ymm0
    vpsrlq  $32, %ymm2, %ymm2
    vpsrlq  $32, %ymm3, %ymm3
    vpmuldq %ymm3, %ymm2, %ymm5
    vpaddq  %ymm5, %ymm1, %ymm1
    .endr

    vpmuldq %ymm14, %ymm0, %ymm4
    vpmuldq %ymm15, %ymm4, %ymm4
    vpsubq  %ymm4, %ymm0, %ymm0
    vpsrlq  $32, %ymm0, %ymm0

    vpmuldq %ymm14, %ymm1, %ymm5
    vpmuldq %ymm15, %ymm5, %ymm5
    vpsubq  %ymm5, %ymm1, %ymm1

    vpblendd $0xAA, %ymm1, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rax)
    addq    $32, %rax
    cmpq    $1024, %rax
    jne     L_avx2_dsa_dot5

    vzeroupper
    ret

// -----------------------------------------------------------------------------
// void fsus_mldsa_polyvec_dot5_sub_avx2(
//     int32_t r[256], const int32_t a[5][256], const int32_t b[5][256],
//     const int32_t c[256], const int32_t t1[256])
//   rdi = r, rsi = a, rdx = b, rcx = c, r8 = t1.
// -----------------------------------------------------------------------------
    .p2align 4
    .globl SYM(fsus_mldsa_polyvec_dot5_sub_avx2)
SYM(fsus_mldsa_polyvec_dot5_sub_avx2):
    vpbroadcastd L_dsa_q(%rip), %ymm15
    vpbroadcastd L_dsa_qinv(%rip), %ymm14
    xorq    %rax, %rax

    .p2align 4
L_avx2_dsa_dot5s:
    vmovdqu (%rsi, %rax), %ymm2
    vmovdqu (%rdx, %rax), %ymm3
    vpmuldq %ymm3, %ymm2, %ymm0
    vpsrlq  $32, %ymm2, %ymm2
    vpsrlq  $32, %ymm3, %ymm3
    vpmuldq %ymm3, %ymm2, %ymm1

    .irp disp, 1024, 2048, 3072, 4096
    vmovdqu \disp(%rsi, %rax), %ymm2
    vmovdqu \disp(%rdx, %rax), %ymm3
    vpmuldq %ymm3, %ymm2, %ymm4
    vpaddq  %ymm4, %ymm0, %ymm0
    vpsrlq  $32, %ymm2, %ymm2
    vpsrlq  $32, %ymm3, %ymm3
    vpmuldq %ymm3, %ymm2, %ymm5
    vpaddq  %ymm5, %ymm1, %ymm1
    .endr

    vmovdqu (%rcx, %rax), %ymm2
    vmovdqu (%r8,  %rax), %ymm3
    vpmuldq %ymm3, %ymm2, %ymm4
    vpsubq  %ymm4, %ymm0, %ymm0
    vpsrlq  $32, %ymm2, %ymm2
    vpsrlq  $32, %ymm3, %ymm3
    vpmuldq %ymm3, %ymm2, %ymm5
    vpsubq  %ymm5, %ymm1, %ymm1

    vpmuldq %ymm14, %ymm0, %ymm4
    vpmuldq %ymm15, %ymm4, %ymm4
    vpsubq  %ymm4, %ymm0, %ymm0
    vpsrlq  $32, %ymm0, %ymm0

    vpmuldq %ymm14, %ymm1, %ymm5
    vpmuldq %ymm15, %ymm5, %ymm5
    vpsubq  %ymm5, %ymm1, %ymm1

    vpblendd $0xAA, %ymm1, %ymm0, %ymm0
    vmovdqu %ymm0, (%rdi, %rax)
    addq    $32, %rax
    cmpq    $1024, %rax
    jne     L_avx2_dsa_dot5s

    vzeroupper
    ret

    .section .rodata
    .p2align 4
L_dsa_q:
    .long 8380417
L_dsa_qinv:
    .long 58728449

#endif // __x86_64__ && __AVX2__

#if defined(__linux__) && defined(__ELF__)
    .section .note.GNU-stack,"",@progbits
#endif
