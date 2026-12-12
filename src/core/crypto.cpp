module;

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

module fsus.crypto;

import std;
import fsus.types;
import fsus.sys;
import fsus.json;
import fsus.secure_mem;

#if defined(__aarch64__)
extern "C" void fsus_sha256_blocks_arm64(std::uint32_t state[8], const std::uint8_t* blocks, std::size_t nblocks) noexcept;
extern "C" void fsus_sha512_blocks_arm64(std::uint64_t state[8], const std::uint8_t* blocks, std::size_t nblocks) noexcept;
extern "C" void fsus_fe25519_mul_arm64(std::uint64_t out[4], const std::uint64_t a[4], const std::uint64_t b[4]) noexcept;
extern "C" void fsus_fe25519_sq_arm64(std::uint64_t out[4], const std::uint64_t a[4]) noexcept;
extern "C" void fsus_fe25519_sqn_arm64(std::uint64_t out[4], const std::uint64_t a[4], std::uint64_t count) noexcept;
extern "C" void fsus_x25519_ladder_arm64(
    std::uint64_t x2_out[4], std::uint64_t z2_out[4],
    const std::uint8_t scalar[32], const std::uint64_t x1[4]) noexcept;
extern "C" std::int64_t fsus_safegcd_divsteps62_arm64(
    std::int64_t zeta, std::uint64_t f0, std::uint64_t g0, std::int64_t out_uvqr[4]) noexcept;
extern "C" void fsus_p256_jac_dbl_n_arm64(std::uint64_t R[12], std::uint64_t count) noexcept;
extern "C" void fsus_p256_jac_madd_arm64(std::uint64_t R[12], const std::uint64_t Q[8], int neg_y) noexcept;
extern "C" void fsus_p256_shamir_loop_arm64(
    std::uint64_t R[12], const std::int8_t* naf1, const std::int8_t* naf2,
    std::int64_t top, const std::uint64_t* g_tbl, const std::uint64_t* q_aff) noexcept;
extern "C" void fsus_p256_jac_madd_ct_arm64(std::uint64_t R[12], const std::uint64_t Q[8], std::uint64_t nz) noexcept;
#endif

namespace fsus::crypto {

bool fixed_time_equals(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b) noexcept {
    return sec::ct_equal(a, b);
}

namespace {
inline void secure_zero(std::span<std::uint8_t> buf) noexcept {
    sec::secure_zero(buf);
}
} // namespace

void fill_random(std::span<std::uint8_t> out) {
    sys::fill_entropy(out);
}

std::vector<std::uint8_t> random_bytes(std::size_t count) {
    std::vector<std::uint8_t> out(count);
    if (count > 0) fill_random(out);
    return out;
}

// ============================================================================
// SHA-256 & SHA-512 & SHA-1
// ============================================================================
namespace {

[[maybe_unused]] alignas(64) constexpr std::array<std::uint32_t, 64> K256 = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
};

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
__attribute__((target("sha,sse4.1")))
void sha256_compress_blocks_shani(std::array<std::uint32_t, 8>& st, const std::uint8_t* blk, std::size_t nblocks) noexcept {
    const __m128i shuf_mask = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);

    __m128i tmp = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(st.data())), 0xB1);     // [C,D,A,B]
    __m128i st1 = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(st.data() + 4)), 0x1B); // [E,F,G,H]
    __m128i st0 = _mm_alignr_epi8(tmp, st1, 8);                                                              // [A,B,E,F]
    st1 = _mm_blend_epi16(st1, tmp, 0xF0);                                                                   // [C,D,G,H]

    for (std::size_t b = 0; b < nblocks; ++b, blk += 64) {
        const __m128i abef_save = st0;
        const __m128i cdgh_save = st1;

        __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 0)), shuf_mask);
        __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 16)), shuf_mask);
        __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 32)), shuf_mask);
        __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 48)), shuf_mask);

        #define SHA256_SHANI_RND4(MSG, KIDX)                                                               \
            do {                                                                                           \
                __m128i t_ = _mm_add_epi32(                                                                \
                    (MSG), _mm_load_si128(reinterpret_cast<const __m128i*>(K256.data() + (KIDX))));        \
                st1 = _mm_sha256rnds2_epu32(st1, st0, t_);                                                 \
                t_ = _mm_shuffle_epi32(t_, 0x0E);                                                          \
                st0 = _mm_sha256rnds2_epu32(st0, st1, t_);                                                 \
            } while (0)

        // Rounds 0..15 with pipelined schedule preparation
        SHA256_SHANI_RND4(m0, 0);
        m0 = _mm_sha256msg1_epu32(m0, m1);
        SHA256_SHANI_RND4(m1, 4);
        m1 = _mm_sha256msg1_epu32(m1, m2);
        SHA256_SHANI_RND4(m2, 8);
        m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
        m0 = _mm_sha256msg2_epu32(m0, m3);
        m2 = _mm_sha256msg1_epu32(m2, m3);
        SHA256_SHANI_RND4(m3, 12);
        m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
        m1 = _mm_sha256msg2_epu32(m1, m0);

        for (std::size_t r = 16; r < 48; r += 16) {
            m3 = _mm_sha256msg1_epu32(m3, m0);
            SHA256_SHANI_RND4(m0, r);
            m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
            m2 = _mm_sha256msg2_epu32(m2, m1);

            m0 = _mm_sha256msg1_epu32(m0, m1);
            SHA256_SHANI_RND4(m1, r + 4);
            m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
            m3 = _mm_sha256msg2_epu32(m3, m2);

            m1 = _mm_sha256msg1_epu32(m1, m2);
            SHA256_SHANI_RND4(m2, r + 8);
            m0 = _mm_add_epi32(m0, _mm_alignr_epi8(m3, m2, 4));
            m0 = _mm_sha256msg2_epu32(m0, m3);

            m2 = _mm_sha256msg1_epu32(m2, m3);
            SHA256_SHANI_RND4(m3, r + 12);
            m1 = _mm_add_epi32(m1, _mm_alignr_epi8(m0, m3, 4));
            m1 = _mm_sha256msg2_epu32(m1, m0);
        }

        // Rounds 48..63 (no more message schedule needed after m3)
        m3 = _mm_sha256msg1_epu32(m3, m0);
        SHA256_SHANI_RND4(m0, 48);
        m2 = _mm_add_epi32(m2, _mm_alignr_epi8(m1, m0, 4));
        m2 = _mm_sha256msg2_epu32(m2, m1);
        SHA256_SHANI_RND4(m1, 52);
        m3 = _mm_add_epi32(m3, _mm_alignr_epi8(m2, m1, 4));
        m3 = _mm_sha256msg2_epu32(m3, m2);
        SHA256_SHANI_RND4(m2, 56);
        SHA256_SHANI_RND4(m3, 60);
        #undef SHA256_SHANI_RND4

        st0 = _mm_add_epi32(st0, abef_save);
        st1 = _mm_add_epi32(st1, cdgh_save);
    }

    tmp = _mm_shuffle_epi32(st0, 0x1B);                                      // [F,E,B,A]
    st1 = _mm_shuffle_epi32(st1, 0xB1);                                      // [D,C,H,G]
    st0 = _mm_blend_epi16(tmp, st1, 0xF0);                                   // [D,C,B,A]
    st1 = _mm_alignr_epi8(st1, tmp, 8);                                      // [H,G,F,E]
    _mm_storeu_si128(reinterpret_cast<__m128i*>(st.data()), st0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(st.data() + 4), st1);
}
#endif

void sha256_compress_blocks(std::array<std::uint32_t, 8>& st, const std::uint8_t* blk, std::size_t nblocks) noexcept {
    if (nblocks == 0) return;
#if defined(__aarch64__) && (defined(__ARM_FEATURE_SHA2) || defined(__ARM_FEATURE_CRYPTO))
    fsus_sha256_blocks_arm64(st.data(), blk, nblocks);
    return;
#else
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
    static const bool has_shani = __builtin_cpu_supports("sha") && __builtin_cpu_supports("sse4.1");
    if (has_shani) {
        sha256_compress_blocks_shani(st, blk, nblocks);
        return;
    }
#endif
    for (std::size_t bi = 0; bi < nblocks; ++bi, blk += 64) {
        std::uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = read_u32_be(blk + i * 4);
        for (int i = 16; i < 64; ++i) {
            std::uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            std::uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = st;
        for (int i = 0; i < 64; ++i) {
            std::uint32_t S1 = std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25);
            std::uint32_t ch = (e & f) ^ ((~e) & g);
            std::uint32_t t1 = h + S1 + ch + K256[static_cast<std::size_t>(i)] + w[i];
            std::uint32_t S0 = std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22);
            std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            std::uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
#endif
}

inline void sha256_compress(std::array<std::uint32_t, 8>& st, const std::uint8_t* blk) noexcept {
    sha256_compress_blocks(st, blk, 1);
}

alignas(64) constexpr std::array<std::uint64_t, 80> K512 = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL, 0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL, 0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL, 0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL, 0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL, 0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL, 0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL, 0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL, 0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL, 0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL, 0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL, 0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL, 0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL, 0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL, 0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL, 0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL, 0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL, 0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL, 0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL, 0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL, 0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

#if defined(__aarch64__) && !defined(__ARM_FEATURE_SHA512) && (defined(__clang__) || defined(__GNUC__))
[[nodiscard]] bool arm64_has_sha512() noexcept {
    static const bool supported = []() noexcept -> bool {
#if defined(__APPLE__)
        int val = 0;
        std::size_t len = sizeof(val);
        if (sysctlbyname("hw.optional.arm.FEAT_SHA512", &val, &len, nullptr, 0) == 0 && val != 0) return true;
        val = 0; len = sizeof(val);
        if (sysctlbyname("hw.optional.armv8_2_sha512", &val, &len, nullptr, 0) == 0 && val != 0) return true;
        return false;
#elif defined(__linux__)
        constexpr unsigned long kHwcapSha512 = 1UL << 21;
        return (getauxval(AT_HWCAP) & kHwcapSha512) != 0;
#else
        return false;
#endif
    }();
    return supported;
}
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
__attribute__((target("avx2,bmi2")))
void sha512_compress_blocks_avx2(std::array<std::uint64_t, 8>& st, const std::uint8_t* blk, std::size_t nblocks) noexcept {
    // AVX2 4-way 64-bit message schedule (sigma0 + sigma1 vectorized in ymm) + BMI2 rorx unrolled rounds.
    // Macros are used instead of nested lambdas because Clang target("avx2,bmi2") is not inherited by lambdas.
#define SHA512_ROTR64_AVX2(v, r) \
    _mm256_or_si256(_mm256_srli_epi64((v), (r)), _mm256_slli_epi64((v), 64 - (r)))
#define SHA512_SIGMA1_128(x) \
    _mm_xor_si128( \
        _mm_xor_si128( \
            _mm_or_si128(_mm_srli_epi64((x), 19), _mm_slli_epi64((x), 45)), \
            _mm_or_si128(_mm_srli_epi64((x), 61), _mm_slli_epi64((x), 3))), \
        _mm_srli_epi64((x), 6))
#define SHA512_SCHED4_AVX2(wm16, wm12, wm8, wm4, idx) do { \
        const __m256i wm16_hi_wm12_lo_ = _mm256_permute2x128_si256((wm16), (wm12), 0x21); \
        const __m256i wm15_ = _mm256_alignr_epi8(wm16_hi_wm12_lo_, (wm16), 8); \
        const __m256i s0_ = _mm256_xor_si256( \
            _mm256_xor_si256(SHA512_ROTR64_AVX2(wm15_, 1), SHA512_ROTR64_AVX2(wm15_, 8)), \
            _mm256_srli_epi64(wm15_, 7)); \
        const __m256i wm8_hi_wm4_lo_ = _mm256_permute2x128_si256((wm8), (wm4), 0x21); \
        const __m256i wm7_ = _mm256_alignr_epi8(wm8_hi_wm4_lo_, (wm8), 8); \
        const __m256i base_ = _mm256_add_epi64(_mm256_add_epi64((wm16), s0_), wm7_); \
        const __m128i w_m2_m1_ = _mm256_extracti128_si256((wm4), 1); \
        const __m128i lo_new_ = _mm_add_epi64(_mm256_castsi256_si128(base_), SHA512_SIGMA1_128(w_m2_m1_)); \
        const __m128i hi_new_ = _mm_add_epi64(_mm256_extracti128_si256(base_, 1), SHA512_SIGMA1_128(lo_new_)); \
        (wm16) = _mm256_set_m128i(hi_new_, lo_new_); \
        _mm256_store_si256(reinterpret_cast<__m256i*>(wk + ((idx) & 15)), \
            _mm256_add_epi64((wm16), _mm256_loadu_si256(reinterpret_cast<const __m256i*>(K512.data() + (idx))))); \
    } while (0)
#define SHA512_RND_AVX2(ra, rb, rc, rd, re, rf, rg, rh, wki) do { \
        const std::uint64_t s1_ = std::rotr((re), 14) ^ std::rotr((re), 18) ^ std::rotr((re), 41); \
        const std::uint64_t ch_ = ((re) & (rf)) ^ ((~(re)) & (rg)); \
        const std::uint64_t t1_ = (rh) + s1_ + ch_ + (wki); \
        const std::uint64_t s0_ = std::rotr((ra), 28) ^ std::rotr((ra), 34) ^ std::rotr((ra), 39); \
        const std::uint64_t maj_ = ((ra) & (rb)) ^ ((ra) & (rc)) ^ ((rb) & (rc)); \
        (rd) += t1_; \
        (rh) = t1_ + s0_ + maj_; \
    } while (0)

    const __m256i bswap64 = _mm256_set_epi8(
        8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7,
        8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);

    alignas(32) std::uint64_t wk[16];
    for (std::size_t bi = 0; bi < nblocks; ++bi, blk += 128) {
        __m256i w0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 0)), bswap64);
        __m256i w1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 32)), bswap64);
        __m256i w2 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 64)), bswap64);
        __m256i w3 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(blk + 96)), bswap64);

        _mm256_store_si256(reinterpret_cast<__m256i*>(wk + 0),  _mm256_add_epi64(w0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(K512.data() + 0))));
        _mm256_store_si256(reinterpret_cast<__m256i*>(wk + 4),  _mm256_add_epi64(w1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(K512.data() + 4))));
        _mm256_store_si256(reinterpret_cast<__m256i*>(wk + 8),  _mm256_add_epi64(w2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(K512.data() + 8))));
        _mm256_store_si256(reinterpret_cast<__m256i*>(wk + 12), _mm256_add_epi64(w3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(K512.data() + 12))));

        auto [a, b, c, d, e, f, g, h] = st;
        // The integer rounds and vector schedule are independent. Consume
        // four words from the ring before writing the next four W + K sums.
        for (std::size_t r = 0; r < 64; r += 16) {
            SHA512_RND_AVX2(a, b, c, d, e, f, g, h, wk[0]);
            SHA512_RND_AVX2(h, a, b, c, d, e, f, g, wk[1]);
            SHA512_RND_AVX2(g, h, a, b, c, d, e, f, wk[2]);
            SHA512_RND_AVX2(f, g, h, a, b, c, d, e, wk[3]);
            SHA512_SCHED4_AVX2(w0, w1, w2, w3, r + 16);
            SHA512_RND_AVX2(e, f, g, h, a, b, c, d, wk[4]);
            SHA512_RND_AVX2(d, e, f, g, h, a, b, c, wk[5]);
            SHA512_RND_AVX2(c, d, e, f, g, h, a, b, wk[6]);
            SHA512_RND_AVX2(b, c, d, e, f, g, h, a, wk[7]);
            SHA512_SCHED4_AVX2(w1, w2, w3, w0, r + 20);
            SHA512_RND_AVX2(a, b, c, d, e, f, g, h, wk[8]);
            SHA512_RND_AVX2(h, a, b, c, d, e, f, g, wk[9]);
            SHA512_RND_AVX2(g, h, a, b, c, d, e, f, wk[10]);
            SHA512_RND_AVX2(f, g, h, a, b, c, d, e, wk[11]);
            SHA512_SCHED4_AVX2(w2, w3, w0, w1, r + 24);
            SHA512_RND_AVX2(e, f, g, h, a, b, c, d, wk[12]);
            SHA512_RND_AVX2(d, e, f, g, h, a, b, c, wk[13]);
            SHA512_RND_AVX2(c, d, e, f, g, h, a, b, wk[14]);
            SHA512_RND_AVX2(b, c, d, e, f, g, h, a, wk[15]);
            SHA512_SCHED4_AVX2(w3, w0, w1, w2, r + 28);
        }
        for (std::size_t r = 0; r < 16; r += 8) {
            SHA512_RND_AVX2(a, b, c, d, e, f, g, h, wk[r + 0]);
            SHA512_RND_AVX2(h, a, b, c, d, e, f, g, wk[r + 1]);
            SHA512_RND_AVX2(g, h, a, b, c, d, e, f, wk[r + 2]);
            SHA512_RND_AVX2(f, g, h, a, b, c, d, e, wk[r + 3]);
            SHA512_RND_AVX2(e, f, g, h, a, b, c, d, wk[r + 4]);
            SHA512_RND_AVX2(d, e, f, g, h, a, b, c, wk[r + 5]);
            SHA512_RND_AVX2(c, d, e, f, g, h, a, b, wk[r + 6]);
            SHA512_RND_AVX2(b, c, d, e, f, g, h, a, wk[r + 7]);
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
#undef SHA512_RND_AVX2
#undef SHA512_SCHED4_AVX2
#undef SHA512_SIGMA1_128
#undef SHA512_ROTR64_AVX2
}
#endif

void sha512_compress_blocks(std::array<std::uint64_t, 8>& st, const std::uint8_t* blk, std::size_t nblocks) noexcept {
    if (nblocks == 0) return;
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA512)
    fsus_sha512_blocks_arm64(st.data(), blk, nblocks);
    return;
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    if (arm64_has_sha512()) {
        fsus_sha512_blocks_arm64(st.data(), blk, nblocks);
        return;
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
    static const bool has_avx2_bmi2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("bmi2");
    if (has_avx2_bmi2) {
        sha512_compress_blocks_avx2(st, blk, nblocks);
        return;
    }
#endif
    for (std::size_t bi = 0; bi < nblocks; ++bi, blk += 128) {
        std::uint64_t w[80];
        for (int i = 0; i < 16; ++i) w[i] = read_u64_be(blk + i * 8);
        for (int i = 16; i < 80; ++i) {
            std::uint64_t s0 = std::rotr(w[i - 15], 1) ^ std::rotr(w[i - 15], 8) ^ (w[i - 15] >> 7);
            std::uint64_t s1 = std::rotr(w[i - 2], 19) ^ std::rotr(w[i - 2], 61) ^ (w[i - 2] >> 6);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        auto [a, b, c, d, e, f, g, h] = st;
        for (int i = 0; i < 80; ++i) {
            std::uint64_t S1 = std::rotr(e, 14) ^ std::rotr(e, 18) ^ std::rotr(e, 41);
            std::uint64_t ch = (e & f) ^ ((~e) & g);
            std::uint64_t t1 = h + S1 + ch + K512[static_cast<std::size_t>(i)] + w[i];
            std::uint64_t S0 = std::rotr(a, 28) ^ std::rotr(a, 34) ^ std::rotr(a, 39);
            std::uint64_t maj = (a & b) ^ (a & c) ^ (b & c);
            std::uint64_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        st[0] += a; st[1] += b; st[2] += c; st[3] += d;
        st[4] += e; st[5] += f; st[6] += g; st[7] += h;
    }
}

inline void sha512_compress(std::array<std::uint64_t, 8>& st, const std::uint8_t* blk) noexcept {
    sha512_compress_blocks(st, blk, 1);
}

} // namespace

void Sha256::reset() noexcept {
    state_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
              0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    total_bytes_ = 0;
    buf_len_ = 0;
}

void Sha256::update(std::span<const std::uint8_t> data) noexcept {
    if (data.empty()) return;
    total_bytes_ += data.size();
    std::size_t off = 0;
    if (buf_len_ > 0) {
        std::size_t take = std::min<std::size_t>(64 - buf_len_, data.size());
        std::memcpy(block_.data() + buf_len_, data.data(), take);
        buf_len_ += take;
        off += take;
        if (buf_len_ == 64) {
            sha256_compress(state_, block_.data());
            buf_len_ = 0;
        }
    }
    const std::size_t full_blocks = (data.size() - off) >> 6;
    if (full_blocks > 0) {
        sha256_compress_blocks(state_, data.data() + off, full_blocks);
        off += full_blocks << 6;
    }
    if (off < data.size()) {
        buf_len_ = data.size() - off;
        std::memcpy(block_.data(), data.data() + off, buf_len_);
    }
}

std::array<std::uint8_t, 32> Sha256::finalize() noexcept {
    const std::uint64_t bit_len = total_bytes_ * 8ULL;
    block_[buf_len_++] = 0x80u;
    if (buf_len_ > 56) {
        std::memset(block_.data() + buf_len_, 0, 64 - buf_len_);
        sha256_compress(state_, block_.data());
        buf_len_ = 0;
    }
    std::memset(block_.data() + buf_len_, 0, 56 - buf_len_);
    write_u64_be(block_.data() + 56, bit_len);
    sha256_compress(state_, block_.data());

    std::array<std::uint8_t, 32> out{};
    for (int i = 0; i < 8; ++i) write_u32_be(out.data() + i * 4, state_[static_cast<std::size_t>(i)]);
    reset();
    return out;
}

std::array<std::uint8_t, 32> Sha256::hash(std::span<const std::uint8_t> data) noexcept {
    Sha256 h;
    h.update(data);
    return h.finalize();
}

void Sha512::reset() noexcept {
    state_ = {0x6a09e667f3bcc908ULL, 0xbb67ae8584caa73bULL, 0x3c6ef372fe94f82bULL, 0xa54ff53a5f1d36f1ULL,
              0x510e527fade682d1ULL, 0x9b05688c2b3e6c1fULL, 0x1f83d9abfb41bd6bULL, 0x5be0cd19137e2179ULL};
    total_lo_ = 0;
    total_hi_ = 0;
    buf_len_ = 0;
}

void Sha512::update(std::span<const std::uint8_t> data) noexcept {
    if (data.empty()) return;
    std::uint64_t old = total_lo_;
    total_lo_ += data.size();
    if (total_lo_ < old) ++total_hi_;
    std::size_t off = 0;
    if (buf_len_ > 0) {
        std::size_t take = std::min<std::size_t>(128 - buf_len_, data.size());
        std::memcpy(block_.data() + buf_len_, data.data(), take);
        buf_len_ += take;
        off += take;
        if (buf_len_ == 128) {
            sha512_compress(state_, block_.data());
            buf_len_ = 0;
        }
    }
    const std::size_t full_blocks = (data.size() - off) >> 7;
    if (full_blocks > 0) {
        sha512_compress_blocks(state_, data.data() + off, full_blocks);
        off += full_blocks << 7;
    }
    if (off < data.size()) {
        buf_len_ = data.size() - off;
        std::memcpy(block_.data(), data.data() + off, buf_len_);
    }
}

std::array<std::uint8_t, 64> Sha512::finalize() noexcept {
    std::uint64_t bits_hi = (total_hi_ << 3) | (total_lo_ >> 61);
    std::uint64_t bits_lo = total_lo_ << 3;
    block_[buf_len_++] = 0x80u;
    if (buf_len_ > 112) {
        std::memset(block_.data() + buf_len_, 0, 128 - buf_len_);
        sha512_compress(state_, block_.data());
        buf_len_ = 0;
    }
    std::memset(block_.data() + buf_len_, 0, 112 - buf_len_);
    write_u64_be(block_.data() + 112, bits_hi);
    write_u64_be(block_.data() + 120, bits_lo);
    sha512_compress(state_, block_.data());

    std::array<std::uint8_t, 64> out{};
    for (int i = 0; i < 8; ++i) write_u64_be(out.data() + i * 8, state_[static_cast<std::size_t>(i)]);
    reset();
    return out;
}

std::array<std::uint8_t, 64> Sha512::hash(std::span<const std::uint8_t> data) noexcept {
    Sha512 h;
    h.update(data);
    return h.finalize();
}

void Sha384::reset() noexcept {
    state_ = {0xcbbb9d5dc1059ed8ULL, 0x629a292a367cd507ULL, 0x9159015a3070dd17ULL, 0x152fecd8f70e5939ULL,
              0x67332667ffc00b31ULL, 0x8eb44a8768581511ULL, 0xdb0c2e0d64f98fa7ULL, 0x47b5481dbefa4fa4ULL};
    total_lo_ = 0;
    total_hi_ = 0;
    buf_len_ = 0;
}

void Sha384::update(std::span<const std::uint8_t> data) noexcept {
    if (data.empty()) return;
    std::uint64_t old = total_lo_;
    total_lo_ += data.size();
    if (total_lo_ < old) ++total_hi_;
    std::size_t off = 0;
    if (buf_len_ > 0) {
        std::size_t take = std::min<std::size_t>(128 - buf_len_, data.size());
        std::memcpy(block_.data() + buf_len_, data.data(), take);
        buf_len_ += take;
        off += take;
        if (buf_len_ == 128) {
            sha512_compress(state_, block_.data());
            buf_len_ = 0;
        }
    }
    const std::size_t full_blocks = (data.size() - off) >> 7;
    if (full_blocks > 0) {
        sha512_compress_blocks(state_, data.data() + off, full_blocks);
        off += full_blocks << 7;
    }
    if (off < data.size()) {
        buf_len_ = data.size() - off;
        std::memcpy(block_.data(), data.data() + off, buf_len_);
    }
}

std::array<std::uint8_t, 48> Sha384::finalize() noexcept {
    std::uint64_t bits_hi = (total_hi_ << 3) | (total_lo_ >> 61);
    std::uint64_t bits_lo = total_lo_ << 3;
    block_[buf_len_++] = 0x80u;
    if (buf_len_ > 112) {
        std::memset(block_.data() + buf_len_, 0, 128 - buf_len_);
        sha512_compress(state_, block_.data());
        buf_len_ = 0;
    }
    std::memset(block_.data() + buf_len_, 0, 112 - buf_len_);
    write_u64_be(block_.data() + 112, bits_hi);
    write_u64_be(block_.data() + 120, bits_lo);
    sha512_compress(state_, block_.data());

    std::array<std::uint8_t, 48> out{};
    for (int i = 0; i < 6; ++i) write_u64_be(out.data() + i * 8, state_[static_cast<std::size_t>(i)]);
    reset();
    return out;
}

std::array<std::uint8_t, 48> Sha384::hash(std::span<const std::uint8_t> data) noexcept {
    Sha384 h;
    h.update(data);
    return h.finalize();
}

namespace {

struct Sha1State {
    std::uint32_t h0 = 0x67452301u, h1 = 0xEFCDAB89u, h2 = 0x98BADCFEu, h3 = 0x10325476u, h4 = 0xC3D2E1F0u;
    std::array<std::uint8_t, 64> buf{};
    std::size_t buf_len = 0;
    std::uint64_t total_bytes = 0;

    void compress(const std::uint8_t* blk) noexcept {
        std::uint32_t w[80];
        for (int i = 0; i < 16; ++i) w[i] = read_u32_be(blk + i * 4);
        for (int i = 16; i < 80; ++i) w[i] = std::rotl(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        std::uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            std::uint32_t f = 0, k = 0;
            if (i < 20) { f = (b & c) | ((~b) & d); k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d; k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d); k = 0x8F1BBCDCu; }
            else { f = b ^ c ^ d; k = 0xCA62C1D6u; }
            std::uint32_t t = std::rotl(a, 5) + f + e + k + w[i];
            e = d; d = c; c = std::rotl(b, 30); b = a; a = t;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }

    void update(std::span<const std::uint8_t> data) noexcept {
        total_bytes += data.size();
        const std::uint8_t* p = data.data();
        std::size_t len = data.size();
        if (buf_len > 0) {
            const std::size_t take = std::min(len, 64 - buf_len);
            std::memcpy(buf.data() + buf_len, p, take);
            buf_len += take;
            p += take;
            len -= take;
            if (buf_len == 64) {
                compress(buf.data());
                buf_len = 0;
            }
        }
        while (len >= 64) {
            compress(p);
            p += 64;
            len -= 64;
        }
        if (len > 0) {
            std::memcpy(buf.data(), p, len);
            buf_len = len;
        }
    }

    [[nodiscard]] std::array<std::uint8_t, 20> finalize() noexcept {
        buf[buf_len++] = 0x80u;
        if (buf_len > 56) {
            std::memset(buf.data() + buf_len, 0, 64 - buf_len);
            compress(buf.data());
            buf_len = 0;
        }
        std::memset(buf.data() + buf_len, 0, 56 - buf_len);
        write_u64_be(buf.data() + 56, total_bytes * 8ULL);
        compress(buf.data());
        std::array<std::uint8_t, 20> out{};
        write_u32_be(out.data() + 0, h0);
        write_u32_be(out.data() + 4, h1);
        write_u32_be(out.data() + 8, h2);
        write_u32_be(out.data() + 12, h3);
        write_u32_be(out.data() + 16, h4);
        return out;
    }
};

} // namespace

std::array<std::uint8_t, 20> sha1(std::span<const std::uint8_t> data) noexcept {
    Sha1State st;
    st.update(data);
    return st.finalize();
}

std::array<std::uint8_t, 20> hmac_sha1(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept {
    std::array<std::uint8_t, 64> kpad{};
    if (key.size() > 64) {
        auto hk = sha1(key);
        std::memcpy(kpad.data(), hk.data(), hk.size());
    } else if (!key.empty()) {
        std::memcpy(kpad.data(), key.data(), key.size());
    }
    std::array<std::uint8_t, 64> ipad{};
    std::array<std::uint8_t, 84> outer{};
    for (std::size_t i = 0; i < 64; ++i) {
        ipad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x36u);
        outer[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x5Cu);
    }
    Sha1State inner_st;
    inner_st.update(ipad);
    if (!msg.empty()) inner_st.update(msg);
    auto ih = inner_st.finalize();
    std::memcpy(outer.data() + 64, ih.data(), 20);
    return sha1(outer);
}

std::array<std::uint8_t, 32> hmac_sha256(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept {
    std::array<std::uint8_t, 64> kpad{};
    if (key.size() > 64) {
        auto hk = Sha256::hash(key);
        std::memcpy(kpad.data(), hk.data(), hk.size());
    } else if (!key.empty()) {
        std::memcpy(kpad.data(), key.data(), key.size());
    }
    std::array<std::uint8_t, 64> ipad{}, opad{};
    for (std::size_t i = 0; i < 64; ++i) {
        ipad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x36u);
        opad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x5Cu);
    }
    Sha256 inner;
    inner.update(ipad);
    inner.update(msg);
    auto ih = inner.finalize();

    Sha256 outer;
    outer.update(opad);
    outer.update(ih);
    return outer.finalize();
}

std::array<std::uint8_t, 48> hmac_sha384(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept {
    std::array<std::uint8_t, 128> kpad{};
    if (key.size() > 128) {
        auto hk = Sha384::hash(key);
        std::memcpy(kpad.data(), hk.data(), hk.size());
    } else if (!key.empty()) {
        std::memcpy(kpad.data(), key.data(), key.size());
    }
    std::array<std::uint8_t, 128> ipad{}, opad{};
    for (std::size_t i = 0; i < 128; ++i) {
        ipad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x36u);
        opad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x5Cu);
    }
    Sha384 inner;
    inner.update(ipad);
    inner.update(msg);
    auto ih = inner.finalize();

    Sha384 outer;
    outer.update(opad);
    outer.update(ih);
    auto out = outer.finalize();
    sec::secure_zero(kpad);
    sec::secure_zero(ipad);
    sec::secure_zero(opad);
    sec::secure_zero(ih);
    return out;
}

std::array<std::uint8_t, 64> hmac_sha512(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept {
    std::array<std::uint8_t, 128> kpad{};
    if (key.size() > 128) {
        auto hk = Sha512::hash(key);
        std::memcpy(kpad.data(), hk.data(), hk.size());
    } else if (!key.empty()) {
        std::memcpy(kpad.data(), key.data(), key.size());
    }
    std::array<std::uint8_t, 128> ipad{}, opad{};
    for (std::size_t i = 0; i < 128; ++i) {
        ipad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x36u);
        opad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x5Cu);
    }
    Sha512 inner;
    inner.update(ipad);
    inner.update(msg);
    auto ih = inner.finalize();

    Sha512 outer;
    outer.update(opad);
    outer.update(ih);
    return outer.finalize();
}

std::array<std::uint8_t, 32> pbkdf2_hmac_sha256(
    std::span<const std::uint8_t> password,
    std::span<const std::uint8_t> salt,
    std::uint32_t iterations) {
    // Pre-hash ipad/opad states ONCE outside the loop (eliminates 50% of SHA-256 compressions + all loop heap allocs)
    std::array<std::uint8_t, 64> kpad{};
    if (password.size() > 64) {
        auto hk = Sha256::hash(password);
        std::memcpy(kpad.data(), hk.data(), hk.size());
    } else if (!password.empty()) {
        std::memcpy(kpad.data(), password.data(), password.size());
    }
    std::array<std::uint8_t, 64> ipad{}, opad{};
    for (std::size_t i = 0; i < 64; ++i) {
        ipad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x36u);
        opad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x5Cu);
    }
    Sha256 ipad_base;
    ipad_base.update(ipad);
    Sha256 opad_base;
    opad_base.update(opad);

    std::array<std::uint8_t, 4> block_idx{};
    write_u32_be(block_idx.data(), 1u);

    auto fast_hmac = [&](std::span<const std::uint8_t> msg) noexcept -> std::array<std::uint8_t, 32> {
        Sha256 inner = ipad_base;
        inner.update(msg);
        auto ih = inner.finalize();
        Sha256 outer = opad_base;
        outer.update(ih);
        return outer.finalize();
    };

    Sha256 first_in = ipad_base;
    if (!salt.empty()) first_in.update(salt);
    first_in.update(block_idx);
    auto first_ih = first_in.finalize();
    Sha256 first_out = opad_base;
    first_out.update(first_ih);
    auto u = first_out.finalize();

    auto out = u;
    for (std::uint32_t iter = 2; iter <= iterations; ++iter) {
        u = fast_hmac(u);
        for (std::size_t i = 0; i < 32; ++i) out[i] ^= u[i];
    }
    return out;
}

std::array<std::uint8_t, 32> hkdf_extract_sha256(
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> ikm) noexcept {
    static constexpr std::array<std::uint8_t, 32> zeros{};
    return hmac_sha256(salt.empty() ? std::span<const std::uint8_t>(zeros) : salt, ikm);
}

// Fast reusable 32-byte-key HMAC-SHA256 context (used in RFC 6979 & HKDF-Expand).
// Pre-compresses ipad & opad blocks once so repeated MACs with the same key take 50% fewer compressions.
namespace {

constexpr std::array<std::uint32_t, 8> kSha256Iv = {
    0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
    0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
};

struct HmacSha256Key32 {
    std::array<std::uint32_t, 8> ipad_st{};
    std::array<std::uint32_t, 8> opad_st{};

    inline void init(std::span<const std::uint8_t, 32> key) noexcept {
        alignas(16) std::uint8_t ipad[64];
        alignas(16) std::uint8_t opad[64];
        for (std::size_t i = 0; i < 32; ++i) {
            ipad[i] = static_cast<std::uint8_t>(key[i] ^ 0x36u);
            opad[i] = static_cast<std::uint8_t>(key[i] ^ 0x5Cu);
        }
        std::memset(ipad + 32, 0x36, 32);
        std::memset(opad + 32, 0x5C, 32);
        ipad_st = kSha256Iv;
        opad_st = kSha256Iv;
        sha256_compress(ipad_st, ipad);
        sha256_compress(opad_st, opad);
    }

    static const HmacSha256Key32& zero_key() noexcept {
        static const HmacSha256Key32 ctx = []() noexcept {
            HmacSha256Key32 c{};
            static constexpr std::array<std::uint8_t, 32> zeros{};
            c.init(zeros);
            return c;
        }();
        return ctx;
    }

    // Specialized 1-block inner + 1-block outer MAC for 32-byte messages (RFC 6979 v = HMAC(K, v)).
    [[nodiscard]] inline std::array<std::uint8_t, 32> mac32(std::span<const std::uint8_t, 32> msg) const noexcept {
        alignas(16) std::uint8_t blk[64]{};
        std::memcpy(blk, msg.data(), 32);
        blk[32] = 0x80u;
        write_u64_be(blk + 56, 768ULL); // (64 + 32) * 8 bits
        auto st = ipad_st;
        sha256_compress(st, blk);
        for (int i = 0; i < 8; ++i) write_u32_be(blk + i * 4, st[static_cast<std::size_t>(i)]);
        st = opad_st;
        sha256_compress(st, blk);
        std::array<std::uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) write_u32_be(out.data() + i * 4, st[static_cast<std::size_t>(i)]);
        return out;
    }

    [[nodiscard]] inline std::array<std::uint8_t, 32> mac_span(std::span<const std::uint8_t> msg) const noexcept {
        auto st = ipad_st;
        const std::size_t full_blocks = msg.size() >> 6;
        if (full_blocks > 0) sha256_compress_blocks(st, msg.data(), full_blocks);
        const std::size_t off = full_blocks << 6;
        const std::size_t rem = msg.size() - off;
        alignas(16) std::uint8_t blk[64]{};
        if (rem > 0) std::memcpy(blk, msg.data() + off, rem);
        blk[rem] = 0x80u;
        if (rem + 1 > 56) {
            sha256_compress(st, blk);
            std::memset(blk, 0, 56);
        }
        write_u64_be(blk + 56, (64ULL + msg.size()) * 8ULL);
        sha256_compress(st, blk);

        alignas(16) std::uint8_t oblk[64]{};
        for (int i = 0; i < 8; ++i) write_u32_be(oblk + i * 4, st[static_cast<std::size_t>(i)]);
        oblk[32] = 0x80u;
        write_u64_be(oblk + 56, 768ULL);
        st = opad_st;
        sha256_compress(st, oblk);
        std::array<std::uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) write_u32_be(out.data() + i * 4, st[static_cast<std::size_t>(i)]);
        return out;
    }
};

} // namespace

void hkdf_expand_sha256(
    std::span<const std::uint8_t, 32> prk,
    std::span<const std::uint8_t> info,
    std::span<std::uint8_t> out) noexcept {
    if (out.empty()) return;
    HmacSha256Key32 key_ctx;
    key_ctx.init(prk);
    std::array<std::uint8_t, 32> t{};
    std::array<std::uint8_t, 640> stack_msg{};
    std::size_t pos = 0;
    std::uint8_t counter = 1;
    while (pos < out.size()) {
        const std::size_t prev_len = (counter > 1) ? 32u : 0u;
        const std::size_t msg_len = prev_len + info.size() + 1;
        if (msg_len <= stack_msg.size()) {
            if (prev_len > 0) std::memcpy(stack_msg.data(), t.data(), 32);
            if (!info.empty()) std::memcpy(stack_msg.data() + prev_len, info.data(), info.size());
            stack_msg[prev_len + info.size()] = counter++;
            t = key_ctx.mac_span(std::span<const std::uint8_t>(stack_msg.data(), msg_len));
        } else {
            // Fallback for unusually large info spans
            std::array<std::uint8_t, 64> kpad{};
            std::memcpy(kpad.data(), prk.data(), 32);
            std::array<std::uint8_t, 64> ipad{}, opad{};
            for (std::size_t i = 0; i < 64; ++i) {
                ipad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x36u);
                opad[i] = static_cast<std::uint8_t>(kpad[i] ^ 0x5Cu);
            }
            Sha256 inner;
            inner.update(ipad);
            if (prev_len > 0) inner.update(t);
            if (!info.empty()) inner.update(info);
            const std::uint8_t c = counter++;
            inner.update(std::span<const std::uint8_t>(&c, 1));
            auto ih = inner.finalize();
            Sha256 outer;
            outer.update(opad);
            outer.update(ih);
            t = outer.finalize();
        }
        const std::size_t take = std::min<std::size_t>(32, out.size() - pos);
        std::memcpy(out.data() + pos, t.data(), take);
        pos += take;
    }
}

void hkdf_expand_label_sha256(
    std::span<const std::uint8_t, 32> secret,
    std::string_view label,
    std::span<const std::uint8_t> context,
    std::span<std::uint8_t> out) noexcept {
    // RFC 8446 §7.1 HkdfLabel: uint16 length || opaque label<7..255> ("tls13 " + label) || opaque context<0..255>
    const std::size_t full_label_len = 6 + label.size();
    if (full_label_len > 255 || context.size() > 255 || out.size() > 65535) return;
    std::array<std::uint8_t, 520> hkdf_label{};
    std::size_t n = 0;
    write_u16_be(hkdf_label.data(), static_cast<std::uint16_t>(out.size()));
    n += 2;
    hkdf_label[n++] = static_cast<std::uint8_t>(full_label_len);
    std::memcpy(hkdf_label.data() + n, "tls13 ", 6);
    n += 6;
    if (!label.empty()) {
        std::memcpy(hkdf_label.data() + n, label.data(), label.size());
        n += label.size();
    }
    hkdf_label[n++] = static_cast<std::uint8_t>(context.size());
    if (!context.empty()) {
        std::memcpy(hkdf_label.data() + n, context.data(), context.size());
        n += context.size();
    }
    hkdf_expand_sha256(secret, std::span<const std::uint8_t>(hkdf_label.data(), n), out);
}

std::vector<std::uint8_t> hkdf_sha384(
    std::span<const std::uint8_t> ikm,
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> info,
    std::size_t length) {
    auto prk = hkdf_extract_sha384(salt, ikm);
    std::vector<std::uint8_t> out(length);
    if (length > 0) hkdf_expand_sha384(prk, info, out);
    sec::secure_zero(prk);
    return out;
}

std::array<std::uint8_t, 48> hkdf_extract_sha384(
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> ikm) noexcept {
    static constexpr std::array<std::uint8_t, 48> zeros{};
    return hmac_sha384(salt.empty() ? std::span<const std::uint8_t>(zeros) : salt, ikm);
}

void hkdf_expand_sha384(
    std::span<const std::uint8_t, 48> prk,
    std::span<const std::uint8_t> info,
    std::span<std::uint8_t> out) noexcept {
    if (out.empty()) return;
    // Pre-compress ipad/opad states ONCE outside the loop (50% fewer SHA-384 compressions + zeroized on exit)
    static constexpr std::array<std::uint64_t, 8> kSha384Iv = {
        0xcbbb9d5dc1059ed8ULL, 0x629a292a367cd507ULL, 0x9159015a3070dd17ULL, 0x152fecd8f70e5939ULL,
        0x67332667ffc00b31ULL, 0x8eb44a8768581511ULL, 0xdb0c2e0d64f98fa7ULL, 0x47b5481dbefa4fa4ULL,
    };
    alignas(16) std::array<std::uint8_t, 128> ipad{}, opad{};
    for (std::size_t i = 0; i < 48; ++i) {
        ipad[i] = static_cast<std::uint8_t>(prk[i] ^ 0x36u);
        opad[i] = static_cast<std::uint8_t>(prk[i] ^ 0x5Cu);
    }
    std::memset(ipad.data() + 48, 0x36, 80);
    std::memset(opad.data() + 48, 0x5C, 80);
    std::array<std::uint64_t, 8> ipad_st = kSha384Iv;
    std::array<std::uint64_t, 8> opad_st = kSha384Iv;
    sha512_compress(ipad_st, ipad.data());
    sha512_compress(opad_st, opad.data());
    sec::secure_zero(ipad);
    sec::secure_zero(opad);

    auto fast_mac = [&](std::span<const std::uint8_t> msg) noexcept -> std::array<std::uint8_t, 48> {
        auto st = ipad_st;
        const std::size_t full_blocks = msg.size() >> 7;
        if (full_blocks > 0) sha512_compress_blocks(st, msg.data(), full_blocks);
        const std::size_t off = full_blocks << 7;
        const std::size_t rem = msg.size() - off;
        alignas(16) std::uint8_t blk[128]{};
        if (rem > 0) std::memcpy(blk, msg.data() + off, rem);
        blk[rem] = 0x80u;
        if (rem + 1 > 112) {
            sha512_compress(st, blk);
            std::memset(blk, 0, 112);
        }
        const std::uint64_t total_bytes = 128ULL + msg.size();
        write_u64_be(blk + 112, total_bytes >> 61);
        write_u64_be(blk + 120, total_bytes << 3);
        sha512_compress(st, blk);

        alignas(16) std::uint8_t oblk[128]{};
        for (int i = 0; i < 6; ++i) write_u64_be(oblk + i * 8, st[static_cast<std::size_t>(i)]);
        oblk[48] = 0x80u;
        write_u64_be(oblk + 112, 0ULL);
        write_u64_be(oblk + 120, (128ULL + 48ULL) * 8ULL);
        st = opad_st;
        sha512_compress(st, oblk);
        std::array<std::uint8_t, 48> dig{};
        for (int i = 0; i < 6; ++i) write_u64_be(dig.data() + i * 8, st[static_cast<std::size_t>(i)]);
        sec::secure_zero(blk, sizeof(blk));
        sec::secure_zero(oblk, sizeof(oblk));
        sec::secure_zero(st.data(), sizeof(st));
        return dig;
    };

    std::array<std::uint8_t, 48> t{};
    std::array<std::uint8_t, 640> stack_msg{};
    std::size_t pos = 0;
    std::uint8_t counter = 1;
    while (pos < out.size()) {
        const std::size_t prev_len = (counter > 1) ? 48u : 0u;
        const std::size_t msg_len = prev_len + info.size() + 1;
        if (msg_len <= stack_msg.size()) {
            if (prev_len > 0) std::memcpy(stack_msg.data(), t.data(), 48);
            if (!info.empty()) std::memcpy(stack_msg.data() + prev_len, info.data(), info.size());
            stack_msg[prev_len + info.size()] = counter++;
            t = fast_mac(std::span<const std::uint8_t>(stack_msg.data(), msg_len));
        } else {
            auto st = ipad_st;
            std::array<std::uint8_t, 128> blk{};
            std::size_t blen = 0;
            auto feed = [&](std::span<const std::uint8_t> sp) noexcept {
                std::size_t o = 0;
                if (blen > 0) {
                    const std::size_t tk = std::min(128 - blen, sp.size());
                    std::memcpy(blk.data() + blen, sp.data(), tk);
                    blen += tk; o += tk;
                    if (blen == 128) { sha512_compress(st, blk.data()); blen = 0; }
                }
                const std::size_t fb = (sp.size() - o) >> 7;
                if (fb > 0) { sha512_compress_blocks(st, sp.data() + o, fb); o += fb << 7; }
                if (o < sp.size()) { blen = sp.size() - o; std::memcpy(blk.data(), sp.data() + o, blen); }
            };
            if (prev_len > 0) feed(t);
            if (!info.empty()) feed(info);
            const std::uint8_t c = counter++;
            feed(std::span<const std::uint8_t>(&c, 1));
            blk[blen++] = 0x80u;
            if (blen > 112) { std::memset(blk.data() + blen, 0, 128 - blen); sha512_compress(st, blk.data()); blen = 0; }
            std::memset(blk.data() + blen, 0, 112 - blen);
            const std::uint64_t total_bytes = 128ULL + msg_len;
            write_u64_be(blk.data() + 112, total_bytes >> 61);
            write_u64_be(blk.data() + 120, total_bytes << 3);
            sha512_compress(st, blk.data());

            alignas(16) std::uint8_t oblk[128]{};
            for (int i = 0; i < 6; ++i) write_u64_be(oblk + i * 8, st[static_cast<std::size_t>(i)]);
            oblk[48] = 0x80u;
            write_u64_be(oblk + 120, (128ULL + 48ULL) * 8ULL);
            st = opad_st;
            sha512_compress(st, oblk);
            for (int i = 0; i < 6; ++i) write_u64_be(t.data() + i * 8, st[static_cast<std::size_t>(i)]);
            sec::secure_zero(blk);
            sec::secure_zero(oblk, sizeof(oblk));
            sec::secure_zero(st.data(), sizeof(st));
        }
        const std::size_t take = std::min<std::size_t>(48, out.size() - pos);
        std::memcpy(out.data() + pos, t.data(), take);
        pos += take;
    }
    sec::secure_zero(t);
    sec::secure_zero(stack_msg);
    sec::secure_zero(ipad_st.data(), sizeof(ipad_st));
    sec::secure_zero(opad_st.data(), sizeof(opad_st));
}

void hkdf_expand_label_sha384(
    std::span<const std::uint8_t, 48> secret,
    std::string_view label,
    std::span<const std::uint8_t> context,
    std::span<std::uint8_t> out) noexcept {
    const std::size_t full_label_len = 6 + label.size();
    if (full_label_len > 255 || context.size() > 255 || out.size() > 65535) return;
    std::array<std::uint8_t, 520> hkdf_label{};
    std::size_t n = 0;
    write_u16_be(hkdf_label.data(), static_cast<std::uint16_t>(out.size()));
    n += 2;
    hkdf_label[n++] = static_cast<std::uint8_t>(full_label_len);
    std::memcpy(hkdf_label.data() + n, "tls13 ", 6);
    n += 6;
    if (!label.empty()) {
        std::memcpy(hkdf_label.data() + n, label.data(), label.size());
        n += label.size();
    }
    hkdf_label[n++] = static_cast<std::uint8_t>(context.size());
    if (!context.empty()) {
        std::memcpy(hkdf_label.data() + n, context.data(), context.size());
        n += context.size();
    }
    hkdf_expand_sha384(secret, std::span<const std::uint8_t>(hkdf_label.data(), n), out);
}

std::vector<std::uint8_t> hkdf_sha256(
    std::span<const std::uint8_t> ikm,
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> info,
    std::size_t length) {
    auto prk = hkdf_extract_sha256(salt, ikm);
    std::vector<std::uint8_t> okm(length);
    hkdf_expand_sha256(prk, info, okm);
    return okm;
}

// ============================================================================
// AES-256-GCM (NIST SP 800-38D):
// - ARM64 CE: hardware AESE key schedule + 4-block (64B) stitched AES-256-CTR
//   + 100% pure-NEON 4-way aggregated Karatsuba PMULL GHASH (1 reduction/64B,
//   zero SIMD<->GPR fmov bounces, single memory pass on seal)
// - x86_64 AES-NI + PCLMULQDQ + SSSE3: hardware AESKEYGENASSIST + 4-block stitched CTR
//   + 4-way aggregated Karatsuba Montgomery PCLMULQDQ GHASH (1 reduction/64B)
// - Software fallback with four-block bit-sliced AES and polynomial GHASH
// ============================================================================
namespace {

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AES__) && defined(__PCLMUL__) && defined(__SSSE3__)
#define FSUS_X86_AES_GCM 1
#endif

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)

struct AesGcmArm64View {
    const uint8x16_t* rk;
    const uint64x2_t* hp; // hp[0..7] = H^1..H^8, hp[8..15] = H^1x..H^8x
    std::uint8_t rounds;

    [[maybe_unused]] static inline uint32_t subword_hw(std::uint32_t w) noexcept {
        uint8x16_t v = vreinterpretq_u8_u32(vdupq_n_u32(w));
        return vgetq_lane_u32(vreinterpretq_u32_u8(vaeseq_u8(v, vdupq_n_u8(0))), 0);
    }

    static inline uint64x2_t karatsuba_xor(uint64x2_t v) noexcept {
        return veorq_u64(v, vextq_u64(v, v, 1));
    }

    static inline uint64x2_t reduce_256(uint64x2_t lo, uint64x2_t hi, uint64x2_t mid) noexcept {
        const uint64x2_t zero = vdupq_n_u64(0);
        const poly64x2_t kpoly = vreinterpretq_p64_u64(vdupq_n_u64(0x87ULL));
        mid = veorq_u64(veorq_u64(mid, lo), hi);
        uint64x2_t r_lo = veorq_u64(lo, vextq_u64(zero, mid, 1));
        uint64x2_t r_hi = veorq_u64(hi, vextq_u64(mid, zero, 1));

        // Reduce r3 (lane 1 of r_hi) mod x^128 + x^7 + x^2 + x + 1
        uint64x2_t t3 = vreinterpretq_u64_p128(vmull_high_p64(vreinterpretq_p64_u64(r_hi), kpoly));
        r_lo = veorq_u64(r_lo, vextq_u64(zero, t3, 1));
        r_hi = veorq_u64(r_hi, vextq_u64(t3, zero, 1));

        // Reduce r2 (lane 0 of r_hi)
        uint64x2_t t2 = vreinterpretq_u64_p128(vmull_p64(
            vgetq_lane_p64(vreinterpretq_p64_u64(r_hi), 0),
            vgetq_lane_p64(kpoly, 0)));
        return veorq_u64(r_lo, t2);
    }

    static inline uint64x2_t gmul_1(uint64x2_t a, uint64x2_t b, uint64x2_t bx) noexcept {
        const poly64x2_t pa = vreinterpretq_p64_u64(a);
        const poly64x2_t pb = vreinterpretq_p64_u64(b);
        const uint64x2_t ax = karatsuba_xor(a);
        uint64x2_t lo  = vreinterpretq_u64_p128(vmull_p64(vgetq_lane_p64(pa, 0), vgetq_lane_p64(pb, 0)));
        uint64x2_t hi  = vreinterpretq_u64_p128(vmull_high_p64(pa, pb));
        uint64x2_t mid = vreinterpretq_u64_p128(vmull_p64(
            vgetq_lane_p64(vreinterpretq_p64_u64(ax), 0),
            vgetq_lane_p64(vreinterpretq_p64_u64(bx), 0)));
        return reduce_256(lo, hi, mid);
    }

    static inline void ghash_acc_first(uint64x2_t a, const uint64x2_t* hp_ptr, std::size_t idx,
                                       uint64x2_t& lo, uint64x2_t& hi, uint64x2_t& mid) noexcept {
        // Load full 128-bit H[idx] in ONE ldr q + Hx[idx] scalar in ONE ldr d (avoids ldr d + add + ld1r.2d!)
        uint64x2_t h = vld1q_u64(reinterpret_cast<const std::uint64_t*>(hp_ptr + idx));
        asm("" : "+w"(h));
        const poly64x2_t pa = vreinterpretq_p64_u64(a);
        const poly64x2_t ph = vreinterpretq_p64_u64(h);
        const uint64x2_t ax = karatsuba_xor(a);
        lo  = vreinterpretq_u64_p128(vmull_p64(vgetq_lane_p64(pa, 0), vgetq_lane_p64(ph, 0)));
        hi  = vreinterpretq_u64_p128(vmull_high_p64(pa, ph));
        mid = vreinterpretq_u64_p128(vmull_p64(
            vgetq_lane_p64(vreinterpretq_p64_u64(ax), 0),
            *reinterpret_cast<const poly64_t*>(hp_ptr + 8 + idx)));
    }

    static inline void ghash_acc_add(uint64x2_t a, const uint64x2_t* hp_ptr, std::size_t idx,
                                     uint64x2_t& lo, uint64x2_t& hi, uint64x2_t& mid) noexcept {
        uint64x2_t h = vld1q_u64(reinterpret_cast<const std::uint64_t*>(hp_ptr + idx));
        asm("" : "+w"(h));
        const poly64x2_t pa = vreinterpretq_p64_u64(a);
        const poly64x2_t ph = vreinterpretq_p64_u64(h);
        const uint64x2_t ax = karatsuba_xor(a);
        lo  = veorq_u64(lo,  vreinterpretq_u64_p128(vmull_p64(vgetq_lane_p64(pa, 0), vgetq_lane_p64(ph, 0))));
        hi  = veorq_u64(hi,  vreinterpretq_u64_p128(vmull_high_p64(pa, ph)));
        mid = veorq_u64(mid, vreinterpretq_u64_p128(vmull_p64(
            vgetq_lane_p64(vreinterpretq_p64_u64(ax), 0),
            *reinterpret_cast<const poly64_t*>(hp_ptr + 8 + idx))));
    }

    static inline uint8x16_t aes_fused_round(uint8x16_t s, uint8x16_t k) noexcept {
        // Guarantee adjacent aese + aesmc so Apple Silicon & Cortex-X macro-fuse into 1 uop!
        __asm__ (
            "aese %[s].16b, %[k].16b\n\t"
            "aesmc %[s].16b, %[s].16b\n\t"
            : [s] "+w" (s)
            : [k] "w" (k)
        );
        return s;
    }

    [[nodiscard]] inline uint8x16_t encrypt_block_vec(uint8x16_t s) const noexcept {
        s = aes_fused_round(s, rk[0]);
        s = aes_fused_round(s, rk[1]);
        s = aes_fused_round(s, rk[2]);
        s = aes_fused_round(s, rk[3]);
        s = aes_fused_round(s, rk[4]);
        s = aes_fused_round(s, rk[5]);
        s = aes_fused_round(s, rk[6]);
        s = aes_fused_round(s, rk[7]);
        s = aes_fused_round(s, rk[8]);
        if (rounds == 10) {
            s = vaeseq_u8(s, rk[9]);
            return veorq_u8(s, rk[10]);
        }
        s = aes_fused_round(s, rk[9]);
        s = aes_fused_round(s, rk[10]);
        s = aes_fused_round(s, rk[11]);
        s = aes_fused_round(s, rk[12]);
        s = vaeseq_u8(s, rk[13]);
        return veorq_u8(s, rk[14]);
    }

    static void precompute_ghash(const uint8x16_t* rk_in, std::uint8_t r, std::uint8_t* hp_out) noexcept {
        AesGcmArm64View v{rk_in, nullptr, r};
        uint64x2_t hs[16]{};
        const uint8x16_t h_raw = v.encrypt_block_vec(vdupq_n_u8(0));
        hs[0] = vreinterpretq_u64_u8(vrbitq_u8(h_raw)); // H^1
        hs[8] = karatsuba_xor(hs[0]);
        hs[1] = gmul_1(hs[0], hs[0], hs[8]);            // H^2
        hs[9] = karatsuba_xor(hs[1]);
        hs[2] = gmul_1(hs[1], hs[0], hs[8]);            // H^3
        hs[10] = karatsuba_xor(hs[2]);
        hs[3] = gmul_1(hs[1], hs[1], hs[9]);            // H^4
        hs[11] = karatsuba_xor(hs[3]);
        hs[4] = gmul_1(hs[3], hs[0], hs[8]);            // H^5
        hs[12] = karatsuba_xor(hs[4]);
        hs[5] = gmul_1(hs[3], hs[1], hs[9]);            // H^6
        hs[13] = karatsuba_xor(hs[5]);
        hs[6] = gmul_1(hs[3], hs[2], hs[10]);           // H^7
        hs[14] = karatsuba_xor(hs[6]);
        hs[7] = gmul_1(hs[3], hs[3], hs[11]);           // H^8
        hs[15] = karatsuba_xor(hs[7]);
        std::memcpy(hp_out, hs, 256);
    }

    static inline uint8x16_t neon_prefix_xor(uint8x16_t v) noexcept {
        const uint8x16_t z = vdupq_n_u8(0);
        v = veorq_u8(v, vextq_u8(z, v, 12));
        return veorq_u8(v, vextq_u8(z, v, 8));
    }

    static void init_aes128(std::span<const std::uint8_t, 16> key, std::uint8_t* rk_out,
                            std::uint8_t* hp_out, bool with_ghash = true) noexcept {
        // 100% pure-NEON constant-time AES-128 key schedule (ZERO GPR<->SIMD bounces, ZERO stack spills!)
        // After vaeseq_u8(k, 0) = ShiftRows(SubBytes(k)), word 3 bytes [12,13,14,15] land at [12, 9, 6, 3].
        // RotWord(SubWord(w3)) = [S(13), S(14), S(15), S(12)] -> table indices {9, 6, 3, 12} broadcast x4.
        static constexpr std::uint8_t kRotIdx[16] = {9, 6, 3, 12, 9, 6, 3, 12, 9, 6, 3, 12, 9, 6, 3, 12};
        const uint8x16_t z = vdupq_n_u8(0);
        const uint8x16_t rot_idx = vld1q_u8(kRotIdx);
        uint8x16_t* dst = reinterpret_cast<uint8x16_t*>(rk_out);
        uint8x16_t k = vld1q_u8(key.data());
        dst[0] = k;

        auto step128 = [&](std::uint32_t rc) noexcept {
            const uint8x16_t sub = vqtbl1q_u8(vaeseq_u8(k, z), rot_idx);
            const uint8x16_t rcv = vreinterpretq_u8_u32(vdupq_n_u32(rc));
            k = veorq_u8(neon_prefix_xor(k), veorq_u8(sub, rcv));
            return k;
        };

        dst[1]  = step128(0x01u);
        dst[2]  = step128(0x02u);
        dst[3]  = step128(0x04u);
        dst[4]  = step128(0x08u);
        dst[5]  = step128(0x10u);
        dst[6]  = step128(0x20u);
        dst[7]  = step128(0x40u);
        dst[8]  = step128(0x80u);
        dst[9]  = step128(0x1Bu);
        dst[10] = step128(0x36u);
        if (with_ghash) precompute_ghash(dst, 10, hp_out);
    }

    static void init_aes256(std::span<const std::uint8_t, 32> key, std::uint8_t* rk_out,
                            std::uint8_t* hp_out, bool with_ghash = true) noexcept {
        // 100% pure-NEON constant-time AES-256 key schedule (13 aese total, ZERO GPR<->SIMD bounces!)
        static constexpr std::uint8_t kRotIdx[16] = {9, 6, 3, 12, 9, 6, 3, 12, 9, 6, 3, 12, 9, 6, 3, 12};
        static constexpr std::uint8_t kSubIdx[16] = {12, 9, 6, 3, 12, 9, 6, 3, 12, 9, 6, 3, 12, 9, 6, 3};
        const uint8x16_t z = vdupq_n_u8(0);
        const uint8x16_t rot_idx = vld1q_u8(kRotIdx);
        const uint8x16_t sub_idx = vld1q_u8(kSubIdx);
        uint8x16_t* dst = reinterpret_cast<uint8x16_t*>(rk_out);
        uint8x16_t k0 = vld1q_u8(key.data());
        uint8x16_t k1 = vld1q_u8(key.data() + 16);
        dst[0] = k0;
        dst[1] = k1;

        auto step_even = [&](std::uint32_t rc) noexcept {
            const uint8x16_t sub = vqtbl1q_u8(vaeseq_u8(k1, z), rot_idx);
            const uint8x16_t rcv = vreinterpretq_u8_u32(vdupq_n_u32(rc));
            k0 = veorq_u8(neon_prefix_xor(k0), veorq_u8(sub, rcv));
            return k0;
        };
        auto step_odd = [&]() noexcept {
            const uint8x16_t sub = vqtbl1q_u8(vaeseq_u8(k0, z), sub_idx);
            k1 = veorq_u8(neon_prefix_xor(k1), sub);
            return k1;
        };

        dst[2]  = step_even(0x01u); dst[3]  = step_odd();
        dst[4]  = step_even(0x02u); dst[5]  = step_odd();
        dst[6]  = step_even(0x04u); dst[7]  = step_odd();
        dst[8]  = step_even(0x08u); dst[9]  = step_odd();
        dst[10] = step_even(0x10u); dst[11] = step_odd();
        dst[12] = step_even(0x20u); dst[13] = step_odd();
        dst[14] = step_even(0x40u);
        if (with_ghash) precompute_ghash(dst, 14, hp_out);
    }

    inline uint64x2_t ghash_8blocks_regs(uint64x2_t y,
                                         uint8x16_t b0, uint8x16_t b1, uint8x16_t b2, uint8x16_t b3,
                                         uint8x16_t b4, uint8x16_t b5, uint8x16_t b6, uint8x16_t b7) const noexcept {
        uint64x2_t lo, hi, mid;
        ghash_acc_first(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(b0))), hp, 7, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(b1)), hp, 6, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(b2)), hp, 5, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(b3)), hp, 4, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(b4)), hp, 3, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(b5)), hp, 2, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(b6)), hp, 1, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(b7)), hp, 0, lo, hi, mid);
        return reduce_256(lo, hi, mid);
    }

    inline uint64x2_t ghash_8blocks(uint64x2_t y, const std::uint8_t* p) const noexcept {
        return ghash_8blocks_regs(y, vld1q_u8(p + 0), vld1q_u8(p + 16), vld1q_u8(p + 32), vld1q_u8(p + 48),
                                     vld1q_u8(p + 64), vld1q_u8(p + 80), vld1q_u8(p + 96), vld1q_u8(p + 112));
    }

    inline uint64x2_t ghash_4blocks(uint64x2_t y, const std::uint8_t* p) const noexcept {
        uint64x2_t lo, hi, mid;
        ghash_acc_first(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(p + 0)))),  hp, 3, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(p + 16))), hp, 2, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(p + 32))), hp, 1, lo, hi, mid);
        ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(p + 48))), hp, 0, lo, hi, mid);
        return reduce_256(lo, hi, mid);
    }

    inline uint64x2_t ghash_span(uint64x2_t y, std::span<const std::uint8_t> data) const noexcept {
        const std::uint8_t* p = data.data();
        std::size_t rem = data.size();
        while (rem >= 128) {
            y = ghash_8blocks(y, p);
            p += 128;
            rem -= 128;
        }
        if (rem >= 64) {
            y = ghash_4blocks(y, p);
            p += 64;
            rem -= 64;
        }
        while (rem >= 16) {
            y = gmul_1(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(p)))), hp[0], hp[8]);
            p += 16;
            rem -= 16;
        }
        if (rem > 0) {
            alignas(16) std::uint8_t tail[16]{};
            std::memcpy(tail, p, rem);
            y = gmul_1(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(tail)))), hp[0], hp[8]);
        }
        return y;
    }

    enum class GcmMode : std::uint8_t { CtrOnly, SealHashDst, OpenHashSrc };

    template <GcmMode Mode, int Rounds>
    inline uint64x2_t gctr_8way_stitched(
        const std::uint8_t j0_bytes[16],
        std::span<const std::uint8_t> src,
        std::uint8_t* dst,
        uint64x2_t y) const noexcept {
        // 8-way macro-fused AES-CTR + 8-way aggregated Karatsuba PMULL GHASH!
        // Keep inc1 opaque to prevent LLVM constant-folding 8 separate {1..8} vectors onto the stack,
        // and keep prev0..prev7 / c0..c7 in registers (26/32 NEON regs -> 0 spills, 0 store-to-load stalls!).
        uint32x4_t ctr_v = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(j0_bytes)));
        uint32x4_t inc1 = {0u, 0u, 0u, 1u};
        asm("" : "+w"(inc1));
        const std::uint8_t* sp = src.data();
        std::uint8_t* dp = dst;
        std::size_t rem = src.size();

        #define AES_ROUND8_ARM(R)                                          \
            do {                                                           \
                const uint8x16_t kr_ = rk[R];                              \
                s0 = aes_fused_round(s0, kr_);                             \
                s1 = aes_fused_round(s1, kr_);                             \
                s2 = aes_fused_round(s2, kr_);                             \
                s3 = aes_fused_round(s3, kr_);                             \
                s4 = aes_fused_round(s4, kr_);                             \
                s5 = aes_fused_round(s5, kr_);                             \
                s6 = aes_fused_round(s6, kr_);                             \
                s7 = aes_fused_round(s7, kr_);                             \
            } while (0)

        #define AES_ROUND4_ARM(R)                                          \
            do {                                                           \
                const uint8x16_t kr_ = rk[R];                              \
                s0 = aes_fused_round(s0, kr_);                             \
                s1 = aes_fused_round(s1, kr_);                             \
                s2 = aes_fused_round(s2, kr_);                             \
                s3 = aes_fused_round(s3, kr_);                             \
            } while (0)

        auto next_8_ctrs = [&](uint8x16_t& s0, uint8x16_t& s1, uint8x16_t& s2, uint8x16_t& s3,
                               uint8x16_t& s4, uint8x16_t& s5, uint8x16_t& s6, uint8x16_t& s7) noexcept {
            const uint32x4_t c0 = vaddq_u32(ctr_v, inc1);
            const uint32x4_t c1 = vaddq_u32(c0, inc1);
            const uint32x4_t c2 = vaddq_u32(c1, inc1);
            const uint32x4_t c3 = vaddq_u32(c2, inc1);
            const uint32x4_t c4 = vaddq_u32(c3, inc1);
            const uint32x4_t c5 = vaddq_u32(c4, inc1);
            const uint32x4_t c6 = vaddq_u32(c5, inc1);
            const uint32x4_t c7 = vaddq_u32(c6, inc1);
            ctr_v = c7;
            s0 = vrev32q_u8(vreinterpretq_u8_u32(c0));
            s1 = vrev32q_u8(vreinterpretq_u8_u32(c1));
            s2 = vrev32q_u8(vreinterpretq_u8_u32(c2));
            s3 = vrev32q_u8(vreinterpretq_u8_u32(c3));
            s4 = vrev32q_u8(vreinterpretq_u8_u32(c4));
            s5 = vrev32q_u8(vreinterpretq_u8_u32(c5));
            s6 = vrev32q_u8(vreinterpretq_u8_u32(c6));
            s7 = vrev32q_u8(vreinterpretq_u8_u32(c7));
        };

        auto finish_aes8_tail = [&](uint8x16_t& s0, uint8x16_t& s1, uint8x16_t& s2, uint8x16_t& s3,
                                    uint8x16_t& s4, uint8x16_t& s5, uint8x16_t& s6, uint8x16_t& s7) noexcept {
            if constexpr (Rounds == 14) {
                AES_ROUND8_ARM(9);
                AES_ROUND8_ARM(10);
                AES_ROUND8_ARM(11);
                AES_ROUND8_ARM(12);
            }
            const uint8x16_t kp = rk[Rounds - 1];
            const uint8x16_t kl = rk[Rounds];
            s0 = veorq_u8(vaeseq_u8(s0, kp), kl);
            s1 = veorq_u8(vaeseq_u8(s1, kp), kl);
            s2 = veorq_u8(vaeseq_u8(s2, kp), kl);
            s3 = veorq_u8(vaeseq_u8(s3, kp), kl);
            s4 = veorq_u8(vaeseq_u8(s4, kp), kl);
            s5 = veorq_u8(vaeseq_u8(s5, kp), kl);
            s6 = veorq_u8(vaeseq_u8(s6, kp), kl);
            s7 = veorq_u8(vaeseq_u8(s7, kp), kl);
        };

        auto stitched_8way_regs = [&](uint8x16_t& s0, uint8x16_t& s1, uint8x16_t& s2, uint8x16_t& s3,
                                      uint8x16_t& s4, uint8x16_t& s5, uint8x16_t& s6, uint8x16_t& s7,
                                      uint8x16_t g0, uint8x16_t g1, uint8x16_t g2, uint8x16_t g3,
                                      uint8x16_t g4, uint8x16_t g5, uint8x16_t g6, uint8x16_t g7) noexcept {
            uint64x2_t lo, hi, mid;
            AES_ROUND8_ARM(0);
            ghash_acc_first(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(g0))), hp, 7, lo, hi, mid);
            AES_ROUND8_ARM(1);
            ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(g1)), hp, 6, lo, hi, mid);
            AES_ROUND8_ARM(2);
            ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(g2)), hp, 5, lo, hi, mid);
            AES_ROUND8_ARM(3);
            ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(g3)), hp, 4, lo, hi, mid);
            AES_ROUND8_ARM(4);
            ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(g4)), hp, 3, lo, hi, mid);
            AES_ROUND8_ARM(5);
            ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(g5)), hp, 2, lo, hi, mid);
            AES_ROUND8_ARM(6);
            ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(g6)), hp, 1, lo, hi, mid);
            AES_ROUND8_ARM(7);
            ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(g7)), hp, 0, lo, hi, mid);
            AES_ROUND8_ARM(8);
            y = reduce_256(lo, hi, mid);
            finish_aes8_tail(s0, s1, s2, s3, s4, s5, s6, s7);
        };

        if constexpr (Mode == GcmMode::SealHashDst) {
            if (rem >= 128) {
                uint8x16_t s0, s1, s2, s3, s4, s5, s6, s7;
                next_8_ctrs(s0, s1, s2, s3, s4, s5, s6, s7);
                AES_ROUND8_ARM(0); AES_ROUND8_ARM(1); AES_ROUND8_ARM(2); AES_ROUND8_ARM(3);
                AES_ROUND8_ARM(4); AES_ROUND8_ARM(5); AES_ROUND8_ARM(6); AES_ROUND8_ARM(7);
                AES_ROUND8_ARM(8);
                finish_aes8_tail(s0, s1, s2, s3, s4, s5, s6, s7);
                uint8x16_t p0 = veorq_u8(vld1q_u8(sp + 0),   s0);
                uint8x16_t p1 = veorq_u8(vld1q_u8(sp + 16),  s1);
                uint8x16_t p2 = veorq_u8(vld1q_u8(sp + 32),  s2);
                uint8x16_t p3 = veorq_u8(vld1q_u8(sp + 48),  s3);
                uint8x16_t p4 = veorq_u8(vld1q_u8(sp + 64),  s4);
                uint8x16_t p5 = veorq_u8(vld1q_u8(sp + 80),  s5);
                uint8x16_t p6 = veorq_u8(vld1q_u8(sp + 96),  s6);
                uint8x16_t p7 = veorq_u8(vld1q_u8(sp + 112), s7);
                vst1q_u8(dp + 0,   p0); vst1q_u8(dp + 16,  p1);
                vst1q_u8(dp + 32,  p2); vst1q_u8(dp + 48,  p3);
                vst1q_u8(dp + 64,  p4); vst1q_u8(dp + 80,  p5);
                vst1q_u8(dp + 96,  p6); vst1q_u8(dp + 112, p7);
                sp += 128; dp += 128; rem -= 128;

                while (rem >= 128) {
                    next_8_ctrs(s0, s1, s2, s3, s4, s5, s6, s7);
                    stitched_8way_regs(s0, s1, s2, s3, s4, s5, s6, s7, p0, p1, p2, p3, p4, p5, p6, p7);
                    p0 = veorq_u8(vld1q_u8(sp + 0),   s0);
                    p1 = veorq_u8(vld1q_u8(sp + 16),  s1);
                    p2 = veorq_u8(vld1q_u8(sp + 32),  s2);
                    p3 = veorq_u8(vld1q_u8(sp + 48),  s3);
                    p4 = veorq_u8(vld1q_u8(sp + 64),  s4);
                    p5 = veorq_u8(vld1q_u8(sp + 80),  s5);
                    p6 = veorq_u8(vld1q_u8(sp + 96),  s6);
                    p7 = veorq_u8(vld1q_u8(sp + 112), s7);
                    vst1q_u8(dp + 0,   p0); vst1q_u8(dp + 16,  p1);
                    vst1q_u8(dp + 32,  p2); vst1q_u8(dp + 48,  p3);
                    vst1q_u8(dp + 64,  p4); vst1q_u8(dp + 80,  p5);
                    vst1q_u8(dp + 96,  p6); vst1q_u8(dp + 112, p7);
                    sp += 128; dp += 128; rem -= 128;
                }
                y = ghash_8blocks_regs(y, p0, p1, p2, p3, p4, p5, p6, p7);
            }
        } else if constexpr (Mode == GcmMode::OpenHashSrc) {
            while (rem >= 128) {
                uint8x16_t s0, s1, s2, s3, s4, s5, s6, s7;
                next_8_ctrs(s0, s1, s2, s3, s4, s5, s6, s7);
                const uint8x16_t c0 = vld1q_u8(sp + 0),  c1 = vld1q_u8(sp + 16);
                const uint8x16_t c2 = vld1q_u8(sp + 32), c3 = vld1q_u8(sp + 48);
                const uint8x16_t c4 = vld1q_u8(sp + 64), c5 = vld1q_u8(sp + 80);
                const uint8x16_t c6 = vld1q_u8(sp + 96), c7 = vld1q_u8(sp + 112);
                stitched_8way_regs(s0, s1, s2, s3, s4, s5, s6, s7, c0, c1, c2, c3, c4, c5, c6, c7);
                vst1q_u8(dp + 0,   veorq_u8(c0, s0)); vst1q_u8(dp + 16,  veorq_u8(c1, s1));
                vst1q_u8(dp + 32,  veorq_u8(c2, s2)); vst1q_u8(dp + 48,  veorq_u8(c3, s3));
                vst1q_u8(dp + 64,  veorq_u8(c4, s4)); vst1q_u8(dp + 80,  veorq_u8(c5, s5));
                vst1q_u8(dp + 96,  veorq_u8(c6, s6)); vst1q_u8(dp + 112, veorq_u8(c7, s7));
                sp += 128; dp += 128; rem -= 128;
            }
        } else {
            while (rem >= 128) {
                uint8x16_t s0, s1, s2, s3, s4, s5, s6, s7;
                next_8_ctrs(s0, s1, s2, s3, s4, s5, s6, s7);
                AES_ROUND8_ARM(0); AES_ROUND8_ARM(1); AES_ROUND8_ARM(2); AES_ROUND8_ARM(3);
                AES_ROUND8_ARM(4); AES_ROUND8_ARM(5); AES_ROUND8_ARM(6); AES_ROUND8_ARM(7);
                AES_ROUND8_ARM(8);
                finish_aes8_tail(s0, s1, s2, s3, s4, s5, s6, s7);
                vst1q_u8(dp + 0,   veorq_u8(vld1q_u8(sp + 0),   s0));
                vst1q_u8(dp + 16,  veorq_u8(vld1q_u8(sp + 16),  s1));
                vst1q_u8(dp + 32,  veorq_u8(vld1q_u8(sp + 32),  s2));
                vst1q_u8(dp + 48,  veorq_u8(vld1q_u8(sp + 48),  s3));
                vst1q_u8(dp + 64,  veorq_u8(vld1q_u8(sp + 64),  s4));
                vst1q_u8(dp + 80,  veorq_u8(vld1q_u8(sp + 80),  s5));
                vst1q_u8(dp + 96,  veorq_u8(vld1q_u8(sp + 96),  s6));
                vst1q_u8(dp + 112, veorq_u8(vld1q_u8(sp + 112), s7));
                sp += 128; dp += 128; rem -= 128;
            }
        }

        if (rem >= 64) {
            const uint32x4_t c0 = vaddq_u32(ctr_v, inc1);
            const uint32x4_t c1 = vaddq_u32(c0, inc1);
            const uint32x4_t c2 = vaddq_u32(c1, inc1);
            const uint32x4_t c3 = vaddq_u32(c2, inc1);
            ctr_v = c3;
            uint8x16_t s0 = vrev32q_u8(vreinterpretq_u8_u32(c0));
            uint8x16_t s1 = vrev32q_u8(vreinterpretq_u8_u32(c1));
            uint8x16_t s2 = vrev32q_u8(vreinterpretq_u8_u32(c2));
            uint8x16_t s3 = vrev32q_u8(vreinterpretq_u8_u32(c3));
            if constexpr (Mode == GcmMode::OpenHashSrc) {
                uint64x2_t lo, hi, mid;
                AES_ROUND4_ARM(0);
                ghash_acc_first(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(sp + 0)))),  hp, 3, lo, hi, mid);
                AES_ROUND4_ARM(1);
                ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(sp + 16))), hp, 2, lo, hi, mid);
                AES_ROUND4_ARM(2);
                ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(sp + 32))), hp, 1, lo, hi, mid);
                AES_ROUND4_ARM(3);
                ghash_acc_add(vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(sp + 48))), hp, 0, lo, hi, mid);
                AES_ROUND4_ARM(4);
                y = reduce_256(lo, hi, mid);
                AES_ROUND4_ARM(5); AES_ROUND4_ARM(6); AES_ROUND4_ARM(7); AES_ROUND4_ARM(8);
            } else {
                AES_ROUND4_ARM(0); AES_ROUND4_ARM(1); AES_ROUND4_ARM(2); AES_ROUND4_ARM(3);
                AES_ROUND4_ARM(4); AES_ROUND4_ARM(5); AES_ROUND4_ARM(6); AES_ROUND4_ARM(7);
                AES_ROUND4_ARM(8);
            }
            if constexpr (Rounds == 14) {
                AES_ROUND4_ARM(9); AES_ROUND4_ARM(10); AES_ROUND4_ARM(11); AES_ROUND4_ARM(12);
            }
            const uint8x16_t kp = rk[Rounds - 1];
            const uint8x16_t kl = rk[Rounds];
            s0 = veorq_u8(vaeseq_u8(s0, kp), kl);
            s1 = veorq_u8(vaeseq_u8(s1, kp), kl);
            s2 = veorq_u8(vaeseq_u8(s2, kp), kl);
            s3 = veorq_u8(vaeseq_u8(s3, kp), kl);
            vst1q_u8(dp + 0,  veorq_u8(vld1q_u8(sp + 0),  s0));
            vst1q_u8(dp + 16, veorq_u8(vld1q_u8(sp + 16), s1));
            vst1q_u8(dp + 32, veorq_u8(vld1q_u8(sp + 32), s2));
            vst1q_u8(dp + 48, veorq_u8(vld1q_u8(sp + 48), s3));
            if constexpr (Mode == GcmMode::SealHashDst) {
                y = ghash_4blocks(y, dp);
            }
            sp += 64; dp += 64; rem -= 64;
        }
        #undef AES_ROUND8_ARM
        #undef AES_ROUND4_ARM

        while (rem >= 16) {
            ctr_v = vaddq_u32(ctr_v, inc1);
            const uint8x16_t s = encrypt_block_vec(vrev32q_u8(vreinterpretq_u8_u32(ctr_v)));
            const uint8x16_t in_blk = vld1q_u8(sp);
            const uint8x16_t out_blk = veorq_u8(in_blk, s);
            vst1q_u8(dp, out_blk);
            if constexpr (Mode == GcmMode::SealHashDst) {
                y = gmul_1(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(out_blk))), hp[0], hp[8]);
            } else if constexpr (Mode == GcmMode::OpenHashSrc) {
                y = gmul_1(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(in_blk))), hp[0], hp[8]);
            }
            sp += 16;
            dp += 16;
            rem -= 16;
        }

        if (rem > 0) {
            ctr_v = vaddq_u32(ctr_v, inc1);
            alignas(16) std::uint8_t ek[16];
            vst1q_u8(ek, encrypt_block_vec(vrev32q_u8(vreinterpretq_u8_u32(ctr_v))));
            alignas(16) std::uint8_t tail[16]{};
            for (std::size_t i = 0; i < rem; ++i) {
                const std::uint8_t src_b = sp[i];
                const std::uint8_t dst_b = static_cast<std::uint8_t>(src_b ^ ek[i]);
                dp[i] = dst_b;
                tail[i] = (Mode == GcmMode::OpenHashSrc) ? src_b : dst_b;
            }
            if constexpr (Mode != GcmMode::CtrOnly) {
                y = gmul_1(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(tail)))), hp[0], hp[8]);
            }
        }
        return y;
    }

    inline std::array<std::uint8_t, 16> finalize_tag(
        uint64x2_t y, std::size_t aad_len, std::size_t ct_len, const std::uint8_t j0_bytes[16]) const noexcept {
        alignas(16) std::uint8_t len_blk[16];
        write_u64_be(len_blk, static_cast<std::uint64_t>(aad_len) * 8ULL);
        write_u64_be(len_blk + 8, static_cast<std::uint64_t>(ct_len) * 8ULL);
        y = gmul_1(veorq_u64(y, vreinterpretq_u64_u8(vrbitq_u8(vld1q_u8(len_blk)))), hp[0], hp[8]);
        uint8x16_t s = vrbitq_u8(vreinterpretq_u8_u64(y));
        uint8x16_t ej0 = encrypt_block_vec(vld1q_u8(j0_bytes));
        std::array<std::uint8_t, 16> tag{};
        vst1q_u8(tag.data(), veorq_u8(s, ej0));
        return tag;
    }
};

#elif defined(FSUS_X86_AES_GCM)

struct AesGcmX86View {
    const __m128i* rk;
    const __m128i* hp; // hp[0..7] = H'^1..H'^8, hp[8..15] = H'^1x..H'^8x
    std::uint8_t rounds;

    static inline __m128i bswap16_mask() noexcept {
        return _mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    }

    static inline __m128i karatsuba_xor(__m128i v) noexcept {
        return _mm_xor_si128(v, _mm_shuffle_epi32(v, 0x4E));
    }

    // 7-instruction Montgomery reduction of 256-bit (lo, hi) mod P*(t) = 1 + t^64 * 0xC200000000000000 + t^128
    static inline __m128i reduce_256(__m128i lo, __m128i hi, __m128i mid) noexcept {
        const __m128i poly = _mm_set_epi64x(static_cast<long long>(0xC200000000000000ULL), 1LL);
        mid = _mm_xor_si128(_mm_xor_si128(mid, lo), hi);
        lo = _mm_xor_si128(lo, _mm_slli_si128(mid, 8));
        hi = _mm_xor_si128(hi, _mm_srli_si128(mid, 8));

        __m128i p1 = _mm_clmulepi64_si128(lo, poly, 0x10);
        __m128i t1 = _mm_xor_si128(_mm_shuffle_epi32(lo, 0x4E), p1);
        __m128i p2 = _mm_clmulepi64_si128(t1, poly, 0x10);
        return _mm_xor_si128(_mm_xor_si128(hi, p2), _mm_shuffle_epi32(t1, 0x4E));
    }

    static inline __m128i gmul_1(__m128i a, __m128i b, __m128i bx) noexcept {
        __m128i lo  = _mm_clmulepi64_si128(a, b, 0x00);
        __m128i hi  = _mm_clmulepi64_si128(a, b, 0x11);
        __m128i mid = _mm_clmulepi64_si128(karatsuba_xor(a), bx, 0x00);
        return reduce_256(lo, hi, mid);
    }

    [[nodiscard]] inline __m128i encrypt_block_vec(__m128i s) const noexcept {
        s = _mm_xor_si128(s, rk[0]);
        for (std::size_t r = 1; r < rounds; ++r) s = _mm_aesenc_si128(s, rk[r]);
        return _mm_aesenclast_si128(s, rk[rounds]);
    }

    static inline void keygen_assist1(__m128i& t1, __m128i t2) noexcept {
        t2 = _mm_shuffle_epi32(t2, 0xFF);
        t1 = _mm_xor_si128(t1, _mm_slli_si128(t1, 4));
        t1 = _mm_xor_si128(t1, _mm_slli_si128(t1, 8));
        t1 = _mm_xor_si128(t1, t2);
    }

    static inline void keygen_assist2(__m128i t1, __m128i& t3) noexcept {
        __m128i t2 = _mm_shuffle_epi32(_mm_aeskeygenassist_si128(t1, 0x00), 0xAA);
        t3 = _mm_xor_si128(t3, _mm_slli_si128(t3, 4));
        t3 = _mm_xor_si128(t3, _mm_slli_si128(t3, 8));
        t3 = _mm_xor_si128(t3, t2);
    }

    static void precompute_ghash(const __m128i* rk_in, std::uint8_t r, std::uint8_t* hp_out) noexcept {
        AesGcmX86View v{rk_in, nullptr, r};
        __m128i hs[16]{};
        __m128i h_tilde = _mm_shuffle_epi8(v.encrypt_block_vec(_mm_setzero_si128()), bswap16_mask());
        __m128i carry = _mm_shuffle_epi32(_mm_srai_epi32(h_tilde, 31), 0xFF);
        __m128i shl1 = _mm_or_si128(_mm_slli_epi64(h_tilde, 1), _mm_slli_si128(_mm_srli_epi64(h_tilde, 63), 8));
        const __m128i red_poly = _mm_set_epi64x(static_cast<long long>(0xC200000000000000ULL), 1LL);
        hs[0] = _mm_xor_si128(shl1, _mm_and_si128(carry, red_poly));
        hs[8] = karatsuba_xor(hs[0]);
        hs[1] = gmul_1(hs[0], hs[0], hs[8]);
        hs[9] = karatsuba_xor(hs[1]);
        hs[2] = gmul_1(hs[1], hs[0], hs[8]);
        hs[10] = karatsuba_xor(hs[2]);
        hs[3] = gmul_1(hs[1], hs[1], hs[9]);
        hs[11] = karatsuba_xor(hs[3]);
        hs[4] = gmul_1(hs[3], hs[0], hs[8]);
        hs[12] = karatsuba_xor(hs[4]);
        hs[5] = gmul_1(hs[3], hs[1], hs[9]);
        hs[13] = karatsuba_xor(hs[5]);
        hs[6] = gmul_1(hs[3], hs[2], hs[10]);
        hs[14] = karatsuba_xor(hs[6]);
        hs[7] = gmul_1(hs[3], hs[3], hs[11]);
        hs[15] = karatsuba_xor(hs[7]);
        std::memcpy(hp_out, hs, 256);
    }

    static void init_aes128(std::span<const std::uint8_t, 16> key, std::uint8_t* rk_out,
                            std::uint8_t* hp_out, bool with_ghash = true) noexcept {
        __m128i* rk_dst = reinterpret_cast<__m128i*>(rk_out);
        __m128i t1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data()));
        rk_dst[0] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x01)); rk_dst[1] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x02)); rk_dst[2] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x04)); rk_dst[3] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x08)); rk_dst[4] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x10)); rk_dst[5] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x20)); rk_dst[6] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x40)); rk_dst[7] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x80)); rk_dst[8] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x1B)); rk_dst[9] = t1;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t1, 0x36)); rk_dst[10] = t1;
        if (with_ghash) precompute_ghash(rk_dst, 10, hp_out);
    }

    static void init_aes256(std::span<const std::uint8_t, 32> key, std::uint8_t* rk_out,
                            std::uint8_t* hp_out, bool with_ghash = true) noexcept {
        __m128i* rk_dst = reinterpret_cast<__m128i*>(rk_out);
        __m128i t1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data()));
        __m128i t3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(key.data() + 16));
        rk_dst[0] = t1;
        rk_dst[1] = t3;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t3, 0x01)); rk_dst[2] = t1;
        keygen_assist2(t1, t3);                                  rk_dst[3] = t3;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t3, 0x02)); rk_dst[4] = t1;
        keygen_assist2(t1, t3);                                  rk_dst[5] = t3;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t3, 0x04)); rk_dst[6] = t1;
        keygen_assist2(t1, t3);                                  rk_dst[7] = t3;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t3, 0x08)); rk_dst[8] = t1;
        keygen_assist2(t1, t3);                                  rk_dst[9] = t3;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t3, 0x10)); rk_dst[10] = t1;
        keygen_assist2(t1, t3);                                  rk_dst[11] = t3;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t3, 0x20)); rk_dst[12] = t1;
        keygen_assist2(t1, t3);                                  rk_dst[13] = t3;
        keygen_assist1(t1, _mm_aeskeygenassist_si128(t3, 0x40)); rk_dst[14] = t1;
        if (with_ghash) precompute_ghash(rk_dst, 14, hp_out);
    }

    inline __m128i ghash_8blocks(__m128i y, const std::uint8_t* p) const noexcept {
        const __m128i mask = bswap16_mask();
        __m128i a = _mm_xor_si128(y, _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)), mask));
        __m128i lo  = _mm_clmulepi64_si128(a, hp[7], 0x00);
        __m128i hi  = _mm_clmulepi64_si128(a, hp[7], 0x11);
        __m128i mid = _mm_clmulepi64_si128(karatsuba_xor(a), hp[15], 0x00);
        for (std::size_t i = 1; i < 8; ++i) {
            a = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i * 16)), mask);
            const std::size_t hi_idx = 7 - i;
            lo  = _mm_xor_si128(lo,  _mm_clmulepi64_si128(a, hp[hi_idx], 0x00));
            hi  = _mm_xor_si128(hi,  _mm_clmulepi64_si128(a, hp[hi_idx], 0x11));
            mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(karatsuba_xor(a), hp[8 + hi_idx], 0x00));
        }
        return reduce_256(lo, hi, mid);
    }

    inline __m128i ghash_4blocks(__m128i y, const std::uint8_t* p) const noexcept {
        const __m128i mask = bswap16_mask();
        __m128i a0 = _mm_xor_si128(y, _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 0)), mask));
        __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 16)), mask);
        __m128i a2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 32)), mask);
        __m128i a3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 48)), mask);

        __m128i lo = _mm_clmulepi64_si128(a0, hp[3], 0x00);
        lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(a1, hp[2], 0x00));
        lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(a2, hp[1], 0x00));
        lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(a3, hp[0], 0x00));

        __m128i hi = _mm_clmulepi64_si128(a0, hp[3], 0x11);
        hi = _mm_xor_si128(hi, _mm_clmulepi64_si128(a1, hp[2], 0x11));
        hi = _mm_xor_si128(hi, _mm_clmulepi64_si128(a2, hp[1], 0x11));
        hi = _mm_xor_si128(hi, _mm_clmulepi64_si128(a3, hp[0], 0x11));

        __m128i mid = _mm_clmulepi64_si128(karatsuba_xor(a0), hp[11], 0x00);
        mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(karatsuba_xor(a1), hp[10], 0x00));
        mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(karatsuba_xor(a2), hp[9], 0x00));
        mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(karatsuba_xor(a3), hp[8], 0x00));

        return reduce_256(lo, hi, mid);
    }

    inline __m128i ghash_span(__m128i y, std::span<const std::uint8_t> data) const noexcept {
        const __m128i mask = bswap16_mask();
        const std::uint8_t* p = data.data();
        std::size_t rem = data.size();
        while (rem >= 128) {
            y = ghash_8blocks(y, p);
            p += 128;
            rem -= 128;
        }
        if (rem >= 64) {
            y = ghash_4blocks(y, p);
            p += 64;
            rem -= 64;
        }
        while (rem >= 16) {
            __m128i blk = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)), mask);
            y = gmul_1(_mm_xor_si128(y, blk), hp[0], hp[8]);
            p += 16;
            rem -= 16;
        }
        if (rem > 0) {
            alignas(16) std::uint8_t tail[16]{};
            std::memcpy(tail, p, rem);
            __m128i blk = _mm_shuffle_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(tail)), mask);
            y = gmul_1(_mm_xor_si128(y, blk), hp[0], hp[8]);
        }
        return y;
    }

    enum class GcmMode : std::uint8_t { CtrOnly, SealHashDst, OpenHashSrc };

#if defined(__clang__) || defined(__GNUC__)
    template <GcmMode Mode, int Rounds>
    __attribute__((target("avx2,vaes,vpclmulqdq")))
    __m128i gctr_8way_vaes_stitched(
        const std::uint8_t j0_bytes[16],
        std::span<const std::uint8_t> src,
        std::uint8_t* dst,
        __m128i y) const noexcept {
        const __m256i swap_ctr = _mm256_broadcastsi128_si256(_mm_set_epi8(12, 13, 14, 15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0));
        [[maybe_unused]] const __m256i bswap256 = _mm256_broadcastsi128_si256(_mm_set_epi8(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
        const __m256i inc2 = _mm256_set_epi32(2, 0, 0, 0, 2, 0, 0, 0);
        const __m128i j0_le = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(j0_bytes)),
                                               _mm_set_epi8(12, 13, 14, 15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0));
        __m256i ctr_pair = _mm256_set_m128i(_mm_add_epi32(j0_le, _mm_set_epi32(2, 0, 0, 0)),
                                            _mm_add_epi32(j0_le, _mm_set_epi32(1, 0, 0, 0)));

        [[maybe_unused]] const __m256i h87  = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[6], hp[7])   : _mm256_setzero_si256();
        [[maybe_unused]] const __m256i h65  = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[4], hp[5])   : _mm256_setzero_si256();
        [[maybe_unused]] const __m256i h43  = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[2], hp[3])   : _mm256_setzero_si256();
        [[maybe_unused]] const __m256i h21  = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[0], hp[1])   : _mm256_setzero_si256();
        [[maybe_unused]] const __m256i h87x = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[14], hp[15]) : _mm256_setzero_si256();
        [[maybe_unused]] const __m256i h65x = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[12], hp[13]) : _mm256_setzero_si256();
        [[maybe_unused]] const __m256i h43x = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[10], hp[11]) : _mm256_setzero_si256();
        [[maybe_unused]] const __m256i h21x = (Mode != GcmMode::CtrOnly) ? _mm256_set_m128i(hp[8], hp[9])   : _mm256_setzero_si256();

        const std::uint8_t* sp = src.data();
        std::uint8_t* dp = dst;
        std::size_t rem = src.size();

        #define VAES_RND4(R)                                                 \
            do {                                                             \
                const __m256i kr_ = _mm256_broadcastsi128_si256(rk[R]);      \
                s0 = _mm256_aesenc_epi128(s0, kr_);                          \
                s1 = _mm256_aesenc_epi128(s1, kr_);                          \
                s2 = _mm256_aesenc_epi128(s2, kr_);                          \
                s3 = _mm256_aesenc_epi128(s3, kr_);                          \
            } while (0)

        #define VAES_NEXT4()                                                 \
            do {                                                             \
                const __m256i rk0_ = _mm256_broadcastsi128_si256(rk[0]);     \
                s0 = _mm256_xor_si256(_mm256_shuffle_epi8(ctr_pair, swap_ctr), rk0_); \
                ctr_pair = _mm256_add_epi32(ctr_pair, inc2);                 \
                s1 = _mm256_xor_si256(_mm256_shuffle_epi8(ctr_pair, swap_ctr), rk0_); \
                ctr_pair = _mm256_add_epi32(ctr_pair, inc2);                 \
                s2 = _mm256_xor_si256(_mm256_shuffle_epi8(ctr_pair, swap_ctr), rk0_); \
                ctr_pair = _mm256_add_epi32(ctr_pair, inc2);                 \
                s3 = _mm256_xor_si256(_mm256_shuffle_epi8(ctr_pair, swap_ctr), rk0_); \
                ctr_pair = _mm256_add_epi32(ctr_pair, inc2);                 \
            } while (0)

        #define VAES_FINISH_TAIL()                                           \
            do {                                                             \
                if constexpr (Rounds == 14) {                                \
                    VAES_RND4(10); VAES_RND4(11); VAES_RND4(12); VAES_RND4(13); \
                }                                                            \
                const __m256i kl_ = _mm256_broadcastsi128_si256(rk[Rounds]); \
                s0 = _mm256_aesenclast_epi128(s0, kl_);                      \
                s1 = _mm256_aesenclast_epi128(s1, kl_);                      \
                s2 = _mm256_aesenclast_epi128(s2, kl_);                      \
                s3 = _mm256_aesenclast_epi128(s3, kl_);                      \
            } while (0)

        #define VAES_STITCHED(GP)                                            \
            do {                                                             \
                VAES_RND4(1);                                                \
                __m256i a0 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((GP) + 0)), bswap256);  \
                a0 = _mm256_xor_si256(a0, _mm256_zextsi128_si256(y));        \
                __m256i lo256  = _mm256_clmulepi64_epi128(a0, h87, 0x00);    \
                __m256i hi256  = _mm256_clmulepi64_epi128(a0, h87, 0x11);    \
                __m256i mid256 = _mm256_clmulepi64_epi128(_mm256_xor_si256(a0, _mm256_shuffle_epi32(a0, 0x4E)), h87x, 0x00); \
                VAES_RND4(2);                                                \
                __m256i a1 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((GP) + 32)), bswap256); \
                lo256  = _mm256_xor_si256(lo256,  _mm256_clmulepi64_epi128(a1, h65, 0x00)); \
                hi256  = _mm256_xor_si256(hi256,  _mm256_clmulepi64_epi128(a1, h65, 0x11)); \
                VAES_RND4(3);                                                \
                mid256 = _mm256_xor_si256(mid256, _mm256_clmulepi64_epi128(_mm256_xor_si256(a1, _mm256_shuffle_epi32(a1, 0x4E)), h65x, 0x00)); \
                VAES_RND4(4);                                                \
                __m256i a2 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((GP) + 64)), bswap256); \
                lo256  = _mm256_xor_si256(lo256,  _mm256_clmulepi64_epi128(a2, h43, 0x00)); \
                hi256  = _mm256_xor_si256(hi256,  _mm256_clmulepi64_epi128(a2, h43, 0x11)); \
                VAES_RND4(5);                                                \
                mid256 = _mm256_xor_si256(mid256, _mm256_clmulepi64_epi128(_mm256_xor_si256(a2, _mm256_shuffle_epi32(a2, 0x4E)), h43x, 0x00)); \
                VAES_RND4(6);                                                \
                __m256i a3 = _mm256_shuffle_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((GP) + 96)), bswap256); \
                lo256  = _mm256_xor_si256(lo256,  _mm256_clmulepi64_epi128(a3, h21, 0x00)); \
                hi256  = _mm256_xor_si256(hi256,  _mm256_clmulepi64_epi128(a3, h21, 0x11)); \
                VAES_RND4(7);                                                \
                mid256 = _mm256_xor_si256(mid256, _mm256_clmulepi64_epi128(_mm256_xor_si256(a3, _mm256_shuffle_epi32(a3, 0x4E)), h21x, 0x00)); \
                VAES_RND4(8);                                                \
                const __m128i lo  = _mm_xor_si128(_mm256_castsi256_si128(lo256),  _mm256_extracti128_si256(lo256, 1));  \
                const __m128i hi  = _mm_xor_si128(_mm256_castsi256_si128(hi256),  _mm256_extracti128_si256(hi256, 1));  \
                const __m128i mid = _mm_xor_si128(_mm256_castsi256_si128(mid256), _mm256_extracti128_si256(mid256, 1)); \
                VAES_RND4(9);                                                \
                y = reduce_256(lo, hi, mid);                                 \
                VAES_FINISH_TAIL();                                          \
            } while (0)

        #define VAES_XOR_STORE(SP, DP)                                       \
            do {                                                             \
                _mm256_storeu_si256(reinterpret_cast<__m256i*>((DP) + 0),  _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((SP) + 0)),  s0)); \
                _mm256_storeu_si256(reinterpret_cast<__m256i*>((DP) + 32), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((SP) + 32)), s1)); \
                _mm256_storeu_si256(reinterpret_cast<__m256i*>((DP) + 64), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((SP) + 64)), s2)); \
                _mm256_storeu_si256(reinterpret_cast<__m256i*>((DP) + 96), _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>((SP) + 96)), s3)); \
            } while (0)

        if constexpr (Mode == GcmMode::SealHashDst) {
            if (rem >= 128) {
                __m256i s0, s1, s2, s3;
                VAES_NEXT4();
                VAES_RND4(1); VAES_RND4(2); VAES_RND4(3); VAES_RND4(4); VAES_RND4(5);
                VAES_RND4(6); VAES_RND4(7); VAES_RND4(8); VAES_RND4(9);
                VAES_FINISH_TAIL();
                VAES_XOR_STORE(sp, dp);
                const std::uint8_t* prev_ct = dp;
                sp += 128; dp += 128; rem -= 128;

                while (rem >= 128) {
                    VAES_NEXT4();
                    VAES_STITCHED(prev_ct);
                    VAES_XOR_STORE(sp, dp);
                    prev_ct = dp;
                    sp += 128; dp += 128; rem -= 128;
                }
                y = ghash_8blocks(y, prev_ct);
            }
        } else if constexpr (Mode == GcmMode::OpenHashSrc) {
            while (rem >= 128) {
                __m256i s0, s1, s2, s3;
                VAES_NEXT4();
                VAES_STITCHED(sp);
                VAES_XOR_STORE(sp, dp);
                sp += 128; dp += 128; rem -= 128;
            }
        } else {
            while (rem >= 128) {
                __m256i s0, s1, s2, s3;
                VAES_NEXT4();
                VAES_RND4(1); VAES_RND4(2); VAES_RND4(3); VAES_RND4(4); VAES_RND4(5);
                VAES_RND4(6); VAES_RND4(7); VAES_RND4(8); VAES_RND4(9);
                VAES_FINISH_TAIL();
                VAES_XOR_STORE(sp, dp);
                sp += 128; dp += 128; rem -= 128;
            }
        }

        #undef VAES_XOR_STORE
        #undef VAES_STITCHED
        #undef VAES_FINISH_TAIL
        #undef VAES_NEXT4
        #undef VAES_RND4

        if (rem > 0) {
            const __m128i cur_j0_le = _mm_sub_epi32(_mm256_castsi256_si128(ctr_pair), _mm_set_epi32(1, 0, 0, 0));
            const __m128i swap128 = _mm_set_epi8(12, 13, 14, 15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
            alignas(16) std::uint8_t next_j0[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(next_j0), _mm_shuffle_epi8(cur_j0_le, swap128));
            return gctr_4way_sse_stitched<Mode, Rounds>(next_j0, std::span<const std::uint8_t>(sp, rem), dp, y);
        }
        return y;
    }
#endif

    template <GcmMode Mode, int Rounds>
    inline __m128i gctr_4way_sse_stitched(
        const std::uint8_t j0_bytes[16],
        std::span<const std::uint8_t> src,
        std::uint8_t* dst,
        __m128i y) const noexcept {
        const __m128i swap_ctr = _mm_set_epi8(12, 13, 14, 15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const __m128i inc1 = _mm_set_epi32(1, 0, 0, 0);
        const __m128i mask = bswap16_mask();
        __m128i ctr_le = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(j0_bytes)), swap_ctr);

        const std::uint8_t* sp = src.data();
        std::uint8_t* dp = dst;
        std::size_t rem = src.size();

        auto next_4_ctrs = [&](__m128i& s0, __m128i& s1, __m128i& s2, __m128i& s3) noexcept {
            const __m128i c0 = _mm_add_epi32(ctr_le, inc1);
            const __m128i c1 = _mm_add_epi32(c0, inc1);
            const __m128i c2 = _mm_add_epi32(c1, inc1);
            const __m128i c3 = _mm_add_epi32(c2, inc1);
            ctr_le = c3;
            s0 = _mm_xor_si128(_mm_shuffle_epi8(c0, swap_ctr), rk[0]);
            s1 = _mm_xor_si128(_mm_shuffle_epi8(c1, swap_ctr), rk[0]);
            s2 = _mm_xor_si128(_mm_shuffle_epi8(c2, swap_ctr), rk[0]);
            s3 = _mm_xor_si128(_mm_shuffle_epi8(c3, swap_ctr), rk[0]);
        };

        auto aes_round4 = [&](__m128i& s0, __m128i& s1, __m128i& s2, __m128i& s3, std::size_t r) noexcept {
            const __m128i kr = rk[r];
            s0 = _mm_aesenc_si128(s0, kr);
            s1 = _mm_aesenc_si128(s1, kr);
            s2 = _mm_aesenc_si128(s2, kr);
            s3 = _mm_aesenc_si128(s3, kr);
        };

        auto finish_aes_tail = [&](__m128i& s0, __m128i& s1, __m128i& s2, __m128i& s3) noexcept {
            for (std::size_t r = 10; r < static_cast<std::size_t>(Rounds); ++r) {
                aes_round4(s0, s1, s2, s3, r);
            }
            const __m128i klast = rk[Rounds];
            s0 = _mm_aesenclast_si128(s0, klast);
            s1 = _mm_aesenclast_si128(s1, klast);
            s2 = _mm_aesenclast_si128(s2, klast);
            s3 = _mm_aesenclast_si128(s3, klast);
        };

        auto stitched_step = [&](__m128i& s0, __m128i& s1, __m128i& s2, __m128i& s3, const std::uint8_t* gp) noexcept {
            aes_round4(s0, s1, s2, s3, 1);
            const __m128i a0 = _mm_xor_si128(y, _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 0)), mask));
            __m128i lo  = _mm_clmulepi64_si128(a0, hp[3], 0x00);
            __m128i hi  = _mm_clmulepi64_si128(a0, hp[3], 0x11);
            __m128i mid = _mm_clmulepi64_si128(karatsuba_xor(a0), hp[11], 0x00);

            aes_round4(s0, s1, s2, s3, 2);
            const __m128i a1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 16)), mask);
            lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(a1, hp[2], 0x00));
            hi = _mm_xor_si128(hi, _mm_clmulepi64_si128(a1, hp[2], 0x11));

            aes_round4(s0, s1, s2, s3, 3);
            mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(karatsuba_xor(a1), hp[10], 0x00));

            aes_round4(s0, s1, s2, s3, 4);
            const __m128i a2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 32)), mask);
            lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(a2, hp[1], 0x00));
            hi = _mm_xor_si128(hi, _mm_clmulepi64_si128(a2, hp[1], 0x11));

            aes_round4(s0, s1, s2, s3, 5);
            mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(karatsuba_xor(a2), hp[9], 0x00));

            aes_round4(s0, s1, s2, s3, 6);
            const __m128i a3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(gp + 48)), mask);
            lo = _mm_xor_si128(lo, _mm_clmulepi64_si128(a3, hp[0], 0x00));
            hi = _mm_xor_si128(hi, _mm_clmulepi64_si128(a3, hp[0], 0x11));

            aes_round4(s0, s1, s2, s3, 7);
            mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(karatsuba_xor(a3), hp[8], 0x00));

            aes_round4(s0, s1, s2, s3, 8);
            aes_round4(s0, s1, s2, s3, 9);
            y = reduce_256(lo, hi, mid);
            finish_aes_tail(s0, s1, s2, s3);
        };

        if constexpr (Mode == GcmMode::SealHashDst) {
            if (rem >= 64) {
                __m128i s0, s1, s2, s3;
                next_4_ctrs(s0, s1, s2, s3);
                for (std::size_t r = 1; r < 10; ++r) aes_round4(s0, s1, s2, s3, r);
                finish_aes_tail(s0, s1, s2, s3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 0),  _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 0)),  s0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16)), s1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32)), s2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48)), s3));
                const std::uint8_t* prev_ct = dp;
                sp += 64; dp += 64; rem -= 64;

                while (rem >= 64) {
                    next_4_ctrs(s0, s1, s2, s3);
                    stitched_step(s0, s1, s2, s3, prev_ct);
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 0),  _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 0)),  s0));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16)), s1));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32)), s2));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48)), s3));
                    prev_ct = dp;
                    sp += 64; dp += 64; rem -= 64;
                }
                y = ghash_4blocks(y, prev_ct);
            }
        } else if constexpr (Mode == GcmMode::OpenHashSrc) {
            while (rem >= 64) {
                __m128i s0, s1, s2, s3;
                next_4_ctrs(s0, s1, s2, s3);
                stitched_step(s0, s1, s2, s3, sp);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 0),  _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 0)),  s0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16)), s1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32)), s2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48)), s3));
                sp += 64; dp += 64; rem -= 64;
            }
        } else {
            while (rem >= 64) {
                __m128i s0, s1, s2, s3;
                next_4_ctrs(s0, s1, s2, s3);
                for (std::size_t r = 1; r < 10; ++r) aes_round4(s0, s1, s2, s3, r);
                finish_aes_tail(s0, s1, s2, s3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 0),  _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 0)),  s0));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16)), s1));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32)), s2));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48), _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48)), s3));
                sp += 64; dp += 64; rem -= 64;
            }
        }

        while (rem >= 16) {
            ctr_le = _mm_add_epi32(ctr_le, inc1);
            const __m128i s = encrypt_block_vec(_mm_shuffle_epi8(ctr_le, swap_ctr));
            const __m128i in_blk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp));
            const __m128i out_blk = _mm_xor_si128(in_blk, s);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), out_blk);
            if constexpr (Mode == GcmMode::SealHashDst) {
                y = gmul_1(_mm_xor_si128(y, _mm_shuffle_epi8(out_blk, mask)), hp[0], hp[8]);
            } else if constexpr (Mode == GcmMode::OpenHashSrc) {
                y = gmul_1(_mm_xor_si128(y, _mm_shuffle_epi8(in_blk, mask)), hp[0], hp[8]);
            }
            sp += 16;
            dp += 16;
            rem -= 16;
        }

        if (rem > 0) {
            ctr_le = _mm_add_epi32(ctr_le, inc1);
            alignas(16) std::uint8_t ek[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(ek), encrypt_block_vec(_mm_shuffle_epi8(ctr_le, swap_ctr)));
            alignas(16) std::uint8_t tail[16]{};
            for (std::size_t i = 0; i < rem; ++i) {
                const std::uint8_t src_b = sp[i];
                const std::uint8_t dst_b = static_cast<std::uint8_t>(src_b ^ ek[i]);
                dp[i] = dst_b;
                tail[i] = (Mode == GcmMode::OpenHashSrc) ? src_b : dst_b;
            }
            if constexpr (Mode != GcmMode::CtrOnly) {
                y = gmul_1(_mm_xor_si128(y, _mm_shuffle_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(tail)), mask)), hp[0], hp[8]);
            }
        }
        return y;
    }

#if defined(__clang__) || defined(__GNUC__)
    static inline bool vaes_available() noexcept {
#if defined(__AVX2__) && defined(__VAES__) && defined(__VPCLMULQDQ__)
        return true;
#else
        static const bool enabled = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("vaes") &&
                                    __builtin_cpu_supports("vpclmulqdq");
        return enabled;
#endif
    }

    static inline bool wide_vaes_available() noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
        return true;
#else
        static const bool enabled = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                                    __builtin_cpu_supports("avx512dq");
        return enabled;
#endif
    }

    // Four independent GF(2^128) accumulators avoid a horizontal reduction in
    // every iteration. Lane j hashes blocks j, j+4, j+8, ... at stride H^4.
    // Only the final fold weights the lanes by H^4, H^3, H^2, H respectively.
    __attribute__((target("avx512f,avx512bw,avx512dq,vaes,vpclmulqdq")))
    static inline __m128i xor_lanes(__m512i v) noexcept {
        const auto halves = _mm256_xor_si256(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64(v, 1));
        return _mm_xor_si128(_mm256_castsi256_si128(halves), _mm256_extracti128_si256(halves, 1));
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,vaes,vpclmulqdq")))
    static inline __m512i cross512(__m512i v) noexcept {
        return _mm512_xor_si512(v, _mm512_shuffle_epi32(v, static_cast<_MM_PERM_ENUM>(0x4e)));
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,vaes,vpclmulqdq")))
    static inline __m512i reduce512(__m512i lo, __m512i hi, __m512i mid) noexcept {
        const auto poly = _mm512_broadcast_i32x4(_mm_set_epi64x(static_cast<long long>(0xC200000000000000ULL), 1));
        mid = _mm512_ternarylogic_epi32(mid, lo, hi, 0x96);
        lo = _mm512_xor_si512(lo, _mm512_bslli_epi128(mid, 8));
        hi = _mm512_xor_si512(hi, _mm512_bsrli_epi128(mid, 8));
        const auto m = _mm512_xor_si512(_mm512_shuffle_epi32(lo, static_cast<_MM_PERM_ENUM>(0x4e)),
                                        _mm512_clmulepi64_epi128(lo, poly, 0x10));
        return _mm512_ternarylogic_epi32(hi, _mm512_clmulepi64_epi128(m, poly, 0x10),
                                         _mm512_shuffle_epi32(m, static_cast<_MM_PERM_ENUM>(0x4e)), 0x96);
    }

    template <GcmMode Mode, int Rounds>
    __attribute__((target("avx512f,avx512bw,avx512dq,vaes,vpclmulqdq")))
    __m128i gctr_16way_vaes_stitched(
        const std::uint8_t j0_bytes[16], std::span<const std::uint8_t> src,
        std::uint8_t* dst, __m128i y) const noexcept {
        const auto swap_ctr = _mm_set_epi8(12, 13, 14, 15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const auto swap = _mm512_broadcast_i32x4(swap_ctr);
        const auto little = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(j0_bytes)), swap_ctr);
        auto base = _mm512_add_epi32(_mm512_broadcast_i32x4(little),
            _mm512_set_epi32(4,0,0,0, 3,0,0,0, 2,0,0,0, 1,0,0,0));
        const auto step = _mm512_broadcast_i32x4(_mm_set_epi32(4, 0, 0, 0));

        [[maybe_unused]] __m512i weights[4], cross[4];
        [[maybe_unused]] auto first = _mm512_zextsi128_si512(y);
        [[maybe_unused]] auto acc = _mm512_setzero_si512();
        if constexpr (Mode != GcmMode::CtrOnly) {
            // Derive the two extra powers per invocation, keeping the shared
            // key schedule compact on all architectures and short messages.
            weights[0] = _mm512_broadcast_i32x4(gmul_1(hp[7], hp[7], hp[15]));
            weights[1] = _mm512_broadcast_i32x4(gmul_1(hp[3], hp[7], hp[15]));
            weights[2] = _mm512_broadcast_i32x4(hp[7]);
            weights[3] = _mm512_broadcast_i32x4(hp[3]);
            for (int i = 0; i < 4; ++i) cross[i] = cross512(weights[i]);
        }

        const auto* keys = rk;
        for (; src.size() >= 256; src = src.subspan(256), dst += 256) {
            __m512i block[4];
            const auto initial = _mm512_broadcast_i32x4(keys[0]);
            for (int i = 0; i < 4; ++i) {
                block[i] = _mm512_xor_si512(_mm512_shuffle_epi8(base, swap), initial);
                base = _mm512_add_epi32(base, step);
            }
            #pragma clang loop unroll(full)
            for (int round = 1; round < Rounds; ++round) {
                const auto key = _mm512_broadcast_i32x4(keys[round]);
                for (auto& b : block) b = _mm512_aesenc_epi128(b, key);
            }
            const auto last = _mm512_broadcast_i32x4(keys[Rounds]);
            for (int i = 0; i < 4; ++i) {
                const auto in = _mm512_loadu_si512(src.data() + 64 * i);
                const auto out = _mm512_xor_si512(in, _mm512_aesenclast_epi128(block[i], last));
                _mm512_storeu_si512(dst + 64 * i, out);
                if constexpr (Mode != GcmMode::CtrOnly) {
                    const auto ct = Mode == GcmMode::OpenHashSrc ? in : out;
                    block[i] = _mm512_shuffle_epi8(ct, _mm512_broadcast_i32x4(bswap16_mask()));
                }
            }
            if constexpr (Mode != GcmMode::CtrOnly) {
                // S' = S*H^16 + A*H^12 + B*H^8 + C*H^4 + D, lane by lane.
                const __m512i terms[]{acc, _mm512_xor_si512(block[0], first), block[1], block[2]};
                first = _mm512_setzero_si512();
                auto lo = _mm512_setzero_si512();
                auto hi = _mm512_setzero_si512();
                auto mid = _mm512_setzero_si512();
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) {
                    lo = _mm512_xor_si512(lo, _mm512_clmulepi64_epi128(terms[i], weights[i], 0x00));
                    hi = _mm512_xor_si512(hi, _mm512_clmulepi64_epi128(terms[i], weights[i], 0x11));
                    mid = _mm512_xor_si512(mid, _mm512_clmulepi64_epi128(cross512(terms[i]), cross[i], 0x00));
                }
                acc = _mm512_xor_si512(reduce512(lo, hi, mid), block[3]);
            }
        }
        if constexpr (Mode != GcmMode::CtrOnly) {
            const auto h = _mm512_loadu_si512(hp);
            const auto powers = _mm512_shuffle_i64x2(h, h, 0x1b);
            y = reduce_256(xor_lanes(_mm512_clmulepi64_epi128(acc, powers, 0x00)),
                           xor_lanes(_mm512_clmulepi64_epi128(acc, powers, 0x11)),
                           xor_lanes(_mm512_clmulepi64_epi128(cross512(acc), cross512(powers), 0x00)));
        }
        if (src.empty()) return y;
        // Existing fast paths handle one block and multiples of four.
        // Avoid cascading through narrower loops for irregular tails.
        if constexpr (Mode != GcmMode::CtrOnly) {
            const auto n = src.size();
            if (n != 16 && (n & 63) != 0) {
                return gctr_vaes_tail(base, src, dst, y, Mode == GcmMode::OpenHashSrc);
            }
        }
        alignas(16) std::uint8_t next[16];
        const auto ctr = _mm_sub_epi32(_mm512_castsi512_si128(base), _mm_set_epi32(1, 0, 0, 0));
        _mm_store_si128(reinterpret_cast<__m128i*>(next), _mm_shuffle_epi8(ctr, swap_ctr));
        return gctr_8way_vaes_stitched<Mode, Rounds>(next, src, dst, y);
    }

    __attribute__((target("avx512f,avx512bw,avx512dq,vaes,vpclmulqdq"), noinline))
    __m128i gctr_vaes_tail(
        __m512i base, std::span<const std::uint8_t> src,
        std::uint8_t* dst, __m128i y, bool opening) const noexcept {
        const auto swap_ctr = _mm_set_epi8(12, 13, 14, 15, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0);
        const auto swap = _mm512_broadcast_i32x4(swap_ctr);
        const auto step = _mm512_broadcast_i32x4(_mm_set_epi32(4, 0, 0, 0));
        std::size_t off = 0;
        // Up to 255 bytes need at most two batches of eight
        // blocks. Keep these in VAES registers, masking the final load and
        // store. A partial block is zero-padded only for authentication.
        while (off < src.size()) {
            const auto n = std::min<std::size_t>(128, src.size() - off);
            // Each shift count is in [0, 63]. Form the second address only
            // when there is at least one byte beyond the first vector.
            const auto k0 = ~std::uint64_t{0} >> (64 - std::min<std::size_t>(n, 64));
            auto s0 = _mm512_xor_si512(_mm512_shuffle_epi8(base, swap), _mm512_broadcast_i32x4(rk[0]));
            base = _mm512_add_epi32(base, step);
            auto s1 = _mm512_xor_si512(_mm512_shuffle_epi8(base, swap), _mm512_broadcast_i32x4(rk[0]));
            base = _mm512_add_epi32(base, step);
            for (int round = 1; round < rounds; ++round) {
                const auto key = _mm512_broadcast_i32x4(rk[round]);
                s0 = _mm512_aesenc_epi128(s0, key);
                s1 = _mm512_aesenc_epi128(s1, key);
            }
            const auto last = _mm512_broadcast_i32x4(rk[rounds]);
            const auto in0 = _mm512_maskz_loadu_epi8(k0, src.data() + off);
            const auto out0 = _mm512_xor_si512(in0, _mm512_aesenclast_epi128(s0, last));
            _mm512_mask_storeu_epi8(dst + off, k0, out0);
            s0 = opening ? in0 : _mm512_maskz_mov_epi8(k0, out0);
            if (n > 64) {
                const auto k1 = ~std::uint64_t{0} >> (128 - n);
                const auto in1 = _mm512_maskz_loadu_epi8(k1, src.data() + off + 64);
                const auto out1 = _mm512_xor_si512(in1, _mm512_aesenclast_epi128(s1, last));
                _mm512_mask_storeu_epi8(dst + off + 64, k1, out1);
                s1 = opening ? in1 : _mm512_maskz_mov_epi8(k1, out1);
            } else {
                s1 = _mm512_setzero_si512();
            }
            const auto bswap = _mm512_broadcast_i32x4(bswap16_mask());
            const auto a = _mm512_xor_si512(_mm512_shuffle_epi8(s0, bswap), _mm512_zextsi128_si512(y));
            const auto b = _mm512_shuffle_epi8(s1, bswap);
            // For m = ceil(n/16), weight the blocks by H^m through H.
            // Permute whole 128-bit pairs. Extra lanes have zero input.
            const auto start = _mm512_set1_epi64(static_cast<long long>((n - 1) / 16 * 2));
            const auto idx = _mm512_add_epi64(start, _mm512_setr_epi64(0, 1, -2, -1, -4, -3, -6, -5));
            const auto low = _mm512_loadu_si512(hp);
            const auto high = _mm512_loadu_si512(hp + 4);
            const auto ha = _mm512_permutex2var_epi64(low, idx, high);
            // Swap the source vectors for the second four powers, which
            // subtracts eight modulo sixteen from each 64-bit lane index.
            const auto hb = _mm512_permutex2var_epi64(high, idx, low);
            const auto lo = _mm512_xor_si512(_mm512_clmulepi64_epi128(a, ha, 0x00), _mm512_clmulepi64_epi128(b, hb, 0x00));
            const auto hi = _mm512_xor_si512(_mm512_clmulepi64_epi128(a, ha, 0x11), _mm512_clmulepi64_epi128(b, hb, 0x11));
            const auto mid = _mm512_xor_si512(_mm512_clmulepi64_epi128(cross512(a), cross512(ha), 0x00),
                                              _mm512_clmulepi64_epi128(cross512(b), cross512(hb), 0x00));
            y = reduce_256(xor_lanes(lo), xor_lanes(hi), xor_lanes(mid));
            off += n;
        }
        return y;
    }
#endif

    template <GcmMode Mode, int Rounds>
    inline __m128i gctr_stitched(
        const std::uint8_t j0_bytes[16],
        std::span<const std::uint8_t> src,
        std::uint8_t* dst,
        __m128i y) const noexcept {
#if defined(__clang__) || defined(__GNUC__)
        if (src.size() >= 128 && vaes_available()) {
            if (src.size() >= 512 && wide_vaes_available()) {
                return gctr_16way_vaes_stitched<Mode, Rounds>(j0_bytes, src, dst, y);
            }
            return gctr_8way_vaes_stitched<Mode, Rounds>(j0_bytes, src, dst, y);
        }
#endif
        return gctr_4way_sse_stitched<Mode, Rounds>(j0_bytes, src, dst, y);
    }

    inline std::array<std::uint8_t, 16> finalize_tag(
        __m128i y, std::size_t aad_len, std::size_t ct_len, const std::uint8_t j0_bytes[16]) const noexcept {
        alignas(16) std::uint8_t len_blk[16];
        write_u64_be(len_blk, static_cast<std::uint64_t>(aad_len) * 8ULL);
        write_u64_be(len_blk + 8, static_cast<std::uint64_t>(ct_len) * 8ULL);
        const __m128i mask = bswap16_mask();
        y = gmul_1(_mm_xor_si128(y, _mm_shuffle_epi8(_mm_load_si128(reinterpret_cast<const __m128i*>(len_blk)), mask)), hp[0], hp[8]);
        __m128i s = _mm_shuffle_epi8(y, mask);
        __m128i ej0 = encrypt_block_vec(_mm_loadu_si128(reinterpret_cast<const __m128i*>(j0_bytes)));
        std::array<std::uint8_t, 16> tag{};
        _mm_storeu_si128(reinterpret_cast<__m128i*>(tag.data()), _mm_xor_si128(s, ej0));
        return tag;
    }
};

#else

// Some x86 build profiles enable only one of AES-NI and PCLMULQDQ.
// Use each independently when the stitched backend is unavailable.
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__AES__)
#define FSUS_X86_AES_ROUNDS 1

inline std::uint32_t aes_sub_word(std::uint32_t word) noexcept {
    // The four columns are identical, so ShiftRows has no effect.
    const auto repeated = _mm_set1_epi32(std::bit_cast<int>(word));
    return static_cast<std::uint32_t>(_mm_cvtsi128_si32(_mm_aesenclast_si128(repeated, _mm_setzero_si128())));
}

#else

// Bit-sliced FIPS 197 substitution, one input bit per plane.
// Use z=0x5c and t=0xa2 in the AES field,
// where z^4=z+1 and t^2=t+z^3. Each byte is a+b*t in this basis.
using AesPlanes = std::array<std::uint64_t, 8>;

constexpr AesPlanes aes_sub_planes(const AesPlanes& x) noexcept {
    using Word = std::uint64_t;
    struct Nibble { Word u, v, w, h; };
    // Polynomial product mod z^4+z+1.
    const auto mul = [](Nibble a, Nibble b) {
        const auto c0 = a.u & b.u;
        const auto c1 = (a.u & b.v) ^ (a.v & b.u);
        const auto c2 = (a.u & b.w) ^ (a.v & b.v) ^ (a.w & b.u);
        const auto c3 = (a.u & b.h) ^ (a.v & b.w) ^ (a.w & b.v) ^ (a.h & b.u);
        const auto c4 = (a.v & b.h) ^ (a.w & b.w) ^ (a.h & b.v);
        const auto c5 = (a.w & b.h) ^ (a.h & b.w);
        const auto c6 = a.h & b.h;
        return Nibble{c0 ^ c4, c1 ^ c4 ^ c5, c2 ^ c5 ^ c6, c3 ^ c6};
    };
    // Convert from the AES polynomial basis into the two nibbles.
    const auto& [p0, p1, p2, p3, p4, p5, p6, p7] = x;
    const Nibble b{p4 ^ p5 ^ p6, p1 ^ p4 ^ p6 ^ p7, p2 ^ p3 ^ p5 ^ p7, p5 ^ p7};
    const Nibble a{p0 ^ b.h, p2, b.w ^ p4 ^ p6, p3 ^ p4};
    // N = a^2 + a*b + z^3*b^2. Its inverse is N^14 with zero mapped to zero.
    const auto ab = mul(a, b);
    const auto u = ab.u ^ a.u ^ a.w ^ b.w;
    const auto v = ab.v ^ a.w ^ b.v ^ b.w ^ b.h;
    const auto w = ab.w ^ a.v ^ a.h ^ b.v;
    const auto h = ab.h ^ a.h ^ b.u ^ b.w ^ b.h;
    const auto d = (u & v) ^ (u & w) ^ h;
    const auto e = v ^ w ^ h ^ (v & w & h);
    const Nibble inv{u ^ e ^ (u & w) ^ (v & w) ^ (u & v & w),
                     d ^ (v & w) ^ (v & h) ^ (u & v & h),
                     d ^ w ^ (u & h) ^ (u & w & h),
                     e ^ (u & h) ^ (v & h) ^ (w & h)};
    // Multiply the conjugate (a+b)+b*t by 1/N, convert back to the
    // AES polynomial basis and apply the affine transform in one step.
    const auto l = mul(Nibble{a.u ^ b.u, a.v ^ b.v, a.w ^ b.w, a.h ^ b.h}, inv);
    const auto r = mul(b, inv);
    const Word q0 = l.u ^ l.w ^ r.w;
    const Word q4 = l.u ^ l.v ^ l.h ^ r.u ^ r.v;
    const Word q1 = q4 ^ l.w;
    const Word q2 = l.u ^ l.h ^ r.v ^ r.w;
    const Word q3 = l.u ^ l.w ^ r.v;
    const Word q7 = l.v ^ l.w;
    const Word q5 = q7 ^ l.h ^ r.v ^ r.w ^ r.h;
    const Word q6 = r.u ^ r.w ^ r.h;
    // 0x63 is the constant part of the AES affine map.
    return {~q0, ~q1, q2, q3, q4, ~q5, ~q6, q7};
}

constexpr std::uint64_t aes_sub_bytes8(std::uint64_t x) noexcept {
    constexpr std::uint64_t mask = 0x0101010101010101ULL;
    AesPlanes p{};
    for (unsigned i = 0; i < 8; ++i) p[i] = (x >> i) & mask;
    const auto q = aes_sub_planes(p);
    std::uint64_t y = 0;
    for (unsigned i = 0; i < 8; ++i) y |= (q[i] & mask) << i;
    return y;
}

// The reference table exists only in this compile-time check. Exercise
// every byte value in every lane with distinct neighbouring bytes.
static_assert([] {
    constexpr std::array<std::uint8_t, 256> reference = {
        0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
        0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
        0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
        0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
        0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
        0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
        0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
        0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
        0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
        0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
        0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
        0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
        0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
        0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
        0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
        0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16
    };
    for (unsigned i = 0; i < 256; ++i) {
        std::uint64_t in = 0, expected = 0;
        for (unsigned lane = 0; lane < 8; ++lane) {
            const auto b = static_cast<std::uint8_t>(i + 29 * lane);
            in |= std::uint64_t{b} << (lane * 8);
            expected |= std::uint64_t{reference[b]} << (lane * 8);
        }
        if (aes_sub_bytes8(in) != expected) return false;
    }
    return true;
}());

// Transpose eight independent 8x8 matrices. Applying this twice is the identity.
constexpr void aes_transpose(AesPlanes& p) noexcept {
    const auto swap_bits = [&](unsigned i, unsigned j, unsigned n, std::uint64_t mask) {
        const auto d = ((p[i] >> n) ^ p[j]) & mask;
        p[i] ^= d << n;
        p[j] ^= d;
    };
    for (unsigned i = 0; i < 8; i += 2) swap_bits(i, i + 1, 1, 0x5555555555555555ULL);
    for (unsigned i : {0, 1, 4, 5}) swap_bits(i, i + 2, 2, 0x3333333333333333ULL);
    for (unsigned i = 0; i < 4; ++i) swap_bits(i, i + 4, 4, 0x0f0f0f0f0f0f0f0fULL);
}

// Each input word holds two adjacent rows of one column per block.
// The transpose orders rows 0,2,1,3. Swap the middle two nibbles.
constexpr void aes_swap_rows(AesPlanes& x) noexcept {
    for (auto& lane : x) {
        const auto t = ((lane >> 4) ^ lane) & 0x00f000f000f000f0ULL;
        lane ^= t ^ (t << 4);
    }
}

constexpr std::size_t aes_pair_offset(std::size_t i) noexcept {
    return 4 * (i & 3) + 2 * (i >> 2);
}

inline AesPlanes aes_load_planes(const std::uint8_t* src, std::size_t blocks) noexcept {
    AesPlanes x{};
    for (std::size_t b = 0; b < blocks; ++b) {
        for (std::size_t i = 0; i < 8; ++i) {
            x[i] |= std::uint64_t{read_u16_le(src + 16 * b + aes_pair_offset(i))} << (16 * b);
        }
    }
    aes_transpose(x);
    aes_swap_rows(x);
    return x;
}

inline std::uint32_t aes_sub_word(std::uint32_t word) noexcept {
    return static_cast<std::uint32_t>(aes_sub_bytes8(word));
}

#endif

template<std::size_t KeyBytes>
void aes_expand_fallback(std::span<std::uint8_t, 240> rk,
                       std::span<const std::uint8_t, KeyBytes> key) noexcept {
    static_assert(KeyBytes == 16 || KeyBytes == 32);
    constexpr std::size_t rounds = KeyBytes / 4 + 6;
    constexpr std::size_t used = 16 * (rounds + 1);
    std::memmove(rk.data(), key.data(), KeyBytes);
    // A reused context may still contain the tail of a previous AES-256 schedule.
    if constexpr (KeyBytes == 16) secure_zero(rk.subspan(used));

    // FIPS 197 KeyExpansion, with each group of four bytes loaded little-endian.
    std::uint8_t rcon = 1;
    std::uint32_t t = read_u32_le(rk.data() + KeyBytes - 4);
    for (std::size_t pos = KeyBytes; pos < used; pos += 4) {
        if (pos % KeyBytes == 0) {
            t = std::rotr(aes_sub_word(t), 8) ^ rcon;
            rcon = static_cast<std::uint8_t>((rcon << 1) ^ ((rcon & 0x80u) ? 0x1Bu : 0u));
        } else if (KeyBytes == 32 && pos % KeyBytes == 16) {
            t = aes_sub_word(t);
        }
        t ^= read_u32_le(rk.data() + pos - KeyBytes);
        write_u32_le(rk.data() + pos, t);
    }

#if !defined(FSUS_X86_AES_ROUNDS)
    // Transpose up to four complete round keys together. All reads of this
    // group finish before its masks replace the corresponding schedule bytes.
    AesPlanes keys;
    for (std::size_t pos = 0; pos < used; pos += 64) {
        auto* group = rk.data() + pos;
        const auto n = std::min<std::size_t>(4, (used - pos) / 16);
        keys = aes_load_planes(group, n);
        for (std::size_t b = 0; b < n; ++b) {
            for (std::size_t i = 0; i < 8; ++i) {
                write_u16_le(group + 16 * b + 2 * i, static_cast<std::uint16_t>(keys[i] >> (16 * b)));
            }
        }
    }
    sec::secure_zero(keys.data(), sizeof(keys));
#endif
}

// The view is local to a synchronous operation. Its owner holds every round key.
struct AesFallbackView {
    std::span<const std::uint8_t, 240> rk;
    std::uint8_t rounds;

#if defined(FSUS_X86_AES_ROUNDS)
    void encrypt_blocks(const std::uint8_t* src, std::uint8_t* dst, std::size_t count) const noexcept {
        const auto round_key = [&](unsigned r) {
            return _mm_loadu_si128(reinterpret_cast<const __m128i*>(rk.data() + 16 * r));
        };
        while (count) {
            const auto n = std::min<std::size_t>(4, count);
            __m128i x[4];
            for (std::size_t i = 0; i < n; ++i) {
                const auto block = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 16));
                x[i] = _mm_xor_si128(block, round_key(0));
            }
            for (unsigned r = 1; r < rounds; ++r) {
                const auto key = round_key(r);
                for (std::size_t i = 0; i < n; ++i) x[i] = _mm_aesenc_si128(x[i], key);
            }
            for (std::size_t i = 0; i < n; ++i) {
                const auto block = _mm_aesenclast_si128(x[i], round_key(rounds));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 16), block);
            }
            src += 16 * n;
            dst += 16 * n;
            count -= n;
        }
    }
#else
    // Plane bit 16*b + 4*r + c is row r, column c of block b.
    void encrypt_blocks(const std::uint8_t* src, std::uint8_t* dst, std::size_t count) const noexcept {
        std::array<AesPlanes, 2> scratch;
        auto& [x, delta] = scratch;
        const auto add_key = [&](unsigned r) {
            for (unsigned i = 0; i < 8; ++i) {
                x[i] ^= 0x0001000100010001ULL * read_u16_le(rk.data() + 16 * r + 2 * i);
            }
        };
        while (count) {
            const auto n = std::min<std::size_t>(4, count);
            x = aes_load_planes(src, n);
            add_key(0);
            for (unsigned round = 1; round <= rounds; ++round) {
                x = aes_sub_planes(x);
                for (auto& p : x) {
                    // ShiftRows rotates nibbles in rows 2,3 by two, then rows 1,3 by one.
                    const auto d = ((p >> 2) ^ p) & 0x3300330033003300ULL;
                    p ^= d ^ (d << 2);
                    p = (p & 0x0f0f0f0f0f0f0f0fULL) | ((p >> 1) & 0x7070707070707070ULL) |
                        ((p << 3) & 0x8080808080808080ULL);
                }
                if (round != rounds) {
                    // MixColumns: next row XOR the opposite pair XOR xtime(this XOR next).
                    for (unsigned i = 0; i < 8; ++i) {
                        const auto next = ((x[i] >> 4) & 0x0fff0fff0fff0fffULL) |
                                          ((x[i] << 12) & 0xf000f000f000f000ULL);
                        delta[i] = x[i] ^ next;
                        x[i] = next ^ ((delta[i] >> 8) & 0x00ff00ff00ff00ffULL) ^
                                      ((delta[i] << 8) & 0xff00ff00ff00ff00ULL);
                    }
                    // xtime reduces the high coefficient with x^4 + x^3 + x + 1.
                    x[0] ^= delta[7];        x[1] ^= delta[0] ^ delta[7];
                    x[2] ^= delta[1];        x[3] ^= delta[2] ^ delta[7];
                    x[4] ^= delta[3] ^ delta[7]; x[5] ^= delta[4];
                    x[6] ^= delta[5];        x[7] ^= delta[6];
                }
                add_key(round);
            }
            aes_swap_rows(x);
            aes_transpose(x);
            for (std::size_t b = 0; b < n; ++b) {
                for (std::size_t i = 0; i < 8; ++i) {
                    write_u16_le(dst + 16 * b + aes_pair_offset(i),
                                 static_cast<std::uint16_t>(x[i] >> (16 * b)));
                }
            }
            src += 16 * n;
            dst += 16 * n;
            count -= n;
        }
        sec::secure_zero(scratch.data(), sizeof(scratch));
    }
#endif

    [[nodiscard]] std::array<std::uint8_t, 16> encrypt_block(std::span<const std::uint8_t, 16> in) const noexcept {
        std::array<std::uint8_t, 16> out;
        encrypt_blocks(in.data(), out.data(), 1);
        return out;
    }
};

#undef FSUS_X86_AES_ROUNDS

__extension__ using GhashWide = unsigned __int128;

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__PCLMUL__)
inline GhashWide clmul64(std::uint64_t x, std::uint64_t y) noexcept {
    const auto a = _mm_cvtsi64_si128(std::bit_cast<std::int64_t>(x));
    const auto b = _mm_cvtsi64_si128(std::bit_cast<std::int64_t>(y));
    return std::bit_cast<GhashWide>(_mm_clmulepi64_si128(a, b, 0));
}
#else
// Software carry-less product on 64-bit targets. A residue class has
// one coefficient every four bits. Omit one nibble from x so at most
// fifteen partial products can meet in any digit of an integer product.
// Mask off the parity bits before adding the omitted terms over GF(2).
inline GhashWide clmul64(std::uint64_t x, std::uint64_t y) noexcept {
    constexpr std::uint64_t stripe = 0x1111111111111111ULL;
    constexpr auto wide = static_cast<GhashWide>(stripe) | (static_cast<GhashWide>(stripe) << 64);
    GhashWide result = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const auto mask = sec::ct_barrier_u64(0ULL - ((x >> i) & 1));
        result ^= static_cast<GhashWide>(mask & y) << i;
    }
    x &= ~std::uint64_t{15};
    for (unsigned i = 0; i < 4; ++i) {
        GhashWide products = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const auto a = x & (stripe << j);
            const auto b = y & (stripe << ((i + 4 - j) & 3));
            products ^= static_cast<GhashWide>(a) * b;
        }
        result ^= products & (wide << i);
    }
    return result;
}
#endif

std::array<std::uint8_t, 16> ghash_mul(const std::array<std::uint8_t, 16>& x, std::span<const std::uint8_t, 16> h) noexcept {
    // In GHASH the first wire bit is the coefficient of x^0.
    const auto x0 = __builtin_bitreverse64(read_u64_be(x.data()));
    const auto x1 = __builtin_bitreverse64(read_u64_be(x.data() + 8));
    const auto h0 = __builtin_bitreverse64(read_u64_be(h.data()));
    const auto h1 = __builtin_bitreverse64(read_u64_be(h.data() + 8));
    const auto a = clmul64(x0, h0);
    const auto b = clmul64(x1, h1);
    const auto mid = clmul64(x0 ^ x1, h0 ^ h1) ^ a ^ b;
    const auto lo = a ^ (mid << 64);
    const auto hi = b ^ (mid >> 64);
    // Fold modulo x^128 + x^7 + x^2 + x + 1, then fold the seven
    // possible overflow bits once more.
    const auto fold = [](GhashWide v) { return v ^ (v << 1) ^ (v << 2) ^ (v << 7); };
    const auto top = (hi >> 127) ^ (hi >> 126) ^ (hi >> 121);
    const auto reduced = lo ^ fold(hi) ^ fold(top);
    std::array<std::uint8_t, 16> out{};
    write_u64_be(out.data(), __builtin_bitreverse64(static_cast<std::uint64_t>(reduced)));
    write_u64_be(out.data() + 8, __builtin_bitreverse64(static_cast<std::uint64_t>(reduced >> 64)));
    return out;
}

// A GCM stream starts with the tag mask (counter 1), then encrypts the
// payload from counter 2. Keep unused keystream across scatter/gather
// boundaries, including the final TLS content type. GCM-SIV instead
// starts at the supplied little-endian counter and has no tag prefix.
template<bool LittleEndian = false>
struct AesCounterStream {
    AesFallbackView key;
    std::array<std::uint8_t, 16> cb;
    std::array<std::uint8_t, 64> stream;
    std::size_t pos = stream.size();

    AesCounterStream(const AesCounterStream&) = delete;
    AesCounterStream& operator=(const AesCounterStream&) = delete;
    AesCounterStream(AesFallbackView ks, const std::uint8_t* start) noexcept : key(ks) {
        std::memcpy(cb.data(), start, 16);
    }

    ~AesCounterStream() {
        secure_zero(stream);
        secure_zero(cb);
    }

    void refill() noexcept {
        auto counter = LittleEndian ? read_u32_le(cb.data()) : read_u32_be(cb.data() + 12);
        for (std::size_t offset = 0; offset < stream.size(); offset += 16) {
            std::memcpy(stream.data() + offset, cb.data(), 16);
            if constexpr (LittleEndian) write_u32_le(cb.data(), ++counter);
            else write_u32_be(cb.data() + 12, ++counter);
        }
        key.encrypt_blocks(stream.data(), stream.data(), 4);
        pos = 0;
    }

    void apply(std::span<const std::uint8_t> src, std::uint8_t* dst) noexcept {
        while (!src.empty()) {
            if (pos == stream.size()) refill();
            const auto bytes = std::min(stream.size() - pos, src.size());
            for (std::size_t i = 0; i < bytes; ++i) dst[i] = src[i] ^ stream[pos + i];
            pos += bytes;
            dst += bytes;
            src = src.subspan(bytes);
        }
    }
};

struct GcmFallback {
    AesCounterStream<> ctr;
    std::array<std::uint8_t, 16> mask;

    GcmFallback(AesFallbackView key, const std::uint8_t* j0) noexcept : ctr(key, j0) {
        ctr.refill();
        std::memcpy(mask.data(), ctr.stream.data(), mask.size());
        ctr.pos = mask.size();
    }

    ~GcmFallback() { secure_zero(mask); }

    void tag(std::span<const std::uint8_t, 16> h, std::span<const std::uint8_t> aad,
             std::span<const std::uint8_t> ct, std::array<std::uint8_t, 16>& out) const noexcept {
        std::array<std::uint8_t, 16> y{};
        const auto absorb = [&](std::span<const std::uint8_t> data) {
            while (!data.empty()) {
                const auto n = std::min(data.size(), y.size());
                for (std::size_t i = 0; i < n; ++i) y[i] ^= data[i];
                y = ghash_mul(y, h);
                data = data.subspan(n);
            }
        };
        absorb(aad);
        absorb(ct);
        write_u64_be(y.data(), read_u64_be(y.data()) ^ (static_cast<std::uint64_t>(aad.size()) * 8));
        write_u64_be(y.data() + 8, read_u64_be(y.data() + 8) ^ (static_cast<std::uint64_t>(ct.size()) * 8));
        y = ghash_mul(y, h);
        for (std::size_t i = 0; i < 16; ++i) out[i] = y[i] ^ mask[i];
        secure_zero(y);
    }
};


#endif

} // namespace

void AesGcmContext::init_aes128(std::span<const std::uint8_t, 16> key) noexcept {
    rounds_ = 10;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    AesGcmArm64View::init_aes128(key, rk_.data(), ghash_powers_.data(), true);
#elif defined(FSUS_X86_AES_GCM)
    AesGcmX86View::init_aes128(key, rk_.data(), ghash_powers_.data(), true);
#else
    aes_expand_fallback(rk_, key);
    std::array<std::uint8_t, 16> zero_blk{};
    AesFallbackView{rk_, rounds_}.encrypt_blocks(zero_blk.data(), ghash_powers_.data(), 1);
#endif
}

void AesGcmContext::init_aes256(std::span<const std::uint8_t, 32> key) noexcept {
    rounds_ = 14;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    AesGcmArm64View::init_aes256(key, rk_.data(), ghash_powers_.data(), true);
#elif defined(FSUS_X86_AES_GCM)
    AesGcmX86View::init_aes256(key, rk_.data(), ghash_powers_.data(), true);
#else
    aes_expand_fallback(rk_, key);
    std::array<std::uint8_t, 16> zero_blk{};
    AesFallbackView{rk_, rounds_}.encrypt_blocks(zero_blk.data(), ghash_powers_.data(), 1);
#endif
}

void AesGcmContext::init_aes128_ecb_only(std::span<const std::uint8_t, 16> key) noexcept {
    rounds_ = 10;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    AesGcmArm64View::init_aes128(key, rk_.data(), ghash_powers_.data(), false);
#elif defined(FSUS_X86_AES_GCM)
    AesGcmX86View::init_aes128(key, rk_.data(), ghash_powers_.data(), false);
#else
    aes_expand_fallback(rk_, key);
#endif
}

void AesGcmContext::init_aes256_ecb_only(std::span<const std::uint8_t, 32> key) noexcept {
    rounds_ = 14;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    AesGcmArm64View::init_aes256(key, rk_.data(), ghash_powers_.data(), false);
#elif defined(FSUS_X86_AES_GCM)
    AesGcmX86View::init_aes256(key, rk_.data(), ghash_powers_.data(), false);
#else
    aes_expand_fallback(rk_, key);
#endif
}

void AesGcmContext::wipe() noexcept {
    secure_zero(std::span<std::uint8_t>(reinterpret_cast<std::uint8_t*>(this), sizeof(*this)));
}

void AesGcmContext::wipe_ecb_only() noexcept {
    secure_zero(rk_);
    rounds_ = 0;
}

std::array<std::uint8_t, 16> AesGcmContext::encrypt_block(std::span<const std::uint8_t, 16> in) const noexcept {
    std::array<std::uint8_t, 16> out{};
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const AesGcmArm64View gcm{
        reinterpret_cast<const uint8x16_t*>(rk_.data()),
        reinterpret_cast<const uint64x2_t*>(ghash_powers_.data()),
        rounds_};
    vst1q_u8(out.data(), gcm.encrypt_block_vec(vld1q_u8(in.data())));
#elif defined(FSUS_X86_AES_GCM)
    const AesGcmX86View gcm{
        reinterpret_cast<const __m128i*>(rk_.data()),
        reinterpret_cast<const __m128i*>(ghash_powers_.data()),
        rounds_};
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.data()),
                     gcm.encrypt_block_vec(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in.data()))));
#else
    const AesFallbackView ks{rk_, rounds_};
    out = ks.encrypt_block(in);
#endif
    return out;
}

void AesGcmContext::encrypt_blocks_ecb(const std::uint8_t* in_blocks, std::uint8_t* out_blocks, std::size_t nblocks) const noexcept {
    if (nblocks == 0) return;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const uint8x16_t* rk = reinterpret_cast<const uint8x16_t*>(rk_.data());
    const std::size_t nr = rounds_;
    auto run_n = [&]<std::size_t N>(const std::uint8_t* src, std::uint8_t* dst) noexcept {
        uint8x16_t s[N];
        for (std::size_t i = 0; i < N; ++i) s[i] = vld1q_u8(src + i * 16);
        for (std::size_t r = 0; r < nr - 1; ++r) {
            const uint8x16_t kr = rk[r];
            for (std::size_t i = 0; i < N; ++i) s[i] = AesGcmArm64View::aes_fused_round(s[i], kr);
        }
        const uint8x16_t k_pen = rk[nr - 1];
        const uint8x16_t k_last = rk[nr];
        for (std::size_t i = 0; i < N; ++i) {
            vst1q_u8(dst + i * 16, veorq_u8(vaeseq_u8(s[i], k_pen), k_last));
        }
    };
    std::size_t i = 0;
    while (i + 8 <= nblocks) { run_n.template operator()<8>(in_blocks + i * 16, out_blocks + i * 16); i += 8; }
    switch (nblocks - i) {
        case 7: run_n.template operator()<7>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 6: run_n.template operator()<6>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 5: run_n.template operator()<5>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 4: run_n.template operator()<4>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 3: run_n.template operator()<3>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 2: run_n.template operator()<2>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 1: run_n.template operator()<1>(in_blocks + i * 16, out_blocks + i * 16); break;
        default: break;
    }
#elif defined(FSUS_X86_AES_GCM)
    const __m128i* rk = reinterpret_cast<const __m128i*>(rk_.data());
    const std::size_t nr = rounds_;
    auto run_n = [&]<std::size_t N>(const std::uint8_t* src, std::uint8_t* dst) noexcept {
        __m128i s[N];
        const __m128i k0 = rk[0];
        for (std::size_t i = 0; i < N; ++i) {
            s[i] = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i * 16)), k0);
        }
        for (std::size_t r = 1; r < nr; ++r) {
            const __m128i kr = rk[r];
            for (std::size_t i = 0; i < N; ++i) s[i] = _mm_aesenc_si128(s[i], kr);
        }
        const __m128i klast = rk[nr];
        for (std::size_t i = 0; i < N; ++i) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 16), _mm_aesenclast_si128(s[i], klast));
        }
    };
    std::size_t i = 0;
    while (i + 8 <= nblocks) { run_n.template operator()<8>(in_blocks + i * 16, out_blocks + i * 16); i += 8; }
    switch (nblocks - i) {
        case 7: run_n.template operator()<7>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 6: run_n.template operator()<6>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 5: run_n.template operator()<5>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 4: run_n.template operator()<4>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 3: run_n.template operator()<3>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 2: run_n.template operator()<2>(in_blocks + i * 16, out_blocks + i * 16); break;
        case 1: run_n.template operator()<1>(in_blocks + i * 16, out_blocks + i * 16); break;
        default: break;
    }
#else
    const AesFallbackView ks{rk_, rounds_};
    ks.encrypt_blocks(in_blocks, out_blocks, nblocks);
#endif
}

void AesGcmContext::generate_ctr_be128_blocks(
    std::span<std::uint8_t, 16> v_inout, std::uint8_t* out_blocks, std::size_t nblocks) const noexcept {
    if (nblocks == 0) return;
    std::uint64_t hi = read_u64_be(v_inout.data());
    std::uint64_t lo = read_u64_be(v_inout.data() + 8);
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const uint8x16_t* rk = reinterpret_cast<const uint8x16_t*>(rk_.data());
    const std::size_t nr = rounds_;
    auto run_ctr_n = [&]<std::size_t N>(std::uint8_t* dst) noexcept {
        uint8x16_t s[N];
        for (std::size_t i = 0; i < N; ++i) {
            if (++lo == 0ULL) [[unlikely]] ++hi;
            const uint64x2_t pair = {hi, lo};
            s[i] = vrev64q_u8(vreinterpretq_u8_u64(pair));
        }
        for (std::size_t r = 0; r < nr - 1; ++r) {
            const uint8x16_t kr = rk[r];
            for (std::size_t i = 0; i < N; ++i) s[i] = AesGcmArm64View::aes_fused_round(s[i], kr);
        }
        const uint8x16_t k_pen = rk[nr - 1];
        const uint8x16_t k_last = rk[nr];
        for (std::size_t i = 0; i < N; ++i) {
            vst1q_u8(dst + i * 16, veorq_u8(vaeseq_u8(s[i], k_pen), k_last));
        }
    };
    std::size_t done = 0;
    while (done + 8 <= nblocks) { run_ctr_n.template operator()<8>(out_blocks + done * 16); done += 8; }
    switch (nblocks - done) {
        case 7: run_ctr_n.template operator()<7>(out_blocks + done * 16); break;
        case 6: run_ctr_n.template operator()<6>(out_blocks + done * 16); break;
        case 5: run_ctr_n.template operator()<5>(out_blocks + done * 16); break;
        case 4: run_ctr_n.template operator()<4>(out_blocks + done * 16); break;
        case 3: run_ctr_n.template operator()<3>(out_blocks + done * 16); break;
        case 2: run_ctr_n.template operator()<2>(out_blocks + done * 16); break;
        case 1: run_ctr_n.template operator()<1>(out_blocks + done * 16); break;
        default: break;
    }
    write_u64_be(v_inout.data(), hi);
    write_u64_be(v_inout.data() + 8, lo);
#elif defined(FSUS_X86_AES_GCM)
    const __m128i* rk = reinterpret_cast<const __m128i*>(rk_.data());
    const std::size_t nr = rounds_;
    const __m128i bswap_u64 = _mm_set_epi8(8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7);
    auto run_ctr_n = [&]<std::size_t N>(std::uint8_t* dst) noexcept {
        __m128i s[N];
        const __m128i k0 = rk[0];
        for (std::size_t i = 0; i < N; ++i) {
            if (++lo == 0ULL) [[unlikely]] ++hi;
            const __m128i pair = _mm_set_epi64x(static_cast<long long>(lo), static_cast<long long>(hi));
            s[i] = _mm_xor_si128(_mm_shuffle_epi8(pair, bswap_u64), k0);
        }
        for (std::size_t r = 1; r < nr; ++r) {
            const __m128i kr = rk[r];
            for (std::size_t i = 0; i < N; ++i) s[i] = _mm_aesenc_si128(s[i], kr);
        }
        const __m128i kl = rk[nr];
        for (std::size_t i = 0; i < N; ++i) {
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + i * 16), _mm_aesenclast_si128(s[i], kl));
        }
    };
    std::size_t done = 0;
    while (done + 8 <= nblocks) { run_ctr_n.template operator()<8>(out_blocks + done * 16); done += 8; }
    switch (nblocks - done) {
        case 7: run_ctr_n.template operator()<7>(out_blocks + done * 16); break;
        case 6: run_ctr_n.template operator()<6>(out_blocks + done * 16); break;
        case 5: run_ctr_n.template operator()<5>(out_blocks + done * 16); break;
        case 4: run_ctr_n.template operator()<4>(out_blocks + done * 16); break;
        case 3: run_ctr_n.template operator()<3>(out_blocks + done * 16); break;
        case 2: run_ctr_n.template operator()<2>(out_blocks + done * 16); break;
        case 1: run_ctr_n.template operator()<1>(out_blocks + done * 16); break;
        default: break;
    }
    write_u64_be(v_inout.data(), hi);
    write_u64_be(v_inout.data() + 8, lo);
#else
    const AesFallbackView ks{rk_, rounds_};
    alignas(16) std::uint8_t ctrs[8 * 16];
    std::size_t done = 0;
    while (done < nblocks) {
        const std::size_t batch = std::min<std::size_t>(8, nblocks - done);
        for (std::size_t i = 0; i < batch; ++i) {
            ++lo;
            hi += static_cast<std::uint64_t>(lo == 0);
            write_u64_be(ctrs + i * 16, hi);
            write_u64_be(ctrs + i * 16 + 8, lo);
        }
        ks.encrypt_blocks(ctrs, out_blocks + done * 16, batch);
        done += batch;
    }
    write_u64_be(v_inout.data(), hi);
    write_u64_be(v_inout.data() + 8, lo);
    sec::secure_zero(ctrs, sizeof(ctrs));
#endif
}

void AesGcmContext::xor_ctr_le32(
    std::span<const std::uint8_t, 16> init_ctr,
    const std::uint8_t* src,
    std::uint8_t* dst,
    std::size_t len) const noexcept {
    if (len == 0) return;
    alignas(16) std::array<std::uint8_t, 16> ctr{};
    std::memcpy(ctr.data(), init_ctr.data(), 16);
    std::uint32_t c32 = read_u32_le(ctr.data());
    std::size_t off = 0;

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const uint8x16_t* rk = reinterpret_cast<const uint8x16_t*>(rk_.data());
    uint32x4_t base_v = vreinterpretq_u32_u8(vld1q_u8(ctr.data()));
    uint32x4_t inc1 = {1u, 0u, 0u, 0u};
    asm("" : "+w"(inc1));
    auto run_ctr_le32 = [&]<int Rounds>() noexcept {
        while (off + 128 <= len) {
            uint8x16_t s0 = vreinterpretq_u8_u32(base_v);
            uint32x4_t c1 = vaddq_u32(base_v, inc1); uint8x16_t s1 = vreinterpretq_u8_u32(c1);
            uint32x4_t c2 = vaddq_u32(c1, inc1);     uint8x16_t s2 = vreinterpretq_u8_u32(c2);
            uint32x4_t c3 = vaddq_u32(c2, inc1);     uint8x16_t s3 = vreinterpretq_u8_u32(c3);
            uint32x4_t c4 = vaddq_u32(c3, inc1);     uint8x16_t s4 = vreinterpretq_u8_u32(c4);
            uint32x4_t c5 = vaddq_u32(c4, inc1);     uint8x16_t s5 = vreinterpretq_u8_u32(c5);
            uint32x4_t c6 = vaddq_u32(c5, inc1);     uint8x16_t s6 = vreinterpretq_u8_u32(c6);
            uint32x4_t c7 = vaddq_u32(c6, inc1);     uint8x16_t s7 = vreinterpretq_u8_u32(c7);
            base_v = vaddq_u32(c7, inc1);
            c32 += 8;
            for (int r = 0; r < Rounds - 1; ++r) {
                const uint8x16_t kr = rk[r];
                s0 = AesGcmArm64View::aes_fused_round(s0, kr);
                s1 = AesGcmArm64View::aes_fused_round(s1, kr);
                s2 = AesGcmArm64View::aes_fused_round(s2, kr);
                s3 = AesGcmArm64View::aes_fused_round(s3, kr);
                s4 = AesGcmArm64View::aes_fused_round(s4, kr);
                s5 = AesGcmArm64View::aes_fused_round(s5, kr);
                s6 = AesGcmArm64View::aes_fused_round(s6, kr);
                s7 = AesGcmArm64View::aes_fused_round(s7, kr);
            }
            const uint8x16_t k_pen = rk[Rounds - 1], k_last = rk[Rounds];
            vst1q_u8(dst + off +   0, veorq_u8(veorq_u8(vaeseq_u8(s0, k_pen), k_last), vld1q_u8(src + off +   0)));
            vst1q_u8(dst + off +  16, veorq_u8(veorq_u8(vaeseq_u8(s1, k_pen), k_last), vld1q_u8(src + off +  16)));
            vst1q_u8(dst + off +  32, veorq_u8(veorq_u8(vaeseq_u8(s2, k_pen), k_last), vld1q_u8(src + off +  32)));
            vst1q_u8(dst + off +  48, veorq_u8(veorq_u8(vaeseq_u8(s3, k_pen), k_last), vld1q_u8(src + off +  48)));
            vst1q_u8(dst + off +  64, veorq_u8(veorq_u8(vaeseq_u8(s4, k_pen), k_last), vld1q_u8(src + off +  64)));
            vst1q_u8(dst + off +  80, veorq_u8(veorq_u8(vaeseq_u8(s5, k_pen), k_last), vld1q_u8(src + off +  80)));
            vst1q_u8(dst + off +  96, veorq_u8(veorq_u8(vaeseq_u8(s6, k_pen), k_last), vld1q_u8(src + off +  96)));
            vst1q_u8(dst + off + 112, veorq_u8(veorq_u8(vaeseq_u8(s7, k_pen), k_last), vld1q_u8(src + off + 112)));
            off += 128;
        }
        if (off + 64 <= len) {
            uint8x16_t s0 = vreinterpretq_u8_u32(base_v);
            uint32x4_t c1 = vaddq_u32(base_v, inc1); uint8x16_t s1 = vreinterpretq_u8_u32(c1);
            uint32x4_t c2 = vaddq_u32(c1, inc1);     uint8x16_t s2 = vreinterpretq_u8_u32(c2);
            uint32x4_t c3 = vaddq_u32(c2, inc1);     uint8x16_t s3 = vreinterpretq_u8_u32(c3);
            base_v = vaddq_u32(c3, inc1);
            c32 += 4;
            for (int r = 0; r < Rounds - 1; ++r) {
                const uint8x16_t kr = rk[r];
                s0 = AesGcmArm64View::aes_fused_round(s0, kr);
                s1 = AesGcmArm64View::aes_fused_round(s1, kr);
                s2 = AesGcmArm64View::aes_fused_round(s2, kr);
                s3 = AesGcmArm64View::aes_fused_round(s3, kr);
            }
            const uint8x16_t k_pen = rk[Rounds - 1], k_last = rk[Rounds];
            vst1q_u8(dst + off +  0, veorq_u8(veorq_u8(vaeseq_u8(s0, k_pen), k_last), vld1q_u8(src + off +  0)));
            vst1q_u8(dst + off + 16, veorq_u8(veorq_u8(vaeseq_u8(s1, k_pen), k_last), vld1q_u8(src + off + 16)));
            vst1q_u8(dst + off + 32, veorq_u8(veorq_u8(vaeseq_u8(s2, k_pen), k_last), vld1q_u8(src + off + 32)));
            vst1q_u8(dst + off + 48, veorq_u8(veorq_u8(vaeseq_u8(s3, k_pen), k_last), vld1q_u8(src + off + 48)));
            off += 64;
        }
    };
    if (rounds_ == 14) run_ctr_le32.template operator()<14>();
    else run_ctr_le32.template operator()<10>();
#elif defined(FSUS_X86_AES_GCM)
    const __m128i* rk = reinterpret_cast<const __m128i*>(rk_.data());
    __m128i base_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ctr.data()));
    const __m128i inc1 = _mm_set_epi32(0, 0, 0, 1);
    auto run_ctr_le32 = [&]<int Rounds>() noexcept {
        while (off + 128 <= len) {
            const __m128i k0 = rk[0];
            __m128i c0 = base_v;
            __m128i c1 = _mm_add_epi32(c0, inc1);
            __m128i c2 = _mm_add_epi32(c1, inc1);
            __m128i c3 = _mm_add_epi32(c2, inc1);
            __m128i c4 = _mm_add_epi32(c3, inc1);
            __m128i c5 = _mm_add_epi32(c4, inc1);
            __m128i c6 = _mm_add_epi32(c5, inc1);
            __m128i c7 = _mm_add_epi32(c6, inc1);
            base_v = _mm_add_epi32(c7, inc1);
            c32 += 8;
            __m128i s0 = _mm_xor_si128(c0, k0), s1 = _mm_xor_si128(c1, k0);
            __m128i s2 = _mm_xor_si128(c2, k0), s3 = _mm_xor_si128(c3, k0);
            __m128i s4 = _mm_xor_si128(c4, k0), s5 = _mm_xor_si128(c5, k0);
            __m128i s6 = _mm_xor_si128(c6, k0), s7 = _mm_xor_si128(c7, k0);
            for (int r = 1; r < Rounds; ++r) {
                const __m128i kr = rk[r];
                s0 = _mm_aesenc_si128(s0, kr); s1 = _mm_aesenc_si128(s1, kr);
                s2 = _mm_aesenc_si128(s2, kr); s3 = _mm_aesenc_si128(s3, kr);
                s4 = _mm_aesenc_si128(s4, kr); s5 = _mm_aesenc_si128(s5, kr);
                s6 = _mm_aesenc_si128(s6, kr); s7 = _mm_aesenc_si128(s7, kr);
            }
            const __m128i kl = rk[Rounds];
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off +   0), _mm_xor_si128(_mm_aesenclast_si128(s0, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off +   0))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off +  16), _mm_xor_si128(_mm_aesenclast_si128(s1, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off +  16))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off +  32), _mm_xor_si128(_mm_aesenclast_si128(s2, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off +  32))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off +  48), _mm_xor_si128(_mm_aesenclast_si128(s3, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off +  48))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off +  64), _mm_xor_si128(_mm_aesenclast_si128(s4, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off +  64))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off +  80), _mm_xor_si128(_mm_aesenclast_si128(s5, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off +  80))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off +  96), _mm_xor_si128(_mm_aesenclast_si128(s6, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off +  96))));
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + off + 112), _mm_xor_si128(_mm_aesenclast_si128(s7, kl), _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + off + 112))));
            off += 128;
        }
    };
    if (rounds_ == 14) run_ctr_le32.template operator()<14>();
    else run_ctr_le32.template operator()<10>();
#else
    AesCounterStream<true>({rk_, rounds_}, ctr.data()).apply({src, len}, dst);
    sec::secure_zero(ctr);
    return;
#endif
    while (off < len) {
        write_u32_le(ctr.data(), c32++);
        auto ks = encrypt_block(ctr);
        const std::size_t take = std::min<std::size_t>(16, len - off);
        for (std::size_t i = 0; i < take; ++i) dst[off + i] = src[off + i] ^ ks[i];
        sec::secure_zero(ks);
        off += take;
    }
    sec::secure_zero(ctr);
}

bool AesGcmContext::xor_ctr_le32_polyval(
    std::span<const std::uint8_t, 16> init_ctr,
    const std::uint8_t* src,
    std::uint8_t* dst,
    std::size_t len,
    std::span<const std::uint8_t, 128> h_powers_1_to_8,
    std::span<std::uint8_t, 16> s_inout) const noexcept {
    if (len == 0) return true;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const uint8x16_t* rk = reinterpret_cast<const uint8x16_t*>(rk_.data());
    poly64x2_t hp[8];
    poly64_t hx[8];
    for (int k = 0; k < 8; ++k) {
        const uint64x2_t hv = vld1q_u64(reinterpret_cast<const std::uint64_t*>(h_powers_1_to_8.data() + k * 16));
        hp[k] = vreinterpretq_p64_u64(hv);
        hx[k] = vgetq_lane_p64(vreinterpretq_p64_u64(veorq_u64(hv, vextq_u64(hv, hv, 1))), 0);
    }

    auto pv_reduce = [](poly128_t lo, poly128_t mid_raw, poly128_t hi) noexcept -> uint8x16_t {
        const uint64x2_t zero = vdupq_n_u64(0);
        const poly64x2_t kq = vreinterpretq_p64_u64(vdupq_n_u64(0xC200000000000000ULL));
        const uint64x2_t vlo = vreinterpretq_u64_p128(lo);
        const uint64x2_t vhi = vreinterpretq_u64_p128(hi);
        const uint64x2_t vmid = veorq_u64(vreinterpretq_u64_p128(mid_raw), veorq_u64(vlo, vhi));
        uint64x2_t l128 = veorq_u64(vlo, vextq_u64(zero, vmid, 1));
        const uint64x2_t h128 = veorq_u64(vhi, vextq_u64(vmid, zero, 1));
        const uint64x2_t t1 = vreinterpretq_u64_p128(vmull_p64(
            vgetq_lane_p64(vreinterpretq_p64_u64(l128), 0), vgetq_lane_p64(kq, 0)));
        l128 = veorq_u64(vextq_u64(l128, l128, 1), t1);
        const uint64x2_t t2 = vreinterpretq_u64_p128(vmull_p64(
            vgetq_lane_p64(vreinterpretq_p64_u64(l128), 0), vgetq_lane_p64(kq, 0)));
        const uint64x2_t l2 = veorq_u64(vextq_u64(l128, l128, 1), t2);
        return vreinterpretq_u8_u64(veorq_u64(h128, l2));
    };

    auto pv_acc_first = [&](uint8x16_t blk, int k, poly128_t& lo, poly128_t& hi, poly128_t& mid) noexcept {
        const uint64x2_t u = vreinterpretq_u64_u8(blk);
        const poly64x2_t p = vreinterpretq_p64_u64(u);
        const uint64x2_t x = veorq_u64(u, vextq_u64(u, u, 1));
        lo  = vmull_p64(vgetq_lane_p64(p, 0), vgetq_lane_p64(hp[k], 0));
        hi  = vmull_high_p64(p, hp[k]);
        mid = vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(x), 0), hx[k]);
    };

    auto pv_acc_add = [&](uint8x16_t blk, int k, poly128_t& lo, poly128_t& hi, poly128_t& mid) noexcept {
        const uint64x2_t u = vreinterpretq_u64_u8(blk);
        const poly64x2_t p = vreinterpretq_p64_u64(u);
        const uint64x2_t x = veorq_u64(u, vextq_u64(u, u, 1));
        lo  ^= vmull_p64(vgetq_lane_p64(p, 0), vgetq_lane_p64(hp[k], 0));
        hi  ^= vmull_high_p64(p, hp[k]);
        mid ^= vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(x), 0), hx[k]);
    };

    uint8x16_t y = vld1q_u8(s_inout.data());
    uint32x4_t base_v = vreinterpretq_u32_u8(vld1q_u8(init_ctr.data()));
    uint32x4_t inc1 = {1u, 0u, 0u, 0u};
    asm("" : "+w"(inc1));
    const std::uint8_t* sp = src;
    std::uint8_t* dp = dst;
    std::size_t rem = len;

    auto run_stitched = [&]<int Rounds>() noexcept {
        #define SIV_AES8_ARM(R)                                         \
            do {                                                        \
                const uint8x16_t kr_ = rk[R];                           \
                s0 = AesGcmArm64View::aes_fused_round(s0, kr_);         \
                s1 = AesGcmArm64View::aes_fused_round(s1, kr_);         \
                s2 = AesGcmArm64View::aes_fused_round(s2, kr_);         \
                s3 = AesGcmArm64View::aes_fused_round(s3, kr_);         \
                s4 = AesGcmArm64View::aes_fused_round(s4, kr_);         \
                s5 = AesGcmArm64View::aes_fused_round(s5, kr_);         \
                s6 = AesGcmArm64View::aes_fused_round(s6, kr_);         \
                s7 = AesGcmArm64View::aes_fused_round(s7, kr_);         \
            } while (0)

        auto next_8 = [&](uint8x16_t& s0, uint8x16_t& s1, uint8x16_t& s2, uint8x16_t& s3,
                          uint8x16_t& s4, uint8x16_t& s5, uint8x16_t& s6, uint8x16_t& s7) noexcept {
            s0 = vreinterpretq_u8_u32(base_v);
            uint32x4_t c1 = vaddq_u32(base_v, inc1); s1 = vreinterpretq_u8_u32(c1);
            uint32x4_t c2 = vaddq_u32(c1, inc1);     s2 = vreinterpretq_u8_u32(c2);
            uint32x4_t c3 = vaddq_u32(c2, inc1);     s3 = vreinterpretq_u8_u32(c3);
            uint32x4_t c4 = vaddq_u32(c3, inc1);     s4 = vreinterpretq_u8_u32(c4);
            uint32x4_t c5 = vaddq_u32(c4, inc1);     s5 = vreinterpretq_u8_u32(c5);
            uint32x4_t c6 = vaddq_u32(c5, inc1);     s6 = vreinterpretq_u8_u32(c6);
            uint32x4_t c7 = vaddq_u32(c6, inc1);     s7 = vreinterpretq_u8_u32(c7);
            base_v = vaddq_u32(c7, inc1);
        };

        auto finish_tail8 = [&](uint8x16_t& s0, uint8x16_t& s1, uint8x16_t& s2, uint8x16_t& s3,
                                uint8x16_t& s4, uint8x16_t& s5, uint8x16_t& s6, uint8x16_t& s7) noexcept {
            if constexpr (Rounds == 14) {
                SIV_AES8_ARM(9); SIV_AES8_ARM(10); SIV_AES8_ARM(11); SIV_AES8_ARM(12);
            }
            const uint8x16_t kp = rk[Rounds - 1], kl = rk[Rounds];
            s0 = veorq_u8(vaeseq_u8(s0, kp), kl);
            s1 = veorq_u8(vaeseq_u8(s1, kp), kl);
            s2 = veorq_u8(vaeseq_u8(s2, kp), kl);
            s3 = veorq_u8(vaeseq_u8(s3, kp), kl);
            s4 = veorq_u8(vaeseq_u8(s4, kp), kl);
            s5 = veorq_u8(vaeseq_u8(s5, kp), kl);
            s6 = veorq_u8(vaeseq_u8(s6, kp), kl);
            s7 = veorq_u8(vaeseq_u8(s7, kp), kl);
        };

        if (rem >= 128) {
            uint8x16_t s0, s1, s2, s3, s4, s5, s6, s7;
            next_8(s0, s1, s2, s3, s4, s5, s6, s7);
            SIV_AES8_ARM(0); SIV_AES8_ARM(1); SIV_AES8_ARM(2); SIV_AES8_ARM(3);
            SIV_AES8_ARM(4); SIV_AES8_ARM(5); SIV_AES8_ARM(6); SIV_AES8_ARM(7);
            SIV_AES8_ARM(8);
            finish_tail8(s0, s1, s2, s3, s4, s5, s6, s7);
            uint8x16_t p0 = veorq_u8(vld1q_u8(sp +   0), s0);
            uint8x16_t p1 = veorq_u8(vld1q_u8(sp +  16), s1);
            uint8x16_t p2 = veorq_u8(vld1q_u8(sp +  32), s2);
            uint8x16_t p3 = veorq_u8(vld1q_u8(sp +  48), s3);
            uint8x16_t p4 = veorq_u8(vld1q_u8(sp +  64), s4);
            uint8x16_t p5 = veorq_u8(vld1q_u8(sp +  80), s5);
            uint8x16_t p6 = veorq_u8(vld1q_u8(sp +  96), s6);
            uint8x16_t p7 = veorq_u8(vld1q_u8(sp + 112), s7);
            vst1q_u8(dp +   0, p0); vst1q_u8(dp +  16, p1);
            vst1q_u8(dp +  32, p2); vst1q_u8(dp +  48, p3);
            vst1q_u8(dp +  64, p4); vst1q_u8(dp +  80, p5);
            vst1q_u8(dp +  96, p6); vst1q_u8(dp + 112, p7);
            sp += 128; dp += 128; rem -= 128;

            while (rem >= 128) {
                next_8(s0, s1, s2, s3, s4, s5, s6, s7);
                poly128_t lo, hi, mid;
                // Hash p7..p1 first (independent of y!), then fold (p0 ^ y) * H^8 at round 7!
                SIV_AES8_ARM(0); pv_acc_first(p7, 0, lo, hi, mid);
                SIV_AES8_ARM(1); pv_acc_add(p6, 1, lo, hi, mid);
                SIV_AES8_ARM(2); pv_acc_add(p5, 2, lo, hi, mid);
                SIV_AES8_ARM(3); pv_acc_add(p4, 3, lo, hi, mid);
                SIV_AES8_ARM(4); pv_acc_add(p3, 4, lo, hi, mid);
                SIV_AES8_ARM(5); pv_acc_add(p2, 5, lo, hi, mid);
                SIV_AES8_ARM(6); pv_acc_add(p1, 6, lo, hi, mid);
                SIV_AES8_ARM(7); pv_acc_add(veorq_u8(p0, y), 7, lo, hi, mid);
                SIV_AES8_ARM(8); y = pv_reduce(lo, mid, hi);
                finish_tail8(s0, s1, s2, s3, s4, s5, s6, s7);
                p0 = veorq_u8(vld1q_u8(sp +   0), s0);
                p1 = veorq_u8(vld1q_u8(sp +  16), s1);
                p2 = veorq_u8(vld1q_u8(sp +  32), s2);
                p3 = veorq_u8(vld1q_u8(sp +  48), s3);
                p4 = veorq_u8(vld1q_u8(sp +  64), s4);
                p5 = veorq_u8(vld1q_u8(sp +  80), s5);
                p6 = veorq_u8(vld1q_u8(sp +  96), s6);
                p7 = veorq_u8(vld1q_u8(sp + 112), s7);
                vst1q_u8(dp +   0, p0); vst1q_u8(dp +  16, p1);
                vst1q_u8(dp +  32, p2); vst1q_u8(dp +  48, p3);
                vst1q_u8(dp +  64, p4); vst1q_u8(dp +  80, p5);
                vst1q_u8(dp +  96, p6); vst1q_u8(dp + 112, p7);
                sp += 128; dp += 128; rem -= 128;
            }
            poly128_t lo, hi, mid;
            pv_acc_first(p7, 0, lo, hi, mid);
            pv_acc_add(p6, 1, lo, hi, mid);
            pv_acc_add(p5, 2, lo, hi, mid);
            pv_acc_add(p4, 3, lo, hi, mid);
            pv_acc_add(p3, 4, lo, hi, mid);
            pv_acc_add(p2, 5, lo, hi, mid);
            pv_acc_add(p1, 6, lo, hi, mid);
            pv_acc_add(veorq_u8(p0, y), 7, lo, hi, mid);
            y = pv_reduce(lo, mid, hi);
        }

        if (rem >= 64) {
            uint8x16_t s0 = vreinterpretq_u8_u32(base_v);
            uint32x4_t c1 = vaddq_u32(base_v, inc1); uint8x16_t s1 = vreinterpretq_u8_u32(c1);
            uint32x4_t c2 = vaddq_u32(c1, inc1);     uint8x16_t s2 = vreinterpretq_u8_u32(c2);
            uint32x4_t c3 = vaddq_u32(c2, inc1);     uint8x16_t s3 = vreinterpretq_u8_u32(c3);
            base_v = vaddq_u32(c3, inc1);
            for (int r = 0; r < Rounds - 1; ++r) {
                const uint8x16_t kr = rk[r];
                s0 = AesGcmArm64View::aes_fused_round(s0, kr);
                s1 = AesGcmArm64View::aes_fused_round(s1, kr);
                s2 = AesGcmArm64View::aes_fused_round(s2, kr);
                s3 = AesGcmArm64View::aes_fused_round(s3, kr);
            }
            const uint8x16_t kp = rk[Rounds - 1], kl = rk[Rounds];
            const uint8x16_t p0 = veorq_u8(vld1q_u8(sp +  0), veorq_u8(vaeseq_u8(s0, kp), kl));
            const uint8x16_t p1 = veorq_u8(vld1q_u8(sp + 16), veorq_u8(vaeseq_u8(s1, kp), kl));
            const uint8x16_t p2 = veorq_u8(vld1q_u8(sp + 32), veorq_u8(vaeseq_u8(s2, kp), kl));
            const uint8x16_t p3 = veorq_u8(vld1q_u8(sp + 48), veorq_u8(vaeseq_u8(s3, kp), kl));
            vst1q_u8(dp +  0, p0); vst1q_u8(dp + 16, p1);
            vst1q_u8(dp + 32, p2); vst1q_u8(dp + 48, p3);
            poly128_t lo, hi, mid;
            pv_acc_first(p3, 0, lo, hi, mid);
            pv_acc_add(p2, 1, lo, hi, mid);
            pv_acc_add(p1, 2, lo, hi, mid);
            pv_acc_add(veorq_u8(p0, y), 3, lo, hi, mid);
            y = pv_reduce(lo, mid, hi);
            sp += 64; dp += 64; rem -= 64;
        }

        while (rem >= 16) {
            uint8x16_t s = vreinterpretq_u8_u32(base_v);
            base_v = vaddq_u32(base_v, inc1);
            for (int r = 0; r < Rounds - 1; ++r) s = AesGcmArm64View::aes_fused_round(s, rk[r]);
            const uint8x16_t ks = veorq_u8(vaeseq_u8(s, rk[Rounds - 1]), rk[Rounds]);
            const uint8x16_t pt = veorq_u8(vld1q_u8(sp), ks);
            vst1q_u8(dp, pt);
            poly128_t lo, hi, mid;
            pv_acc_first(veorq_u8(pt, y), 0, lo, hi, mid);
            y = pv_reduce(lo, mid, hi);
            sp += 16; dp += 16; rem -= 16;
        }

        if (rem > 0) {
            uint8x16_t s = vreinterpretq_u8_u32(base_v);
            for (int r = 0; r < Rounds - 1; ++r) s = AesGcmArm64View::aes_fused_round(s, rk[r]);
            alignas(16) std::uint8_t ks[16];
            vst1q_u8(ks, veorq_u8(vaeseq_u8(s, rk[Rounds - 1]), rk[Rounds]));
            alignas(16) std::uint8_t tail[16]{};
            for (std::size_t i = 0; i < rem; ++i) {
                const std::uint8_t pt_b = static_cast<std::uint8_t>(sp[i] ^ ks[i]);
                dp[i] = pt_b;
                tail[i] = pt_b;
            }
            poly128_t lo, hi, mid;
            pv_acc_first(veorq_u8(vld1q_u8(tail), y), 0, lo, hi, mid);
            y = pv_reduce(lo, mid, hi);
            sec::secure_zero(ks, sizeof(ks));
            sec::secure_zero(tail, sizeof(tail));
        }
        #undef SIV_AES8_ARM
    };

    if (rounds_ == 14) run_stitched.template operator()<14>();
    else run_stitched.template operator()<10>();

    vst1q_u8(s_inout.data(), y);
    return true;
#elif defined(FSUS_X86_AES_GCM)
    const __m128i* rk = reinterpret_cast<const __m128i*>(rk_.data());
    __m128i hp[4], hx[4];
    for (int k = 0; k < 4; ++k) {
        hp[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(h_powers_1_to_8.data() + k * 16));
        hx[k] = _mm_xor_si128(hp[k], _mm_srli_si128(hp[k], 8));
    }

    auto pv_reduce = [](__m128i lo, __m128i mid_raw, __m128i hi) noexcept -> __m128i {
        const __m128i q = _mm_set_epi64x(static_cast<long long>(0xC200000000000000ULL), 0);
        const __m128i mid = _mm_xor_si128(mid_raw, _mm_xor_si128(lo, hi));
        __m128i l128 = _mm_xor_si128(lo, _mm_slli_si128(mid, 8));
        const __m128i h128 = _mm_xor_si128(hi, _mm_srli_si128(mid, 8));
        const __m128i t1 = _mm_clmulepi64_si128(l128, q, 0x10);
        l128 = _mm_xor_si128(_mm_shuffle_epi32(l128, 0x4E), t1);
        const __m128i t2 = _mm_clmulepi64_si128(l128, q, 0x10);
        return _mm_xor_si128(h128, _mm_xor_si128(_mm_shuffle_epi32(l128, 0x4E), t2));
    };

    __m128i y = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s_inout.data()));
    __m128i base_v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(init_ctr.data()));
    const __m128i inc1 = _mm_set_epi32(0, 0, 0, 1);
    const std::uint8_t* sp = src;
    std::uint8_t* dp = dst;
    std::size_t rem = len;

    auto run_stitched = [&]<int Rounds>() noexcept {
        auto next_4 = [&](__m128i& s0, __m128i& s1, __m128i& s2, __m128i& s3) noexcept {
            const __m128i k0 = rk[0];
            const __m128i c0 = base_v;
            const __m128i c1 = _mm_add_epi32(c0, inc1);
            const __m128i c2 = _mm_add_epi32(c1, inc1);
            const __m128i c3 = _mm_add_epi32(c2, inc1);
            base_v = _mm_add_epi32(c3, inc1);
            s0 = _mm_xor_si128(c0, k0);
            s1 = _mm_xor_si128(c1, k0);
            s2 = _mm_xor_si128(c2, k0);
            s3 = _mm_xor_si128(c3, k0);
        };
        auto rnd4 = [&](__m128i& s0, __m128i& s1, __m128i& s2, __m128i& s3, int r) noexcept {
            const __m128i kr = rk[r];
            s0 = _mm_aesenc_si128(s0, kr);
            s1 = _mm_aesenc_si128(s1, kr);
            s2 = _mm_aesenc_si128(s2, kr);
            s3 = _mm_aesenc_si128(s3, kr);
        };
        auto fin4 = [&](__m128i& s0, __m128i& s1, __m128i& s2, __m128i& s3) noexcept {
            for (int r = 10; r < Rounds; ++r) rnd4(s0, s1, s2, s3, r);
            const __m128i kl = rk[Rounds];
            s0 = _mm_aesenclast_si128(s0, kl);
            s1 = _mm_aesenclast_si128(s1, kl);
            s2 = _mm_aesenclast_si128(s2, kl);
            s3 = _mm_aesenclast_si128(s3, kl);
        };

        if (rem >= 64) {
            __m128i s0, s1, s2, s3;
            next_4(s0, s1, s2, s3);
            for (int r = 1; r < 10; ++r) rnd4(s0, s1, s2, s3, r);
            fin4(s0, s1, s2, s3);
            __m128i p0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp +  0)), s0);
            __m128i p1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16)), s1);
            __m128i p2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32)), s2);
            __m128i p3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48)), s3);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp +  0), p0);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), p1);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32), p2);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48), p3);
            sp += 64; dp += 64; rem -= 64;

            while (rem >= 64) {
                next_4(s0, s1, s2, s3);
                rnd4(s0, s1, s2, s3, 1);
                __m128i lo  = _mm_clmulepi64_si128(p3, hp[0], 0x00);
                __m128i hi  = _mm_clmulepi64_si128(p3, hp[0], 0x11);
                __m128i mid = _mm_clmulepi64_si128(_mm_xor_si128(p3, _mm_srli_si128(p3, 8)), hx[0], 0x00);
                rnd4(s0, s1, s2, s3, 2);
                lo  = _mm_xor_si128(lo,  _mm_clmulepi64_si128(p2, hp[1], 0x00));
                hi  = _mm_xor_si128(hi,  _mm_clmulepi64_si128(p2, hp[1], 0x11));
                rnd4(s0, s1, s2, s3, 3);
                mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(_mm_xor_si128(p2, _mm_srli_si128(p2, 8)), hx[1], 0x00));
                rnd4(s0, s1, s2, s3, 4);
                lo  = _mm_xor_si128(lo,  _mm_clmulepi64_si128(p1, hp[2], 0x00));
                hi  = _mm_xor_si128(hi,  _mm_clmulepi64_si128(p1, hp[2], 0x11));
                rnd4(s0, s1, s2, s3, 5);
                mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(_mm_xor_si128(p1, _mm_srli_si128(p1, 8)), hx[2], 0x00));
                rnd4(s0, s1, s2, s3, 6);
                const __m128i x0 = _mm_xor_si128(p0, y);
                lo  = _mm_xor_si128(lo,  _mm_clmulepi64_si128(x0, hp[3], 0x00));
                hi  = _mm_xor_si128(hi,  _mm_clmulepi64_si128(x0, hp[3], 0x11));
                rnd4(s0, s1, s2, s3, 7);
                mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(_mm_xor_si128(x0, _mm_srli_si128(x0, 8)), hx[3], 0x00));
                rnd4(s0, s1, s2, s3, 8);
                rnd4(s0, s1, s2, s3, 9);
                y = pv_reduce(lo, mid, hi);
                fin4(s0, s1, s2, s3);

                p0 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp +  0)), s0);
                p1 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 16)), s1);
                p2 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 32)), s2);
                p3 = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + 48)), s3);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp +  0), p0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 16), p1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 32), p2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + 48), p3);
                sp += 64; dp += 64; rem -= 64;
            }
            const __m128i x0 = _mm_xor_si128(p0, y);
            __m128i lo  = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(p3, hp[0], 0x00), _mm_clmulepi64_si128(p2, hp[1], 0x00)),
                                        _mm_xor_si128(_mm_clmulepi64_si128(p1, hp[2], 0x00), _mm_clmulepi64_si128(x0, hp[3], 0x00)));
            __m128i hi  = _mm_xor_si128(_mm_xor_si128(_mm_clmulepi64_si128(p3, hp[0], 0x11), _mm_clmulepi64_si128(p2, hp[1], 0x11)),
                                        _mm_xor_si128(_mm_clmulepi64_si128(p1, hp[2], 0x11), _mm_clmulepi64_si128(x0, hp[3], 0x11)));
            __m128i mid = _mm_xor_si128(
                _mm_xor_si128(_mm_clmulepi64_si128(_mm_xor_si128(p3, _mm_srli_si128(p3, 8)), hx[0], 0x00),
                              _mm_clmulepi64_si128(_mm_xor_si128(p2, _mm_srli_si128(p2, 8)), hx[1], 0x00)),
                _mm_xor_si128(_mm_clmulepi64_si128(_mm_xor_si128(p1, _mm_srli_si128(p1, 8)), hx[2], 0x00),
                              _mm_clmulepi64_si128(_mm_xor_si128(x0, _mm_srli_si128(x0, 8)), hx[3], 0x00)));
            y = pv_reduce(lo, mid, hi);
        }

        while (rem >= 16) {
            __m128i s = _mm_xor_si128(base_v, rk[0]);
            base_v = _mm_add_epi32(base_v, inc1);
            for (int r = 1; r < Rounds; ++r) s = _mm_aesenc_si128(s, rk[r]);
            const __m128i ks = _mm_aesenclast_si128(s, rk[Rounds]);
            const __m128i pt = _mm_xor_si128(_mm_loadu_si128(reinterpret_cast<const __m128i*>(sp)), ks);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dp), pt);
            const __m128i x0 = _mm_xor_si128(pt, y);
            y = pv_reduce(_mm_clmulepi64_si128(x0, hp[0], 0x00),
                          _mm_clmulepi64_si128(_mm_xor_si128(x0, _mm_srli_si128(x0, 8)), hx[0], 0x00),
                          _mm_clmulepi64_si128(x0, hp[0], 0x11));
            sp += 16; dp += 16; rem -= 16;
        }

        if (rem > 0) {
            __m128i s = _mm_xor_si128(base_v, rk[0]);
            for (int r = 1; r < Rounds; ++r) s = _mm_aesenc_si128(s, rk[r]);
            alignas(16) std::uint8_t ks[16];
            _mm_store_si128(reinterpret_cast<__m128i*>(ks), _mm_aesenclast_si128(s, rk[Rounds]));
            alignas(16) std::uint8_t tail[16]{};
            for (std::size_t i = 0; i < rem; ++i) {
                const std::uint8_t pt_b = static_cast<std::uint8_t>(sp[i] ^ ks[i]);
                dp[i] = pt_b;
                tail[i] = pt_b;
            }
            const __m128i x0 = _mm_xor_si128(_mm_load_si128(reinterpret_cast<const __m128i*>(tail)), y);
            y = pv_reduce(_mm_clmulepi64_si128(x0, hp[0], 0x00),
                          _mm_clmulepi64_si128(_mm_xor_si128(x0, _mm_srli_si128(x0, 8)), hx[0], 0x00),
                          _mm_clmulepi64_si128(x0, hp[0], 0x11));
            sec::secure_zero(ks, sizeof(ks));
            sec::secure_zero(tail, sizeof(tail));
        }
    };

    if (rounds_ == 14) run_stitched.template operator()<14>();
    else run_stitched.template operator()<10>();

    _mm_storeu_si128(reinterpret_cast<__m128i*>(s_inout.data()), y);
    return true;
#else
    (void)init_ctr; (void)src; (void)dst; (void)len; (void)h_powers_1_to_8; (void)s_inout;
    return false;
#endif
}

void AesGcmContext::seal(
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t> plaintext,
    std::uint8_t* dst_ciphertext,
    std::array<std::uint8_t, 16>& out_tag) const noexcept {
    alignas(16) std::uint8_t j0[16]{};
    std::memcpy(j0, nonce.data(), 12);
    j0[15] = 1;
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const AesGcmArm64View gcm{
        reinterpret_cast<const uint8x16_t*>(rk_.data()),
        reinterpret_cast<const uint64x2_t*>(ghash_powers_.data()),
        rounds_};
    uint64x2_t y = gcm.ghash_span(vdupq_n_u64(0), aad);
    if (!plaintext.empty()) {
        y = (rounds_ == 10)
            ? gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::SealHashDst, 10>(j0, plaintext, dst_ciphertext, y)
            : gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::SealHashDst, 14>(j0, plaintext, dst_ciphertext, y);
    }
    out_tag = gcm.finalize_tag(y, aad.size(), plaintext.size(), j0);
#elif defined(FSUS_X86_AES_GCM)
    const AesGcmX86View gcm{
        reinterpret_cast<const __m128i*>(rk_.data()),
        reinterpret_cast<const __m128i*>(ghash_powers_.data()),
        rounds_};
    __m128i y = gcm.ghash_span(_mm_setzero_si128(), aad);
    if (!plaintext.empty()) {
        y = (rounds_ == 10)
            ? gcm.gctr_stitched<AesGcmX86View::GcmMode::SealHashDst, 10>(j0, plaintext, dst_ciphertext, y)
            : gcm.gctr_stitched<AesGcmX86View::GcmMode::SealHashDst, 14>(j0, plaintext, dst_ciphertext, y);
    }
    out_tag = gcm.finalize_tag(y, aad.size(), plaintext.size(), j0);
#else
    GcmFallback gcm({rk_, rounds_}, j0);
    gcm.ctr.apply(plaintext, dst_ciphertext);
    gcm.tag(std::span(ghash_powers_).first<16>(), aad, {dst_ciphertext, plaintext.size()}, out_tag);
#endif
}

void AesGcmContext::seal_with_trailer(
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> aad,
    std::span<const std::span<const std::uint8_t>> parts,
    std::uint8_t trailer,
    std::uint8_t* dst_ciphertext,
    std::array<std::uint8_t, 16>& out_tag) const noexcept {
    alignas(16) std::uint8_t j0[16]{};
    std::memcpy(j0, nonce.data(), 12);
    j0[15] = 1;
#if (defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)) || defined(FSUS_X86_AES_GCM)
    alignas(16) std::uint8_t cur_j0[16];
    std::memcpy(cur_j0, j0, 16);
    std::uint32_t cur_ctr = 1u;
    alignas(16) std::uint8_t carry[16]{};
    std::size_t carry_len = 0;
    std::size_t total_len = 0;
    std::uint8_t* dp = dst_ciphertext;

#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const AesGcmArm64View gcm{
        reinterpret_cast<const uint8x16_t*>(rk_.data()),
        reinterpret_cast<const uint64x2_t*>(ghash_powers_.data()),
        rounds_};
    uint64x2_t y = gcm.ghash_span(vdupq_n_u64(0), aad);
    auto seal_chunk = [&](std::span<const std::uint8_t> src) noexcept {
        y = (rounds_ == 10)
            ? gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::SealHashDst, 10>(cur_j0, src, dp, y)
            : gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::SealHashDst, 14>(cur_j0, src, dp, y);
        dp += src.size();
        cur_ctr += static_cast<std::uint32_t>((src.size() + 15u) >> 4);
        write_u32_be(cur_j0 + 12, cur_ctr);
    };
#elif defined(FSUS_X86_AES_GCM)
    const AesGcmX86View gcm{
        reinterpret_cast<const __m128i*>(rk_.data()),
        reinterpret_cast<const __m128i*>(ghash_powers_.data()),
        rounds_};
    __m128i y = gcm.ghash_span(_mm_setzero_si128(), aad);
    auto seal_chunk = [&](std::span<const std::uint8_t> src) noexcept {
        y = (rounds_ == 10)
            ? gcm.gctr_stitched<AesGcmX86View::GcmMode::SealHashDst, 10>(cur_j0, src, dp, y)
            : gcm.gctr_stitched<AesGcmX86View::GcmMode::SealHashDst, 14>(cur_j0, src, dp, y);
        dp += src.size();
        cur_ctr += static_cast<std::uint32_t>((src.size() + 15u) >> 4);
        write_u32_be(cur_j0 + 12, cur_ctr);
    };
#endif

    for (const auto& part : parts) {
        if (part.empty()) continue;
        const std::uint8_t* sp = part.data();
        std::size_t rem = part.size();
        total_len += rem;
        if (carry_len > 0) {
            const std::size_t take = std::min<std::size_t>(16u - carry_len, rem);
            std::memcpy(carry + carry_len, sp, take);
            carry_len += take;
            sp += take;
            rem -= take;
            if (carry_len == 16u) {
                seal_chunk(std::span<const std::uint8_t>(carry, 16u));
                carry_len = 0;
            }
        }
        if (rem >= 16u) {
            const std::size_t bulk = rem & ~std::size_t{15u};
            seal_chunk(std::span<const std::uint8_t>(sp, bulk));
            sp += bulk;
            rem -= bulk;
        }
        if (rem > 0) {
            std::memcpy(carry, sp, rem);
            carry_len = rem;
        }
    }
    carry[carry_len++] = trailer;
    total_len += 1u;
    seal_chunk(std::span<const std::uint8_t>(carry, carry_len));
    secure_zero(std::span<std::uint8_t>(carry, sizeof(carry)));

    out_tag = gcm.finalize_tag(y, aad.size(), total_len, j0);
#else
    GcmFallback gcm({rk_, rounds_}, j0);
    std::size_t total = 0;
    for (const auto part : parts) {
        gcm.ctr.apply(part, dst_ciphertext + total);
        total += part.size();
    }
    gcm.ctr.apply({&trailer, 1}, dst_ciphertext + total);
    gcm.tag(std::span(ghash_powers_).first<16>(), aad, {dst_ciphertext, total + 1}, out_tag);
#endif
}

bool AesGcmContext::open(
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t> ciphertext,
    std::span<const std::uint8_t, 16> tag,
    std::uint8_t* dst_plaintext) const noexcept {
    alignas(16) std::uint8_t j0[16]{};
    std::memcpy(j0, nonce.data(), 12);
    j0[15] = 1;
    // The input and output may belong to unrelated allocations.
    constexpr std::less_equal<const std::uint8_t*> before{};
    const bool disjoint = ciphertext.empty() ||
        before(dst_plaintext + ciphertext.size(), ciphertext.data()) ||
        before(ciphertext.data() + ciphertext.size(), dst_plaintext);
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    const AesGcmArm64View gcm{
        reinterpret_cast<const uint8x16_t*>(rk_.data()),
        reinterpret_cast<const uint64x2_t*>(ghash_powers_.data()),
        rounds_};
    uint64x2_t y = gcm.ghash_span(vdupq_n_u64(0), aad);
    if (disjoint && !ciphertext.empty()) {
        // Single-pass stitched GHASH(ciphertext) + AES-CTR decrypt; scrub dst fail-closed on tag mismatch.
        y = (rounds_ == 10)
            ? gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::OpenHashSrc, 10>(j0, ciphertext, dst_plaintext, y)
            : gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::OpenHashSrc, 14>(j0, ciphertext, dst_plaintext, y);
        const auto expected_tag = gcm.finalize_tag(y, aad.size(), ciphertext.size(), j0);
        if (!fixed_time_equals(expected_tag, tag)) {
            secure_zero(std::span<std::uint8_t>(dst_plaintext, ciphertext.size()));
            return false;
        }
        return true;
    }
    y = gcm.ghash_span(y, ciphertext);
    const auto expected_tag = gcm.finalize_tag(y, aad.size(), ciphertext.size(), j0);
    if (!fixed_time_equals(expected_tag, tag)) return false;
    if (!ciphertext.empty()) {
        if (rounds_ == 10) (void)gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::CtrOnly, 10>(j0, ciphertext, dst_plaintext, vdupq_n_u64(0));
        else (void)gcm.gctr_8way_stitched<AesGcmArm64View::GcmMode::CtrOnly, 14>(j0, ciphertext, dst_plaintext, vdupq_n_u64(0));
    }
    return true;
#elif defined(FSUS_X86_AES_GCM)
    const AesGcmX86View gcm{
        reinterpret_cast<const __m128i*>(rk_.data()),
        reinterpret_cast<const __m128i*>(ghash_powers_.data()),
        rounds_};
    __m128i y = gcm.ghash_span(_mm_setzero_si128(), aad);
    if (disjoint && !ciphertext.empty()) {
        y = (rounds_ == 10)
            ? gcm.gctr_stitched<AesGcmX86View::GcmMode::OpenHashSrc, 10>(j0, ciphertext, dst_plaintext, y)
            : gcm.gctr_stitched<AesGcmX86View::GcmMode::OpenHashSrc, 14>(j0, ciphertext, dst_plaintext, y);
        const auto expected_tag = gcm.finalize_tag(y, aad.size(), ciphertext.size(), j0);
        if (!fixed_time_equals(expected_tag, tag)) {
            secure_zero(std::span<std::uint8_t>(dst_plaintext, ciphertext.size()));
            return false;
        }
        return true;
    }
    y = gcm.ghash_span(y, ciphertext);
    const auto expected_tag = gcm.finalize_tag(y, aad.size(), ciphertext.size(), j0);
    if (!fixed_time_equals(expected_tag, tag)) return false;
    if (!ciphertext.empty()) {
        if (rounds_ == 10) (void)gcm.gctr_stitched<AesGcmX86View::GcmMode::CtrOnly, 10>(j0, ciphertext, dst_plaintext, _mm_setzero_si128());
        else (void)gcm.gctr_stitched<AesGcmX86View::GcmMode::CtrOnly, 14>(j0, ciphertext, dst_plaintext, _mm_setzero_si128());
    }
    return true;
#else
    GcmFallback gcm({rk_, rounds_}, j0);
    // Never apply the keystream to unauthenticated input.
    std::array<std::uint8_t, 16> expected_tag;
    gcm.tag(std::span(ghash_powers_).first<16>(), aad, ciphertext, expected_tag);
    const bool valid = fixed_time_equals(expected_tag, tag);
    secure_zero(expected_tag);
    if (!valid) {
        if (disjoint && !ciphertext.empty()) secure_zero(std::span<std::uint8_t>(dst_plaintext, ciphertext.size()));
        return false;
    }
    gcm.ctr.apply(ciphertext, dst_plaintext);
    return true;
#endif
}

std::array<std::uint8_t, 16> aes128_ecb_block(
    std::span<const std::uint8_t, 16> key,
    std::span<const std::uint8_t, 16> in) noexcept {
    std::array<std::uint8_t, 16> out{};
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    alignas(16) std::uint8_t rk_buf[240];
    AesGcmArm64View::init_aes128(key, rk_buf, nullptr, false);
    const AesGcmArm64View gcm{reinterpret_cast<const uint8x16_t*>(rk_buf), nullptr, 10};
    vst1q_u8(out.data(), gcm.encrypt_block_vec(vld1q_u8(in.data())));
    secure_zero(std::span<std::uint8_t>(rk_buf, 176));
#elif defined(FSUS_X86_AES_GCM)
    alignas(16) std::uint8_t rk_buf[240];
    AesGcmX86View::init_aes128(key, rk_buf, nullptr, false);
    const AesGcmX86View gcm{reinterpret_cast<const __m128i*>(rk_buf), nullptr, 10};
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.data()),
                     gcm.encrypt_block_vec(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in.data()))));
    secure_zero(std::span<std::uint8_t>(rk_buf, 176));
#else
    std::array<std::uint8_t, 240> rk;
    aes_expand_fallback(rk, key);
    out = AesFallbackView{rk, 10}.encrypt_block(in);
    secure_zero(rk);
#endif
    return out;
}

std::array<std::uint8_t, 16> aes256_ecb_block(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t, 16> in) noexcept {
    std::array<std::uint8_t, 16> out{};
#if defined(__aarch64__) && defined(__ARM_FEATURE_CRYPTO)
    alignas(16) std::uint8_t rk_buf[240];
    AesGcmArm64View::init_aes256(key, rk_buf, nullptr, false);
    const AesGcmArm64View gcm{reinterpret_cast<const uint8x16_t*>(rk_buf), nullptr, 14};
    vst1q_u8(out.data(), gcm.encrypt_block_vec(vld1q_u8(in.data())));
    secure_zero(std::span<std::uint8_t>(rk_buf, 240));
#elif defined(FSUS_X86_AES_GCM)
    alignas(16) std::uint8_t rk_buf[240];
    AesGcmX86View::init_aes256(key, rk_buf, nullptr, false);
    const AesGcmX86View gcm{reinterpret_cast<const __m128i*>(rk_buf), nullptr, 14};
    _mm_storeu_si128(reinterpret_cast<__m128i*>(out.data()),
                     gcm.encrypt_block_vec(_mm_loadu_si128(reinterpret_cast<const __m128i*>(in.data()))));
    secure_zero(std::span<std::uint8_t>(rk_buf, 240));
#else
    std::array<std::uint8_t, 240> rk;
    aes_expand_fallback(rk, key);
    out = AesFallbackView{rk, 14}.encrypt_block(in);
    secure_zero(rk);
#endif
    return out;
}

#undef FSUS_X86_AES_GCM

std::vector<std::uint8_t> aes128_gcm_seal(
    std::span<const std::uint8_t, 16> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> plaintext,
    std::span<const std::uint8_t> aad,
    std::array<std::uint8_t, 16>& out_tag) {
    AesGcmContext ctx;
    ctx.init_aes128(key);
    std::vector<std::uint8_t> ct(plaintext.size());
    ctx.seal(nonce, aad, plaintext, ct.data(), out_tag);
    ctx.wipe();
    return ct;
}

std::optional<std::vector<std::uint8_t>> aes128_gcm_open(
    std::span<const std::uint8_t, 16> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> ciphertext,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t, 16> tag) {
    AesGcmContext ctx;
    ctx.init_aes128(key);
    std::vector<std::uint8_t> pt(ciphertext.size());
    const bool ok = ctx.open(nonce, aad, ciphertext, tag, pt.data());
    ctx.wipe();
    if (!ok) return std::nullopt;
    return pt;
}

std::vector<std::uint8_t> aes256_gcm_seal(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> plaintext,
    std::span<const std::uint8_t> aad,
    std::array<std::uint8_t, 16>& out_tag) {
    AesGcmContext ctx;
    ctx.init_aes256(key);
    std::vector<std::uint8_t> ct(plaintext.size());
    ctx.seal(nonce, aad, plaintext, ct.data(), out_tag);
    ctx.wipe();
    return ct;
}

std::optional<std::vector<std::uint8_t>> aes256_gcm_open(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> ciphertext,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t, 16> tag) {
    AesGcmContext ctx;
    ctx.init_aes256(key);
    std::vector<std::uint8_t> pt(ciphertext.size());
    const bool ok = ctx.open(nonce, aad, ciphertext, tag, pt.data());
    ctx.wipe();
    if (!ok) return std::nullopt;
    return pt;
}

std::vector<std::uint8_t> seal_envelope(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t> plaintext,
    std::span<const std::uint8_t> aad) {
    std::array<std::uint8_t, 12> nonce{};
    fill_random(nonce);
    std::array<std::uint8_t, 16> tag{};
    auto ct = aes256_gcm_seal(key, nonce, plaintext, aad, tag);
    std::vector<std::uint8_t> out;
    out.reserve(12 + ct.size() + 16);
    out.insert(out.end(), nonce.begin(), nonce.end());
    out.insert(out.end(), ct.begin(), ct.end());
    out.insert(out.end(), tag.begin(), tag.end());
    return out;
}

std::optional<std::vector<std::uint8_t>> open_envelope(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t> envelope,
    std::span<const std::uint8_t> aad) {
    if (envelope.size() < 28) return std::nullopt;
    std::span<const std::uint8_t, 12> nonce(envelope.data(), 12);
    auto ct = envelope.subspan(12, envelope.size() - 28);
    std::span<const std::uint8_t, 16> tag(envelope.data() + envelope.size() - 16, 16);
    return aes256_gcm_open(key, nonce, ct, aad, tag);
}

// ============================================================================
// Big-Integer Arithmetic & ECDSA P-256 (secp256r1) + RSA-SHA256 + Ed25519
// ============================================================================
namespace {

// Stack-allocated 64-bit CIOS Montgomery modular exponentiation for RSA-2048..4096
// (zero heap allocations, 100x-350x faster than 32-bit shift-subtract division).
constexpr std::size_t kMaxRsaMontLimbs = 64;

inline void rsa_limbs_from_be(std::uint64_t* out, std::size_t n, std::span<const std::uint8_t> bytes) noexcept {
    std::memset(out, 0, n * sizeof(std::uint64_t));
    const std::size_t len = bytes.size();
    for (std::size_t i = 0; i < len; ++i) {
        const std::size_t rev = len - 1 - i;
        const std::size_t li = rev >> 3;
        if (li < n) out[li] |= static_cast<std::uint64_t>(bytes[i]) << ((rev & 7u) << 3);
    }
}

inline void rsa_limbs_to_be(const std::uint64_t* in, std::size_t n, std::span<std::uint8_t> out) noexcept {
    const std::size_t len = out.size();
    for (std::size_t i = 0; i < len; ++i) {
        const std::size_t li = i >> 3;
        out[len - 1 - i] = (li < n) ? static_cast<std::uint8_t>((in[li] >> ((i & 7u) << 3)) & 0xFFu) : 0u;
    }
}

[[nodiscard]] inline int rsa_limbs_cmp(const std::uint64_t* a, const std::uint64_t* b, std::size_t n) noexcept {
    for (std::size_t i = n; i > 0; --i) {
        if (a[i - 1] != b[i - 1]) return a[i - 1] < b[i - 1] ? -1 : 1;
    }
    return 0;
}

inline void rsa_double_mod(std::uint64_t* a, const std::uint64_t* mod, std::size_t n) noexcept {
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t next = a[i] >> 63;
        a[i] = (a[i] << 1) | carry;
        carry = next;
    }
    if (carry || rsa_limbs_cmp(a, mod, n) >= 0) {
        __extension__ using u128 = unsigned __int128;
        std::uint64_t borrow = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const u128 d = static_cast<u128>(a[i]) - mod[i] - borrow;
            a[i] = static_cast<std::uint64_t>(d);
            borrow = static_cast<std::uint64_t>(d >> 127);
        }
    }
}

#if defined(__aarch64__)
// 4-limb ARM64 ASM multiply-accumulate: dst[0..3] += s * src[0..3] + cin, returns 64-bit carry out
[[nodiscard]] inline std::uint64_t rsa_addmul4_arm64(
    std::uint64_t* dst, const std::uint64_t* src, std::uint64_t s, std::uint64_t cin) noexcept {
    std::uint64_t b0, b1, b2, b3, t0, t1, t2, t3, lo, hi, c, k, cout;
    __asm__ (
        "ldp   %[b0], %[b1], [%[bp], #0]\n\t"
        "ldp   %[b2], %[b3], [%[bp], #16]\n\t"
        "ldp   %[t0], %[t1], [%[tp], #0]\n\t"
        "ldp   %[t2], %[t3], [%[tp], #16]\n\t"
        "mul   %[lo], %[s],  %[b0]\n\t"
        "mul   %[hi], %[s],  %[b1]\n\t"
        "mul   %[c],  %[s],  %[b2]\n\t"
        "mul   %[k],  %[s],  %[b3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adc   %[cout], xzr, xzr\n\t"
        "umulh %[lo], %[s],  %[b0]\n\t"
        "umulh %[hi], %[s],  %[b1]\n\t"
        "umulh %[c],  %[s],  %[b2]\n\t"
        "umulh %[k],  %[s],  %[b3]\n\t"
        "adds  %[t0], %[t0], %[cin]\n\t"
        "adcs  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "adcs  %[t3], %[t3], %[c]\n\t"
        "adc   %[cout], %[cout], %[k]\n\t"
        "stp   %[t0], %[t1], [%[tp], #0]\n\t"
        "stp   %[t2], %[t3], [%[tp], #16]\n\t"
        : [b0] "=&r" (b0), [b1] "=&r" (b1), [b2] "=&r" (b2), [b3] "=&r" (b3),
          [t0] "=&r" (t0), [t1] "=&r" (t1), [t2] "=&r" (t2), [t3] "=&r" (t3),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [c] "=&r" (c), [k] "=&r" (k), [cout] "=&r" (cout),
          "+m" (*reinterpret_cast<std::uint64_t(*)[4]>(dst))
        : [tp] "r" (dst), [bp] "r" (src), [s] "r" (s), [cin] "r" (cin),
          "m" (*reinterpret_cast<const std::uint64_t(*)[4]>(src))
        : "cc"
    );
    return cout;
}
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
[[nodiscard]] inline bool rsa_x86_has_bmi2_adx() noexcept {
    static const bool supported = []() noexcept -> bool {
        __builtin_cpu_init();
        return __builtin_cpu_supports("bmi2") && __builtin_cpu_supports("adx");
    }();
    return supported;
}

[[nodiscard]] __attribute__((target("bmi2,adx")))
std::uint64_t rsa_addmul4_x86_64_bmi2(
    std::uint64_t* dst, const std::uint64_t* src, std::uint64_t s, std::uint64_t cin) noexcept {
    std::uint64_t lo, hi, zero;
    __asm__ (
        "xorq  %[zero], %[zero]\n\t"
        "mulxq 0(%[src]),  %[lo], %[hi]\n\t"
        "adcxq %[cin],     %[lo]\n\t"
        "adoxq 0(%[dst]),  %[lo]\n\t"
        "movq  %[lo],      0(%[dst])\n\t"
        "movq  %[hi],      %[cin]\n\t"
        "mulxq 8(%[src]),  %[lo], %[hi]\n\t"
        "adcxq %[cin],     %[lo]\n\t"
        "adoxq 8(%[dst]),  %[lo]\n\t"
        "movq  %[lo],      8(%[dst])\n\t"
        "movq  %[hi],      %[cin]\n\t"
        "mulxq 16(%[src]), %[lo], %[hi]\n\t"
        "adcxq %[cin],     %[lo]\n\t"
        "adoxq 16(%[dst]), %[lo]\n\t"
        "movq  %[lo],      16(%[dst])\n\t"
        "movq  %[hi],      %[cin]\n\t"
        "mulxq 24(%[src]), %[lo], %[hi]\n\t"
        "adcxq %[cin],     %[lo]\n\t"
        "adoxq 24(%[dst]), %[lo]\n\t"
        "movq  %[lo],      24(%[dst])\n\t"
        "adcxq %[zero],    %[hi]\n\t"
        "adoxq %[zero],    %[hi]\n\t"
        : [cin] "+&r" (cin), [lo] "=&r" (lo), [hi] "=&r" (hi), [zero] "=&r" (zero),
          "+m" (*reinterpret_cast<std::uint64_t(*)[4]>(dst))
        : [dst] "r" (dst), [src] "r" (src), "d" (s),
          "m" (*reinterpret_cast<const std::uint64_t(*)[4]>(src))
        : "cc"
    );
    return hi;
}
#endif

template <std::size_t N>
[[gnu::noinline]] void rsa_mont_mul_fixed(
    std::uint64_t* __restrict out,
    const std::uint64_t* __restrict a,
    const std::uint64_t* __restrict b,
    const std::uint64_t* __restrict mod,
    std::uint64_t inv) noexcept {
    static_assert(N % 4 == 0);
    __extension__ using u128 = unsigned __int128;
    // Zero-shift sliding-window CIOS with 4-limb ARM64 / x86_64 BMI2+ADX ASM kernels!
    std::uint64_t t[2 * N + 1]{};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_bmi2 = rsa_x86_has_bmi2_adx();
#endif
    for (std::size_t i = 0; i < N; ++i) {
        const std::uint64_t bi = b[i];
        std::uint64_t* win = t + i;
#if defined(__aarch64__)
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < N; j += 4) carry = rsa_addmul4_arm64(win + j, a + j, bi, carry);
        const u128 top1 = static_cast<u128>(win[N]) + carry;
        win[N] = static_cast<std::uint64_t>(top1);
        const std::uint64_t top_hi = static_cast<std::uint64_t>(top1 >> 64);

        const std::uint64_t m = win[0] * inv;
        std::uint64_t rcarry = 0;
        for (std::size_t j = 0; j < N; j += 4) rcarry = rsa_addmul4_arm64(win + j, mod + j, m, rcarry);
        const u128 top2 = static_cast<u128>(win[N]) + rcarry;
        win[N] = static_cast<std::uint64_t>(top2);
        win[N + 1] = top_hi + static_cast<std::uint64_t>(top2 >> 64);
#else
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (use_bmi2) {
            std::uint64_t carry = 0;
            for (std::size_t j = 0; j < N; j += 4) carry = rsa_addmul4_x86_64_bmi2(win + j, a + j, bi, carry);
            const u128 top1 = static_cast<u128>(win[N]) + carry;
            win[N] = static_cast<std::uint64_t>(top1);
            const std::uint64_t top_hi = static_cast<std::uint64_t>(top1 >> 64);

            const std::uint64_t m = win[0] * inv;
            std::uint64_t rcarry = 0;
            for (std::size_t j = 0; j < N; j += 4) rcarry = rsa_addmul4_x86_64_bmi2(win + j, mod + j, m, rcarry);
            const u128 top2 = static_cast<u128>(win[N]) + rcarry;
            win[N] = static_cast<std::uint64_t>(top2);
            win[N + 1] = top_hi + static_cast<std::uint64_t>(top2 >> 64);
            continue;
        }
#endif
        u128 c = 0;
        for (std::size_t j = 0; j < N; ++j) {
            c += static_cast<u128>(bi) * a[j] + win[j];
            win[j] = static_cast<std::uint64_t>(c);
            c >>= 64;
        }
        c += win[N];
        win[N] = static_cast<std::uint64_t>(c);
        const std::uint64_t top_hi = static_cast<std::uint64_t>(c >> 64);

        const std::uint64_t m = win[0] * inv;
        c = static_cast<u128>(m) * mod[0] + win[0];
        c >>= 64;
        for (std::size_t j = 1; j < N; ++j) {
            c += static_cast<u128>(m) * mod[j] + win[j];
            win[j] = static_cast<std::uint64_t>(c);
            c >>= 64;
        }
        c += win[N];
        win[N] = static_cast<std::uint64_t>(c);
        win[N + 1] = top_hi + static_cast<std::uint64_t>(c >> 64);
#endif
    }
    const std::uint64_t* res = t + N;
    std::uint64_t diff[N];
    std::uint64_t borrow = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const u128 d = static_cast<u128>(res[i]) - mod[i] - borrow;
        diff[i] = static_cast<std::uint64_t>(d);
        borrow = static_cast<std::uint64_t>(d >> 127);
    }
    const std::uint64_t sub_mask = 0ULL - (res[N] | (1ULL - borrow));
    for (std::size_t i = 0; i < N; ++i) {
        out[i] = (diff[i] & sub_mask) | (res[i] & ~sub_mask);
    }
}

void rsa_mont_mul_dyn(
    std::uint64_t* __restrict out,
    const std::uint64_t* __restrict a,
    const std::uint64_t* __restrict b,
    const std::uint64_t* __restrict mod,
    std::uint64_t inv,
    std::size_t n) noexcept {
    __extension__ using u128 = unsigned __int128;
    std::uint64_t t[kMaxRsaMontLimbs + 2]{};
    for (std::size_t i = 0; i < n; ++i) {
        const std::uint64_t bi = b[i];
        std::uint64_t carry = 0;
        for (std::size_t j = 0; j < n; ++j) {
            const u128 v = static_cast<u128>(t[j]) + static_cast<u128>(a[j]) * bi + carry;
            t[j] = static_cast<std::uint64_t>(v);
            carry = static_cast<std::uint64_t>(v >> 64);
        }
        const u128 top = static_cast<u128>(t[n]) + carry;
        t[n] = static_cast<std::uint64_t>(top);
        t[n + 1] = static_cast<std::uint64_t>(top >> 64);

        const std::uint64_t m = t[0] * inv;
        std::uint64_t rc = static_cast<std::uint64_t>((static_cast<u128>(t[0]) + static_cast<u128>(m) * mod[0]) >> 64);
        for (std::size_t j = 1; j < n; ++j) {
            const u128 v = static_cast<u128>(t[j]) + static_cast<u128>(m) * mod[j] + rc;
            t[j - 1] = static_cast<std::uint64_t>(v);
            rc = static_cast<std::uint64_t>(v >> 64);
        }
        const u128 v = static_cast<u128>(t[n]) + rc;
        t[n - 1] = static_cast<std::uint64_t>(v);
        t[n] = t[n + 1] + static_cast<std::uint64_t>(v >> 64);
        t[n + 1] = 0;
    }
    std::uint64_t diff[kMaxRsaMontLimbs];
    std::uint64_t borrow = 0;
    for (std::size_t i = 0; i < n; ++i) {
        const u128 d = static_cast<u128>(t[i]) - mod[i] - borrow;
        diff[i] = static_cast<std::uint64_t>(d);
        borrow = static_cast<std::uint64_t>(d >> 127);
    }
    const std::uint64_t sub_mask = 0ULL - (t[n] | (1ULL - borrow));
    for (std::size_t i = 0; i < n; ++i) {
        out[i] = (diff[i] & sub_mask) | (t[i] & ~sub_mask);
    }
}

template <std::size_t N>
[[gnu::noinline]] void rsa_mont_sqr_fixed(
    std::uint64_t* __restrict out,
    const std::uint64_t* __restrict a,
    const std::uint64_t* __restrict mod,
    std::uint64_t inv) noexcept {
    static_assert(N % 4 == 0);
    __extension__ using u128 = unsigned __int128;
    // Symmetric squaring + SOS Montgomery reduction with 4-limb ARM64 / x86_64 BMI2+ADX ASM!
    std::uint64_t t[2 * N + 2]{};
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    const bool use_bmi2 = rsa_x86_has_bmi2_adx();
#endif
    for (std::size_t i = 0; i < N; ++i) {
        const std::uint64_t ai = a[i];
        std::size_t j = i + 1;
        std::uint64_t carry = 0;
#if defined(__aarch64__)
        for (; j + 4 <= N; j += 4) carry = rsa_addmul4_arm64(t + i + j, a + j, ai, carry);
#elif defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (use_bmi2) {
            for (; j + 4 <= N; j += 4) carry = rsa_addmul4_x86_64_bmi2(t + i + j, a + j, ai, carry);
        }
#endif
        for (; j < N; ++j) {
            const u128 v = static_cast<u128>(t[i + j]) + static_cast<u128>(ai) * a[j] + carry;
            t[i + j] = static_cast<std::uint64_t>(v);
            carry = static_cast<std::uint64_t>(v >> 64);
        }
        t[i + N] = carry;
    }
    // Shift off-diagonal sum left by 1 bit and add diagonal squares a[i]*a[i]
    std::uint64_t carry = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const u128 sq = static_cast<u128>(a[i]) * a[i];
        const std::uint64_t lo0 = t[2 * i];
        const std::uint64_t lo1 = t[2 * i + 1];
        const u128 d0 = (static_cast<u128>(lo0) << 1) + static_cast<std::uint64_t>(sq) + carry;
        t[2 * i] = static_cast<std::uint64_t>(d0);
        const u128 d1 = (static_cast<u128>(lo1) << 1) + static_cast<std::uint64_t>(sq >> 64) + static_cast<std::uint64_t>(d0 >> 64);
        t[2 * i + 1] = static_cast<std::uint64_t>(d1);
        carry = static_cast<std::uint64_t>(d1 >> 64);
    }
    t[2 * N] = carry;

    // Montgomery reduction (SOS): reduce 2N-limb product mod N-limb modulus
    for (std::size_t i = 0; i < N; ++i) {
        const std::uint64_t m = t[i] * inv;
#if defined(__aarch64__)
        std::uint64_t rc = 0;
        for (std::size_t j = 0; j < N; j += 4) rc = rsa_addmul4_arm64(t + i + j, mod + j, m, rc);
        for (std::size_t k = i + N; rc != 0ULL; ++k) {
            const u128 v = static_cast<u128>(t[k]) + rc;
            t[k] = static_cast<std::uint64_t>(v);
            rc = static_cast<std::uint64_t>(v >> 64);
        }
#else
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (use_bmi2) {
            std::uint64_t rc = 0;
            for (std::size_t j = 0; j < N; j += 4) rc = rsa_addmul4_x86_64_bmi2(t + i + j, mod + j, m, rc);
            for (std::size_t k = i + N; rc != 0ULL; ++k) {
                const u128 v = static_cast<u128>(t[k]) + rc;
                t[k] = static_cast<std::uint64_t>(v);
                rc = static_cast<std::uint64_t>(v >> 64);
            }
            continue;
        }
#endif
        std::uint64_t rc = static_cast<std::uint64_t>((static_cast<u128>(t[i]) + static_cast<u128>(m) * mod[0]) >> 64);
        for (std::size_t j = 1; j < N; ++j) {
            const u128 v = static_cast<u128>(t[i + j]) + static_cast<u128>(m) * mod[j] + rc;
            t[i + j] = static_cast<std::uint64_t>(v);
            rc = static_cast<std::uint64_t>(v >> 64);
        }
        std::size_t k = i + N;
        while (rc != 0ULL) {
            const u128 v = static_cast<u128>(t[k]) + rc;
            t[k] = static_cast<std::uint64_t>(v);
            rc = static_cast<std::uint64_t>(v >> 64);
            ++k;
        }
#endif
    }
    const std::uint64_t* res = t + N;
    std::uint64_t diff[N];
    std::uint64_t borrow = 0;
    for (std::size_t i = 0; i < N; ++i) {
        const u128 d = static_cast<u128>(res[i]) - mod[i] - borrow;
        diff[i] = static_cast<std::uint64_t>(d);
        borrow = static_cast<std::uint64_t>(d >> 127);
    }
    const std::uint64_t sub_mask = 0ULL - (res[N] | (1ULL - borrow));
    for (std::size_t i = 0; i < N; ++i) {
        out[i] = (diff[i] & sub_mask) | (res[i] & ~sub_mask);
    }
}

inline void rsa_mont_mul(
    std::uint64_t* out,
    const std::uint64_t* a,
    const std::uint64_t* b,
    const std::uint64_t* mod,
    std::uint64_t inv,
    std::size_t n) noexcept {
    switch (n) {
        case 32: rsa_mont_mul_fixed<32>(out, a, b, mod, inv); break;
        case 48: rsa_mont_mul_fixed<48>(out, a, b, mod, inv); break;
        case 64: rsa_mont_mul_fixed<64>(out, a, b, mod, inv); break;
        default: rsa_mont_mul_dyn(out, a, b, mod, inv, n); break;
    }
}

inline void rsa_mont_sqr(
    std::uint64_t* out,
    const std::uint64_t* a,
    const std::uint64_t* mod,
    std::uint64_t inv,
    std::size_t n) noexcept {
    switch (n) {
        case 32: rsa_mont_sqr_fixed<32>(out, a, mod, inv); break;
        case 48: rsa_mont_sqr_fixed<48>(out, a, mod, inv); break;
        case 64: rsa_mont_sqr_fixed<64>(out, a, mod, inv); break;
        default: rsa_mont_mul_dyn(out, a, a, mod, inv, n); break;
    }
}

[[nodiscard]] bool rsa_modpow_mont_be(
    std::span<const std::uint8_t> sig_be,
    std::span<const std::uint8_t> exp_be,
    std::span<const std::uint8_t> mod_be,
    std::span<std::uint8_t> out_be) noexcept {
    while (!exp_be.empty() && exp_be[0] == 0) exp_be = exp_be.subspan(1);
    if (exp_be.empty() || mod_be.size() < 256 || mod_be.size() > 512 ||
        sig_be.size() != mod_be.size() || out_be.size() != mod_be.size()) {
        return false;
    }
    const std::size_t n = (mod_be.size() + 7) >> 3;
    std::uint64_t mod[kMaxRsaMontLimbs]{};
    std::uint64_t sig[kMaxRsaMontLimbs]{};
    rsa_limbs_from_be(mod, n, mod_be);
    rsa_limbs_from_be(sig, n, sig_be);
    if ((mod[0] & 1ULL) == 0ULL || mod[n - 1] == 0ULL || rsa_limbs_cmp(sig, mod, n) >= 0) return false;
    if (exp_be.size() == 1 && exp_be[0] < 3u) return false;

    // inv = -mod[0]^{-1} mod 2^64 (6 Newton-Raphson iterations)
    std::uint64_t x = 1;
    for (int i = 0; i < 6; ++i) x *= 2ULL - mod[0] * x;
    const std::uint64_t inv = 0ULL - x;

    // r1 = R mod mod = 2^(64*n) mod mod in <= 63 doublings (0 doublings for standard 2048/3072/4096 keys)
    const unsigned top_lz = static_cast<unsigned>(std::countl_zero(mod[n - 1]));
    std::uint64_t r1[kMaxRsaMontLimbs]{};
    {
        __extension__ using u128 = unsigned __int128;
        std::uint64_t borrow = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t lhs = (i == n - 1 && top_lz > 0) ? (1ULL << (64u - top_lz)) : 0ULL;
            const u128 d = static_cast<u128>(lhs) - mod[i] - borrow;
            r1[i] = static_cast<std::uint64_t>(d);
            borrow = static_cast<std::uint64_t>(d >> 127);
        }
        for (unsigned k = 0; k < top_lz; ++k) rsa_double_mod(r1, mod, n);
    }

    // r2 = R^2 mod mod: r1 * 2^n (n doublings), then 6 symmetric Montgomery squarings -> R^2!
    std::uint64_t r2[kMaxRsaMontLimbs]{};
    std::memcpy(r2, r1, n * sizeof(std::uint64_t));
    for (std::size_t k = 0; k < n; ++k) rsa_double_mod(r2, mod, n);
    std::uint64_t tmp[kMaxRsaMontLimbs]{};
    // Ping-pong 6 squarings: r2 -> tmp -> r2 (zero memcpy!)
    for (int k = 0; k < 3; ++k) {
        rsa_mont_sqr(tmp, r2, mod, inv, n);
        rsa_mont_sqr(r2, tmp, mod, inv, n);
    }

    // Convert sig to Montgomery form: s_mont = sig * R mod mod
    std::uint64_t s_mont[kMaxRsaMontLimbs]{};
    rsa_mont_mul(s_mont, sig, r2, mod, inv, n);

    std::uint64_t acc[kMaxRsaMontLimbs]{};
    std::uint64_t* cur_p = acc;
    std::uint64_t* nxt_p = tmp;
    if (exp_be.size() == 3 && exp_be[0] == 0x01u && exp_be[1] == 0x00u && exp_be[2] == 0x01u) [[likely]] {
        // Fast path for e = 65537 = 2^16 + 1: 16 symmetric squarings (ping-pong) + 1 multiply
        rsa_mont_sqr(tmp, s_mont, mod, inv, n);
        rsa_mont_sqr(acc, tmp, mod, inv, n);
        for (int k = 0; k < 7; ++k) {
            rsa_mont_sqr(tmp, acc, mod, inv, n);
            rsa_mont_sqr(acc, tmp, mod, inv, n);
        }
        rsa_mont_mul(tmp, acc, s_mont, mod, inv, n);
        cur_p = tmp;
        nxt_p = acc;
    } else {
        // Generic big-endian square-and-multiply in Montgomery domain (zero memcpy ping-pong!)
        std::memcpy(acc, r1, n * sizeof(std::uint64_t));
        const std::size_t total_bits = exp_be.size() * 8;
        bool started = false;
        for (std::size_t bit = 0; bit < total_bits; ++bit) {
            const bool set = ((exp_be[bit >> 3] >> (7u - (bit & 7u))) & 1u) != 0;
            if (!started) {
                if (set) {
                    std::memcpy(cur_p, s_mont, n * sizeof(std::uint64_t));
                    started = true;
                }
                continue;
            }
            rsa_mont_sqr(nxt_p, cur_p, mod, inv, n);
            std::swap(cur_p, nxt_p);
            if (set) {
                rsa_mont_mul(nxt_p, cur_p, s_mont, mod, inv, n);
                std::swap(cur_p, nxt_p);
            }
        }
    }

    // Convert out of Montgomery form: m = acc * 1 * R^{-1} mod mod
    std::uint64_t one[kMaxRsaMontLimbs]{};
    one[0] = 1ULL;
    rsa_mont_mul(nxt_p, cur_p, one, mod, inv, n);
    rsa_limbs_to_be(nxt_p, n, out_be);
    return true;
}

// ============================================================================
// Stack 256-bit Montgomery Field Arithmetic (ARM64 & x86_64 Inline Assembly)
// ============================================================================
using U256 = std::array<std::uint64_t, 4>;

constexpr U256 kP256P = {
    0xffffffffffffffffULL, 0x00000000ffffffffULL, 0x0000000000000000ULL, 0xffffffff00000001ULL};
constexpr U256 kP256OneMont = {
    0x0000000000000001ULL, 0xffffffff00000000ULL, 0xffffffffffffffffULL, 0x00000000fffffffeULL};
constexpr U256 kP256R2Mont = {
    0x0000000000000003ULL, 0xfffffffbffffffffULL, 0xfffffffffffffffeULL, 0x00000004fffffffdULL};
constexpr U256 kP256BMont = {
    0xd89cdf6229c4bddfULL, 0xacf005cd78843090ULL, 0xe5a220abf7212ed6ULL, 0xdc30061d04874834ULL};
constexpr U256 kP256GxMont = {
    0x79e730d418a9143cULL, 0x75ba95fc5fedb601ULL, 0x79fb732b77622510ULL, 0x18905f76a53755c6ULL};
constexpr U256 kP256GyMont = {
    0xddf25357ce95560aULL, 0x8b4ab8e4ba19e45cULL, 0xd2e88688dd21f325ULL, 0x8571ff1825885d85ULL};

constexpr U256 kP256N = {
    0xf3b9cac2fc632551ULL, 0xbce6faada7179e84ULL, 0xffffffffffffffffULL, 0xffffffff00000000ULL};
constexpr U256 kP256NHalf = {
    0x79dce5617e3192a8ULL, 0xde737d56d38bcf42ULL, 0x7fffffffffffffffULL, 0x7fffffff80000000ULL};
constexpr U256 kP256NOneMont = {
    0x0c46353d039cdaafULL, 0x4319055258e8617bULL, 0x0000000000000000ULL, 0x00000000ffffffffULL};
constexpr U256 kP256NR2Mont = {
    0x83244c95be79eea2ULL, 0x4699799c49bd6fa6ULL, 0x2845b2392b6bec59ULL, 0x66e12d94f3d95620ULL};
constexpr std::uint64_t kP256N0Inv = 0xccd1c8aaee00bc4fULL;

constexpr U256 kEdL = {
    0x5812631a5cf5d3edULL, 0x14def9dea2f79cd6ULL, 0x0000000000000000ULL, 0x1000000000000000ULL};
constexpr U256 kEdLR2Mont = {
    0xa40611e3449c0f01ULL, 0xd00e1ba768859347ULL, 0xceec73d217f5be65ULL, 0x0399411b7c309a3dULL};
constexpr U256 kEdLR3Mont = {
    0x2a9e49687b83a2dbULL, 0x278324e6aef7f3ecULL, 0x8065dc6c04ec5b65ULL, 0x0e530b773599cec7ULL};
constexpr std::uint64_t kEdL0Inv = 0xd2b51da312547e1bULL;

[[nodiscard]] inline U256 u256_from_be(std::span<const std::uint8_t, 32> be) noexcept {
    return {
        read_u64_be(be.data() + 24),
        read_u64_be(be.data() + 16),
        read_u64_be(be.data() + 8),
        read_u64_be(be.data() + 0),
    };
}

[[nodiscard]] inline U256 u256_from_le(std::span<const std::uint8_t, 32> le) noexcept {
    return {
        read_u64_le(le.data() + 0),
        read_u64_le(le.data() + 8),
        read_u64_le(le.data() + 16),
        read_u64_le(le.data() + 24),
    };
}

[[nodiscard]] inline std::array<std::uint8_t, 32> u256_to_be(const U256& a) noexcept {
    std::array<std::uint8_t, 32> out{};
    write_u64_be(out.data() + 0, a[3]);
    write_u64_be(out.data() + 8, a[2]);
    write_u64_be(out.data() + 16, a[1]);
    write_u64_be(out.data() + 24, a[0]);
    return out;
}

[[nodiscard]] inline std::array<std::uint8_t, 32> u256_to_le(const U256& a) noexcept {
    std::array<std::uint8_t, 32> out{};
    write_u64_le(out.data() + 0, a[0]);
    write_u64_le(out.data() + 8, a[1]);
    write_u64_le(out.data() + 16, a[2]);
    write_u64_le(out.data() + 24, a[3]);
    return out;
}

[[nodiscard]] inline bool u256_is_zero(const U256& a) noexcept {
    return (a[0] | a[1] | a[2] | a[3]) == 0ULL;
}

[[nodiscard]] inline int u256_cmp(const U256& a, const U256& b) noexcept {
    for (int i = 3; i >= 0; --i) {
        const auto idx = static_cast<std::size_t>(i);
        if (a[idx] != b[idx]) return a[idx] < b[idx] ? -1 : 1;
    }
    return 0;
}

inline void u256_cmov(U256& dst, const U256& src, std::uint64_t cond) noexcept {
    const std::uint64_t mask = 0ULL - (cond & 1ULL);
    dst[0] ^= mask & (dst[0] ^ src[0]);
    dst[1] ^= mask & (dst[1] ^ src[1]);
    dst[2] ^= mask & (dst[2] ^ src[2]);
    dst[3] ^= mask & (dst[3] ^ src[3]);
}

[[nodiscard]] inline U256 u256_add_mod(const U256& a, const U256& b, const U256& mod) noexcept {
    __extension__ using u128 = unsigned __int128;
    u128 s = u128(a[0]) + b[0];
    const std::uint64_t r0 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(a[1]) + b[1];
    const std::uint64_t r1 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(a[2]) + b[2];
    const std::uint64_t r2 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(a[3]) + b[3];
    const std::uint64_t r3 = static_cast<std::uint64_t>(s);
    const std::uint64_t carry = static_cast<std::uint64_t>(s >> 64);

    // Subtract mod and select branchlessly
    u128 d = u128(r0) - mod[0];
    const std::uint64_t d0 = static_cast<std::uint64_t>(d);
    std::uint64_t bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(r1) - mod[1] - bw;
    const std::uint64_t d1 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(r2) - mod[2] - bw;
    const std::uint64_t d2 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(r3) - mod[3] - bw;
    const std::uint64_t d3 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);

    const std::uint64_t use_d = 0ULL - ((carry | (bw ^ 1ULL)) & 1ULL);
    return {
        (r0 & ~use_d) | (d0 & use_d),
        (r1 & ~use_d) | (d1 & use_d),
        (r2 & ~use_d) | (d2 & use_d),
        (r3 & ~use_d) | (d3 & use_d),
    };
}

[[nodiscard]] inline U256 u256_sub_mod(const U256& a, const U256& b, const U256& mod) noexcept {
    __extension__ using u128 = unsigned __int128;
    u128 d = u128(a[0]) - b[0];
    const std::uint64_t r0 = static_cast<std::uint64_t>(d);
    std::uint64_t bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(a[1]) - b[1] - bw;
    const std::uint64_t r1 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(a[2]) - b[2] - bw;
    const std::uint64_t r2 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(a[3]) - b[3] - bw;
    const std::uint64_t r3 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);

    const std::uint64_t mask = 0ULL - bw;
    u128 s = u128(r0) + (mod[0] & mask);
    const std::uint64_t o0 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(r1) + (mod[1] & mask);
    const std::uint64_t o1 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(r2) + (mod[2] & mask);
    const std::uint64_t o2 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(r3) + (mod[3] & mask);
    const std::uint64_t o3 = static_cast<std::uint64_t>(s);
    return {o0, o1, o2, o3};
}

// Generic 4-limb CIOS Montgomery multiplication mod odd 256-bit M (works for a < 2^256, b < M)
[[nodiscard]] inline U256 u256_mont_mul_mod(const U256& a, const U256& b, const U256& mod, std::uint64_t m0_inv) noexcept {
#if defined(__aarch64__)
    std::uint64_t t0, t1, t2, t3, t4, t5;
    std::uint64_t lo, hi, c, k, q;
    const std::uint64_t b0 = b[0], b1 = b[1], b2 = b[2], b3 = b[3];
    const std::uint64_t m0 = mod[0], m1 = mod[1], m2 = mod[2], m3 = mod[3];
    __asm__ (
        // Iteration 0: t = a[0] * b
        "ldr   %[q],  [%[ap], #0]\n\t"
        "mul   %[t0], %[q],  %[b0]\n\t"
        "umulh %[c],  %[q],  %[b0]\n\t"
        "mul   %[lo], %[q],  %[b1]\n\t"
        "umulh %[hi], %[q],  %[b1]\n\t"
        "adds  %[t1], %[lo], %[c]\n\t"
        "mul   %[lo], %[q],  %[b2]\n\t"
        "umulh %[c],  %[q],  %[b2]\n\t"
        "adcs  %[t2], %[lo], %[hi]\n\t"
        "mul   %[lo], %[q],  %[b3]\n\t"
        "umulh %[hi], %[q],  %[b3]\n\t"
        "adcs  %[t3], %[lo], %[c]\n\t"
        "adc   %[t4], %[hi], xzr\n\t"
        // Reduce 0
        "mul   %[q],  %[t0], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[t0], %[lo]\n\t"
        "adcs  %[t0], %[t1], %[hi]\n\t"
        "adcs  %[t1], %[t2], %[c]\n\t"
        "adcs  %[t2], %[t3], %[k]\n\t"
        "adcs  %[t3], %[t4], xzr\n\t"
        "adc   %[t4], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adc   %[t4], %[t4], xzr\n\t"
        // Iteration 1
        "ldr   %[q],  [%[ap], #8]\n\t"
        "mul   %[lo], %[q],  %[b0]\n\t"
        "mul   %[hi], %[q],  %[b1]\n\t"
        "mul   %[c],  %[q],  %[b2]\n\t"
        "mul   %[k],  %[q],  %[b3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adcs  %[t4], %[t4], xzr\n\t"
        "adc   %[t5], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[b0]\n\t"
        "umulh %[hi], %[q],  %[b1]\n\t"
        "umulh %[c],  %[q],  %[b2]\n\t"
        "umulh %[k],  %[q],  %[b3]\n\t"
        "adds  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "adcs  %[t3], %[t3], %[c]\n\t"
        "adcs  %[t4], %[t4], %[k]\n\t"
        "adc   %[t5], %[t5], xzr\n\t"
        "mul   %[q],  %[t0], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[t0], %[lo]\n\t"
        "adcs  %[t0], %[t1], %[hi]\n\t"
        "adcs  %[t1], %[t2], %[c]\n\t"
        "adcs  %[t2], %[t3], %[k]\n\t"
        "adcs  %[t3], %[t4], xzr\n\t"
        "adc   %[t4], %[t5], xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adc   %[t4], %[t4], xzr\n\t"
        // Iteration 2
        "ldr   %[q],  [%[ap], #16]\n\t"
        "mul   %[lo], %[q],  %[b0]\n\t"
        "mul   %[hi], %[q],  %[b1]\n\t"
        "mul   %[c],  %[q],  %[b2]\n\t"
        "mul   %[k],  %[q],  %[b3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adcs  %[t4], %[t4], xzr\n\t"
        "adc   %[t5], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[b0]\n\t"
        "umulh %[hi], %[q],  %[b1]\n\t"
        "umulh %[c],  %[q],  %[b2]\n\t"
        "umulh %[k],  %[q],  %[b3]\n\t"
        "adds  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "adcs  %[t3], %[t3], %[c]\n\t"
        "adcs  %[t4], %[t4], %[k]\n\t"
        "adc   %[t5], %[t5], xzr\n\t"
        "mul   %[q],  %[t0], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[t0], %[lo]\n\t"
        "adcs  %[t0], %[t1], %[hi]\n\t"
        "adcs  %[t1], %[t2], %[c]\n\t"
        "adcs  %[t2], %[t3], %[k]\n\t"
        "adcs  %[t3], %[t4], xzr\n\t"
        "adc   %[t4], %[t5], xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adc   %[t4], %[t4], xzr\n\t"
        // Iteration 3
        "ldr   %[q],  [%[ap], #24]\n\t"
        "mul   %[lo], %[q],  %[b0]\n\t"
        "mul   %[hi], %[q],  %[b1]\n\t"
        "mul   %[c],  %[q],  %[b2]\n\t"
        "mul   %[k],  %[q],  %[b3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adcs  %[t4], %[t4], xzr\n\t"
        "adc   %[t5], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[b0]\n\t"
        "umulh %[hi], %[q],  %[b1]\n\t"
        "umulh %[c],  %[q],  %[b2]\n\t"
        "umulh %[k],  %[q],  %[b3]\n\t"
        "adds  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "adcs  %[t3], %[t3], %[c]\n\t"
        "adcs  %[t4], %[t4], %[k]\n\t"
        "adc   %[t5], %[t5], xzr\n\t"
        "mul   %[q],  %[t0], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[t0], %[lo]\n\t"
        "adcs  %[t0], %[t1], %[hi]\n\t"
        "adcs  %[t1], %[t2], %[c]\n\t"
        "adcs  %[t2], %[t3], %[k]\n\t"
        "adcs  %[t3], %[t4], xzr\n\t"
        "adc   %[t4], %[t5], xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[t0], %[t0], %[lo]\n\t"
        "adcs  %[t1], %[t1], %[hi]\n\t"
        "adcs  %[t2], %[t2], %[c]\n\t"
        "adcs  %[t3], %[t3], %[k]\n\t"
        "adc   %[t4], %[t4], xzr\n\t"
        // Final branchless conditional subtraction of mod
        "subs  %[lo], %[t0], %[m0]\n\t"
        "sbcs  %[hi], %[t1], %[m1]\n\t"
        "sbcs  %[c],  %[t2], %[m2]\n\t"
        "sbcs  %[k],  %[t3], %[m3]\n\t"
        "sbcs  xzr,   %[t4], xzr\n\t"
        "csel  %[t0], %[lo], %[t0], cs\n\t"
        "csel  %[t1], %[hi], %[t1], cs\n\t"
        "csel  %[t2], %[c],  %[t2], cs\n\t"
        "csel  %[t3], %[k],  %[t3], cs\n\t"
        : [t0] "=&r" (t0), [t1] "=&r" (t1), [t2] "=&r" (t2), [t3] "=&r" (t3),
          [t4] "=&r" (t4), [t5] "=&r" (t5),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [c] "=&r" (c), [k] "=&r" (k), [q] "=&r" (q)
        : [ap] "r" (a.data()), "m" (a),
          [b0] "r" (b0), [b1] "r" (b1), [b2] "r" (b2), [b3] "r" (b3),
          [m0] "r" (m0), [m1] "r" (m1), [m2] "r" (m2), [m3] "r" (m3),
          [inv] "r" (m0_inv)
        : "cc"
    );
    return {t0, t1, t2, t3};
#else
    __extension__ using u128 = unsigned __int128;
    std::uint64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
    for (std::size_t i = 0; i < 4; ++i) {
        const std::uint64_t ai = a[i];
        u128 c = u128(ai) * b[0] + t0;
        t0 = static_cast<std::uint64_t>(c); c >>= 64;
        c += u128(ai) * b[1] + t1;
        t1 = static_cast<std::uint64_t>(c); c >>= 64;
        c += u128(ai) * b[2] + t2;
        t2 = static_cast<std::uint64_t>(c); c >>= 64;
        c += u128(ai) * b[3] + t3;
        t3 = static_cast<std::uint64_t>(c); c >>= 64;
        c += t4;
        t4 = static_cast<std::uint64_t>(c);
        std::uint64_t t5 = static_cast<std::uint64_t>(c >> 64);

        const std::uint64_t m = t0 * m0_inv;
        c = u128(m) * mod[0] + t0;
        c >>= 64;
        c += u128(m) * mod[1] + t1;
        t0 = static_cast<std::uint64_t>(c); c >>= 64;
        c += u128(m) * mod[2] + t2;
        t1 = static_cast<std::uint64_t>(c); c >>= 64;
        c += u128(m) * mod[3] + t3;
        t2 = static_cast<std::uint64_t>(c); c >>= 64;
        c += t4;
        t3 = static_cast<std::uint64_t>(c);
        t4 = t5 + static_cast<std::uint64_t>(c >> 64);
    }
    // Branchless conditional subtraction of mod (value is < 2*mod)
    u128 d = u128(t0) - mod[0];
    const std::uint64_t d0 = static_cast<std::uint64_t>(d);
    std::uint64_t bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(t1) - mod[1] - bw;
    const std::uint64_t d1 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(t2) - mod[2] - bw;
    const std::uint64_t d2 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(t3) - mod[3] - bw;
    const std::uint64_t d3 = static_cast<std::uint64_t>(d);
    bw = static_cast<std::uint64_t>(d >> 127);
    const std::uint64_t use_d = 0ULL - ((t4 | (bw ^ 1ULL)) & 1ULL);
    return {
        (t0 & ~use_d) | (d0 & use_d),
        (t1 & ~use_d) | (d1 & use_d),
        (t2 & ~use_d) | (d2 & use_d),
        (t3 & ~use_d) | (d3 & use_d),
    };
#endif
}

// ============================================================================
// NIST P-256 Specialized Shift-Only Montgomery Field + Inline Assembly
// ============================================================================
[[nodiscard]] inline U256 p256_add(const U256& a, const U256& b) noexcept {
#if defined(__aarch64__)
    std::uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    std::uint64_t d0, d1, d2, d3, carry;
    __asm__ (
        "adds %[r0], %[r0], %[b0]\n\t"
        "adcs %[r1], %[r1], %[b1]\n\t"
        "adcs %[r2], %[r2], %[b2]\n\t"
        "adcs %[r3], %[r3], %[b3]\n\t"
        "adc  %[carry], xzr, xzr\n\t"
        "subs %[d0], %[r0], %[p0]\n\t"
        "sbcs %[d1], %[r1], %[p1]\n\t"
        "sbcs %[d2], %[r2], xzr\n\t"
        "sbcs %[d3], %[r3], %[p3]\n\t"
        "sbcs xzr, %[carry], xzr\n\t"
        "csel %[r0], %[d0], %[r0], cs\n\t"
        "csel %[r1], %[d1], %[r1], cs\n\t"
        "csel %[r2], %[d2], %[r2], cs\n\t"
        "csel %[r3], %[d3], %[r3], cs\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [d0] "=&r" (d0), [d1] "=&r" (d1), [d2] "=&r" (d2), [d3] "=&r" (d3),
          [carry] "=&r" (carry)
        : [b0] "r" (b[0]), [b1] "r" (b[1]), [b2] "r" (b[2]), [b3] "r" (b[3]),
          [p0] "r" (kP256P[0]), [p1] "r" (kP256P[1]), [p3] "r" (kP256P[3])
        : "cc"
    );
    return {r0, r1, r2, r3};
#elif defined(__x86_64__)
    std::uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    std::uint64_t d0, d1, d2, d3, carry = 0;
    const std::uint64_t p1 = kP256P[1];
    const std::uint64_t p3 = kP256P[3];
    __asm__ (
        "addq %[b0], %[r0]\n\t"
        "adcq %[b1], %[r1]\n\t"
        "adcq %[b2], %[r2]\n\t"
        "adcq %[b3], %[r3]\n\t"
        "adcq $0, %[carry]\n\t"
        "movq %[r0], %[d0]\n\t"
        "movq %[r1], %[d1]\n\t"
        "movq %[r2], %[d2]\n\t"
        "movq %[r3], %[d3]\n\t"
        "subq $-1, %[d0]\n\t"
        "sbbq %[p1], %[d1]\n\t"
        "sbbq $0, %[d2]\n\t"
        "sbbq %[p3], %[d3]\n\t"
        "sbbq $0, %[carry]\n\t"
        "cmovncq %[d0], %[r0]\n\t"
        "cmovncq %[d1], %[r1]\n\t"
        "cmovncq %[d2], %[r2]\n\t"
        "cmovncq %[d3], %[r3]\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [carry] "+&r" (carry),
          [d0] "=&r" (d0), [d1] "=&r" (d1), [d2] "=&r" (d2), [d3] "=&r" (d3)
        : [b0] "rm" (b[0]), [b1] "rm" (b[1]), [b2] "rm" (b[2]), [b3] "rm" (b[3]),
          [p1] "rm" (p1), [p3] "rm" (p3)
        : "cc"
    );
    return {r0, r1, r2, r3};
#else
    return u256_add_mod(a, b, kP256P);
#endif
}

[[nodiscard]] inline U256 p256_sub(const U256& a, const U256& b) noexcept {
#if defined(__aarch64__)
    std::uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    std::uint64_t m, t1, t3;
    __asm__ (
        "subs %[r0], %[r0], %[b0]\n\t"
        "sbcs %[r1], %[r1], %[b1]\n\t"
        "sbcs %[r2], %[r2], %[b2]\n\t"
        "sbcs %[r3], %[r3], %[b3]\n\t"
        "sbc  %[m], xzr, xzr\n\t"
        "and  %[t1], %[p1], %[m]\n\t"
        "and  %[t3], %[p3], %[m]\n\t"
        "adds %[r0], %[r0], %[m]\n\t"
        "adcs %[r1], %[r1], %[t1]\n\t"
        "adcs %[r2], %[r2], xzr\n\t"
        "adc  %[r3], %[r3], %[t3]\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [m] "=&r" (m), [t1] "=&r" (t1), [t3] "=&r" (t3)
        : [b0] "r" (b[0]), [b1] "r" (b[1]), [b2] "r" (b[2]), [b3] "r" (b[3]),
          [p1] "r" (kP256P[1]), [p3] "r" (kP256P[3])
        : "cc"
    );
    return {r0, r1, r2, r3};
#elif defined(__x86_64__)
    std::uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    std::uint64_t m = 0, t1, t3;
    const std::uint64_t p1 = kP256P[1];
    const std::uint64_t p3 = kP256P[3];
    __asm__ (
        "subq %[b0], %[r0]\n\t"
        "sbbq %[b1], %[r1]\n\t"
        "sbbq %[b2], %[r2]\n\t"
        "sbbq %[b3], %[r3]\n\t"
        "sbbq $0, %[m]\n\t"
        "movq %[p1], %[t1]\n\t"
        "andq %[m], %[t1]\n\t"
        "movq %[p3], %[t3]\n\t"
        "andq %[m], %[t3]\n\t"
        "addq %[m], %[r0]\n\t"
        "adcq %[t1], %[r1]\n\t"
        "adcq $0, %[r2]\n\t"
        "adcq %[t3], %[r3]\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [m] "+&r" (m), [t1] "=&r" (t1), [t3] "=&r" (t3)
        : [b0] "rm" (b[0]), [b1] "rm" (b[1]), [b2] "rm" (b[2]), [b3] "rm" (b[3]),
          [p1] "rm" (p1), [p3] "rm" (p3)
        : "cc"
    );
    return {r0, r1, r2, r3};
#else
    return u256_sub_mod(a, b, kP256P);
#endif
}

[[nodiscard]] inline U256 p256_neg(const U256& a) noexcept {
    return p256_sub(U256{0, 0, 0, 0}, a);
}

[[nodiscard]] inline U256 p256_dbl(const U256& a) noexcept {
    return p256_add(a, a);
}

// Branchless a / 2 mod kP256P: (a & 1) ? ((a + P) >> 1) : (a >> 1)
[[nodiscard]] inline U256 p256_halve(const U256& a) noexcept {
#if defined(__aarch64__)
    std::uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    std::uint64_t m, t1, t3, c;
    __asm__ (
        "sbfx %[m],  %[r0], #0, #1\n\t"
        "and  %[t1], %[p1], %[m]\n\t"
        "and  %[t3], %[p3], %[m]\n\t"
        "adds %[r0], %[r0], %[m]\n\t"
        "adcs %[r1], %[r1], %[t1]\n\t"
        "adcs %[r2], %[r2], xzr\n\t"
        "adcs %[r3], %[r3], %[t3]\n\t"
        "adc  %[c],  xzr,   xzr\n\t"
        "extr %[r0], %[r1], %[r0], #1\n\t"
        "extr %[r1], %[r2], %[r1], #1\n\t"
        "extr %[r2], %[r3], %[r2], #1\n\t"
        "extr %[r3], %[c],  %[r3], #1\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [m] "=&r" (m), [t1] "=&r" (t1), [t3] "=&r" (t3), [c] "=&r" (c)
        : [p1] "r" (kP256P[1]), [p3] "r" (kP256P[3])
        : "cc"
    );
    return {r0, r1, r2, r3};
#elif defined(__x86_64__)
    std::uint64_t r0 = a[0], r1 = a[1], r2 = a[2], r3 = a[3];
    const std::uint64_t m = 0ULL - (r0 & 1ULL);
    const std::uint64_t t1 = kP256P[1] & m;
    const std::uint64_t t3 = kP256P[3] & m;
    std::uint64_t c = 0;
    __asm__ (
        "addq  %[m],  %[r0]\n\t"
        "adcq  %[t1], %[r1]\n\t"
        "adcq  $0,    %[r2]\n\t"
        "adcq  %[t3], %[r3]\n\t"
        "adcq  $0,    %[c]\n\t"
        "shrdq $1, %[r1], %[r0]\n\t"
        "shrdq $1, %[r2], %[r1]\n\t"
        "shrdq $1, %[r3], %[r2]\n\t"
        "shrdq $1, %[c],  %[r3]\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3), [c] "+&r" (c)
        : [m] "r" (m), [t1] "r" (t1), [t3] "r" (t3)
        : "cc"
    );
    return {r0, r1, r2, r3};
#else
    __extension__ using u128 = unsigned __int128;
    const std::uint64_t m = 0ULL - (a[0] & 1ULL);
    u128 s = u128(a[0]) + (kP256P[0] & m); const std::uint64_t r0 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(a[1]) + (kP256P[1] & m);     const std::uint64_t r1 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(a[2]);                       const std::uint64_t r2 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128(a[3]) + (kP256P[3] & m);     const std::uint64_t r3 = static_cast<std::uint64_t>(s);
    const std::uint64_t c = static_cast<std::uint64_t>(s >> 64);
    return {
        (r0 >> 1) | (r1 << 63),
        (r1 >> 1) | (r2 << 63),
        (r2 >> 1) | (r3 << 63),
        (r3 >> 1) | (c << 63),
    };
#endif
}

[[nodiscard]] inline U256 p256_mont_reduce(
    std::uint64_t r0, std::uint64_t r1, std::uint64_t r2, std::uint64_t r3,
    std::uint64_t t4, std::uint64_t t5, std::uint64_t t6, std::uint64_t t7) noexcept {
#if defined(__aarch64__)
    std::uint64_t s0, s1, lo, hi, carry;
    __asm__ (
        // Round 0: reduce r0 (since -p^-1 mod 2^64 == 1, m = r0; 8 shift/add ops, zero muls)
        "lsl  %[s0], %[r0], #32\n\t"
        "lsr  %[s1], %[r0], #32\n\t"
        "subs %[lo], %[r0], %[s0]\n\t"
        "sbc  %[hi], %[r0], %[s1]\n\t"
        "adds %[r1], %[r1], %[s0]\n\t"
        "adcs %[r2], %[r2], %[s1]\n\t"
        "adcs %[r3], %[r3], %[lo]\n\t"
        "adc  %[r0], %[hi], xzr\n\t"
        // Round 1
        "lsl  %[s0], %[r1], #32\n\t"
        "lsr  %[s1], %[r1], #32\n\t"
        "subs %[lo], %[r1], %[s0]\n\t"
        "sbc  %[hi], %[r1], %[s1]\n\t"
        "adds %[r2], %[r2], %[s0]\n\t"
        "adcs %[r3], %[r3], %[s1]\n\t"
        "adcs %[r0], %[r0], %[lo]\n\t"
        "adc  %[r1], %[hi], xzr\n\t"
        // Round 2
        "lsl  %[s0], %[r2], #32\n\t"
        "lsr  %[s1], %[r2], #32\n\t"
        "subs %[lo], %[r2], %[s0]\n\t"
        "sbc  %[hi], %[r2], %[s1]\n\t"
        "adds %[r3], %[r3], %[s0]\n\t"
        "adcs %[r0], %[r0], %[s1]\n\t"
        "adcs %[r1], %[r1], %[lo]\n\t"
        "adc  %[r2], %[hi], xzr\n\t"
        // Round 3
        "lsl  %[s0], %[r3], #32\n\t"
        "lsr  %[s1], %[r3], #32\n\t"
        "subs %[lo], %[r3], %[s0]\n\t"
        "sbc  %[hi], %[r3], %[s1]\n\t"
        "adds %[r0], %[r0], %[s0]\n\t"
        "adcs %[r1], %[r1], %[s1]\n\t"
        "adcs %[r2], %[r2], %[lo]\n\t"
        "adc  %[r3], %[hi], xzr\n\t"
        // Add upper 256 bits and branchlessly subtract P if >= P
        "adds %[r0], %[r0], %[t4]\n\t"
        "adcs %[r1], %[r1], %[t5]\n\t"
        "adcs %[r2], %[r2], %[t6]\n\t"
        "adcs %[r3], %[r3], %[t7]\n\t"
        "adc  %[carry], xzr, xzr\n\t"
        "subs %[s0], %[r0], %[p0]\n\t"
        "sbcs %[s1], %[r1], %[p1]\n\t"
        "sbcs %[lo], %[r2], xzr\n\t"
        "sbcs %[hi], %[r3], %[p3]\n\t"
        "sbcs xzr, %[carry], xzr\n\t"
        "csel %[r0], %[s0], %[r0], cs\n\t"
        "csel %[r1], %[s1], %[r1], cs\n\t"
        "csel %[r2], %[lo], %[r2], cs\n\t"
        "csel %[r3], %[hi], %[r3], cs\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [s0] "=&r" (s0), [s1] "=&r" (s1), [lo] "=&r" (lo), [hi] "=&r" (hi),
          [carry] "=&r" (carry)
        : [t4] "r" (t4), [t5] "r" (t5), [t6] "r" (t6), [t7] "r" (t7),
          [p0] "r" (kP256P[0]), [p1] "r" (kP256P[1]), [p3] "r" (kP256P[3])
        : "cc"
    );
    return {r0, r1, r2, r3};
#elif defined(__x86_64__)
    std::uint64_t s0, s1, lo, hi;
    __asm__ (
        "movq %[r0], %[s0]\n\t"
        "movq %[r0], %[s1]\n\t"
        "shlq $32, %[s0]\n\t"
        "shrq $32, %[s1]\n\t"
        "movq %[r0], %[lo]\n\t"
        "movq %[r0], %[hi]\n\t"
        "subq %[s0], %[lo]\n\t"
        "sbbq %[s1], %[hi]\n\t"
        "addq %[s0], %[r1]\n\t"
        "adcq %[s1], %[r2]\n\t"
        "adcq %[lo], %[r3]\n\t"
        "adcq $0, %[hi]\n\t"
        "movq %[hi], %[r0]\n\t"
        "movq %[r1], %[s0]\n\t"
        "movq %[r1], %[s1]\n\t"
        "shlq $32, %[s0]\n\t"
        "shrq $32, %[s1]\n\t"
        "movq %[r1], %[lo]\n\t"
        "movq %[r1], %[hi]\n\t"
        "subq %[s0], %[lo]\n\t"
        "sbbq %[s1], %[hi]\n\t"
        "addq %[s0], %[r2]\n\t"
        "adcq %[s1], %[r3]\n\t"
        "adcq %[lo], %[r0]\n\t"
        "adcq $0, %[hi]\n\t"
        "movq %[hi], %[r1]\n\t"
        "movq %[r2], %[s0]\n\t"
        "movq %[r2], %[s1]\n\t"
        "shlq $32, %[s0]\n\t"
        "shrq $32, %[s1]\n\t"
        "movq %[r2], %[lo]\n\t"
        "movq %[r2], %[hi]\n\t"
        "subq %[s0], %[lo]\n\t"
        "sbbq %[s1], %[hi]\n\t"
        "addq %[s0], %[r3]\n\t"
        "adcq %[s1], %[r0]\n\t"
        "adcq %[lo], %[r1]\n\t"
        "adcq $0, %[hi]\n\t"
        "movq %[hi], %[r2]\n\t"
        "movq %[r3], %[s0]\n\t"
        "movq %[r3], %[s1]\n\t"
        "shlq $32, %[s0]\n\t"
        "shrq $32, %[s1]\n\t"
        "movq %[r3], %[lo]\n\t"
        "movq %[r3], %[hi]\n\t"
        "subq %[s0], %[lo]\n\t"
        "sbbq %[s1], %[hi]\n\t"
        "addq %[s0], %[r0]\n\t"
        "adcq %[s1], %[r1]\n\t"
        "adcq %[lo], %[r2]\n\t"
        "adcq $0, %[hi]\n\t"
        "movq %[hi], %[r3]\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [s0] "=&r" (s0), [s1] "=&r" (s1), [lo] "=&r" (lo), [hi] "=&r" (hi)
        :
        : "cc"
    );
    std::uint64_t carry = 0;
    const std::uint64_t p1 = kP256P[1];
    const std::uint64_t p3 = kP256P[3];
    __asm__ (
        "addq %[t4], %[r0]\n\t"
        "adcq %[t5], %[r1]\n\t"
        "adcq %[t6], %[r2]\n\t"
        "adcq %[t7], %[r3]\n\t"
        "adcq $0, %[carry]\n\t"
        "movq %[r0], %[s0]\n\t"
        "movq %[r1], %[s1]\n\t"
        "movq %[r2], %[lo]\n\t"
        "movq %[r3], %[hi]\n\t"
        "subq $-1, %[s0]\n\t"
        "sbbq %[p1], %[s1]\n\t"
        "sbbq $0, %[lo]\n\t"
        "sbbq %[p3], %[hi]\n\t"
        "sbbq $0, %[carry]\n\t"
        "cmovncq %[s0], %[r0]\n\t"
        "cmovncq %[s1], %[r1]\n\t"
        "cmovncq %[lo], %[r2]\n\t"
        "cmovncq %[hi], %[r3]\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [carry] "+&r" (carry),
          [s0] "=&r" (s0), [s1] "=&r" (s1), [lo] "=&r" (lo), [hi] "=&r" (hi)
        : [t4] "rm" (t4), [t5] "rm" (t5), [t6] "rm" (t6), [t7] "rm" (t7),
          [p1] "rm" (p1), [p3] "rm" (p3)
        : "cc"
    );
    return {r0, r1, r2, r3};
#else
    __extension__ using u128 = unsigned __int128;
    for (int i = 0; i < 4; ++i) {
        const std::uint64_t s0 = r0 << 32;
        const std::uint64_t s1 = r0 >> 32;
        const std::uint64_t bw = (r0 < s0) ? 1ULL : 0ULL;
        const std::uint64_t lo = r0 - s0;
        const std::uint64_t hi = r0 - s1 - bw;
        u128 c = u128(r1) + s0;
        const std::uint64_t n0 = static_cast<std::uint64_t>(c); c >>= 64;
        c += u128(r2) + s1;
        const std::uint64_t n1 = static_cast<std::uint64_t>(c); c >>= 64;
        c += u128(r3) + lo;
        const std::uint64_t n2 = static_cast<std::uint64_t>(c); c >>= 64;
        const std::uint64_t n3 = hi + static_cast<std::uint64_t>(c);
        r0 = n0; r1 = n1; r2 = n2; r3 = n3;
    }
    return u256_add_mod(U256{r0, r1, r2, r3}, U256{t4, t5, t6, t7}, kP256P);
#endif
}

[[nodiscard]] inline U256 p256_mont_mul(const U256& a, const U256& b) noexcept {
#if defined(__aarch64__)
    std::uint64_t t0, t1, t2, t3, t4, t5, t6, t7;
    std::uint64_t lo, hi, c, k;
    __asm__ (
        // Row 0: a[0] * b[0..3] -> t0..t4
        "mul   %[t0], %[a0], %[b0]\n\t"
        "umulh %[c],  %[a0], %[b0]\n\t"
        "mul   %[lo], %[a0], %[b1]\n\t"
        "umulh %[hi], %[a0], %[b1]\n\t"
        "adds  %[t1], %[lo], %[c]\n\t"
        "mul   %[lo], %[a0], %[b2]\n\t"
        "umulh %[c],  %[a0], %[b2]\n\t"
        "adcs  %[t2], %[lo], %[hi]\n\t"
        "mul   %[lo], %[a0], %[b3]\n\t"
        "umulh %[hi], %[a0], %[b3]\n\t"
        "adcs  %[t3], %[lo], %[c]\n\t"
        "adc   %[t4], %[hi], xzr\n\t"
        // Row 1: + a[1] * b[0..3] -> t1..t5
        "mul   %[lo], %[a1], %[b0]\n\t"
        "mul   %[hi], %[a1], %[b1]\n\t"
        "mul   %[c],  %[a1], %[b2]\n\t"
        "mul   %[k],  %[a1], %[b3]\n\t"
        "adds  %[t1], %[t1], %[lo]\n\t"
        "adcs  %[t2], %[t2], %[hi]\n\t"
        "adcs  %[t3], %[t3], %[c]\n\t"
        "adcs  %[t4], %[t4], %[k]\n\t"
        "adc   %[t5], xzr,   xzr\n\t"
        "umulh %[lo], %[a1], %[b0]\n\t"
        "umulh %[hi], %[a1], %[b1]\n\t"
        "umulh %[c],  %[a1], %[b2]\n\t"
        "umulh %[k],  %[a1], %[b3]\n\t"
        "adds  %[t2], %[t2], %[lo]\n\t"
        "adcs  %[t3], %[t3], %[hi]\n\t"
        "adcs  %[t4], %[t4], %[c]\n\t"
        "adc   %[t5], %[t5], %[k]\n\t"
        // Row 2: + a[2] * b[0..3] -> t2..t6
        "mul   %[lo], %[a2], %[b0]\n\t"
        "mul   %[hi], %[a2], %[b1]\n\t"
        "mul   %[c],  %[a2], %[b2]\n\t"
        "mul   %[k],  %[a2], %[b3]\n\t"
        "adds  %[t2], %[t2], %[lo]\n\t"
        "adcs  %[t3], %[t3], %[hi]\n\t"
        "adcs  %[t4], %[t4], %[c]\n\t"
        "adcs  %[t5], %[t5], %[k]\n\t"
        "adc   %[t6], xzr,   xzr\n\t"
        "umulh %[lo], %[a2], %[b0]\n\t"
        "umulh %[hi], %[a2], %[b1]\n\t"
        "umulh %[c],  %[a2], %[b2]\n\t"
        "umulh %[k],  %[a2], %[b3]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "adcs  %[t5], %[t5], %[c]\n\t"
        "adc   %[t6], %[t6], %[k]\n\t"
        // Row 3: + a[3] * b[0..3] -> t3..t7
        "mul   %[lo], %[a3], %[b0]\n\t"
        "mul   %[hi], %[a3], %[b1]\n\t"
        "mul   %[c],  %[a3], %[b2]\n\t"
        "mul   %[k],  %[a3], %[b3]\n\t"
        "adds  %[t3], %[t3], %[lo]\n\t"
        "adcs  %[t4], %[t4], %[hi]\n\t"
        "adcs  %[t5], %[t5], %[c]\n\t"
        "adcs  %[t6], %[t6], %[k]\n\t"
        "adc   %[t7], xzr,   xzr\n\t"
        "umulh %[lo], %[a3], %[b0]\n\t"
        "umulh %[hi], %[a3], %[b1]\n\t"
        "umulh %[c],  %[a3], %[b2]\n\t"
        "umulh %[k],  %[a3], %[b3]\n\t"
        "adds  %[t4], %[t4], %[lo]\n\t"
        "adcs  %[t5], %[t5], %[hi]\n\t"
        "adcs  %[t6], %[t6], %[c]\n\t"
        "adc   %[t7], %[t7], %[k]\n\t"
        : [t0] "=&r" (t0), [t1] "=&r" (t1), [t2] "=&r" (t2), [t3] "=&r" (t3),
          [t4] "=&r" (t4), [t5] "=&r" (t5), [t6] "=&r" (t6), [t7] "=&r" (t7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [c] "=&r" (c), [k] "=&r" (k)
        : [a0] "r" (a[0]), [a1] "r" (a[1]), [a2] "r" (a[2]), [a3] "r" (a[3]),
          [b0] "r" (b[0]), [b1] "r" (b[1]), [b2] "r" (b[2]), [b3] "r" (b[3])
        : "cc"
    );
    return p256_mont_reduce(t0, t1, t2, t3, t4, t5, t6, t7);
#else
    __extension__ using u128 = unsigned __int128;
    std::uint64_t t0, t1, t2, t3, t4, t5, t6, t7;
    u128 c = u128(a[0]) * b[0]; t0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[0]) * b[1];     t1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[0]) * b[2];     t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[0]) * b[3];     t3 = static_cast<std::uint64_t>(c); t4 = static_cast<std::uint64_t>(c >> 64);

    c = u128(a[1]) * b[0] + t1; t1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[1]) * b[1] + t2; t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[1]) * b[2] + t3; t3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[1]) * b[3] + t4; t4 = static_cast<std::uint64_t>(c); t5 = static_cast<std::uint64_t>(c >> 64);

    c = u128(a[2]) * b[0] + t2; t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[2]) * b[1] + t3; t3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[2]) * b[2] + t4; t4 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[2]) * b[3] + t5; t5 = static_cast<std::uint64_t>(c); t6 = static_cast<std::uint64_t>(c >> 64);

    c = u128(a[3]) * b[0] + t3; t3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[3]) * b[1] + t4; t4 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[3]) * b[2] + t5; t5 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[3]) * b[3] + t6; t6 = static_cast<std::uint64_t>(c); t7 = static_cast<std::uint64_t>(c >> 64);

    return p256_mont_reduce(t0, t1, t2, t3, t4, t5, t6, t7);
#endif
}

// Dedicated 10-mul 4-limb squaring + shift-only P-256 Montgomery reduction
[[nodiscard]] inline U256 p256_mont_sqr(const U256& a) noexcept {
#if defined(__aarch64__)
    std::uint64_t r0, r1, r2, r3, r4, r5, r6, r7;
    std::uint64_t lo, hi, c, k;
    __asm__ (
        // 6 off-diagonal products: a0*(a1,a2,a3), a1*(a2,a3), a2*a3
        "mul   %[r1], %[a0], %[a1]\n\t"
        "umulh %[c],  %[a0], %[a1]\n\t"
        "mul   %[lo], %[a0], %[a2]\n\t"
        "umulh %[hi], %[a0], %[a2]\n\t"
        "adds  %[r2], %[lo], %[c]\n\t"
        "mul   %[lo], %[a0], %[a3]\n\t"
        "umulh %[c],  %[a0], %[a3]\n\t"
        "adcs  %[r3], %[lo], %[hi]\n\t"
        "adc   %[r4], %[c],  xzr\n\t"

        "mul   %[lo], %[a1], %[a2]\n\t"
        "mul   %[hi], %[a1], %[a3]\n\t"
        "adds  %[r3], %[r3], %[lo]\n\t"
        "adcs  %[r4], %[r4], %[hi]\n\t"
        "adc   %[r5], xzr,   xzr\n\t"
        "umulh %[lo], %[a1], %[a2]\n\t"
        "umulh %[hi], %[a1], %[a3]\n\t"
        "adds  %[r4], %[r4], %[lo]\n\t"
        "adc   %[r5], %[r5], %[hi]\n\t"

        "mul   %[lo], %[a2], %[a3]\n\t"
        "umulh %[hi], %[a2], %[a3]\n\t"
        "adds  %[r5], %[r5], %[lo]\n\t"
        "adc   %[r6], %[hi], xzr\n\t"

        // Double off-diagonal sum (r1..r6 -> r1..r7) via single carry chain!
        "adds  %[r1], %[r1], %[r1]\n\t"
        "adcs  %[r2], %[r2], %[r2]\n\t"
        "adcs  %[r3], %[r3], %[r3]\n\t"
        "adcs  %[r4], %[r4], %[r4]\n\t"
        "adcs  %[r5], %[r5], %[r5]\n\t"
        "adcs  %[r6], %[r6], %[r6]\n\t"
        "adc   %[r7], xzr,   xzr\n\t"

        // Add 4 diagonal squares a[i]^2
        "mul   %[r0], %[a0], %[a0]\n\t"
        "umulh %[lo], %[a0], %[a0]\n\t"
        "mul   %[hi], %[a1], %[a1]\n\t"
        "umulh %[c],  %[a1], %[a1]\n\t"
        "adds  %[r1], %[r1], %[lo]\n\t"
        "adcs  %[r2], %[r2], %[hi]\n\t"
        "mul   %[lo], %[a2], %[a2]\n\t"
        "umulh %[hi], %[a2], %[a2]\n\t"
        "adcs  %[r3], %[r3], %[c]\n\t"
        "adcs  %[r4], %[r4], %[lo]\n\t"
        "mul   %[c],  %[a3], %[a3]\n\t"
        "umulh %[k],  %[a3], %[a3]\n\t"
        "adcs  %[r5], %[r5], %[hi]\n\t"
        "adcs  %[r6], %[r6], %[c]\n\t"
        "adc   %[r7], %[r7], %[k]\n\t"
        : [r0] "=&r" (r0), [r1] "=&r" (r1), [r2] "=&r" (r2), [r3] "=&r" (r3),
          [r4] "=&r" (r4), [r5] "=&r" (r5), [r6] "=&r" (r6), [r7] "=&r" (r7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [c] "=&r" (c), [k] "=&r" (k)
        : [a0] "r" (a[0]), [a1] "r" (a[1]), [a2] "r" (a[2]), [a3] "r" (a[3])
        : "cc"
    );
    return p256_mont_reduce(r0, r1, r2, r3, r4, r5, r6, r7);
#else
    __extension__ using u128 = unsigned __int128;
    // 6 off-diagonal products
    u128 c = u128(a[0]) * a[1];
    std::uint64_t r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[0]) * a[2];
    std::uint64_t r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[0]) * a[3];
    std::uint64_t r3 = static_cast<std::uint64_t>(c);
    std::uint64_t r4 = static_cast<std::uint64_t>(c >> 64);

    c = u128(a[1]) * a[2] + r3;
    r3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[1]) * a[3] + r4;
    r4 = static_cast<std::uint64_t>(c);
    std::uint64_t r5 = static_cast<std::uint64_t>(c >> 64);

    c = u128(a[2]) * a[3] + r5;
    r5 = static_cast<std::uint64_t>(c);
    std::uint64_t r6 = static_cast<std::uint64_t>(c >> 64);

    // Double off-diagonal sum
    std::uint64_t r7 = r6 >> 63;
    r6 = (r6 << 1) | (r5 >> 63);
    r5 = (r5 << 1) | (r4 >> 63);
    r4 = (r4 << 1) | (r3 >> 63);
    r3 = (r3 << 1) | (r2 >> 63);
    r2 = (r2 << 1) | (r1 >> 63);
    r1 = r1 << 1;

    // Add 4 diagonal squares
    c = u128(a[0]) * a[0];
    const std::uint64_t r0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r1; r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[1]) * a[1] + r2; r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r3; r3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[2]) * a[2] + r4; r4 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r5; r5 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[3]) * a[3] + r6; r6 = static_cast<std::uint64_t>(c); c >>= 64;
    r7 += static_cast<std::uint64_t>(c);

    return p256_mont_reduce(r0, r1, r2, r3, r4, r5, r6, r7);
#endif
}

[[nodiscard]] inline U256 p256_to_mont(const U256& a) noexcept {
    return p256_mont_mul(a, kP256R2Mont);
}

[[nodiscard]] inline U256 p256_from_mont(const U256& a) noexcept {
    return p256_mont_reduce(a[0], a[1], a[2], a[3], 0, 0, 0, 0);
}

[[nodiscard]] inline std::uint64_t hide_ct_mask(std::uint64_t m) noexcept {
    __asm__ volatile("" : "+r" (m));
    return m;
}

// ============================================================================
// Constant-Time Bernstein-Yang SafeGCD (744 steps = 12 x 62-step batches)
// Rigorously proven by BY19 Theorem 11.2 (floor((49*256+57)/17) = 741 <= 744)
// for all 256-bit odd prime moduli (P-256 p, P-256 n, Curve25519 2^255 - 19).
// Initializing e = init_e computes x^-1 * init_e mod M directly (zero extra Mont muls!).
// ============================================================================
using S62 = std::array<std::int64_t, 5>;
constexpr std::uint64_t kMask62 = (1ULL << 62) - 1ULL;

constexpr S62 kS62P256P = {
    0x3fffffffffffffffLL, 0x00000003ffffffffLL, 0x0000000000000000LL, 0x3fffffc000000040LL, 0x00000000000000ffLL};
constexpr std::uint64_t kInv62P256P = 0x3fffffffffffffffULL;

constexpr S62 kS62P256N = {
    0x33b9cac2fc632551LL, 0x339beab69c5e7a13LL, 0x3ffffffffffffffbLL, 0x3fffffc00000003fLL, 0x00000000000000ffLL};
constexpr std::uint64_t kInv62P256N = 0x332e375511ff43b1ULL;

constexpr S62 kS62P25519 = {
    0x3fffffffffffffedLL, 0x3fffffffffffffffLL, 0x3fffffffffffffffLL, 0x3fffffffffffffffLL, 0x000000000000007fLL};
constexpr std::uint64_t kInv62P25519 = 0x39435e50d79435e5ULL;

[[nodiscard]] inline S62 u256_to_s62(const U256& a) noexcept {
    return {
        static_cast<std::int64_t>(a[0] & kMask62),
        static_cast<std::int64_t>(((a[0] >> 62) | (a[1] << 2)) & kMask62),
        static_cast<std::int64_t>(((a[1] >> 60) | (a[2] << 4)) & kMask62),
        static_cast<std::int64_t>(((a[2] >> 58) | (a[3] << 6)) & kMask62),
        static_cast<std::int64_t>(a[3] >> 56),
    };
}

[[nodiscard]] inline U256 s62_to_u256(const S62& v) noexcept {
    const std::uint64_t v0 = static_cast<std::uint64_t>(v[0]);
    const std::uint64_t v1 = static_cast<std::uint64_t>(v[1]);
    const std::uint64_t v2 = static_cast<std::uint64_t>(v[2]);
    const std::uint64_t v3 = static_cast<std::uint64_t>(v[3]);
    const std::uint64_t v4 = static_cast<std::uint64_t>(v[4]);
    return {
        v0 | (v1 << 62),
        (v1 >> 2) | (v2 << 60),
        (v2 >> 4) | (v3 << 58),
        (v3 >> 6) | (v4 << 56),
    };
}

[[nodiscard]] inline std::int64_t safegcd_divsteps62(
    std::int64_t zeta, std::uint64_t f0, std::uint64_t g0, std::int64_t uvqr[4]) noexcept {
#if defined(__aarch64__)
    return fsus_safegcd_divsteps62_arm64(zeta, f0, g0, uvqr);
#else
    std::int64_t u = 1, v = 0, q = 0, r = 1;
    std::uint64_t f = f0, g = g0;
    for (int i = 0; i < 62; ++i) {
        const std::int64_t c1 = zeta >> 63;
        const std::int64_t c2 = -static_cast<std::int64_t>(g & 1ULL);
        const std::int64_t sw = static_cast<std::int64_t>(hide_ct_mask(static_cast<std::uint64_t>(c1 & c2)));
        const std::uint64_t usw = static_cast<std::uint64_t>(sw);
        const std::uint64_t g1 = ((0ULL - f) & usw) | (g & ~usw);
        f = (g & usw) | (f & ~usw);
        const std::int64_t q1 = ((-u) & sw) | (q & ~sw);
        u = (q & sw) | (u & ~sw);
        const std::int64_t r1 = ((-v) & sw) | (r & ~sw);
        v = (r & sw) | (v & ~sw);
        zeta = (zeta ^ sw) - (1 + sw);
        const std::uint64_t uc2 = static_cast<std::uint64_t>(c2);
        g = (g1 + (f & uc2)) >> 1;
        q = q1 + (u & c2);
        r = r1 + (v & c2);
        u <<= 1;
        v <<= 1;
    }
    uvqr[0] = u; uvqr[1] = v; uvqr[2] = q; uvqr[3] = r;
    return zeta;
#endif
}

inline void safegcd_update_fg62(S62& f, S62& g, const std::int64_t t[4]) noexcept {
    __extension__ using i128 = __int128;
    const std::int64_t u = t[0], v = t[1], q = t[2], r = t[3];
    i128 cf = i128(u) * f[0] + i128(v) * g[0];
    i128 cg = i128(q) * f[0] + i128(r) * g[0];
    cf >>= 62;
    cg >>= 62;
    for (std::size_t i = 1; i < 5; ++i) {
        cf += i128(u) * f[i] + i128(v) * g[i];
        cg += i128(q) * f[i] + i128(r) * g[i];
        f[i - 1] = static_cast<std::int64_t>(static_cast<std::uint64_t>(cf) & kMask62);
        g[i - 1] = static_cast<std::int64_t>(static_cast<std::uint64_t>(cg) & kMask62);
        cf >>= 62;
        cg >>= 62;
    }
    f[4] = static_cast<std::int64_t>(cf);
    g[4] = static_cast<std::int64_t>(cg);
}

inline void safegcd_update_de62(S62& d, S62& e, const std::int64_t t[4], const S62& mod, std::uint64_t inv62) noexcept {
    __extension__ using i128 = __int128;
    const std::int64_t u = t[0], v = t[1], q = t[2], r = t[3];
    const std::int64_t sd = d[4] >> 63;
    const std::int64_t se = e[4] >> 63;
    const std::int64_t md_shift = (u & sd) + (v & se);
    const std::int64_t me_shift = (q & sd) + (r & se);

    i128 cd = i128(u) * d[0] + i128(v) * e[0];
    i128 ce = i128(q) * d[0] + i128(r) * e[0];
    const std::uint64_t td = (static_cast<std::uint64_t>(cd) +
                              static_cast<std::uint64_t>(md_shift) * static_cast<std::uint64_t>(mod[0])) & kMask62;
    const std::uint64_t te = (static_cast<std::uint64_t>(ce) +
                              static_cast<std::uint64_t>(me_shift) * static_cast<std::uint64_t>(mod[0])) & kMask62;
    const std::int64_t md = md_shift - static_cast<std::int64_t>((td * inv62) & kMask62);
    const std::int64_t me = me_shift - static_cast<std::int64_t>((te * inv62) & kMask62);

    cd += i128(md) * mod[0];
    ce += i128(me) * mod[0];
    cd >>= 62;
    ce >>= 62;
    for (std::size_t i = 1; i < 5; ++i) {
        cd += i128(u) * d[i] + i128(v) * e[i] + i128(md) * mod[i];
        ce += i128(q) * d[i] + i128(r) * e[i] + i128(me) * mod[i];
        d[i - 1] = static_cast<std::int64_t>(static_cast<std::uint64_t>(cd) & kMask62);
        e[i - 1] = static_cast<std::int64_t>(static_cast<std::uint64_t>(ce) & kMask62);
        cd >>= 62;
        ce >>= 62;
    }
    d[4] = static_cast<std::int64_t>(cd);
    e[4] = static_cast<std::int64_t>(ce);
}

[[nodiscard]] inline U256 safegcd_normalize_d(S62 d, std::int64_t f4, const S62& mod) noexcept {
    // 1. If f < 0, negate d in constant time (now d in (-2*M, 2*M))
    {
        S62 neg_d{};
        std::int64_t c = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            c -= d[i];
            neg_d[i] = static_cast<std::int64_t>(static_cast<std::uint64_t>(c) & kMask62);
            c >>= 62;
        }
        neg_d[4] = c - d[4];
        const std::int64_t fm = static_cast<std::int64_t>(hide_ct_mask(static_cast<std::uint64_t>(f4 >> 63)));
        for (std::size_t i = 0; i < 5; ++i) d[i] = (neg_d[i] & fm) | (d[i] & ~fm);
    }
    // 2. Conditionally add M twice if d < 0 (now d in [0, 2*M))
    for (int pass = 0; pass < 2; ++pass) {
        const std::int64_t dm = static_cast<std::int64_t>(hide_ct_mask(static_cast<std::uint64_t>(d[4] >> 63)));
        std::int64_t c = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            c += d[i] + (mod[i] & dm);
            d[i] = static_cast<std::int64_t>(static_cast<std::uint64_t>(c) & kMask62);
            c >>= 62;
        }
        d[4] += c + (mod[4] & dm);
    }
    // 3. Conditionally subtract M once if d >= M (now d strictly in [0, M - 1])
    {
        S62 sub_d{};
        std::int64_t c = 0;
        for (std::size_t i = 0; i < 4; ++i) {
            c += d[i] - mod[i];
            sub_d[i] = static_cast<std::int64_t>(static_cast<std::uint64_t>(c) & kMask62);
            c >>= 62;
        }
        sub_d[4] = c + d[4] - mod[4];
        const std::int64_t ge_mask = static_cast<std::int64_t>(hide_ct_mask(~static_cast<std::uint64_t>(sub_d[4] >> 63)));
        for (std::size_t i = 0; i < 5; ++i) d[i] = (sub_d[i] & ge_mask) | (d[i] & ~ge_mask);
    }
    return s62_to_u256(d);
}

// Strict constant-time modular inversion: returns x^-1 * init_e mod M (returns 0 if x == 0).
[[nodiscard]] inline U256 u256_inv_mod_safegcd_ct(
    const U256& x, const S62& mod, std::uint64_t inv62, const U256& init_e) noexcept {
    S62 f = mod;
    S62 g = u256_to_s62(x);
    S62 d = {0, 0, 0, 0, 0};
    S62 e = u256_to_s62(init_e);
    std::int64_t zeta = -1;
    std::int64_t uvqr[4];
    for (int iter = 0; iter < 12; ++iter) {
        zeta = safegcd_divsteps62(zeta, static_cast<std::uint64_t>(f[0]), static_cast<std::uint64_t>(g[0]), uvqr);
        safegcd_update_de62(d, e, uvqr, mod, inv62);
        safegcd_update_fg62(f, g, uvqr);
    }
    return safegcd_normalize_d(d, f[4], mod);
}

// Fast variable-time SafeGCD inversion for PUBLIC inputs only (early-exits when g == 0; ~6.5 batches avg!).
[[nodiscard]] inline U256 u256_inv_mod_safegcd_vartime(
    const U256& x, const S62& mod, std::uint64_t inv62, const U256& init_e) noexcept {
    if (u256_is_zero(x)) return {0, 0, 0, 0};
    S62 f = mod;
    S62 g = u256_to_s62(x);
    S62 d = {0, 0, 0, 0, 0};
    S62 e = u256_to_s62(init_e);
    std::int64_t zeta = -1;
    std::int64_t uvqr[4];
    for (int iter = 0; iter < 12; ++iter) {
        zeta = safegcd_divsteps62(zeta, static_cast<std::uint64_t>(f[0]), static_cast<std::uint64_t>(g[0]), uvqr);
        safegcd_update_de62(d, e, uvqr, mod, inv62);
        safegcd_update_fg62(f, g, uvqr);
        if ((g[0] | g[1] | g[2] | g[3] | g[4]) == 0) break;
    }
    return safegcd_normalize_d(d, f[4], mod);
}

[[maybe_unused]] [[nodiscard]] inline U256 p256_mont_sqrn(U256 a, int count) noexcept {
    for (int i = 0; i < count; ++i) a = p256_mont_sqr(a);
    return a;
}

// Constant-time P-256 Montgomery inversion: a_mont -> (a^-1)_mont via 744-step Bernstein-Yang SafeGCD!
[[nodiscard]] inline U256 p256_mont_inv(const U256& a) noexcept {
    return u256_inv_mod_safegcd_ct(a, kS62P256P, kInv62P256P, kP256R2Mont);
}

// P-256 scalar field (mod n) Montgomery arithmetic
[[nodiscard]] inline U256 p256_n_mul(const U256& a, const U256& b) noexcept {
    return u256_mont_mul_mod(a, b, kP256N, kP256N0Inv);
}

[[nodiscard]] inline U256 p256_n_to_mont(const U256& a) noexcept {
    return p256_n_mul(a, kP256NR2Mont);
}

[[nodiscard]] inline U256 p256_n_from_mont(const U256& a) noexcept {
    return p256_n_mul(a, U256{1, 0, 0, 0});
}

[[nodiscard]] inline U256 p256_n_reduce(const U256& a) noexcept {
    // a < 2^256 < 2*n -> at most one subtraction of n!
    return u256_add_mod(a, U256{0, 0, 0, 0}, kP256N);
}

[[maybe_unused]] [[nodiscard]] inline U256 p256_n_sqr(const U256& a) noexcept {
#if defined(__aarch64__)
    // Dedicated 10-mul 4-limb squaring + deferred-carry 4-round Montgomery reduction mod kP256N
    std::uint64_t r0, r1, r2, r3, r4, r5, r6, r7;
    std::uint64_t lo, hi, c, k;
    __asm__ (
        "mul   %[r1], %[a0], %[a1]\n\t"
        "umulh %[c],  %[a0], %[a1]\n\t"
        "mul   %[lo], %[a0], %[a2]\n\t"
        "umulh %[hi], %[a0], %[a2]\n\t"
        "adds  %[r2], %[lo], %[c]\n\t"
        "mul   %[lo], %[a0], %[a3]\n\t"
        "umulh %[c],  %[a0], %[a3]\n\t"
        "adcs  %[r3], %[lo], %[hi]\n\t"
        "adc   %[r4], %[c],  xzr\n\t"

        "mul   %[lo], %[a1], %[a2]\n\t"
        "mul   %[hi], %[a1], %[a3]\n\t"
        "adds  %[r3], %[r3], %[lo]\n\t"
        "adcs  %[r4], %[r4], %[hi]\n\t"
        "adc   %[r5], xzr,   xzr\n\t"
        "umulh %[lo], %[a1], %[a2]\n\t"
        "umulh %[hi], %[a1], %[a3]\n\t"
        "adds  %[r4], %[r4], %[lo]\n\t"
        "adc   %[r5], %[r5], %[hi]\n\t"

        "mul   %[lo], %[a2], %[a3]\n\t"
        "umulh %[hi], %[a2], %[a3]\n\t"
        "adds  %[r5], %[r5], %[lo]\n\t"
        "adc   %[r6], %[hi], xzr\n\t"

        "adds  %[r1], %[r1], %[r1]\n\t"
        "adcs  %[r2], %[r2], %[r2]\n\t"
        "adcs  %[r3], %[r3], %[r3]\n\t"
        "adcs  %[r4], %[r4], %[r4]\n\t"
        "adcs  %[r5], %[r5], %[r5]\n\t"
        "adcs  %[r6], %[r6], %[r6]\n\t"
        "adc   %[r7], xzr,   xzr\n\t"

        "mul   %[r0], %[a0], %[a0]\n\t"
        "umulh %[lo], %[a0], %[a0]\n\t"
        "mul   %[hi], %[a1], %[a1]\n\t"
        "umulh %[c],  %[a1], %[a1]\n\t"
        "adds  %[r1], %[r1], %[lo]\n\t"
        "adcs  %[r2], %[r2], %[hi]\n\t"
        "mul   %[lo], %[a2], %[a2]\n\t"
        "umulh %[hi], %[a2], %[a2]\n\t"
        "adcs  %[r3], %[r3], %[c]\n\t"
        "adcs  %[r4], %[r4], %[lo]\n\t"
        "mul   %[c],  %[a3], %[a3]\n\t"
        "umulh %[k],  %[a3], %[a3]\n\t"
        "adcs  %[r5], %[r5], %[hi]\n\t"
        "adcs  %[r6], %[r6], %[c]\n\t"
        "adc   %[r7], %[r7], %[k]\n\t"
        : [r0] "=&r" (r0), [r1] "=&r" (r1), [r2] "=&r" (r2), [r3] "=&r" (r3),
          [r4] "=&r" (r4), [r5] "=&r" (r5), [r6] "=&r" (r6), [r7] "=&r" (r7),
          [lo] "=&r" (lo), [hi] "=&r" (hi), [c] "=&r" (c), [k] "=&r" (k)
        : [a0] "r" (a[0]), [a1] "r" (a[1]), [a2] "r" (a[2]), [a3] "r" (a[3])
        : "cc"
    );
    // Deferred-carry 4-round Montgomery reduction on (r0..r3) -> add (r4..r7) -> branchless cond-sub kP256N
    std::uint64_t q, carry;
    __asm__ (
        // Round 0: (r0, r1, r2, r3) -> (r1, r2, r3, r0)
        "mul   %[q],  %[r0], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[r0], %[lo]\n\t"
        "adcs  %[r1], %[r1], %[hi]\n\t"
        "adcs  %[r2], %[r2], %[c]\n\t"
        "adcs  %[r3], %[r3], %[k]\n\t"
        "adc   %[r0], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[r1], %[r1], %[lo]\n\t"
        "adcs  %[r2], %[r2], %[hi]\n\t"
        "adcs  %[r3], %[r3], %[c]\n\t"
        "adc   %[r0], %[r0], %[k]\n\t"
        // Round 1: (r1, r2, r3, r0) -> (r2, r3, r0, r1)
        "mul   %[q],  %[r1], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[r1], %[lo]\n\t"
        "adcs  %[r2], %[r2], %[hi]\n\t"
        "adcs  %[r3], %[r3], %[c]\n\t"
        "adcs  %[r0], %[r0], %[k]\n\t"
        "adc   %[r1], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[r2], %[r2], %[lo]\n\t"
        "adcs  %[r3], %[r3], %[hi]\n\t"
        "adcs  %[r0], %[r0], %[c]\n\t"
        "adc   %[r1], %[r1], %[k]\n\t"
        // Round 2: (r2, r3, r0, r1) -> (r3, r0, r1, r2)
        "mul   %[q],  %[r2], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[r2], %[lo]\n\t"
        "adcs  %[r3], %[r3], %[hi]\n\t"
        "adcs  %[r0], %[r0], %[c]\n\t"
        "adcs  %[r1], %[r1], %[k]\n\t"
        "adc   %[r2], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[r3], %[r3], %[lo]\n\t"
        "adcs  %[r0], %[r0], %[hi]\n\t"
        "adcs  %[r1], %[r1], %[c]\n\t"
        "adc   %[r2], %[r2], %[k]\n\t"
        // Round 3: (r3, r0, r1, r2) -> (r0, r1, r2, r3)
        "mul   %[q],  %[r3], %[inv]\n\t"
        "mul   %[lo], %[q],  %[m0]\n\t"
        "mul   %[hi], %[q],  %[m1]\n\t"
        "mul   %[c],  %[q],  %[m2]\n\t"
        "mul   %[k],  %[q],  %[m3]\n\t"
        "adds  xzr,   %[r3], %[lo]\n\t"
        "adcs  %[r0], %[r0], %[hi]\n\t"
        "adcs  %[r1], %[r1], %[c]\n\t"
        "adcs  %[r2], %[r2], %[k]\n\t"
        "adc   %[r3], xzr,   xzr\n\t"
        "umulh %[lo], %[q],  %[m0]\n\t"
        "umulh %[hi], %[q],  %[m1]\n\t"
        "umulh %[c],  %[q],  %[m2]\n\t"
        "umulh %[k],  %[q],  %[m3]\n\t"
        "adds  %[r0], %[r0], %[lo]\n\t"
        "adcs  %[r1], %[r1], %[hi]\n\t"
        "adcs  %[r2], %[r2], %[c]\n\t"
        "adc   %[r3], %[r3], %[k]\n\t"
        // Add upper 256 bits (r4..r7) + conditional sub kP256N
        "adds  %[r0], %[r0], %[r4]\n\t"
        "adcs  %[r1], %[r1], %[r5]\n\t"
        "adcs  %[r2], %[r2], %[r6]\n\t"
        "adcs  %[r3], %[r3], %[r7]\n\t"
        "adc   %[carry], xzr, xzr\n\t"
        "subs  %[lo], %[r0], %[m0]\n\t"
        "sbcs  %[hi], %[r1], %[m1]\n\t"
        "sbcs  %[c],  %[r2], %[m2]\n\t"
        "sbcs  %[k],  %[r3], %[m3]\n\t"
        "sbcs  xzr,   %[carry], xzr\n\t"
        "csel  %[r0], %[lo], %[r0], cs\n\t"
        "csel  %[r1], %[hi], %[r1], cs\n\t"
        "csel  %[r2], %[c],  %[r2], cs\n\t"
        "csel  %[r3], %[k],  %[r3], cs\n\t"
        : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3),
          [q] "=&r" (q), [lo] "=&r" (lo), [hi] "=&r" (hi), [c] "=&r" (c), [k] "=&r" (k),
          [carry] "=&r" (carry)
        : [r4] "r" (r4), [r5] "r" (r5), [r6] "r" (r6), [r7] "r" (r7),
          [m0] "r" (kP256N[0]), [m1] "r" (kP256N[1]), [m2] "r" (kP256N[2]), [m3] "r" (kP256N[3]),
          [inv] "r" (kP256N0Inv)
        : "cc"
    );
    return {r0, r1, r2, r3};
#else
    // Dedicated 10-mul 4-limb squaring + 4-round Montgomery reduction mod kP256N
    __extension__ using u128 = unsigned __int128;
    std::uint64_t w[9] = {};
    u128 c = u128(a[0]) * a[1];
    w[1] = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[0]) * a[2]; w[2] = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[0]) * a[3]; w[3] = static_cast<std::uint64_t>(c); w[4] = static_cast<std::uint64_t>(c >> 64);

    c = u128(a[1]) * a[2] + w[3]; w[3] = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[1]) * a[3] + w[4]; w[4] = static_cast<std::uint64_t>(c); w[5] = static_cast<std::uint64_t>(c >> 64);

    c = u128(a[2]) * a[3] + w[5]; w[5] = static_cast<std::uint64_t>(c); w[6] = static_cast<std::uint64_t>(c >> 64);

    w[7] = w[6] >> 63;
    w[6] = (w[6] << 1) | (w[5] >> 63);
    w[5] = (w[5] << 1) | (w[4] >> 63);
    w[4] = (w[4] << 1) | (w[3] >> 63);
    w[3] = (w[3] << 1) | (w[2] >> 63);
    w[2] = (w[2] << 1) | (w[1] >> 63);
    w[1] <<= 1;

    c = u128(a[0]) * a[0]; w[0] = static_cast<std::uint64_t>(c); c >>= 64;
    c += w[1]; w[1] = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[1]) * a[1] + w[2]; w[2] = static_cast<std::uint64_t>(c); c >>= 64;
    c += w[3]; w[3] = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[2]) * a[2] + w[4]; w[4] = static_cast<std::uint64_t>(c); c >>= 64;
    c += w[5]; w[5] = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128(a[3]) * a[3] + w[6]; w[6] = static_cast<std::uint64_t>(c); c >>= 64;
    c += w[7]; w[7] = static_cast<std::uint64_t>(c);

    for (std::size_t i = 0; i < 4; ++i) {
        const std::uint64_t m = w[i] * kP256N0Inv;
        u128 k = u128(m) * kP256N[0] + w[i];
        k >>= 64;
        k += u128(m) * kP256N[1] + w[i + 1]; w[i + 1] = static_cast<std::uint64_t>(k); k >>= 64;
        k += u128(m) * kP256N[2] + w[i + 2]; w[i + 2] = static_cast<std::uint64_t>(k); k >>= 64;
        k += u128(m) * kP256N[3] + w[i + 3]; w[i + 3] = static_cast<std::uint64_t>(k); k >>= 64;
        for (std::size_t j = i + 4; j < 9 && k; ++j) {
            k += w[j];
            w[j] = static_cast<std::uint64_t>(k);
            k >>= 64;
        }
    }
    u128 d = u128(w[4]) - kP256N[0]; const std::uint64_t d0 = static_cast<std::uint64_t>(d); std::uint64_t bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(w[5]) - kP256N[1] - bw; const std::uint64_t d1 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(w[6]) - kP256N[2] - bw; const std::uint64_t d2 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128(w[7]) - kP256N[3] - bw; const std::uint64_t d3 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    const std::uint64_t use_d = 0ULL - ((w[8] | (bw ^ 1ULL)) & 1ULL);
    return {
        (w[4] & ~use_d) | (d0 & use_d),
        (w[5] & ~use_d) | (d1 & use_d),
        (w[6] & ~use_d) | (d2 & use_d),
        (w[7] & ~use_d) | (d3 & use_d),
    };
#endif
}

[[maybe_unused]] [[nodiscard]] inline U256 p256_n_sqrn(U256 a, int count) noexcept {
    for (int i = 0; i < count; ++i) a = p256_n_sqr(a);
    return a;
}

// Fast variable-time Binary Extended GCD inversion a^-1 mod M for PUBLIC inputs.
[[maybe_unused]] [[nodiscard]] inline U256 u256_inv_mod_vartime(const U256& a, const U256& mod) noexcept {
    if (u256_is_zero(a) || u256_cmp(a, mod) >= 0 || (mod[0] & 1ULL) == 0ULL) return {0, 0, 0, 0};
    U256 u = a;
    U256 v = mod;
    U256 x1 = {1, 0, 0, 0};
    U256 x2 = {0, 0, 0, 0};

    auto shr1 = [](U256& x) noexcept {
        x[0] = (x[0] >> 1) | (x[1] << 63);
        x[1] = (x[1] >> 1) | (x[2] << 63);
        x[2] = (x[2] >> 1) | (x[3] << 63);
        x[3] >>= 1;
    };
    auto halve_mod = [&](U256& x) noexcept {
        if ((x[0] & 1ULL) == 0ULL) {
            shr1(x);
        } else {
            // (x + mod) >> 1 (with 257-bit carry!)
#if defined(__aarch64__)
            std::uint64_t r0 = x[0], r1 = x[1], r2 = x[2], r3 = x[3], c;
            __asm__ (
                "adds %[r0], %[r0], %[m0]\n\t"
                "adcs %[r1], %[r1], %[m1]\n\t"
                "adcs %[r2], %[r2], %[m2]\n\t"
                "adcs %[r3], %[r3], %[m3]\n\t"
                "adc  %[c],  xzr,   xzr\n\t"
                "extr %[r0], %[r1], %[r0], #1\n\t"
                "extr %[r1], %[r2], %[r1], #1\n\t"
                "extr %[r2], %[r3], %[r2], #1\n\t"
                "extr %[r3], %[c],  %[r3], #1\n\t"
                : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3), [c] "=&r" (c)
                : [m0] "r" (mod[0]), [m1] "r" (mod[1]), [m2] "r" (mod[2]), [m3] "r" (mod[3])
                : "cc"
            );
            x = {r0, r1, r2, r3};
#else
            __extension__ using u128 = unsigned __int128;
            u128 s = u128(x[0]) + mod[0]; const std::uint64_t r0 = static_cast<std::uint64_t>(s); s >>= 64;
            s += u128(x[1]) + mod[1]; const std::uint64_t r1 = static_cast<std::uint64_t>(s); s >>= 64;
            s += u128(x[2]) + mod[2]; const std::uint64_t r2 = static_cast<std::uint64_t>(s); s >>= 64;
            s += u128(x[3]) + mod[3]; const std::uint64_t r3 = static_cast<std::uint64_t>(s);
            const std::uint64_t c = static_cast<std::uint64_t>(s >> 64);
            x[0] = (r0 >> 1) | (r1 << 63);
            x[1] = (r1 >> 1) | (r2 << 63);
            x[2] = (r2 >> 1) | (r3 << 63);
            x[3] = (r3 >> 1) | (c << 63);
#endif
        }
    };
    auto sub_raw = [](U256& dst, const U256& rhs) noexcept {
#if defined(__aarch64__)
        std::uint64_t r0 = dst[0], r1 = dst[1], r2 = dst[2], r3 = dst[3];
        __asm__ (
            "subs %[r0], %[r0], %[b0]\n\t"
            "sbcs %[r1], %[r1], %[b1]\n\t"
            "sbcs %[r2], %[r2], %[b2]\n\t"
            "sbc  %[r3], %[r3], %[b3]\n\t"
            : [r0] "+&r" (r0), [r1] "+&r" (r1), [r2] "+&r" (r2), [r3] "+&r" (r3)
            : [b0] "r" (rhs[0]), [b1] "r" (rhs[1]), [b2] "r" (rhs[2]), [b3] "r" (rhs[3])
            : "cc"
        );
        dst = {r0, r1, r2, r3};
#else
        __extension__ using u128 = unsigned __int128;
        u128 d = u128(dst[0]) - rhs[0]; dst[0] = static_cast<std::uint64_t>(d); std::uint64_t bw = static_cast<std::uint64_t>(d >> 127);
        d = u128(dst[1]) - rhs[1] - bw; dst[1] = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
        d = u128(dst[2]) - rhs[2] - bw; dst[2] = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
        dst[3] = dst[3] - rhs[3] - bw;
#endif
    };
    auto is_one = [](const U256& x) noexcept -> bool {
        return x[0] == 1ULL && (x[1] | x[2] | x[3]) == 0ULL;
    };

    while (!is_one(u) && !is_one(v)) {
        while ((u[0] & 1ULL) == 0ULL) {
            shr1(u);
            halve_mod(x1);
        }
        while ((v[0] & 1ULL) == 0ULL) {
            shr1(v);
            halve_mod(x2);
        }
        if (u256_cmp(u, v) >= 0) {
            sub_raw(u, v);
            if (u256_is_zero(u)) [[unlikely]] return {0, 0, 0, 0};
            x1 = u256_sub_mod(x1, x2, mod);
        } else {
            sub_raw(v, u);
            if (u256_is_zero(v)) [[unlikely]] return {0, 0, 0, 0};
            x2 = u256_sub_mod(x2, x1, mod);
        }
    }
    return is_one(u) ? x1 : x2;
}

// Constant-time inversion mod n via 744-step Bernstein-Yang SafeGCD!
[[maybe_unused]] [[nodiscard]] inline U256 p256_n_mont_inv(const U256& a_mont) noexcept {
    return u256_inv_mod_safegcd_ct(a_mont, kS62P256N, kInv62P256N, kP256NR2Mont);
}

// ============================================================================
// NIST P-256 Curve Points: RCB Complete Projective (Constant-Time) & Jacobian (Verify)
// ============================================================================
struct P256Affine {
    U256 x, y; // Montgomery form
};
static_assert(sizeof(P256Affine) == 64 && __builtin_offsetof(P256Affine, y) == 32);

struct P256Proj {
    U256 X, Y, Z; // Projective (X/Z, Y/Z) in Montgomery form; O = (0, 1*R, 0)
    static constexpr P256Proj infinity() noexcept {
        return P256Proj{U256{0, 0, 0, 0}, kP256OneMont, U256{0, 0, 0, 0}};
    }
};

struct P256Jac {
    U256 X, Y, Z; // Jacobian (X/Z^2, Y/Z^3) in Montgomery form; O has Z == 0
    static constexpr P256Jac infinity() noexcept {
        return P256Jac{U256{0, 0, 0, 0}, kP256OneMont, U256{0, 0, 0, 0}};
    }
};
static_assert(sizeof(P256Jac) == 96 && __builtin_offsetof(P256Jac, Y) == 32 && __builtin_offsetof(P256Jac, Z) == 64);

// Renes-Costello-Batina (2015) Alg 4: 100% complete projective addition for a = -3 (12M, branchless)
[[nodiscard]] inline P256Proj p256_rcb_add(const P256Proj& P, const P256Proj& Q) noexcept {
    U256 t0 = p256_mont_mul(P.X, Q.X);
    U256 t1 = p256_mont_mul(P.Y, Q.Y);
    U256 t2 = p256_mont_mul(P.Z, Q.Z);
    U256 t3 = p256_add(P.X, P.Y);
    U256 t4 = p256_add(Q.X, Q.Y);
    t3 = p256_mont_mul(t3, t4);
    t4 = p256_add(t0, t1);
    t3 = p256_sub(t3, t4);
    t4 = p256_add(P.Y, P.Z);
    U256 X3 = p256_add(Q.Y, Q.Z);
    t4 = p256_mont_mul(t4, X3);
    X3 = p256_add(t1, t2);
    t4 = p256_sub(t4, X3);
    X3 = p256_add(P.X, P.Z);
    U256 Y3 = p256_add(Q.X, Q.Z);
    X3 = p256_mont_mul(X3, Y3);
    Y3 = p256_add(t0, t2);
    Y3 = p256_sub(X3, Y3);
    U256 Z3 = p256_mont_mul(kP256BMont, t2);
    X3 = p256_sub(Y3, Z3);
    Z3 = p256_dbl(X3);
    X3 = p256_add(X3, Z3);
    Z3 = p256_sub(t1, X3);
    X3 = p256_add(t1, X3);
    Y3 = p256_mont_mul(kP256BMont, Y3);
    t1 = p256_dbl(t2);
    t2 = p256_add(t1, t2);
    Y3 = p256_sub(Y3, t2);
    Y3 = p256_sub(Y3, t0);
    t1 = p256_dbl(Y3);
    Y3 = p256_add(t1, Y3);
    t1 = p256_dbl(t0);
    t0 = p256_add(t1, t0);
    t0 = p256_sub(t0, t2);
    t1 = p256_mont_mul(t4, Y3);
    t2 = p256_mont_mul(t0, Y3);
    Y3 = p256_mont_mul(X3, Z3);
    Y3 = p256_add(Y3, t2);
    X3 = p256_mont_mul(t3, X3);
    X3 = p256_sub(X3, t1);
    Z3 = p256_mont_mul(t4, Z3);
    t1 = p256_mont_mul(t3, t0);
    Z3 = p256_add(Z3, t1);
    return {X3, Y3, Z3};
}

// Renes-Costello-Batina (2015) Alg 5: 100% complete mixed addition for a = -3 (11M, branchless, requires Q != O)
[[maybe_unused]] [[nodiscard]] inline P256Proj p256_rcb_madd(const P256Proj& P, const P256Affine& Q) noexcept {
    U256 t0 = p256_mont_mul(P.X, Q.x);
    U256 t1 = p256_mont_mul(P.Y, Q.y);
    U256 t3 = p256_add(Q.x, Q.y);
    U256 t4 = p256_add(P.X, P.Y);
    t3 = p256_mont_mul(t3, t4);
    t4 = p256_add(t0, t1);
    t3 = p256_sub(t3, t4);
    t4 = p256_mont_mul(Q.y, P.Z);
    t4 = p256_add(t4, P.Y);
    U256 Y3 = p256_mont_mul(Q.x, P.Z);
    Y3 = p256_add(Y3, P.X);
    U256 Z3 = p256_mont_mul(kP256BMont, P.Z);
    U256 X3 = p256_sub(Y3, Z3);
    Z3 = p256_dbl(X3);
    X3 = p256_add(X3, Z3);
    Z3 = p256_sub(t1, X3);
    X3 = p256_add(t1, X3);
    Y3 = p256_mont_mul(kP256BMont, Y3);
    t1 = p256_dbl(P.Z);
    U256 t2 = p256_add(t1, P.Z);
    Y3 = p256_sub(Y3, t2);
    Y3 = p256_sub(Y3, t0);
    t1 = p256_dbl(Y3);
    Y3 = p256_add(t1, Y3);
    t1 = p256_dbl(t0);
    t0 = p256_add(t1, t0);
    t0 = p256_sub(t0, t2);
    t1 = p256_mont_mul(t4, Y3);
    t2 = p256_mont_mul(t0, Y3);
    Y3 = p256_mont_mul(X3, Z3);
    Y3 = p256_add(Y3, t2);
    X3 = p256_mont_mul(t3, X3);
    X3 = p256_sub(X3, t1);
    Z3 = p256_mont_mul(t4, Z3);
    t1 = p256_mont_mul(t3, t0);
    Z3 = p256_add(Z3, t1);
    return {X3, Y3, Z3};
}

// Renes-Costello-Batina (2015) Alg 6: 100% complete projective doubling for a = -3 (8M + 3S, branchless)
[[nodiscard]] inline P256Proj p256_rcb_dbl(const P256Proj& P) noexcept {
    U256 t0 = p256_mont_sqr(P.X);
    U256 t1 = p256_mont_sqr(P.Y);
    U256 t2 = p256_mont_sqr(P.Z);
    U256 t3 = p256_mont_mul(P.X, P.Y);
    t3 = p256_dbl(t3);
    U256 Z3 = p256_mont_mul(P.X, P.Z);
    Z3 = p256_dbl(Z3);
    U256 Y3 = p256_mont_mul(kP256BMont, t2);
    Y3 = p256_sub(Y3, Z3);
    U256 X3 = p256_dbl(Y3);
    Y3 = p256_add(X3, Y3);
    X3 = p256_sub(t1, Y3);
    Y3 = p256_add(t1, Y3);
    Y3 = p256_mont_mul(X3, Y3);
    X3 = p256_mont_mul(X3, t3);
    t3 = p256_dbl(t2);
    t2 = p256_add(t2, t3);
    Z3 = p256_mont_mul(kP256BMont, Z3);
    Z3 = p256_sub(Z3, t2);
    Z3 = p256_sub(Z3, t0);
    t3 = p256_dbl(Z3);
    Z3 = p256_add(Z3, t3);
    t3 = p256_dbl(t0);
    t0 = p256_add(t3, t0);
    t0 = p256_sub(t0, t2);
    t0 = p256_mont_mul(t0, Z3);
    Y3 = p256_add(Y3, t0);
    t0 = p256_mont_mul(P.Y, P.Z);
    t0 = p256_dbl(t0);
    Z3 = p256_mont_mul(t0, Z3);
    X3 = p256_sub(X3, Z3);
    Z3 = p256_mont_mul(t0, t1);
    Z3 = p256_dbl(Z3);
    Z3 = p256_dbl(Z3);
    return {X3, Y3, Z3};
}

// Fast Half-Z Jacobian doubling (4M + 4S for a = -3, ~50% fewer modular add/sub/dbl ops)
[[nodiscard]] inline P256Jac p256_jac_dbl(const P256Jac& P) noexcept {
    if (u256_is_zero(P.Z) || u256_is_zero(P.Y)) return P256Jac::infinity();
    const U256 delta = p256_mont_sqr(P.Z);
    const U256 gamma = p256_mont_sqr(P.Y);
    const U256 s = p256_mont_mul(P.X, gamma);
    const U256 t = p256_mont_mul(p256_sub(P.X, delta), p256_add(P.X, delta));
    const U256 m = p256_add(t, p256_halve(t)); // (3/2) * (X - Z^2) * (X + Z^2)
    const U256 X3 = p256_sub(p256_mont_sqr(m), p256_dbl(s));
    const U256 Z3 = p256_mont_mul(P.Y, P.Z);
    const U256 Y3 = p256_sub(p256_mont_mul(m, p256_sub(s, X3)), p256_mont_sqr(gamma));
    return {X3, Y3, Z3};
}

// Fast 8M + 3S Jacobian mixed addition (madd-2004-hmv; eliminates 4 DBLs & (Z+h)^2)
[[maybe_unused]] [[nodiscard]] inline P256Jac p256_jac_madd(const P256Jac& P, const P256Affine& Q) noexcept {
    if (u256_is_zero(P.Z)) return {Q.x, Q.y, kP256OneMont};
    const U256 z1z1 = p256_mont_sqr(P.Z);
    const U256 u2 = p256_mont_mul(Q.x, z1z1);
    const U256 s2 = p256_mont_mul(Q.y, p256_mont_mul(P.Z, z1z1));
    const U256 h = p256_sub(u2, P.X);
    const U256 r = p256_sub(s2, P.Y);
    if (u256_is_zero(h)) {
        if (u256_is_zero(r)) return p256_jac_dbl(P);
        return P256Jac::infinity();
    }
    const U256 hh = p256_mont_sqr(h);
    const U256 hhh = p256_mont_mul(h, hh);
    const U256 v = p256_mont_mul(P.X, hh);
    const U256 X3 = p256_sub(p256_sub(p256_mont_sqr(r), hhh), p256_dbl(v));
    const U256 Y3 = p256_sub(p256_mont_mul(r, p256_sub(v, X3)), p256_mont_mul(P.Y, hhh));
    const U256 Z3 = p256_mont_mul(P.Z, h);
    return {X3, Y3, Z3};
}

// L1D-resident precomputed fixed-base G table: 42 x 32 + 16 affine points (6-bit Booth, 0 top_carry!) + w=8 wNAF for verify
struct P256BaseTable {
    std::array<std::array<P256Affine, 32>, 42> win{}; // win[w][j-1] = j * 64^w * G (affine Montgomery)
    std::array<P256Affine, 16> win_top{};             // win_top[j-1] = j * 2^252 * G (j in [1..16])
    std::array<P256Affine, 64> wnaf_g{};              // [1, 3, ..., 127] * G (affine Montgomery, w=8 wNAF)

    static const P256BaseTable& instance() noexcept {
        static const P256BaseTable tbl = [] {
            P256BaseTable out{};
            constexpr std::size_t kTotal = 42 * 32 + 16 + 64;
            std::vector<P256Proj> pts(kTotal);
            P256Proj base{kP256GxMont, kP256GyMont, kP256OneMont};
            std::size_t idx = 0;
            for (std::size_t w = 0; w < 42; ++w) {
                P256Proj acc = base;
                for (std::size_t j = 0; j < 32; ++j) {
                    pts[idx++] = acc;
                    if (j + 1 < 32) acc = p256_rcb_add(acc, base);
                }
                for (int d = 0; d < 6; ++d) base = p256_rcb_dbl(base);
            }
            // Top window w = 42 (bits 252..255 + carry in [0..16])
            {
                P256Proj acc = base;
                for (std::size_t j = 0; j < 16; ++j) {
                    pts[idx++] = acc;
                    if (j + 1 < 16) acc = p256_rcb_add(acc, base);
                }
            }
            // [1, 3, ..., 127] * G (w = 8 wNAF)
            P256Proj g1{kP256GxMont, kP256GyMont, kP256OneMont};
            P256Proj g2 = p256_rcb_dbl(g1);
            P256Proj gcur = g1;
            for (std::size_t j = 0; j < 64; ++j) {
                pts[idx++] = gcur;
                if (j + 1 < 64) gcur = p256_rcb_add(gcur, g2);
            }
            // Montgomery batch inversion on pts[0..kTotal-1].Z
            std::vector<U256> prefix(kTotal);
            prefix[0] = pts[0].Z;
            for (std::size_t i = 1; i < kTotal; ++i) {
                prefix[i] = p256_mont_mul(prefix[i - 1], pts[i].Z);
            }
            U256 inv_all = p256_mont_inv(prefix[kTotal - 1]);
            std::vector<P256Affine> aff(kTotal);
            for (std::size_t i = kTotal; i-- > 0;) {
                const U256 z_inv = (i == 0) ? inv_all : p256_mont_mul(inv_all, prefix[i - 1]);
                inv_all = p256_mont_mul(inv_all, pts[i].Z);
                aff[i] = {p256_mont_mul(pts[i].X, z_inv), p256_mont_mul(pts[i].Y, z_inv)};
            }
            idx = 0;
            for (std::size_t w = 0; w < 42; ++w) {
                for (std::size_t j = 0; j < 32; ++j) out.win[w][j] = aff[idx++];
            }
            for (std::size_t j = 0; j < 16; ++j) out.win_top[j] = aff[idx++];
            for (std::size_t j = 0; j < 64; ++j) out.wnaf_g[j] = aff[idx++];
            return out;
        }();
        return tbl;
    }
};

template <std::size_t N>
[[nodiscard]] inline P256Affine p256_select_affine_ct(const std::array<P256Affine, N>& row, std::uint32_t abs_d) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    uint64x2_t sx0 = vld1q_u64(&row[0].x[0]);
    uint64x2_t sx1 = vld1q_u64(&row[0].x[2]);
    uint64x2_t sy0 = vld1q_u64(&row[0].y[0]);
    uint64x2_t sy1 = vld1q_u64(&row[0].y[2]);
    for (std::size_t j = 1; j < N; ++j) {
        const uint64x2_t m = vdupq_n_u64(hide_ct_mask(0ULL - static_cast<std::uint64_t>(abs_d == static_cast<std::uint32_t>(j + 1))));
        sx0 = vbslq_u64(m, vld1q_u64(&row[j].x[0]), sx0);
        sx1 = vbslq_u64(m, vld1q_u64(&row[j].x[2]), sx1);
        sy0 = vbslq_u64(m, vld1q_u64(&row[j].y[0]), sy0);
        sy1 = vbslq_u64(m, vld1q_u64(&row[j].y[2]), sy1);
    }
    P256Affine sel{};
    vst1q_u64(&sel.x[0], sx0);
    vst1q_u64(&sel.x[2], sx1);
    vst1q_u64(&sel.y[0], sy0);
    vst1q_u64(&sel.y[2], sy1);
    return sel;
#elif defined(__x86_64__) || defined(_M_X64)
    __m128i sx0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[0].x[0]));
    __m128i sx1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[0].x[2]));
    __m128i sy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[0].y[0]));
    __m128i sy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[0].y[2]));
    for (std::size_t j = 1; j < N; ++j) {
        const std::int64_t ms = static_cast<std::int64_t>(hide_ct_mask(0ULL - static_cast<std::uint64_t>(abs_d == static_cast<std::uint32_t>(j + 1))));
        const __m128i m = _mm_set1_epi64x(ms);
        sx0 = _mm_or_si128(_mm_and_si128(m, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[j].x[0]))), _mm_andnot_si128(m, sx0));
        sx1 = _mm_or_si128(_mm_and_si128(m, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[j].x[2]))), _mm_andnot_si128(m, sx1));
        sy0 = _mm_or_si128(_mm_and_si128(m, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[j].y[0]))), _mm_andnot_si128(m, sy0));
        sy1 = _mm_or_si128(_mm_and_si128(m, _mm_loadu_si128(reinterpret_cast<const __m128i*>(&row[j].y[2]))), _mm_andnot_si128(m, sy1));
    }
    P256Affine sel{};
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&sel.x[0]), sx0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&sel.x[2]), sx1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&sel.y[0]), sy0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(&sel.y[2]), sy1);
    return sel;
#else
    P256Affine sel = row[0];
    for (std::size_t j = 1; j < N; ++j) {
        const std::uint64_t eq = (abs_d == static_cast<std::uint32_t>(j + 1)) ? 1ULL : 0ULL;
        u256_cmov(sel.x, row[j].x, eq);
        u256_cmov(sel.y, row[j].y, eq);
    }
    return sel;
#endif
}

// Branchless constant-time Jacobian doubling for a = -3 (3M + 5S; Z3 = 2*Y*Z == 0 automatically if Z==0 or Y==0!)
[[nodiscard]] inline P256Jac p256_jac_dbl_ct(const P256Jac& P) noexcept {
    const U256 delta = p256_mont_sqr(P.Z);
    const U256 gamma = p256_mont_sqr(P.Y);
    const U256 beta = p256_mont_mul(P.X, gamma);
    U256 alpha = p256_mont_mul(p256_sub(P.X, delta), p256_add(P.X, delta));
    alpha = p256_add(p256_dbl(alpha), alpha);
    const U256 beta4 = p256_dbl(p256_dbl(beta));
    const U256 beta8 = p256_dbl(beta4);
    const U256 X3 = p256_sub(p256_mont_sqr(alpha), beta8);
    const U256 Z3 = p256_sub(p256_sub(p256_mont_sqr(p256_add(P.Y, P.Z)), gamma), delta);
    const U256 g2 = p256_mont_sqr(gamma);
    const U256 g2_8 = p256_dbl(p256_dbl(p256_dbl(g2)));
    const U256 Y3 = p256_sub(p256_mont_mul(alpha, p256_sub(beta4, X3)), g2_8);
    return {X3, Y3, Z3};
}

// Branchless constant-time Jacobian mixed addition (7M + 4S vs 11M RCB; when Complete=true also handles P == +/-Q).
template <bool Complete>
[[nodiscard]] inline P256Jac p256_jac_madd_ct(const P256Jac& P, const P256Affine& Q) noexcept {
    const U256 z1z1 = p256_mont_sqr(P.Z);
    const U256 u2 = p256_mont_mul(Q.x, z1z1);
    const U256 s2 = p256_mont_mul(Q.y, p256_mont_mul(P.Z, z1z1));
    const U256 h = p256_sub(u2, P.X);
    const U256 diff_y = p256_sub(s2, P.Y);
    const U256 r = p256_dbl(diff_y);
    const U256 hh = p256_mont_sqr(h);
    const U256 i = p256_dbl(p256_dbl(hh));
    const U256 j = p256_mont_mul(h, i);
    const U256 v = p256_mont_mul(P.X, i);
    U256 X3 = p256_sub(p256_sub(p256_mont_sqr(r), j), p256_dbl(v));
    U256 Y3 = p256_sub(p256_mont_mul(r, p256_sub(v, X3)), p256_dbl(p256_mont_mul(P.Y, j)));
    U256 Z3 = p256_sub(p256_sub(p256_mont_sqr(p256_add(P.Z, h)), z1z1), hh);

    const std::uint64_t p_inf = u256_is_zero(P.Z) ? 1ULL : 0ULL;
    u256_cmov(X3, Q.x, p_inf);
    u256_cmov(Y3, Q.y, p_inf);
    u256_cmov(Z3, kP256OneMont, p_inf);

    if constexpr (Complete) {
        const P256Jac dbl = p256_jac_dbl_ct(P);
        const std::uint64_t h_zero = u256_is_zero(h) ? 1ULL : 0ULL;
        const std::uint64_t dy_zero = u256_is_zero(diff_y) ? 1ULL : 0ULL;
        const std::uint64_t is_dbl = (1ULL - p_inf) & h_zero & dy_zero;
        const std::uint64_t is_neg = (1ULL - p_inf) & h_zero & (1ULL - dy_zero);
        u256_cmov(X3, dbl.X, is_dbl);
        u256_cmov(Y3, dbl.Y, is_dbl);
        u256_cmov(Z3, dbl.Z, is_dbl);
        constexpr U256 kZero{0, 0, 0, 0};
        u256_cmov(Z3, kZero, is_neg);
    }
    return {X3, Y3, Z3};
}

// Constant-time fixed-base scalar multiplication k * G in Jacobian coordinates
// Uses 6-bit signed Booth (42 windows + top 4-bit window, direct w=0 init -> only 42 mixed adds!)
[[nodiscard]] inline P256Jac p256_scalar_mul_g_ct(const U256& k) noexcept {
    const auto& tbl = P256BaseTable::instance();
    P256Jac acc = P256Jac::infinity();
    std::uint32_t carry = 0;

    // Window 0 (bits 0..5): direct branchless init from infinity saves 1 full mixed addition!
    {
        const std::uint32_t val = static_cast<std::uint32_t>(k[0] & 63ULL);
        const std::uint32_t neg = (val > 32u) ? 1u : 0u;
        carry = neg;
        const std::uint32_t abs_d = neg ? (64u - val) : val;
        P256Affine sel = p256_select_affine_ct(tbl.win[0], abs_d);
        const U256 neg_y = p256_neg(sel.y);
        u256_cmov(sel.y, neg_y, neg);
        const std::uint64_t nz = (abs_d != 0u) ? 1ULL : 0ULL;
        u256_cmov(acc.X, sel.x, nz);
        u256_cmov(acc.Y, sel.y, nz);
        u256_cmov(acc.Z, kP256OneMont, nz);
    }

    // Windows 1..41 (bits 6..251): |acc +/- sel| < 2^252 < n/2 so acc != +/-sel unconditionally!
    for (std::size_t w = 1; w < 42; ++w) {
        const std::size_t bit = w * 6;
        const std::size_t wi = bit >> 6;
        const std::size_t bi = bit & 63u;
        std::uint64_t raw = k[wi] >> bi;
        if (bi > 58 && wi + 1 < 4) raw |= k[wi + 1] << (64u - bi);
        const std::uint32_t val = static_cast<std::uint32_t>(raw & 63ULL) + carry;
        const std::uint32_t neg = (val > 32u) ? 1u : 0u;
        carry = neg;
        const std::uint32_t abs_d = neg ? (64u - val) : val;
        P256Affine sel = p256_select_affine_ct(tbl.win[w], abs_d);
        const U256 neg_y = p256_neg(sel.y);
        u256_cmov(sel.y, neg_y, neg);
        const std::uint64_t nz = (abs_d != 0u) ? 1ULL : 0ULL;
#if defined(__aarch64__)
        fsus_p256_jac_madd_ct_arm64(acc.X.data(), sel.x.data(), nz);
#else
        const P256Jac added = p256_jac_madd_ct<false>(acc, sel);
        u256_cmov(acc.X, added.X, nz);
        u256_cmov(acc.Y, added.Y, nz);
        u256_cmov(acc.Z, added.Z, nz);
#endif
    }

    // Top window 42 (bits 252..255 + carry in [0..16]): complete CT mixed addition handles any wrap mod n!
    {
        const std::uint32_t abs_d = static_cast<std::uint32_t>(k[3] >> 60) + carry; // in [0..16]
        const P256Affine sel = p256_select_affine_ct(tbl.win_top, abs_d);
        const P256Jac added = p256_jac_madd_ct<true>(acc, sel);
        const std::uint64_t nz = (abs_d != 0u) ? 1ULL : 0ULL;
        u256_cmov(acc.X, added.X, nz);
        u256_cmov(acc.Y, added.Y, nz);
        u256_cmov(acc.Z, added.Z, nz);
    }
    return acc;
}

// Constant-time arbitrary-base scalar multiplication k * P in Jacobian coordinates:
// - Precomputes [1..8] * P in Jacobian, batch-normalizes [2..8]*P to affine with ONE Montgomery inversion.
// - Executes 64 signed 4-bit Booth windows using ARM64 ASM jac_dbl_n + NEON/SSE CT affine select +
//   jac_madd_ct_arm64 on windows 63..1 (where |acc| <= n/16 + 16 << n - 8 so acc != +/-sel unconditionally!)
//   and complete CT mixed add on final window w = 0.
[[nodiscard]] inline P256Jac p256_scalar_mul_ct(const U256& k, const P256Affine& P) noexcept {
    // 1. Precompute [1..8] * P in Jacobian (P is valid on-curve prime-order point -> all Z != 0)
    std::array<P256Jac, 8> jtbl{};
    jtbl[0] = P256Jac{P.x, P.y, kP256OneMont};
    jtbl[1] = jtbl[0];
#if defined(__aarch64__)
    fsus_p256_jac_dbl_n_arm64(jtbl[1].X.data(), 1);
    for (std::size_t j = 2; j < 8; ++j) {
        jtbl[j] = jtbl[j - 1];
        fsus_p256_jac_madd_ct_arm64(jtbl[j].X.data(), P.x.data(), 1ULL);
    }
#else
    jtbl[1] = p256_jac_dbl_ct(jtbl[0]);
    for (std::size_t j = 2; j < 8; ++j) {
        jtbl[j] = p256_jac_madd_ct<false>(jtbl[j - 1], P);
    }
#endif

    // 2. Montgomery batch inversion of jtbl[1..7].Z -> 7 affine points in 1 field inversion!
    std::array<P256Affine, 8> aff_tbl{};
    aff_tbl[0] = P;
    std::array<U256, 7> pref{};
    pref[0] = jtbl[1].Z;
    for (std::size_t i = 1; i < 7; ++i) {
        pref[i] = p256_mont_mul(pref[i - 1], jtbl[i + 1].Z);
    }
    U256 inv_acc = p256_mont_inv(pref[6]);
    for (std::size_t i = 6; i > 0; --i) {
        const U256 zi = p256_mont_mul(inv_acc, pref[i - 1]);
        inv_acc = p256_mont_mul(inv_acc, jtbl[i + 1].Z);
        const U256 zi2 = p256_mont_sqr(zi);
        const U256 zi3 = p256_mont_mul(zi2, zi);
        aff_tbl[i + 1] = P256Affine{p256_mont_mul(jtbl[i + 1].X, zi2), p256_mont_mul(jtbl[i + 1].Y, zi3)};
    }
    {
        const U256 zi2 = p256_mont_sqr(inv_acc);
        const U256 zi3 = p256_mont_mul(zi2, inv_acc);
        aff_tbl[1] = P256Affine{p256_mont_mul(jtbl[1].X, zi2), p256_mont_mul(jtbl[1].Y, zi3)};
    }

    // 3. Recode k into 64 signed 4-bit Booth digits in [-8..+8] + top carry in {0, 1}
    std::array<std::int8_t, 64> digits{};
    std::uint32_t carry = 0;
    for (std::size_t w = 0; w < 64; ++w) {
        const std::uint32_t nib = static_cast<std::uint32_t>((k[w >> 4] >> ((w & 15u) * 4u)) & 0xFULL) + carry;
        const std::uint32_t neg = (nib > 8u) ? 1u : 0u;
        carry = neg;
        digits[w] = static_cast<std::int8_t>(neg ? (static_cast<int>(nib) - 16) : static_cast<int>(nib));
    }

    P256Jac acc = P256Jac::infinity();
    u256_cmov(acc.X, aff_tbl[0].x, carry);
    u256_cmov(acc.Y, aff_tbl[0].y, carry);
    u256_cmov(acc.Z, kP256OneMont, carry);

    // 4. Windows 63..1: |16*acc_prev| <= n/16 + 16 << n - 8 -> acc != +/-sel unconditionally!
    for (std::size_t w = 63; w >= 1; --w) {
#if defined(__aarch64__)
        fsus_p256_jac_dbl_n_arm64(acc.X.data(), 4);
#else
        acc = p256_jac_dbl_ct(acc);
        acc = p256_jac_dbl_ct(acc);
        acc = p256_jac_dbl_ct(acc);
        acc = p256_jac_dbl_ct(acc);
#endif
        const int d = digits[w];
        const std::uint64_t neg = (d < 0) ? 1ULL : 0ULL;
        const std::uint32_t abs_d = static_cast<std::uint32_t>(d < 0 ? -d : d);
        P256Affine sel = p256_select_affine_ct(aff_tbl, abs_d);
        const U256 neg_y = p256_neg(sel.y);
        u256_cmov(sel.y, neg_y, neg);
        const std::uint64_t nz = (abs_d != 0u) ? 1ULL : 0ULL;
#if defined(__aarch64__)
        fsus_p256_jac_madd_ct_arm64(acc.X.data(), sel.x.data(), nz);
#else
        const P256Jac added = p256_jac_madd_ct<false>(acc, sel);
        u256_cmov(acc.X, added.X, nz);
        u256_cmov(acc.Y, added.Y, nz);
        u256_cmov(acc.Z, added.Z, nz);
#endif
    }

    // 5. Final window w = 0: complete CT mixed addition handles any wrap mod n!
    {
#if defined(__aarch64__)
        fsus_p256_jac_dbl_n_arm64(acc.X.data(), 4);
#else
        acc = p256_jac_dbl_ct(acc);
        acc = p256_jac_dbl_ct(acc);
        acc = p256_jac_dbl_ct(acc);
        acc = p256_jac_dbl_ct(acc);
#endif
        const int d = digits[0];
        const std::uint64_t neg = (d < 0) ? 1ULL : 0ULL;
        const std::uint32_t abs_d = static_cast<std::uint32_t>(d < 0 ? -d : d);
        P256Affine sel = p256_select_affine_ct(aff_tbl, abs_d);
        const U256 neg_y = p256_neg(sel.y);
        u256_cmov(sel.y, neg_y, neg);
        const std::uint64_t nz = (abs_d != 0u) ? 1ULL : 0ULL;
        const P256Jac added = p256_jac_madd_ct<true>(acc, sel);
        u256_cmov(acc.X, added.X, nz);
        u256_cmov(acc.Y, added.Y, nz);
        u256_cmov(acc.Z, added.Z, nz);
    }

    sec::secure_zero(digits.data(), sizeof(digits));
    return acc;
}

template <int W>
inline void u256_wnaf(const U256& u, std::array<std::int8_t, 257>& naf) noexcept {
    static_assert(W >= 2 && W <= 8);
    constexpr int kMod = 1 << W;
    constexpr int kHalf = 1 << (W - 1);
    constexpr std::uint64_t kMask = static_cast<std::uint64_t>(kMod - 1);
    std::uint64_t w[5] = {u[0], u[1], u[2], u[3], 0};
    for (std::size_t i = 0; i <= 256; ++i) {
        if ((w[0] & 1ULL) != 0ULL) {
            int digit = static_cast<int>(w[0] & kMask);
            if (digit >= kHalf) {
                digit -= kMod;
                std::uint64_t add = static_cast<std::uint64_t>(-digit);
                for (int k = 0; k < 5 && add != 0ULL; ++k) {
                    const std::uint64_t prev = w[k];
                    w[k] += add;
                    add = (w[k] < prev) ? 1ULL : 0ULL;
                }
            } else {
                w[0] -= static_cast<std::uint64_t>(digit);
            }
            naf[i] = static_cast<std::int8_t>(digit);
        } else {
            naf[i] = 0;
        }
        w[0] = (w[0] >> 1) | (w[1] << 63);
        w[1] = (w[1] >> 1) | (w[2] << 63);
        w[2] = (w[2] >> 1) | (w[3] << 63);
        w[3] = (w[3] >> 1) | (w[4] << 63);
        w[4] >>= 1;
    }
}

struct P256JacPre {
    U256 X, Y, Z, Z2, Z3; // Precomputed Z^2 and Z^3 save 1S + 1M on every wNAF Q-addition!
};

[[nodiscard]] inline P256Jac p256_jac_add_pre(const P256Jac& P, const P256JacPre& Q, bool neg_y) noexcept {
    const U256 qy = neg_y ? p256_neg(Q.Y) : Q.Y;
    if (u256_is_zero(P.Z)) return {Q.X, qy, Q.Z};
    const U256 z1z1 = p256_mont_sqr(P.Z);
    const U256 u1 = p256_mont_mul(P.X, Q.Z2);
    const U256 u2 = p256_mont_mul(Q.X, z1z1);
    const U256 s1 = p256_mont_mul(P.Y, Q.Z3);
    const U256 s2 = p256_mont_mul(qy, p256_mont_mul(P.Z, z1z1));
    const U256 h = p256_sub(u2, u1);
    const U256 diff_y = p256_sub(s2, s1);
    if (u256_is_zero(h)) {
        if (u256_is_zero(diff_y)) return p256_jac_dbl(P);
        return P256Jac::infinity();
    }
    const U256 r = p256_dbl(diff_y);
    const U256 i = p256_mont_sqr(p256_dbl(h));
    const U256 j = p256_mont_mul(h, i);
    const U256 v = p256_mont_mul(u1, i);
    const U256 X3 = p256_sub(p256_sub(p256_mont_sqr(r), j), p256_dbl(v));
    const U256 Y3 = p256_sub(p256_mont_mul(r, p256_sub(v, X3)), p256_dbl(p256_mont_mul(s1, j)));
    const U256 Z3 = p256_mont_mul(p256_sub(p256_sub(p256_mont_sqr(p256_add(P.Z, Q.Z)), z1z1), Q.Z2), h);
    return {X3, Y3, Z3};
}

// Public-input Shamir w=8(G) / w=5(Q) wNAF double scalar multiplication u1*G + u2*Q in Jacobian coordinates.
// Uses Meloni Co-Z odd-multiples generation [3,5,7,9,11,13,15]*Q (6M+2S per step vs 10M+4S Jacobian add!)
// with single-chain SafeGCD affine normalization, then runs the entire Shamir loop inside one ARM64 ASM frame.
[[nodiscard]] inline P256Jac p256_shamir_mul_vartime(const U256& u1, const U256& u2, const P256Affine& Q) noexcept {
    const auto& tbl = P256BaseTable::instance();
    std::array<P256Affine, 8> q_aff{};
    q_aff[0] = Q;
    bool all_nz = !u256_is_zero(Q.y);

    if (all_nz) [[likely]] {
        // Step 0: Half-Z 2*Q with Z_0 = Q.y (3M + 3S) + free Co-Z lift of Q = (s, gamma^2, Q.y)!
        const U256 gamma = p256_mont_sqr(Q.y);
        const U256 g2 = p256_mont_sqr(gamma);
        const U256 s = p256_mont_mul(Q.x, gamma);
        const U256 t = p256_mont_mul(p256_sub(Q.x, kP256OneMont), p256_add(Q.x, kP256OneMont));
        const U256 m = p256_add(t, p256_halve(t));
        U256 dx = p256_sub(p256_mont_sqr(m), p256_dbl(s));
        U256 dy = p256_sub(p256_mont_mul(m, p256_sub(s, dx)), g2);
        U256 px = s;
        U256 py = g2;
        U256 z_acc = Q.y;

        std::array<U256, 8> qx{}, qy{}, h_chain{};
        for (std::size_t j = 1; j < 8; ++j) {
            const U256 h = p256_sub(dx, px);
            if (u256_is_zero(h)) [[unlikely]] {
                all_nz = false;
                break;
            }
            h_chain[j] = h;
            z_acc = p256_mont_mul(z_acc, h);
            const U256 hh = p256_mont_sqr(h);
            const U256 w1 = p256_mont_mul(px, hh);
            const U256 w2 = p256_mont_mul(dx, hh);
            const U256 hhh = p256_sub(w2, w1); // h^3 with zero extra mul!
            const U256 r = p256_sub(dy, py);
            const U256 a1 = p256_mont_mul(py, hhh);
            const U256 nx = p256_sub(p256_sub(p256_mont_sqr(r), w1), w2);
            const U256 ny = p256_sub(p256_mont_mul(r, p256_sub(w1, nx)), a1);
            qx[j] = nx;
            qy[j] = ny;
            px = nx;
            py = ny;
            if (j < 7) {
                dx = w2;
                dy = p256_mont_mul(dy, hhh);
            }
        }
        if (all_nz) [[likely]] {
            // Single SafeGCD inversion of Z_7 = Q.y * h_1 * ... * h_7, then walk backwards multiplying by h_j!
            U256 inv = u256_inv_mod_safegcd_vartime(z_acc, kS62P256P, kInv62P256P, kP256R2Mont);
            for (std::size_t j = 7; j >= 1; --j) {
                const U256 inv2 = p256_mont_sqr(inv);
                const U256 inv3 = p256_mont_mul(inv2, inv);
                q_aff[j] = {p256_mont_mul(qx[j], inv2), p256_mont_mul(qy[j], inv3)};
                if (j > 1) inv = p256_mont_mul(inv, h_chain[j]);
            }
        }
    }

    std::array<std::int8_t, 257> naf1{}, naf2{};
    u256_wnaf<8>(u1, naf1);
    u256_wnaf<5>(u2, naf2);

    int top = 256;
    while (top >= 0 && naf1[static_cast<std::size_t>(top)] == 0 && naf2[static_cast<std::size_t>(top)] == 0) --top;

    P256Jac R = P256Jac::infinity();
    if (all_nz) [[likely]] {
#if defined(__aarch64__)
        fsus_p256_shamir_loop_arm64(
            R.X.data(), naf1.data(), naf2.data(), static_cast<std::int64_t>(top),
            tbl.wnaf_g[0].x.data(), q_aff[0].x.data());
        return R;
#else
        for (int i = top; i >= 0; --i) {
            if (i < top) R = p256_jac_dbl(R);
            const int d1 = naf1[static_cast<std::size_t>(i)];
            const int d2 = naf2[static_cast<std::size_t>(i)];
            if (d1 != 0) {
                P256Affine tmp = tbl.wnaf_g[static_cast<std::size_t>((d1 > 0 ? d1 : -d1) >> 1)];
                if (d1 < 0) tmp.y = p256_neg(tmp.y);
                R = p256_jac_madd(R, tmp);
            }
            if (d2 != 0) {
                P256Affine tmp = q_aff[static_cast<std::size_t>((d2 > 0 ? d2 : -d2) >> 1)];
                if (d2 < 0) tmp.y = p256_neg(tmp.y);
                R = p256_jac_madd(R, tmp);
            }
        }
        return R;
#endif
    }

    // Defensive fallback if Q ever has degenerate small-order multiples (impossible for valid P-256 curve points)
    std::array<P256Jac, 8> q_jac{};
    q_jac[0] = {Q.x, Q.y, kP256OneMont};
    const P256Jac q2 = p256_jac_dbl(q_jac[0]);
    const U256 q2_z2 = p256_mont_sqr(q2.Z);
    const P256JacPre q2_pre{q2.X, q2.Y, q2.Z, q2_z2, p256_mont_mul(q2.Z, q2_z2)};
    for (std::size_t j = 1; j < 8; ++j) q_jac[j] = p256_jac_add_pre(q_jac[j - 1], q2_pre, false);
    for (int i = top; i >= 0; --i) {
        if (!u256_is_zero(R.Z)) R = p256_jac_dbl(R);
        const int d1 = naf1[static_cast<std::size_t>(i)];
        const int d2 = naf2[static_cast<std::size_t>(i)];
        if (d1 != 0) {
            P256Affine tmp = tbl.wnaf_g[static_cast<std::size_t>((d1 > 0 ? d1 : -d1) >> 1)];
            if (d1 < 0) tmp.y = p256_neg(tmp.y);
            R = p256_jac_madd(R, tmp);
        }
        if (d2 != 0) {
            const std::size_t idx = static_cast<std::size_t>((d2 > 0 ? d2 : -d2) >> 1);
            const U256 z2 = p256_mont_sqr(q_jac[idx].Z);
            const P256JacPre pre{q_jac[idx].X, q_jac[idx].Y, q_jac[idx].Z, z2, p256_mont_mul(q_jac[idx].Z, z2)};
            R = p256_jac_add_pre(R, pre, d2 < 0);
        }
    }
    return R;
}

[[nodiscard]] inline std::optional<std::pair<U256, U256>> p256_jac_to_affine_norm(const P256Jac& P) noexcept {
    if (u256_is_zero(P.Z)) return std::nullopt;
    const U256 z_inv = p256_mont_inv(P.Z);
    const U256 z_inv2 = p256_mont_sqr(z_inv);
    const U256 z_inv3 = p256_mont_mul(z_inv2, z_inv);
    return std::make_pair(p256_from_mont(p256_mont_mul(P.X, z_inv2)),
                          p256_from_mont(p256_mont_mul(P.Y, z_inv3)));
}

[[nodiscard]] inline bool p256_is_on_curve_mont(const U256& xm, const U256& ym) noexcept {
    const U256 lhs = p256_mont_sqr(ym);
    const U256 x2 = p256_mont_sqr(xm);
    const U256 x3 = p256_mont_mul(x2, xm);
    const U256 three_x = p256_add(p256_dbl(xm), xm);
    const U256 rhs = p256_add(p256_sub(x3, three_x), kP256BMont);
    return lhs == rhs;
}

[[nodiscard]] inline bool p256_is_on_curve_u256(const U256& x, const U256& y) noexcept {
    if (u256_cmp(x, kP256P) >= 0 || u256_cmp(y, kP256P) >= 0) return false;
    return p256_is_on_curve_mont(p256_to_mont(x), p256_to_mont(y));
}

[[nodiscard]] inline bool p256_is_on_curve_be(
    std::span<const std::uint8_t> xb, std::span<const std::uint8_t> yb) noexcept {
    if (xb.size() != 32 || yb.size() != 32) return false;
    return p256_is_on_curve_u256(
        u256_from_be(std::span<const std::uint8_t, 32>(xb.data(), 32)),
        u256_from_be(std::span<const std::uint8_t, 32>(yb.data(), 32)));
}

// SPKI DER prefix for uncompressed EC P-256 public key (26 bytes + 65 bytes = 91 bytes)
constexpr std::array<std::uint8_t, 26> P256SpkiPrefix = {
    0x30, 0x59, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01,
    0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x03, 0x42, 0x00
};

// PKCS#8 v1 DER prefix for EC P-256 private scalar (35-byte prefix + 32 bytes scalar)
constexpr std::array<std::uint8_t, 36> P256Pkcs8Prefix = {
    0x30, 0x41, 0x02, 0x01, 0x00, 0x30, 0x13, 0x06, 0x07, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x02, 0x01,
    0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x03, 0x01, 0x07, 0x04, 0x27, 0x30, 0x25, 0x02, 0x01,
    0x01, 0x04, 0x20, 0x00
};

std::vector<std::uint8_t> der_encode_int32_bytes(std::span<const std::uint8_t, 32> be32) {
    std::size_t start = 0;
    while (start + 1 < 32 && be32[start] == 0) ++start;
    std::vector<std::uint8_t> out;
    out.reserve(35);
    out.push_back(0x02);
    bool need_pad = (be32[start] & 0x80u) != 0;
    out.push_back(static_cast<std::uint8_t>((32 - start) + (need_pad ? 1 : 0)));
    if (need_pad) out.push_back(0x00);
    out.insert(out.end(), be32.begin() + static_cast<std::ptrdiff_t>(start), be32.end());
    return out;
}

std::optional<std::array<std::uint8_t, 64>> der_decode_ecdsa_sig(std::span<const std::uint8_t> der) {
    if (der.size() < 8 || der[0] != 0x30) return std::nullopt;
    std::size_t pos = 1;
    std::size_t seq_len = der[pos++];
    if (seq_len & 0x80u) {
        std::size_t nbytes = seq_len & 0x7Fu;
        if (nbytes == 0 || nbytes > 2 || pos + nbytes > der.size()) return std::nullopt;
        seq_len = 0;
        for (std::size_t i = 0; i < nbytes; ++i) seq_len = (seq_len << 8) | der[pos++];
    }
    if (pos + seq_len != der.size()) return std::nullopt;

    auto read_int32 = [&](std::array<std::uint8_t, 32>& dst) -> bool {
        if (pos + 2 > der.size() || der[pos++] != 0x02) return false;
        std::size_t ilen = der[pos++];
        if (ilen == 0 || ilen > 33 || pos + ilen > der.size()) return false;
        auto slice = der.subspan(pos, ilen);
        pos += ilen;
        if ((slice[0] & 0x80u) != 0) return false;
        if (slice.size() > 1 && slice[0] == 0 && (slice[1] & 0x80u) == 0) return false;
        if (slice.size() == 33) {
            if (slice[0] != 0) return false;
            slice = slice.subspan(1);
        }
        dst.fill(0);
        std::memcpy(dst.data() + (32 - slice.size()), slice.data(), slice.size());
        return true;
    };

    std::array<std::uint8_t, 32> r{}, s{};
    if (!read_int32(r) || !read_int32(s) || pos != der.size()) return std::nullopt;
    std::array<std::uint8_t, 64> out{};
    std::memcpy(out.data(), r.data(), 32);
    std::memcpy(out.data() + 32, s.data(), 32);
    return out;
}

} // namespace

P256KeyPair p256_generate_keypair() {
    while (true) {
        std::array<std::uint8_t, 32> raw{};
        fill_random(raw);
        const U256 d = u256_from_be(raw);
        if (u256_is_zero(d) || u256_cmp(d, kP256N) >= 0) continue;
        if (auto kp = p256_load_pkcs8(raw)) return *kp;
    }
}

std::optional<std::array<std::uint8_t, 32>> p256_load_private_scalar(std::span<const std::uint8_t> pkcs8_or_pem) {
    std::vector<std::uint8_t> der_buf;
    std::span<const std::uint8_t> der = pkcs8_or_pem;
    std::string_view sv(reinterpret_cast<const char*>(pkcs8_or_pem.data()), pkcs8_or_pem.size());
    if (sv.find("-----BEGIN") != std::string_view::npos) {
        std::string b64;
        std::size_t line_start = 0;
        while (line_start < sv.size()) {
            std::size_t nl = sv.find('\n', line_start);
            std::string_view line = (nl == std::string_view::npos) ? sv.substr(line_start) : sv.substr(line_start, nl - line_start);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (!line.empty() && !line.starts_with("-----")) b64.append(line);
            if (nl == std::string_view::npos) break;
            line_start = nl + 1;
        }
        auto dec = base64_decode(b64, false, true);
        if (!dec) return std::nullopt;
        der_buf = std::move(*dec);
        der = der_buf;
    }

    std::array<std::uint8_t, 32> scalar_bytes{};
    bool found = false;
    if (der.size() == 32) {
        std::memcpy(scalar_bytes.data(), der.data(), 32);
        found = true;
    } else {
        // Scan DER for OCTET STRING of length 32 (0x04 0x20 <32-byte private key>) following version 1 (0x02 0x01 0x01)
        for (std::size_t i = 0; i + 37 <= der.size(); ++i) {
            if (der[i] == 0x02 && der[i + 1] == 0x01 && der[i + 2] == 0x01 &&
                der[i + 3] == 0x04 && der[i + 4] == 0x20) {
                std::memcpy(scalar_bytes.data(), der.data() + i + 5, 32);
                found = true;
                break;
            }
        }
    }
    if (!found) return std::nullopt;

    const U256 d = u256_from_be(scalar_bytes);
    if (u256_is_zero(d) || u256_cmp(d, kP256N) >= 0) return std::nullopt;
    return scalar_bytes;
}

std::optional<P256KeyPair> p256_load_pkcs8(std::span<const std::uint8_t> pkcs8_or_pem) {
    auto scalar_bytes = p256_load_private_scalar(pkcs8_or_pem);
    if (!scalar_bytes) return std::nullopt;
    const U256 d = u256_from_be(*scalar_bytes);
    const auto aff = p256_jac_to_affine_norm(p256_scalar_mul_g_ct(d));
    if (!aff) return std::nullopt;

    P256KeyPair kp{};
    kp.private_scalar = *scalar_bytes;
    kp.uncompressed_public[0] = 0x04;
    const auto xb = u256_to_be(aff->first);
    const auto yb = u256_to_be(aff->second);
    std::memcpy(kp.uncompressed_public.data() + 1, xb.data(), 32);
    std::memcpy(kp.uncompressed_public.data() + 33, yb.data(), 32);
    kp.spki_der = p256_encode_spki(kp.uncompressed_public);

    kp.pkcs8_der.reserve(35 + 32);
    kp.pkcs8_der.assign(P256Pkcs8Prefix.begin(), P256Pkcs8Prefix.begin() + 35);
    kp.pkcs8_der.insert(kp.pkcs8_der.end(), scalar_bytes->begin(), scalar_bytes->end());
    return kp;
}

std::optional<std::array<std::uint8_t, 65>> p256_parse_spki_public(std::span<const std::uint8_t> spki_der) {
    std::span<const std::uint8_t> pt_bytes;
    if (spki_der.size() == 65 && spki_der[0] == 0x04) {
        pt_bytes = spki_der;
    } else if (spki_der.size() == P256SpkiPrefix.size() + 65 &&
               std::equal(P256SpkiPrefix.begin(), P256SpkiPrefix.end(), spki_der.begin()) &&
               spki_der[P256SpkiPrefix.size()] == 0x04) {
        pt_bytes = spki_der.subspan(P256SpkiPrefix.size(), 65);
    } else {
        return std::nullopt;
    }
    if (!p256_is_on_curve_be(pt_bytes.subspan(1, 32), pt_bytes.subspan(33, 32))) return std::nullopt;
    std::array<std::uint8_t, 65> out{};
    std::memcpy(out.data(), pt_bytes.data(), 65);
    return out;
}

std::vector<std::uint8_t> p256_encode_spki(std::span<const std::uint8_t, 65> uncompressed_public) {
    std::vector<std::uint8_t> out;
    out.reserve(P256SpkiPrefix.size() + 65);
    out.assign(P256SpkiPrefix.begin(), P256SpkiPrefix.end());
    out.insert(out.end(), uncompressed_public.begin(), uncompressed_public.end());
    return out;
}

std::array<std::uint8_t, 64> p256_sign_p1363(
    std::span<const std::uint8_t, 32> private_scalar,
    std::span<const std::uint8_t> message) {
    const U256 d_mont = p256_n_to_mont(p256_n_reduce(u256_from_be(private_scalar)));
    const auto h1 = Sha256::hash(message);
    const U256 z = p256_n_reduce(u256_from_be(h1));
    const U256 z_mont = p256_n_to_mont(z);

    // RFC 6979 deterministic k generation over cached 32-byte-key HMAC-SHA256
    std::array<std::uint8_t, 32> v{};
    v.fill(0x01);

    const auto zb = u256_to_be(z);
    std::array<std::uint8_t, 97> seed_msg{};
    std::memcpy(seed_msg.data(), v.data(), 32);
    seed_msg[32] = 0x00;
    std::memcpy(seed_msg.data() + 33, private_scalar.data(), 32);
    std::memcpy(seed_msg.data() + 65, zb.data(), 32);

    HmacSha256Key32 k_ctx;
    std::array<std::uint8_t, 32> k_hmac = HmacSha256Key32::zero_key().mac_span(seed_msg);
    k_ctx.init(k_hmac);
    v = k_ctx.mac32(v);
    std::memcpy(seed_msg.data(), v.data(), 32);
    seed_msg[32] = 0x01;
    k_hmac = k_ctx.mac_span(seed_msg);
    k_ctx.init(k_hmac);
    v = k_ctx.mac32(v);

    while (true) {
        v = k_ctx.mac32(v);
        const U256 k = u256_from_be(v);
        if (!u256_is_zero(k) && u256_cmp(k, kP256N) < 0) {
            const P256Jac R = p256_scalar_mul_g_ct(k);
            if (!u256_is_zero(R.Z)) {
                const U256 z_inv = p256_mont_inv(R.Z);
                const U256 rx = p256_from_mont(p256_mont_mul(R.X, p256_mont_sqr(z_inv)));
                const U256 r = p256_n_reduce(rx);
                if (!u256_is_zero(r)) {
                    // Direct constant-time SafeGCD: k^-1 * R mod n (skips p256_n_to_mont(k)!)
                    const U256 k_inv_m = u256_inv_mod_safegcd_ct(k, kS62P256N, kInv62P256N, kP256NOneMont);
                    const U256 r_m = p256_n_to_mont(r);
                    const U256 rd_m = p256_n_mul(r_m, d_mont);
                    const U256 z_plus_rd_m = u256_add_mod(z_mont, rd_m, kP256N);
                    U256 s = p256_n_from_mont(p256_n_mul(k_inv_m, z_plus_rd_m));
                    if (!u256_is_zero(s)) {
                        // Canonical low-S normalization (if s > n/2, s = n - s)
                        if (u256_cmp(s, kP256NHalf) > 0) s = u256_sub_mod(kP256N, s, kP256N);
                        std::array<std::uint8_t, 64> sig{};
                        const auto rb = u256_to_be(r);
                        const auto sb = u256_to_be(s);
                        std::memcpy(sig.data(), rb.data(), 32);
                        std::memcpy(sig.data() + 32, sb.data(), 32);
                        return sig;
                    }
                }
            }
        }
        std::array<std::uint8_t, 33> retry{};
        std::memcpy(retry.data(), v.data(), 32);
        retry[32] = 0x00;
        k_hmac = k_ctx.mac_span(retry);
        k_ctx.init(k_hmac);
        v = k_ctx.mac32(v);
    }
}

std::vector<std::uint8_t> p256_sign_der(
    std::span<const std::uint8_t, 32> private_scalar,
    std::span<const std::uint8_t> message) {
    auto rs = p256_sign_p1363(private_scalar, message);
    auto r_der = der_encode_int32_bytes(std::span<const std::uint8_t, 32>(rs.data(), 32));
    auto s_der = der_encode_int32_bytes(std::span<const std::uint8_t, 32>(rs.data() + 32, 32));
    std::vector<std::uint8_t> out;
    out.reserve(2 + r_der.size() + s_der.size());
    out.push_back(0x30);
    out.push_back(static_cast<std::uint8_t>(r_der.size() + s_der.size()));
    out.insert(out.end(), r_der.begin(), r_der.end());
    out.insert(out.end(), s_der.begin(), s_der.end());
    return out;
}

bool p256_verify_p1363(
    std::span<const std::uint8_t, 65> uncompressed_public,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t, 64> sig_r_s) {
    if (uncompressed_public[0] != 0x04) return false;
    const U256 qx = u256_from_be(std::span<const std::uint8_t, 32>(uncompressed_public.data() + 1, 32));
    const U256 qy = u256_from_be(std::span<const std::uint8_t, 32>(uncompressed_public.data() + 33, 32));
    if (u256_cmp(qx, kP256P) >= 0 || u256_cmp(qy, kP256P) >= 0) return false;
    const P256Affine Q{p256_to_mont(qx), p256_to_mont(qy)};
    if (!p256_is_on_curve_mont(Q.x, Q.y)) return false;

    const U256 r = u256_from_be(std::span<const std::uint8_t, 32>(sig_r_s.data(), 32));
    const U256 s = u256_from_be(std::span<const std::uint8_t, 32>(sig_r_s.data() + 32, 32));
    if (u256_is_zero(r) || u256_cmp(r, kP256N) >= 0 || u256_is_zero(s) || u256_cmp(s, kP256N) >= 0) return false;

    const auto digest = Sha256::hash(message);
    const U256 z = p256_n_reduce(u256_from_be(digest));
    // Public signature scalar s: fast variable-time SafeGCD directly into Montgomery form s^-1 * R mod n!
    const U256 w_m = u256_inv_mod_safegcd_vartime(s, kS62P256N, kInv62P256N, kP256NOneMont);
    // z * (s^-1 * R) * R^-1 = z * s^-1 mod n in 1 Montgomery mul (saves 4 muls vs to_mont+mul+from_mont!)
    const U256 u1 = p256_n_mul(z, w_m);
    const U256 u2 = p256_n_mul(r, w_m);

    const P256Jac R = p256_shamir_mul_vartime(u1, u2, Q);
    if (u256_is_zero(R.Z)) return false;

    // Zero-inversion Jacobian verification: X*R^-1 == r * (Z^2 * R) * R^-1 (saves p256_to_mont(r)!)
    const U256 z2 = p256_mont_sqr(R.Z);
    const U256 rx_norm = p256_from_mont(R.X);
    if (rx_norm == p256_mont_mul(r, z2)) return true;

    __extension__ using u128 = unsigned __int128;
    u128 sum = u128(r[0]) + kP256N[0];
    const std::uint64_t rn0 = static_cast<std::uint64_t>(sum); sum >>= 64;
    sum += u128(r[1]) + kP256N[1];
    const std::uint64_t rn1 = static_cast<std::uint64_t>(sum); sum >>= 64;
    sum += u128(r[2]) + kP256N[2];
    const std::uint64_t rn2 = static_cast<std::uint64_t>(sum); sum >>= 64;
    sum += u128(r[3]) + kP256N[3];
    const std::uint64_t rn3 = static_cast<std::uint64_t>(sum);
    if ((sum >> 64) == 0) {
        const U256 rn{rn0, rn1, rn2, rn3};
        if (u256_cmp(rn, kP256P) < 0 && rx_norm == p256_mont_mul(rn, z2)) return true;
    }
    return false;
}

bool p256_verify_der(
    std::span<const std::uint8_t, 65> uncompressed_public,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t> der_sig) {
    auto rs = der_decode_ecdsa_sig(der_sig);
    if (!rs) return false;
    return p256_verify_p1363(uncompressed_public, message, *rs);
}

// ============================================================================
// Constant-Time GF(2^255 - 19) Field Arithmetic (Radix-2^64, Shared by Ed25519 & X25519)
// ============================================================================
namespace {

using Fe25519 = std::array<std::uint64_t, 4>;
constexpr U256 kP25519 = {
    0xffffffffffffffedULL, 0xffffffffffffffffULL, 0xffffffffffffffffULL, 0x7fffffffffffffffULL};
constexpr Fe25519 kFeZero{0, 0, 0, 0};
constexpr Fe25519 kFeOne{1, 0, 0, 0};
constexpr Fe25519 kEdD{
    0x75eb4dca135978a3ULL, 0x00700a4d4141d8abULL, 0x8cc740797779e898ULL, 0x52036cee2b6ffe73ULL};
constexpr Fe25519 kEd2D{
    0xebd69b9426b2f159ULL, 0x00e0149a8283b156ULL, 0x198e80f2eef3d130ULL, 0x2406d9dc56dffce7ULL};
constexpr Fe25519 kEdSqrtM1{
    0xc4ee1b274a0ea0b0ULL, 0x2f431806ad2fe478ULL, 0x2b4d00993dfbd7a7ULL, 0x2b8324804fc1df0bULL};
constexpr Fe25519 kEdBx{
    0xc9562d608f25d51aULL, 0x692cc7609525a7b2ULL, 0xc0a4e231fdd6dc5cULL, 0x216936d3cd6e53feULL};
constexpr Fe25519 kEdBy{
    0x6666666666666658ULL, 0x6666666666666666ULL, 0x6666666666666666ULL, 0x6666666666666666ULL};
constexpr Fe25519 kEdBt{
    0x6dde8ab3a5b7dda3ULL, 0x20f09f80775152f5ULL, 0x66ea4e8e64abe37dULL, 0x67875f0fd78b7665ULL};

inline void fe_add(Fe25519& out, const Fe25519& a, const Fe25519& b) noexcept {
#if defined(__aarch64__)
    std::uint64_t r0, r1, r2, r3, c;
    const std::uint64_t k38 = 38ULL;
    __asm__ (
        "adds %[r0], %[a0], %[b0]\n\t"
        "adcs %[r1], %[a1], %[b1]\n\t"
        "adcs %[r2], %[a2], %[b2]\n\t"
        "adcs %[r3], %[a3], %[b3]\n\t"
        "csel %[c],  %[k38], xzr, cs\n\t"
        "adds %[r0], %[r0], %[c]\n\t"
        "adcs %[r1], %[r1], xzr\n\t"
        "adcs %[r2], %[r2], xzr\n\t"
        "adcs %[r3], %[r3], xzr\n\t"
        "csel %[c],  %[k38], xzr, cs\n\t"
        "add  %[r0], %[r0], %[c]\n\t"
        : [r0] "=&r" (r0), [r1] "=&r" (r1), [r2] "=&r" (r2), [r3] "=&r" (r3), [c] "=&r" (c)
        : [a0] "r" (a[0]), [a1] "r" (a[1]), [a2] "r" (a[2]), [a3] "r" (a[3]),
          [b0] "r" (b[0]), [b1] "r" (b[1]), [b2] "r" (b[2]), [b3] "r" (b[3]),
          [k38] "r" (k38)
        : "cc"
    );
    out = {r0, r1, r2, r3};
#else
    __extension__ using u128 = unsigned __int128;
    u128 s = u128{a[0]} + b[0]; std::uint64_t r0 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128{a[1]} + b[1];     std::uint64_t r1 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128{a[2]} + b[2];     std::uint64_t r2 = static_cast<std::uint64_t>(s); s >>= 64;
    s += u128{a[3]} + b[3];     std::uint64_t r3 = static_cast<std::uint64_t>(s);
    const std::uint64_t c1 = static_cast<std::uint64_t>(s >> 64) * 38ULL;
    s = u128{r0} + c1; r0 = static_cast<std::uint64_t>(s); s >>= 64;
    s += r1;           r1 = static_cast<std::uint64_t>(s); s >>= 64;
    s += r2;           r2 = static_cast<std::uint64_t>(s); s >>= 64;
    s += r3;           r3 = static_cast<std::uint64_t>(s);
    r0 += static_cast<std::uint64_t>(s >> 64) * 38ULL;
    out = {r0, r1, r2, r3};
#endif
}

inline void fe_sub(Fe25519& out, const Fe25519& a, const Fe25519& b) noexcept {
#if defined(__aarch64__)
    std::uint64_t r0, r1, r2, r3, c;
    const std::uint64_t k38 = 38ULL;
    __asm__ (
        "subs %[r0], %[a0], %[b0]\n\t"
        "sbcs %[r1], %[a1], %[b1]\n\t"
        "sbcs %[r2], %[a2], %[b2]\n\t"
        "sbcs %[r3], %[a3], %[b3]\n\t"
        "csel %[c],  %[k38], xzr, cc\n\t"
        "subs %[r0], %[r0], %[c]\n\t"
        "sbcs %[r1], %[r1], xzr\n\t"
        "sbcs %[r2], %[r2], xzr\n\t"
        "sbcs %[r3], %[r3], xzr\n\t"
        "csel %[c],  %[k38], xzr, cc\n\t"
        "sub  %[r0], %[r0], %[c]\n\t"
        : [r0] "=&r" (r0), [r1] "=&r" (r1), [r2] "=&r" (r2), [r3] "=&r" (r3), [c] "=&r" (c)
        : [a0] "r" (a[0]), [a1] "r" (a[1]), [a2] "r" (a[2]), [a3] "r" (a[3]),
          [b0] "r" (b[0]), [b1] "r" (b[1]), [b2] "r" (b[2]), [b3] "r" (b[3]),
          [k38] "r" (k38)
        : "cc"
    );
    out = {r0, r1, r2, r3};
#else
    __extension__ using u128 = unsigned __int128;
    u128 d = u128{a[0]} - b[0]; std::uint64_t r0 = static_cast<std::uint64_t>(d); std::uint64_t bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{a[1]} - b[1] - bw; std::uint64_t r1 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{a[2]} - b[2] - bw; std::uint64_t r2 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{a[3]} - b[3] - bw; std::uint64_t r3 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    const std::uint64_t c1 = bw * 38ULL;
    d = u128{r0} - c1;      r0 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{r1} - bw;      r1 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{r2} - bw;      r2 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{r3} - bw;      r3 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    r0 -= bw * 38ULL;
    out = {r0, r1, r2, r3};
#endif
}

inline void fe_add_nc(Fe25519& out, const Fe25519& a, const Fe25519& b) noexcept { fe_add(out, a, b); }
inline void fe_sub_nc(Fe25519& out, const Fe25519& a, const Fe25519& b) noexcept { fe_sub(out, a, b); }
inline void fe_neg(Fe25519& out, const Fe25519& a) noexcept { fe_sub(out, kFeZero, a); }

inline void fe_mul(Fe25519& out, const Fe25519& a, const Fe25519& b) noexcept {
#if defined(__aarch64__)
    fsus_fe25519_mul_arm64(out.data(), a.data(), b.data());
#else
    __extension__ using u128 = unsigned __int128;
    u128 c = u128{a[0]} * b[0]; std::uint64_t t0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[0]} * b[1];     std::uint64_t t1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[0]} * b[2];     std::uint64_t t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[0]} * b[3];     std::uint64_t t3 = static_cast<std::uint64_t>(c); std::uint64_t t4 = static_cast<std::uint64_t>(c >> 64);

    c = u128{a[1]} * b[0] + t1; t1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[1]} * b[1] + t2; t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[1]} * b[2] + t3; t3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[1]} * b[3] + t4; t4 = static_cast<std::uint64_t>(c); std::uint64_t t5 = static_cast<std::uint64_t>(c >> 64);

    c = u128{a[2]} * b[0] + t2; t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[2]} * b[1] + t3; t3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[2]} * b[2] + t4; t4 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[2]} * b[3] + t5; t5 = static_cast<std::uint64_t>(c); std::uint64_t t6 = static_cast<std::uint64_t>(c >> 64);

    c = u128{a[3]} * b[0] + t3; t3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[3]} * b[1] + t4; t4 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[3]} * b[2] + t5; t5 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[3]} * b[3] + t6; t6 = static_cast<std::uint64_t>(c); std::uint64_t t7 = static_cast<std::uint64_t>(c >> 64);

    // Fold upper 256 bits * 38 into lower 256 bits (2^256 == 38 mod 2^255 - 19)
    c = u128{t0} + u128{t4} * 38ULL; t0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{t1} + u128{t5} * 38ULL; t1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{t2} + u128{t6} * 38ULL; t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{t3} + u128{t7} * 38ULL; t3 = static_cast<std::uint64_t>(c);
    const std::uint64_t top = static_cast<std::uint64_t>(c >> 64) * 38ULL;

    c = u128{t0} + top; t0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += t1;            t1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += t2;            t2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += t3;            t3 = static_cast<std::uint64_t>(c);
    t0 += static_cast<std::uint64_t>(c >> 64) * 38ULL;
    out = {t0, t1, t2, t3};
#endif
}

inline void fe_sq(Fe25519& out, const Fe25519& a) noexcept {
#if defined(__aarch64__)
    fsus_fe25519_sq_arm64(out.data(), a.data());
#else
    __extension__ using u128 = unsigned __int128;
    u128 c = u128{a[0]} * a[1];
    std::uint64_t r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[0]} * a[2]; std::uint64_t r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[0]} * a[3]; std::uint64_t r3 = static_cast<std::uint64_t>(c); std::uint64_t r4 = static_cast<std::uint64_t>(c >> 64);

    c = u128{a[1]} * a[2] + r3; r3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[1]} * a[3] + r4; r4 = static_cast<std::uint64_t>(c); std::uint64_t r5 = static_cast<std::uint64_t>(c >> 64);

    c = u128{a[2]} * a[3] + r5; r5 = static_cast<std::uint64_t>(c); std::uint64_t r6 = static_cast<std::uint64_t>(c >> 64);

    std::uint64_t r7 = r6 >> 63;
    r6 = (r6 << 1) | (r5 >> 63);
    r5 = (r5 << 1) | (r4 >> 63);
    r4 = (r4 << 1) | (r3 >> 63);
    r3 = (r3 << 1) | (r2 >> 63);
    r2 = (r2 << 1) | (r1 >> 63);
    r1 <<= 1;

    c = u128{a[0]} * a[0]; std::uint64_t r0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r1; r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[1]} * a[1] + r2; r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r3; r3 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[2]} * a[2] + r4; r4 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r5; r5 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[3]} * a[3] + r6; r6 = static_cast<std::uint64_t>(c); c >>= 64;
    r7 += static_cast<std::uint64_t>(c);

    c = u128{r0} + u128{r4} * 38ULL; r0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{r1} + u128{r5} * 38ULL; r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{r2} + u128{r6} * 38ULL; r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{r3} + u128{r7} * 38ULL; r3 = static_cast<std::uint64_t>(c);
    const std::uint64_t top = static_cast<std::uint64_t>(c >> 64) * 38ULL;

    c = u128{r0} + top; r0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r1;            r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r2;            r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r3;            r3 = static_cast<std::uint64_t>(c);
    r0 += static_cast<std::uint64_t>(c >> 64) * 38ULL;
    out = {r0, r1, r2, r3};
#endif
}

inline void fe_sqn(Fe25519& out, const Fe25519& a, std::uint64_t count) noexcept {
#if defined(__aarch64__)
    fsus_fe25519_sqn_arm64(out.data(), a.data(), count);
#else
    Fe25519 tmp = a;
    for (std::uint64_t i = 0; i < count; ++i) fe_sq(tmp, tmp);
    out = tmp;
#endif
}

inline void fe_sq2(Fe25519& out, const Fe25519& a) noexcept {
    fe_sq(out, a);
    fe_add(out, out, out);
}

[[maybe_unused]] inline void fe_mul_a24(Fe25519& out, const Fe25519& a) noexcept {
    __extension__ using u128 = unsigned __int128;
    constexpr std::uint64_t kA24 = 121665ULL;
    u128 c = u128{a[0]} * kA24; std::uint64_t r0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[1]} * kA24;     std::uint64_t r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[2]} * kA24;     std::uint64_t r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += u128{a[3]} * kA24;     std::uint64_t r3 = static_cast<std::uint64_t>(c);
    const std::uint64_t top = static_cast<std::uint64_t>(c >> 64) * 38ULL;
    c = u128{r0} + top; r0 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r1;            r1 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r2;            r2 = static_cast<std::uint64_t>(c); c >>= 64;
    c += r3;            r3 = static_cast<std::uint64_t>(c);
    r0 += static_cast<std::uint64_t>(c >> 64) * 38ULL;
    out = {r0, r1, r2, r3};
}

inline void fe_cswap(Fe25519& a, Fe25519& b, std::uint64_t swap) noexcept {
    const std::uint64_t mask = hide_ct_mask(0ULL - (swap & 1ULL));
    for (std::size_t i = 0; i < 4; ++i) {
        const std::uint64_t t = mask & (a[i] ^ b[i]);
        a[i] ^= t;
        b[i] ^= t;
    }
}

inline void fe_cmov(Fe25519& dst, const Fe25519& src, std::uint64_t cond) noexcept {
    const std::uint64_t mask = hide_ct_mask(0ULL - (cond & 1ULL));
    for (std::size_t i = 0; i < 4; ++i) dst[i] ^= mask & (dst[i] ^ src[i]);
}

// Constant-time canonical reduction from [0, 2^256 - 1] -> [0, 2^255 - 20]
[[nodiscard]] inline U256 fe_to_u256_canon(Fe25519 h) noexcept {
    __extension__ using u128 = unsigned __int128;
    const std::uint64_t top = h[3] >> 63;
    h[3] &= (1ULL << 63) - 1ULL;
    u128 s = u128{h[0]} + top * 19ULL; h[0] = static_cast<std::uint64_t>(s); s >>= 64;
    s += h[1];                         h[1] = static_cast<std::uint64_t>(s); s >>= 64;
    s += h[2];                         h[2] = static_cast<std::uint64_t>(s); s >>= 64;
    h[3] += static_cast<std::uint64_t>(s);
    // Now h <= (2^255 - 1) + 19 = p + 37 < 2*p; single branchless cond-sub p brings h into [0, p - 1].
    u128 d = u128{h[0]} - kP25519[0];      const std::uint64_t d0 = static_cast<std::uint64_t>(d); std::uint64_t bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{h[1]} - kP25519[1] - bw;      const std::uint64_t d1 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{h[2]} - kP25519[2] - bw;      const std::uint64_t d2 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    d = u128{h[3]} - kP25519[3] - bw;      const std::uint64_t d3 = static_cast<std::uint64_t>(d); bw = static_cast<std::uint64_t>(d >> 127);
    const std::uint64_t mask = hide_ct_mask(0ULL - (1ULL - bw));
    return {
        (d0 & mask) | (h[0] & ~mask),
        (d1 & mask) | (h[1] & ~mask),
        (d2 & mask) | (h[2] & ~mask),
        (d3 & mask) | (h[3] & ~mask),
    };
}

// Constant-time GF(2^255 - 19) inversion via 744-step Bernstein-Yang SafeGCD!
inline void fe_invert(Fe25519& out, const Fe25519& z) noexcept {
    out = u256_inv_mod_safegcd_ct(fe_to_u256_canon(z), kS62P25519, kInv62P25519, U256{1, 0, 0, 0});
}

inline void fe_pow22523(Fe25519& out, const Fe25519& z) noexcept {
    Fe25519 z2{}, z9{}, z11{}, t0{}, t1{}, t2{}, t3{}, t4{};
    fe_sq(z2, z);
    fe_sqn(t0, z2, 2);
    fe_mul(z9, t0, z);
    fe_mul(z11, z9, z2);
    fe_sq(t0, z11);
    fe_mul(t0, t0, z9);            // 2^5 - 1
    fe_sqn(t1, t0, 5);
    fe_mul(t1, t1, t0);            // 2^10 - 1
    fe_sqn(t2, t1, 10);
    fe_mul(t2, t2, t1);            // 2^20 - 1
    fe_sqn(t3, t2, 20);
    fe_mul(t2, t3, t2);            // 2^40 - 1
    fe_sqn(t2, t2, 10);
    fe_mul(t1, t2, t1);            // 2^50 - 1
    fe_sqn(t2, t1, 50);
    fe_mul(t2, t2, t1);            // 2^100 - 1
    fe_sqn(t3, t2, 100);
    fe_mul(t4, t3, t2);            // 2^200 - 1
    fe_sqn(t4, t4, 50);
    fe_mul(t4, t4, t1);            // 2^250 - 1
    fe_sqn(t4, t4, 2);
    fe_mul(out, t4, z);            // 2^252 - 3 = (p - 5) / 8
}

inline Fe25519 fe_from_bytes(std::span<const std::uint8_t, 32> in) noexcept {
    return Fe25519{
        read_u64_le(in.data() + 0),
        read_u64_le(in.data() + 8),
        read_u64_le(in.data() + 16),
        read_u64_le(in.data() + 24) & ((1ULL << 63) - 1ULL), // RFC 7748 §5 / RFC 8032: clear MSB
    };
}

inline std::array<std::uint8_t, 32> fe_to_bytes(Fe25519 h) noexcept {
    const U256 c = fe_to_u256_canon(h);
    std::array<std::uint8_t, 32> out{};
    write_u64_le(out.data() + 0,  c[0]);
    write_u64_le(out.data() + 8,  c[1]);
    write_u64_le(out.data() + 16, c[2]);
    write_u64_le(out.data() + 24, c[3]);
    return out;
}

// ============================================================================
// Constant-Time Stack Ed25519 (RFC 8032, Ref10 Extended Coordinates + Radix-16 Comb)
// ============================================================================
struct GeP2 { Fe25519 X, Y, Z; };
struct GeP3 { Fe25519 X, Y, Z, T; };
struct GeP1P1 { Fe25519 X, Y, Z, T; };
struct GePrecomp { Fe25519 yplusx, yminusx, xy2d; };
struct GeCached { Fe25519 YplusX, YminusX, Z, T2d; };

inline void ge_p1p1_to_p2(GeP2& r, const GeP1P1& p) noexcept {
    fe_mul(r.X, p.X, p.T);
    fe_mul(r.Y, p.Y, p.Z);
    fe_mul(r.Z, p.Z, p.T);
}

inline void ge_p1p1_to_p3(GeP3& r, const GeP1P1& p) noexcept {
    fe_mul(r.X, p.X, p.T);
    fe_mul(r.Y, p.Y, p.Z);
    fe_mul(r.Z, p.Z, p.T);
    fe_mul(r.T, p.X, p.Y);
}

inline void ge_p3_to_cached(GeCached& r, const GeP3& p) noexcept {
    fe_add(r.YplusX, p.Y, p.X);
    fe_sub(r.YminusX, p.Y, p.X);
    r.Z = p.Z;
    fe_mul(r.T2d, p.T, kEd2D);
}

inline void ge_p2_dbl(GeP1P1& r, const GeP2& p) noexcept {
    Fe25519 XX{}, YY{}, B{}, A{}, AA{};
    fe_sq(XX, p.X);
    fe_sq(YY, p.Y);
    fe_sq2(B, p.Z);
    fe_add_nc(A, p.X, p.Y);
    fe_sq(AA, A);
    fe_add(r.Y, YY, XX);
    fe_sub(r.Z, YY, XX);
    fe_sub_nc(r.X, AA, r.Y);
    fe_sub_nc(r.T, B, r.Z);
}

inline void ge_madd(GeP1P1& r, const GeP3& p, const GePrecomp& q) noexcept {
    Fe25519 t0{}, t1{}, A{}, B{}, C{}, D{};
    fe_add_nc(t0, p.Y, p.X);
    fe_sub_nc(t1, p.Y, p.X);
    fe_mul(A, t0, q.yplusx);
    fe_mul(B, t1, q.yminusx);
    fe_mul(C, q.xy2d, p.T);
    fe_add_nc(D, p.Z, p.Z);
    fe_sub_nc(r.X, A, B);
    fe_add_nc(r.Y, A, B);
    fe_add_nc(r.Z, D, C);
    fe_sub_nc(r.T, D, C);
}

inline void ge_msub(GeP1P1& r, const GeP3& p, const GePrecomp& q) noexcept {
    Fe25519 t0{}, t1{}, A{}, B{}, C{}, D{};
    fe_add_nc(t0, p.Y, p.X);
    fe_sub_nc(t1, p.Y, p.X);
    fe_mul(A, t0, q.yminusx);
    fe_mul(B, t1, q.yplusx);
    fe_mul(C, q.xy2d, p.T);
    fe_add_nc(D, p.Z, p.Z);
    fe_sub_nc(r.X, A, B);
    fe_add_nc(r.Y, A, B);
    fe_sub_nc(r.Z, D, C);
    fe_add_nc(r.T, D, C);
}

inline void ge_add(GeP1P1& r, const GeP3& p, const GeCached& q) noexcept {
    Fe25519 t0{}, t1{}, A{}, B{}, C{}, D{};
    fe_add_nc(t0, p.Y, p.X);
    fe_sub_nc(t1, p.Y, p.X);
    fe_mul(A, t0, q.YplusX);
    fe_mul(B, t1, q.YminusX);
    fe_mul(C, q.T2d, p.T);
    fe_mul(D, p.Z, q.Z);
    fe_add_nc(D, D, D);
    fe_sub_nc(r.X, A, B);
    fe_add_nc(r.Y, A, B);
    fe_add_nc(r.Z, D, C);
    fe_sub_nc(r.T, D, C);
}

inline void ge_sub(GeP1P1& r, const GeP3& p, const GeCached& q) noexcept {
    Fe25519 t0{}, t1{}, A{}, B{}, C{}, D{};
    fe_add_nc(t0, p.Y, p.X);
    fe_sub_nc(t1, p.Y, p.X);
    fe_mul(A, t0, q.YminusX);
    fe_mul(B, t1, q.YplusX);
    fe_mul(C, q.T2d, p.T);
    fe_mul(D, p.Z, q.Z);
    fe_add_nc(D, D, D);
    fe_sub_nc(r.X, A, B);
    fe_add_nc(r.Y, A, B);
    fe_sub_nc(r.Z, D, C);
    fe_add_nc(r.T, D, C);
}

struct Ed25519BaseTable {
    std::array<std::array<GePrecomp, 16>, 51> win{}; // win[i][j-1] = j * 32^i * B (5-bit signed Booth!)
    GePrecomp top_carry{};                           // 2^255 * B
    std::array<GePrecomp, 64> wnaf_b{};              // [1, 3, ..., 127] * B (w=8 wNAF)

    static const Ed25519BaseTable& instance() noexcept {
        static const Ed25519BaseTable tbl = [] {
            Ed25519BaseTable out{};
            constexpr std::size_t kTotal = 51 * 16 + 1 + 64;
            std::vector<GeP3> pts(kTotal);
            GeP3 base{kEdBx, kEdBy, kFeOne, kEdBt};
            std::size_t idx = 0;
            for (std::size_t i = 0; i < 51; ++i) {
                GeCached base_c{};
                ge_p3_to_cached(base_c, base);
                GeP3 acc = base;
                for (std::size_t j = 0; j < 16; ++j) {
                    pts[idx++] = acc;
                    if (j + 1 < 16) {
                        GeP1P1 t{};
                        ge_add(t, acc, base_c);
                        ge_p1p1_to_p3(acc, t);
                    }
                }
                for (int d = 0; d < 5; ++d) {
                    GeP1P1 t{};
                    ge_p2_dbl(t, GeP2{base.X, base.Y, base.Z});
                    ge_p1p1_to_p3(base, t);
                }
            }
            pts[idx++] = base; // 2^255 * B
            GeP3 b1{kEdBx, kEdBy, kFeOne, kEdBt};
            GeP1P1 t2{};
            ge_p2_dbl(t2, GeP2{b1.X, b1.Y, b1.Z});
            GeP3 b2{};
            ge_p1p1_to_p3(b2, t2);
            GeCached b2_c{};
            ge_p3_to_cached(b2_c, b2);
            GeP3 cur = b1;
            for (std::size_t j = 0; j < 64; ++j) {
                pts[idx++] = cur;
                if (j + 1 < 64) {
                    GeP1P1 t{};
                    ge_add(t, cur, b2_c);
                    ge_p1p1_to_p3(cur, t);
                }
            }
            // Montgomery batch inversion on pts[0..kTotal-1].Z
            std::vector<Fe25519> prefix(kTotal);
            prefix[0] = pts[0].Z;
            for (std::size_t i = 1; i < kTotal; ++i) fe_mul(prefix[i], prefix[i - 1], pts[i].Z);
            Fe25519 inv_all{};
            fe_invert(inv_all, prefix[kTotal - 1]);
            std::vector<GePrecomp> pre(kTotal);
            for (std::size_t i = kTotal; i-- > 0;) {
                Fe25519 z_inv{};
                if (i == 0) z_inv = inv_all;
                else fe_mul(z_inv, inv_all, prefix[i - 1]);
                fe_mul(inv_all, inv_all, pts[i].Z);
                Fe25519 x{}, y{}, xy{};
                fe_mul(x, pts[i].X, z_inv);
                fe_mul(y, pts[i].Y, z_inv);
                fe_add(pre[i].yplusx, y, x);
                fe_sub(pre[i].yminusx, y, x);
                fe_mul(xy, x, y);
                fe_mul(pre[i].xy2d, xy, kEd2D);
            }
            idx = 0;
            for (std::size_t i = 0; i < 51; ++i) {
                for (std::size_t j = 0; j < 16; ++j) out.win[i][j] = pre[idx++];
            }
            out.top_carry = pre[idx++];
            for (std::size_t j = 0; j < 64; ++j) out.wnaf_b[j] = pre[idx++];
            return out;
        }();
        return tbl;
    }
};

// Constant-time fixed-base scalar mul s * B (requires s < 2^255; 51-window 5-bit signed Booth, 0 doublings!)
[[nodiscard]] inline GeP3 ed_scalarmult_base_ct(std::span<const std::uint8_t, 32> s_le) noexcept {
    const auto& tbl = Ed25519BaseTable::instance();
    const std::uint64_t sw[4] = {
        read_u64_le(s_le.data() + 0),
        read_u64_le(s_le.data() + 8),
        read_u64_le(s_le.data() + 16),
        read_u64_le(s_le.data() + 24),
    };

    auto select_ct = [&](std::size_t pos, std::uint32_t abs_b, std::uint64_t neg) noexcept -> GePrecomp {
        GePrecomp q{kFeOne, kFeOne, kFeZero};
#if defined(__aarch64__) || defined(__ARM_NEON)
        uint64x2_t yp0 = vld1q_u64(q.yplusx.data() + 0), yp1 = vld1q_u64(q.yplusx.data() + 2);
        uint64x2_t ym0 = vld1q_u64(q.yminusx.data() + 0), ym1 = vld1q_u64(q.yminusx.data() + 2);
        uint64x2_t xy0 = vld1q_u64(q.xy2d.data() + 0), xy1 = vld1q_u64(q.xy2d.data() + 2);
        for (std::size_t j = 0; j < 16; ++j) {
            const uint64x2_t mv = vdupq_n_u64(hide_ct_mask(0ULL - static_cast<std::uint64_t>(abs_b == static_cast<std::uint32_t>(j + 1))));
            const GePrecomp& e = tbl.win[pos][j];
            yp0 = vbslq_u64(mv, vld1q_u64(e.yplusx.data() + 0), yp0);
            yp1 = vbslq_u64(mv, vld1q_u64(e.yplusx.data() + 2), yp1);
            ym0 = vbslq_u64(mv, vld1q_u64(e.yminusx.data() + 0), ym0);
            ym1 = vbslq_u64(mv, vld1q_u64(e.yminusx.data() + 2), ym1);
            xy0 = vbslq_u64(mv, vld1q_u64(e.xy2d.data() + 0), xy0);
            xy1 = vbslq_u64(mv, vld1q_u64(e.xy2d.data() + 2), xy1);
        }
        vst1q_u64(q.yplusx.data() + 0, yp0); vst1q_u64(q.yplusx.data() + 2, yp1);
        vst1q_u64(q.yminusx.data() + 0, ym0); vst1q_u64(q.yminusx.data() + 2, ym1);
        vst1q_u64(q.xy2d.data() + 0, xy0); vst1q_u64(q.xy2d.data() + 2, xy1);
#elif defined(__x86_64__) || defined(_M_X64)
        __m128i yp0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.yplusx.data() + 0));
        __m128i yp1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.yplusx.data() + 2));
        __m128i ym0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.yminusx.data() + 0));
        __m128i ym1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.yminusx.data() + 2));
        __m128i xy0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.xy2d.data() + 0));
        __m128i xy1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q.xy2d.data() + 2));
        for (std::size_t j = 0; j < 16; ++j) {
            const std::uint64_t m64 = hide_ct_mask(0ULL - static_cast<std::uint64_t>(abs_b == static_cast<std::uint32_t>(j + 1)));
            const __m128i mv = _mm_set1_epi64x(static_cast<std::int64_t>(m64));
            const GePrecomp& e = tbl.win[pos][j];
            auto sel128 = [&](__m128i cur, const std::uint64_t* src) noexcept -> __m128i {
                return _mm_or_si128(_mm_and_si128(mv, _mm_loadu_si128(reinterpret_cast<const __m128i*>(src))), _mm_andnot_si128(mv, cur));
            };
            yp0 = sel128(yp0, e.yplusx.data() + 0); yp1 = sel128(yp1, e.yplusx.data() + 2);
            ym0 = sel128(ym0, e.yminusx.data() + 0); ym1 = sel128(ym1, e.yminusx.data() + 2);
            xy0 = sel128(xy0, e.xy2d.data() + 0); xy1 = sel128(xy1, e.xy2d.data() + 2);
        }
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q.yplusx.data() + 0), yp0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q.yplusx.data() + 2), yp1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q.yminusx.data() + 0), ym0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q.yminusx.data() + 2), ym1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q.xy2d.data() + 0), xy0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(q.xy2d.data() + 2), xy1);
#else
        for (std::size_t j = 0; j < 16; ++j) {
            const std::uint64_t eq = (abs_b == static_cast<std::uint32_t>(j + 1)) ? 1ULL : 0ULL;
            fe_cmov(q.yplusx, tbl.win[pos][j].yplusx, eq);
            fe_cmov(q.yminusx, tbl.win[pos][j].yminusx, eq);
            fe_cmov(q.xy2d, tbl.win[pos][j].xy2d, eq);
        }
#endif
        fe_cswap(q.yplusx, q.yminusx, neg);
        Fe25519 neg_xy2d{};
        fe_neg(neg_xy2d, q.xy2d);
        fe_cmov(q.xy2d, neg_xy2d, neg);
        return q;
    };

    GeP3 h{kFeZero, kFeOne, kFeOne, kFeZero};
    GeP1P1 r{};
    std::uint32_t carry = 0;
    for (std::size_t w = 0; w < 51; ++w) {
        const std::size_t bit = w * 5;
        const std::size_t wi = bit >> 6;
        const std::size_t bi = bit & 63u;
        std::uint64_t raw = sw[wi] >> bi;
        if (bi > 59 && wi + 1 < 4) raw |= sw[wi + 1] << (64u - bi);
        const std::uint32_t val = static_cast<std::uint32_t>(raw & 31ULL) + carry;
        const std::uint32_t neg = (val > 16u) ? 1u : 0u;
        carry = neg;
        const std::uint32_t abs_d = neg ? (32u - val) : val;
        const GePrecomp q = select_ct(w, abs_d, neg);
        ge_madd(r, h, q);
        ge_p1p1_to_p3(h, r);
    }
    GePrecomp q_top{kFeOne, kFeOne, kFeZero};
    fe_cmov(q_top.yplusx, tbl.top_carry.yplusx, carry);
    fe_cmov(q_top.yminusx, tbl.top_carry.yminusx, carry);
    fe_cmov(q_top.xy2d, tbl.top_carry.xy2d, carry);
    ge_madd(r, h, q_top);
    ge_p1p1_to_p3(h, r);
    return h;
}

[[nodiscard]] inline std::array<std::uint8_t, 32> ed_encode_xy_with_zinv(
    const Fe25519& X, const Fe25519& Y, const Fe25519& z_inv) noexcept {
    Fe25519 x{}, y{};
    fe_mul(x, X, z_inv);
    fe_mul(y, Y, z_inv);
    auto out = fe_to_bytes(y);
    const auto xb = fe_to_bytes(x);
    out[31] |= static_cast<std::uint8_t>((xb[0] & 1u) << 7);
    return out;
}

[[nodiscard]] inline std::array<std::uint8_t, 32> ed_encode_point_with_zinv(const GeP3& P, const Fe25519& z_inv) noexcept {
    return ed_encode_xy_with_zinv(P.X, P.Y, z_inv);
}

[[nodiscard]] inline std::array<std::uint8_t, 32> ed_encode_point(const GeP3& P) noexcept {
    Fe25519 z_inv{};
    fe_invert(z_inv, P.Z);
    return ed_encode_point_with_zinv(P, z_inv);
}

[[nodiscard]] inline std::optional<GeP3> ed_decode_point(std::span<const std::uint8_t, 32> enc) noexcept {
    // Strict RFC 8032 canonical y < 2^255 - 19 check
    std::array<std::uint8_t, 32> y_le{};
    std::memcpy(y_le.data(), enc.data(), 32);
    const bool x_sign = (y_le[31] & 0x80u) != 0;
    y_le[31] &= 0x7Fu;
    if (u256_cmp(u256_from_le(y_le), kP25519) >= 0) return std::nullopt;

    const Fe25519 y = fe_from_bytes(y_le);
    Fe25519 y2{}, u{}, v{}, v3{}, v7{}, uv7{}, pow_r{}, x{}, vx2{}, check{};
    fe_sq(y2, y);
    fe_sub(u, y2, kFeOne);         // u = y^2 - 1
    fe_mul(v, y2, kEdD);
    fe_add(v, v, kFeOne);          // v = d*y^2 + 1
    fe_sq(v3, v);
    fe_mul(v3, v3, v);             // v^3
    fe_sq(v7, v3);
    fe_mul(v7, v7, v);             // v^7
    fe_mul(uv7, u, v7);
    fe_pow22523(pow_r, uv7);       // (u * v^7)^((p - 5) / 8)
    fe_mul(x, u, v3);
    fe_mul(x, x, pow_r);           // candidate x = u * v^3 * (u * v^7)^((p-5)/8)

    fe_sq(vx2, x);
    fe_mul(vx2, vx2, v);           // v * x^2
    fe_sub(check, vx2, u);
    const auto c1 = fe_to_bytes(check);
    std::uint8_t nz1 = 0;
    for (std::uint8_t b : c1) nz1 |= b;
    if (nz1 != 0) {
        fe_add(check, vx2, u);
        const auto c2 = fe_to_bytes(check);
        std::uint8_t nz2 = 0;
        for (std::uint8_t b : c2) nz2 |= b;
        if (nz2 != 0) return std::nullopt;
        fe_mul(x, x, kEdSqrtM1);
    }

    const auto xb = fe_to_bytes(x);
    std::uint8_t x_nz = 0;
    for (std::uint8_t b : xb) x_nz |= b;
    if (x_nz == 0 && x_sign) return std::nullopt;
    if (((xb[0] & 1u) != 0) != x_sign) fe_neg(x, x);

    GeP3 out{};
    out.X = x;
    out.Y = y;
    out.Z = kFeOne;
    fe_mul(out.T, x, y);
    return out;
}

// Fast 512-bit LE -> 256-bit mod L reduction via 2 Montgomery multiplications
[[nodiscard]] inline U256 ed_sc_reduce_512(std::span<const std::uint8_t, 64> bytes_le) noexcept {
    const U256 lo = u256_from_le(std::span<const std::uint8_t, 32>(bytes_le.data(), 32));
    const U256 hi = u256_from_le(std::span<const std::uint8_t, 32>(bytes_le.data() + 32, 32));
    const U256 t1 = u256_mont_mul_mod(lo, kEdLR2Mont, kEdL, kEdL0Inv);
    const U256 t2 = u256_mont_mul_mod(hi, kEdLR3Mont, kEdL, kEdL0Inv);
    const U256 sum = u256_add_mod(t1, t2, kEdL);
    return u256_mont_mul_mod(sum, U256{1, 0, 0, 0}, kEdL, kEdL0Inv);
}

// Public-input Shamir w=5 wNAF double scalar mult: s*B - k*A
[[nodiscard]] inline GeP2 ed_double_scalarmult_sub_vartime(
    const U256& s, const U256& k, const GeP3& A) noexcept {
    const auto& tbl = Ed25519BaseTable::instance();
    // Precompute [1, 3, 5, 7, 9, 11, 13, 15] * A in GeCached
    std::array<GeCached, 8> a_odd{};
    ge_p3_to_cached(a_odd[0], A);
    GeP1P1 t{};
    ge_p2_dbl(t, GeP2{A.X, A.Y, A.Z});
    GeP3 a2{};
    ge_p1p1_to_p3(a2, t);
    GeCached a2_c{};
    ge_p3_to_cached(a2_c, a2);
    GeP3 cur = A;
    for (std::size_t j = 1; j < 8; ++j) {
        ge_add(t, cur, a2_c);
        ge_p1p1_to_p3(cur, t);
        ge_p3_to_cached(a_odd[j], cur);
    }

    std::array<std::int8_t, 257> nafs{}, nafk{};
    u256_wnaf<8>(s, nafs);
    u256_wnaf<5>(k, nafk);
    int top = 256;
    while (top >= 0 && nafs[static_cast<std::size_t>(top)] == 0 && nafk[static_cast<std::size_t>(top)] == 0) --top;

    GeP2 R{kFeZero, kFeOne, kFeOne};
    for (int i = top; i >= 0; --i) {
        ge_p2_dbl(t, R);
        const int ds = nafs[static_cast<std::size_t>(i)];
        const int dk = nafk[static_cast<std::size_t>(i)];
        if (ds == 0 && dk == 0) {
            ge_p1p1_to_p2(R, t);
            continue;
        }
        GeP3 R3{};
        ge_p1p1_to_p3(R3, t);
        if (ds != 0) {
            if (ds > 0) ge_madd(t, R3, tbl.wnaf_b[static_cast<std::size_t>(ds >> 1)]);
            else        ge_msub(t, R3, tbl.wnaf_b[static_cast<std::size_t>((-ds) >> 1)]);
            if (dk != 0) ge_p1p1_to_p3(R3, t);
        }
        if (dk != 0) {
            // Subtract k*A: positive dk -> ge_sub, negative dk -> ge_add
            if (dk > 0) ge_sub(t, R3, a_odd[static_cast<std::size_t>(dk >> 1)]);
            else        ge_add(t, R3, a_odd[static_cast<std::size_t>((-dk) >> 1)]);
        }
        ge_p1p1_to_p2(R, t);
    }
    return R;
}

} // namespace

std::array<std::uint8_t, 32> ed25519_public_from_seed(std::span<const std::uint8_t, 32> seed) {
    auto h = Sha512::hash(seed);
    h[0] &= 248u;
    h[31] &= 127u;
    h[31] |= 64u;
    return ed_encode_point(ed_scalarmult_base_ct(std::span<const std::uint8_t, 32>(h.data(), 32)));
}

std::array<std::uint8_t, 64> ed25519_sign(
    std::span<const std::uint8_t, 32> seed,
    std::span<const std::uint8_t> message) {
    auto h = Sha512::hash(seed);
    h[0] &= 248u;
    h[31] &= 127u;
    h[31] |= 64u;
    const auto a_span = std::span<const std::uint8_t, 32>(h.data(), 32);

    // Public-only 4-slot A_enc cache keyed by one-way SHA-256(a_clamped || domain):
    // stores ZERO secret key material, cuts steady-state Ed25519 signing nearly 2x!
    struct EdPkCacheSlot {
        bool valid = false;
        std::array<std::uint8_t, 32> key_tag{};
        std::array<std::uint8_t, 32> pub_enc{};
    };
    struct EdPkCache {
        std::array<EdPkCacheSlot, 4> slots{};
        std::size_t next = 0;
    };
    thread_local EdPkCache pk_cache{};
    std::array<std::uint8_t, 32> key_tag{};
    {
        Sha256 th;
        th.update(a_span);
        static constexpr std::uint8_t kDom[12] = {'f','s','u','s','-','e','d','2','5','5','1','9'};
        th.update(kDom);
        key_tag = th.finalize();
    }
    std::array<std::uint8_t, 32> A_enc{};
    bool pk_hit = false;
    for (const auto& s : pk_cache.slots) {
        if (s.valid && sec::ct_equal(s.key_tag, key_tag)) {
            A_enc = s.pub_enc;
            pk_hit = true;
        }
    }

    Sha512 rh;
    rh.update(std::span<const std::uint8_t>(h.data() + 32, 32));
    rh.update(message);
    const auto r_digest = rh.finalize();
    const U256 r = ed_sc_reduce_512(r_digest);
    const auto r_le = u256_to_le(r);
    const GeP3 R_pt = ed_scalarmult_base_ct(r_le);

    std::array<std::uint8_t, 32> R_enc{};
    if (pk_hit) [[likely]] {
        R_enc = ed_encode_point(R_pt);
    } else {
        const GeP3 A_pt = ed_scalarmult_base_ct(a_span);
        // Montgomery batch inversion for (A_pt.Z, R_pt.Z): 1 fe_invert + 3 fe_mul instead of 2 fe_inverts!
        Fe25519 z_prod{}, z_inv_prod{}, A_zinv{}, R_zinv{};
        fe_mul(z_prod, A_pt.Z, R_pt.Z);
        fe_invert(z_inv_prod, z_prod);
        fe_mul(A_zinv, z_inv_prod, R_pt.Z);
        fe_mul(R_zinv, z_inv_prod, A_pt.Z);
        A_enc = ed_encode_point_with_zinv(A_pt, A_zinv);
        R_enc = ed_encode_point_with_zinv(R_pt, R_zinv);
        auto& slot = pk_cache.slots[pk_cache.next];
        slot.key_tag = key_tag;
        slot.pub_enc = A_enc;
        slot.valid = true;
        pk_cache.next = (pk_cache.next + 1) & 3uz;
    }

    Sha512 kh;
    kh.update(R_enc);
    kh.update(A_enc);
    kh.update(message);
    const U256 k = ed_sc_reduce_512(kh.finalize());

    // S = (r + k * a) mod L using stack Montgomery mod L (a < 2^255 < 2^256, k < L)
    const U256 a_u256 = u256_from_le(a_span);
    const U256 a_m = u256_mont_mul_mod(a_u256, kEdLR2Mont, kEdL, kEdL0Inv);
    const U256 ka = u256_mont_mul_mod(k, a_m, kEdL, kEdL0Inv);
    const U256 S = u256_add_mod(r, ka, kEdL);

    const auto s_le = u256_to_le(S);
    sec::secure_zero(h);
    std::array<std::uint8_t, 64> sig{};
    std::memcpy(sig.data(), R_enc.data(), 32);
    std::memcpy(sig.data() + 32, s_le.data(), 32);
    return sig;
}

bool ed25519_verify(
    std::span<const std::uint8_t, 32> public_key,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t, 64> signature) {
    const U256 S = u256_from_le(std::span<const std::uint8_t, 32>(signature.data() + 32, 32));
    if (u256_cmp(S, kEdL) >= 0) return false;

    const auto A = ed_decode_point(public_key);
    if (!A) return false;

    Sha512 kh;
    kh.update(signature.subspan(0, 32));
    kh.update(public_key);
    kh.update(message);
    const U256 k = ed_sc_reduce_512(kh.finalize());

    // RFC 8032 §5.1.7 canonical verification without decoding R (saves full 254-sqr fe_pow22523!):
    // Compute P = S*B - k*A, encode P via fast public-input SafeGCD inversion, compare against R bytes.
    const GeP2 P = ed_double_scalarmult_sub_vartime(S, k, *A);
    const U256 pz_canon = fe_to_u256_canon(P.Z);
    if (u256_is_zero(pz_canon)) return false;
    const U256 z_inv = u256_inv_mod_safegcd_vartime(pz_canon, kS62P25519, kInv62P25519, U256{1, 0, 0, 0});
    const auto P_enc = ed_encode_xy_with_zinv(P.X, P.Y, z_inv);
    return std::memcmp(P_enc.data(), signature.data(), 32) == 0;
}

// ============================================================================
// Constant-Time X25519 (RFC 7748, radix-2^64 Montgomery ladder) & P-256 ECDHE
// ============================================================================
namespace {

std::array<std::uint8_t, 32> x25519_scalarmult(
    std::span<const std::uint8_t, 32> scalar_in,
    std::span<const std::uint8_t, 32> u_in) noexcept {
    const Fe25519 x1 = fe_from_bytes(u_in);
    Fe25519 x2{}, z2{};
#if defined(__aarch64__)
    fsus_x25519_ladder_arm64(x2.data(), z2.data(), scalar_in.data(), x1.data());
#else
    std::array<std::uint8_t, 32> k{};
    std::memcpy(k.data(), scalar_in.data(), 32);
    k[0] &= 248u;
    k[31] &= 127u;
    k[31] |= 64u;

    x2 = kFeOne;
    z2 = kFeZero;
    Fe25519 x3 = x1;
    Fe25519 z3 = kFeOne;

    std::uint64_t swap = 0;
    Fe25519 a{}, aa{}, b{}, bb{}, e{}, c{}, d{}, da{}, cb{}, t0{}, t1{};
    for (int t = 254; t >= 0; --t) {
        const std::uint64_t kt = (k[static_cast<std::size_t>(t >> 3)] >> (t & 7)) & 1u;
        swap ^= kt;
        fe_cswap(x2, x3, swap);
        fe_cswap(z2, z3, swap);
        swap = kt;

        fe_add_nc(a, x2, z2);
        fe_sq(aa, a);
        fe_sub_nc(b, x2, z2);
        fe_sq(bb, b);
        fe_sub_nc(e, aa, bb);
        fe_add_nc(c, x3, z3);
        fe_sub_nc(d, x3, z3);
        fe_mul(da, d, a);
        fe_mul(cb, c, b);
        fe_add_nc(t0, da, cb);
        fe_sq(x3, t0);
        fe_sub_nc(t1, da, cb);
        fe_sq(t1, t1);
        fe_mul(z3, x1, t1);
        fe_mul(x2, aa, bb);
        fe_mul_a24(t0, e);
        fe_add_nc(t0, aa, t0);
        fe_mul(z2, e, t0);
    }
    fe_cswap(x2, x3, swap);
    fe_cswap(z2, z3, swap);
    sec::secure_zero(k);
#endif

    Fe25519 z2_inv{}, res{};
    fe_invert(z2_inv, z2);
    fe_mul(res, x2, z2_inv);
    return fe_to_bytes(res);
}

// Minimal ASN.1 DER encoder helpers for RFC 5280 self-signed X.509 v3 certificate generation
void der_append_len(std::vector<std::uint8_t>& out, std::size_t len) {
    if (len < 128) {
        out.push_back(static_cast<std::uint8_t>(len));
    } else if (len <= 0xFFu) {
        out.push_back(0x81u);
        out.push_back(static_cast<std::uint8_t>(len));
    } else {
        out.push_back(0x82u);
        out.push_back(static_cast<std::uint8_t>(len >> 8));
        out.push_back(static_cast<std::uint8_t>(len & 0xFFu));
    }
}

std::vector<std::uint8_t> der_wrap(std::uint8_t tag, std::span<const std::uint8_t> content) {
    std::vector<std::uint8_t> out;
    out.reserve(4 + content.size());
    out.push_back(tag);
    der_append_len(out, content.size());
    out.insert(out.end(), content.begin(), content.end());
    return out;
}

std::vector<std::uint8_t> der_concat(std::initializer_list<std::span<const std::uint8_t>> parts) {
    std::vector<std::uint8_t> out;
    for (auto p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
}

} // namespace

std::array<std::uint8_t, 32> x25519_public_from_private(std::span<const std::uint8_t, 32> private_key) noexcept {
    // Fixed-base X25519 keygen via precomputed Ed25519 5-bit Booth comb table (~360 fe_mul vs ~2295 ladder ops!)
    // followed by the RFC 7748 §4.1 birational Edwards->Montgomery map u = (1 + y)/(1 - y) = (Z + Y)/(Z - Y).
    std::array<std::uint8_t, 32> clamped{};
    std::memcpy(clamped.data(), private_key.data(), 32);
    clamped[0] &= 248u;
    clamped[31] = static_cast<std::uint8_t>((clamped[31] & 127u) | 64u);
    GeP3 pt = ed_scalarmult_base_ct(clamped);
    sec::secure_zero(clamped.data(), clamped.size());
    Fe25519 num{}, den{}, den_inv{}, u{};
    fe_add(num, pt.Z, pt.Y);
    fe_sub(den, pt.Z, pt.Y);
    fe_invert(den_inv, den);
    fe_mul(u, num, den_inv);
    auto out = fe_to_bytes(u);
    sec::secure_zero(&pt, sizeof(pt));
    return out;
}

std::optional<std::array<std::uint8_t, 32>> x25519_shared_secret(
    std::span<const std::uint8_t, 32> private_key,
    std::span<const std::uint8_t, 32> peer_public) noexcept {
    auto shared = x25519_scalarmult(private_key, peer_public);
    // RFC 7748 §6.1: Reject all-zero output (low-order peer public key) in constant time.
    volatile std::uint8_t acc = 0;
    for (std::uint8_t b : shared) acc = static_cast<std::uint8_t>(acc | b);
    if (acc == 0) return std::nullopt;
    return shared;
}

std::optional<std::array<std::uint8_t, 32>> p256_ecdhe_shared_secret(
    std::span<const std::uint8_t, 32> private_scalar,
    std::span<const std::uint8_t, 65> peer_uncompressed_public) {
    if (peer_uncompressed_public[0] != 0x04) return std::nullopt;
    U256 d = u256_from_be(private_scalar);
    if (u256_is_zero(d) || u256_cmp(d, kP256N) >= 0) {
        sec::secure_zero(&d, sizeof(d));
        return std::nullopt;
    }
    const U256 px = u256_from_be(std::span<const std::uint8_t, 32>(peer_uncompressed_public.data() + 1, 32));
    const U256 py = u256_from_be(std::span<const std::uint8_t, 32>(peer_uncompressed_public.data() + 33, 32));
    if (!p256_is_on_curve_u256(px, py)) {
        sec::secure_zero(&d, sizeof(d));
        return std::nullopt;
    }
    const P256Affine P{p256_to_mont(px), p256_to_mont(py)};
    P256Jac shared = p256_scalar_mul_ct(d, P);
    sec::secure_zero(&d, sizeof(d));
    if (u256_is_zero(shared.Z)) return std::nullopt;
    const U256 z_inv = p256_mont_inv(shared.Z);
    const U256 z_inv2 = p256_mont_sqr(z_inv);
    const U256 x_norm = p256_from_mont(p256_mont_mul(shared.X, z_inv2));
    sec::secure_zero(&shared, sizeof(shared));
    return u256_to_be(x_norm);
}

std::optional<std::vector<std::vector<std::uint8_t>>> load_pem_certificates(std::string_view pem) {
    constexpr std::string_view kBegin = "-----BEGIN CERTIFICATE-----";
    constexpr std::string_view kEnd = "-----END CERTIFICATE-----";
    std::vector<std::vector<std::uint8_t>> chain;
    std::size_t pos = 0;
    while (true) {
        const auto start = pem.find(kBegin, pos);
        if (start == std::string_view::npos) break;
        const auto body_start = start + kBegin.size();
        const auto stop = pem.find(kEnd, body_start);
        if (stop == std::string_view::npos) return std::nullopt;
        std::string b64;
        b64.reserve(stop - body_start);
        for (char ch : pem.substr(body_start, stop - body_start)) {
            if (ch != '\r' && ch != '\n' && ch != ' ' && ch != '\t') b64.push_back(ch);
        }
        auto der = base64_decode(b64, false, true);
        if (!der || der->size() < 16 || (*der)[0] != 0x30) return std::nullopt;
        chain.push_back(std::move(*der));
        pos = stop + kEnd.size();
        if (chain.size() > 8) return std::nullopt;
    }
    if (chain.empty()) return std::nullopt;
    return chain;
}

std::optional<std::array<std::uint8_t, 32>> load_tls_private_key(
    std::span<const std::uint8_t> pem_or_der,
    TlsKeyType& out_type) {
    std::vector<std::uint8_t> der;
    std::string_view sv(reinterpret_cast<const char*>(pem_or_der.data()), pem_or_der.size());
    if (sv.find("-----BEGIN") != std::string_view::npos) {
        std::string b64;
        std::size_t line_start = 0;
        while (line_start < sv.size()) {
            std::size_t nl = sv.find('\n', line_start);
            std::string_view line = (nl == std::string_view::npos) ? sv.substr(line_start) : sv.substr(line_start, nl - line_start);
            if (!line.empty() && line.back() == '\r') line.remove_suffix(1);
            if (!line.empty() && !line.starts_with("-----")) b64.append(line);
            if (nl == std::string_view::npos) break;
            line_start = nl + 1;
        }
        auto dec = base64_decode(b64, false, true);
        if (!dec) return std::nullopt;
        der = std::move(*dec);
    } else {
        der.assign(pem_or_der.begin(), pem_or_der.end());
    }

    // Check Ed25519 PKCS#8 (RFC 8410): OID 1.3.101.112 (06 03 2B 65 70) + OCTET STRING(04 22 04 20 <seed>)
    static constexpr std::array<std::uint8_t, 5> kEd25519Oid{0x06, 0x03, 0x2B, 0x65, 0x70};
    for (std::size_t i = 0; i + kEd25519Oid.size() + 36 <= der.size(); ++i) {
        if (std::memcmp(der.data() + i, kEd25519Oid.data(), kEd25519Oid.size()) == 0) {
            for (std::size_t j = i + kEd25519Oid.size(); j + 36 <= der.size(); ++j) {
                if (der[j] == 0x04 && der[j + 1] == 0x22 && der[j + 2] == 0x04 && der[j + 3] == 0x20) {
                    std::array<std::uint8_t, 32> seed{};
                    std::memcpy(seed.data(), der.data() + j + 4, 32);
                    out_type = TlsKeyType::Ed25519;
                    return seed;
                }
            }
        }
    }

    // Fallback to P-256 PKCS#8 / SEC1 private scalar
    if (auto scalar = p256_load_private_scalar(pem_or_der)) {
        out_type = TlsKeyType::P256;
        return scalar;
    }
    return std::nullopt;
}

std::vector<std::uint8_t> encode_tls13_certificate_message(
    std::span<const std::vector<std::uint8_t>> cert_chain_der) {
    std::size_t entries_len = 0;
    for (const auto& der : cert_chain_der) {
        entries_len += 3u + der.size() + 2u;
    }
    const std::size_t body_len = 1u + 3u + entries_len;
    std::vector<std::uint8_t> msg;
    msg.reserve(4u + body_len);
    msg.push_back(11u); // RFC 8446 HandshakeType::certificate
    msg.push_back(static_cast<std::uint8_t>((body_len >> 16) & 0xFFu));
    msg.push_back(static_cast<std::uint8_t>((body_len >> 8) & 0xFFu));
    msg.push_back(static_cast<std::uint8_t>(body_len & 0xFFu));
    msg.push_back(0x00u); // Empty certificate_request_context
    msg.push_back(static_cast<std::uint8_t>((entries_len >> 16) & 0xFFu));
    msg.push_back(static_cast<std::uint8_t>((entries_len >> 8) & 0xFFu));
    msg.push_back(static_cast<std::uint8_t>(entries_len & 0xFFu));
    for (const auto& der : cert_chain_der) {
        msg.push_back(static_cast<std::uint8_t>((der.size() >> 16) & 0xFFu));
        msg.push_back(static_cast<std::uint8_t>((der.size() >> 8) & 0xFFu));
        msg.push_back(static_cast<std::uint8_t>(der.size() & 0xFFu));
        msg.insert(msg.end(), der.begin(), der.end());
        msg.push_back(0x00u);
        msg.push_back(0x00u); // Empty per-certificate extensions
    }
    return msg;
}

std::optional<TlsIdentity> load_tls_identity_pem(
    std::string_view cert_pem,
    std::span<const std::uint8_t> key_pem_or_der) {
    auto certs = load_pem_certificates(cert_pem);
    if (!certs) return std::nullopt;
    TlsKeyType kt = TlsKeyType::P256;
    auto key = load_tls_private_key(key_pem_or_der, kt);
    if (!key) return std::nullopt;
    TlsIdentity id{};
    id.key_type = kt;
    id.private_key = *key;
    id.cert_chain_der = std::move(*certs);
    id.tls13_cert_handshake_msg = encode_tls13_certificate_message(id.cert_chain_der);
    return id;
}

std::string encode_der_cert_to_pem(std::span<const std::uint8_t> der) {
    const std::string b64 = base64_encode(der);
    std::string out = "-----BEGIN CERTIFICATE-----\n";
    for (std::size_t i = 0; i < b64.size(); i += 64) {
        out.append(b64.data() + i, std::min<std::size_t>(64, b64.size() - i));
        out.push_back('\n');
    }
    out += "-----END CERTIFICATE-----\n";
    return out;
}

TlsIdentity generate_self_signed_p256_identity(
    std::string_view common_name,
    std::span<const std::string_view> dns_sans,
    std::span<const std::array<std::uint8_t, 4>> ipv4_sans) {
    auto kp = p256_generate_keypair();

    // Version: [0] EXPLICIT INTEGER 2 (X.509 v3)
    const std::array<std::uint8_t, 3> v3_int{0x02, 0x01, 0x02};
    const auto version = der_wrap(0xA0u, v3_int);

    // Positive 16-byte random SerialNumber
    std::array<std::uint8_t, 16> serial_bytes{};
    fill_random(serial_bytes);
    serial_bytes[0] = static_cast<std::uint8_t>((serial_bytes[0] & 0x7Fu) | 0x40u);
    const auto serial = der_wrap(0x02u, serial_bytes);

    // SignatureAlgorithm: SEQUENCE { OID 1.2.840.10045.4.3.2 (ecdsa-with-SHA256) }
    static constexpr std::array<std::uint8_t, 10> kEcdsaSha256Oid{0x06, 0x08, 0x2A, 0x86, 0x48, 0xCE, 0x3D, 0x04, 0x03, 0x02};
    const auto sig_alg = der_wrap(0x30u, kEcdsaSha256Oid);

    // Name: SEQUENCE { SET { SEQUENCE { OID 2.5.4.3 (CN), UTF8String common_name } } }
    static constexpr std::array<std::uint8_t, 5> kCnOid{0x06, 0x03, 0x55, 0x04, 0x03};
    const std::string_view cn = common_name.empty() ? std::string_view("localhost") : common_name;
    const auto cn_str = der_wrap(0x0Cu, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(cn.data()), cn.size()));
    const auto atv = der_wrap(0x30u, der_concat({kCnOid, cn_str}));
    const auto rdn = der_wrap(0x31u, atv);
    const auto name = der_wrap(0x30u, rdn);

    // Validity: 2025-01-01 .. 2039-12-31 (UTCTime)
    constexpr std::string_view kNotBefore = "250101000000Z";
    constexpr std::string_view kNotAfter = "391231235959Z";
    const auto nb = der_wrap(0x17u, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(kNotBefore.data()), kNotBefore.size()));
    const auto na = der_wrap(0x17u, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(kNotAfter.data()), kNotAfter.size()));
    const auto validity = der_wrap(0x30u, der_concat({nb, na}));

    // Extensions [3]: BasicConstraints (CA:TRUE, critical), KeyUsage (digitalSignature|keyCertSign, critical),
    // ExtKeyUsage (serverAuth), SubjectAlternativeName (DNS + IPv4).
    static constexpr std::array<std::uint8_t, 3> kBoolTrue{0x01, 0x01, 0xFF};
    static constexpr std::array<std::uint8_t, 5> kBcOid{0x06, 0x03, 0x55, 0x1D, 0x13};
    const auto bc_val = der_wrap(0x04u, der_wrap(0x30u, kBoolTrue));
    const auto ext_bc = der_wrap(0x30u, der_concat({kBcOid, kBoolTrue, bc_val}));

    static constexpr std::array<std::uint8_t, 5> kKuOid{0x06, 0x03, 0x55, 0x1D, 0x0F};
    static constexpr std::array<std::uint8_t, 4> kKuBits{0x03, 0x02, 0x02, 0x84}; // digitalSignature(0) + keyCertSign(5)
    const auto ku_val = der_wrap(0x04u, kKuBits);
    const auto ext_ku = der_wrap(0x30u, der_concat({kKuOid, kBoolTrue, ku_val}));

    static constexpr std::array<std::uint8_t, 5> kEkuOid{0x06, 0x03, 0x55, 0x1D, 0x25};
    static constexpr std::array<std::uint8_t, 10> kServerAuthOid{0x06, 0x08, 0x2B, 0x06, 0x01, 0x05, 0x05, 0x07, 0x03, 0x01};
    const auto eku_val = der_wrap(0x04u, der_wrap(0x30u, kServerAuthOid));
    const auto ext_eku = der_wrap(0x30u, der_concat({kEkuOid, eku_val}));

    static constexpr std::array<std::uint8_t, 5> kSanOid{0x06, 0x03, 0x55, 0x1D, 0x11};
    std::vector<std::uint8_t> san_entries;
    if (dns_sans.empty() && ipv4_sans.empty()) {
        const std::string_view def_dns = "localhost";
        const auto d = der_wrap(0x82u, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(def_dns.data()), def_dns.size()));
        san_entries.insert(san_entries.end(), d.begin(), d.end());
        static constexpr std::array<std::uint8_t, 4> kLoopback4{127, 0, 0, 1};
        const auto ip = der_wrap(0x87u, kLoopback4);
        san_entries.insert(san_entries.end(), ip.begin(), ip.end());
    } else {
        for (std::string_view dns : dns_sans) {
            const auto d = der_wrap(0x82u, std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(dns.data()), dns.size()));
            san_entries.insert(san_entries.end(), d.begin(), d.end());
        }
        for (const auto& ip4 : ipv4_sans) {
            const auto ip = der_wrap(0x87u, ip4);
            san_entries.insert(san_entries.end(), ip.begin(), ip.end());
        }
    }
    const auto san_val = der_wrap(0x04u, der_wrap(0x30u, san_entries));
    const auto ext_san = der_wrap(0x30u, der_concat({kSanOid, san_val}));
    const auto extensions = der_wrap(0xA3u, der_wrap(0x30u, der_concat({ext_bc, ext_ku, ext_eku, ext_san})));

    const auto tbs = der_wrap(0x30u, der_concat({version, serial, sig_alg, name, validity, name, kp.spki_der, extensions}));
    const auto sig_der = p256_sign_der(kp.private_scalar, tbs);
    std::vector<std::uint8_t> sig_bits;
    sig_bits.reserve(1 + sig_der.size());
    sig_bits.push_back(0x00u); // 0 unused bits
    sig_bits.insert(sig_bits.end(), sig_der.begin(), sig_der.end());
    const auto sig_bitstring = der_wrap(0x03u, sig_bits);
    auto cert_der = der_wrap(0x30u, der_concat({tbs, sig_alg, sig_bitstring}));

    TlsIdentity id{};
    id.key_type = TlsKeyType::P256;
    id.private_key = kp.private_scalar;
    id.cert_chain_der.push_back(std::move(cert_der));
    id.tls13_cert_handshake_msg = encode_tls13_certificate_message(id.cert_chain_der);
    return id;
}

bool rsa_pkcs1_sha256_verify(
    std::span<const std::uint8_t> modulus_be,
    std::span<const std::uint8_t> exponent_be,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t> signature) {
    while (!modulus_be.empty() && modulus_be[0] == 0) modulus_be = modulus_be.subspan(1);
    if (modulus_be.size() < 256 || modulus_be.size() > 512 || signature.size() != modulus_be.size()) {
        return false;
    }

    std::array<std::uint8_t, 512> em_buf{};
    std::span<std::uint8_t> em(em_buf.data(), modulus_be.size());
    if (!rsa_modpow_mont_be(signature, exponent_be, modulus_be, em)) return false;

    // DigestInfo prefix for SHA-256 (19 bytes) + 32-byte digest = 51 bytes
    static constexpr std::array<std::uint8_t, 19> Sha256DigestInfo = {
        0x30, 0x31, 0x30, 0x0d, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01,
        0x65, 0x03, 0x04, 0x02, 0x01, 0x05, 0x00, 0x04, 0x20
    };
    const std::size_t t_len = Sha256DigestInfo.size() + 32;
    if (em.size() < t_len + 11) return false;

    std::array<std::uint8_t, 512> expected_buf{};
    std::span<std::uint8_t> expected(expected_buf.data(), em.size());
    std::memset(expected.data(), 0xFF, expected.size());
    expected[0] = 0x00;
    expected[1] = 0x01;
    expected[em.size() - t_len - 1] = 0x00;
    std::memcpy(expected.data() + (em.size() - t_len), Sha256DigestInfo.data(), Sha256DigestInfo.size());
    auto digest = Sha256::hash(message);
    std::memcpy(expected.data() + (em.size() - 32), digest.data(), 32);
    return fixed_time_equals(em, expected);
}

// ============================================================================
// TOTP (RFC 6238) & Base32
// ============================================================================
std::string base32_encode(std::span<const std::uint8_t> bytes) {
    static constexpr char alphabet[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    std::string out;
    std::uint32_t buf = 0;
    int bits = 0;
    for (std::uint8_t b : bytes) {
        buf = (buf << 8) | b;
        bits += 8;
        while (bits >= 5) {
            bits -= 5;
            out.push_back(alphabet[(buf >> bits) & 0x1Fu]);
        }
    }
    if (bits > 0) {
        out.push_back(alphabet[(buf << (5 - bits)) & 0x1Fu]);
    }
    return out;
}

std::optional<std::vector<std::uint8_t>> base32_decode(std::string_view text) {
    std::vector<std::uint8_t> out;
    std::uint32_t buf = 0;
    int bits = 0;
    for (char c : text) {
        if (c == '=' || c == ' ' || c == '-') continue;
        int v = -1;
        if (c >= 'A' && c <= 'Z') v = c - 'A';
        else if (c >= 'a' && c <= 'z') v = c - 'a';
        else if (c >= '2' && c <= '7') v = c - '2' + 26;
        if (v < 0) return std::nullopt;
        buf = (buf << 5) | static_cast<std::uint32_t>(v);
        bits += 5;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<std::uint8_t>((buf >> bits) & 0xFFu));
        }
    }
    return out;
}

std::uint32_t totp_compute(std::span<const std::uint8_t> secret, std::int64_t unix_seconds, int digits, int step_seconds) {
    std::uint64_t counter = static_cast<std::uint64_t>(unix_seconds / step_seconds);
    std::array<std::uint8_t, 8> msg{};
    write_u64_be(msg.data(), counter);
    auto mac = hmac_sha1(secret, msg);
    std::size_t offset = mac[19] & 0x0Fu;
    std::uint32_t bin_code = ((static_cast<std::uint32_t>(mac[offset] & 0x7Fu) << 24) |
                              (static_cast<std::uint32_t>(mac[offset + 1]) << 16) |
                              (static_cast<std::uint32_t>(mac[offset + 2]) << 8) |
                              static_cast<std::uint32_t>(mac[offset + 3]));
    std::uint32_t mod = 1;
    for (int i = 0; i < digits; ++i) mod *= 10u;
    return bin_code % mod;
}

bool totp_verify(std::span<const std::uint8_t> secret, std::string_view code, std::int64_t unix_seconds, int window_steps) {
    if (code.size() != 6) return false;
    std::uint32_t user_code = 0;
    for (char c : code) {
        if (c < '0' || c > '9') return false;
        user_code = user_code * 10u + static_cast<std::uint32_t>(c - '0');
    }
    for (int step = -window_steps; step <= window_steps; ++step) {
        if (totp_compute(secret, unix_seconds + static_cast<std::int64_t>(step) * 30LL) == user_code) {
            return true;
        }
    }
    return false;
}

// ============================================================================
// Minimal Strict CBOR & COSE WebAuthn Verifier
// ============================================================================
namespace {

struct CborItem {
    enum class Kind : std::uint8_t { Int, Bytes, Text, Array, Map, Bool, Null };
    Kind kind = Kind::Null;
    std::int64_t int_val = 0;
    std::vector<std::uint8_t> bytes_val;
    std::string text_val;
    std::vector<CborItem> array_val;
    std::vector<std::pair<CborItem, CborItem>> map_val;

    const CborItem* find_int_key(std::int64_t k) const noexcept {
        if (kind != Kind::Map) return nullptr;
        for (const auto& [mk, mv] : map_val) {
            if (mk.kind == Kind::Int && mk.int_val == k) return &mv;
        }
        return nullptr;
    }
    const CborItem* find_text_key(std::string_view k) const noexcept {
        if (kind != Kind::Map) return nullptr;
        for (const auto& [mk, mv] : map_val) {
            if (mk.kind == Kind::Text && mk.text_val == k) return &mv;
        }
        return nullptr;
    }
};

std::optional<CborItem> decode_cbor_item(std::span<const std::uint8_t>& rem, int depth = 0) {
    if (depth > 16 || rem.empty()) return std::nullopt;
    std::uint8_t ib = rem[0];
    rem = rem.subspan(1);
    std::uint8_t major = ib >> 5;
    std::uint8_t ai = ib & 0x1Fu;

    auto read_arg = [&]() -> std::optional<std::uint64_t> {
        if (ai < 24) return ai;
        if (ai == 24) { if (rem.size() < 1) return std::nullopt; auto v = rem[0]; rem = rem.subspan(1); return v; }
        if (ai == 25) { if (rem.size() < 2) return std::nullopt; auto v = read_u16_be(rem.data()); rem = rem.subspan(2); return v; }
        if (ai == 26) { if (rem.size() < 4) return std::nullopt; auto v = read_u32_be(rem.data()); rem = rem.subspan(4); return v; }
        if (ai == 27) { if (rem.size() < 8) return std::nullopt; auto v = read_u64_be(rem.data()); rem = rem.subspan(8); return v; }
        return std::nullopt;
    };

    auto arg = read_arg();
    if (!arg) return std::nullopt;

    CborItem item{};
    switch (major) {
        case 0:
            if (*arg > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return std::nullopt;
            item.kind = CborItem::Kind::Int;
            item.int_val = static_cast<std::int64_t>(*arg);
            return item;
        case 1:
            if (*arg > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max())) return std::nullopt;
            item.kind = CborItem::Kind::Int;
            item.int_val = -1 - static_cast<std::int64_t>(*arg);
            return item;
        case 2:
            if (*arg > rem.size()) return std::nullopt;
            item.kind = CborItem::Kind::Bytes;
            item.bytes_val.assign(rem.begin(), rem.begin() + static_cast<std::ptrdiff_t>(*arg));
            rem = rem.subspan(*arg);
            return item;
        case 3: {
            if (*arg > rem.size()) return std::nullopt;
            auto slice = rem.first(*arg);
            if (!is_valid_utf8(slice)) return std::nullopt;
            item.kind = CborItem::Kind::Text;
            item.text_val.assign(reinterpret_cast<const char*>(slice.data()), slice.size());
            rem = rem.subspan(*arg);
            return item;
        }
        case 4:
            if (*arg > 1024) return std::nullopt;
            item.kind = CborItem::Kind::Array;
            item.array_val.reserve(*arg);
            for (std::uint64_t i = 0; i < *arg; ++i) {
                auto elem = decode_cbor_item(rem, depth + 1);
                if (!elem) return std::nullopt;
                item.array_val.push_back(std::move(*elem));
            }
            return item;
        case 5:
            if (*arg > 1024) return std::nullopt;
            item.kind = CborItem::Kind::Map;
            item.map_val.reserve(*arg);
            for (std::uint64_t i = 0; i < *arg; ++i) {
                auto k = decode_cbor_item(rem, depth + 1);
                auto v = decode_cbor_item(rem, depth + 1);
                if (!k || !v) return std::nullopt;
                item.map_val.emplace_back(std::move(*k), std::move(*v));
            }
            return item;
        case 7:
            if (ai == 20 || ai == 21) {
                item.kind = CborItem::Kind::Bool;
                item.int_val = (ai == 21) ? 1 : 0;
                return item;
            }
            if (ai == 22) {
                item.kind = CborItem::Kind::Null;
                return item;
            }
            return std::nullopt;
        default:
            return std::nullopt;
    }
}

bool verify_client_data_json(
    std::span<const std::uint8_t> client_data_json,
    std::string_view expected_type,
    std::string_view expected_origin,
    std::span<const std::uint8_t> expected_challenge) {
    auto doc = json::parse(client_data_json, json::ParseOptions{.max_depth = 8, .reject_duplicate_keys = false});
    if (!doc || !doc->is_object()) return false;
    const auto* t = doc->find("type");
    const auto* c = doc->find("challenge");
    const auto* o = doc->find("origin");
    if (!t || !t->is_string() || t->as_str() != expected_type) return false;
    if (!o || !o->is_string() || o->as_str() != expected_origin) return false;
    if (!c || !c->is_string()) return false;
    auto chall = base64url_decode(c->as_str());
    if (!chall || !fixed_time_equals(*chall, expected_challenge)) return false;
    if (const auto* cross = doc->find("crossOrigin"); cross && cross->is_bool() && cross->as_bool()) return false;
    return true;
}

std::atomic<WebAuthnMlDsa65VerifyHook> g_webauthn_mldsa65_verifier{nullptr};

bool verify_cose_signature(
    std::span<const std::uint8_t> cose_key_bytes,
    std::span<const std::uint8_t> signed_data,
    std::span<const std::uint8_t> sig) {
    std::span<const std::uint8_t> rem = cose_key_bytes;
    auto key_map = decode_cbor_item(rem);
    if (!key_map || !rem.empty() || key_map->kind != CborItem::Kind::Map) return false;
    const auto* kty = key_map->find_int_key(1);
    const auto* alg = key_map->find_int_key(3);
    if (!kty || !alg || kty->kind != CborItem::Kind::Int || alg->kind != CborItem::Kind::Int) return false;

    if (alg->int_val == -49 && (kty->int_val == 7 || kty->int_val == 1)) {
        // Post-Quantum COSE ML-DSA-65 (alg = -49, kty = 7 AKP pub in -1 or OKP pub in -1/-2)
        const auto* pub = key_map->find_int_key(-1);
        if ((!pub || pub->kind != CborItem::Kind::Bytes) && kty->int_val == 1) {
            pub = key_map->find_int_key(-2);
        }
        if (!pub || pub->kind != CborItem::Kind::Bytes || pub->bytes_val.size() != 1952 || sig.size() != 3309) {
            return false;
        }
        auto hook = g_webauthn_mldsa65_verifier.load(std::memory_order_acquire);
        if (!hook) return false;
        return hook(pub->bytes_val, signed_data, sig);
    }

    if (kty->int_val == 2 && alg->int_val == -7) {
        // EC2 ES256 (P-256)
        const auto* crv = key_map->find_int_key(-1);
        const auto* x = key_map->find_int_key(-2);
        const auto* y = key_map->find_int_key(-3);
        if (!crv || crv->int_val != 1 || !x || !y ||
            x->bytes_val.size() != 32 || y->bytes_val.size() != 32) return false;
        std::array<std::uint8_t, 65> pub{};
        pub[0] = 0x04;
        std::memcpy(pub.data() + 1, x->bytes_val.data(), 32);
        std::memcpy(pub.data() + 33, y->bytes_val.data(), 32);
        return p256_verify_der(pub, signed_data, sig);
    }
    if (kty->int_val == 1 && alg->int_val == -8) {
        // OKP EdDSA (Ed25519)
        const auto* crv = key_map->find_int_key(-1);
        const auto* x = key_map->find_int_key(-2);
        if (!crv || crv->int_val != 6 || !x || x->bytes_val.size() != 32 || sig.size() != 64) return false;
        return ed25519_verify(
            std::span<const std::uint8_t, 32>(x->bytes_val.data(), 32),
            signed_data,
            std::span<const std::uint8_t, 64>(sig.data(), 64));
    }
    if (kty->int_val == 3 && alg->int_val == -257) {
        // RSA RS256
        const auto* n = key_map->find_int_key(-1);
        const auto* e = key_map->find_int_key(-2);
        if (!n || !e || n->bytes_val.empty() || e->bytes_val.empty()) return false;
        return rsa_pkcs1_sha256_verify(n->bytes_val, e->bytes_val, signed_data, sig);
    }
    return false;
}

} // namespace

void register_webauthn_mldsa65_verifier(WebAuthnMlDsa65VerifyHook fn) noexcept {
    g_webauthn_mldsa65_verifier.store(fn, std::memory_order_release);
}

std::optional<WebAuthnAttestationResult> verify_webauthn_registration(
    std::string_view expected_rp_id,
    std::string_view expected_origin,
    std::span<const std::uint8_t> expected_challenge,
    std::span<const std::uint8_t> raw_id,
    std::span<const std::uint8_t> client_data_json,
    std::span<const std::uint8_t> attestation_object_cbor,
    bool require_user_verification) {
    if (!verify_client_data_json(client_data_json, "webauthn.create", expected_origin, expected_challenge)) {
        return std::nullopt;
    }
    std::span<const std::uint8_t> rem = attestation_object_cbor;
    auto att_obj = decode_cbor_item(rem);
    if (!att_obj || !rem.empty() || att_obj->kind != CborItem::Kind::Map) return std::nullopt;

    const auto* auth_data_item = att_obj->find_text_key("authData");
    if (!auth_data_item || auth_data_item->kind != CborItem::Kind::Bytes) return std::nullopt;
    std::span<const std::uint8_t> ad = auth_data_item->bytes_val;
    if (ad.size() < 55) return std::nullopt;

    auto rp_hash = Sha256::hash(expected_rp_id);
    if (!fixed_time_equals(ad.first(32), rp_hash)) return std::nullopt;

    std::uint8_t flags = ad[32];
    bool up = (flags & 0x01u) != 0;
    bool uv = (flags & 0x04u) != 0;
    bool be = (flags & 0x08u) != 0;
    bool bs = (flags & 0x10u) != 0;
    bool at = (flags & 0x40u) != 0;
    if (!up || (require_user_verification && !uv) || !at || (bs && !be)) return std::nullopt;

    std::uint32_t sign_count = read_u32_be(ad.data() + 33);
    Uuid aaguid{};
    std::memcpy(aaguid.bytes.data(), ad.data() + 37, 16);
    std::uint16_t cred_len = read_u16_be(ad.data() + 53);
    if (cred_len == 0 || cred_len > 1023 || ad.size() < 55u + cred_len) return std::nullopt;

    auto cred_id = ad.subspan(55, cred_len);
    if (!raw_id.empty() && !fixed_time_equals(cred_id, raw_id)) return std::nullopt;

    std::span<const std::uint8_t> cose_tail = ad.subspan(55 + cred_len);
    std::span<const std::uint8_t> cose_parse_rem = cose_tail;
    auto cose_key = decode_cbor_item(cose_parse_rem);
    if (!cose_key || cose_key->kind != CborItem::Kind::Map) return std::nullopt;
    std::size_t cose_len = cose_tail.size() - cose_parse_rem.size();
    auto cose_slice = cose_tail.first(cose_len);

    // Validate COSE key is well-formed ML-DSA-65 (-49) / ES256 (-7) / EdDSA (-8) / RS256 (-257)
    const auto* kty = cose_key->find_int_key(1);
    const auto* alg = cose_key->find_int_key(3);
    if (!kty || !alg) return std::nullopt;
    if (alg->int_val == -49 && (kty->int_val == 7 || kty->int_val == 1)) {
        const auto* pub = cose_key->find_int_key(-1);
        if ((!pub || pub->kind != CborItem::Kind::Bytes) && kty->int_val == 1) {
            pub = cose_key->find_int_key(-2);
        }
        if (!pub || pub->kind != CborItem::Kind::Bytes || pub->bytes_val.size() != 1952) return std::nullopt;
    } else if (alg->int_val == -7) {
        const auto* x = cose_key->find_int_key(-2);
        const auto* y = cose_key->find_int_key(-3);
        if (!x || !y || x->bytes_val.size() != 32 || y->bytes_val.size() != 32) return std::nullopt;
        if (!p256_is_on_curve_be(x->bytes_val, y->bytes_val)) {
            return std::nullopt;
        }
    } else if (alg->int_val == -8) {
        const auto* x = cose_key->find_int_key(-2);
        if (!x || x->bytes_val.size() != 32) return std::nullopt;
    } else if (alg->int_val == -257) {
        const auto* n = cose_key->find_int_key(-1);
        const auto* e = cose_key->find_int_key(-2);
        if (!n || !e || n->bytes_val.size() < 256) return std::nullopt;
    } else {
        return std::nullopt;
    }

    WebAuthnAttestationResult res{};
    res.credential_id.assign(cred_id.begin(), cred_id.end());
    res.cose_public_key.assign(cose_slice.begin(), cose_slice.end());
    res.sign_count = sign_count;
    res.aaguid = aaguid;
    res.user_verified = uv;
    res.backup_eligible = be;
    res.backup_state = bs;
    return res;
}

std::optional<WebAuthnAssertionResult> verify_webauthn_assertion(
    std::string_view expected_rp_id,
    std::string_view expected_origin,
    std::span<const std::uint8_t> expected_challenge,
    std::span<const std::uint8_t> stored_cose_public_key,
    std::uint32_t stored_sign_count,
    std::span<const std::uint8_t> authenticator_data,
    std::span<const std::uint8_t> client_data_json,
    std::span<const std::uint8_t> signature,
    bool require_user_verification) {
    if (authenticator_data.size() < 37) return std::nullopt;
    if (!verify_client_data_json(client_data_json, "webauthn.get", expected_origin, expected_challenge)) {
        return std::nullopt;
    }
    auto rp_hash = Sha256::hash(expected_rp_id);
    if (!fixed_time_equals(authenticator_data.first(32), rp_hash)) return std::nullopt;

    std::uint8_t flags = authenticator_data[32];
    bool up = (flags & 0x01u) != 0;
    bool uv = (flags & 0x04u) != 0;
    bool be = (flags & 0x08u) != 0;
    bool bs = (flags & 0x10u) != 0;
    if (!up || (require_user_verification && !uv) || (bs && !be)) return std::nullopt;

    std::uint32_t new_count = read_u32_be(authenticator_data.data() + 33);
    // Strict counter rollback rejection matching V2 PasskeyStore (even if new_count == 0 when stored_sign_count > 0!)
    if ((stored_sign_count > 0 || new_count > 0) && new_count <= stored_sign_count) {
        return std::nullopt;
    }

    auto client_hash = Sha256::hash(client_data_json);
    std::vector<std::uint8_t> signed_payload;
    signed_payload.reserve(authenticator_data.size() + 32);
    signed_payload.insert(signed_payload.end(), authenticator_data.begin(), authenticator_data.end());
    signed_payload.insert(signed_payload.end(), client_hash.begin(), client_hash.end());

    if (!verify_cose_signature(stored_cose_public_key, signed_payload, signature)) {
        return std::nullopt;
    }

    return WebAuthnAssertionResult{
        .sign_count = new_count,
        .user_verified = uv,
        .backup_eligible = be,
        .backup_state = bs,
    };
}

bool verify_leading_zero_bits(std::span<const std::uint8_t, 32> digest, std::uint32_t difficulty_bits) noexcept {
    if (difficulty_bits > 256) return false;
    std::uint32_t full_bytes = difficulty_bits / 8;
    std::uint32_t rem_bits = difficulty_bits % 8;
    for (std::uint32_t i = 0; i < full_bytes; ++i) {
        if (digest[i] != 0) return false;
    }
    if (rem_bits > 0) {
        std::uint8_t mask = static_cast<std::uint8_t>(0xFFu << (8u - rem_bits));
        if ((digest[full_bytes] & mask) != 0) return false;
    }
    return true;
}

bool verify_leading_zero_bits_384(std::span<const std::uint8_t, 48> digest, std::uint32_t difficulty_bits) noexcept {
    if (difficulty_bits > 384) return false;
    std::uint32_t full_bytes = difficulty_bits / 8;
    std::uint32_t rem_bits = difficulty_bits % 8;
    for (std::uint32_t i = 0; i < full_bytes; ++i) {
        if (digest[i] != 0) return false;
    }
    if (rem_bits > 0) {
        std::uint8_t mask = static_cast<std::uint8_t>(0xFFu << (8u - rem_bits));
        if ((digest[full_bytes] & mask) != 0) return false;
    }
    return true;
}

std::uint32_t totp_compute_sha512(std::span<const std::uint8_t> secret, std::int64_t unix_seconds, int digits, int step_seconds) {
    if (step_seconds <= 0) step_seconds = 30;
    const std::uint64_t counter = (unix_seconds >= 0) ? static_cast<std::uint64_t>(unix_seconds / step_seconds) : 0ULL;
    std::array<std::uint8_t, 8> msg{};
    write_u64_be(msg.data(), counter);
    auto mac = hmac_sha512(secret, msg);
    const std::size_t off = static_cast<std::size_t>(mac[63] & 0x0Fu);
    const std::uint32_t bin =
        (static_cast<std::uint32_t>(mac[off] & 0x7Fu) << 24) |
        (static_cast<std::uint32_t>(mac[off + 1]) << 16) |
        (static_cast<std::uint32_t>(mac[off + 2]) << 8) |
        static_cast<std::uint32_t>(mac[off + 3]);
    sec::secure_zero(mac);
    std::uint32_t mod = 1;
    for (int i = 0; i < digits; ++i) mod *= 10u;
    return bin % mod;
}

bool totp_verify_sha512(std::span<const std::uint8_t> secret, std::string_view code, std::int64_t unix_seconds, int window_steps) {
    if (code.size() != 6) return false;
    std::uint32_t parsed = 0;
    for (char c : code) {
        if (c < '0' || c > '9') return false;
        parsed = parsed * 10u + static_cast<std::uint32_t>(c - '0');
    }
    std::uint32_t matched = 0;
    for (int delta = -window_steps; delta <= window_steps; ++delta) {
        const std::uint32_t expected = totp_compute_sha512(secret, unix_seconds + static_cast<std::int64_t>(delta) * 30, 6, 30);
        matched |= sec::ct_eq_u32(parsed, expected);
    }
    return matched != 0u;
}

} // namespace fsus::crypto
