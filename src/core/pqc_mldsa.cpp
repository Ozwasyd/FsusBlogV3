module;

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && !defined(__ARM_FEATURE_SHA3)
#if defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <sys/auxv.h>
#endif
#endif

module fsus.pqc;

import std;
import fsus.types;
import fsus.secure_mem;
import fsus.drbg;

#if defined(__aarch64__)
extern "C" void fsus_mldsa_ntt_arm64(std::int32_t a[256], const std::int32_t* zetas, const std::int32_t* zetas_qinv) noexcept;
extern "C" void fsus_mldsa_invntt_arm64(std::int32_t a[256], const std::int32_t* inv_zetas, const std::int32_t* inv_zetas_qinv) noexcept;
extern "C" void fsus_mldsa_pointwise_acc_arm64(std::int32_t r[256], const std::int32_t a[256], const std::int32_t b[256], int acc) noexcept;
extern "C" void fsus_mldsa_pointwise_premul_arm64(
    std::int32_t r[256], const std::int32_t a[256], const std::int32_t c[256], const std::int32_t c_qinv[256]) noexcept;
extern "C" void fsus_mldsa_polyvec_dot5_arm64(std::int32_t r[256], const std::int32_t a[5][256], const std::int32_t b[5][256]) noexcept;
extern "C" void fsus_mldsa_polyvec_dot5_sub_arm64(
    std::int32_t r[256], const std::int32_t a[5][256], const std::int32_t b[5][256],
    const std::int32_t c[256], const std::int32_t t1[256]) noexcept;
extern "C" void fsus_shake256_x2_mask640_arm64(
    const std::uint8_t rho_pp[64], std::uint16_t kappa0, std::uint16_t kappa1,
    std::uint8_t out0[640], std::uint8_t out1[640]) noexcept;
extern "C" void fsus_shake256_x1_mask640_arm64(
    const std::uint8_t rho_pp[64], std::uint16_t kappa, std::uint8_t out[640]) noexcept;
extern "C" void fsus_shake128_x2_nblocks_arm64(
    const std::uint8_t rho[32], std::uint16_t ij0, std::uint16_t ij1,
    std::uint8_t* out0, std::uint8_t* out1, std::uint64_t state_out[50], std::uint32_t nblocks) noexcept;
extern "C" void fsus_keccak_f1600_x2_arm64(std::uint64_t state_x2[50]) noexcept;
#endif
#if defined(__x86_64__) && defined(__AVX2__)
extern "C" void fsus_mldsa_ntt_avx2(std::int32_t a[256], const std::int32_t* zetas) noexcept;
extern "C" void fsus_mldsa_invntt_avx2(std::int32_t a[256], const std::int32_t* inv_zetas) noexcept;
extern "C" void fsus_mldsa_pointwise_acc_avx2(std::int32_t r[256], const std::int32_t a[256], const std::int32_t b[256], int acc) noexcept;
extern "C" void fsus_mldsa_polyvec_dot5_avx2(std::int32_t r[256], const std::int32_t a[5][256], const std::int32_t b[5][256]) noexcept;
extern "C" void fsus_mldsa_polyvec_dot5_sub_avx2(
    std::int32_t r[256], const std::int32_t a[5][256], const std::int32_t b[5][256],
    const std::int32_t c[256], const std::int32_t t1[256]) noexcept;
#endif

namespace fsus::pqc {

namespace {

#if defined(__aarch64__) && !defined(__ARM_FEATURE_SHA3)
[[nodiscard]] bool dsa_arm64_has_sha3() noexcept {
    static const bool supported = []() noexcept -> bool {
#if defined(__APPLE__)
        int val = 0;
        std::size_t len = sizeof(val);
        if (::sysctlbyname("hw.optional.arm.FEAT_SHA3", &val, &len, nullptr, 0) == 0 && val != 0) return true;
        val = 0; len = sizeof(val);
        if (::sysctlbyname("hw.optional.armv8_2_sha3", &val, &len, nullptr, 0) == 0 && val != 0) return true;
        return false;
#elif defined(__linux__)
        constexpr unsigned long kHwcapSha3 = 1UL << 17;
        return (::getauxval(AT_HWCAP) & kHwcapSha3) != 0;
#else
        return false;
#endif
    }();
    return supported;
}
#endif

// FIPS 204 ML-DSA-65 exact parameters
constexpr std::int32_t  kDsaQ       = 8380417;
constexpr std::uint32_t kDsaQInv    = 58728449u; // q * qinv = 1 mod 2^32
constexpr std::int32_t  kDsaMontF   = 41978;     // 256^-1 * 2^64 mod q
constexpr std::size_t   kDsaK       = 6;
constexpr std::size_t   kDsaL       = 5;
constexpr std::int32_t  kDsaEta     = 4;
constexpr std::size_t   kDsaTau     = 49;
constexpr std::int32_t  kDsaBeta    = 196;       // tau * eta
constexpr std::int32_t  kDsaGamma1  = 524288;    // 2^19
constexpr std::int32_t  kDsaGamma2  = 261888;    // (q - 1) / 32
constexpr std::size_t   kDsaOmega   = 55;
constexpr std::size_t   kDsaCTilde  = 48;        // 2 * lambda / 8 = 384 / 8

consteval int bitrev8(int x) noexcept {
    int r = 0;
    for (int i = 0; i < 8; ++i) r = (r << 1) | ((x >> i) & 1);
    return r;
}

consteval std::int64_t dsa_powmod(std::int64_t a, int e, std::int64_t m) noexcept {
    std::int64_t r = 1;
    while (e > 0) {
        if (e & 1) r = (r * a) % m;
        a = (a * a) % m;
        e >>= 1;
    }
    return r;
}

struct DsaTables {
    alignas(64) std::array<std::int32_t, 256> zetas{};
    alignas(64) std::array<std::int32_t, 256> zetas_qinv{};
    alignas(64) std::array<std::int32_t, 256> inv_zetas{};
    alignas(64) std::array<std::int32_t, 256> inv_zetas_qinv{};
};

consteval DsaTables build_dsa_tables() noexcept {
    DsaTables t{};
    for (int i = 0; i < 256; ++i) {
        std::int64_t z = (dsa_powmod(1753, bitrev8(i), kDsaQ) * (1LL << 32)) % kDsaQ;
        if (z > kDsaQ / 2) z -= kDsaQ;
        t.zetas[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(z);
        t.zetas_qinv[static_cast<std::size_t>(i)] = static_cast<std::int32_t>(static_cast<std::uint32_t>(z) * kDsaQInv);
    }
    std::size_t idx = 0;
    for (int k = 255; k >= 1; --k) {
        const std::int32_t nz = -t.zetas[static_cast<std::size_t>(k)];
        t.inv_zetas[idx] = nz;
        t.inv_zetas_qinv[idx] = static_cast<std::int32_t>(static_cast<std::uint32_t>(nz) * kDsaQInv);
        ++idx;
    }
    t.inv_zetas[255] = kDsaMontF;
    t.inv_zetas_qinv[255] = static_cast<std::int32_t>(static_cast<std::uint32_t>(kDsaMontF) * kDsaQInv);
    // Fuse last-stage InvNTT (len=128) -zetas[1] with final scale kDsaMontF (saves 128 Mont muls/InvNTT!)
    {
        const std::int64_t prod = static_cast<std::int64_t>(-t.zetas[1]) * kDsaMontF;
        const std::int32_t red_t = static_cast<std::int32_t>(static_cast<std::uint32_t>(prod) * kDsaQInv);
        std::int32_t f_z1 = static_cast<std::int32_t>((prod - static_cast<std::int64_t>(red_t) * kDsaQ) >> 32);
        if (f_z1 > kDsaQ / 2) f_z1 -= kDsaQ;
        if (f_z1 < -kDsaQ / 2) f_z1 += kDsaQ;
        t.inv_zetas[254] = f_z1;
        t.inv_zetas_qinv[254] = static_cast<std::int32_t>(static_cast<std::uint32_t>(f_z1) * kDsaQInv);
    }
    return t;
}

constexpr DsaTables kDsaTbl = build_dsa_tables();

[[maybe_unused]] [[nodiscard]] inline std::int32_t dsa_mont_reduce(std::int64_t a) noexcept {
    const std::int32_t t = static_cast<std::int32_t>(static_cast<std::uint32_t>(a) * kDsaQInv);
    return static_cast<std::int32_t>((a - static_cast<std::int64_t>(t) * kDsaQ) >> 32);
}

// Reduce32: brings any int32_t a <= 2^31 - 2^22 into [-6283009, 6283008]
[[nodiscard]] inline std::int32_t dsa_reduce32(std::int32_t a) noexcept {
    const std::int32_t t = (a + (1 << 22)) >> 23;
    return a - t * kDsaQ;
}

// Constant-time canonical freeze into [0, q - 1]
[[nodiscard]] inline std::int32_t dsa_freeze(std::int32_t a) noexcept {
    std::int32_t r = dsa_reduce32(a);
    r += (r >> 31) & kDsaQ;
    r -= kDsaQ;
    r += (r >> 31) & kDsaQ;
    return r;
}

void dsa_poly_ntt(std::int32_t a[256]) noexcept {
#if defined(__aarch64__)
    fsus_mldsa_ntt_arm64(a, kDsaTbl.zetas.data(), kDsaTbl.zetas_qinv.data());
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mldsa_ntt_avx2(a, kDsaTbl.zetas.data());
#else
    std::size_t k = 0;
    for (std::size_t len = 128; len >= 1; len >>= 1) {
        for (std::size_t start = 0; start < 256; start += 2 * len) {
            const std::int32_t z = kDsaTbl.zetas[++k];
            for (std::size_t j = start; j < start + len; ++j) {
                const std::int32_t t = dsa_mont_reduce(static_cast<std::int64_t>(z) * a[j + len]);
                a[j + len] = a[j] - t;
                a[j] = a[j] + t;
            }
        }
    }
#endif
}

void dsa_poly_invntt(std::int32_t a[256]) noexcept {
#if defined(__aarch64__)
    fsus_mldsa_invntt_arm64(a, kDsaTbl.inv_zetas.data(), kDsaTbl.inv_zetas_qinv.data());
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mldsa_invntt_avx2(a, kDsaTbl.inv_zetas.data());
#else
    std::size_t k = 256;
    for (std::size_t len = 1; len < 256; len <<= 1) {
        for (std::size_t start = 0; start < 256; start += 2 * len) {
            const std::int32_t z = -kDsaTbl.zetas[--k];
            for (std::size_t j = start; j < start + len; ++j) {
                const std::int32_t t = a[j];
                a[j] = t + a[j + len];
                a[j + len] = dsa_mont_reduce(static_cast<std::int64_t>(z) * (t - a[j + len]));
            }
        }
    }
    for (int i = 0; i < 256; ++i) {
        a[i] = dsa_mont_reduce(static_cast<std::int64_t>(kDsaMontF) * a[i]);
    }
#endif
}

[[maybe_unused]] void dsa_poly_pointwise_acc(std::int32_t r[256], const std::int32_t a[256], const std::int32_t b[256], bool acc) noexcept {
#if defined(__aarch64__)
    fsus_mldsa_pointwise_acc_arm64(r, a, b, acc ? 1 : 0);
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mldsa_pointwise_acc_avx2(r, a, b, acc ? 1 : 0);
#else
    for (int i = 0; i < 256; ++i) {
        const std::int32_t prod = dsa_mont_reduce(static_cast<std::int64_t>(a[i]) * b[i]);
        r[i] = acc ? (r[i] + prod) : prod;
    }
#endif
}

inline void dsa_poly_precompute_qinv(std::int32_t c_qinv[256], const std::int32_t c[256]) noexcept {
#if defined(__aarch64__)
    const int32x4_t vqinv = vdupq_n_s32(static_cast<std::int32_t>(kDsaQInv));
    for (int i = 0; i < 256; i += 8) {
        vst1q_s32(c_qinv + i + 0, vmulq_s32(vld1q_s32(c + i + 0), vqinv));
        vst1q_s32(c_qinv + i + 4, vmulq_s32(vld1q_s32(c + i + 4), vqinv));
    }
#else
    (void)c_qinv;
    (void)c;
#endif
}

inline void dsa_poly_pointwise_c(
    std::int32_t r[256], const std::int32_t a[256],
    const std::int32_t c[256], const std::int32_t c_qinv[256]) noexcept {
#if defined(__aarch64__)
    fsus_mldsa_pointwise_premul_arm64(r, a, c, c_qinv);
#else
    (void)c_qinv;
    dsa_poly_pointwise_acc(r, c, a, false);
#endif
}

// Fused 5-way lazy 64-bit dot product: r = mont_reduce(sum_{j=0..4} a_row[j] * b_vec[j]), output in (-q, q)!
void dsa_polyvec_dot5(std::int32_t r[256], const std::int32_t a_row[5][256], const std::int32_t b_vec[5][256]) noexcept {
#if defined(__aarch64__)
    fsus_mldsa_polyvec_dot5_arm64(r, a_row, b_vec);
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mldsa_polyvec_dot5_avx2(r, a_row, b_vec);
#else
    for (int i = 0; i < 256; ++i) {
        std::int64_t acc = static_cast<std::int64_t>(a_row[0][i]) * b_vec[0][i] +
                           static_cast<std::int64_t>(a_row[1][i]) * b_vec[1][i] +
                           static_cast<std::int64_t>(a_row[2][i]) * b_vec[2][i] +
                           static_cast<std::int64_t>(a_row[3][i]) * b_vec[3][i] +
                           static_cast<std::int64_t>(a_row[4][i]) * b_vec[4][i];
        r[i] = dsa_mont_reduce(acc);
    }
#endif
}

// Fused 6-term verify row: r = mont_reduce(sum_{j=0..4} a_row[j] * b_vec[j] - c * t1), output in (-q, q)!
void dsa_polyvec_dot5_sub(
    std::int32_t r[256], const std::int32_t a_row[5][256], const std::int32_t b_vec[5][256],
    const std::int32_t c[256], const std::int32_t t1[256]) noexcept {
#if defined(__aarch64__)
    fsus_mldsa_polyvec_dot5_sub_arm64(r, a_row, b_vec, c, t1);
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mldsa_polyvec_dot5_sub_avx2(r, a_row, b_vec, c, t1);
#else
    for (int i = 0; i < 256; ++i) {
        std::int64_t acc = static_cast<std::int64_t>(a_row[0][i]) * b_vec[0][i] +
                           static_cast<std::int64_t>(a_row[1][i]) * b_vec[1][i] +
                           static_cast<std::int64_t>(a_row[2][i]) * b_vec[2][i] +
                           static_cast<std::int64_t>(a_row[3][i]) * b_vec[3][i] +
                           static_cast<std::int64_t>(a_row[4][i]) * b_vec[4][i] -
                           static_cast<std::int64_t>(c[i]) * t1[i];
        r[i] = dsa_mont_reduce(acc);
    }
#endif
}

[[maybe_unused]] void dsa_poly_reduce(std::int32_t a[256]) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t vhalf = vdupq_n_s32(1 << 22);
    for (int i = 0; i < 256; i += 4) {
        const int32x4_t v = vld1q_s32(a + i);
        const int32x4_t t = vshrq_n_s32(vaddq_s32(v, vhalf), 23);
        vst1q_s32(a + i, vmlsq_s32(v, t, vq));
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi32(kDsaQ);
    const __m256i vhalf = _mm256_set1_epi32(1 << 22);
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i t = _mm256_srai_epi32(_mm256_add_epi32(v, vhalf), 23);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i), _mm256_sub_epi32(v, _mm256_mullo_epi32(t, vq)));
    }
#else
    for (int i = 0; i < 256; ++i) a[i] = dsa_reduce32(a[i]);
#endif
}

// Fused single-pass reduce32 + constant-time infinity-norm check: returns true iff max_i |a[i]| >= bound
[[nodiscard]] bool dsa_poly_reduce_chknorm(std::int32_t a[256], std::int32_t bound) noexcept {
    if (bound > (kDsaQ - 1) / 8) return true;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t vhalf = vdupq_n_s32(1 << 22);
    const int32x4_t vbound = vdupq_n_s32(bound);
    uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
    for (int i = 0; i < 256; i += 8) {
        const int32x4_t v0 = vld1q_s32(a + i + 0);
        const int32x4_t v1 = vld1q_s32(a + i + 4);
        const int32x4_t r0 = vmlsq_s32(v0, vshrq_n_s32(vaddq_s32(v0, vhalf), 23), vq);
        const int32x4_t r1 = vmlsq_s32(v1, vshrq_n_s32(vaddq_s32(v1, vhalf), 23), vq);
        vst1q_s32(a + i + 0, r0);
        vst1q_s32(a + i + 4, r1);
        acc0 = vorrq_u32(acc0, vcgeq_s32(vabsq_s32(r0), vbound));
        acc1 = vorrq_u32(acc1, vcgeq_s32(vabsq_s32(r1), vbound));
    }
    return vmaxvq_u32(vorrq_u32(acc0, acc1)) != 0u;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi32(kDsaQ);
    const __m256i vhalf = _mm256_set1_epi32(1 << 22);
    const __m256i vbound_m1 = _mm256_set1_epi32(bound - 1);
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
        const __m256i t = _mm256_srai_epi32(_mm256_add_epi32(v, vhalf), 23);
        const __m256i r = _mm256_sub_epi32(v, _mm256_mullo_epi32(t, vq));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(a + i), r);
        acc = _mm256_or_si256(acc, _mm256_cmpgt_epi32(_mm256_abs_epi32(r), vbound_m1));
    }
    return _mm256_movemask_epi8(acc) != 0;
#else
    std::uint32_t bad = 0;
    for (int i = 0; i < 256; ++i) {
        const std::int32_t r = dsa_reduce32(a[i]);
        a[i] = r;
        const std::int32_t s = r >> 31;
        const std::int32_t abs_r = r - (s & (2 * r));
        bad |= sec::ct_ge_u32(static_cast<std::uint32_t>(abs_r), static_cast<std::uint32_t>(bound));
    }
    return bad != 0u;
#endif
}

// Fused single-pass dst = reduce32(a + b) + constant-time infinity-norm check
[[nodiscard]] bool dsa_poly_add_reduce_chknorm(
    std::int32_t dst[256], const std::int32_t a[256], const std::int32_t b[256], std::int32_t bound) noexcept {
    if (bound > (kDsaQ - 1) / 8) return true;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t vhalf = vdupq_n_s32(1 << 22);
    const int32x4_t vbound = vdupq_n_s32(bound);
    uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
    for (int i = 0; i < 256; i += 8) {
        const int32x4_t v0 = vaddq_s32(vld1q_s32(a + i + 0), vld1q_s32(b + i + 0));
        const int32x4_t v1 = vaddq_s32(vld1q_s32(a + i + 4), vld1q_s32(b + i + 4));
        const int32x4_t r0 = vmlsq_s32(v0, vshrq_n_s32(vaddq_s32(v0, vhalf), 23), vq);
        const int32x4_t r1 = vmlsq_s32(v1, vshrq_n_s32(vaddq_s32(v1, vhalf), 23), vq);
        vst1q_s32(dst + i + 0, r0);
        vst1q_s32(dst + i + 4, r1);
        acc0 = vorrq_u32(acc0, vcgeq_s32(vabsq_s32(r0), vbound));
        acc1 = vorrq_u32(acc1, vcgeq_s32(vabsq_s32(r1), vbound));
    }
    return vmaxvq_u32(vorrq_u32(acc0, acc1)) != 0u;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi32(kDsaQ);
    const __m256i vhalf = _mm256_set1_epi32(1 << 22);
    const __m256i vbound_m1 = _mm256_set1_epi32(bound - 1);
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i t = _mm256_srai_epi32(_mm256_add_epi32(v, vhalf), 23);
        const __m256i r = _mm256_sub_epi32(v, _mm256_mullo_epi32(t, vq));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r);
        acc = _mm256_or_si256(acc, _mm256_cmpgt_epi32(_mm256_abs_epi32(r), vbound_m1));
    }
    return _mm256_movemask_epi8(acc) != 0;
#else
    std::uint32_t bad = 0;
    for (int i = 0; i < 256; ++i) {
        const std::int32_t r = dsa_reduce32(a[i] + b[i]);
        dst[i] = r;
        const std::int32_t s = r >> 31;
        const std::int32_t abs_r = r - (s & (2 * r));
        bad |= sec::ct_ge_u32(static_cast<std::uint32_t>(abs_r), static_cast<std::uint32_t>(bound));
    }
    return bad != 0u;
#endif
}

// Fused single-pass dst = reduce32(a - b) + constant-time infinity-norm check
[[nodiscard]] bool dsa_poly_sub_reduce_chknorm(
    std::int32_t dst[256], const std::int32_t a[256], const std::int32_t b[256], std::int32_t bound) noexcept {
    if (bound > (kDsaQ - 1) / 8) return true;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t vhalf = vdupq_n_s32(1 << 22);
    const int32x4_t vbound = vdupq_n_s32(bound);
    uint32x4_t acc0 = vdupq_n_u32(0), acc1 = vdupq_n_u32(0);
    for (int i = 0; i < 256; i += 8) {
        const int32x4_t v0 = vsubq_s32(vld1q_s32(a + i + 0), vld1q_s32(b + i + 0));
        const int32x4_t v1 = vsubq_s32(vld1q_s32(a + i + 4), vld1q_s32(b + i + 4));
        const int32x4_t r0 = vmlsq_s32(v0, vshrq_n_s32(vaddq_s32(v0, vhalf), 23), vq);
        const int32x4_t r1 = vmlsq_s32(v1, vshrq_n_s32(vaddq_s32(v1, vhalf), 23), vq);
        vst1q_s32(dst + i + 0, r0);
        vst1q_s32(dst + i + 4, r1);
        acc0 = vorrq_u32(acc0, vcgeq_s32(vabsq_s32(r0), vbound));
        acc1 = vorrq_u32(acc1, vcgeq_s32(vabsq_s32(r1), vbound));
    }
    return vmaxvq_u32(vorrq_u32(acc0, acc1)) != 0u;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi32(kDsaQ);
    const __m256i vhalf = _mm256_set1_epi32(1 << 22);
    const __m256i vbound_m1 = _mm256_set1_epi32(bound - 1);
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_sub_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i t = _mm256_srai_epi32(_mm256_add_epi32(v, vhalf), 23);
        const __m256i r = _mm256_sub_epi32(v, _mm256_mullo_epi32(t, vq));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), r);
        acc = _mm256_or_si256(acc, _mm256_cmpgt_epi32(_mm256_abs_epi32(r), vbound_m1));
    }
    return _mm256_movemask_epi8(acc) != 0;
#else
    std::uint32_t bad = 0;
    for (int i = 0; i < 256; ++i) {
        const std::int32_t r = dsa_reduce32(a[i] - b[i]);
        dst[i] = r;
        const std::int32_t s = r >> 31;
        const std::int32_t abs_r = r - (s & (2 * r));
        bad |= sec::ct_ge_u32(static_cast<std::uint32_t>(abs_r), static_cast<std::uint32_t>(bound));
    }
    return bad != 0u;
#endif
}

// Constant-time Power2Round (FIPS 204 Alg 35, d = 13)
inline void dsa_power2round(std::int32_t a_canon, std::int32_t& a1, std::int32_t& a0) noexcept {
    a1 = (a_canon + (1 << 12) - 1) >> 13;
    a0 = a_canon - (a1 << 13);
}

// Constant-time Decompose (FIPS 204 Alg 36, gamma2 = (q-1)/32 = 261888)
inline void dsa_decompose(std::int32_t a_canon, std::int32_t& a1, std::int32_t& a0) noexcept {
    std::int32_t h = (a_canon + 127) >> 7;
    h = (h * 1025 + (1 << 21)) >> 22;
    h &= 15;
    std::int32_t lo = a_canon - h * (2 * kDsaGamma2);
    lo -= (((kDsaQ - 1) / 2 - lo) >> 31) & kDsaQ;
    a1 = h;
    a0 = lo;
}

[[maybe_unused]] [[nodiscard]] inline std::int32_t dsa_use_hint(std::int32_t a_canon, std::uint8_t hint) noexcept {
    std::int32_t a1 = 0, a0 = 0;
    dsa_decompose(a_canon, a1, a0);
    if (hint == 0) return a1;
    if (a0 > 0) return (a1 + 1) & 15;
    return (a1 - 1) & 15;
}

// Constant-time infinity norm check: returns true iff max_i |a[i]| >= bound (fails bound check)
[[nodiscard]] bool dsa_poly_chknorm(const std::int32_t a[256], std::int32_t bound) noexcept {
    if (bound > (kDsaQ - 1) / 8) return true;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vbound = vdupq_n_s32(bound);
    uint32x4_t acc = vdupq_n_u32(0);
    for (int i = 0; i < 256; i += 4) {
        const int32x4_t v = vabsq_s32(vld1q_s32(a + i));
        acc = vorrq_u32(acc, vcgeq_s32(v, vbound));
    }
    return vmaxvq_u32(acc) != 0u;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vbound_m1 = _mm256_set1_epi32(bound - 1);
    __m256i acc = _mm256_setzero_si256();
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_abs_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)));
        acc = _mm256_or_si256(acc, _mm256_cmpgt_epi32(v, vbound_m1));
    }
    return _mm256_movemask_epi8(acc) != 0;
#else
    std::uint32_t bad = 0;
    for (int i = 0; i < 256; ++i) {
        std::int32_t t = a[i] >> 31;
        t = a[i] - (t & (2 * a[i])); // |a[i]| branchless
        bad |= sec::ct_ge_u32(static_cast<std::uint32_t>(t), static_cast<std::uint32_t>(bound));
    }
    return bad != 0u;
#endif
}

// Vectorized constant-time freeze (from invNTT output strictly in (-q, q)) + Decompose + pack_w1 across 256 coeffs!
void dsa_freeze_decompose_pack_w1(
    const std::int32_t w[256],
    std::int32_t w1[256],
    std::int32_t w0[256],
    std::uint8_t* out_w1_128) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    static constexpr std::uint8_t kPack4[8] = {0, 4, 8, 12, 0, 0, 0, 0};
    const uint8x8_t vpack4 = vld1_u8(kPack4);
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t v127 = vdupq_n_s32(127);
    const int32x4_t v1025 = vdupq_n_s32(1025);
    const int32x4_t v2p21 = vdupq_n_s32(1 << 21);
    const int32x4_t v15 = vdupq_n_s32(15);
    const int32x4_t v2g2 = vdupq_n_s32(2 * kDsaGamma2);
    const int32x4_t vqhalf = vdupq_n_s32((kDsaQ - 1) / 2);
    for (int i = 0; i < 256; i += 8) {
        const int32x4_t v0 = vld1q_s32(w + i);
        const int32x4_t v1 = vld1q_s32(w + i + 4);
        // InvNTT output satisfies |w| < 0.51q < q, so one conditional +q maps (-q, q) -> [0, q-1]!
        const int32x4_t r0 = vaddq_s32(v0, vandq_s32(vshrq_n_s32(v0, 31), vq));
        const int32x4_t r1 = vaddq_s32(v1, vandq_s32(vshrq_n_s32(v1, 31), vq));
        int32x4_t h0 = vshrq_n_s32(vaddq_s32(r0, v127), 7);
        int32x4_t h1 = vshrq_n_s32(vaddq_s32(r1, v127), 7);
        h0 = vandq_s32(vshrq_n_s32(vmlaq_s32(v2p21, h0, v1025), 22), v15);
        h1 = vandq_s32(vshrq_n_s32(vmlaq_s32(v2p21, h1, v1025), 22), v15);
        int32x4_t lo0 = vmlsq_s32(r0, h0, v2g2);
        int32x4_t lo1 = vmlsq_s32(r1, h1, v2g2);
        lo0 = vsubq_s32(lo0, vandq_s32(vshrq_n_s32(vsubq_s32(vqhalf, lo0), 31), vq));
        lo1 = vsubq_s32(lo1, vandq_s32(vshrq_n_s32(vsubq_s32(vqhalf, lo1), 31), vq));
        vst1q_s32(w1 + i, h0);
        vst1q_s32(w1 + i + 4, h1);
        vst1q_s32(w0 + i, lo0);
        vst1q_s32(w0 + i + 4, lo1);
        const uint32x4_t even = vuzp1q_u32(vreinterpretq_u32_s32(h0), vreinterpretq_u32_s32(h1));
        const uint32x4_t odd  = vuzp2q_u32(vreinterpretq_u32_s32(h0), vreinterpretq_u32_s32(h1));
        const uint32x4_t nib  = vorrq_u32(even, vshlq_n_u32(odd, 4));
        const uint8x8_t packed = vqtbl1_u8(vreinterpretq_u8_u32(nib), vpack4);
        const std::uint32_t w4 = vget_lane_u32(vreinterpret_u32_u8(packed), 0);
        std::memcpy(out_w1_128 + (i >> 1), &w4, 4);
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi32(kDsaQ);
    const __m256i vhalf = _mm256_set1_epi32(1 << 22);
    const __m256i v127 = _mm256_set1_epi32(127);
    const __m256i v1025 = _mm256_set1_epi32(1025);
    const __m256i v2p21 = _mm256_set1_epi32(1 << 21);
    const __m256i v15 = _mm256_set1_epi32(15);
    const __m256i v2g2 = _mm256_set1_epi32(2 * kDsaGamma2);
    const __m256i vqhalf = _mm256_set1_epi32((kDsaQ - 1) / 2);
    alignas(32) std::int32_t hbuf[8];
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w + i));
        const __m256i t = _mm256_srai_epi32(_mm256_add_epi32(v, vhalf), 23);
        __m256i r = _mm256_sub_epi32(v, _mm256_mullo_epi32(t, vq));
        r = _mm256_add_epi32(r, _mm256_and_si256(_mm256_srai_epi32(r, 31), vq));
        r = _mm256_sub_epi32(r, vq);
        r = _mm256_add_epi32(r, _mm256_and_si256(_mm256_srai_epi32(r, 31), vq));
        __m256i h = _mm256_srai_epi32(_mm256_add_epi32(r, v127), 7);
        h = _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(h, v1025), v2p21), 22);
        h = _mm256_and_si256(h, v15);
        __m256i lo = _mm256_sub_epi32(r, _mm256_mullo_epi32(h, v2g2));
        lo = _mm256_sub_epi32(lo, _mm256_and_si256(_mm256_srai_epi32(_mm256_sub_epi32(vqhalf, lo), 31), vq));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w1 + i), h);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(w0 + i), lo);
        _mm256_store_si256(reinterpret_cast<__m256i*>(hbuf), h);
        out_w1_128[(i >> 1) + 0] = static_cast<std::uint8_t>(hbuf[0] | (hbuf[1] << 4));
        out_w1_128[(i >> 1) + 1] = static_cast<std::uint8_t>(hbuf[2] | (hbuf[3] << 4));
        out_w1_128[(i >> 1) + 2] = static_cast<std::uint8_t>(hbuf[4] | (hbuf[5] << 4));
        out_w1_128[(i >> 1) + 3] = static_cast<std::uint8_t>(hbuf[6] | (hbuf[7] << 4));
    }
#else
    for (int n = 0; n < 256; ++n) {
        dsa_decompose(dsa_freeze(w[n]), w1[n], w0[n]);
    }
    for (int n = 0; n < 128; ++n) {
        out_w1_128[n] = static_cast<std::uint8_t>((w1[2 * n] & 0x0F) | ((w1[2 * n + 1] & 0x0F) << 4));
    }
#endif
}

// Vectorized verify path: fuse freeze (from invNTT in (-q, q)) + use_hint + pack_w1 across 256 coeffs!
void dsa_freeze_use_hint_pack_w1(
    const std::int32_t w[256],
    const std::uint8_t hints[256],
    std::uint8_t* out_w1_128) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    static constexpr std::uint8_t kPack4[8] = {0, 4, 8, 12, 0, 0, 0, 0};
    const uint8x8_t vpack4 = vld1_u8(kPack4);
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t v127 = vdupq_n_s32(127);
    const int32x4_t v1025 = vdupq_n_s32(1025);
    const int32x4_t v2p21 = vdupq_n_s32(1 << 21);
    const int32x4_t v15 = vdupq_n_s32(15);
    const int32x4_t v2g2 = vdupq_n_s32(2 * kDsaGamma2);
    const int32x4_t vqhalf = vdupq_n_s32((kDsaQ - 1) / 2);
    const int32x4_t vzero = vdupq_n_s32(0);
    const int32x4_t vone = vdupq_n_s32(1);
    const int32x4_t vmone = vdupq_n_s32(-1);
    for (int i = 0; i < 256; i += 8) {
        const int32x4_t v0 = vld1q_s32(w + i);
        const int32x4_t v1 = vld1q_s32(w + i + 4);
        const int32x4_t r0 = vaddq_s32(v0, vandq_s32(vshrq_n_s32(v0, 31), vq));
        const int32x4_t r1 = vaddq_s32(v1, vandq_s32(vshrq_n_s32(v1, 31), vq));
        int32x4_t h0 = vandq_s32(vshrq_n_s32(vmlaq_s32(v2p21, vshrq_n_s32(vaddq_s32(r0, v127), 7), v1025), 22), v15);
        int32x4_t h1 = vandq_s32(vshrq_n_s32(vmlaq_s32(v2p21, vshrq_n_s32(vaddq_s32(r1, v127), 7), v1025), 22), v15);
        int32x4_t lo0 = vmlsq_s32(r0, h0, v2g2);
        int32x4_t lo1 = vmlsq_s32(r1, h1, v2g2);
        lo0 = vsubq_s32(lo0, vandq_s32(vshrq_n_s32(vsubq_s32(vqhalf, lo0), 31), vq));
        lo1 = vsubq_s32(lo1, vandq_s32(vshrq_n_s32(vsubq_s32(vqhalf, lo1), 31), vq));
        const uint16x8_t h16 = vmovl_u8(vld1_u8(hints + i));
        const uint32x4_t hm0 = vtstq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(h16))), vone);
        const uint32x4_t hm1 = vtstq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(h16))), vone);
        const int32x4_t d0 = vbslq_s32(vcgtq_s32(lo0, vzero), vone, vmone);
        const int32x4_t d1 = vbslq_s32(vcgtq_s32(lo1, vzero), vone, vmone);
        const int32x4_t res0 = vbslq_s32(hm0, vandq_s32(vaddq_s32(h0, d0), v15), h0);
        const int32x4_t res1 = vbslq_s32(hm1, vandq_s32(vaddq_s32(h1, d1), v15), h1);
        const uint32x4_t even = vuzp1q_u32(vreinterpretq_u32_s32(res0), vreinterpretq_u32_s32(res1));
        const uint32x4_t odd  = vuzp2q_u32(vreinterpretq_u32_s32(res0), vreinterpretq_u32_s32(res1));
        const uint32x4_t nib  = vorrq_u32(even, vshlq_n_u32(odd, 4));
        const uint8x8_t packed = vqtbl1_u8(vreinterpretq_u8_u32(nib), vpack4);
        const std::uint32_t w4 = vget_lane_u32(vreinterpret_u32_u8(packed), 0);
        std::memcpy(out_w1_128 + (i >> 1), &w4, 4);
    }
#else
    for (int n = 0; n < 128; ++n) {
        const std::int32_t h0 = dsa_use_hint(dsa_freeze(w[2 * n + 0]), hints[2 * n + 0]);
        const std::int32_t h1 = dsa_use_hint(dsa_freeze(w[2 * n + 1]), hints[2 * n + 1]);
        out_w1_128[n] = static_cast<std::uint8_t>((h0 & 0x0F) | ((h1 & 0x0F) << 4));
    }
#endif
}

[[maybe_unused]] void dsa_poly_add_reduce(std::int32_t dst[256], const std::int32_t a[256], const std::int32_t b[256]) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t vhalf = vdupq_n_s32(1 << 22);
    for (int i = 0; i < 256; i += 4) {
        const int32x4_t v = vaddq_s32(vld1q_s32(a + i), vld1q_s32(b + i));
        const int32x4_t t = vshrq_n_s32(vaddq_s32(v, vhalf), 23);
        vst1q_s32(dst + i, vmlsq_s32(v, t, vq));
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi32(kDsaQ);
    const __m256i vhalf = _mm256_set1_epi32(1 << 22);
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i t = _mm256_srai_epi32(_mm256_add_epi32(v, vhalf), 23);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi32(v, _mm256_mullo_epi32(t, vq)));
    }
#else
    for (int i = 0; i < 256; ++i) dst[i] = dsa_reduce32(a[i] + b[i]);
#endif
}

[[maybe_unused]] void dsa_poly_sub_reduce(std::int32_t dst[256], const std::int32_t a[256], const std::int32_t b[256]) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int32x4_t vq = vdupq_n_s32(kDsaQ);
    const int32x4_t vhalf = vdupq_n_s32(1 << 22);
    for (int i = 0; i < 256; i += 4) {
        const int32x4_t v = vsubq_s32(vld1q_s32(a + i), vld1q_s32(b + i));
        const int32x4_t t = vshrq_n_s32(vaddq_s32(v, vhalf), 23);
        vst1q_s32(dst + i, vmlsq_s32(v, t, vq));
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi32(kDsaQ);
    const __m256i vhalf = _mm256_set1_epi32(1 << 22);
    for (int i = 0; i < 256; i += 8) {
        const __m256i v = _mm256_sub_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i)));
        const __m256i t = _mm256_srai_epi32(_mm256_add_epi32(v, vhalf), 23);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + i), _mm256_sub_epi32(v, _mm256_mullo_epi32(t, vq)));
    }
#else
    for (int i = 0; i < 256; ++i) dst[i] = dsa_reduce32(a[i] - b[i]);
#endif
}

// FIPS 204 Alg 30 RejNTTPoly (SHAKE128 rejection sampling into [0, q-1])
std::size_t dsa_rej_uniform(std::int32_t* dst, std::size_t filled, const std::uint8_t* buf, std::size_t len) noexcept {
    std::size_t pos = 0;
    while (filled < 256 && pos + 3 <= len) {
        std::uint32_t t = static_cast<std::uint32_t>(buf[pos]) |
                          (static_cast<std::uint32_t>(buf[pos + 1]) << 8) |
                          (static_cast<std::uint32_t>(buf[pos + 2] & 0x7Fu) << 16);
        pos += 3;
        if (t < static_cast<std::uint32_t>(kDsaQ)) {
            dst[filled++] = static_cast<std::int32_t>(t);
        }
    }
    return filled;
}

// Batched matrix A expansion (6x5 = 30 entries).
// On ARM64 FEAT_SHA3, pairs all 30 entries into 15 register-resident 5-block SHAKE128 x2 bursts!
void dsa_expand_matrix_a(std::span<const std::uint8_t, 32> rho, std::int32_t a_hat[6][5][256]) noexcept {
    std::array<std::pair<std::uint8_t, std::uint8_t>, 30> coords{};
    std::size_t idx = 0;
    for (std::uint8_t r = 0; r < kDsaK; ++r) {
        for (std::uint8_t s = 0; s < kDsaL; ++s) {
            coords[idx++] = {r, s};
        }
    }

#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (dsa_arm64_has_sha3())
#endif
    {
        for (std::size_t base = 0; base < 30; base += 2) {
            const auto [r0, s0] = coords[base + 0];
            const auto [r1, s1] = coords[base + 1];
            const std::uint16_t ij0 = static_cast<std::uint16_t>(s0 | (static_cast<std::uint16_t>(r0) << 8));
            const std::uint16_t ij1 = static_cast<std::uint16_t>(s1 | (static_cast<std::uint16_t>(r1) << 8));
            alignas(16) std::uint8_t b0[840], b1[840];
            alignas(64) std::uint64_t st2[50];
            fsus_shake128_x2_nblocks_arm64(rho.data(), ij0, ij1, b0, b1, st2, 5);
            std::size_t c0 = dsa_rej_uniform(a_hat[r0][s0], 0, b0, 840);
            std::size_t c1 = dsa_rej_uniform(a_hat[r1][s1], 0, b1, 840);
            while (c0 < 256 || c1 < 256) [[unlikely]] {
                fsus_keccak_f1600_x2_arm64(st2);
                alignas(16) std::uint8_t e0[168], e1[168];
                for (std::size_t w = 0; w < 21; ++w) {
                    write_u64_le(e0 + w * 8, st2[2 * w + 0]);
                    write_u64_le(e1 + w * 8, st2[2 * w + 1]);
                }
                if (c0 < 256) c0 = dsa_rej_uniform(a_hat[r0][s0], c0, e0, 168);
                if (c1 < 256) c1 = dsa_rej_uniform(a_hat[r1][s1], c1, e1, 168);
            }
        }
        return;
    }
#endif

    for (std::size_t base = 0; base < 28; base += 4) {
        std::array<std::array<std::uint8_t, 34>, 4> seeds{};
        for (std::size_t w = 0; w < 4; ++w) {
            std::memcpy(seeds[w].data(), rho.data(), 32);
            // FIPS 204 Alg 32: rho || IntegerToBytes(s, 1) || IntegerToBytes(r, 1) (col first, then row!)
            seeds[w][32] = coords[base + w].second;
            seeds[w][33] = coords[base + w].first;
        }
        Shake4x xof(168);
        xof.absorb_once(seeds[0], seeds[1], seeds[2], seeds[3]);
        std::array<std::size_t, 4> ctr{};
        alignas(8) std::uint8_t b0[168], b1[168], b2[168], b3[168];
        while (ctr[0] < 256 || ctr[1] < 256 || ctr[2] < 256 || ctr[3] < 256) {
            xof.squeeze_block(b0, b1, b2, b3);
            for (std::size_t w = 0; w < 4; ++w) {
                if (ctr[w] < 256) {
                    const std::uint8_t* blk = (w == 0) ? b0 : (w == 1) ? b1 : (w == 2) ? b2 : b3;
                    ctr[w] = dsa_rej_uniform(a_hat[coords[base + w].first][coords[base + w].second], ctr[w], blk, 168);
                }
            }
        }
    }

    // Remaining 2 entries: (5, 3) and (5, 4)
    for (std::size_t p = 28; p < 30; ++p) {
        std::array<std::uint8_t, 34> seed{};
        std::memcpy(seed.data(), rho.data(), 32);
        seed[32] = coords[p].second;
        seed[33] = coords[p].first;
        KeccakSponge sp(168, 0x1Fu);
        sp.absorb(seed);
        std::size_t ctr = 0;
        alignas(8) std::uint8_t blk[168];
        while (ctr < 256) {
            sp.squeeze(blk);
            ctr = dsa_rej_uniform(a_hat[coords[p].first][coords[p].second], ctr, blk, 168);
        }
    }
}

// FIPS 204 Alg 31 RejBoundedPoly for eta = 4 (SHAKE256, nibbles < 9 -> 4 - nibble)
std::size_t dsa_rej_eta4(std::int32_t* dst, std::size_t filled, const std::uint8_t* buf, std::size_t len) noexcept {
    for (std::size_t pos = 0; pos < len && filled < 256; ++pos) {
        const std::uint32_t t0 = buf[pos] & 0x0Fu;
        const std::uint32_t t1 = buf[pos] >> 4;
        if (t0 < 9u) dst[filled++] = 4 - static_cast<std::int32_t>(t0);
        if (filled < 256 && t1 < 9u) dst[filled++] = 4 - static_cast<std::int32_t>(t1);
    }
    return filled;
}

void dsa_expand_s_eta4(std::span<const std::uint8_t, 64> rho_prime, std::int32_t s1[5][256], std::int32_t s2[6][256]) noexcept {
    // 11 polynomials total (nonces 0..10): two 4x batches (0..3, 4..7) + one 4x batch (8..10 + dummy)
    std::int32_t dummy[256];
    std::array<std::int32_t*, 12> ptrs = {
        s1[0], s1[1], s1[2], s1[3],
        s1[4], s2[0], s2[1], s2[2],
        s2[3], s2[4], s2[5], dummy,
    };
    for (std::size_t base = 0; base < 12; base += 4) {
        std::array<std::array<std::uint8_t, 66>, 4> seeds{};
        for (std::size_t w = 0; w < 4; ++w) {
            std::memcpy(seeds[w].data(), rho_prime.data(), 64);
            const std::uint16_t nonce = static_cast<std::uint16_t>(base + w);
            seeds[w][64] = static_cast<std::uint8_t>(nonce & 0xFFu);
            seeds[w][65] = static_cast<std::uint8_t>(nonce >> 8);
        }
        Shake4x xof(136);
        xof.absorb_once(seeds[0], seeds[1], seeds[2], seeds[3]);
        std::array<std::size_t, 4> ctr{};
        if (base == 8) ctr[3] = 256; // skip dummy
        alignas(8) std::uint8_t b0[136], b1[136], b2[136], b3[136];
        while (ctr[0] < 256 || ctr[1] < 256 || ctr[2] < 256 || ctr[3] < 256) {
            xof.squeeze_block(b0, b1, b2, b3);
            for (std::size_t w = 0; w < 4; ++w) {
                if (ctr[w] < 256) {
                    const std::uint8_t* blk = (w == 0) ? b0 : (w == 1) ? b1 : (w == 2) ? b2 : b3;
                    ctr[w] = dsa_rej_eta4(ptrs[base + w], ctr[w], blk, 136);
                }
            }
        }
        sec::secure_zero(seeds.data(), sizeof(seeds));
        sec::secure_zero(b0, sizeof(b0));
        sec::secure_zero(b1, sizeof(b1));
        sec::secure_zero(b2, sizeof(b2));
        sec::secure_zero(b3, sizeof(b3));
    }
    sec::secure_zero(dummy, sizeof(dummy));
}

// Packing & unpacking codecs (exact FIPS 204 bit layouts for ML-DSA-65)
void dsa_pack_t1(std::uint8_t* out320, const std::int32_t p[256]) noexcept {
    for (std::size_t i = 0; i < 64; ++i) {
        const std::uint32_t a0 = static_cast<std::uint32_t>(p[4 * i + 0]);
        const std::uint32_t a1 = static_cast<std::uint32_t>(p[4 * i + 1]);
        const std::uint32_t a2 = static_cast<std::uint32_t>(p[4 * i + 2]);
        const std::uint32_t a3 = static_cast<std::uint32_t>(p[4 * i + 3]);
        out320[5 * i + 0] = static_cast<std::uint8_t>(a0);
        out320[5 * i + 1] = static_cast<std::uint8_t>((a0 >> 8) | (a1 << 2));
        out320[5 * i + 2] = static_cast<std::uint8_t>((a1 >> 6) | (a2 << 4));
        out320[5 * i + 3] = static_cast<std::uint8_t>((a2 >> 4) | (a3 << 6));
        out320[5 * i + 4] = static_cast<std::uint8_t>(a3 >> 2);
    }
}

void dsa_unpack_t1(std::int32_t p[256], const std::uint8_t* in320) noexcept {
    for (std::size_t i = 0; i < 64; ++i) {
        p[4 * i + 0] = static_cast<std::int32_t>((static_cast<std::uint32_t>(in320[5 * i + 0]) | (static_cast<std::uint32_t>(in320[5 * i + 1]) << 8)) & 0x3FFu);
        p[4 * i + 1] = static_cast<std::int32_t>(((static_cast<std::uint32_t>(in320[5 * i + 1]) >> 2) | (static_cast<std::uint32_t>(in320[5 * i + 2]) << 6)) & 0x3FFu);
        p[4 * i + 2] = static_cast<std::int32_t>(((static_cast<std::uint32_t>(in320[5 * i + 2]) >> 4) | (static_cast<std::uint32_t>(in320[5 * i + 3]) << 4)) & 0x3FFu);
        p[4 * i + 3] = static_cast<std::int32_t>(((static_cast<std::uint32_t>(in320[5 * i + 3]) >> 6) | (static_cast<std::uint32_t>(in320[5 * i + 4]) << 2)) & 0x3FFu);
    }
}

void dsa_pack_t0(std::uint8_t* out416, const std::int32_t p[256]) noexcept {
    for (std::size_t i = 0; i < 32; ++i) {
        std::uint32_t t[8];
        for (std::size_t j = 0; j < 8; ++j) t[j] = static_cast<std::uint32_t>((1 << 12) - p[8 * i + j]);
        out416[13 * i + 0]  = static_cast<std::uint8_t>(t[0]);
        out416[13 * i + 1]  = static_cast<std::uint8_t>((t[0] >> 8) | (t[1] << 5));
        out416[13 * i + 2]  = static_cast<std::uint8_t>(t[1] >> 3);
        out416[13 * i + 3]  = static_cast<std::uint8_t>((t[1] >> 11) | (t[2] << 2));
        out416[13 * i + 4]  = static_cast<std::uint8_t>((t[2] >> 6) | (t[3] << 7));
        out416[13 * i + 5]  = static_cast<std::uint8_t>(t[3] >> 1);
        out416[13 * i + 6]  = static_cast<std::uint8_t>((t[3] >> 9) | (t[4] << 4));
        out416[13 * i + 7]  = static_cast<std::uint8_t>(t[4] >> 4);
        out416[13 * i + 8]  = static_cast<std::uint8_t>((t[4] >> 12) | (t[5] << 1));
        out416[13 * i + 9]  = static_cast<std::uint8_t>((t[5] >> 7) | (t[6] << 6));
        out416[13 * i + 10] = static_cast<std::uint8_t>(t[6] >> 2);
        out416[13 * i + 11] = static_cast<std::uint8_t>((t[6] >> 10) | (t[7] << 3));
        out416[13 * i + 12] = static_cast<std::uint8_t>(t[7] >> 5);
    }
}

void dsa_unpack_t0(std::int32_t p[256], const std::uint8_t* in416) noexcept {
    for (std::size_t i = 0; i < 32; ++i) {
        const std::uint8_t* s = in416 + 13 * i;
        std::uint32_t t[8];
        t[0] = (static_cast<std::uint32_t>(s[0]) | (static_cast<std::uint32_t>(s[1]) << 8)) & 0x1FFFu;
        t[1] = ((static_cast<std::uint32_t>(s[1]) >> 5) | (static_cast<std::uint32_t>(s[2]) << 3) | (static_cast<std::uint32_t>(s[3]) << 11)) & 0x1FFFu;
        t[2] = ((static_cast<std::uint32_t>(s[3]) >> 2) | (static_cast<std::uint32_t>(s[4]) << 6)) & 0x1FFFu;
        t[3] = ((static_cast<std::uint32_t>(s[4]) >> 7) | (static_cast<std::uint32_t>(s[5]) << 1) | (static_cast<std::uint32_t>(s[6]) << 9)) & 0x1FFFu;
        t[4] = ((static_cast<std::uint32_t>(s[6]) >> 4) | (static_cast<std::uint32_t>(s[7]) << 4) | (static_cast<std::uint32_t>(s[8]) << 12)) & 0x1FFFu;
        t[5] = ((static_cast<std::uint32_t>(s[8]) >> 1) | (static_cast<std::uint32_t>(s[9]) << 7)) & 0x1FFFu;
        t[6] = ((static_cast<std::uint32_t>(s[9]) >> 6) | (static_cast<std::uint32_t>(s[10]) << 2) | (static_cast<std::uint32_t>(s[11]) << 10)) & 0x1FFFu;
        t[7] = ((static_cast<std::uint32_t>(s[11]) >> 3) | (static_cast<std::uint32_t>(s[12]) << 5)) & 0x1FFFu;
        for (std::size_t j = 0; j < 8; ++j) p[8 * i + j] = (1 << 12) - static_cast<std::int32_t>(t[j]);
    }
}

void dsa_pack_eta4(std::uint8_t* out128, const std::int32_t p[256]) noexcept {
    for (std::size_t i = 0; i < 128; ++i) {
        const std::uint8_t t0 = static_cast<std::uint8_t>(kDsaEta - p[2 * i + 0]);
        const std::uint8_t t1 = static_cast<std::uint8_t>(kDsaEta - p[2 * i + 1]);
        out128[i] = static_cast<std::uint8_t>(t0 | (t1 << 4));
    }
}

void dsa_unpack_eta4(std::int32_t p[256], const std::uint8_t* in128) noexcept {
    for (std::size_t i = 0; i < 128; ++i) {
        p[2 * i + 0] = kDsaEta - static_cast<std::int32_t>(in128[i] & 0x0Fu);
        p[2 * i + 1] = kDsaEta - static_cast<std::int32_t>(in128[i] >> 4);
    }
}

// 20-bit packing for z and y (gamma1 = 2^19 -> 640 bytes per poly; 4 coeffs -> 10 bytes via 64+16-bit stores!)
void dsa_pack_z20(std::uint8_t* out640, const std::int32_t p[256]) noexcept {
    for (std::size_t i = 0; i < 64; ++i) {
        const std::uint64_t t0 = static_cast<std::uint32_t>(kDsaGamma1 - p[4 * i + 0]);
        const std::uint64_t t1 = static_cast<std::uint32_t>(kDsaGamma1 - p[4 * i + 1]);
        const std::uint64_t t2 = static_cast<std::uint32_t>(kDsaGamma1 - p[4 * i + 2]);
        const std::uint64_t t3 = static_cast<std::uint32_t>(kDsaGamma1 - p[4 * i + 3]);
        const std::uint64_t w0 = t0 | (t1 << 20) | (t2 << 40) | ((t3 & 0xFULL) << 60);
        const std::uint16_t w1 = static_cast<std::uint16_t>(t3 >> 4);
        std::memcpy(out640 + 10 * i + 0, &w0, 8);
        std::memcpy(out640 + 10 * i + 8, &w1, 2);
    }
}

void dsa_unpack_z20(std::int32_t p[256], const std::uint8_t* in640) noexcept {
#if defined(__aarch64__)
    static constexpr std::uint8_t kIdx[16] = {
        0, 1, 2, 255,  2, 3, 4, 255,  5, 6, 7, 255,  7, 8, 9, 255
    };
    static constexpr std::int32_t kShift[4] = {0, -4, 0, -4};
    const uint8x16_t vidx = vld1q_u8(kIdx);
    const int32x4_t vshift = vld1q_s32(kShift);
    const uint32x4_t vmask = vdupq_n_u32(0xFFFFFu);
    const int32x4_t vgamma1 = vdupq_n_s32(kDsaGamma1);
    for (std::size_t i = 0; i < 63; ++i) {
        const uint8x16_t raw = vld1q_u8(in640 + 10 * i);
        const uint32x4_t u = vandq_u32(vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(raw, vidx)), vshift), vmask);
        vst1q_s32(p + 4 * i, vsubq_s32(vgamma1, vreinterpretq_s32_u32(u)));
    }
    for (std::size_t i = 126; i < 128; ++i) {
        const std::uint8_t* s = in640 + 5 * i;
        const std::uint32_t t0 = (static_cast<std::uint32_t>(s[0]) | (static_cast<std::uint32_t>(s[1]) << 8) | (static_cast<std::uint32_t>(s[2]) << 16)) & 0xFFFFFu;
        const std::uint32_t t1 = ((static_cast<std::uint32_t>(s[2]) >> 4) | (static_cast<std::uint32_t>(s[3]) << 4) | (static_cast<std::uint32_t>(s[4]) << 12)) & 0xFFFFFu;
        p[2 * i + 0] = kDsaGamma1 - static_cast<std::int32_t>(t0);
        p[2 * i + 1] = kDsaGamma1 - static_cast<std::int32_t>(t1);
    }
#else
    for (std::size_t i = 0; i < 128; ++i) {
        const std::uint8_t* s = in640 + 5 * i;
        const std::uint32_t t0 = (static_cast<std::uint32_t>(s[0]) | (static_cast<std::uint32_t>(s[1]) << 8) | (static_cast<std::uint32_t>(s[2]) << 16)) & 0xFFFFFu;
        const std::uint32_t t1 = ((static_cast<std::uint32_t>(s[2]) >> 4) | (static_cast<std::uint32_t>(s[3]) << 4) | (static_cast<std::uint32_t>(s[4]) << 12)) & 0xFFFFFu;
        p[2 * i + 0] = kDsaGamma1 - static_cast<std::int32_t>(t0);
        p[2 * i + 1] = kDsaGamma1 - static_cast<std::int32_t>(t1);
    }
#endif
}

// Vectorized constant-time MakeHint across 256 coeffs; returns hint count!
[[nodiscard]] std::size_t dsa_poly_make_hint(
    std::uint8_t out_hints[256],
    const std::int32_t r0_poly[256],
    const std::int32_t ct0_poly[256],
    const std::int32_t w1_poly[256]) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    static constexpr std::uint8_t kPack4[8] = {0, 4, 8, 12, 0, 0, 0, 0};
    const uint8x8_t vpack4 = vld1_u8(kPack4);
    const int32x4_t vg2 = vdupq_n_s32(kDsaGamma2);
    const int32x4_t vng2 = vdupq_n_s32(-kDsaGamma2);
    const int32x4_t vzero = vdupq_n_s32(0);
    uint32x4_t vweight = vdupq_n_u32(0);
    for (int n = 0; n < 256; n += 4) {
        const int32x4_t v = vaddq_s32(vld1q_s32(r0_poly + n), vld1q_s32(ct0_poly + n));
        const int32x4_t w1 = vld1q_s32(w1_poly + n);
        const uint32x4_t hi_out = vcgtq_s32(v, vg2);
        const uint32x4_t lo_out = vcltq_s32(v, vng2);
        const uint32x4_t eq_neg = vandq_u32(vceqq_s32(v, vng2), vmvnq_u32(vceqq_s32(w1, vzero)));
        const uint32x4_t hb = vshrq_n_u32(vorrq_u32(vorrq_u32(hi_out, lo_out), eq_neg), 31);
        vweight = vaddq_u32(vweight, hb);
        const uint8x8_t packed = vqtbl1_u8(vreinterpretq_u8_u32(hb), vpack4);
        const std::uint32_t w4 = vget_lane_u32(vreinterpret_u32_u8(packed), 0);
        std::memcpy(out_hints + n, &w4, 4);
    }
    return static_cast<std::size_t>(vaddvq_u32(vweight));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vg2 = _mm256_set1_epi32(kDsaGamma2);
    const __m256i vng2 = _mm256_set1_epi32(-kDsaGamma2);
    const __m256i vzero = _mm256_setzero_si256();
    const __m256i vone = _mm256_set1_epi32(1);
    std::size_t weight = 0;
    alignas(32) std::uint32_t tmp[8];
    for (int n = 0; n < 256; n += 8) {
        const __m256i v = _mm256_add_epi32(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r0_poly + n)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(ct0_poly + n)));
        const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1_poly + n));
        const __m256i hi_out = _mm256_cmpgt_epi32(v, vg2);
        const __m256i lo_out = _mm256_cmpgt_epi32(vng2, v);
        const __m256i eq_neg = _mm256_andnot_si256(_mm256_cmpeq_epi32(w1, vzero), _mm256_cmpeq_epi32(v, vng2));
        const __m256i hb = _mm256_and_si256(_mm256_or_si256(_mm256_or_si256(hi_out, lo_out), eq_neg), vone);
        _mm256_store_si256(reinterpret_cast<__m256i*>(tmp), hb);
        for (int k = 0; k < 8; ++k) {
            out_hints[n + k] = static_cast<std::uint8_t>(tmp[k]);
            weight += tmp[k];
        }
    }
    return weight;
#else
    std::size_t weight = 0;
    for (int n = 0; n < 256; ++n) {
        const std::int32_t v = r0_poly[n] + ct0_poly[n];
        constexpr std::uint32_t kBias = 1u << 25;
        const std::uint32_t vu = static_cast<std::uint32_t>(v) + kBias;
        const std::uint32_t hi_out = sec::ct_lt_u32(kBias + static_cast<std::uint32_t>(kDsaGamma2), vu);
        const std::uint32_t lo_out = sec::ct_lt_u32(vu, kBias - static_cast<std::uint32_t>(kDsaGamma2));
        const std::uint32_t eq_neg = sec::ct_eq_u32(static_cast<std::uint32_t>(v), static_cast<std::uint32_t>(-kDsaGamma2)) &
                                     sec::ct_is_nonzero_u32(static_cast<std::uint32_t>(w1_poly[n]));
        const std::uint8_t hb = static_cast<std::uint8_t>((hi_out | lo_out | eq_neg) & 1u);
        out_hints[n] = hb;
        weight += hb;
    }
    return weight;
#endif
}

// 4-bit packing for w1 (coeffs in [0, 15], 128 bytes per poly -> 768 bytes for k=6)
[[maybe_unused]] void dsa_pack_w1(std::uint8_t* out128, const std::int32_t p[256]) noexcept {
    for (std::size_t i = 0; i < 128; ++i) {
        out128[i] = static_cast<std::uint8_t>((p[2 * i + 0] & 0x0F) | ((p[2 * i + 1] & 0x0F) << 4));
    }
}

// Batched ExpandMask for l=5 (gamma1 = 2^19, 640 bytes/poly)
void dsa_expand_mask_l5(
    std::span<const std::uint8_t, 64> rho_pp,
    std::uint16_t kappa,
    std::int32_t y[5][256]) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (dsa_arm64_has_sha3())
#endif
    {
        alignas(16) std::uint8_t b0[640], b1[640];
        fsus_shake256_x2_mask640_arm64(rho_pp.data(), static_cast<std::uint16_t>(kappa + 0), static_cast<std::uint16_t>(kappa + 1), b0, b1);
        dsa_unpack_z20(y[0], b0);
        dsa_unpack_z20(y[1], b1);
        fsus_shake256_x2_mask640_arm64(rho_pp.data(), static_cast<std::uint16_t>(kappa + 2), static_cast<std::uint16_t>(kappa + 3), b0, b1);
        dsa_unpack_z20(y[2], b0);
        dsa_unpack_z20(y[3], b1);
        fsus_shake256_x1_mask640_arm64(rho_pp.data(), static_cast<std::uint16_t>(kappa + 4), b0);
        dsa_unpack_z20(y[4], b0);
        sec::secure_zero(b0, sizeof(b0));
        sec::secure_zero(b1, sizeof(b1));
        return;
    }
#endif
    std::array<std::array<std::uint8_t, 66>, 4> seeds{};
    for (std::size_t w = 0; w < 4; ++w) {
        std::memcpy(seeds[w].data(), rho_pp.data(), 64);
        const std::uint16_t n = static_cast<std::uint16_t>(kappa + w);
        seeds[w][64] = static_cast<std::uint8_t>(n & 0xFFu);
        seeds[w][65] = static_cast<std::uint8_t>(n >> 8);
    }
    Shake4x xof(136);
    xof.absorb_once(seeds[0], seeds[1], seeds[2], seeds[3]);
    alignas(8) std::array<std::uint8_t, 640> b0{}, b1{}, b2{}, b3{};
    xof.squeeze_bytes(b0, b1, b2, b3);
    dsa_unpack_z20(y[0], b0.data());
    dsa_unpack_z20(y[1], b1.data());
    dsa_unpack_z20(y[2], b2.data());
    dsa_unpack_z20(y[3], b3.data());

    // 5th polynomial y[4]
    std::array<std::uint8_t, 66> s4{};
    std::memcpy(s4.data(), rho_pp.data(), 64);
    const std::uint16_t n4 = static_cast<std::uint16_t>(kappa + 4);
    s4[64] = static_cast<std::uint8_t>(n4 & 0xFFu);
    s4[65] = static_cast<std::uint8_t>(n4 >> 8);
    alignas(8) std::array<std::uint8_t, 640> b4{};
    shake256(s4, b4);
    dsa_unpack_z20(y[4], b4.data());

    sec::secure_zero(seeds.data(), sizeof(seeds));
    sec::secure_zero(s4);
    sec::secure_zero(b0);
    sec::secure_zero(b1);
    sec::secure_zero(b2);
    sec::secure_zero(b3);
    sec::secure_zero(b4);
}

// FIPS 204 Alg 29 SampleInBall (tau = 49, c_tilde = 48 B)
void dsa_sample_in_ball(std::int32_t c[256], std::span<const std::uint8_t, kDsaCTilde> c_tilde) noexcept {
    std::memset(c, 0, 256 * sizeof(std::int32_t));
    KeccakSponge sp(136, 0x1Fu);
    sp.absorb(c_tilde);
    alignas(8) std::uint8_t buf[136];
    sp.squeeze(buf);

    std::uint64_t signs = read_u64_le(buf);
    std::size_t pos = 8;
    for (std::size_t i = 256 - kDsaTau; i < 256; ++i) {
        std::uint8_t j = 0;
        do {
            if (pos >= 136) {
                sp.squeeze(buf);
                pos = 0;
            }
            j = buf[pos++];
        } while (j > i);
        c[i] = c[j];
        c[j] = 1 - 2 * static_cast<std::int32_t>(signs & 1ULL);
        signs >>= 1;
    }
}

void dsa_compute_mu(
    std::span<const std::uint8_t, 64> tr,
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t> ctx,
    bool external_domain_sep,
    std::span<std::uint8_t, 64> out_mu) noexcept {
    KeccakSponge sp(136, 0x1Fu);
    sp.absorb(tr);
    if (external_domain_sep) {
        const std::array<std::uint8_t, 2> dom = {0x00u, static_cast<std::uint8_t>(ctx.size())};
        sp.absorb(dom);
        if (!ctx.empty()) sp.absorb(ctx);
    }
    if (!msg.empty()) sp.absorb(msg);
    sp.squeeze(out_mu);
}

// Encode ML-DSA-65 signature (c_tilde[48] || z[3200] || hints[61] = 3309 B)
void dsa_pack_sig(
    std::span<std::uint8_t, kMlDsa65SigBytes> out,
    std::span<const std::uint8_t, kDsaCTilde> c_tilde,
    const std::int32_t z[5][256],
    const std::uint8_t h[6][256]) noexcept {
    std::memcpy(out.data(), c_tilde.data(), kDsaCTilde);
    for (std::size_t i = 0; i < kDsaL; ++i) {
        dsa_pack_z20(out.data() + kDsaCTilde + i * 640, z[i]);
    }
    std::uint8_t* hbuf = out.data() + kDsaCTilde + kDsaL * 640;
    std::memset(hbuf, 0, kDsaOmega + kDsaK);
    std::size_t k = 0;
    for (std::size_t i = 0; i < kDsaK; ++i) {
        for (std::size_t j = 0; j < 256; ++j) {
            if (h[i][j] != 0) {
                hbuf[k++] = static_cast<std::uint8_t>(j);
            }
        }
        hbuf[kDsaOmega + i] = static_cast<std::uint8_t>(k);
    }
}

[[nodiscard]] bool dsa_unpack_sig(
    std::span<const std::uint8_t, kMlDsa65SigBytes> sig,
    std::span<std::uint8_t, kDsaCTilde> c_tilde,
    std::int32_t z[5][256],
    std::uint8_t h[6][256]) noexcept {
    std::memcpy(c_tilde.data(), sig.data(), kDsaCTilde);
    for (std::size_t i = 0; i < kDsaL; ++i) {
        dsa_unpack_z20(z[i], sig.data() + kDsaCTilde + i * 640);
    }
    const std::uint8_t* hbuf = sig.data() + kDsaCTilde + kDsaL * 640;
    std::memset(h, 0, kDsaK * 256);
    std::size_t k = 0;
    for (std::size_t i = 0; i < kDsaK; ++i) {
        const std::size_t limit = hbuf[kDsaOmega + i];
        if (limit < k || limit > kDsaOmega) return false;
        for (std::size_t j = k; j < limit; ++j) {
            if (j > k && hbuf[j] <= hbuf[j - 1]) return false; // strict ascending index order
            h[i][hbuf[j]] = 1u;
        }
        k = limit;
    }
    // All remaining hint slots MUST be zero (canonical encoding check per FIPS 204)
    for (std::size_t j = k; j < kDsaOmega; ++j) {
        if (hbuf[j] != 0u) return false;
    }
    return true;
}

} // namespace

// =============================================================================
// ML-DSA-65 Key Generation & Pre-Expanded HFT Contexts
// =============================================================================
MlDsa65KeyPair ml_dsa_65_keygen_internal(std::span<const std::uint8_t, 32> xi) noexcept {
    MlDsa65KeyPair kp{};
    std::memcpy(kp.seed.data(), xi.data(), 32);

    // (rho, rho', K) = SHAKE256(xi || byte(k=6) || byte(l=5), 128)
    sec::SecretBytes<34> xi_dom{};
    std::memcpy(xi_dom.data(), xi.data(), 32);
    xi_dom[32] = static_cast<std::uint8_t>(kDsaK);
    xi_dom[33] = static_cast<std::uint8_t>(kDsaL);
    sec::SecretBytes<128> seedbuf{};
    shake256(xi_dom.cspan(), seedbuf.span());

    std::array<std::uint8_t, 32> rho{};
    sec::SecretBytes<64> rho_prime{};
    sec::SecretBytes<32> K{};
    std::memcpy(rho.data(), seedbuf.data(), 32);
    std::memcpy(rho_prime.data(), seedbuf.data() + 32, 64);
    std::memcpy(K.data(), seedbuf.data() + 96, 32);

    alignas(64) std::int32_t a_hat[6][5][256];
    dsa_expand_matrix_a(rho, a_hat);

    alignas(64) std::int32_t s1[5][256], s2[6][256], s1_hat[5][256];
    dsa_expand_s_eta4(rho_prime.cspan(), s1, s2);
    std::memcpy(s1_hat, s1, sizeof(s1));
    for (std::size_t j = 0; j < kDsaL; ++j) dsa_poly_ntt(s1_hat[j]);

    // t = NTT^-1(A_hat * s1_hat) + s2, then Power2Round -> (t1, t0)
    alignas(64) std::int32_t t[6][256], t1[6][256], t0[6][256];
    for (std::size_t i = 0; i < kDsaK; ++i) {
        dsa_polyvec_dot5(t[i], a_hat[i], s1_hat);
        dsa_poly_invntt(t[i]);
        for (int n = 0; n < 256; ++n) {
            const std::int32_t canon = dsa_freeze(t[i][n] + s2[i][n]);
            dsa_power2round(canon, t1[i][n], t0[i][n]);
        }
    }

    // pk = rho (32) || pack_t1(t1) (6 * 320 = 1920) = 1952 B
    std::memcpy(kp.pk.data(), rho.data(), 32);
    for (std::size_t i = 0; i < kDsaK; ++i) {
        dsa_pack_t1(kp.pk.data() + 32 + i * 320, t1[i]);
    }

    // tr = SHAKE256(pk, 64)
    std::array<std::uint8_t, 64> tr{};
    shake256(kp.pk, tr);

    // sk = rho (32) || K (32) || tr (64) || s1 (640) || s2 (768) || t0 (2496) = 4032 B
    std::size_t off = 0;
    std::memcpy(kp.sk.data() + off, rho.data(), 32); off += 32;
    std::memcpy(kp.sk.data() + off, K.data(), 32);   off += 32;
    std::memcpy(kp.sk.data() + off, tr.data(), 64);  off += 64;
    for (std::size_t j = 0; j < kDsaL; ++j) { dsa_pack_eta4(kp.sk.data() + off, s1[j]); off += 128; }
    for (std::size_t i = 0; i < kDsaK; ++i) { dsa_pack_eta4(kp.sk.data() + off, s2[i]); off += 128; }
    for (std::size_t i = 0; i < kDsaK; ++i) { dsa_pack_t0(kp.sk.data() + off, t0[i]);   off += 416; }

    sec::secure_zero(s1, sizeof(s1));
    sec::secure_zero(s2, sizeof(s2));
    sec::secure_zero(s1_hat, sizeof(s1_hat));
    sec::secure_zero(t, sizeof(t));
    sec::secure_zero(t0, sizeof(t0));
    return kp;
}

MlDsa65KeyPair ml_dsa_65_keygen() {
    sec::SecretBytes<32> xi{};
    drbg::fill_random(xi.span());
    auto kp = ml_dsa_65_keygen_internal(xi.cspan());

    // FIPS 140-3 Pair-Wise Consistency Test (PCT) on every newly generated keypair
    static constexpr std::array<std::uint8_t, 16> kPctMsg = {
        'f','s','u','s','b','l','o','g','-','p','c','t','-','v','3','!'
    };
    std::array<std::uint8_t, kMlDsa65SigBytes> sig{};
    std::array<std::uint8_t, 32> zero_rnd{};
    if (!ml_dsa_65_sign_internal(kp.sk.cspan(), kPctMsg, {}, zero_rnd, sig, true) ||
        !ml_dsa_65_verify(kp.pk, kPctMsg, sig, {}, true)) {
        kp.sk.wipe();
        kp.seed.wipe();
        throw std::runtime_error("FIPS 140-3 PCT failed for ML-DSA-65 key generation.");
    }
    return kp;
}

void MlDsa65SigningContext::wipe() noexcept {
    sec::secure_zero(a_hat_, sizeof(a_hat_));
    sec::secure_zero(s1_hat_, sizeof(s1_hat_));
    sec::secure_zero(s2_hat_, sizeof(s2_hat_));
    sec::secure_zero(t0_hat_, sizeof(t0_hat_));
    sec::secure_zero(t1_2d_hat_, sizeof(t1_2d_hat_));
    K_.wipe();
    sec::secure_zero(tr_);
    pk_.fill(0);
    initialized_ = false;
}

bool MlDsa65SigningContext::init_from_sk(std::span<const std::uint8_t, kMlDsa65SkBytes> sk) noexcept {
    wipe();
    std::array<std::uint8_t, 32> rho{};
    std::memcpy(rho.data(), sk.data(), 32);
    std::memcpy(K_.data(), sk.data() + 32, 32);
    std::memcpy(tr_.data(), sk.data() + 64, 64);

    // Validate s1, s2 nibbles are strictly in [0, 8]
    std::size_t off = 128;
    for (std::size_t j = 0; j < kDsaL; ++j) {
        for (std::size_t b = 0; b < 128; ++b) {
            if ((sk[off + b] & 0x0Fu) > 8u || (sk[off + b] >> 4) > 8u) { wipe(); return false; }
        }
        dsa_unpack_eta4(s1_hat_[j], sk.data() + off);
        off += 128;
    }
    for (std::size_t i = 0; i < kDsaK; ++i) {
        for (std::size_t b = 0; b < 128; ++b) {
            if ((sk[off + b] & 0x0Fu) > 8u || (sk[off + b] >> 4) > 8u) { wipe(); return false; }
        }
        dsa_unpack_eta4(s2_hat_[i], sk.data() + off);
        off += 128;
    }
    for (std::size_t i = 0; i < kDsaK; ++i) {
        dsa_unpack_t0(t0_hat_[i], sk.data() + off);
        off += 416;
    }

    dsa_expand_matrix_a(rho, a_hat_);
    for (std::size_t j = 0; j < kDsaL; ++j) dsa_poly_ntt(s1_hat_[j]);

    // Reconstruct pk (rho || t1) and cache t1*2^13 in NTT domain for optional verify-after-sign!
    alignas(64) std::int32_t t_poly[256], t1_poly[256];
    std::memcpy(pk_.data(), rho.data(), 32);
    for (std::size_t i = 0; i < kDsaK; ++i) {
        dsa_polyvec_dot5(t_poly, a_hat_[i], s1_hat_);
        dsa_poly_invntt(t_poly);
        for (int n = 0; n < 256; ++n) {
            const std::int32_t canon = dsa_freeze(t_poly[n] + s2_hat_[i][n]);
            std::int32_t t0_chk = 0;
            dsa_power2round(canon, t1_poly[n], t0_chk);
            if (t0_chk != t0_hat_[i][n]) {
                sec::secure_zero(t_poly, sizeof(t_poly));
                wipe();
                return false; // sk consistency failure
            }
            t1_2d_hat_[i][n] = t1_poly[n] << 13;
        }
        dsa_pack_t1(pk_.data() + 32 + i * 320, t1_poly);
        dsa_poly_ntt(t1_2d_hat_[i]);
        dsa_poly_ntt(s2_hat_[i]);
        dsa_poly_ntt(t0_hat_[i]);
    }
    sec::secure_zero(t_poly, sizeof(t_poly));

    // Verify stored tr matches SHAKE256(pk, 64)
    std::array<std::uint8_t, 64> tr_calc{};
    shake256(pk_, tr_calc);
    if (!sec::ct_equal(tr_calc, tr_)) {
        wipe();
        return false;
    }

    initialized_ = true;
    return true;
}

bool MlDsa65SigningContext::init_from_seed(std::span<const std::uint8_t, kMlDsa65SeedBytes> seed) noexcept {
    auto kp = ml_dsa_65_keygen_internal(seed);
    return init_from_sk(kp.sk.cspan());
}

bool MlDsa65SigningContext::sign_internal(
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t> ctx,
    std::span<const std::uint8_t, 32> rnd,
    std::span<std::uint8_t, kMlDsa65SigBytes> out_sig,
    bool external_domain_sep) const noexcept {
    if (!initialized_ || ctx.size() > 255) return false;

    std::array<std::uint8_t, 64> mu{};
    dsa_compute_mu(tr_, msg, ctx, external_domain_sep, mu);

    // rho'' = SHAKE256(K || rnd || mu, 64)
    sec::SecretBytes<128> krm{};
    std::memcpy(krm.data(), K_.data(), 32);
    std::memcpy(krm.data() + 32, rnd.data(), 32);
    std::memcpy(krm.data() + 64, mu.data(), 64);
    sec::SecretBytes<64> rho_pp{};
    shake256(krm.cspan(), rho_pp.span());

    alignas(64) std::int32_t y[5][256], y_hat[5][256];
    alignas(64) std::int32_t w[6][256], w1[6][256], w0[6][256];
    alignas(64) std::int32_t c_poly[256], c_qinv[256], z[5][256], h_poly[6][256], ct0[6][256];
    alignas(64) std::uint8_t ch_buf[64 + kDsaK * 128];
    std::memcpy(ch_buf, mu.data(), 64);
    std::array<std::uint8_t, kDsaCTilde> c_tilde{};
    std::uint8_t hints[6][256];

    std::uint16_t kappa = 0;
    for (int attempt = 0; attempt < 1024; ++attempt) {
        dsa_expand_mask_l5(rho_pp.cspan(), kappa, y);
        kappa = static_cast<std::uint16_t>(kappa + kDsaL);

        std::memcpy(y_hat, y, sizeof(y));
        for (std::size_t j = 0; j < kDsaL; ++j) dsa_poly_ntt(y_hat[j]);

        // w = NTT^-1(A_hat * y_hat) via fused 5-way lazy 64-bit dot product!
        for (std::size_t i = 0; i < kDsaK; ++i) {
            dsa_polyvec_dot5(w[i], a_hat_[i], y_hat);
            dsa_poly_invntt(w[i]);
            dsa_freeze_decompose_pack_w1(w[i], w1[i], w0[i], ch_buf + 64 + i * 128);
        }

        // c_tilde = SHAKE256(mu || w1Encode(w1), 48) over pre-staged contiguous 832 B buffer
        shake256(ch_buf, c_tilde);

        dsa_sample_in_ball(c_poly, c_tilde);
        dsa_poly_ntt(c_poly);
        dsa_poly_precompute_qinv(c_qinv, c_poly);

        // z = y + NTT^-1(c_hat * s1_hat); reject if ||z||_inf >= gamma1 - beta
        bool reject = false;
        for (std::size_t j = 0; j < kDsaL; ++j) {
            dsa_poly_pointwise_c(z[j], s1_hat_[j], c_poly, c_qinv);
            dsa_poly_invntt(z[j]);
            if (dsa_poly_add_reduce_chknorm(z[j], z[j], y[j], kDsaGamma1 - kDsaBeta)) {
                reject = true;
                break;
            }
        }
        if (reject) continue;

        // r0 = LowBits(w - c*s2) = w0 - NTT^-1(c_hat * s2_hat); reject if ||r0||_inf >= gamma2 - beta
        for (std::size_t i = 0; i < kDsaK; ++i) {
            dsa_poly_pointwise_c(h_poly[i], s2_hat_[i], c_poly, c_qinv);
            dsa_poly_invntt(h_poly[i]);
            if (dsa_poly_sub_reduce_chknorm(h_poly[i], w0[i], h_poly[i], kDsaGamma2 - kDsaBeta)) {
                reject = true;
                break;
            }
        }
        if (reject) continue;

        // c*t0; reject if ||c*t0||_inf >= gamma2; compute hints and check weight <= omega = 55
        std::size_t hint_weight = 0;
        for (std::size_t i = 0; i < kDsaK; ++i) {
            dsa_poly_pointwise_c(ct0[i], t0_hat_[i], c_poly, c_qinv);
            dsa_poly_invntt(ct0[i]);
            if (dsa_poly_reduce_chknorm(ct0[i], kDsaGamma2)) {
                reject = true;
                break;
            }
            hint_weight += dsa_poly_make_hint(hints[i], h_poly[i], ct0[i], w1[i]);
            if (hint_weight > kDsaOmega) {
                reject = true;
                break;
            }
        }
        if (reject) continue;

        dsa_pack_sig(out_sig, c_tilde, z, hints);
        sec::secure_zero(y, sizeof(y));
        sec::secure_zero(y_hat, sizeof(y_hat));
        sec::secure_zero(w, sizeof(w));
        sec::secure_zero(w0, sizeof(w0));
        sec::secure_zero(h_poly, sizeof(h_poly));
        sec::secure_zero(ct0, sizeof(ct0));
        sec::secure_zero(z, sizeof(z));
        return true;
    }

    sec::secure_zero(y, sizeof(y));
    sec::secure_zero(y_hat, sizeof(y_hat));
    sec::secure_zero(w, sizeof(w));
    sec::secure_zero(w0, sizeof(w0));
    sec::secure_zero(h_poly, sizeof(h_poly));
    sec::secure_zero(ct0, sizeof(ct0));
    sec::secure_zero(z, sizeof(z));
    return false;
}

bool MlDsa65SigningContext::sign_hedged(
    std::span<const std::uint8_t> msg,
    std::span<std::uint8_t, kMlDsa65SigBytes> out_sig,
    std::span<const std::uint8_t> ctx,
    bool verify_after_sign) const {
    sec::SecretBytes<32> rnd{};
    drbg::fill_random(rnd.span());
    if (!sign_internal(msg, ctx, rnd.cspan(), out_sig, true)) {
        return false;
    }
    if (verify_after_sign) {
        // Fast verify-after-sign fault-injection defense using already-cached A_hat, t1_2d_hat_, tr_!
        alignas(64) std::int32_t z[5][256];
        std::array<std::uint8_t, kDsaCTilde> c_tilde{};
        std::uint8_t hints[6][256];
        if (!dsa_unpack_sig(out_sig, c_tilde, z, hints)) return false;
        for (std::size_t j = 0; j < kDsaL; ++j) {
            if (dsa_poly_chknorm(z[j], kDsaGamma1 - kDsaBeta)) return false;
            dsa_poly_ntt(z[j]);
        }
        alignas(64) std::int32_t c_poly[256];
        dsa_sample_in_ball(c_poly, c_tilde);
        dsa_poly_ntt(c_poly);

        std::array<std::uint8_t, 64> mu{};
        dsa_compute_mu(tr_, msg, ctx, true, mu);

        std::uint8_t w1_packed[kDsaK * 128];
        alignas(64) std::int32_t w_acc[256];
        for (std::size_t i = 0; i < kDsaK; ++i) {
            dsa_polyvec_dot5_sub(w_acc, a_hat_[i], z, c_poly, t1_2d_hat_[i]);
            dsa_poly_invntt(w_acc);
            dsa_freeze_use_hint_pack_w1(w_acc, hints[i], w1_packed + i * 128);
        }
        KeccakSponge ch_xof(136, 0x1Fu);
        ch_xof.absorb(mu);
        ch_xof.absorb(w1_packed);
        std::array<std::uint8_t, kDsaCTilde> c_check{};
        ch_xof.squeeze(c_check);
        if (!sec::ct_equal(c_tilde, c_check)) {
            sec::secure_zero(out_sig);
            return false;
        }
    }
    return true;
}

bool MlDsa65VerifyContext::init_from_pk(std::span<const std::uint8_t, kMlDsa65PkBytes> pk) noexcept {
    std::array<std::uint8_t, 32> rho{};
    std::memcpy(rho.data(), pk.data(), 32);
    shake256(pk, tr_);
    dsa_expand_matrix_a(rho, a_hat_);
    for (std::size_t i = 0; i < kDsaK; ++i) {
        dsa_unpack_t1(t1_2d_hat_[i], pk.data() + 32 + i * 320);
        for (int n = 0; n < 256; ++n) t1_2d_hat_[i][n] <<= 13;
        dsa_poly_ntt(t1_2d_hat_[i]);
    }
    initialized_ = true;
    return true;
}

bool MlDsa65VerifyContext::verify(
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t, kMlDsa65SigBytes> sig,
    std::span<const std::uint8_t> ctx,
    bool external_domain_sep) const noexcept {
    if (!initialized_ || ctx.size() > 255) return false;

    alignas(64) std::int32_t z[5][256];
    std::array<std::uint8_t, kDsaCTilde> c_tilde{};
    std::uint8_t hints[6][256];
    if (!dsa_unpack_sig(sig, c_tilde, z, hints)) return false;

    for (std::size_t j = 0; j < kDsaL; ++j) {
        if (dsa_poly_chknorm(z[j], kDsaGamma1 - kDsaBeta)) return false;
        dsa_poly_ntt(z[j]);
    }

    std::array<std::uint8_t, 64> mu{};
    dsa_compute_mu(tr_, msg, ctx, external_domain_sep, mu);

    alignas(64) std::int32_t c_poly[256];
    dsa_sample_in_ball(c_poly, c_tilde);
    dsa_poly_ntt(c_poly);

    std::uint8_t w1_packed[kDsaK * 128];
    alignas(64) std::int32_t w_acc[256];
    for (std::size_t i = 0; i < kDsaK; ++i) {
        dsa_polyvec_dot5_sub(w_acc, a_hat_[i], z, c_poly, t1_2d_hat_[i]);
        dsa_poly_invntt(w_acc);
        dsa_freeze_use_hint_pack_w1(w_acc, hints[i], w1_packed + i * 128);
    }

    KeccakSponge ch_xof(136, 0x1Fu);
    ch_xof.absorb(mu);
    ch_xof.absorb(w1_packed);
    std::array<std::uint8_t, kDsaCTilde> c_check{};
    ch_xof.squeeze(c_check);
    return sec::ct_equal(c_tilde, c_check);
}

bool ml_dsa_65_sign_internal(
    std::span<const std::uint8_t, kMlDsa65SkBytes> sk,
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t> ctx,
    std::span<const std::uint8_t, 32> rnd,
    std::span<std::uint8_t, kMlDsa65SigBytes> out_sig,
    bool external_domain_sep) noexcept {
    MlDsa65SigningContext sctx;
    if (!sctx.init_from_sk(sk)) return false;
    return sctx.sign_internal(msg, ctx, rnd, out_sig, external_domain_sep);
}

std::array<std::uint8_t, kMlDsa65SigBytes> ml_dsa_65_sign(
    std::span<const std::uint8_t, kMlDsa65SkBytes> sk,
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t> ctx,
    bool verify_after_sign) {
    MlDsa65SigningContext sctx;
    if (!sctx.init_from_sk(sk)) {
        throw std::runtime_error("Invalid ML-DSA-65 private key.");
    }
    std::array<std::uint8_t, kMlDsa65SigBytes> sig{};
    if (!sctx.sign_hedged(msg, sig, ctx, verify_after_sign)) {
        throw std::runtime_error("ML-DSA-65 signing failed.");
    }
    return sig;
}

bool ml_dsa_65_verify(
    std::span<const std::uint8_t, kMlDsa65PkBytes> pk,
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t, kMlDsa65SigBytes> sig,
    std::span<const std::uint8_t> ctx,
    bool external_domain_sep) noexcept {
    MlDsa65VerifyContext vctx;
    if (!vctx.init_from_pk(pk)) return false;
    return vctx.verify(msg, sig, ctx, external_domain_sep);
}

// =============================================================================
// RFC 9881 ML-DSA-65 SPKI & PKCS#8 DER Codecs (OID 2.16.840.1.101.3.4.3.18)
// =============================================================================
namespace {

// AlgorithmIdentifier SEQUENCE { OBJECT IDENTIFIER 2.16.840.1.101.3.4.3.18 } (no NULL params per RFC 9881)
constexpr std::array<std::uint8_t, 13> kMlDsa65AlgId = {
    0x30, 0x0B, 0x06, 0x09, 0x60, 0x86, 0x48, 0x01, 0x65, 0x03, 0x04, 0x03, 0x12
};

void der_push_len(std::vector<std::uint8_t>& out, std::size_t len) {
    if (len < 128) {
        out.push_back(static_cast<std::uint8_t>(len));
    } else if (len < 256) {
        out.push_back(0x81u);
        out.push_back(static_cast<std::uint8_t>(len));
    } else {
        out.push_back(0x82u);
        out.push_back(static_cast<std::uint8_t>((len >> 8) & 0xFFu));
        out.push_back(static_cast<std::uint8_t>(len & 0xFFu));
    }
}

[[nodiscard]] bool der_read_tlv(
    std::span<const std::uint8_t> in,
    std::size_t& pos,
    std::uint8_t& tag,
    std::span<const std::uint8_t>& val) noexcept {
    if (pos + 2 > in.size()) return false;
    tag = in[pos++];
    std::uint8_t l0 = in[pos++];
    std::size_t len = 0;
    if ((l0 & 0x80u) == 0) {
        len = l0;
    } else {
        const std::size_t nbytes = l0 & 0x7Fu;
        if (nbytes == 0 || nbytes > 3 || pos + nbytes > in.size()) return false;
        for (std::size_t i = 0; i < nbytes; ++i) len = (len << 8) | in[pos++];
    }
    if (pos + len > in.size()) return false;
    val = in.subspan(pos, len);
    pos += len;
    return true;
}

} // namespace

std::vector<std::uint8_t> ml_dsa_65_encode_spki(std::span<const std::uint8_t, kMlDsa65PkBytes> pk) {
    std::vector<std::uint8_t> bs;
    bs.reserve(1 + 3 + 1 + kMlDsa65PkBytes);
    bs.push_back(0x03u); // BIT STRING
    der_push_len(bs, 1 + kMlDsa65PkBytes);
    bs.push_back(0x00u); // 0 unused bits
    bs.insert(bs.end(), pk.begin(), pk.end());

    std::vector<std::uint8_t> out;
    out.reserve(4 + kMlDsa65AlgId.size() + bs.size());
    out.push_back(0x30u);
    der_push_len(out, kMlDsa65AlgId.size() + bs.size());
    out.insert(out.end(), kMlDsa65AlgId.begin(), kMlDsa65AlgId.end());
    out.insert(out.end(), bs.begin(), bs.end());
    return out;
}

std::optional<std::array<std::uint8_t, kMlDsa65PkBytes>> ml_dsa_65_parse_spki(std::span<const std::uint8_t> spki_der) {
    std::size_t pos = 0;
    std::uint8_t tag = 0;
    std::span<const std::uint8_t> seq;
    if (!der_read_tlv(spki_der, pos, tag, seq) || tag != 0x30u || pos != spki_der.size()) return std::nullopt;
    if (seq.size() < kMlDsa65AlgId.size() + 4) return std::nullopt;
    if (std::memcmp(seq.data(), kMlDsa65AlgId.data(), kMlDsa65AlgId.size()) != 0) return std::nullopt;
    std::size_t spos = kMlDsa65AlgId.size();
    std::span<const std::uint8_t> bs;
    if (!der_read_tlv(seq, spos, tag, bs) || tag != 0x03u || spos != seq.size()) return std::nullopt;
    if (bs.size() != 1 + kMlDsa65PkBytes || bs[0] != 0x00u) return std::nullopt;
    std::array<std::uint8_t, kMlDsa65PkBytes> pk{};
    std::memcpy(pk.data(), bs.data() + 1, kMlDsa65PkBytes);
    return pk;
}

std::vector<std::uint8_t> ml_dsa_65_encode_pkcs8_seed(std::span<const std::uint8_t, 32> seed) {
    // RFC 9881 / draft-ietf-lamps-dilithium-certificates seed choice:
    // PrivateKeyInfo ::= SEQUENCE { version 0, algId ML-DSA-65, privateKey OCTET STRING (CONTAINING [0] IMPLICIT OCTET STRING(32)) }
    std::vector<std::uint8_t> priv_oct;
    priv_oct.reserve(2 + 2 + 32);
    priv_oct.push_back(0x04u); // OCTET STRING wrapper
    priv_oct.push_back(34u);
    priv_oct.push_back(0x80u); // [0] IMPLICIT seed
    priv_oct.push_back(32u);
    priv_oct.insert(priv_oct.end(), seed.begin(), seed.end());

    const std::array<std::uint8_t, 3> ver = {0x02, 0x01, 0x00};
    std::vector<std::uint8_t> out;
    out.reserve(4 + ver.size() + kMlDsa65AlgId.size() + priv_oct.size());
    out.push_back(0x30u);
    der_push_len(out, ver.size() + kMlDsa65AlgId.size() + priv_oct.size());
    out.insert(out.end(), ver.begin(), ver.end());
    out.insert(out.end(), kMlDsa65AlgId.begin(), kMlDsa65AlgId.end());
    out.insert(out.end(), priv_oct.begin(), priv_oct.end());
    sec::secure_zero(priv_oct);
    return out;
}

std::optional<MlDsa65KeyPair> ml_dsa_65_parse_pkcs8(std::span<const std::uint8_t> pkcs8_or_pem) {
    std::vector<std::uint8_t> der_storage;
    std::span<const std::uint8_t> der = pkcs8_or_pem;
    std::string_view sv(reinterpret_cast<const char*>(pkcs8_or_pem.data()), pkcs8_or_pem.size());
    if (auto b = sv.find("-----BEGIN PRIVATE KEY-----"); b != std::string_view::npos) {
        auto e = sv.find("-----END PRIVATE KEY-----", b);
        if (e == std::string_view::npos) return std::nullopt;
        std::string b64;
        for (char c : sv.substr(b + 27, e - (b + 27))) {
            if (c != '\r' && c != '\n' && c != ' ' && c != '\t') b64.push_back(c);
        }
        auto dec = base64_decode(b64);
        sec::secure_zero(b64.data(), b64.size());
        if (!dec) return std::nullopt;
        der_storage = std::move(*dec);
        der = der_storage;
    }

    auto cleanup = [&]() noexcept { sec::secure_zero(der_storage); };

    std::size_t pos = 0;
    std::uint8_t tag = 0;
    std::span<const std::uint8_t> seq;
    if (!der_read_tlv(der, pos, tag, seq) || tag != 0x30u || pos != der.size()) { cleanup(); return std::nullopt; }
    std::size_t spos = 0;
    std::span<const std::uint8_t> ver_v, alg_v, pk_oct;
    if (!der_read_tlv(seq, spos, tag, ver_v) || tag != 0x02u || ver_v.size() != 1 || ver_v[0] != 0u) { cleanup(); return std::nullopt; }
    const std::size_t alg_start = spos;
    if (!der_read_tlv(seq, spos, tag, alg_v) || tag != 0x30u) { cleanup(); return std::nullopt; }
    const std::size_t alg_total = spos - alg_start;
    if (alg_total != kMlDsa65AlgId.size() || std::memcmp(seq.data() + alg_start, kMlDsa65AlgId.data(), kMlDsa65AlgId.size()) != 0) {
        cleanup();
        return std::nullopt;
    }
    if (!der_read_tlv(seq, spos, tag, pk_oct) || tag != 0x04u) { cleanup(); return std::nullopt; }

    // Accept all 3 RFC 9881 / OpenSSL 3.6.2 ML-DSA-65 private key encodings:
    //   1) [0] IMPLICIT OCTET STRING (32-byte seed): 0x80 0x20 <32B>
    //   2) Raw 32-byte seed directly inside OCTET STRING
    //   3) SEQUENCE { OCTET STRING(32 seed), OCTET STRING(4032 expanded) } (both form)
    //   4) OCTET STRING(4032 expanded) or raw 4032 expanded bytes
    if (pk_oct.size() == 34 && pk_oct[0] == 0x80u && pk_oct[1] == 32u) {
        auto kp = ml_dsa_65_keygen_internal(std::span<const std::uint8_t, 32>(pk_oct.data() + 2, 32));
        cleanup();
        return kp;
    }
    if (pk_oct.size() == 32) {
        auto kp = ml_dsa_65_keygen_internal(std::span<const std::uint8_t, 32>(pk_oct.data(), 32));
        cleanup();
        return kp;
    }
    if (!pk_oct.empty() && pk_oct[0] == 0x30u) {
        std::size_t p2 = 0;
        std::span<const std::uint8_t> both_seq, seed_v;
        if (der_read_tlv(pk_oct, p2, tag, both_seq) && tag == 0x30u) {
            std::size_t bpos = 0;
            if (der_read_tlv(both_seq, bpos, tag, seed_v) && tag == 0x04u && seed_v.size() == 32) {
                auto kp = ml_dsa_65_keygen_internal(std::span<const std::uint8_t, 32>(seed_v.data(), 32));
                cleanup();
                return kp;
            }
        }
    }
    if (pk_oct.size() == kMlDsa65SkBytes || (pk_oct.size() > kMlDsa65SkBytes && pk_oct[0] == 0x04u)) {
        std::span<const std::uint8_t> raw_sk = pk_oct;
        if (pk_oct.size() != kMlDsa65SkBytes) {
            std::size_t p2 = 0;
            if (!der_read_tlv(pk_oct, p2, tag, raw_sk) || tag != 0x04u || raw_sk.size() != kMlDsa65SkBytes) {
                cleanup();
                return std::nullopt;
            }
        }
        MlDsa65SigningContext sctx;
        if (!sctx.init_from_sk(std::span<const std::uint8_t, kMlDsa65SkBytes>(raw_sk.data(), kMlDsa65SkBytes))) {
            cleanup();
            return std::nullopt;
        }
        MlDsa65KeyPair kp{};
        kp.pk = sctx.public_key();
        std::memcpy(kp.sk.data(), raw_sk.data(), kMlDsa65SkBytes);
        cleanup();
        return kp;
    }

    cleanup();
    return std::nullopt;
}

} // namespace fsus::pqc
