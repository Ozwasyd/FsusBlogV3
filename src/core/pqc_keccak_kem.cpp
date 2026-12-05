module;

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__aarch64__) && defined(__APPLE__)
#include <sys/sysctl.h>
#elif defined(__aarch64__) && defined(__linux__)
#include <sys/auxv.h>
#endif

module fsus.pqc;

import std;
import fsus.types;
import fsus.secure_mem;
import fsus.drbg;

#if defined(__aarch64__)
extern "C" void fsus_keccak_f1600_arm64(std::uint64_t state[25]) noexcept;
extern "C" void fsus_keccak_f1600_x2_arm64(std::uint64_t state_x2[50]) noexcept;
extern "C" void fsus_keccak_absorb_blocks_arm64(
    std::uint64_t state[25], const std::uint8_t* data, std::size_t nblocks, std::size_t rate_words) noexcept;
extern "C" void fsus_slh_f_x2_arm64(
    const std::uint8_t pk_seed[24], const std::uint8_t adrs0[32], const std::uint8_t adrs1[32],
    const std::uint8_t m0[24], const std::uint8_t m1[24],
    std::uint8_t out0[24], std::uint8_t out1[24]) noexcept;
extern "C" void fsus_slh_h_x2_arm64(
    const std::uint8_t pk_seed[24], const std::uint8_t adrs0[32], const std::uint8_t adrs1[32],
    const std::uint8_t l0[24], const std::uint8_t l1[24],
    const std::uint8_t r0[24], const std::uint8_t r1[24],
    std::uint8_t out0[24], std::uint8_t out1[24]) noexcept;
extern "C" void fsus_shake128_x2_nblocks_arm64(
    const std::uint8_t rho[32], std::uint16_t ij0, std::uint16_t ij1,
    std::uint8_t* out0, std::uint8_t* out1, std::uint64_t state_out[50], std::uint32_t nblocks) noexcept;
extern "C" void fsus_shake128_x1_nblocks_arm64(
    const std::uint8_t rho[32], std::uint16_t ij,
    std::uint8_t* out, std::uint64_t state_out[25], std::uint32_t nblocks) noexcept;
#endif
#if defined(__x86_64__) && defined(__AVX2__)
extern "C" void fsus_keccak_f1600_x4_avx2(std::uint64_t state_x4[100]) noexcept;
extern "C" void fsus_mlkem_ntt_avx2(std::int16_t a[256], const std::int16_t* zetas, const std::int16_t* zetas_qinv) noexcept;
extern "C" void fsus_mlkem_invntt_avx2(std::int16_t a[256], const std::int16_t* inv_zetas, const std::int16_t* inv_zetas_qinv) noexcept;
extern "C" void fsus_mlkem_basemul_acc_avx2(
    std::int16_t r[256], const std::int16_t a[256], const std::int16_t b[256],
    const std::int16_t* bm_zetas, const std::int16_t* bm_zetas_qinv, int acc) noexcept;
extern "C" void fsus_mlkem_polyvec_dot3_avx2(
    std::int16_t r[256], const std::int16_t a[3][256], const std::int16_t b[3][256],
    const std::int16_t* bm_zetas) noexcept;
#endif
#if defined(__aarch64__)
extern "C" void fsus_mlkem_ntt_arm64(std::int16_t a[256], const std::int16_t* zetas, const std::int16_t* zetas_qinv) noexcept;
extern "C" void fsus_mlkem_invntt_arm64(std::int16_t a[256], const std::int16_t* inv_zetas, const std::int16_t* inv_zetas_qinv) noexcept;
extern "C" void fsus_mlkem_basemul_acc_arm64(
    std::int16_t r[256], const std::int16_t a[256], const std::int16_t b[256],
    const std::int16_t* bm_zetas, const std::int16_t* bm_zetas_qinv, int acc) noexcept;
extern "C" void fsus_mlkem_polyvec_dot3_arm64(
    std::int16_t r[256], const std::int16_t a[3][256], const std::int16_t b[3][256],
    const std::int16_t* bm_zetas) noexcept;
#endif

namespace fsus::pqc {

// =============================================================================
// 1. FIPS 202: Keccak-f[1600], SHA3, SHAKE128/256 & 4-Way Batched XOF
// =============================================================================
namespace {

constexpr std::array<std::uint64_t, 24> kKeccakRc = {
    0x0000000000000001ULL, 0x0000000000008082ULL, 0x800000000000808aULL, 0x8000000080008000ULL,
    0x000000000000808bULL, 0x0000000080000001ULL, 0x8000000080008081ULL, 0x8000000000008009ULL,
    0x000000000000008aULL, 0x0000000000000088ULL, 0x0000000080008009ULL, 0x000000008000000aULL,
    0x000000008000808bULL, 0x800000000000008bULL, 0x8000000000008089ULL, 0x8000000000008003ULL,
    0x8000000000008002ULL, 0x8000000000000080ULL, 0x000000000000800aULL, 0x800000008000000aULL,
    0x8000000080008081ULL, 0x8000000000008080ULL, 0x0000000080000001ULL, 0x8000000080008008ULL,
};

constexpr std::array<int, 24> kKeccakRho = {
    1,  3,  6,  10, 15, 21, 28, 36, 45, 55, 2,  14,
    27, 41, 56, 8,  25, 43, 62, 18, 39, 61, 20, 44,
};

constexpr std::array<int, 24> kKeccakPi = {
    10, 7,  11, 17, 18, 3, 5,  16, 8,  21, 24, 4,
    15, 23, 19, 13, 12, 2, 20, 14, 22, 9,  6,  1,
};

[[maybe_unused]] void keccak_f1600_scalar(std::uint64_t st[25]) noexcept {
    std::uint64_t bc[5];
    for (int r = 0; r < 24; ++r) {
        for (int i = 0; i < 5; ++i) {
            bc[i] = st[i] ^ st[i + 5] ^ st[i + 10] ^ st[i + 15] ^ st[i + 20];
        }
        for (int i = 0; i < 5; ++i) {
            const std::uint64_t t = bc[(i + 4) % 5] ^ std::rotl(bc[(i + 1) % 5], 1);
            for (int j = 0; j < 25; j += 5) st[j + i] ^= t;
        }
        std::uint64_t t = st[1];
        for (int i = 0; i < 24; ++i) {
            const int j = kKeccakPi[static_cast<std::size_t>(i)];
            bc[0] = st[j];
            st[j] = std::rotl(t, kKeccakRho[static_cast<std::size_t>(i)]);
            t = bc[0];
        }
        for (int j = 0; j < 25; j += 5) {
            for (int i = 0; i < 5; ++i) bc[i] = st[j + i];
            for (int i = 0; i < 5; ++i) {
                st[j + i] ^= (~bc[(i + 1) % 5]) & bc[(i + 2) % 5];
            }
        }
        st[0] ^= kKeccakRc[static_cast<std::size_t>(r)];
    }
}

#if defined(__aarch64__) && !defined(__ARM_FEATURE_SHA3)
[[nodiscard]] bool arm64_has_sha3() noexcept {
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

} // namespace

void keccak_f1600(std::uint64_t state[25]) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_SHA3)
    fsus_keccak_f1600_arm64(state);
    return;
#elif defined(__aarch64__)
    if (arm64_has_sha3()) {
        fsus_keccak_f1600_arm64(state);
        return;
    }
#endif
    keccak_f1600_scalar(state);
}

void keccak_f1600_x4(std::uint64_t state_x4[100]) noexcept {
#if defined(__x86_64__) && defined(__AVX2__)
    fsus_keccak_f1600_x4_avx2(state_x4);
    return;
#elif defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        alignas(64) std::uint64_t pair0[50];
        alignas(64) std::uint64_t pair1[50];
        for (int i = 0; i < 25; ++i) {
            pair0[2 * i + 0] = state_x4[4 * i + 0];
            pair0[2 * i + 1] = state_x4[4 * i + 1];
            pair1[2 * i + 0] = state_x4[4 * i + 2];
            pair1[2 * i + 1] = state_x4[4 * i + 3];
        }
        fsus_keccak_f1600_x2_arm64(pair0);
        fsus_keccak_f1600_x2_arm64(pair1);
        for (int i = 0; i < 25; ++i) {
            state_x4[4 * i + 0] = pair0[2 * i + 0];
            state_x4[4 * i + 1] = pair0[2 * i + 1];
            state_x4[4 * i + 2] = pair1[2 * i + 0];
            state_x4[4 * i + 3] = pair1[2 * i + 1];
        }
        sec::secure_zero(pair0, sizeof(pair0));
        sec::secure_zero(pair1, sizeof(pair1));
        return;
    }
#endif
    std::uint64_t lane[25];
    for (int w = 0; w < 4; ++w) {
        for (int i = 0; i < 25; ++i) lane[i] = state_x4[4 * i + w];
        keccak_f1600_scalar(lane);
        for (int i = 0; i < 25; ++i) state_x4[4 * i + w] = lane[i];
    }
    sec::secure_zero(lane, sizeof(lane));
}

KeccakSponge::KeccakSponge(std::size_t rate_bytes, std::uint8_t domain_sep) noexcept
    : rate_(rate_bytes), domain_sep_(domain_sep) {
    reset();
}

void KeccakSponge::reset() noexcept {
    std::memset(state_, 0, sizeof(state_));
    pos_ = 0;
    finalized_ = false;
}

void KeccakSponge::wipe() noexcept {
    sec::secure_zero(state_, sizeof(state_));
    pos_ = 0;
    finalized_ = false;
}

void KeccakSponge::absorb(std::span<const std::uint8_t> data) noexcept {
    std::size_t off = 0;
    auto* sb = reinterpret_cast<std::uint8_t*>(state_);
    if (pos_ > 0 && off < data.size()) {
        const std::size_t take = std::min(rate_ - pos_, data.size());
        for (std::size_t i = 0; i < take; ++i) sb[pos_ + i] ^= data[i];
        pos_ += take;
        off += take;
        if (pos_ == rate_) {
            keccak_f1600(state_);
            pos_ = 0;
        }
    }
    const std::size_t rem_bytes = data.size() - off;
    if (pos_ == 0 && rem_bytes >= rate_) {
        const std::size_t nblocks = rem_bytes / rate_;
        const std::size_t rate_words = rate_ / 8;
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
        if (arm64_has_sha3() && (rate_words == 9 || rate_words == 13 || rate_words == 17 || rate_words == 21))
#else
        if (rate_words == 9 || rate_words == 13 || rate_words == 17 || rate_words == 21)
#endif
        {
            fsus_keccak_absorb_blocks_arm64(state_, data.data() + off, nblocks, rate_words);
            off += nblocks * rate_;
        } else
#endif
        {
            for (std::size_t b = 0; b < nblocks; ++b) {
                for (std::size_t w = 0; w < rate_words; ++w) {
                    state_[w] ^= read_u64_le(data.data() + off + w * 8);
                }
                keccak_f1600(state_);
                off += rate_;
            }
        }
    }
    if (off < data.size()) {
        const std::size_t tail = data.size() - off;
        for (std::size_t i = 0; i < tail; ++i) sb[pos_ + i] ^= data[off + i];
        pos_ += tail;
    }
}

void KeccakSponge::finalize_absorb() noexcept {
    if (finalized_) return;
    auto* sb = reinterpret_cast<std::uint8_t*>(state_);
    sb[pos_] ^= domain_sep_;
    sb[rate_ - 1] ^= 0x80u;
    keccak_f1600(state_);
    pos_ = 0;
    finalized_ = true;
}

void KeccakSponge::squeeze(std::span<std::uint8_t> out) noexcept {
    if (!finalized_) finalize_absorb();
    auto* sb = reinterpret_cast<const std::uint8_t*>(state_);
    std::size_t off = 0;
    while (off < out.size()) {
        if (pos_ == rate_) {
            keccak_f1600(state_);
            pos_ = 0;
        }
        const std::size_t take = std::min(rate_ - pos_, out.size() - off);
        std::memcpy(out.data() + off, sb + pos_, take);
        pos_ += take;
        off += take;
    }
}

void KeccakSponge::squeeze_blocks(std::uint8_t* out, std::size_t nblocks) noexcept {
    if (!finalized_) finalize_absorb();
    for (std::size_t b = 0; b < nblocks; ++b) {
        if (pos_ == rate_) {
            keccak_f1600(state_);
            pos_ = 0;
        }
        std::memcpy(out + b * rate_, reinterpret_cast<const std::uint8_t*>(state_), rate_);
        pos_ = rate_;
    }
}

namespace {

// Zero-transpose native layout for Shake4x:
// - ARM64: two contiguous 2-way states [0..49] and [50..99] -> ZERO transpose, ZERO stack copy!
// - x86_64 / other: interleaved 4-way [4*word + k] for AVX2 fsus_keccak_f1600_x4_avx2.
[[nodiscard]] inline constexpr std::size_t shake4x_slot(std::size_t word, int k) noexcept {
#if defined(__aarch64__)
    return static_cast<std::size_t>(k >> 1) * 50u + word * 2u + static_cast<std::size_t>(k & 1);
#else
    return word * 4u + static_cast<std::size_t>(k);
#endif
}

inline void shake4x_permute_native(std::uint64_t state[100]) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        fsus_keccak_f1600_x2_arm64(state);
        fsus_keccak_f1600_x2_arm64(state + 50);
        return;
    }
#if !defined(__ARM_FEATURE_SHA3)
    std::uint64_t lane[25];
    for (int k = 0; k < 4; ++k) {
        for (std::size_t w = 0; w < 25; ++w) lane[w] = state[shake4x_slot(w, k)];
        keccak_f1600_scalar(lane);
        for (std::size_t w = 0; w < 25; ++w) state[shake4x_slot(w, k)] = lane[w];
    }
    sec::secure_zero(lane, sizeof(lane));
#endif
#else
    keccak_f1600_x4(state);
#endif
}

} // namespace

Shake4x::Shake4x(std::size_t rate_bytes) noexcept : rate_(rate_bytes) {
    std::memset(state_x4_, 0, sizeof(state_x4_));
}

void Shake4x::wipe() noexcept {
    sec::secure_zero(state_x4_, sizeof(state_x4_));
}

void Shake4x::absorb_once(
    std::span<const std::uint8_t> in0,
    std::span<const std::uint8_t> in1,
    std::span<const std::uint8_t> in2,
    std::span<const std::uint8_t> in3) noexcept {
    std::memset(state_x4_, 0, sizeof(state_x4_));
    const std::array<std::span<const std::uint8_t>, 4> ins = {in0, in1, in2, in3};
    const std::size_t words = rate_ / 8;

    if (in0.size() == in1.size() && in1.size() == in2.size() && in2.size() == in3.size()) [[likely]] {
        const std::size_t total_len = in0.size();
        std::size_t off = 0;
        while (off + rate_ <= total_len) {
            for (std::size_t w = 0; w < words; ++w) {
                for (int k = 0; k < 4; ++k) {
                    state_x4_[shake4x_slot(w, k)] ^= read_u64_le(ins[static_cast<std::size_t>(k)].data() + off + w * 8);
                }
            }
            shake4x_permute_native(state_x4_);
            off += rate_;
        }
        const std::size_t rem = total_len - off;
        const std::size_t full_w = rem >> 3;
        const std::size_t rem_b = rem & 7u;
        for (int k = 0; k < 4; ++k) {
            const std::uint8_t* p = ins[static_cast<std::size_t>(k)].data() + off;
            for (std::size_t w = 0; w < full_w; ++w) {
                state_x4_[shake4x_slot(w, k)] ^= read_u64_le(p + w * 8);
            }
            std::uint64_t tail_w = static_cast<std::uint64_t>(0x1Fu) << (rem_b * 8);
            for (std::size_t b = 0; b < rem_b; ++b) {
                tail_w |= static_cast<std::uint64_t>(p[full_w * 8 + b]) << (b * 8);
            }
            state_x4_[shake4x_slot(full_w, k)] ^= tail_w;
            state_x4_[shake4x_slot(words - 1, k)] ^= 0x8000000000000000ULL;
        }
        shake4x_permute_native(state_x4_);
        return;
    }

    for (int k = 0; k < 4; ++k) {
        std::uint64_t st[25]{};
        std::size_t off = 0;
        const auto s = ins[static_cast<std::size_t>(k)];
        while (off + rate_ <= s.size()) {
            for (std::size_t w = 0; w < words; ++w) st[w] ^= read_u64_le(s.data() + off + w * 8);
            keccak_f1600(st);
            off += rate_;
        }
        const std::size_t rem = s.size() - off;
        auto* sb = reinterpret_cast<std::uint8_t*>(st);
        for (std::size_t i = 0; i < rem; ++i) sb[i] ^= s[off + i];
        sb[rem] ^= 0x1Fu;
        sb[rate_ - 1] ^= 0x80u;
        keccak_f1600(st);
        for (std::size_t w = 0; w < 25; ++w) state_x4_[shake4x_slot(w, k)] = st[w];
        sec::secure_zero(st, sizeof(st));
    }
}

void Shake4x::squeeze_block(std::uint8_t* out0, std::uint8_t* out1, std::uint8_t* out2, std::uint8_t* out3) noexcept {
    const std::size_t words = rate_ / 8;
    if (out0) { for (std::size_t w = 0; w < words; ++w) write_u64_le(out0 + w * 8, state_x4_[shake4x_slot(w, 0)]); }
    if (out1) { for (std::size_t w = 0; w < words; ++w) write_u64_le(out1 + w * 8, state_x4_[shake4x_slot(w, 1)]); }
    if (out2) { for (std::size_t w = 0; w < words; ++w) write_u64_le(out2 + w * 8, state_x4_[shake4x_slot(w, 2)]); }
    if (out3) { for (std::size_t w = 0; w < words; ++w) write_u64_le(out3 + w * 8, state_x4_[shake4x_slot(w, 3)]); }
    shake4x_permute_native(state_x4_);
}

void Shake4x::squeeze_bytes(
    std::span<std::uint8_t> out0, std::span<std::uint8_t> out1,
    std::span<std::uint8_t> out2, std::span<std::uint8_t> out3) noexcept {
    const std::size_t n = out0.size();
    const std::array<std::uint8_t*, 4> outs = {out0.data(), out1.data(), out2.data(), out3.data()};
    std::size_t off = 0;
    while (off < n) {
        const std::size_t take = std::min(rate_, n - off);
        const std::size_t full_w = take >> 3;
        const std::size_t rem_b = take & 7u;
        for (int k = 0; k < 4; ++k) {
            std::uint8_t* dst = outs[static_cast<std::size_t>(k)] + off;
            for (std::size_t w = 0; w < full_w; ++w) {
                write_u64_le(dst + w * 8, state_x4_[shake4x_slot(w, k)]);
            }
            if (rem_b > 0) {
                const std::uint64_t tw = state_x4_[shake4x_slot(full_w, k)];
                for (std::size_t b = 0; b < rem_b; ++b) {
                    dst[full_w * 8 + b] = static_cast<std::uint8_t>(tw >> (b * 8));
                }
            }
        }
        off += take;
        if (off < n) shake4x_permute_native(state_x4_);
    }
}

void Shake4x::shake256_x4_80_24(
    const std::uint8_t pk_seed[24],
    const std::uint8_t* a0, const std::uint8_t* a1, const std::uint8_t* a2, const std::uint8_t* a3,
    const std::uint8_t* m0, const std::uint8_t* m1, const std::uint8_t* m2, const std::uint8_t* m3,
    std::uint8_t* out0, std::uint8_t* out1, std::uint8_t* out2, std::uint8_t* out3) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        fsus_slh_f_x2_arm64(pk_seed, a0, a1, m0, m1, out0, out1);
        fsus_slh_f_x2_arm64(pk_seed, a2, a3, m2, m3, out2, out3);
        return;
    }
#endif
    alignas(64) std::uint64_t st[100]{};
    const std::uint64_t p0 = read_u64_le(pk_seed + 0);
    const std::uint64_t p1 = read_u64_le(pk_seed + 8);
    const std::uint64_t p2 = read_u64_le(pk_seed + 16);
    const std::array<const std::uint8_t*, 4> as = {a0, a1, a2, a3};
    const std::array<const std::uint8_t*, 4> ms = {m0, m1, m2, m3};
    for (int k = 0; k < 4; ++k) {
        st[shake4x_slot(0, k)] = p0;
        st[shake4x_slot(1, k)] = p1;
        st[shake4x_slot(2, k)] = p2;
        const std::uint8_t* ap = as[static_cast<std::size_t>(k)];
        st[shake4x_slot(3, k)] = read_u64_le(ap + 0);
        st[shake4x_slot(4, k)] = read_u64_le(ap + 8);
        st[shake4x_slot(5, k)] = read_u64_le(ap + 16);
        st[shake4x_slot(6, k)] = read_u64_le(ap + 24);
        const std::uint8_t* mp = ms[static_cast<std::size_t>(k)];
        st[shake4x_slot(7, k)] = read_u64_le(mp + 0);
        st[shake4x_slot(8, k)] = read_u64_le(mp + 8);
        st[shake4x_slot(9, k)] = read_u64_le(mp + 16);
        st[shake4x_slot(10, k)] = 0x1FULL;
        st[shake4x_slot(16, k)] = 0x8000000000000000ULL;
    }
    shake4x_permute_native(st);
    const std::array<std::uint8_t*, 4> outs = {out0, out1, out2, out3};
    for (int k = 0; k < 4; ++k) {
        std::uint8_t* dp = outs[static_cast<std::size_t>(k)];
        write_u64_le(dp + 0,  st[shake4x_slot(0, k)]);
        write_u64_le(dp + 8,  st[shake4x_slot(1, k)]);
        write_u64_le(dp + 16, st[shake4x_slot(2, k)]);
    }
    sec::secure_zero(st, sizeof(st));
}

void Shake4x::shake256_x4_104_24(
    const std::uint8_t pk_seed[24],
    const std::uint8_t* a0, const std::uint8_t* a1, const std::uint8_t* a2, const std::uint8_t* a3,
    const std::uint8_t* l0, const std::uint8_t* l1, const std::uint8_t* l2, const std::uint8_t* l3,
    const std::uint8_t* r0, const std::uint8_t* r1, const std::uint8_t* r2, const std::uint8_t* r3,
    std::uint8_t* out0, std::uint8_t* out1, std::uint8_t* out2, std::uint8_t* out3) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        fsus_slh_h_x2_arm64(pk_seed, a0, a1, l0, l1, r0, r1, out0, out1);
        fsus_slh_h_x2_arm64(pk_seed, a2, a3, l2, l3, r2, r3, out2, out3);
        return;
    }
#endif
    alignas(64) std::uint64_t st[100]{};
    const std::uint64_t p0 = read_u64_le(pk_seed + 0);
    const std::uint64_t p1 = read_u64_le(pk_seed + 8);
    const std::uint64_t p2 = read_u64_le(pk_seed + 16);
    const std::array<const std::uint8_t*, 4> as = {a0, a1, a2, a3};
    const std::array<const std::uint8_t*, 4> ls = {l0, l1, l2, l3};
    const std::array<const std::uint8_t*, 4> rs = {r0, r1, r2, r3};
    for (int k = 0; k < 4; ++k) {
        st[shake4x_slot(0, k)] = p0;
        st[shake4x_slot(1, k)] = p1;
        st[shake4x_slot(2, k)] = p2;
        const std::uint8_t* ap = as[static_cast<std::size_t>(k)];
        st[shake4x_slot(3, k)] = read_u64_le(ap + 0);
        st[shake4x_slot(4, k)] = read_u64_le(ap + 8);
        st[shake4x_slot(5, k)] = read_u64_le(ap + 16);
        st[shake4x_slot(6, k)] = read_u64_le(ap + 24);
        const std::uint8_t* lp = ls[static_cast<std::size_t>(k)];
        st[shake4x_slot(7, k)] = read_u64_le(lp + 0);
        st[shake4x_slot(8, k)] = read_u64_le(lp + 8);
        st[shake4x_slot(9, k)] = read_u64_le(lp + 16);
        const std::uint8_t* rp = rs[static_cast<std::size_t>(k)];
        st[shake4x_slot(10, k)] = read_u64_le(rp + 0);
        st[shake4x_slot(11, k)] = read_u64_le(rp + 8);
        st[shake4x_slot(12, k)] = read_u64_le(rp + 16);
        st[shake4x_slot(13, k)] = 0x1FULL;
        st[shake4x_slot(16, k)] = 0x8000000000000000ULL;
    }
    shake4x_permute_native(st);
    const std::array<std::uint8_t*, 4> outs = {out0, out1, out2, out3};
    for (int k = 0; k < 4; ++k) {
        std::uint8_t* dp = outs[static_cast<std::size_t>(k)];
        write_u64_le(dp + 0,  st[shake4x_slot(0, k)]);
        write_u64_le(dp + 8,  st[shake4x_slot(1, k)]);
        write_u64_le(dp + 16, st[shake4x_slot(2, k)]);
    }
    sec::secure_zero(st, sizeof(st));
}

std::array<std::uint8_t, 32> sha3_256(std::span<const std::uint8_t> data) noexcept {
    KeccakSponge sp(136, 0x06u);
    sp.absorb(data);
    std::array<std::uint8_t, 32> out{};
    sp.squeeze(out);
    return out;
}

std::array<std::uint8_t, 48> sha3_384(std::span<const std::uint8_t> data) noexcept {
    KeccakSponge sp(104, 0x06u);
    sp.absorb(data);
    std::array<std::uint8_t, 48> out{};
    sp.squeeze(out);
    return out;
}

std::array<std::uint8_t, 64> sha3_512(std::span<const std::uint8_t> data) noexcept {
    KeccakSponge sp(72, 0x06u);
    sp.absorb(data);
    std::array<std::uint8_t, 64> out{};
    sp.squeeze(out);
    return out;
}

void shake128(std::span<const std::uint8_t> data, std::span<std::uint8_t> out) noexcept {
    KeccakSponge sp(168, 0x1Fu);
    sp.absorb(data);
    sp.squeeze(out);
}

void shake256(std::span<const std::uint8_t> data, std::span<std::uint8_t> out) noexcept {
    KeccakSponge sp(136, 0x1Fu);
    sp.absorb(data);
    sp.squeeze(out);
}

std::array<std::uint8_t, 48> shake256_384(std::span<const std::uint8_t> data) noexcept {
    std::array<std::uint8_t, 48> out{};
    shake256(data, out);
    return out;
}

// =============================================================================
// 2. FIPS 203: ML-KEM-768 (Zero-Allocation, Constant-Time, ASM-Accelerated)
// =============================================================================
namespace {

constexpr std::int16_t kKemQ = 3329;
constexpr std::int16_t kKemQInv = -3327;     // q * qinv = 1 mod 2^16
constexpr std::int16_t kKemMontF = 1441;     // 128^-1 * 2^32 mod 3329
constexpr std::int16_t kKemR2ModQ = 1353;    // 2^32 mod 3329
constexpr std::size_t  kKemK = 3;

consteval int bitrev7(int x) noexcept {
    int r = 0;
    for (int i = 0; i < 7; ++i) r = (r << 1) | ((x >> i) & 1);
    return r;
}

consteval std::int64_t powmod_const(std::int64_t a, int e, std::int64_t m) noexcept {
    std::int64_t r = 1;
    while (e > 0) {
        if (e & 1) r = (r * a) % m;
        a = (a * a) % m;
        e >>= 1;
    }
    return r;
}

struct KemTables {
    alignas(64) std::array<std::int16_t, 128> zetas{};
    alignas(64) std::array<std::int16_t, 128> zetas_qinv{};
    alignas(64) std::array<std::int16_t, 128> inv_zetas{};
    alignas(64) std::array<std::int16_t, 128> inv_zetas_qinv{};
    alignas(64) std::array<std::int16_t, 128> bm_zetas{};
    alignas(64) std::array<std::int16_t, 128> bm_zetas_qinv{};
};

consteval KemTables build_kem_tables() noexcept {
    KemTables t{};
    for (int i = 0; i < 128; ++i) {
        std::int64_t z = (powmod_const(17, bitrev7(i), 3329) * 65536LL) % 3329;
        if (z > 1664) z -= 3329;
        t.zetas[static_cast<std::size_t>(i)] = static_cast<std::int16_t>(z);
        t.zetas_qinv[static_cast<std::size_t>(i)] = static_cast<std::int16_t>(static_cast<std::int32_t>(z) * kKemQInv);
    }
    std::size_t idx = 0;
    for (int k = 127; k >= 1; --k) {
        t.inv_zetas[idx] = t.zetas[static_cast<std::size_t>(k)];
        t.inv_zetas_qinv[idx] = t.zetas_qinv[static_cast<std::size_t>(k)];
        ++idx;
    }
    t.inv_zetas[127] = kKemMontF;
    t.inv_zetas_qinv[127] = static_cast<std::int16_t>(static_cast<std::int32_t>(kKemMontF) * kKemQInv);
    // Fuse last-stage InvNTT (len=128) zeta[1] with final scale kKemMontF = 1441 (saves 128 Mont muls/InvNTT!)
    {
        const std::int32_t prod = static_cast<std::int32_t>(t.zetas[1]) * kKemMontF;
        const std::int16_t red_t = static_cast<std::int16_t>(static_cast<std::int16_t>(prod) * kKemQInv);
        std::int16_t f_z1 = static_cast<std::int16_t>((prod - static_cast<std::int32_t>(red_t) * kKemQ) >> 16);
        if (f_z1 > kKemQ / 2) f_z1 = static_cast<std::int16_t>(f_z1 - kKemQ);
        if (f_z1 < -kKemQ / 2) f_z1 = static_cast<std::int16_t>(f_z1 + kKemQ);
        t.inv_zetas[126] = f_z1;
        t.inv_zetas_qinv[126] = static_cast<std::int16_t>(static_cast<std::int32_t>(f_z1) * kKemQInv);
    }
    for (int i = 0; i < 64; ++i) {
        const auto z = t.zetas[static_cast<std::size_t>(64 + i)];
        const auto nz = static_cast<std::int16_t>(-z);
        t.bm_zetas[static_cast<std::size_t>(2 * i)] = z;
        t.bm_zetas[static_cast<std::size_t>(2 * i + 1)] = nz;
        t.bm_zetas_qinv[static_cast<std::size_t>(2 * i)] = t.zetas_qinv[static_cast<std::size_t>(64 + i)];
        t.bm_zetas_qinv[static_cast<std::size_t>(2 * i + 1)] = static_cast<std::int16_t>(static_cast<std::int32_t>(nz) * kKemQInv);
    }
    return t;
}

constexpr KemTables kKemTbl = build_kem_tables();

[[nodiscard]] inline std::int16_t kem_mont_reduce(std::int32_t a) noexcept {
    const std::int16_t t = static_cast<std::int16_t>(static_cast<std::int16_t>(a) * kKemQInv);
    return static_cast<std::int16_t>((a - static_cast<std::int32_t>(t) * kKemQ) >> 16);
}

[[maybe_unused]] [[nodiscard]] inline std::int16_t kem_fqmul(std::int16_t a, std::int16_t b) noexcept {
    return kem_mont_reduce(static_cast<std::int32_t>(a) * b);
}

[[nodiscard]] inline std::int16_t kem_barrett_reduce(std::int16_t a) noexcept {
    const std::int16_t t = static_cast<std::int16_t>((static_cast<std::int32_t>(20159) * a + (1 << 25)) >> 26);
    return static_cast<std::int16_t>(a - t * kKemQ);
}

// Constant-time canonical reduction into [0, 3328] from any int16_t in [-3328, 6657]
[[maybe_unused]] [[nodiscard]] inline std::uint16_t kem_canon(std::int16_t a) noexcept {
    std::int32_t r = kem_barrett_reduce(a);
    r += (r >> 31) & kKemQ;
    r -= kKemQ;
    r += (r >> 31) & kKemQ;
    return static_cast<std::uint16_t>(r);
}

struct alignas(64) KemPoly {
    std::int16_t c[256]{};
};
static_assert(sizeof(KemPoly) == 512, "KemPoly must be tightly packed 512 bytes for dot3 ASM");

void kem_polyvec_dot3(KemPoly& r, const KemPoly a[3], const KemPoly b[3]) noexcept {
#if defined(__aarch64__)
    fsus_mlkem_polyvec_dot3_arm64(
        r.c,
        reinterpret_cast<const std::int16_t(*)[256]>(a),
        reinterpret_cast<const std::int16_t(*)[256]>(b),
        kKemTbl.bm_zetas.data());
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mlkem_polyvec_dot3_avx2(
        r.c,
        reinterpret_cast<const std::int16_t(*)[256]>(a),
        reinterpret_cast<const std::int16_t(*)[256]>(b),
        kKemTbl.bm_zetas.data());
#else
    for (int i = 0; i < 128; ++i) {
        std::int32_t s0 = 0, s1 = 0, sx = 0;
        for (int k = 0; k < 3; ++k) {
            const std::int32_t a0 = a[k].c[2 * i + 0];
            const std::int32_t a1 = a[k].c[2 * i + 1];
            const std::int32_t b0 = b[k].c[2 * i + 0];
            const std::int32_t b1 = b[k].c[2 * i + 1];
            s0 += a0 * b0;
            s1 += a1 * b1;
            sx += a0 * b1 + a1 * b0;
        }
        const std::int16_t t1 = kem_mont_reduce(s1);
        r.c[2 * i + 0] = kem_mont_reduce(s0 + static_cast<std::int32_t>(t1) * kKemTbl.bm_zetas[static_cast<std::size_t>(i)]);
        r.c[2 * i + 1] = kem_mont_reduce(sx);
    }
#endif
}

void kem_poly_ntt(KemPoly& p) noexcept {
#if defined(__aarch64__)
    fsus_mlkem_ntt_arm64(p.c, kKemTbl.zetas.data(), kKemTbl.zetas_qinv.data());
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mlkem_ntt_avx2(p.c, kKemTbl.zetas.data(), kKemTbl.zetas_qinv.data());
#else
    std::size_t k = 1;
    for (std::size_t len = 128; len >= 2; len >>= 1) {
        for (std::size_t start = 0; start < 256; start += 2 * len) {
            const std::int16_t z = kKemTbl.zetas[k++];
            for (std::size_t j = start; j < start + len; ++j) {
                const std::int16_t t = kem_fqmul(z, p.c[j + len]);
                p.c[j + len] = static_cast<std::int16_t>(p.c[j] - t);
                p.c[j] = static_cast<std::int16_t>(p.c[j] + t);
            }
        }
    }
    for (int i = 0; i < 256; ++i) p.c[i] = kem_barrett_reduce(p.c[i]);
#endif
}

void kem_poly_invntt(KemPoly& p) noexcept {
#if defined(__aarch64__)
    fsus_mlkem_invntt_arm64(p.c, kKemTbl.inv_zetas.data(), kKemTbl.inv_zetas_qinv.data());
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mlkem_invntt_avx2(p.c, kKemTbl.inv_zetas.data(), kKemTbl.inv_zetas_qinv.data());
#else
    std::size_t k = 127;
    for (std::size_t len = 2; len <= 128; len <<= 1) {
        for (std::size_t start = 0; start < 256; start += 2 * len) {
            const std::int16_t z = kKemTbl.zetas[k--];
            for (std::size_t j = start; j < start + len; ++j) {
                const std::int16_t t = p.c[j];
                p.c[j] = kem_barrett_reduce(static_cast<std::int16_t>(t + p.c[j + len]));
                p.c[j + len] = kem_fqmul(z, static_cast<std::int16_t>(p.c[j + len] - t));
            }
        }
    }
    for (int i = 0; i < 256; ++i) p.c[i] = kem_fqmul(p.c[i], kKemMontF);
#endif
}

[[maybe_unused]] void kem_poly_basemul_acc(KemPoly& r, const KemPoly& a, const KemPoly& b, bool acc) noexcept {
#if defined(__aarch64__)
    fsus_mlkem_basemul_acc_arm64(r.c, a.c, b.c, kKemTbl.bm_zetas.data(), kKemTbl.bm_zetas_qinv.data(), acc ? 1 : 0);
#elif defined(__x86_64__) && defined(__AVX2__)
    fsus_mlkem_basemul_acc_avx2(r.c, a.c, b.c, kKemTbl.bm_zetas.data(), kKemTbl.bm_zetas_qinv.data(), acc ? 1 : 0);
#else
    for (std::size_t i = 0; i < 128; ++i) {
        const std::int16_t a0 = a.c[2 * i], a1 = a.c[2 * i + 1];
        const std::int16_t b0 = b.c[2 * i], b1 = b.c[2 * i + 1];
        const std::int16_t z = kKemTbl.bm_zetas[i];
        const std::int16_t r0 = static_cast<std::int16_t>(kem_fqmul(kem_fqmul(a1, b1), z) + kem_fqmul(a0, b0));
        const std::int16_t r1 = static_cast<std::int16_t>(kem_fqmul(a0, b1) + kem_fqmul(a1, b0));
        if (acc) {
            r.c[2 * i] = static_cast<std::int16_t>(r.c[2 * i] + r0);
            r.c[2 * i + 1] = static_cast<std::int16_t>(r.c[2 * i + 1] + r1);
        } else {
            r.c[2 * i] = r0;
            r.c[2 * i + 1] = r1;
        }
    }
#endif
}

void kem_poly_to_mont(KemPoly& p) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int16x8_t vq = vdupq_n_s16(kKemQ);
    const int16x8_t vr2 = vdupq_n_s16(kKemR2ModQ);
    const int16x8_t vr2q = vdupq_n_s16(static_cast<std::int16_t>(static_cast<std::int32_t>(kKemR2ModQ) * kKemQInv));
    for (int i = 0; i < 256; i += 8) {
        const int16x8_t a = vld1q_s16(p.c + i);
        const int16x8_t t = vmulq_s16(a, vr2q);
        const int16x8_t hi = vqdmulhq_s16(a, vr2);
        const int16x8_t qhi = vqdmulhq_s16(t, vq);
        vst1q_s16(p.c + i, vhsubq_s16(hi, qhi));
    }
#else
    for (int i = 0; i < 256; ++i) p.c[i] = kem_fqmul(p.c[i], kKemR2ModQ);
#endif
}

[[maybe_unused]] void kem_poly_reduce(KemPoly& p) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const int16x8_t vq = vdupq_n_s16(kKemQ);
    const int16x8_t vv = vdupq_n_s16(20159);
    for (int i = 0; i < 256; i += 8) {
        const int16x8_t a = vld1q_s16(p.c + i);
        const int16x8_t t = vrshrq_n_s16(vqdmulhq_s16(a, vv), 11);
        vst1q_s16(p.c + i, vmlsq_s16(a, t, vq));
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    const __m256i vq = _mm256_set1_epi16(kKemQ);
    const __m256i vv = _mm256_set1_epi16(20159);
    for (int i = 0; i < 256; i += 16) {
        const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p.c + i));
        __m256i t = _mm256_mulhi_epi16(a, vv);
        t = _mm256_srai_epi16(_mm256_add_epi16(t, _mm256_set1_epi16(1 << 9)), 10);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(p.c + i), _mm256_sub_epi16(a, _mm256_mullo_epi16(t, vq)));
    }
#else
    for (int i = 0; i < 256; ++i) p.c[i] = kem_barrett_reduce(p.c[i]);
#endif
}

void kem_poly_add(KemPoly& r, const KemPoly& a, const KemPoly& b) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    for (int i = 0; i < 256; i += 8) {
        vst1q_s16(r.c + i, vaddq_s16(vld1q_s16(a.c + i), vld1q_s16(b.c + i)));
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    for (int i = 0; i < 256; i += 16) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(r.c + i),
            _mm256_add_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.c + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.c + i))));
    }
#else
    for (int i = 0; i < 256; ++i) r.c[i] = static_cast<std::int16_t>(a.c[i] + b.c[i]);
#endif
}

void kem_poly_sub(KemPoly& r, const KemPoly& a, const KemPoly& b) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    for (int i = 0; i < 256; i += 8) {
        vst1q_s16(r.c + i, vsubq_s16(vld1q_s16(a.c + i), vld1q_s16(b.c + i)));
    }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__AVX2__)
    for (int i = 0; i < 256; i += 16) {
        _mm256_storeu_si256(
            reinterpret_cast<__m256i*>(r.c + i),
            _mm256_sub_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.c + i)),
                             _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b.c + i))));
    }
#else
    for (int i = 0; i < 256; ++i) r.c[i] = static_cast<std::int16_t>(a.c[i] - b.c[i]);
#endif
}

#if defined(__aarch64__)
struct KemRejTable {
    alignas(64) std::array<std::array<std::uint8_t, 16>, 256> shuf{};
    alignas(64) std::array<std::uint8_t, 256> cnt{};
};

consteval KemRejTable build_kem_rej_table() noexcept {
    KemRejTable t{};
    for (std::size_t m = 0; m < 256; ++m) {
        std::size_t out_pos = 0;
        for (std::size_t k = 0; k < 8; ++k) {
            if ((m >> k) & 1u) {
                t.shuf[m][out_pos * 2 + 0] = static_cast<std::uint8_t>(k * 2);
                t.shuf[m][out_pos * 2 + 1] = static_cast<std::uint8_t>(k * 2 + 1);
                ++out_pos;
            }
        }
        t.cnt[m] = static_cast<std::uint8_t>(out_pos);
        for (std::size_t k = out_pos * 2; k < 16; ++k) t.shuf[m][k] = 255u;
    }
    return t;
}

constexpr KemRejTable kKemRejTbl = build_kem_rej_table();
#endif

// Rejection sampling from SHAKE128 blocks into NTT polynomial (FIPS 203 Alg 7 SampleNTT)
// ARM64 NEON branchless 8-wide vqtbl1 compaction eliminates ~18.7% branch mispredictions!
std::size_t kem_rej_uniform(std::int16_t* dst, std::size_t filled, const std::uint8_t* buf, std::size_t buflen) noexcept {
    std::size_t pos = 0;
#if defined(__aarch64__)
    static constexpr std::uint8_t kUnpackIdx[16] = {
        0, 1,  1, 2,  3, 4,  4, 5,  6, 7,  7, 8,  9, 10,  10, 11
    };
    static constexpr std::int16_t kShift[8] = {0, -4, 0, -4, 0, -4, 0, -4};
    static constexpr std::uint16_t kBitWeights[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t vunpack = vld1q_u8(kUnpackIdx);
    const int16x8_t vshift = vld1q_s16(kShift);
    const uint16x8_t vmask12 = vdupq_n_u16(0x0FFFu);
    const uint16x8_t vq = vdupq_n_u16(static_cast<std::uint16_t>(kKemQ));
    const uint16x8_t vbits = vld1q_u16(kBitWeights);
    while (filled < 256 && pos + 16 <= buflen) {
        const uint8x16_t raw = vld1q_u8(buf + pos);
        const uint16x8_t c = vandq_u16(vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, vunpack)), vshift), vmask12);
        const uint16x8_t ok = vcltq_u16(c, vq);
        const std::uint8_t m = static_cast<std::uint8_t>(vaddvq_u16(vandq_u16(ok, vbits)));
        const std::size_t cnt = kKemRejTbl.cnt[m];
        const uint8x16_t compacted = vqtbl1q_u8(vreinterpretq_u8_u16(c), vld1q_u8(kKemRejTbl.shuf[m].data()));
        if (filled + 8 <= 256) [[likely]] {
            vst1q_s16(dst + filled, vreinterpretq_s16_u8(compacted));
            filled += cnt;
        } else {
            alignas(16) std::int16_t tmp[8];
            vst1q_s16(tmp, vreinterpretq_s16_u8(compacted));
            const std::size_t take = std::min(cnt, 256 - filled);
            for (std::size_t k = 0; k < take; ++k) dst[filled + k] = tmp[k];
            filled += take;
        }
        pos += 12;
    }
#endif
    while (filled < 256 && pos + 3 <= buflen) {
        const std::uint16_t d1 = static_cast<std::uint16_t>(buf[pos]) | (static_cast<std::uint16_t>(buf[pos + 1] & 0x0Fu) << 8);
        const std::uint16_t d2 = static_cast<std::uint16_t>(buf[pos + 1] >> 4) | (static_cast<std::uint16_t>(buf[pos + 2]) << 4);
        pos += 3;
        if (d1 < static_cast<std::uint16_t>(kKemQ)) dst[filled++] = static_cast<std::int16_t>(d1);
        if (filled < 256 && d2 < static_cast<std::uint16_t>(kKemQ)) dst[filled++] = static_cast<std::int16_t>(d2);
    }
    return filled;
}

// Batched matrix A expansion (3x3 = 9 entries).
// On ARM64 FEAT_SHA3, pairs all 8 entries in 4 native register-resident 3-block SHAKE128 x2 bursts
// plus 1 native 3-block SHAKE128 x1 burst for (2,2), eliminating 4x<->2x transpose and block-boundary tails!
void kem_expand_matrix(std::span<const std::uint8_t, 32> rho, KemPoly A[3][3], bool transposed) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        auto expand_pair = [&](int i0, int j0, int i1, int j1) noexcept {
            const std::uint16_t ij0 = transposed
                ? static_cast<std::uint16_t>((i0 & 0xFF) | ((j0 & 0xFF) << 8))
                : static_cast<std::uint16_t>((j0 & 0xFF) | ((i0 & 0xFF) << 8));
            const std::uint16_t ij1 = transposed
                ? static_cast<std::uint16_t>((i1 & 0xFF) | ((j1 & 0xFF) << 8))
                : static_cast<std::uint16_t>((j1 & 0xFF) | ((i1 & 0xFF) << 8));
            alignas(16) std::uint8_t b0[504], b1[504];
            alignas(64) std::uint64_t st2[50];
            fsus_shake128_x2_nblocks_arm64(rho.data(), ij0, ij1, b0, b1, st2, 3);
            std::size_t c0 = kem_rej_uniform(A[i0][j0].c, 0, b0, 504);
            std::size_t c1 = kem_rej_uniform(A[i1][j1].c, 0, b1, 504);
            while (c0 < 256 || c1 < 256) [[unlikely]] {
                fsus_keccak_f1600_x2_arm64(st2);
                alignas(16) std::uint8_t e0[168], e1[168];
                for (std::size_t w = 0; w < 21; ++w) {
                    write_u64_le(e0 + w * 8, st2[2 * w + 0]);
                    write_u64_le(e1 + w * 8, st2[2 * w + 1]);
                }
                if (c0 < 256) c0 = kem_rej_uniform(A[i0][j0].c, c0, e0, 168);
                if (c1 < 256) c1 = kem_rej_uniform(A[i1][j1].c, c1, e1, 168);
            }
        };
        expand_pair(0, 0, 0, 1);
        expand_pair(0, 2, 1, 0);
        expand_pair(1, 1, 1, 2);
        expand_pair(2, 0, 2, 1);

        alignas(16) std::uint8_t b8[504];
        alignas(64) std::uint64_t st1[25];
        fsus_shake128_x1_nblocks_arm64(rho.data(), static_cast<std::uint16_t>(2u | (2u << 8)), b8, st1, 3);
        std::size_t c8 = kem_rej_uniform(A[2][2].c, 0, b8, 504);
        while (c8 < 256) [[unlikely]] {
            fsus_keccak_f1600_arm64(st1);
            c8 = kem_rej_uniform(A[2][2].c, c8, reinterpret_cast<const std::uint8_t*>(st1), 168);
        }
        return;
    }
#endif
    auto expand_4 = [&](std::array<std::pair<int, int>, 4> coords) noexcept {
        std::array<std::array<std::uint8_t, 34>, 4> seeds{};
        for (std::size_t k = 0; k < 4; ++k) {
            std::memcpy(seeds[k].data(), rho.data(), 32);
            const int i = coords[k].first;
            const int j = coords[k].second;
            seeds[k][32] = static_cast<std::uint8_t>(transposed ? i : j);
            seeds[k][33] = static_cast<std::uint8_t>(transposed ? j : i);
        }
        Shake4x xof(168);
        xof.absorb_once(seeds[0], seeds[1], seeds[2], seeds[3]);
        std::array<std::size_t, 4> ctr{};
        alignas(8) std::uint8_t b0[168], b1[168], b2[168], b3[168];
        while (ctr[0] < 256 || ctr[1] < 256 || ctr[2] < 256 || ctr[3] < 256) {
            xof.squeeze_block(b0, b1, b2, b3);
            if (ctr[0] < 256) ctr[0] = kem_rej_uniform(A[coords[0].first][coords[0].second].c, ctr[0], b0, 168);
            if (ctr[1] < 256) ctr[1] = kem_rej_uniform(A[coords[1].first][coords[1].second].c, ctr[1], b1, 168);
            if (ctr[2] < 256) ctr[2] = kem_rej_uniform(A[coords[2].first][coords[2].second].c, ctr[2], b2, 168);
            if (ctr[3] < 256) ctr[3] = kem_rej_uniform(A[coords[3].first][coords[3].second].c, ctr[3], b3, 168);
        }
    };

    expand_4({{{0, 0}, {0, 1}, {0, 2}, {1, 0}}});
    expand_4({{{1, 1}, {1, 2}, {2, 0}, {2, 1}}});

    // Entry (2, 2)
    std::array<std::uint8_t, 34> s8{};
    std::memcpy(s8.data(), rho.data(), 32);
    s8[32] = 2u;
    s8[33] = 2u;
    KeccakSponge sp(168, 0x1Fu);
    sp.absorb(s8);
    std::size_t c8 = 0;
    alignas(8) std::uint8_t blk[168];
    while (c8 < 256) {
        sp.squeeze(blk);
        c8 = kem_rej_uniform(A[2][2].c, c8, blk, 168);
    }
}

// FIPS 203 Alg 8 SamplePolyCBD_2 (eta = 2: 128 bytes -> 256 coeffs in [-2, 2])
void kem_cbd2(KemPoly& p, std::span<const std::uint8_t, 128> buf) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const uint8x16_t m55 = vdupq_n_u8(0x55u);
    const uint8x16_t m03 = vdupq_n_u8(0x03u);
    for (std::size_t i = 0; i < 8; ++i) {
        const uint8x16_t t = vld1q_u8(buf.data() + i * 16);
        const uint8x16_t d = vaddq_u8(vandq_u8(t, m55), vandq_u8(vshrq_n_u8(t, 1), m55));
        const int8x16_t c0 = vsubq_s8(
            vreinterpretq_s8_u8(vandq_u8(d, m03)),
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(d, 2), m03)));
        const int8x16_t c1 = vsubq_s8(
            vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(d, 4), m03)),
            vreinterpretq_s8_u8(vshrq_n_u8(d, 6)));
        const int8x16_t lo8 = vzip1q_s8(c0, c1);
        const int8x16_t hi8 = vzip2q_s8(c0, c1);
        vst1q_s16(p.c + i * 32 + 0,  vmovl_s8(vget_low_s8(lo8)));
        vst1q_s16(p.c + i * 32 + 8,  vmovl_high_s8(lo8));
        vst1q_s16(p.c + i * 32 + 16, vmovl_s8(vget_low_s8(hi8)));
        vst1q_s16(p.c + i * 32 + 24, vmovl_high_s8(hi8));
    }
#else
    for (std::size_t i = 0; i < 32; ++i) {
        const std::uint32_t t = read_u32_le(buf.data() + 4 * i);
        std::uint32_t d = t & 0x55555555u;
        d += (t >> 1) & 0x55555555u;
        for (std::size_t j = 0; j < 8; ++j) {
            const std::int16_t a = static_cast<std::int16_t>((d >> (4 * j)) & 0x3u);
            const std::int16_t b = static_cast<std::int16_t>((d >> (4 * j + 2)) & 0x3u);
            p.c[8 * i + j] = static_cast<std::int16_t>(a - b);
        }
    }
#endif
}

void kem_sample_cbd2_x2(
    std::span<const std::uint8_t, 32> seed,
    std::uint8_t n0, std::uint8_t n1,
    KemPoly& p0, KemPoly& p1) noexcept;

void kem_sample_cbd2_x4(
    std::span<const std::uint8_t, 32> seed,
    std::uint8_t n0, std::uint8_t n1, std::uint8_t n2, std::uint8_t n3,
    KemPoly& p0, KemPoly& p1, KemPoly& p2, KemPoly& p3) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        kem_sample_cbd2_x2(seed, n0, n1, p0, p1);
        kem_sample_cbd2_x2(seed, n2, n3, p2, p3);
        return;
    }
#endif
    std::array<std::array<std::uint8_t, 33>, 4> in{};
    const std::array<std::uint8_t, 4> nonces = {n0, n1, n2, n3};
    for (std::size_t k = 0; k < 4; ++k) {
        std::memcpy(in[k].data(), seed.data(), 32);
        in[k][32] = nonces[k];
    }
    Shake4x xof(136);
    xof.absorb_once(in[0], in[1], in[2], in[3]);
    alignas(8) std::array<std::uint8_t, 128> b0{}, b1{}, b2{}, b3{};
    xof.squeeze_bytes(b0, b1, b2, b3);
    kem_cbd2(p0, b0);
    kem_cbd2(p1, b1);
    kem_cbd2(p2, b2);
    kem_cbd2(p3, b3);
    sec::secure_zero(in.data(), sizeof(in));
    sec::secure_zero(b0);
    sec::secure_zero(b1);
    sec::secure_zero(b2);
    sec::secure_zero(b3);
}

void kem_sample_cbd2_x2(
    std::span<const std::uint8_t, 32> seed,
    std::uint8_t n0, std::uint8_t n1,
    KemPoly& p0, KemPoly& p1) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        alignas(64) std::uint64_t st2[50]{};
        for (std::size_t w = 0; w < 4; ++w) {
            const std::uint64_t sw = read_u64_le(seed.data() + w * 8);
            st2[2 * w + 0] = sw;
            st2[2 * w + 1] = sw;
        }
        st2[2 * 4 + 0] = static_cast<std::uint64_t>(n0) | (static_cast<std::uint64_t>(0x1Fu) << 8);
        st2[2 * 4 + 1] = static_cast<std::uint64_t>(n1) | (static_cast<std::uint64_t>(0x1Fu) << 8);
        st2[2 * 16 + 0] = 0x8000000000000000ULL;
        st2[2 * 16 + 1] = 0x8000000000000000ULL;
        fsus_keccak_f1600_x2_arm64(st2);
        alignas(8) std::array<std::uint8_t, 128> b0{}, b1{};
        for (std::size_t w = 0; w < 16; ++w) {
            write_u64_le(b0.data() + w * 8, st2[2 * w + 0]);
            write_u64_le(b1.data() + w * 8, st2[2 * w + 1]);
        }
        kem_cbd2(p0, b0);
        kem_cbd2(p1, b1);
        sec::secure_zero(st2, sizeof(st2));
        sec::secure_zero(b0);
        sec::secure_zero(b1);
        return;
    }
#endif
    KemPoly d0, d1;
    kem_sample_cbd2_x4(seed, n0, n1, n0, n1, p0, p1, d0, d1);
    sec::secure_zero(&d0, sizeof(d0));
    sec::secure_zero(&d1, sizeof(d1));
}

void kem_sample_cbd2_x3(
    std::span<const std::uint8_t, 32> seed,
    std::uint8_t n0, std::uint8_t n1, std::uint8_t n2,
    KemPoly& p0, KemPoly& p1, KemPoly& p2) noexcept {
#if defined(__aarch64__)
#if !defined(__ARM_FEATURE_SHA3)
    if (arm64_has_sha3())
#endif
    {
        kem_sample_cbd2_x2(seed, n0, n1, p0, p1);
        alignas(64) std::uint64_t st1[25]{};
        for (std::size_t w = 0; w < 4; ++w) st1[w] = read_u64_le(seed.data() + w * 8);
        st1[4] = static_cast<std::uint64_t>(n2) | (static_cast<std::uint64_t>(0x1Fu) << 8);
        st1[16] = 0x8000000000000000ULL;
        fsus_keccak_f1600_arm64(st1);
        alignas(16) std::array<std::uint8_t, 128> b2{};
        std::memcpy(b2.data(), st1, 128);
        kem_cbd2(p2, b2);
        sec::secure_zero(st1, sizeof(st1));
        sec::secure_zero(b2);
        return;
    }
#endif
    KemPoly dummy;
    kem_sample_cbd2_x4(seed, n0, n1, n2, n2, p0, p1, p2, dummy);
    sec::secure_zero(&dummy, sizeof(dummy));
}

#if defined(__aarch64__)
// Exact constant-time NEON canonicalization for ALL int16_t values into [0, 3328].
// Verified across all 65,536 int16_t inputs: r in [-1664, 1664], so a single sign-mask add maps to [0, 3328]!
[[nodiscard]] inline uint16x8_t kem_canon_neon(int16x8_t v) noexcept {
    const int16x8_t v20159 = vdupq_n_s16(20159);
    const int16x8_t vq = vdupq_n_s16(kKemQ);
    const int16x8_t t = vrshrq_n_s16(vqdmulhq_s16(v, v20159), 11);
    const int16x8_t r = vmlsq_s16(v, t, vq);
    return vreinterpretq_u16_s16(vaddq_s16(r, vandq_s16(vshrq_n_s16(r, 15), vq)));
}
#endif

void kem_encode_12(std::uint8_t* out384, const KemPoly& p) noexcept {
#if defined(__aarch64__)
    static constexpr std::uint8_t kPack12[16] = {
        0, 1, 2,  4, 5, 6,  8, 9, 10,  12, 13, 14,  255, 255, 255, 255
    };
    const uint8x16_t vpack = vld1q_u8(kPack12);
    const uint32x4_t m16 = vdupq_n_u32(0xFFFFu);
    for (std::size_t i = 0; i < 32; ++i) {
        const uint32x4_t u32 = vreinterpretq_u32_u16(kem_canon_neon(vld1q_s16(p.c + 8 * i)));
        const uint32x4_t p24 = vorrq_u32(vandq_u32(u32, m16), vshlq_n_u32(vshrq_n_u32(u32, 16), 12));
        const uint8x16_t bytes = vqtbl1q_u8(vreinterpretq_u8_u32(p24), vpack);
        vst1_u8(out384 + 12 * i, vget_low_u8(bytes));
        const std::uint32_t hi4 = vgetq_lane_u32(vreinterpretq_u32_u8(bytes), 2);
        std::memcpy(out384 + 12 * i + 8, &hi4, 4);
    }
#else
    for (std::size_t i = 0; i < 128; ++i) {
        const std::uint16_t t0 = kem_canon(p.c[2 * i]);
        const std::uint16_t t1 = kem_canon(p.c[2 * i + 1]);
        out384[3 * i + 0] = static_cast<std::uint8_t>(t0 & 0xFFu);
        out384[3 * i + 1] = static_cast<std::uint8_t>((t0 >> 8) | ((t1 & 0x0Fu) << 4));
        out384[3 * i + 2] = static_cast<std::uint8_t>(t1 >> 4);
    }
#endif
}

void kem_decode_12(KemPoly& p, const std::uint8_t* in384) noexcept {
#if defined(__aarch64__)
    static constexpr std::uint8_t kIdx[16] = {
        0, 1,  1, 2,  3, 4,  4, 5,  6, 7,  7, 8,  9, 10,  10, 11
    };
    static constexpr std::int16_t kShift[8] = {0, -4, 0, -4, 0, -4, 0, -4};
    const uint8x16_t vidx = vld1q_u8(kIdx);
    const int16x8_t vshift = vld1q_s16(kShift);
    const uint16x8_t vmask = vdupq_n_u16(0x0FFFu);
    for (std::size_t i = 0; i < 30; ++i) {
        const uint8x16_t raw = vld1q_u8(in384 + 12 * i);
        const uint16x8_t u = vandq_u16(vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidx)), vshift), vmask);
        vst1q_s16(p.c + 8 * i, vreinterpretq_s16_u16(u));
    }
    for (std::size_t i = 120; i < 128; ++i) {
        p.c[2 * i + 0] = static_cast<std::int16_t>(
            static_cast<std::uint16_t>(in384[3 * i + 0]) | (static_cast<std::uint16_t>(in384[3 * i + 1] & 0x0Fu) << 8));
        p.c[2 * i + 1] = static_cast<std::int16_t>(
            static_cast<std::uint16_t>(in384[3 * i + 1] >> 4) | (static_cast<std::uint16_t>(in384[3 * i + 2]) << 4));
    }
#else
    for (std::size_t i = 0; i < 128; ++i) {
        p.c[2 * i + 0] = static_cast<std::int16_t>(
            static_cast<std::uint16_t>(in384[3 * i + 0]) | (static_cast<std::uint16_t>(in384[3 * i + 1] & 0x0Fu) << 8));
        p.c[2 * i + 1] = static_cast<std::int16_t>(
            static_cast<std::uint16_t>(in384[3 * i + 1] >> 4) | (static_cast<std::uint16_t>(in384[3 * i + 2]) << 4));
    }
#endif
}

// Constant-time FIPS 203 Compress_d(x) using verified exact magic multiplier M = 10321340 = ceil(2^35 / 3329)
template <unsigned D>
[[maybe_unused]] [[nodiscard]] inline std::uint32_t kem_compress(std::int16_t coeff) noexcept {
    constexpr std::uint64_t kMul = 10321340ULL;
    constexpr std::uint32_t kMask = (1u << D) - 1u;
    const std::uint64_t x = kem_canon(coeff);
    return static_cast<std::uint32_t>((((x << D) + 1664ULL) * kMul) >> 35) & kMask;
}

void kem_encode_u10(std::uint8_t* out960, const KemPoly u[3]) noexcept {
    std::uint8_t* dst = out960;
#if defined(__aarch64__)
    static constexpr std::uint8_t kPack10[16] = {
        0, 1, 2, 3, 4,  8, 9, 10, 11, 12,  255, 255, 255, 255, 255, 255
    };
    const uint8x16_t vpack = vld1q_u8(kPack10);
    const int32x4_t v1664 = vdupq_n_s32(1664);
    const int32x4_t vmul = vdupq_n_s32(645084); // Exact for all x in [0,3328]: sqdmulh((x<<10)+1664, 645084) == floor(((x<<10)+1664)/3329)!
    const uint32x4_t v03ff = vdupq_n_u32(0x03FFu);
    const uint64x2_t v0fffff = vdupq_n_u64(0xFFFFFULL);
    for (std::size_t i = 0; i < kKemK; ++i) {
        for (std::size_t j = 0; j < 32; ++j) {
            const uint16x8_t c = kem_canon_neon(vld1q_s16(u[i].c + 8 * j));
            const int32x4_t n0 = vaddq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c))), 10), v1664);
            const int32x4_t n1 = vaddq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_high_u16(c)), 10), v1664);
            const uint32x4_t q0 = vandq_u32(vreinterpretq_u32_s32(vqdmulhq_s32(n0, vmul)), v03ff);
            const uint32x4_t q1 = vandq_u32(vreinterpretq_u32_s32(vqdmulhq_s32(n1, vmul)), v03ff);
            const uint32x4_t ev = vuzp1q_u32(q0, q1);
            const uint32x4_t od = vuzp2q_u32(q0, q1);
            const uint64x2_t p20 = vreinterpretq_u64_u32(vorrq_u32(ev, vshlq_n_u32(od, 10)));
            const uint64x2_t p40 = vorrq_u64(vandq_u64(p20, v0fffff), vshlq_n_u64(vshrq_n_u64(p20, 32), 20));
            const uint8x16_t bytes = vqtbl1q_u8(vreinterpretq_u8_u64(p40), vpack);
            vst1_u8(dst, vget_low_u8(bytes));
            const std::uint16_t hi2 = vgetq_lane_u16(vreinterpretq_u16_u8(bytes), 4);
            std::memcpy(dst + 8, &hi2, 2);
            dst += 10;
        }
    }
#else
    for (std::size_t i = 0; i < kKemK; ++i) {
        for (std::size_t j = 0; j < 64; ++j) {
            const std::uint32_t t0 = kem_compress<10>(u[i].c[4 * j + 0]);
            const std::uint32_t t1 = kem_compress<10>(u[i].c[4 * j + 1]);
            const std::uint32_t t2 = kem_compress<10>(u[i].c[4 * j + 2]);
            const std::uint32_t t3 = kem_compress<10>(u[i].c[4 * j + 3]);
            dst[0] = static_cast<std::uint8_t>(t0);
            dst[1] = static_cast<std::uint8_t>((t0 >> 8) | (t1 << 2));
            dst[2] = static_cast<std::uint8_t>((t1 >> 6) | (t2 << 4));
            dst[3] = static_cast<std::uint8_t>((t2 >> 4) | (t3 << 6));
            dst[4] = static_cast<std::uint8_t>(t3 >> 2);
            dst += 5;
        }
    }
#endif
}

void kem_decode_u10(KemPoly u[3], const std::uint8_t* in960) noexcept {
#if defined(__aarch64__)
    static constexpr std::uint8_t kIdx[16] = {
        0, 1,  1, 2,  2, 3,  3, 4,  5, 6,  6, 7,  7, 8,  8, 9
    };
    static constexpr std::int16_t kShift[8] = {0, -2, -4, -6, 0, -2, -4, -6};
    const uint8x16_t vidx = vld1q_u8(kIdx);
    const int16x8_t vshift = vld1q_s16(kShift);
    const uint16x8_t vmask = vdupq_n_u16(0x03FFu);
    const uint16x4_t vq = vdup_n_u16(3329u);
    const std::uint8_t* src = in960;
    for (std::size_t i = 0; i < kKemK; ++i) {
        for (std::size_t j = 0; j < 31; ++j) {
            const uint8x16_t raw = vld1q_u8(src);
            const uint16x8_t t = vandq_u16(vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidx)), vshift), vmask);
            const uint16x4_t lo = vrshrn_n_u32(vmull_u16(vget_low_u16(t), vq), 10);
            const uint16x4_t hi = vrshrn_n_u32(vmull_u16(vget_high_u16(t), vq), 10);
            vst1q_s16(u[i].c + 8 * j, vreinterpretq_s16_u16(vcombine_u16(lo, hi)));
            src += 10;
        }
        for (std::size_t j = 62; j < 64; ++j) {
            const std::uint32_t t0 = static_cast<std::uint32_t>(src[0]) | (static_cast<std::uint32_t>(src[1] & 0x03u) << 8);
            const std::uint32_t t1 = static_cast<std::uint32_t>(src[1] >> 2) | (static_cast<std::uint32_t>(src[2] & 0x0Fu) << 6);
            const std::uint32_t t2 = static_cast<std::uint32_t>(src[2] >> 4) | (static_cast<std::uint32_t>(src[3] & 0x3Fu) << 4);
            const std::uint32_t t3 = static_cast<std::uint32_t>(src[3] >> 6) | (static_cast<std::uint32_t>(src[4]) << 2);
            u[i].c[4 * j + 0] = static_cast<std::int16_t>((t0 * 3329u + 512u) >> 10);
            u[i].c[4 * j + 1] = static_cast<std::int16_t>((t1 * 3329u + 512u) >> 10);
            u[i].c[4 * j + 2] = static_cast<std::int16_t>((t2 * 3329u + 512u) >> 10);
            u[i].c[4 * j + 3] = static_cast<std::int16_t>((t3 * 3329u + 512u) >> 10);
            src += 5;
        }
    }
#else
    const std::uint8_t* src = in960;
    for (std::size_t i = 0; i < kKemK; ++i) {
        for (std::size_t j = 0; j < 64; ++j) {
            const std::uint32_t t0 = static_cast<std::uint32_t>(src[0]) | (static_cast<std::uint32_t>(src[1] & 0x03u) << 8);
            const std::uint32_t t1 = static_cast<std::uint32_t>(src[1] >> 2) | (static_cast<std::uint32_t>(src[2] & 0x0Fu) << 6);
            const std::uint32_t t2 = static_cast<std::uint32_t>(src[2] >> 4) | (static_cast<std::uint32_t>(src[3] & 0x3Fu) << 4);
            const std::uint32_t t3 = static_cast<std::uint32_t>(src[3] >> 6) | (static_cast<std::uint32_t>(src[4]) << 2);
            u[i].c[4 * j + 0] = static_cast<std::int16_t>((t0 * 3329u + 512u) >> 10);
            u[i].c[4 * j + 1] = static_cast<std::int16_t>((t1 * 3329u + 512u) >> 10);
            u[i].c[4 * j + 2] = static_cast<std::int16_t>((t2 * 3329u + 512u) >> 10);
            u[i].c[4 * j + 3] = static_cast<std::int16_t>((t3 * 3329u + 512u) >> 10);
            src += 5;
        }
    }
#endif
}

void kem_encode_v4(std::uint8_t* out128, const KemPoly& v) noexcept {
#if defined(__aarch64__)
    static constexpr std::uint8_t kPack4[8] = {0, 4, 8, 12, 0, 0, 0, 0};
    const uint8x8_t vpack4 = vld1_u8(kPack4);
    const int32x4_t v1664 = vdupq_n_s32(1664);
    const int32x4_t vmul = vdupq_n_s32(645084);
    const uint32x4_t v0f = vdupq_n_u32(0x0Fu);
    for (std::size_t i = 0; i < 32; ++i) {
        const uint16x8_t c = kem_canon_neon(vld1q_s16(v.c + 8 * i));
        const int32x4_t n0 = vaddq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c))), 4), v1664);
        const int32x4_t n1 = vaddq_s32(vshlq_n_s32(vreinterpretq_s32_u32(vmovl_high_u16(c)), 4), v1664);
        const uint32x4_t q0 = vandq_u32(vreinterpretq_u32_s32(vqdmulhq_s32(n0, vmul)), v0f);
        const uint32x4_t q1 = vandq_u32(vreinterpretq_u32_s32(vqdmulhq_s32(n1, vmul)), v0f);
        const uint32x4_t nib = vorrq_u32(vuzp1q_u32(q0, q1), vshlq_n_u32(vuzp2q_u32(q0, q1), 4));
        const uint8x8_t packed = vqtbl1_u8(vreinterpretq_u8_u32(nib), vpack4);
        const std::uint32_t w4 = vget_lane_u32(vreinterpret_u32_u8(packed), 0);
        std::memcpy(out128 + 4 * i, &w4, 4);
    }
#else
    for (std::size_t i = 0; i < 128; ++i) {
        const std::uint32_t t0 = kem_compress<4>(v.c[2 * i + 0]);
        const std::uint32_t t1 = kem_compress<4>(v.c[2 * i + 1]);
        out128[i] = static_cast<std::uint8_t>(t0 | (t1 << 4));
    }
#endif
}

void kem_decode_v4(KemPoly& v, const std::uint8_t* in128) noexcept {
#if defined(__aarch64__) || defined(__ARM_NEON)
    const uint8x16_t m0f = vdupq_n_u8(0x0Fu);
    const uint16x8_t vq = vdupq_n_u16(3329u);
    for (std::size_t i = 0; i < 8; ++i) {
        const uint8x16_t raw = vld1q_u8(in128 + i * 16);
        const uint8x16_t t0 = vandq_u8(raw, m0f);
        const uint8x16_t t1 = vshrq_n_u8(raw, 4);
        const uint8x16_t lo = vzip1q_u8(t0, t1);
        const uint8x16_t hi = vzip2q_u8(t0, t1);
        vst1q_s16(v.c + i * 32 + 0,  vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(vmovl_u8(vget_low_u8(lo)), vq), 4)));
        vst1q_s16(v.c + i * 32 + 8,  vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(vmovl_high_u8(lo), vq), 4)));
        vst1q_s16(v.c + i * 32 + 16, vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(vmovl_u8(vget_low_u8(hi)), vq), 4)));
        vst1q_s16(v.c + i * 32 + 24, vreinterpretq_s16_u16(vrshrq_n_u16(vmulq_u16(vmovl_high_u8(hi), vq), 4)));
    }
#else
    for (std::size_t i = 0; i < 128; ++i) {
        const std::uint32_t t0 = in128[i] & 0x0Fu;
        const std::uint32_t t1 = in128[i] >> 4;
        v.c[2 * i + 0] = static_cast<std::int16_t>((t0 * 3329u + 8u) >> 4);
        v.c[2 * i + 1] = static_cast<std::int16_t>((t1 * 3329u + 8u) >> 4);
    }
#endif
}

void kem_msg_to_poly(KemPoly& p, std::span<const std::uint8_t, 32> msg) noexcept {
    for (std::size_t i = 0; i < 32; ++i) {
        for (std::size_t j = 0; j < 8; ++j) {
            const std::uint32_t bit = (static_cast<std::uint32_t>(msg[i]) >> j) & 1u;
            const std::uint32_t mask = 0u - sec::ct_barrier_u32(bit);
            p.c[8 * i + j] = static_cast<std::int16_t>(mask & 1665u); // ceil(3329/2) = 1665
        }
    }
}

void kem_poly_to_msg(std::span<std::uint8_t, 32> msg, const KemPoly& p) noexcept {
#if defined(__aarch64__)
    static constexpr std::uint16_t kBitWeights[8] = {1, 2, 4, 8, 16, 32, 64, 128};
    const int16x8_t v20159 = vdupq_n_s16(20159);
    const int16x8_t vq = vdupq_n_s16(kKemQ);
    const int16x8_t v833 = vdupq_n_s16(833);
    const uint16x8_t vbits = vld1q_u16(kBitWeights);
    for (std::size_t i = 0; i < 32; ++i) {
        const int16x8_t v = vld1q_s16(p.c + 8 * i);
        // Centered residue r in [-1664, 1664]: Compress_1(r) == 1 iff |r| >= 833 (exact across all 65536 int16)!
        const int16x8_t t = vrshrq_n_s16(vqdmulhq_s16(v, v20159), 11);
        const int16x8_t r = vmlsq_s16(v, t, vq);
        const uint16x8_t mask = vcgeq_s16(vabsq_s16(r), v833);
        msg[i] = static_cast<std::uint8_t>(vaddvq_u16(vandq_u16(mask, vbits)));
    }
#else
    for (std::size_t i = 0; i < 32; ++i) {
        std::uint8_t byte = 0;
        for (std::size_t j = 0; j < 8; ++j) {
            byte |= static_cast<std::uint8_t>(kem_compress<1>(p.c[8 * i + j]) << j);
        }
        msg[i] = byte;
    }
#endif
}

void kpke_encrypt(
    std::span<const std::uint8_t, kMlKem768EkBytes> ek,
    std::span<const std::uint8_t, 32> m,
    std::span<const std::uint8_t, 32> coins,
    std::span<std::uint8_t, kMlKem768CtBytes> out_ct) noexcept {
    alignas(64) KemPoly t_hat[3];
    for (std::size_t i = 0; i < 3; ++i) kem_decode_12(t_hat[i], ek.data() + i * 384);
    const std::span<const std::uint8_t, 32> rho(ek.data() + 1152, 32);

    alignas(64) KemPoly at[3][3];
    kem_expand_matrix(rho, at, true);

    alignas(64) KemPoly y[3], e1[3], e2;
    kem_sample_cbd2_x4(coins, 0, 1, 2, 3, y[0], y[1], y[2], e1[0]);
    kem_sample_cbd2_x3(coins, 4, 5, 6, e1[1], e1[2], e2);

    for (std::size_t i = 0; i < 3; ++i) kem_poly_ntt(y[i]);

    alignas(64) KemPoly u[3];
    for (std::size_t i = 0; i < 3; ++i) {
        kem_polyvec_dot3(u[i], at[i], y);
        kem_poly_invntt(u[i]);
        kem_poly_add(u[i], u[i], e1[i]);
    }

    alignas(64) KemPoly v, mpoly;
    kem_polyvec_dot3(v, t_hat, y);
    kem_poly_invntt(v);
    kem_msg_to_poly(mpoly, m);
    kem_poly_add(v, v, e2);
    kem_poly_add(v, v, mpoly);

    kem_encode_u10(out_ct.data(), u);
    kem_encode_v4(out_ct.data() + 960, v);

    sec::secure_zero(y, sizeof(y));
    sec::secure_zero(e1, sizeof(e1));
    sec::secure_zero(&e2, sizeof(e2));
    sec::secure_zero(&mpoly, sizeof(mpoly));
}

void kpke_decrypt(
    const std::uint8_t* dk_pke,
    std::span<const std::uint8_t, kMlKem768CtBytes> ct,
    std::span<std::uint8_t, 32> out_m) noexcept {
    alignas(64) KemPoly u[3], s_hat[3], v, su;
    kem_decode_u10(u, ct.data());
    kem_decode_v4(v, ct.data() + 960);
    for (std::size_t i = 0; i < 3; ++i) {
        kem_decode_12(s_hat[i], dk_pke + i * 384);
        kem_poly_ntt(u[i]);
    }
    kem_polyvec_dot3(su, s_hat, u);
    kem_poly_invntt(su);
    kem_poly_sub(v, v, su);
    kem_poly_to_msg(out_m, v);

    sec::secure_zero(s_hat, sizeof(s_hat));
    sec::secure_zero(&su, sizeof(su));
    sec::secure_zero(&v, sizeof(v));
}

} // namespace

bool ml_kem_768_validate_ek(std::span<const std::uint8_t, kMlKem768EkBytes> ek) noexcept {
    // FIPS 203 §7.2 encapsulation key modulus check: every 12-bit coefficient < 3329
#if defined(__aarch64__)
    static constexpr std::uint8_t kIdx[16] = {
        0, 1,  1, 2,  3, 4,  4, 5,  6, 7,  7, 8,  9, 10,  10, 11
    };
    static constexpr std::int16_t kShift[8] = {0, -4, 0, -4, 0, -4, 0, -4};
    const uint8x16_t vidx = vld1q_u8(kIdx);
    const int16x8_t vshift = vld1q_s16(kShift);
    const uint16x8_t vmask = vdupq_n_u16(0x0FFFu);
    const uint16x8_t vq = vdupq_n_u16(static_cast<std::uint16_t>(kKemQ));
    uint16x8_t bad = vdupq_n_u16(0);
    // ek has 1184 bytes (1152 coeff bytes + 32 rho bytes), so 16-byte loads at 12*i (max 1140+16=1156 < 1184) are always in-bounds!
    for (std::size_t i = 0; i < 1152; i += 12) {
        const uint8x16_t raw = vld1q_u8(ek.data() + i);
        const uint16x8_t u = vandq_u16(vshlq_u16(vreinterpretq_u16_u8(vqtbl1q_u8(raw, vidx)), vshift), vmask);
        bad = vorrq_u16(bad, vcgeq_u16(u, vq));
    }
    return vmaxvq_u16(bad) == 0u;
#else
    for (std::size_t i = 0; i < 1152; i += 3) {
        const std::uint16_t c0 = static_cast<std::uint16_t>(ek[i]) | (static_cast<std::uint16_t>(ek[i + 1] & 0x0Fu) << 8);
        const std::uint16_t c1 = static_cast<std::uint16_t>(ek[i + 1] >> 4) | (static_cast<std::uint16_t>(ek[i + 2]) << 4);
        if (c0 >= static_cast<std::uint16_t>(kKemQ) || c1 >= static_cast<std::uint16_t>(kKemQ)) {
            return false;
        }
    }
    return true;
#endif
}

MlKem768KeyPair ml_kem_768_keygen_internal(
    std::span<const std::uint8_t, 32> d,
    std::span<const std::uint8_t, 32> z) noexcept {
    MlKem768KeyPair kp{};

    // (rho, sigma) = G(d || 0x03) per FIPS 203 Alg 13 line 1
    sec::SecretBytes<33> d_dom{};
    std::memcpy(d_dom.data(), d.data(), 32);
    d_dom[32] = static_cast<std::uint8_t>(kKemK);
    auto g = sha3_512(d_dom.cspan());
    std::array<std::uint8_t, 32> rho{};
    sec::SecretBytes<32> sigma{};
    std::memcpy(rho.data(), g.data(), 32);
    std::memcpy(sigma.data(), g.data() + 32, 32);
    sec::secure_zero(g);

    alignas(64) KemPoly A[3][3];
    kem_expand_matrix(rho, A, false);

    alignas(64) KemPoly s[3], e[3];
    kem_sample_cbd2_x4(sigma.cspan(), 0, 1, 2, 3, s[0], s[1], s[2], e[0]);
    kem_sample_cbd2_x2(sigma.cspan(), 4, 5, e[1], e[2]);

    for (std::size_t i = 0; i < 3; ++i) {
        kem_poly_ntt(s[i]);
        kem_poly_ntt(e[i]);
    }

    // Encode dk_PKE = ByteEncode_12(s_hat) before converting copy of s to Montgomery for A*s
    for (std::size_t i = 0; i < 3; ++i) {
        kem_encode_12(kp.dk.data() + i * 384, s[i]);
        kem_poly_to_mont(s[i]);
    }

    alignas(64) KemPoly t_hat[3];
    for (std::size_t i = 0; i < 3; ++i) {
        kem_polyvec_dot3(t_hat[i], A[i], s);
        kem_poly_add(t_hat[i], t_hat[i], e[i]);
        kem_encode_12(kp.ek.data() + i * 384, t_hat[i]);
    }
    std::memcpy(kp.ek.data() + 1152, rho.data(), 32);

    // dk = dk_PKE (1152) || ek (1184) || H(ek) (32) || z (32) = 2400 B
    std::memcpy(kp.dk.data() + 1152, kp.ek.data(), kMlKem768EkBytes);
    const auto h_ek = sha3_256(kp.ek);
    std::memcpy(kp.dk.data() + 2336, h_ek.data(), 32);
    std::memcpy(kp.dk.data() + 2368, z.data(), 32);

    sec::secure_zero(s, sizeof(s));
    sec::secure_zero(e, sizeof(e));
    return kp;
}

std::optional<MlKem768EncapsResult> ml_kem_768_encaps_internal(
    std::span<const std::uint8_t, kMlKem768EkBytes> ek,
    std::span<const std::uint8_t, 32> m) noexcept {
    if (!ml_kem_768_validate_ek(ek)) return std::nullopt;

    const auto h_ek = sha3_256(ek);
    sec::SecretBytes<64> mh{};
    std::memcpy(mh.data(), m.data(), 32);
    std::memcpy(mh.data() + 32, h_ek.data(), 32);
    auto kr = sha3_512(mh.cspan());

    MlKem768EncapsResult res{};
    std::memcpy(res.ss.data(), kr.data(), 32);
    sec::SecretBytes<32> r_coins{};
    std::memcpy(r_coins.data(), kr.data() + 32, 32);
    sec::secure_zero(kr);

    kpke_encrypt(ek, m, r_coins.cspan(), res.ct);
    return res;
}

bool ml_kem_768_decaps_internal(
    std::span<const std::uint8_t, kMlKem768DkBytes> dk,
    std::span<const std::uint8_t, kMlKem768CtBytes> ct,
    std::span<std::uint8_t, kMlKem768SsBytes> out_ss) noexcept {
    const std::span<const std::uint8_t, kMlKem768EkBytes> ek(dk.data() + 1152, kMlKem768EkBytes);
    const std::span<const std::uint8_t, 32> h_stored(dk.data() + 2336, 32);
    const std::span<const std::uint8_t, 32> z(dk.data() + 2368, 32);

    // FIPS 203 §7.3 decapsulation key hash check
    const auto h_calc = sha3_256(ek);
    if (!sec::ct_equal(h_calc, h_stored)) {
        sec::secure_zero(out_ss);
        return false;
    }

    sec::SecretBytes<32> m_prime{};
    kpke_decrypt(dk.data(), ct, m_prime.span());

    sec::SecretBytes<64> mh{};
    std::memcpy(mh.data(), m_prime.data(), 32);
    std::memcpy(mh.data() + 32, h_stored.data(), 32);
    auto kr_prime = sha3_512(mh.cspan());

    sec::SecretBytes<32> k_prime{};
    sec::SecretBytes<32> r_prime{};
    std::memcpy(k_prime.data(), kr_prime.data(), 32);
    std::memcpy(r_prime.data(), kr_prime.data() + 32, 32);
    sec::secure_zero(kr_prime);

    // Implicit rejection key: K_bar = SHAKE256(z || ct, 32)
    KeccakSponge j_xof(136, 0x1Fu);
    j_xof.absorb(z);
    j_xof.absorb(ct);
    sec::SecretBytes<32> k_bar{};
    j_xof.squeeze(k_bar.span());

    // Re-encrypt and compare c == c' in strictly constant time
    std::array<std::uint8_t, kMlKem768CtBytes> ct_prime{};
    kpke_encrypt(ek, m_prime.cspan(), r_prime.cspan(), ct_prime);

    std::uint32_t diff = 0;
    for (std::size_t i = 0; i < kMlKem768CtBytes; ++i) {
        diff |= static_cast<std::uint32_t>(ct[i] ^ ct_prime[i]);
    }
    const std::uint32_t eq_mask = sec::ct_is_zero_u32(diff);

    std::memcpy(out_ss.data(), k_bar.data(), 32);
    sec::ct_cmov_bytes(out_ss.data(), k_prime.data(), 32, eq_mask);
    sec::secure_zero(ct_prime);
    return true;
}

MlKem768KeyPair ml_kem_768_keygen() {
    sec::SecretBytes<32> d{};
    sec::SecretBytes<32> z{};
    drbg::fill_random(d.span());
    drbg::fill_random(z.span());
    auto kp = ml_kem_768_keygen_internal(d.cspan(), z.cspan());

    // FIPS 140-3 Pair-Wise Consistency Test (PCT) on every newly generated keypair
    sec::SecretBytes<32> pct_m{};
    drbg::fill_random(pct_m.span());
    auto enc = ml_kem_768_encaps_internal(kp.ek, pct_m.cspan());
    sec::SecretBytes<32> dec_ss{};
    if (!enc || !ml_kem_768_decaps_internal(kp.dk.cspan(), enc->ct, dec_ss.span()) ||
        !sec::ct_equal(enc->ss.cspan(), dec_ss.cspan())) {
        kp.dk.wipe();
        throw std::runtime_error("FIPS 140-3 PCT failed for ML-KEM-768 key generation.");
    }
    return kp;
}

std::optional<MlKem768EncapsResult> ml_kem_768_encaps(std::span<const std::uint8_t, kMlKem768EkBytes> ek) {
    sec::SecretBytes<32> m{};
    drbg::fill_random(m.span());
    return ml_kem_768_encaps_internal(ek, m.cspan());
}

std::optional<sec::SecretBytes<kMlKem768SsBytes>> ml_kem_768_decaps(
    std::span<const std::uint8_t, kMlKem768DkBytes> dk,
    std::span<const std::uint8_t, kMlKem768CtBytes> ct) noexcept {
    sec::SecretBytes<kMlKem768SsBytes> ss{};
    if (!ml_kem_768_decaps_internal(dk, ct, ss.span())) {
        return std::nullopt;
    }
    return ss;
}

} // namespace fsus::pqc
