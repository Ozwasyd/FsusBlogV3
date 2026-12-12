module;

#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

module fsus.pqc;

import std;
import fsus.types;
import fsus.secure_mem;
import fsus.crypto;
import fsus.drbg;

namespace fsus::pqc {

namespace {

// =============================================================================
// Hardware-Accelerated 4-Way Karatsuba POLYVAL (RFC 8452 §3)
// P(x) = x^128 + x^127 + x^126 + x^121 + 1 -> Montgomery Q = 0xC200000000000000
// =============================================================================
#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))

inline uint8x16_t polyval_reduce_neon(poly128_t lo, poly128_t mid, poly128_t hi) noexcept {
    // 100% pure-NEON Montgomery reduction mod x^128 + x^127 + x^126 + x^121 + 1 (ZERO SIMD<->GPR bounces!)
    const uint64x2_t zero = vdupq_n_u64(0);
    const poly64x2_t kq = vreinterpretq_p64_u64(vdupq_n_u64(0xC200000000000000ULL));
    uint64x2_t vlo = vreinterpretq_u64_p128(lo);
    uint64x2_t vmid = vreinterpretq_u64_p128(mid);
    uint64x2_t vhi = vreinterpretq_u64_p128(hi);

    // low128 = [c1, c0], high128 = [c3, c2]
    uint64x2_t l128 = veorq_u64(vlo, vextq_u64(zero, vmid, 1));
    uint64x2_t h128 = veorq_u64(vhi, vextq_u64(vmid, zero, 1));

    // Step 1: reduce c0 (lane 0 of l128)
    uint64x2_t t1 = vreinterpretq_u64_p128(vmull_p64(
        vgetq_lane_p64(vreinterpretq_p64_u64(l128), 0),
        vgetq_lane_p64(kq, 0)));
    l128 = veorq_u64(vextq_u64(l128, l128, 1), t1); // [c0 ^ t1_hi, c1 ^ t1_lo]

    // Step 2: reduce (c1 ^ t1_lo) (lane 0 of l128)
    uint64x2_t t2 = vreinterpretq_u64_p128(vmull_p64(
        vgetq_lane_p64(vreinterpretq_p64_u64(l128), 0),
        vgetq_lane_p64(kq, 0)));
    uint64x2_t l2 = veorq_u64(vextq_u64(l128, l128, 1), t2);
    return vreinterpretq_u8_u64(veorq_u64(h128, l2));
}

inline uint8x16_t polyval_mul_neon(uint8x16_t a, uint8x16_t b) noexcept {
    const uint64x2_t ua = vreinterpretq_u64_u8(a);
    const uint64x2_t ub = vreinterpretq_u64_u8(b);
    const poly64x2_t pa = vreinterpretq_p64_u64(ua);
    const poly64x2_t pb = vreinterpretq_p64_u64(ub);
    const uint64x2_t ax = veorq_u64(ua, vextq_u64(ua, ua, 1));
    const uint64x2_t bx = veorq_u64(ub, vextq_u64(ub, ub, 1));
    poly128_t lo  = vmull_p64(vgetq_lane_p64(pa, 0), vgetq_lane_p64(pb, 0));
    poly128_t hi  = vmull_high_p64(pa, pb);
    poly128_t mid = vmull_p64(
        vgetq_lane_p64(vreinterpretq_p64_u64(ax), 0),
        vgetq_lane_p64(vreinterpretq_p64_u64(bx), 0)) ^ lo ^ hi;
    return polyval_reduce_neon(lo, mid, hi);
}

#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__PCLMUL__)

inline __m128i polyval_reduce_pclmul(__m128i lo, __m128i mid, __m128i hi) noexcept {
    const __m128i q = _mm_set_epi64x(static_cast<long long>(0xC200000000000000ULL), 0);
    // Combine [lo, mid, hi] -> low128 = [c1, c0], high128 = [c3, c2]
    __m128i l128 = _mm_xor_si128(lo, _mm_slli_si128(mid, 8));
    __m128i h128 = _mm_xor_si128(hi, _mm_srli_si128(mid, 8));
    // Step 1: c0 * Q
    __m128i t1 = _mm_clmulepi64_si128(l128, q, 0x10); // c0 * Q
    __m128i l_sw = _mm_shuffle_epi32(l128, 0x4E);      // [c0, c1]
    l128 = _mm_xor_si128(l_sw, t1);                    // [c0 ^ t1_hi, c1 ^ t1_lo]
    // Step 2: (c1 ^ t1_lo) * Q
    __m128i t2 = _mm_clmulepi64_si128(l128, q, 0x10);
    __m128i l_sw2 = _mm_shuffle_epi32(l128, 0x4E);
    return _mm_xor_si128(h128, _mm_xor_si128(l_sw2, t2));
}

inline __m128i polyval_mul_pclmul(__m128i a, __m128i b) noexcept {
    __m128i lo = _mm_clmulepi64_si128(a, b, 0x00);
    __m128i hi = _mm_clmulepi64_si128(a, b, 0x11);
    __m128i ax = _mm_xor_si128(a, _mm_srli_si128(a, 8));
    __m128i bx = _mm_xor_si128(b, _mm_srli_si128(b, 8));
    __m128i mid = _mm_xor_si128(_mm_clmulepi64_si128(ax, bx, 0x00), _mm_xor_si128(lo, hi));
    return polyval_reduce_pclmul(lo, mid, hi);
}

#else

void polyval_mul_scalar(std::uint8_t s[16], const std::uint8_t h[16]) noexcept {
    // RFC 8452 section 3. POLYVAL uses little-endian coefficients.
    using crypto::detail::clmul64_soft;
    using crypto::detail::Polynomial128;
    const auto a0 = read_u64_le(s), a1 = read_u64_le(s + 8);
    const auto b0 = read_u64_le(h), b1 = read_u64_le(h + 8);
    const auto a = clmul64_soft(a0, b0);
    const auto b = clmul64_soft(a1, b1);
    const auto mid = clmul64_soft(a0 ^ a1, b0 ^ b1) ^ a ^ b;
    const auto lo = a ^ (mid << 64);
    const auto hi = b ^ (mid >> 64);

    // Two Montgomery steps divide by x^128 in the field. The fixed
    // multiplier 0xc200000000000000 is x^63 + x^62 + x^57.
    const auto fold = [](std::uint64_t v) {
        const auto wide = static_cast<Polynomial128>(v);
        return (wide << 63) ^ (wide << 62) ^ (wide << 57);
    };
    const auto c0 = static_cast<std::uint64_t>(lo);
    const auto step = fold(c0);
    const auto c1 = static_cast<std::uint64_t>((lo >> 64) ^ step);
    const auto result = hi ^ c0 ^ (step >> 64) ^ fold(c1) ^ (static_cast<Polynomial128>(c1) << 64);
    write_u64_le(s, static_cast<std::uint64_t>(result));
    write_u64_le(s + 8, static_cast<std::uint64_t>(result >> 64));
}

#endif

// Lazy 8-way batched POLYVAL state (skips H^2..H^8 precompute on short messages < 128 B!)
struct PolyvalState {
    alignas(16) std::array<std::uint8_t, 16> s{};
    // The stitched implementation consumes one contiguous 128-byte span.
    alignas(16) std::array<std::uint8_t, 128> powers{};
    bool powers_ready = false;

    std::uint8_t* power(unsigned exponent) noexcept {
        return powers.data() + 16 * (exponent - 1);
    }

    void init(std::span<const std::uint8_t, 16> key) noexcept {
        s.fill(0);
        std::memcpy(power(1), key.data(), 16);
        powers_ready = false;
    }

    bool ensure_powers8() noexcept {
        if (powers_ready) return true;
#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))
        uint8x16_t h1 = vld1q_u8(power(1));
        uint8x16_t h2 = polyval_mul_neon(h1, h1);
        uint8x16_t h3 = polyval_mul_neon(h2, h1);
        uint8x16_t h4 = polyval_mul_neon(h2, h2);
        uint8x16_t h5 = polyval_mul_neon(h4, h1);
        uint8x16_t h6 = polyval_mul_neon(h4, h2);
        uint8x16_t h7 = polyval_mul_neon(h4, h3);
        uint8x16_t h8 = polyval_mul_neon(h4, h4);
        vst1q_u8(power(2), h2);
        vst1q_u8(power(3), h3);
        vst1q_u8(power(4), h4);
        vst1q_u8(power(5), h5);
        vst1q_u8(power(6), h6);
        vst1q_u8(power(7), h7);
        vst1q_u8(power(8), h8);
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__PCLMUL__)
        __m128i h1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(power(1)));
        __m128i h2 = polyval_mul_pclmul(h1, h1);
        __m128i h3 = polyval_mul_pclmul(h2, h1);
        __m128i h4 = polyval_mul_pclmul(h2, h2);
        __m128i h5 = polyval_mul_pclmul(h4, h1);
        __m128i h6 = polyval_mul_pclmul(h4, h2);
        __m128i h7 = polyval_mul_pclmul(h4, h3);
        __m128i h8 = polyval_mul_pclmul(h4, h4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(power(2)), h2);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(power(3)), h3);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(power(4)), h4);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(power(5)), h5);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(power(6)), h6);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(power(7)), h7);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(power(8)), h8);
#else
        // The serial reduction only consumes H. Skip the stitched
        // operation and the seven unused powers when it is unavailable.
        return false;
#endif
        powers_ready = true;
        return true;
    }

    void update_block(const std::uint8_t blk[16]) noexcept {
#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))
        uint8x16_t cur = veorq_u8(vld1q_u8(s.data()), vld1q_u8(blk));
        vst1q_u8(s.data(), polyval_mul_neon(cur, vld1q_u8(power(1))));
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__PCLMUL__)
        __m128i cur = _mm_xor_si128(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data())),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk)));
        _mm_storeu_si128(
            reinterpret_cast<__m128i*>(s.data()),
            polyval_mul_pclmul(cur, _mm_loadu_si128(reinterpret_cast<const __m128i*>(power(1)))));
#else
        for (int i = 0; i < 16; ++i) s[i] ^= blk[i];
        polyval_mul_scalar(s.data(), power(1));
#endif
    }

    void update_padded(std::span<const std::uint8_t> data) noexcept {
        std::size_t off = 0;
#if defined(__aarch64__) && (defined(__ARM_FEATURE_CRYPTO) || defined(__ARM_FEATURE_AES))
        if (data.size() >= 128) {
            ensure_powers8();
            uint8x16_t cur = vld1q_u8(s.data());
            poly64x2_t ph[8];
            poly64_t hx[8];
            for (int k = 0; k < 8; ++k) {
                const uint64x2_t hv = vld1q_u64(reinterpret_cast<const std::uint64_t*>(power(8 - k)));
                ph[k] = vreinterpretq_p64_u64(hv);
                hx[k] = vgetq_lane_p64(vreinterpretq_p64_u64(veorq_u64(hv, vextq_u64(hv, hv, 1))), 0);
            }
            while (off + 128 <= data.size()) {
                // Break loop-carried dependency on `cur`: accumulate blocks 7..1 first, fold (cur ^ blk0) * H^8 last!
                const uint64x2_t u7 = vreinterpretq_u64_u8(vld1q_u8(data.data() + off + 112));
                const poly64x2_t p7 = vreinterpretq_p64_u64(u7);
                const uint64x2_t x7 = veorq_u64(u7, vextq_u64(u7, u7, 1));
                poly128_t lo  = vmull_p64(vgetq_lane_p64(p7, 0), vgetq_lane_p64(ph[7], 0));
                poly128_t hi  = vmull_high_p64(p7, ph[7]);
                poly128_t mid = vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(x7), 0), hx[7]);
                for (int k = 6; k >= 1; --k) {
                    const uint64x2_t uk = vreinterpretq_u64_u8(vld1q_u8(data.data() + off + k * 16));
                    const poly64x2_t pk = vreinterpretq_p64_u64(uk);
                    const uint64x2_t xk = veorq_u64(uk, vextq_u64(uk, uk, 1));
                    lo  ^= vmull_p64(vgetq_lane_p64(pk, 0), vgetq_lane_p64(ph[k], 0));
                    hi  ^= vmull_high_p64(pk, ph[k]);
                    mid ^= vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(xk), 0), hx[k]);
                }
                const uint64x2_t u0 = vreinterpretq_u64_u8(veorq_u8(cur, vld1q_u8(data.data() + off + 0)));
                const poly64x2_t p0 = vreinterpretq_p64_u64(u0);
                const uint64x2_t x0 = veorq_u64(u0, vextq_u64(u0, u0, 1));
                lo  ^= vmull_p64(vgetq_lane_p64(p0, 0), vgetq_lane_p64(ph[0], 0));
                hi  ^= vmull_high_p64(p0, ph[0]);
                mid ^= vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(x0), 0), hx[0]);
                cur = polyval_reduce_neon(lo, mid ^ lo ^ hi, hi);
                off += 128;
            }
            if (off + 64 <= data.size()) {
                const uint64x2_t u0 = vreinterpretq_u64_u8(veorq_u8(cur, vld1q_u8(data.data() + off + 0)));
                const poly64x2_t p0 = vreinterpretq_p64_u64(u0);
                const uint64x2_t x0 = veorq_u64(u0, vextq_u64(u0, u0, 1));
                poly128_t lo  = vmull_p64(vgetq_lane_p64(p0, 0), vgetq_lane_p64(ph[4], 0));
                poly128_t hi  = vmull_high_p64(p0, ph[4]);
                poly128_t mid = vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(x0), 0), hx[4]);
                for (int k = 1; k < 4; ++k) {
                    const uint64x2_t uk = vreinterpretq_u64_u8(vld1q_u8(data.data() + off + k * 16));
                    const poly64x2_t pk = vreinterpretq_p64_u64(uk);
                    const uint64x2_t xk = veorq_u64(uk, vextq_u64(uk, uk, 1));
                    lo  ^= vmull_p64(vgetq_lane_p64(pk, 0), vgetq_lane_p64(ph[4 + k], 0));
                    hi  ^= vmull_high_p64(pk, ph[4 + k]);
                    mid ^= vmull_p64(vgetq_lane_p64(vreinterpretq_p64_u64(xk), 0), hx[4 + k]);
                }
                cur = polyval_reduce_neon(lo, mid ^ lo ^ hi, hi);
                off += 64;
            }
            vst1q_u8(s.data(), cur);
        }
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__PCLMUL__)
        if (data.size() >= 128) {
            ensure_powers8();
            __m128i cur = _mm_loadu_si128(reinterpret_cast<const __m128i*>(s.data()));
            __m128i hv[8], hxv[8];
            for (int k = 0; k < 8; ++k) {
                hv[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(power(8 - k)));
                hxv[k] = _mm_xor_si128(hv[k], _mm_srli_si128(hv[k], 8));
            }
            while (off + 128 <= data.size()) {
                // Break loop-carried dependency on `cur`: accumulate blocks 7..1 first, fold (cur ^ blk0) * H^8 last!
                const __m128i x7 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data.data() + off + 112));
                __m128i lo  = _mm_clmulepi64_si128(x7, hv[7], 0x00);
                __m128i hi  = _mm_clmulepi64_si128(x7, hv[7], 0x11);
                __m128i mid = _mm_clmulepi64_si128(_mm_xor_si128(x7, _mm_srli_si128(x7, 8)), hxv[7], 0x00);
                for (int k = 6; k >= 1; --k) {
                    const __m128i xk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data.data() + off + k * 16));
                    lo  = _mm_xor_si128(lo,  _mm_clmulepi64_si128(xk, hv[k], 0x00));
                    hi  = _mm_xor_si128(hi,  _mm_clmulepi64_si128(xk, hv[k], 0x11));
                    mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(_mm_xor_si128(xk, _mm_srli_si128(xk, 8)), hxv[k], 0x00));
                }
                const __m128i x0 = _mm_xor_si128(cur, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data.data() + off)));
                lo  = _mm_xor_si128(lo,  _mm_clmulepi64_si128(x0, hv[0], 0x00));
                hi  = _mm_xor_si128(hi,  _mm_clmulepi64_si128(x0, hv[0], 0x11));
                mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(_mm_xor_si128(x0, _mm_srli_si128(x0, 8)), hxv[0], 0x00));
                mid = _mm_xor_si128(mid, _mm_xor_si128(lo, hi));
                cur = polyval_reduce_pclmul(lo, mid, hi);
                off += 128;
            }
            if (off + 64 <= data.size()) {
                __m128i x0 = _mm_xor_si128(cur, _mm_loadu_si128(reinterpret_cast<const __m128i*>(data.data() + off)));
                __m128i lo  = _mm_clmulepi64_si128(x0, hv[4], 0x00);
                __m128i hi  = _mm_clmulepi64_si128(x0, hv[4], 0x11);
                __m128i mid = _mm_clmulepi64_si128(_mm_xor_si128(x0, _mm_srli_si128(x0, 8)), hxv[4], 0x00);
                for (int k = 1; k < 4; ++k) {
                    __m128i xk = _mm_loadu_si128(reinterpret_cast<const __m128i*>(data.data() + off + k * 16));
                    lo  = _mm_xor_si128(lo,  _mm_clmulepi64_si128(xk, hv[4 + k], 0x00));
                    hi  = _mm_xor_si128(hi,  _mm_clmulepi64_si128(xk, hv[4 + k], 0x11));
                    mid = _mm_xor_si128(mid, _mm_clmulepi64_si128(_mm_xor_si128(xk, _mm_srli_si128(xk, 8)), hxv[4 + k], 0x00));
                }
                mid = _mm_xor_si128(mid, _mm_xor_si128(lo, hi));
                cur = polyval_reduce_pclmul(lo, mid, hi);
                off += 64;
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(s.data()), cur);
        }
#endif
        while (off + 16 <= data.size()) {
            update_block(data.data() + off);
            off += 16;
        }
        if (off < data.size()) {
            std::array<std::uint8_t, 16> tail{};
            std::memcpy(tail.data(), data.data() + off, data.size() - off);
            update_block(tail.data());
            sec::secure_zero(tail);
        }
    }

    void wipe() noexcept {
        sec::secure_zero(s);
        sec::secure_zero(powers);
        powers_ready = false;
    }
};

// Pipelined 6-way RFC 8452 §4 subkey derivation (single 6-block hardware AES burst!)
void derive_siv_subkeys(
    const crypto::AesGcmContext& kgen,
    std::span<const std::uint8_t, 12> nonce,
    sec::SecretBytes<16>& out_auth_key,
    sec::SecretBytes<32>& out_enc_key) noexcept {
    alignas(16) std::array<std::uint8_t, 6 * 16> blks{};
    for (std::uint32_t c = 0; c < 6; ++c) {
        write_u32_le(blks.data() + c * 16, c);
        std::memcpy(blks.data() + c * 16 + 4, nonce.data(), 12);
    }
    kgen.encrypt_blocks_ecb(blks.data(), blks.data(), 6);
    std::memcpy(out_auth_key.data() + 0, blks.data() + 0 * 16, 8);
    std::memcpy(out_auth_key.data() + 8, blks.data() + 1 * 16, 8);
    std::memcpy(out_enc_key.data() + 0,  blks.data() + 2 * 16, 8);
    std::memcpy(out_enc_key.data() + 8,  blks.data() + 3 * 16, 8);
    std::memcpy(out_enc_key.data() + 16, blks.data() + 4 * 16, 8);
    std::memcpy(out_enc_key.data() + 24, blks.data() + 5 * 16, 8);
    sec::secure_zero(blks);
}

} // namespace

void Aes256GcmSivContext::init(std::span<const std::uint8_t, 32> key) noexcept {
    kgen_aes_.init_aes256_ecb_only(key);
    initialized_ = true;
}

void Aes256GcmSivContext::wipe() noexcept {
    sec::secure_zero(&kgen_aes_, sizeof(kgen_aes_));
    initialized_ = false;
}

void Aes256GcmSivContext::seal(
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t> plaintext,
    std::uint8_t* dst_ciphertext,
    std::array<std::uint8_t, 16>& out_tag) const noexcept {
    sec::SecretBytes<16> auth_key{};
    sec::SecretBytes<32> enc_key{};
    derive_siv_subkeys(kgen_aes_, nonce, auth_key, enc_key);

    PolyvalState pv{};
    pv.init(auth_key.cspan());
    pv.update_padded(aad);
    pv.update_padded(plaintext);
    std::array<std::uint8_t, 16> len_blk{};
    write_u64_le(len_blk.data() + 0, static_cast<std::uint64_t>(aad.size()) * 8ULL);
    write_u64_le(len_blk.data() + 8, static_cast<std::uint64_t>(plaintext.size()) * 8ULL);
    pv.update_block(len_blk.data());

    std::array<std::uint8_t, 16> s = pv.s;
    for (std::size_t i = 0; i < 12; ++i) s[i] ^= nonce[i];
    s[15] &= 0x7Fu;

    crypto::AesGcmContext enc_aes;
    enc_aes.init_aes256_ecb_only(enc_key.cspan());
    out_tag = enc_aes.encrypt_block(s);

    std::array<std::uint8_t, 16> init_ctr = out_tag;
    init_ctr[15] |= 0x80u;
    if (!plaintext.empty()) {
        enc_aes.xor_ctr_le32(init_ctr, plaintext.data(), dst_ciphertext, plaintext.size());
    }

    pv.wipe();
    enc_aes.wipe_ecb_only();
    sec::secure_zero(s);
    sec::secure_zero(init_ctr);
}

bool Aes256GcmSivContext::open(
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t> ciphertext,
    std::span<const std::uint8_t, 16> tag,
    std::uint8_t* dst_plaintext) const noexcept {
    sec::SecretBytes<16> auth_key{};
    sec::SecretBytes<32> enc_key{};
    derive_siv_subkeys(kgen_aes_, nonce, auth_key, enc_key);

    crypto::AesGcmContext enc_aes;
    enc_aes.init_aes256_ecb_only(enc_key.cspan());
    std::array<std::uint8_t, 16> init_ctr{};
    std::memcpy(init_ctr.data(), tag.data(), 16);
    init_ctr[15] |= 0x80u;

    PolyvalState pv{};
    pv.init(auth_key.cspan());
    pv.update_padded(aad);
    if (!ciphertext.empty()) {
        bool stitched_done = false;
        if (ciphertext.size() >= 128 && pv.ensure_powers8()) {
            stitched_done = enc_aes.xor_ctr_le32_polyval(
                init_ctr,
                ciphertext.data(),
                dst_plaintext,
                ciphertext.size(),
                pv.powers,
                pv.s);
        }
        if (!stitched_done) {
            enc_aes.xor_ctr_le32(init_ctr, ciphertext.data(), dst_plaintext, ciphertext.size());
            pv.update_padded(std::span<const std::uint8_t>(dst_plaintext, ciphertext.size()));
        }
    }
    std::array<std::uint8_t, 16> len_blk{};
    write_u64_le(len_blk.data() + 0, static_cast<std::uint64_t>(aad.size()) * 8ULL);
    write_u64_le(len_blk.data() + 8, static_cast<std::uint64_t>(ciphertext.size()) * 8ULL);
    pv.update_block(len_blk.data());

    std::array<std::uint8_t, 16> s = pv.s;
    for (std::size_t i = 0; i < 12; ++i) s[i] ^= nonce[i];
    s[15] &= 0x7Fu;
    auto expected_tag = enc_aes.encrypt_block(s);

    const bool ok = sec::ct_equal(expected_tag, tag);
    if (!ok && !ciphertext.empty()) {
        sec::secure_zero(dst_plaintext, ciphertext.size());
    }

    pv.wipe();
    enc_aes.wipe_ecb_only();
    sec::secure_zero(s);
    sec::secure_zero(init_ctr);
    sec::secure_zero(expected_tag);
    return ok;
}

// =============================================================================
// Versioned Layered EnvelopeV3 (KEK -> HKDF-SHA384(salt) -> DEK + AES-256-GCM-SIV)
// =============================================================================
namespace {

constexpr std::uint8_t kEnvMagic0 = 'F';
constexpr std::uint8_t kEnvMagic1 = '3';
constexpr std::uint8_t kEnvVersion = 3;
constexpr std::uint8_t kEnvAlgAes256GcmSiv = 1;

void derive_envelope_v3_dek(
    std::span<const std::uint8_t, 32> kek,
    std::span<const std::uint8_t, 32> salt,
    std::span<const std::uint8_t> header_and_aad,
    sec::SecretBytes<32>& out_dek) noexcept {
    auto prk = crypto::hkdf_extract_sha384(salt, kek);
    crypto::hkdf_expand_sha384(prk, header_and_aad, out_dek.span());
    sec::secure_zero(prk);
}

struct EnvV3AadBuf {
    std::array<std::uint8_t, 256> stack{};
    std::vector<std::uint8_t> heap;
    std::size_t len = 0;

    void build(std::span<const std::uint8_t> header_bytes, std::span<const std::uint8_t> user_aad) {
        static constexpr std::string_view kDomain = "fsus:envelope:v3:";
        len = kDomain.size() + header_bytes.size() + user_aad.size();
        std::uint8_t* dst = stack.data();
        if (len > stack.size()) {
            heap.resize(len);
            dst = heap.data();
        }
        std::memcpy(dst, kDomain.data(), kDomain.size());
        std::memcpy(dst + kDomain.size(), header_bytes.data(), header_bytes.size());
        if (!user_aad.empty()) {
            std::memcpy(dst + kDomain.size() + header_bytes.size(), user_aad.data(), user_aad.size());
        }
    }

    [[nodiscard]] std::span<const std::uint8_t> span() const noexcept {
        return {heap.empty() ? stack.data() : heap.data(), len};
    }
};

} // namespace

std::vector<std::uint8_t> envelope_v3_seal(
    std::string_view kek_id,
    std::span<const std::uint8_t, 32> kek,
    std::span<const std::uint8_t> plaintext,
    std::span<const std::uint8_t> aad) {
    if (kek_id.empty() || kek_id.size() > 64) {
        throw std::invalid_argument("EnvelopeV3 kek_id must be 1..64 bytes.");
    }
    const std::size_t hdr_len = 5 + kek_id.size() + 32 + 12;
    std::vector<std::uint8_t> out(hdr_len + plaintext.size() + 16);
    out[0] = kEnvMagic0;
    out[1] = kEnvMagic1;
    out[2] = kEnvVersion;
    out[3] = kEnvAlgAes256GcmSiv;
    out[4] = static_cast<std::uint8_t>(kek_id.size());
    std::memcpy(out.data() + 5, kek_id.data(), kek_id.size());

    std::span<std::uint8_t, 32> salt(out.data() + 5 + kek_id.size(), 32);
    std::span<std::uint8_t, 12> nonce(out.data() + 5 + kek_id.size() + 32, 12);
    drbg::fill_random(salt);
    drbg::fill_random(nonce);

    EnvV3AadBuf full_aad;
    full_aad.build(std::span<const std::uint8_t>(out.data(), hdr_len), aad);
    sec::SecretBytes<32> dek{};
    derive_envelope_v3_dek(kek, salt, full_aad.span(), dek);

    Aes256GcmSivContext ctx;
    ctx.init(dek.cspan());
    std::array<std::uint8_t, 16> tag{};
    ctx.seal(nonce, full_aad.span(), plaintext, out.data() + hdr_len, tag);
    std::memcpy(out.data() + hdr_len + plaintext.size(), tag.data(), 16);
    return out;
}

std::optional<std::string> envelope_v3_peek_kek_id(std::span<const std::uint8_t> envelope) {
    if (envelope.size() < 5 + 1 + 32 + 12 + 16) return std::nullopt;
    if (envelope[0] != kEnvMagic0 || envelope[1] != kEnvMagic1 ||
        envelope[2] != kEnvVersion || envelope[3] != kEnvAlgAes256GcmSiv) {
        return std::nullopt;
    }
    const std::size_t kid_len = envelope[4];
    if (kid_len == 0 || kid_len > 64 || envelope.size() < 5 + kid_len + 32 + 12 + 16) {
        return std::nullopt;
    }
    return std::string(reinterpret_cast<const char*>(envelope.data() + 5), kid_len);
}

std::optional<std::vector<std::uint8_t>> envelope_v3_open(
    const std::function<std::optional<std::array<std::uint8_t, 32>>(std::string_view)>& kek_lookup,
    std::span<const std::uint8_t> envelope,
    std::span<const std::uint8_t> aad) {
    auto kid = envelope_v3_peek_kek_id(envelope);
    if (!kid) return std::nullopt;
    auto kek_opt = kek_lookup(*kid);
    if (!kek_opt) return std::nullopt;

    const std::size_t hdr_len = 5 + kid->size() + 32 + 12;
    const std::size_t ct_len = envelope.size() - hdr_len - 16;
    std::span<const std::uint8_t, 32> salt(envelope.data() + 5 + kid->size(), 32);
    std::span<const std::uint8_t, 12> nonce(envelope.data() + 5 + kid->size() + 32, 12);
    std::span<const std::uint8_t> ct(envelope.data() + hdr_len, ct_len);
    std::span<const std::uint8_t, 16> tag(envelope.data() + hdr_len + ct_len, 16);

    EnvV3AadBuf full_aad;
    full_aad.build(envelope.first(hdr_len), aad);
    sec::SecretBytes<32> dek{};
    derive_envelope_v3_dek(*kek_opt, salt, full_aad.span(), dek);
    sec::secure_zero(*kek_opt);

    Aes256GcmSivContext ctx;
    ctx.init(dek.cspan());
    std::vector<std::uint8_t> pt(ct_len);
    if (!ctx.open(nonce, full_aad.span(), ct, tag, pt.data())) {
        sec::secure_zero(pt);
        return std::nullopt;
    }
    return pt;
}

std::optional<std::vector<std::uint8_t>> envelope_v3_open_single(
    std::string_view expected_kek_id,
    std::span<const std::uint8_t, 32> kek,
    std::span<const std::uint8_t> envelope,
    std::span<const std::uint8_t> aad) {
    return envelope_v3_open(
        [&](std::string_view id) -> std::optional<std::array<std::uint8_t, 32>> {
            if (id != expected_kek_id) return std::nullopt;
            std::array<std::uint8_t, 32> k{};
            std::memcpy(k.data(), kek.data(), 32);
            return k;
        },
        envelope, aad);
}

} // namespace fsus::pqc
