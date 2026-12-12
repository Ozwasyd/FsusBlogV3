import std;
import fsus.types;
import fsus.sys;
import fsus.secure_mem;
import fsus.crypto;
import fsus.drbg;
import fsus.pqc;
import fsus.pkcs11;
import fsus.keystore;
import fsus.tls;
import fsus.quic.crypto;
import fsus.test;

using namespace fsus;
using fsus::test::check;
using fsus::test::require;

namespace {

// Independent AESGCM reference (Python cryptography). Each digest covers the
// ordered concatenation of every ciphertext and its full 16-byte tag.
void test_aes_gcm_boundaries() {
    using Byte = std::uint8_t;
    std::array<Byte, 32> key{};
    std::array<Byte, 48> aad{};
    std::iota(key.begin(), key.end(), Byte{0});
    std::iota(aad.begin(), aad.end(), Byte{0});
    for (const bool aes256 : {false, true}) {
        crypto::AesGcmContext ctx;
        if (aes256) ctx.init_aes256(key);
        else ctx.init_aes128(std::span(key).first<16>());
        std::vector<Byte> transcript;
        for (std::size_t n : {1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511,
                              512, 513, 767, 768, 769, 1023, 1024, 1025, 1199, 1200, 1232, 1452, 1536,
                              2047, 2048, 2049, 4095, 4096, 4097, 16383, 16384, 16385, 65535, 65536, 65537}) {
            std::array<Byte, 12> nonce{};
            for (unsigned i = 0; i < 4; ++i) nonce[11 - i] = static_cast<Byte>(n >> (8 * i));
            const auto auth = std::span(aad).first(n % 49);
            std::vector<Byte> src(n + 5), encrypted(n + 11, 0xa5), out(n, 0xff);
            auto pt = std::span(src).subspan(3, n);
            auto ct = std::span(encrypted).subspan(7, n);
            for (std::size_t i = 0; i < n; ++i) pt[i] = static_cast<Byte>(i * 13 + i / 23 * 7 + n);
            std::array<Byte, 16> tag{};
            ctx.seal(nonce, auth, pt, ct.data(), tag);
            transcript.insert(transcript.end(), ct.begin(), ct.end());
            transcript.insert(transcript.end(), tag.begin(), tag.end());
            check(encrypted[6] == 0xa5 && encrypted[7 + n] == 0xa5, "Unaligned GCM output bounds");
            check(ctx.open(nonce, auth, ct, tag, out.data()) && std::ranges::equal(pt, out), "GCM disjoint open");
            const auto saved = encrypted;
            tag[0] ^= 1;
            check(!ctx.open(nonce, auth, ct, tag, out.data()) &&
                  std::ranges::all_of(out, [](Byte v) { return v == 0; }), "GCM failure wipes disjoint output");
            check(!ctx.open(nonce, auth, ct, tag, ct.data()) && encrypted == saved, "In-place GCM authenticates first");
            tag[0] ^= 1;
            check(ctx.open(nonce, auth, ct, tag, ct.data()) && std::ranges::equal(pt, ct), "GCM in-place open");
            std::array<Byte, 16> again{};
            ctx.seal(nonce, auth, ct, ct.data(), again);
            check(again == tag && encrypted == saved, "In-place GCM seal preserves all boundaries");
        }
        check(to_lower_hex(crypto::Sha256::hash(transcript)) == (aes256
            ? "53c5051766993997fcbc978432657b8f2d9d8cc5dd1499e3a369df84602c82ec"
            : "9fad1cc810850b5eada1b416e5d22c0643f78711eb1b9b6c81b8d6db32c78496"), "GCM ciphertext and authentication tags match the independent reference");
    }
}

// Welch's t-test (dudect methodology with randomized interleaving & 95th-pct outlier crop)
[[nodiscard]] double dudect_welch_t(
    const std::vector<double>& a_raw,
    const std::vector<double>& b_raw) noexcept {
    std::vector<double> pooled;
    pooled.reserve(a_raw.size() + b_raw.size());
    pooled.insert(pooled.end(), a_raw.begin(), a_raw.end());
    pooled.insert(pooled.end(), b_raw.begin(), b_raw.end());
    std::ranges::sort(pooled);
    const double cap = pooled[static_cast<std::size_t>(static_cast<double>(pooled.size()) * 0.90)];

    auto stats = [&](const std::vector<double>& xs) {
        double n = 0.0, mean = 0.0, m2 = 0.0;
        for (double x : xs) {
            if (x > cap) continue;
            n += 1.0;
            const double delta = x - mean;
            mean += delta / n;
            m2 += delta * (x - mean);
        }
        const double var = (n > 1.0) ? (m2 / (n - 1.0)) : 0.0;
        return std::tuple{n, mean, var};
    };

    const auto [n0, mean0, var0] = stats(a_raw);
    const auto [n1, mean1, var1] = stats(b_raw);
    const double denom = std::sqrt((var0 / std::max(n0, 1.0)) + (var1 / std::max(n1, 1.0)));
    if (denom <= 1e-12) return 0.0;
    return (mean0 - mean1) / denom;
}

void test_pqc_post_and_acvp_kats() {
    // Runs ALL 7 independent NIST ACVP / OpenSSL 3.6.2 reference KAT families
    // including full SLH-DSA-SHAKE-192s deterministic sign + verify!
    const auto rep = pqc::run_power_on_self_tests(true);
    require(rep.ok, "FIPS 140-3 full POST (incl. SLH-DSA-192s sign) passed");
    check(rep.sha384_ok, "POST SHA-384 KAT");
    check(rep.fips202_ok, "POST FIPS 202 SHA3/SHAKE KAT");
    check(rep.aes256_gcm_siv_ok, "POST RFC 8452 AES-256-GCM-SIV KAT");
    check(rep.ctr_drbg_ok, "POST SP 800-90A CTR_DRBG-AES256-df KAT");
    check(rep.ml_kem_768_ok, "POST FIPS 203 ML-KEM-768 KAT");
    check(rep.ml_dsa_65_ok, "POST FIPS 204 ML-DSA-65 KAT");
    check(rep.slh_dsa_192s_ok, "POST FIPS 205 SLH-DSA-SHAKE-192s KAT");
    check(pqc::is_post_passed(), "is_post_passed() reflects success");

    // Fast startup POST (server/cli default) timing check
    const auto fast_rep = pqc::run_power_on_self_tests(false);
    require(fast_rep.ok, "Fast startup POST passed");
    std::cout << std::format("  [INFO] FIPS 140-3 POST elapsed: fast={:.2f} ms, full(with SLH-DSA sign)={:.2f} ms\n",
                             fast_rep.elapsed_ms, rep.elapsed_ms);

    // 4-way batched SHAKE128 & SHAKE256 parity against scalar KeccakSponge
    for (std::size_t rate : {std::size_t{168}, std::size_t{136}}) {
        std::array<std::vector<std::uint8_t>, 4> inputs;
        for (std::size_t i = 0; i < 4; ++i) {
            inputs[i].resize(34 + i * 5);
            for (std::size_t j = 0; j < inputs[i].size(); ++j) {
                inputs[i][j] = static_cast<std::uint8_t>((i * 41 + j * 13 + 7) & 0xFFu);
            }
        }
        pqc::Shake4x s4(rate);
        s4.absorb_once(inputs[0], inputs[1], inputs[2], inputs[3]);
        std::array<std::array<std::uint8_t, 512>, 4> out4{};
        s4.squeeze_bytes(out4[0], out4[1], out4[2], out4[3]);

        for (std::size_t i = 0; i < 4; ++i) {
            std::array<std::uint8_t, 512> ref{};
            if (rate == 168) pqc::shake128(inputs[i], ref);
            else pqc::shake256(inputs[i], ref);
            check(sec::ct_equal(out4[i], ref), "Shake4x matches single-lane SHAKE output");
        }
    }

    // SHA-384 hardware assembly multi-block streaming parity + HKDF-SHA384 + 384-bit PoW + SignedCursor384 + TOTP-SHA512
    std::vector<std::uint8_t> big(16384 + 137);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<std::uint8_t>((i * 131 + 29) & 0xFFu);
    crypto::Sha384 st384;
    st384.update(std::span<const std::uint8_t>(big.data(), 11));
    st384.update(std::span<const std::uint8_t>(big.data() + 11, 256));
    st384.update(std::span<const std::uint8_t>(big.data() + 267, 8192));
    st384.update(std::span<const std::uint8_t>(big.data() + 8459, big.size() - 8459));
    check(st384.finalize() == crypto::Sha384::hash(big), "SHA-384 assembly streaming parity");

    const auto hk = crypto::hkdf_sha384(as_bytes("ikm-pqc"), as_bytes("salt-384"), as_bytes("info-v3"), 96);
    check(hk.size() == 96, "HKDF-SHA384 derives 96 bytes");
    check(hk != crypto::hkdf_sha384(as_bytes("ikm-pqc"), as_bytes("salt-384"), as_bytes("info-v4"), 96),
          "HKDF-SHA384 domain separation");

    std::array<std::uint8_t, 48> pow_h{};
    pow_h[0] = 0x00;
    pow_h[1] = 0x0Fu;
    check(crypto::verify_leading_zero_bits_384(pow_h, 12), "384-bit PoW accepts 12 leading zero bits");
    check(!crypto::verify_leading_zero_bits_384(pow_h, 13), "384-bit PoW rejects 13 leading zero bits");

    std::array<std::uint8_t, 48> ckey{};
    drbg::fill_random(ckey);
    using Cur384 = crypto::SignedCursor384<24, std::int64_t, std::int64_t>;
    const std::string tok = Cur384::encode_scoped(ckey, "feed", 123456789LL, 42LL);
    const auto dec = Cur384::decode_scoped(ckey, tok, "feed");
    check(dec && std::get<0>(*dec) == 123456789LL && std::get<1>(*dec) == 42LL, "SignedCursor384 roundtrip");
    check(!Cur384::decode_scoped(ckey, tok, "wrong").has_value(), "SignedCursor384 rejects wrong scope");
    std::string bad_tok = tok;
    bad_tok.back() = (bad_tok.back() == 'a') ? 'b' : 'a';
    check(!Cur384::decode_scoped(ckey, bad_tok, "feed").has_value(), "SignedCursor384 rejects tampered tag");

    // RFC 6238 Appendix B TOTP-SHA512 test vector (64-byte ASCII "1234567890" repeated, t=59 -> 90693936)
    const std::string rfc_secret = "1234567890123456789012345678901234567890123456789012345678901234";
    check(crypto::totp_compute_sha512(as_bytes(rfc_secret), 59, 8, 30) == 90693936u, "RFC 6238 TOTP-SHA512 8-digit vector");
    check(crypto::totp_verify_sha512(as_bytes(rfc_secret), "693936", 59, 1), "TOTP-SHA512 verify accepts valid 6-digit code");
    check(!crypto::totp_verify_sha512(as_bytes(rfc_secret), "000000", 59, 1), "TOTP-SHA512 verify rejects wrong code");

    std::cout << "  [PASS] FIPS 140-3 POST, ACVP KATs, Shake4x, SHA-384 ASM, SignedCursor384, TOTP-SHA512\n";
}

void test_pqc_mlkem768_and_mldsa65_lifecycle() {
    // ML-KEM-768 randomized keygen + PCT + encaps + decaps + implicit rejection
    const auto kem_kp = pqc::ml_kem_768_keygen();
    require(pqc::ml_kem_768_validate_ek(kem_kp.ek), "Generated ML-KEM-768 EK passes modulus check");

    auto bad_ek = kem_kp.ek;
    bad_ek[0] = 0xFFu;
    bad_ek[1] = 0x0Fu; // 12-bit value 4095 >= 3329
    check(!pqc::ml_kem_768_validate_ek(bad_ek), "ML-KEM-768 rejects non-canonical EK coeff >= 3329");
    check(!pqc::ml_kem_768_encaps(bad_ek).has_value(), "ML-KEM-768 encaps fails closed on invalid EK");

    const auto enc = pqc::ml_kem_768_encaps(kem_kp.ek);
    require(enc.has_value(), "ML-KEM-768 encaps succeeds");
    const auto dec_ss = pqc::ml_kem_768_decaps(kem_kp.dk.cspan(), enc->ct);
    require(dec_ss.has_value(), "ML-KEM-768 decaps succeeds");
    check(*dec_ss == enc->ss, "ML-KEM-768 decaps recovers exact shared secret");

    // Implicit rejection: tampering ciphertext returns J(z || ct) instead of failing with oracle
    auto bad_ct = enc->ct;
    bad_ct[42] ^= 0x80u;
    const auto rej_ss = pqc::ml_kem_768_decaps(kem_kp.dk.cspan(), bad_ct);
    require(rej_ss.has_value(), "ML-KEM-768 implicit rejection returns pseudo-random secret");
    check(!(*rej_ss == enc->ss), "ML-KEM-768 implicit rejection secret differs from real ss");
    std::vector<std::uint8_t> z_ct(32 + pqc::kMlKem768CtBytes);
    std::memcpy(z_ct.data(), kem_kp.dk.data() + pqc::kMlKem768DkBytes - 32, 32);
    std::memcpy(z_ct.data() + 32, bad_ct.data(), pqc::kMlKem768CtBytes);
    std::array<std::uint8_t, 32> expected_rej{};
    pqc::shake256(z_ct, expected_rej);
    check(sec::ct_equal(rej_ss->cspan(), expected_rej), "ML-KEM-768 implicit rejection equals SHAKE256(z || ct)");

    // ML-DSA-65 randomized keygen + PCT + pre-expanded contexts + RFC 9881 SPKI/PKCS#8 DER
    const auto dsa_kp = pqc::ml_dsa_65_keygen();
    pqc::MlDsa65SigningContext sctx;
    require(sctx.init_from_sk(dsa_kp.sk.cspan()), "MlDsa65SigningContext init_from_sk");
    pqc::MlDsa65SigningContext sctx_seed;
    require(sctx_seed.init_from_seed(dsa_kp.seed.cspan()), "MlDsa65SigningContext init_from_seed");
    check(sec::ct_equal(sctx.public_key(), dsa_kp.pk), "SigningContext public key matches keypair");
    check(sec::ct_equal(sctx_seed.public_key(), dsa_kp.pk), "Seed SigningContext public key matches keypair");

    pqc::MlDsa65VerifyContext vctx;
    require(vctx.init_from_pk(dsa_kp.pk), "MlDsa65VerifyContext init_from_pk");

    const auto msg = as_bytes("FsusBlogV3 HFT PQ Receipt Payload");
    const auto ctx = as_bytes("fsus-receipt-v3");
    std::array<std::uint8_t, pqc::kMlDsa65SigBytes> sig1{}, sig2{};
    require(sctx.sign_hedged(msg, sig1, ctx, true), "ML-DSA-65 hedged sign with verify_after_sign");
    require(sctx_seed.sign_hedged(msg, sig2, ctx, false), "ML-DSA-65 second hedged sign");
    check(!sec::ct_equal(sig1, sig2), "ML-DSA-65 hedged signatures are randomized across calls");
    check(vctx.verify(msg, sig1, ctx), "Pre-expanded VerifyContext verifies sig1");
    check(pqc::ml_dsa_65_verify(dsa_kp.pk, msg, sig2, ctx), "Stateless verify verifies sig2");
    check(!vctx.verify(msg, sig1, as_bytes("wrong-ctx")), "ML-DSA-65 rejects wrong context");
    check(!vctx.verify(as_bytes("tampered"), sig1, ctx), "ML-DSA-65 rejects tampered message");
    auto bad_sig = sig1;
    bad_sig[100] ^= 0x01u;
    check(!vctx.verify(msg, bad_sig, ctx), "ML-DSA-65 rejects tampered signature");

    // RFC 9881 SPKI & PKCS#8 roundtrip
    const auto spki = pqc::ml_dsa_65_encode_spki(dsa_kp.pk);
    const auto parsed_pk = pqc::ml_dsa_65_parse_spki(spki);
    require(parsed_pk.has_value(), "RFC 9881 SPKI parse succeeds");
    check(sec::ct_equal(*parsed_pk, dsa_kp.pk), "RFC 9881 SPKI roundtrip matches pk");

    const auto pkcs8 = pqc::ml_dsa_65_encode_pkcs8_seed(dsa_kp.seed.cspan());
    const auto parsed_kp = pqc::ml_dsa_65_parse_pkcs8(pkcs8);
    require(parsed_kp.has_value(), "RFC 9881 PKCS#8 seed parse succeeds");
    check(sec::ct_equal(parsed_kp->pk, dsa_kp.pk), "RFC 9881 PKCS#8 reconstructed pk matches");
    check(parsed_kp->sk == dsa_kp.sk, "RFC 9881 PKCS#8 reconstructed sk matches");

    // SLH-DSA-SHAKE-192s randomized keygen + sign + verify
    const auto slh_kp = pqc::slh_dsa_shake_192s_keygen();
    const auto slh_sig = pqc::slh_dsa_shake_192s_sign(slh_kp.sk.cspan(), as_bytes("daily-merkle-root-384"), as_bytes("fsus-slh"), true);
    require(slh_sig.size() == pqc::kSlhDsa192sSigBytes, "SLH-DSA-192s sig size is 16224 B");
    check(pqc::slh_dsa_shake_192s_verify(slh_kp.pk, as_bytes("daily-merkle-root-384"),
                                         std::span<const std::uint8_t, pqc::kSlhDsa192sSigBytes>(slh_sig.data(), slh_sig.size()),
                                         as_bytes("fsus-slh")),
          "SLH-DSA-192s verify succeeds");

    std::cout << "  [PASS] ML-KEM-768, ML-DSA-65 (pre-expanded + RFC 9881 DER), SLH-DSA-SHAKE-192s lifecycle\n";
}

void test_pqc_secure_mem_drbg_and_envelope_v3() {
    sec::harden_process_memory();
    check(sec::is_process_memory_hardened(), "Process memory hardened (RLIMIT_CORE=0 / PR_SET_DUMPABLE=0)");

    // Constant-time primitives exhaustiveness on edge values
    check(sec::ct_is_zero_u32(0u) == 0xFFFFFFFFu && sec::ct_is_zero_u32(1u) == 0u, "ct_is_zero_u32");
    check(sec::ct_lt_u32(0u, 1u) == 0xFFFFFFFFu && sec::ct_lt_u32(1u, 1u) == 0u &&
          sec::ct_lt_u32(0x7FFFFFFFu, 0x80000000u) == 0xFFFFFFFFu &&
          sec::ct_lt_u32(0xFFFFFFFFu, 0u) == 0u, "ct_lt_u32 edge values");
    check(sec::ct_ge_u32(5u, 5u) == 0xFFFFFFFFu && sec::ct_le_u32(5u, 5u) == 0xFFFFFFFFu, "ct_ge/le");

    std::array<std::uint8_t, 8> dst{1, 2, 3, 4, 5, 6, 7, 8};
    const std::array<std::uint8_t, 8> src{9, 8, 7, 6, 5, 4, 3, 2};
    sec::ct_cmov_bytes(dst.data(), src.data(), dst.size(), 0u);
    check(dst[0] == 1 && dst[7] == 8, "ct_cmov_bytes(mask=0) preserves dst");
    sec::ct_cmov_bytes(dst.data(), src.data(), dst.size(), 0xFFFFFFFFu);
    check(sec::ct_equal(dst, src), "ct_cmov_bytes(mask=all-1) copies src");

    // SecretBytes move-zeroization & SecretBuffer mmap/mlock lifecycle
    sec::SecretBytes<32> sb1;
    drbg::fill_random(sb1.span());
    auto sb1_copy = sb1.clone();
    sec::SecretBytes<32> sb2(std::move(sb1));
    check(sb2 == sb1_copy, "SecretBytes move transfers contents");
    std::array<std::uint8_t, 32> zeros{};
    check(sec::ct_equal(sb1.cspan(), zeros), "SecretBytes move wipes source");

    sec::SecretBuffer sbuf = sec::SecretBuffer::copy_from(as_bytes("bank-grade-locked-master-kek"));
    require(sbuf.size() == 28, "SecretBuffer allocated");
    check(sec::ct_equal(sbuf.cspan(), as_bytes("bank-grade-locked-master-kek")), "SecretBuffer contents intact");
    sbuf.resize_and_wipe(64);
    check(sbuf.size() == 64 && sbuf.data()[0] == 0, "SecretBuffer resize_and_wipe zeroes");
    sbuf.wipe_and_release();
    check(sbuf.empty(), "SecretBuffer released cleanly");

    // SP 800-90B EntropyHealthTester RCT & APT failure detection
    drbg::EntropyHealthTester ht;
    std::array<std::uint8_t, 128> os_ent{};
    sys::fill_entropy(os_ent);
    check(ht.check(os_ent), "SP 800-90B accepts uniform OS entropy");

    drbg::EntropyHealthTester ht_rct;
    std::array<std::uint8_t, 32> repeating_words{};
    for (std::size_t i = 0; i < 32; ++i) repeating_words[i] = static_cast<std::uint8_t>(i & 7);
    check(!ht_rct.check(repeating_words), "SP 800-90B RCT rejects 3+ identical consecutive 64-bit words");

    drbg::EntropyHealthTester ht_apt;
    std::vector<std::uint8_t> biased(512, 0x42u);
    for (std::size_t i = 1; i < 512; i += 2) biased[i] = static_cast<std::uint8_t>(i & 0xFFu);
    check(!ht_apt.check(biased), "SP 800-90B APT rejects strongly biased byte stream");

    // Per-thread lock-free CTR_DRBG multi-thread independence
    drbg::force_reseed_current_thread();
    std::array<std::uint8_t, 32> r_main{}, r_bg{};
    drbg::fill_random(r_main);
    std::thread t([&]() { drbg::fill_random(r_bg); });
    t.join();
    check(!sec::ct_equal(r_main, r_bg), "Per-thread CTR_DRBG produces distinct outputs");

    // SHA-256 over ciphertext || tag for every length through 511.
    // Cross-checked with OpenSSL AES-256-GCM-SIV, including AAD and block tails.
    {
        std::array<std::uint8_t, 32> key{};
        for (std::size_t i = 0; i < key.size(); ++i) key[i] = static_cast<std::uint8_t>(i * 73 + 21);
        pqc::Aes256GcmSivContext context;
        context.init(key);
        crypto::Sha256 digest;
        std::array<std::uint8_t, 12> iv{};
        std::array<std::uint8_t, 16> tag{};
        std::array<std::uint8_t, 256> header{};
        std::array<std::uint8_t, 511> bytes{};
        for (std::uint32_t n = 0; n < 512; ++n) {
            write_u32_be(iv.data() + 8, n);
            auto message = std::span(bytes).first(n);
            auto auth = std::span(header).first(n * 13 % 257);
            for (std::size_t i = 0; i < n; ++i) message[i] = static_cast<std::uint8_t>(17 * i + i / 17 + n);
            for (std::size_t i = 0; i < auth.size(); ++i) auth[i] = static_cast<std::uint8_t>(43 * i + 9 + n / 3);
            context.seal(iv, auth, message, message.data(), tag);
            digest.update(message);
            digest.update(tag);
        }
        context.wipe();
        check(to_lower_hex(digest.finalize()) == "95d01ff966b2e57904dbf72ebb836031783595a8532bce594c7258342bb4a9c7",
              "AES-256-GCM-SIV in-place ciphertext and tag matrix");
    }

    // AES-256-GCM-SIV multi-size & misuse resistance
    std::array<std::uint8_t, 32> siv_key{};
    drbg::fill_random(siv_key);
    pqc::Aes256GcmSivContext siv;
    siv.init(siv_key);
    std::array<std::uint8_t, 12> nonce{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12};
    const auto aad = as_bytes("aad-context-v3");
    for (std::size_t sz : {std::size_t{0}, std::size_t{1}, std::size_t{15}, std::size_t{16},
                           std::size_t{17}, std::size_t{63}, std::size_t{64}, std::size_t{65},
                           std::size_t{1024}, std::size_t{16384}}) {
        std::vector<std::uint8_t> pt(sz), ct(sz), out(sz, 0xAAu);
        for (std::size_t i = 0; i < sz; ++i) pt[i] = static_cast<std::uint8_t>((i * 29 + 3) & 0xFFu);
        std::array<std::uint8_t, 16> tag{};
        siv.seal(nonce, aad, pt, ct.data(), tag);
        require(siv.open(nonce, aad, ct, tag, out.data()), "AES-256-GCM-SIV roundtrip");
        check(sec::ct_equal(pt, out), "AES-256-GCM-SIV plaintext exact match");

        // Tamper tag -> must fail AND zero out destination buffer
        auto bad_tag = tag;
        bad_tag[7] ^= 0x01u;
        std::fill(out.begin(), out.end(), 0xCCu);
        check(!siv.open(nonce, aad, ct, bad_tag, out.data()), "AES-256-GCM-SIV rejects tampered tag");
        bool all_zero = true;
        for (auto b : out) if (b != 0) all_zero = false;
        check(all_zero, "AES-256-GCM-SIV zeroes dst_plaintext on auth failure");
    }

    siv.wipe();

    // Layered EnvelopeV3 seal/open + KEK rotation + tamper rejection
    std::array<std::uint8_t, 32> kek_v1{}, kek_v2{};
    drbg::fill_random(kek_v1);
    drbg::fill_random(kek_v2);
    const auto env = pqc::envelope_v3_seal("kek-2026-q4", kek_v2, as_bytes("super-secret-ml-dsa-seed"), as_bytes("domain:signing"));
    check(pqc::envelope_v3_peek_kek_id(env) == std::optional<std::string>("kek-2026-q4"), "EnvelopeV3 peeks kek_id");
    auto opened = pqc::envelope_v3_open([&](std::string_view id) -> std::optional<std::array<std::uint8_t, 32>> {
        if (id == "kek-2026-q3") return kek_v1;
        if (id == "kek-2026-q4") return kek_v2;
        return std::nullopt;
    }, env, as_bytes("domain:signing"));
    require(opened.has_value(), "EnvelopeV3 keyring open succeeds");
    check(sec::ct_equal(*opened, as_bytes("super-secret-ml-dsa-seed")), "EnvelopeV3 decrypted plaintext exact");
    check(!pqc::envelope_v3_open_single("kek-2026-q3", kek_v1, env, as_bytes("domain:signing")).has_value(),
          "EnvelopeV3 rejects wrong kek_id");
    check(!pqc::envelope_v3_open_single("kek-2026-q4", kek_v2, env, as_bytes("domain:wrong")).has_value(),
          "EnvelopeV3 rejects wrong AAD");
    auto bad_env = env;
    bad_env.back() ^= 0x40u;
    check(!pqc::envelope_v3_open_single("kek-2026-q4", kek_v2, bad_env, as_bytes("domain:signing")).has_value(),
          "EnvelopeV3 rejects tampered ciphertext/tag");

    std::cout << "  [PASS] SecureMem, SP 800-90B RCT/APT, CTR_DRBG, AES-256-GCM-SIV, EnvelopeV3\n";
}

void test_pqc_dudect_constant_time() {
    // 1. dudect on sec::ct_equal (all-equal vs first-byte-diff over 4096 bytes)
    // Use a single working buffer at a fixed address for both classes to avoid
    // x86_64 4K-aliasing / L1D cache-set pointer-offset bias unrelated to data values.
    constexpr int kWarmup = 200;
    constexpr int kSamples = 4000;
    alignas(64) std::array<std::uint8_t, 4096> a{};
    alignas(64) std::array<std::uint8_t, 4096> b_work{};
    a.fill(0x5Au);
    b_work.fill(0x5Au);

    std::vector<double> t_eq, t_diff;
    t_eq.reserve(kSamples);
    t_diff.reserve(kSamples);
    volatile std::uint8_t sink = 0;
    std::uint64_t prng = 0x9E3779B97F4A7C15ULL;
    auto next_bit = [&]() noexcept -> bool {
        prng ^= prng >> 12; prng ^= prng << 25; prng ^= prng >> 27;
        return ((prng * 2685821657736338717ULL) >> 63) != 0;
    };

    for (int i = -kWarmup; i < 2 * kSamples; ++i) {
        const bool cls = next_bit();
        b_work[0] = cls ? 0x5Au : 0x5Bu;
        const std::uint8_t* lhs_ptr = a.data();
        const std::uint8_t* rhs_ptr = b_work.data();
#if defined(__clang__) || defined(__GNUC__)
        asm volatile("" : "+r"(lhs_ptr), "+r"(rhs_ptr) : : "memory");
#endif
        const auto t0 = monotonic_ns();
        const bool eq = sec::ct_equal(std::span<const std::uint8_t>(lhs_ptr, a.size()),
                                      std::span<const std::uint8_t>(rhs_ptr, b_work.size()));
        const auto dt = static_cast<double>(monotonic_ns() - t0);
        sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(eq));
        if (i >= 0) {
            if (cls && t_eq.size() < kSamples) t_eq.push_back(dt);
            else if (!cls && t_diff.size() < kSamples) t_diff.push_back(dt);
        }
    }
    const double t_ct_eq = dudect_welch_t(t_eq, t_diff);

    // 2. dudect on ML-KEM-768 decaps (valid ciphertext vs tampered implicit-rejection ciphertext)
    const auto kp = pqc::ml_kem_768_keygen();
    const auto enc = pqc::ml_kem_768_encaps(kp.ek).value();
    auto ct_work = enc.ct;
    const std::uint8_t valid_b0 = enc.ct[0];
    const std::uint8_t invalid_b0 = static_cast<std::uint8_t>(valid_b0 ^ 0xFFu);

    constexpr int kKemSamples = 1500;
    std::vector<double> t_valid, t_invalid;
    t_valid.reserve(kKemSamples);
    t_invalid.reserve(kKemSamples);
    std::array<std::uint8_t, 32> ss_out{};
    for (int i = -100; i < 2 * kKemSamples; ++i) {
        const bool cls = next_bit();
        ct_work[0] = cls ? valid_b0 : invalid_b0;
#if defined(__clang__) || defined(__GNUC__)
        asm volatile("" : : "r"(ct_work.data()) : "memory");
#endif
        const auto t0 = monotonic_ns();
        (void)pqc::ml_kem_768_decaps_internal(kp.dk.cspan(), ct_work, ss_out);
        const auto dt = static_cast<double>(monotonic_ns() - t0);
        sink = static_cast<std::uint8_t>(sink ^ ss_out[0]);
        if (i >= 0) {
            if (cls && t_valid.size() < kKemSamples) t_valid.push_back(dt);
            else if (!cls && t_invalid.size() < kKemSamples) t_invalid.push_back(dt);
        }
    }
    const double t_kem_decaps = dudect_welch_t(t_valid, t_invalid);
    std::cout << std::format("  [INFO] dudect Welch |t|: ct_equal(4KiB)={:.2f}, ml_kem_768_decaps(valid vs reject)={:.2f}\n",
                             std::abs(t_ct_eq), std::abs(t_kem_decaps));
    check(std::abs(t_ct_eq) < 10.0, "dudect ct_equal shows no timing side-channel leak");
    check(std::abs(t_kem_decaps) < 10.0, "dudect ML-KEM-768 decaps implicit rejection is constant-time");
}

void test_pqc_pkcs11_hsm_and_keystore() {
    // 1. Dynamic dlopen() PKCS#11 v3.2 HSM test against native software test token
#if defined(__APPLE__)
    const std::string tok_path = "build/bin/libfsus_pkcs11_test_token.dylib";
#else
    const std::string tok_path = "build/bin/libfsus_pkcs11_test_token.so";
#endif
    require(sys::stat_path(tok_path).is_regular, "PKCS#11 v3.2 test token shared library exists");

    // Wrong PIN must fail-closed
    bool bad_pin_rejected = false;
    try {
        pkcs11::Pkcs11Client bad_cli;
        bad_cli.open(pkcs11::Pkcs11Config{.module_path = tok_path, .slot_id = 0, .pin_file = {}, .key_label = {}}, "wrong-pin");
    } catch (const std::exception&) {
        bad_pin_rejected = true;
    }
    check(bad_pin_rejected, "PKCS#11 v3.2 rejects incorrect PIN fail-closed");

    pkcs11::Pkcs11Client cli;
    cli.open(pkcs11::Pkcs11Config{.module_path = tok_path, .slot_id = 0, .pin_file = {}, .key_label = {}}, "123456");
    require(cli.is_open(), "PKCS#11 v3.2 session opened via dlopen + C_GetInterface");
    require(cli.supports_v32_kem(), "PKCS#11 v3.2 module advertises C_EncapsulateKey/C_DecapsulateKey");

    // Generate non-extractable ML-DSA-65 keypair inside HSM
    const auto dsa_h = cli.generate_ml_dsa_65_keypair("hsm-mldsa65-root", true);
    bool priv_blocked = false;
    try {
        (void)cli.get_attribute_bytes(dsa_h.priv_handle, pkcs11::CKA_VALUE);
    } catch (const std::exception&) {
        priv_blocked = true;
    }
    check(priv_blocked, "PKCS#11 HSM enforces CKA_SENSITIVE / non-extractable ML-DSA-65 private key");

    const auto hsm_sig = cli.sign_ml_dsa_65(dsa_h.priv_handle, as_bytes("hsm-signed-checkpoint"), as_bytes("fsus:hsm:v3"));
    check(pqc::ml_dsa_65_verify(dsa_h.public_key, as_bytes("hsm-signed-checkpoint"), hsm_sig, as_bytes("fsus:hsm:v3")),
          "HSM ML-DSA-65 signature verifies externally with FIPS 204 verifier");

    // Generate ML-KEM-768 keypair inside HSM & execute C_EncapsulateKey / C_DecapsulateKey
    const auto kem_h = cli.generate_ml_kem_768_keypair("hsm-mlkem768-kek", true);
    const auto enc = cli.encapsulate_ml_kem_768(kem_h.pub_handle);
    const auto dec = cli.decapsulate_ml_kem_768(kem_h.priv_handle, enc.ct);
    check(dec == enc.ss, "PKCS#11 v3.2 ML-KEM-768 C_EncapsulateKey/C_DecapsulateKey shared secret exact match");

    // HSM AES-256-GCM KEK seal/open
    std::array<std::uint8_t, 32> hsm_kek{};
    drbg::fill_random(hsm_kek);
    const auto kek_h = cli.import_or_create_aes_kek("hsm-kek-v1", hsm_kek);
    std::array<std::uint8_t, 12> iv{9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 1, 2};
    const auto ct = cli.aes_gcm_seal(kek_h, iv, as_bytes("aad-hsm"), as_bytes("wrapped-dek-material"));
    const auto pt = cli.aes_gcm_open(kek_h, iv, as_bytes("aad-hsm"), ct);
    require(pt.has_value() && sec::ct_equal(*pt, as_bytes("wrapped-dek-material")), "PKCS#11 AES-256-GCM roundtrip");
    auto bad_ct = ct;
    bad_ct.back() ^= 1u;
    check(!cli.aes_gcm_open(kek_h, iv, as_bytes("aad-hsm"), bad_ct).has_value(), "PKCS#11 AES-256-GCM rejects tampered tag");

    // PqSigningProvider over PKCS#11 HSM (reuses token key by label!)
    keystore::PqSigningProvider hsm_provider;
    hsm_provider.init_pkcs11("hsm-key-1", pkcs11::Pkcs11Config{.module_path = tok_path, .slot_id = 0, .pin_file = {}, .key_label = "hsm-mldsa65-root"}, "123456");
    require(hsm_provider.ready() && hsm_provider.is_hsm_backed(), "PqSigningProvider initialized on PKCS#11 HSM");
    const auto p_sig = hsm_provider.sign_ml_dsa_65(as_bytes("provider-msg"), as_bytes("ctx-1"), true);
    check(pqc::ml_dsa_65_verify(hsm_provider.public_key(), as_bytes("provider-msg"), p_sig, as_bytes("ctx-1")),
          "PqSigningProvider HSM sign + verify_after_sign succeeds");
    hsm_provider.clear();
    cli.close();

    // 2. MasterKeyring EnvelopeV3 KEK Rotation + Rewrap + Subkey Derivation + Pinned Trust Store
    std::array<std::uint8_t, 32> k1{}, k2{};
    drbg::fill_random(k1);
    drbg::fill_random(k2);
    keystore::MasterKeyring kr1;
    kr1.set_primary_kek("kek-2026-01", k1);
    const auto dsa_kp = pqc::ml_dsa_65_keygen();
    const auto pkcs8 = pqc::ml_dsa_65_encode_pkcs8_seed(dsa_kp.seed.cspan());
    const auto sealed_v1 = kr1.seal(pkcs8, as_bytes(keystore::kMlDsaEnvelopeAad));

    keystore::MasterKeyring kr2;
    kr2.set_primary_kek("kek-2026-02", k2);
    kr2.add_previous_kek("kek-2026-01", k1);

    // Load sealed key via rotated keyring into HFT pre-expanded local PqSigningProvider
    keystore::PqSigningProvider local_provider;
    local_provider.init_local_bytes("local-key-1", sealed_v1, &kr2);
    require(local_provider.ready() && !local_provider.is_hsm_backed(), "PqSigningProvider unwraps EnvelopeV3 under rotated keyring");
    check(sec::ct_equal(local_provider.public_key(), dsa_kp.pk), "Unwrapped local ML-DSA-65 public key exact");

    const auto rewrapped = kr2.rewrap(sealed_v1, as_bytes(keystore::kMlDsaEnvelopeAad));
    require(rewrapped.has_value(), "MasterKeyring::rewrap succeeds");
    check(pqc::envelope_v3_peek_kek_id(*rewrapped) == std::optional<std::string>("kek-2026-02"), "Rewrapped envelope carries new kek_id");

    // Drop old KEK completely -> rewrapped key still opens cleanly!
    keystore::MasterKeyring kr2_only;
    kr2_only.set_primary_kek("kek-2026-02", k2);
    keystore::PqSigningProvider local_provider2;
    local_provider2.init_local_bytes("local-key-1", *rewrapped, &kr2_only);
    check(sec::ct_equal(local_provider2.public_key(), dsa_kp.pk), "Rewrapped EnvelopeV3 opens without retired KEK");

    // SLH-DSA-192s sealed key roundtrip
    const auto slh_kp = pqc::slh_dsa_shake_192s_keygen();
    const auto slh_sealed = keystore::serialize_slh_dsa_192s_key(slh_kp, &kr2_only);
    const auto slh_loaded = keystore::load_slh_dsa_192s_key(slh_sealed, &kr2_only);
    require(slh_loaded.has_value(), "SLH-DSA-192s EnvelopeV3 roundtrip");
    check(sec::ct_equal(slh_loaded->pk, slh_kp.pk) && slh_loaded->sk == slh_kp.sk, "SLH-DSA-192s restored keys exact");

    // Pinned ML-DSA-65 trust store (fail-closed)
    const std::string trust_spec = "theme-signer-1:" + base64url_encode(pqc::ml_dsa_65_encode_spki(dsa_kp.pk));
    const auto pinned = keystore::parse_pinned_mldsa65_keys(trust_spec);
    require(pinned.size() == 1, "Parsed 1 pinned ML-DSA-65 trust key");
    const auto manifest_sig = local_provider2.sign_ml_dsa_65(as_bytes("{\"id\":\"ink\"}"), as_bytes("fsus:appearance:v3"), true);
    std::string matched;
    check(keystore::verify_against_pinned_keys(pinned, as_bytes("{\"id\":\"ink\"}"), manifest_sig, as_bytes("fsus:appearance:v3"), &matched),
          "Pinned trust store verifies authentic ML-DSA-65 theme signature");
    check(matched == "theme-signer-1", "Pinned trust store reports matched key_id");
    check(!keystore::verify_against_pinned_keys({}, as_bytes("{\"id\":\"ink\"}"), manifest_sig, as_bytes("fsus:appearance:v3")),
          "Empty pinned trust store fails closed");

    const auto untrusted_kp = pqc::ml_dsa_65_keygen();
    const auto rogue_sig = pqc::ml_dsa_65_sign(untrusted_kp.sk.cspan(), as_bytes("{\"id\":\"ink\"}"), as_bytes("fsus:appearance:v3"));
    check(!keystore::verify_against_pinned_keys(pinned, as_bytes("{\"id\":\"ink\"}"), rogue_sig, as_bytes("fsus:appearance:v3")),
          "Pinned trust store rejects self-signed / untrusted ML-DSA-65 signature");

    std::cout << "  [PASS] PKCS#11 v3.2 HSM (dlopen ML-DSA-65/ML-KEM-768/AES-GCM), MasterKeyring KEK Rotation & Pinned Trust Store\n";
}

void test_pqc_tls13_tcp_and_x509() {
    // 1. Generate RFC 9881 ML-DSA-65 self-signed X.509 v3 certificate with DNS + IPv4 SANs
    const std::array<std::string_view, 2> dns_sans = {"localhost", "blog.example.internal"};
    const std::array<std::array<std::uint8_t, 4>, 1> ip_sans = {{{127, 0, 0, 1}}};
    auto mldsa_id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", dns_sans, ip_sans));
    require(mldsa_id->key_type == crypto::TlsKeyType::MlDsa65 && !mldsa_id->cert_chain_der.empty(),
            "Generated RFC 9881 ML-DSA-65 X.509 v3 identity");

    auto parsed = tls::parse_x509_der(mldsa_id->cert_chain_der[0]);
    require(parsed.has_value() && parsed->pub_alg == tls::X509PubKeyAlg::MlDsa65 &&
            parsed->sig_alg == tls::X509SigAlg::MlDsa65,
            "Parsed ML-DSA-65 X.509 v3 cert");
    check(tls::verify_x509_hostname(*parsed, "localhost"), "X.509 SAN matches localhost");
    check(tls::verify_x509_hostname(*parsed, "blog.example.internal"), "X.509 SAN matches DNS");
    check(tls::verify_x509_hostname(*parsed, "127.0.0.1"), "X.509 SAN matches IPv4 127.0.0.1");
    check(!tls::verify_x509_hostname(*parsed, "evil.example.com"), "X.509 SAN rejects wrong host");

    // RFC 5929 tls-server-end-point hash (SHA-256 for ML-DSA-65 / Ed25519 / SHA-256 certs)
    auto ep_hash = tls::compute_tls_server_end_point_hash(mldsa_id->cert_chain_der[0]);
    auto expected_sha256 = crypto::Sha256::hash(mldsa_id->cert_chain_der[0]);
    check(ep_hash.size() == 32 && std::ranges::equal(ep_hash, expected_sha256),
          "RFC 5929 tls-server-end-point digest matches SHA-256 for ML-DSA-65 cert");

    // 2. Full PQ-TLS 1.3 TCP handshake (X25519MLKEM768 + TLS_AES_256_GCM_SHA384 + ML-DSA-65 + ALPN h2 + verify_full)
    enum class FinalRecord { BadTag, Close, PlainClose, LateCcs };
    auto run_tcp_tls = [&](bool pq_only, std::string_view sni, bool trust_root, bool expect_ok,
                           FinalRecord last = FinalRecord::BadTag) {
        tls::TlsTcpServerConfig scfg{};
        scfg.identity = mldsa_id;
        scfg.supported_alpns = {"h2", "http/1.1"};
        scfg.pq_only = pq_only;

        tls::TlsTcpClientConfig ccfg{};
        ccfg.sni = std::string(sni);
        ccfg.alpns = {"h2", "http/1.1"};
        ccfg.pq_only = pq_only;
        ccfg.verify_peer = true;
        ccfg.verify_hostname = true;
        if (trust_root) ccfg.trust_roots_der = {mldsa_id->cert_chain_der[0]};

        tls::Tls13TcpServer srv(scfg);
        tls::Tls13TcpClient cli(ccfg);

        std::vector<std::uint8_t> c2s, s2c;
        std::string srv_plain;
        std::vector<std::uint8_t> cli_plain;
        cli.start(c2s);

        bool ok = true;
        for (int round = 0; round < 8 && !(srv.is_complete() && cli.is_complete()); ++round) {
            if (!c2s.empty()) {
                std::vector<std::uint8_t> out;
                if (!srv.feed_encrypted(c2s, srv_plain, out)) { ok = false; break; }
                c2s.clear();
                s2c.insert(s2c.end(), out.begin(), out.end());
            }
            if (!s2c.empty()) {
                std::vector<std::uint8_t> out;
                if (!cli.feed_encrypted(s2c, cli_plain, out)) { ok = false; break; }
                s2c.clear();
                c2s.insert(c2s.end(), out.begin(), out.end());
            }
        }
        if (!expect_ok) {
            check(!ok || !cli.is_complete() || !srv.is_complete(),
                  "Invalid cert/hostname TLS 1.3 TCP handshake fails closed");
            return;
        }
        require(ok && srv.is_complete() && cli.is_complete(),
                std::format("PQ-TLS 1.3 TCP handshake completed (srv_err={}, cli_err={})", srv.error(), cli.error()));
        check(srv.is_pq_kex() && cli.is_pq_kex() &&
              srv.negotiated_group() == tls::kGroupX25519MlKem768 &&
              srv.negotiated_cipher() == tls::kCipherAes256GcmSha384 &&
              srv.negotiated_alpn() == "h2" && cli.negotiated_alpn() == "h2",
              "Negotiated X25519MLKEM768 + TLS_AES_256_GCM_SHA384 + ALPN h2");

        // Bidirectional application data roundtrip (40 KiB > 16 KiB record fragment limit)
        std::string big_req(40'000, 'P');
        for (std::size_t i = 0; i < big_req.size(); ++i) big_req[i] = static_cast<char>('A' + (i % 26));
        c2s.clear();
        cli.encrypt_app_data(as_bytes(big_req), c2s);
        std::vector<std::uint8_t> srv_ack;
        require(srv.feed_encrypted(c2s, srv_plain, srv_ack) && srv_plain == big_req,
                "Server decrypted 40 KiB fragmented PQ-TLS 1.3 client records bit-exact");

        s2c.clear();
        srv.encrypt_app_data(as_bytes("PQC_SERVER_REPLY_OK"), s2c);
        cli_plain.clear();
        std::vector<std::uint8_t> cli_ack;
        require(cli.feed_encrypted(s2c, cli_plain, cli_ack) &&
                std::string_view(reinterpret_cast<const char*>(cli_plain.data()), cli_plain.size()) == "PQC_SERVER_REPLY_OK",
                "Client decrypted PQ-TLS 1.3 server record bit-exact");

        // Coalesced scatter-gather encrypt_app_data_iov + stack-direct encrypt_app_data_into + partial split-feed
        const std::string p0 = "HTTP/1.1 200 OK\r\nContent-Length: 19\r\n\r\n";
        const std::string p1 = "SCATTER_";
        const std::string p2 = "COALESCED_!";
        const std::array<std::span<const std::uint8_t>, 3> parts = {
            as_bytes(p0), as_bytes(p1), as_bytes(p2)
        };
        std::array<std::uint8_t, 512> stack_rec{};
        const std::size_t stack_len = srv.encrypt_app_data_into(parts, stack_rec.data(), stack_rec.size());
        require(stack_len == 5 + (p0.size() + p1.size() + p2.size() + 1) + 16,
                "encrypt_app_data_into coalesces 3 spans into 1 single PQ-TLS 1.3 wire record");
        cli_plain.clear();
        // Feed in 2 split TCP chunks (7 bytes then remainder) to exercise buffered wire_rx_head_ path!
        require(cli.feed_encrypted(std::span<const std::uint8_t>(stack_rec.data(), 7), cli_plain, cli_ack) &&
                cli_plain.empty(),
                "Partial TLS 1.3 record buffers cleanly without emitting plaintext");
        require(cli.feed_encrypted(std::span<const std::uint8_t>(stack_rec.data() + 7, stack_len - 7), cli_plain, cli_ack) &&
                std::string_view(reinterpret_cast<const char*>(cli_plain.data()), cli_plain.size()) == (p0 + p1 + p2),
                "Client decrypted split coalesced PQ-TLS 1.3 stack record bit-exact");

        // Multi-record scatter-gather (>16 KiB across 4 misaligned parts)
        std::string large_a(13, 'x');
        std::string large_b(16380, 'y');
        std::string large_c(7, 'z');
        std::string large_d(2100, 'w');
        const std::array<std::span<const std::uint8_t>, 4> big_parts = {
            as_bytes(large_a), as_bytes(large_b), as_bytes(large_c), as_bytes(large_d)
        };
        s2c.clear();
        srv.encrypt_app_data_iov(big_parts, s2c);
        cli_plain.clear();
        require(cli.feed_encrypted(s2c, cli_plain, cli_ack) &&
                std::string_view(reinterpret_cast<const char*>(cli_plain.data()), cli_plain.size()) ==
                    (large_a + large_b + large_c + large_d),
                "Client decrypted multi-record coalesced encrypt_app_data_iov bit-exact");

        // A rejected burst must leave both the destination and the record sequence untouched.
        using Server = tls::Tls13TcpServer;
        std::vector<std::uint8_t> input(Server::kBurstPlaintext + 1);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<std::uint8_t>(i * 37 + i / 511);
        std::vector<std::uint8_t> output(Server::kBurstWireBytes + 1, 0xa5);
        std::array<std::span<const std::uint8_t>, Server::kBurstMaxParts + 1> pieces{};
        pieces.front() = input;
        require(!srv.encrypt_app_data_burst(std::span(pieces).first(1), output), "Reject an oversized TLS batch");
        pieces.front() = std::span(input).first(1);
        require(!srv.encrypt_app_data_burst(pieces, output), "Reject too many TLS spans");
        require(!srv.encrypt_app_data_burst({}, output), "Reject an empty TLS batch");
        for (const std::size_t length : {1u, 16383u, 16384u, 16385u, 32768u, 49153u, 65536u}) {
            auto remaining = std::span<const std::uint8_t>(input).first(length);
            auto batch = std::span(pieces).first(Server::kBurstMaxParts);
            for (std::size_t i = 0; i < batch.size(); ++i) {
                const auto n = i + 1 == batch.size() ? remaining.size()
                    : std::min<std::size_t>(remaining.size(), i % 5 ? 281 * (i % 9) : 0);
                batch[i] = remaining.first(n);
                remaining = remaining.subspan(n);
            }
            const auto expected = length + 22 * ((length + 16383) / 16384);
            std::ranges::fill(output, 0xa5);
            require(!srv.encrypt_app_data_burst(batch, std::span(output).first(expected - 1)) &&
                    std::ranges::all_of(output, [](auto b) { return b == 0xa5; }),
                    "Short TLS output buffer rejected before sealing");
            require(srv.encrypt_app_data_burst(batch, std::span(output).first(expected)) == expected &&
                    output[expected] == 0xa5, "Exact-fit TLS burst with empty and unaligned spans");
            cli_plain.clear();
            auto wire = std::span<const std::uint8_t>(output).first(expected);
            while (!wire.empty()) {
                const auto n = std::min<std::size_t>(wire.size(), 4093);
                require(cli.feed_encrypted(wire.first(n), cli_plain, cli_ack), "Authenticate split TLS burst");
                wire = wire.subspan(n);
            }
            require(std::ranges::equal(cli_plain, std::span(input).first(length)),
                    "TLS burst preserves all plaintext and sequence numbers");
        }

        // The first record crosses a read boundary. The same read then carries
        // additional full records and may straddle the binary output capacity.
        if (last == FinalRecord::BadTag) {
            {
                // One byte completes a previous record. The rest of this
                // single wire window is a second complete, authenticated record.
                constexpr auto window = Server::kMaxRecordPlaintext + Server::kRecordOverhead;
                const auto pair = as_bytes(big_req).first(2 * Server::kMaxRecordPlaintext - 1);
                std::vector<std::uint8_t> binary(2 * window + 1, 0xa5);
                std::string overflow;
                std::size_t end = 0;
                c2s.clear();
                cli.encrypt_app_data(pair, c2s);
                require(c2s.size() == 2 * window - 1 &&
                        srv.feed_encrypted_into(std::span(c2s).first(window - 1), binary.data(), end,
                                                2 * window, overflow, srv_ack) &&
                        !end && overflow.empty() && srv.has_partial_input(),
                        "Retain a partial record without exposing its plaintext");
                require(srv.feed_encrypted_into(std::span(c2s).last(window), binary.data(), end,
                                                2 * window, overflow, srv_ack) &&
                        !srv.has_partial_input() && end == pair.size() && overflow.empty() &&
                        binary.back() == 0xa5 && std::ranges::equal(std::span(binary).first(end), pair),
                        "One HTTP/1 receive window can authenticate almost two plaintext records");
            }
            for (std::size_t cap : {0, 1, 15, 16383, 16384, 16385, 16401, 32768, 40000, 40001}) {
                std::vector<std::uint8_t> binary(cap + 2, 0xa5);
                std::string overflow;
                std::size_t end = 1;
                c2s.clear();
                cli.encrypt_app_data(as_bytes(big_req), c2s);
                auto wire = std::span<const std::uint8_t>(c2s);
                auto feed = [&](std::size_t n) {
                    const bool ok = srv.feed_encrypted_into(wire.first(n), binary.data(), end, cap + 1, overflow, srv_ack);
                    wire = wire.subspan(n);
                    return ok;
                };
                for (int i = 0; i < 5; ++i) require(feed(1), "Feed partial TLS header byte");
                require(feed(0) && feed(16384) && end == 1 && overflow.empty(),
                        "A partial authenticated record publishes no bytes");
                require(feed(wire.size()) && end == 1 + std::min(cap, big_req.size()) &&
                        binary.front() == 0xa5 && binary.back() == 0xa5 &&
                        std::ranges::equal(std::span(binary).subspan(1, end - 1), as_bytes(big_req).first(end - 1)) &&
                        overflow == std::string_view(big_req).substr(end - 1),
                        "TLS binary output, retained prefix and overflow match the exact input");
            }
        }
        if (last == FinalRecord::Close) {
            c2s.clear();
            s2c.clear();
            cli.append_close_notify(c2s);
            srv.append_close_notify(s2c);
            require(cli.feed_encrypted(s2c, cli_plain, cli_ack) && cli.peer_closed() &&
                    srv.feed_encrypted(c2s, srv_plain, srv_ack) && srv.peer_closed(),
                    "Only authenticated close_notify completes TLS shutdown");
            return;
        }
        if (last == FinalRecord::PlainClose || last == FinalRecord::LateCcs) {
            const std::array<std::uint8_t, 7> alert{21, 3, 3, 0, 2, 1, 0};
            const std::array<std::uint8_t, 6> ccs{20, 3, 3, 0, 1, 1};
            const auto wire = last == FinalRecord::PlainClose
                ? std::span<const std::uint8_t>(alert) : std::span<const std::uint8_t>(ccs);
            require(!cli.feed_encrypted(wire, cli_plain, cli_ack) && cli.is_failed() && !cli.peer_closed() &&
                    !srv.feed_encrypted(wire, srv_plain, srv_ack) && srv.is_failed() && !srv.peer_closed(),
                    "Reject unprotected alerts and late compatibility CCS after the handshake");
            return;
        }

        // Tamper rejection: flipping 1 bit in ciphertext must fail closed and leave out_app_plain untouched!
        c2s.clear();
        cli.encrypt_app_data(as_bytes("SECRET_PAYLOAD"), c2s);
        c2s[c2s.size() - 5] ^= 0x01u;
        srv_plain = "PREFIX_";
        srv_ack.clear();
        require(!srv.feed_encrypted(c2s, srv_plain, srv_ack) && srv_plain == "PREFIX_",
                "Server fails closed on tampered PQ-TLS 1.3 record without leaking plaintext");
    };

    // Verify AesGcmContext::seal_with_trailer matches AesGcmContext::seal bit-exact across misaligned multi-part spans
    {
        std::array<std::uint8_t, 32> key{};
        std::array<std::uint8_t, 12> nonce{};
        for (std::size_t i = 0; i < 32; ++i) key[i] = static_cast<std::uint8_t>(i * 11 + 3);
        for (std::size_t i = 0; i < 12; ++i) nonce[i] = static_cast<std::uint8_t>(i * 7 + 5);
        const std::array<std::uint8_t, 5> aad = {23, 3, 3, 0x01, 0x02};
        for (bool use_256 : {false, true}) {
            crypto::AesGcmContext ctx;
            if (use_256) ctx.init_aes256(key);
            else ctx.init_aes128(std::span<const std::uint8_t, 16>(key.data(), 16));
            const std::array<std::size_t, 6> lens = {0, 1, 7, 15, 64, 193};
            std::vector<std::vector<std::uint8_t>> chunks(lens.size());
            std::vector<std::uint8_t> flat;
            for (std::size_t ci = 0; ci < lens.size(); ++ci) {
                chunks[ci].resize(lens[ci]);
                for (std::size_t k = 0; k < lens[ci]; ++k) {
                    chunks[ci][k] = static_cast<std::uint8_t>((ci * 37 + k * 13 + 1) & 0xFFu);
                }
                flat.insert(flat.end(), chunks[ci].begin(), chunks[ci].end());
            }
            constexpr std::uint8_t kTrailer = 23u;
            flat.push_back(kTrailer);
            std::vector<std::uint8_t> ct_ref(flat.size()), ct_iov(flat.size());
            std::array<std::uint8_t, 16> tag_ref{}, tag_iov{};
            ctx.seal(nonce, aad, flat, ct_ref.data(), tag_ref);
            std::array<std::span<const std::uint8_t>, 6> spans{};
            for (std::size_t ci = 0; ci < lens.size(); ++ci) spans[ci] = chunks[ci];
            ctx.seal_with_trailer(nonce, aad, spans, kTrailer, ct_iov.data(), tag_iov);
            require(ct_ref == ct_iov && tag_ref == tag_iov,
                    "AesGcmContext::seal_with_trailer matches contiguous seal bit-exact");
        }
    }

    {
        tls::Tls13TcpServer srv({});
        tls::Tls13TcpClient cli({});
        const std::array<std::uint8_t, 5> header{23, 3, 3, 0x40, 0x12}; // AES-GCM inner limit + 1
        std::vector<std::uint8_t> tx, client_text;
        std::string server_text;
        require(srv.feed_encrypted(std::span(header).first(4), server_text, tx) &&
                !srv.feed_encrypted(std::span(header).last(1), server_text, tx) &&
                tx.size() == 7 && tx.back() == 22 && !cli.feed_encrypted(header, client_text, tx),
                "Both endpoints reject oversized TLSInnerPlaintext at header completion");
    }
    for (auto last : {FinalRecord::Close, FinalRecord::PlainClose, FinalRecord::LateCcs}) {
        run_tcp_tls(true, "127.0.0.1", true, true, last);
    }
    run_tcp_tls(true, "127.0.0.1", true, true);
    run_tcp_tls(false, "blog.example.internal", true, true);
    run_tcp_tls(true, "wrong-host.example.com", true, false); // Hostname mismatch -> fail closed!
    run_tcp_tls(true, "127.0.0.1", false, false);             // Untrusted CA -> fail closed!

    // 3. Reload RFC 9881 ML-DSA-65 TLS identity sealed inside EnvelopeV3
    std::array<std::uint8_t, 32> kek{};
    drbg::fill_random(kek);
    keystore::MasterKeyring kr;
    kr.set_primary_kek("tls-kek-v1", kek);
    std::string cert_pem = "-----BEGIN CERTIFICATE-----\n" + base64_encode(mldsa_id->cert_chain_der[0]) + "\n-----END CERTIFICATE-----\n";
    auto pkcs8_der = pqc::ml_dsa_65_encode_pkcs8_seed(mldsa_id->private_key);
    auto sealed_key = kr.seal(pkcs8_der, as_bytes("fsus:tls-key:v3"));
    auto reloaded = tls::load_tls_identity_any(cert_pem, sealed_key, &kr);
    require(reloaded.has_value() && reloaded->key_type == crypto::TlsKeyType::MlDsa65 &&
            reloaded->extended_private_key == mldsa_id->extended_private_key,
            "load_tls_identity_any unwraps EnvelopeV3-sealed ML-DSA-65 TLS key");

    std::cout << "  [PASS] Native TCP PQ-TLS 1.3 (X25519MLKEM768 + ML-DSA-65 X.509 v3 + VerifyFull + EnvelopeV3)\n";
}

void test_pqc_webauthn_cose_mldsa65() {
    require(pqc::run_power_on_self_tests().ok, "POST registers WebAuthn ML-DSA-65 verifier hook");
    require(crypto::DefaultCoseAlgorithms[0] == -49, "ML-DSA-65 (-49) is prioritized first in WebAuthn pubKeyCredParams");

    auto kp = pqc::ml_dsa_65_keygen();

    // Build minimal CBOR COSE_Key map: { 1: 7 (AKP), 3: -49 (ML-DSA-65), -1: bstr(pk[1952]) }
    std::vector<std::uint8_t> cose_key;
    cose_key.push_back(0xA3); // map(3)
    cose_key.push_back(0x01); cose_key.push_back(0x07); // 1: 7
    cose_key.push_back(0x03); cose_key.push_back(0x38); cose_key.push_back(48); // 3: -1-48 = -49
    cose_key.push_back(0x20); // -1
    cose_key.push_back(0x59); // bstr(uint16)
    cose_key.push_back(static_cast<std::uint8_t>(kp.pk.size() >> 8));
    cose_key.push_back(static_cast<std::uint8_t>(kp.pk.size() & 0xFF));
    cose_key.insert(cose_key.end(), kp.pk.begin(), kp.pk.end());

    const std::string rp_id = "blog.example.internal";
    const std::string origin = "https://blog.example.internal";
    const std::array<std::uint8_t, 32> challenge = crypto::Sha256::hash("webauthn-mldsa65-challenge");
    const std::array<std::uint8_t, 16> raw_id = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    const std::string ch_b64 = base64url_encode(challenge);

    // 1. Verify WebAuthn registration with COSE -49 ML-DSA-65 attestedCredentialData
    auto rp_hash = crypto::Sha256::hash(rp_id);
    std::vector<std::uint8_t> reg_auth_data;
    reg_auth_data.insert(reg_auth_data.end(), rp_hash.begin(), rp_hash.end());
    reg_auth_data.push_back(0x45); // UP | UV | AT
    reg_auth_data.insert(reg_auth_data.end(), {0, 0, 0, 1}); // signCount = 1
    reg_auth_data.insert(reg_auth_data.end(), 16, 0x00); // AAGUID
    reg_auth_data.push_back(0x00); reg_auth_data.push_back(static_cast<std::uint8_t>(raw_id.size()));
    reg_auth_data.insert(reg_auth_data.end(), raw_id.begin(), raw_id.end());
    reg_auth_data.insert(reg_auth_data.end(), cose_key.begin(), cose_key.end());

    // CBOR attestationObject = { "fmt": "none", "authData": bstr(reg_auth_data), "attStmt": {} }
    std::vector<std::uint8_t> att_obj;
    att_obj.push_back(0xA3);
    att_obj.push_back(0x63); att_obj.insert(att_obj.end(), {'f', 'm', 't'});
    att_obj.push_back(0x64); att_obj.insert(att_obj.end(), {'n', 'o', 'n', 'e'});
    att_obj.push_back(0x68); att_obj.insert(att_obj.end(), {'a', 'u', 't', 'h', 'D', 'a', 't', 'a'});
    att_obj.push_back(0x59);
    att_obj.push_back(static_cast<std::uint8_t>(reg_auth_data.size() >> 8));
    att_obj.push_back(static_cast<std::uint8_t>(reg_auth_data.size() & 0xFF));
    att_obj.insert(att_obj.end(), reg_auth_data.begin(), reg_auth_data.end());
    att_obj.push_back(0x67); att_obj.insert(att_obj.end(), {'a', 't', 't', 'S', 't', 'm', 't'});
    att_obj.push_back(0xA0);

    const std::string reg_cdj = std::format(
        R"({{"type":"webauthn.create","challenge":"{}","origin":"{}"}})", ch_b64, origin);
    auto reg_res = crypto::verify_webauthn_registration(
        rp_id, origin, challenge, raw_id, as_bytes(reg_cdj), att_obj, true);
    require(reg_res.has_value() && reg_res->cose_public_key == cose_key && reg_res->user_verified,
            "WebAuthn registration accepts COSE -49 (ML-DSA-65) credential");

    // 2. Verify WebAuthn assertion signed with ML-DSA-65 over authData || SHA-256(clientDataJSON)
    std::vector<std::uint8_t> assert_auth_data;
    assert_auth_data.insert(assert_auth_data.end(), rp_hash.begin(), rp_hash.end());
    assert_auth_data.push_back(0x05); // UP | UV
    assert_auth_data.insert(assert_auth_data.end(), {0, 0, 0, 2}); // signCount = 2

    const std::string assert_cdj = std::format(
        R"({{"type":"webauthn.get","challenge":"{}","origin":"{}"}})", ch_b64, origin);
    auto cd_hash = crypto::Sha256::hash(assert_cdj);
    std::vector<std::uint8_t> signed_data = assert_auth_data;
    signed_data.insert(signed_data.end(), cd_hash.begin(), cd_hash.end());
    auto sig = pqc::ml_dsa_65_sign(kp.sk.cspan(), signed_data, {});

    auto assert_res = crypto::verify_webauthn_assertion(
        rp_id, origin, challenge, reg_res->cose_public_key, reg_res->sign_count,
        assert_auth_data, as_bytes(assert_cdj), sig, true);
    require(assert_res.has_value() && assert_res->sign_count == 2,
            "WebAuthn assertion verifies authentic COSE -49 (ML-DSA-65) signature");

    auto bad_sig = sig;
    bad_sig[0] ^= 0x01;
    check(!crypto::verify_webauthn_assertion(
        rp_id, origin, challenge, reg_res->cose_public_key, reg_res->sign_count,
        assert_auth_data, as_bytes(assert_cdj), bad_sig, true).has_value(),
        "WebAuthn COSE -49 rejects tampered ML-DSA-65 signature");

    std::cout << "  [PASS] WebAuthn COSE -49 (ML-DSA-65) Registration, Assertion & Tamper Rejection\n";
}

void test_phase30_flat_lru_and_key_zeroization() {
    // 1. Flat intrusive ShardedLruCache: exact LRU eviction, backward-shift churn, transparent lookup, SingleFlight
    {
        ShardedLruCache<std::string, int, 1, TransparentStringHash, false, std::equal_to<>> lru(3);
        lru.put("a", 1);
        lru.put("b", 2);
        lru.put("c", 3);
        check(lru.size() == 3, "LRU holds 3 entries");
        // Promote "a" to MRU -> LRU order is [a, c, b]
        auto ga = lru.get(std::string_view("a"));
        require(ga.has_value() && *ga == 1, "Transparent string_view get hits and promotes MRU");
        // Insert "d" -> evicts "b" (tail)
        lru.put("d", 4);
        check(!lru.get(std::string_view("b")).has_value(), "Tail entry evicted on capacity overflow");
        check(lru.get(std::string_view("a")).value_or(0) == 1, "Promoted entry retained");
        check(lru.get(std::string_view("c")).value_or(0) == 3, "Middle entry retained");
        check(lru.get(std::string_view("d")).value_or(0) == 4, "Newly inserted entry retained");
        // get_if invalidation & erase_if
        auto invalid = lru.get_if(std::string_view("c"), [](int) noexcept { return false; });
        check(!invalid.has_value() && lru.size() == 2, "get_if removes invalidated slot");
        lru.erase_if([](const std::string& k, int) { return k == "a"; });
        check(!lru.get(std::string_view("a")).has_value() && lru.size() == 1, "erase_if removes matching slot");
        lru.clear();
        check(lru.size() == 0, "clear resets flat LRU cleanly");
    }
    {
        // Multi-shard heavy churn & backward-shift deletion integrity across 16 shards
        ShardedLruCache<std::string, int, 16, TransparentStringHash, false, std::equal_to<>> cache(64);
        for (int i = 0; i < 300; ++i) cache.put("k-" + std::to_string(i), i);
        check(cache.size() == 300, "All 300 keys retained with 64-entry per-shard capacity");
        for (int i = 0; i < 300; i += 2) cache.erase(std::string_view("k-" + std::to_string(i)));
        check(cache.size() == 150, "150 odd keys remain after erasing all even keys");
        for (int i = 0; i < 300; ++i) {
            auto v = cache.get(std::string_view("k-" + std::to_string(i)));
            if ((i & 1) == 0) check(!v.has_value(), "Erased even key absent after backward-shift delete");
            else check(v.has_value() && *v == i, "Surviving odd key reachable after backward-shift delete");
        }
    }
    {
        // SingleFlight get_or_load
        ShardedLruCache<int, std::shared_ptr<int>, 4, std::hash<int>, true> sf(8);
        int loads = 0;
        auto v1 = sf.get_or_load(42, [&]() { ++loads; return std::make_shared<int>(999); }, [](const auto&) { return 1uz; });
        auto v2 = sf.get_or_load(42, [&]() { ++loads; return std::make_shared<int>(111); }, [](const auto&) { return 1uz; });
        check(loads == 1 && v1 && v2 && *v1 == 999 && *v2 == 999, "SingleFlight get_or_load caches without double load");
    }

    // 2. AesGcmContext::wipe() & PacketKeys::wipe() scrub expanded round keys and secrets
    {
        std::array<std::uint8_t, 32> key{};
        for (std::size_t i = 0; i < key.size(); ++i) key[i] = static_cast<std::uint8_t>(0xA5u ^ i);
        crypto::AesGcmContext ctx;
        ctx.init_aes256(key);
        check(ctx.initialized(), "AesGcmContext initialized before wipe");
        ctx.wipe();
        check(!ctx.initialized(), "AesGcmContext marked uninitialized after wipe");
        const auto* raw = reinterpret_cast<const std::uint8_t*>(&ctx);
        std::uint8_t or_all = 0;
        for (std::size_t i = 0; i < sizeof(ctx); ++i) or_all |= raw[i];
        check(or_all == 0u, "AesGcmContext::wipe scrubs all round-key and GHASH power bytes");
    }
    {
        std::array<std::uint8_t, 48> secret{};
        for (std::size_t i = 0; i < secret.size(); ++i) secret[i] = static_cast<std::uint8_t>(0x3Cu + i);
        quic::PacketKeys pk{};
        pk.init_from_secret(quic::CipherSuite::Aes256GcmSha384, secret);
        check(pk.ready && pk.aead.initialized() && pk.hp.initialized(), "PacketKeys ready before wipe");
        pk.wipe();
        check(!pk.ready && !pk.aead.initialized() && !pk.hp.initialized() && pk.secret_len == 0,
              "PacketKeys::wipe clears ready flag and key schedules");
        std::uint8_t sec_or = 0;
        for (auto b : pk.secret) sec_or |= b;
        for (auto b : pk.iv) sec_or |= b;
        check(sec_or == 0u, "PacketKeys::wipe scrubs traffic secret and IV");
    }
    std::cout << "  [PASS] Phase 30 Flat Intrusive ShardedLruCache & Key Zeroization\n";
}

void test_phase31_pqc_asm_and_stitched_siv() {
    // 1. Stitched AES-256-GCM-SIV seal/open across ALL boundary lengths + in-place aliasing + tamper zeroization
    {
        std::array<std::uint8_t, 32> key{};
        for (std::size_t i = 0; i < 32; ++i) key[i] = static_cast<std::uint8_t>(0x31u + i * 7u);
        pqc::Aes256GcmSivContext siv;
        siv.init(key);

        constexpr std::size_t kLens[] = {
            0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 143, 144, 191, 192, 193, 255, 256, 257, 1023, 4096, 16384
        };
        constexpr std::size_t kAads[] = {0, 1, 15, 16, 65, 129, 257};
        for (std::size_t li = 0; li < std::size(kLens); ++li) {
            const std::size_t len = kLens[li];
            const std::size_t aad_len = kAads[li % std::size(kAads)];
            std::array<std::uint8_t, 12> nonce{};
            for (std::size_t i = 0; i < 12; ++i) nonce[i] = static_cast<std::uint8_t>(li * 13u + i);
            std::vector<std::uint8_t> aad(aad_len), pt(len), ct(len), out(len);
            for (std::size_t i = 0; i < aad_len; ++i) aad[i] = static_cast<std::uint8_t>((i * 29u + li) & 0xFFu);
            for (std::size_t i = 0; i < len; ++i) pt[i] = static_cast<std::uint8_t>((i * 53u + 0x5Au + li) & 0xFFu);

            std::array<std::uint8_t, 16> tag{};
            siv.seal(nonce, aad, pt, ct.data(), tag);
            require(siv.open(nonce, aad, ct, tag, out.data()), "Stitched AES-256-GCM-SIV open succeeds");
            require(out == pt, "Stitched AES-256-GCM-SIV open matches plaintext bit-exact");

            // In-place aliasing (dst == src)
            std::vector<std::uint8_t> inplace = ct;
            require(siv.open(nonce, aad, inplace, tag, inplace.data()), "In-place AES-256-GCM-SIV open succeeds");
            require(inplace == pt, "In-place AES-256-GCM-SIV open matches plaintext bit-exact");

            // Tampered ciphertext/tag must fail closed AND zeroize dst_plaintext
            auto bad_tag = tag;
            bad_tag[15] ^= 0x80u;
            std::fill(out.begin(), out.end(), std::uint8_t{0xCCu});
            require(!siv.open(nonce, aad, ct, bad_tag, out.data()), "Tampered tag rejected by stitched SIV open");
            std::uint8_t rem_or = 0;
            for (auto b : out) rem_or |= b;
            check(rem_or == 0u, "Tampered stitched SIV open scrubs output buffer completely");
            if (!ct.empty()) {
                ct.back() ^= 1;
                check(!siv.open(nonce, aad, ct, tag, ct.data()) &&
                      std::ranges::all_of(ct, [](auto b) { return b == 0; }),
                      "Rejected in-place SIV open wipes every byte after ciphertext tail corruption");
            }
        }
        siv.wipe();
    }

    // 2. Multi-seed ML-KEM-768 roundtrip stressing branchless NEON rej_uniform, 3-block SHAKE128, dot3, NEON codecs
    {
        for (std::uint8_t s = 0; s < 16; ++s) {
            std::array<std::uint8_t, 32> d{}, z{}, m{};
            for (std::size_t i = 0; i < 32; ++i) {
                d[i] = static_cast<std::uint8_t>(s * 17u + i * 3u + 1u);
                z[i] = static_cast<std::uint8_t>(s * 31u + i * 5u + 2u);
                m[i] = static_cast<std::uint8_t>(s * 43u + i * 7u + 3u);
            }
            auto kp = pqc::ml_kem_768_keygen_internal(d, z);
            auto enc = pqc::ml_kem_768_encaps_internal(kp.ek, m);
            require(enc.has_value(), "ML-KEM-768 encaps succeeds across multi-seed stress");
            std::array<std::uint8_t, pqc::kMlKem768SsBytes> ss_dec{};
            require(pqc::ml_kem_768_decaps_internal(kp.dk.cspan(), enc->ct, ss_dec), "ML-KEM-768 decaps succeeds");
            require(sec::ct_equal(enc->ss.cspan(), ss_dec), "ML-KEM-768 shared secret matches bit-exact");
        }
    }

    // 3. Multi-seed ML-DSA-65 sign/verify stressing 15-pair 5-block SHAKE128, dot5/dot5_sub, NEON freeze/decompose/hint
    {
        for (std::uint8_t s = 0; s < 8; ++s) {
            std::array<std::uint8_t, pqc::kMlDsa65SeedBytes> seed{};
            std::array<std::uint8_t, 32> rnd{};
            for (std::size_t i = 0; i < 32; ++i) {
                seed[i] = static_cast<std::uint8_t>(0x80u + s * 19u + i);
                rnd[i] = static_cast<std::uint8_t>(0x10u + s * 23u + i);
            }
            pqc::MlDsa65SigningContext sctx;
            require(sctx.init_from_seed(seed), "ML-DSA-65 signing context init_from_seed succeeds");
            pqc::MlDsa65VerifyContext vctx;
            require(vctx.init_from_pk(sctx.public_key()), "ML-DSA-65 verify context init_from_pk succeeds");
            std::array<std::uint8_t, pqc::kMlDsa65SigBytes> sig{};
            const std::string msg = "phase31-pqc-lazy-dot-stress-" + std::to_string(s);
            require(sctx.sign_internal(as_bytes(msg), {}, rnd, sig, true), "ML-DSA-65 sign_internal succeeds");
            require(vctx.verify(as_bytes(msg), sig, {}, true), "ML-DSA-65 verify succeeds");
            sig[100] ^= 0x01u;
            require(!vctx.verify(as_bytes(msg), sig, {}, true), "ML-DSA-65 rejects tampered signature");
        }
    }
    std::cout << "  [PASS] Phase 31 PQC Lazy-Dot ASM, NEON Codecs & Stitched AES-256-GCM-SIV\n";
}

void test_phase38_slh_kem_dsa_parity() {
    // 1. SLH-DSA-192s: cold Layer-6 fill vs warm Layer-6 cache hit determinism & cross-key cache invalidation!
    {
        std::array<std::uint8_t, 24> s1{}, s2{}, s3{}, opt{};
        s1.fill(0x11u); s2.fill(0x22u); s3.fill(0x33u); opt.fill(0x44u);
        const auto kp1 = pqc::slh_dsa_shake_192s_keygen_internal(s1, s2, s3);

        std::array<std::uint8_t, 24> s1b{}, s2b{}, s3b{};
        s1b.fill(0x55u); s2b.fill(0x66u); s3b.fill(0x77u);
        const auto kp2 = pqc::slh_dsa_shake_192s_keygen_internal(s1b, s2b, s3b);

        // Now Layer-6 cache holds kp2; signing with kp1 misses cache and fills kp1,
        // second sign with kp1 hits cache — BOTH signatures MUST be bit-for-bit identical!
        const auto msg = as_bytes("phase38-slh-layer6-cache-determinism");
        std::vector<std::uint8_t> sig_cold(pqc::kSlhDsa192sSigBytes);
        std::vector<std::uint8_t> sig_warm(pqc::kSlhDsa192sSigBytes);
        require(pqc::slh_dsa_shake_192s_sign_internal(
                    kp1.sk.cspan(), msg, {}, opt,
                    std::span<std::uint8_t, pqc::kSlhDsa192sSigBytes>(sig_cold.data(), sig_cold.size()), true),
                "SLH-DSA-192s cold sign succeeds");
        require(pqc::slh_dsa_shake_192s_sign_internal(
                    kp1.sk.cspan(), msg, {}, opt,
                    std::span<std::uint8_t, pqc::kSlhDsa192sSigBytes>(sig_warm.data(), sig_warm.size()), true),
                "SLH-DSA-192s warm cached-Layer-6 sign succeeds");
        require(sig_cold == sig_warm, "SLH-DSA-192s cold and Layer-6-cached signatures are bit-identical");
        require(pqc::slh_dsa_shake_192s_verify(
                    kp1.pk, msg,
                    std::span<const std::uint8_t, pqc::kSlhDsa192sSigBytes>(sig_warm.data(), sig_warm.size()), {}, true),
                "SLH-DSA-192s fused in-register verify accepts valid signature");

        // Signing with kp2 after kp1 MUST invalidate cache and verify against kp2.pk!
        std::vector<std::uint8_t> sig_k2(pqc::kSlhDsa192sSigBytes);
        require(pqc::slh_dsa_shake_192s_sign_internal(
                    kp2.sk.cspan(), msg, {}, opt,
                    std::span<std::uint8_t, pqc::kSlhDsa192sSigBytes>(sig_k2.data(), sig_k2.size()), true),
                "SLH-DSA-192s cross-key sign invalidates Layer-6 cache cleanly");
        require(pqc::slh_dsa_shake_192s_verify(
                    kp2.pk, msg,
                    std::span<const std::uint8_t, pqc::kSlhDsa192sSigBytes>(sig_k2.data(), sig_k2.size()), {}, true),
                "SLH-DSA-192s verifies cross-key signature");
        require(!pqc::slh_dsa_shake_192s_verify(
                    kp1.pk, msg,
                    std::span<const std::uint8_t, pqc::kSlhDsa192sSigBytes>(sig_k2.data(), sig_k2.size()), {}, true),
                "SLH-DSA-192s rejects mismatched public key");
    }

    // 2. ML-KEM-768 2-way Decaps (H(ek) + J(z||ct)) implicit rejection & tampered-ek fail-closed check
    {
        std::array<std::uint8_t, 32> d{}, z{}, m{};
        d.fill(0x91u); z.fill(0xA2u); m.fill(0xB3u);
        auto kp = pqc::ml_kem_768_keygen_internal(d, z);
        auto enc = pqc::ml_kem_768_encaps_internal(kp.ek, m);
        require(enc.has_value(), "ML-KEM-768 fused validate+decode encaps succeeds");

        std::array<std::uint8_t, pqc::kMlKem768SsBytes> ss_ok{}, ss_bad_ct{};
        require(pqc::ml_kem_768_decaps_internal(kp.dk.cspan(), enc->ct, ss_ok) &&
                sec::ct_equal(enc->ss.cspan(), ss_ok),
                "ML-KEM-768 2-way batched Decaps matches Encaps shared secret");

        auto bad_ct = enc->ct;
        bad_ct[512] ^= 0x80u;
        require(pqc::ml_kem_768_decaps_internal(kp.dk.cspan(), bad_ct, ss_bad_ct),
                "ML-KEM-768 tampered ct triggers implicit rejection");
        std::vector<std::uint8_t> zct(32 + bad_ct.size());
        std::memcpy(zct.data(), z.data(), 32);
        std::memcpy(zct.data() + 32, bad_ct.data(), bad_ct.size());
        std::array<std::uint8_t, 32> expected_kbar{};
        pqc::shake256(zct, expected_kbar);
        require(sec::ct_equal(ss_bad_ct, expected_kbar),
                "ML-KEM-768 2-way batched J(z||ct) matches reference SHAKE256(z||ct) bit-exact");

        std::array<std::uint8_t, pqc::kMlKem768DkBytes> bad_dk{};
        std::memcpy(bad_dk.data(), kp.dk.data(), bad_dk.size());
        bad_dk[1152] ^= 0x01u; // corrupt embedded ek -> H(ek) mismatch!
        std::array<std::uint8_t, pqc::kMlKem768SsBytes> ss_bad_dk{};
        require(!pqc::ml_kem_768_decaps_internal(bad_dk, enc->ct, ss_bad_dk),
                "ML-KEM-768 Decaps fails closed on corrupted embedded ek");
    }

    // 3. ML-DSA-65 speculative y[4]+y_next[0] pairing, verify_after_sign & short/long mu paths
    {
        std::array<std::uint8_t, pqc::kMlDsa65SeedBytes> seed{};
        seed.fill(0x7Du);
        pqc::MlDsa65SigningContext sctx;
        require(sctx.init_from_seed(seed), "ML-DSA-65 signing ctx init");
        pqc::MlDsa65VerifyContext vctx;
        require(vctx.init_from_pk(sctx.public_key()), "ML-DSA-65 verify ctx init");

        for (const std::size_t mlen : {std::size_t{0}, std::size_t{63}, std::size_t{384}, std::size_t{1024}}) {
            std::vector<std::uint8_t> msg(mlen, 0x5Au);
            std::array<std::uint8_t, pqc::kMlDsa65SigBytes> sig{};
            require(sctx.sign_hedged(msg, sig, as_bytes("ctx:p38"), true),
                    "ML-DSA-65 sign_hedged(verify_after_sign=true) succeeds across short/long messages");
            require(vctx.verify(msg, sig, as_bytes("ctx:p38"), true),
                    "ML-DSA-65 verify succeeds with contiguous ch_buf and mu");
        }
    }
    std::cout << "  [PASS] Phase 38 SLH-DSA Unified LPT/Layer6-Cache, ML-KEM 2-Way Decaps & ML-DSA Speculative ExpandMask\n";
}

// Cross the actual traffic-key limit in both directions. Exercise the fixed
// output API at the boundary where a burst needs an additional control record.
void test_tls13_key_update_soak() {
    using Server = tls::Tls13TcpServer;
    tls::TlsTcpServerConfig scfg{};
    scfg.identity = std::make_shared<crypto::TlsIdentity>(tls::generate_self_signed_mldsa65_identity("localhost"));
    scfg.supported_alpns = {"h2"};
    tls::TlsTcpClientConfig ccfg{};
    ccfg.sni = "localhost";
    ccfg.alpns = {"h2"};
    ccfg.verify_peer = true;
    ccfg.verify_hostname = true;
    ccfg.trust_roots_der = {scfg.identity->cert_chain_der.front()};
    Server server(scfg);
    tls::Tls13TcpClient client(ccfg);
    std::vector<std::uint8_t> c2s, s2c, client_text;
    std::string server_text;
    client.start(c2s);
    for (int i = 0; i < 8 && !server.is_complete(); ++i) {
        require(server.feed_encrypted(c2s, server_text, s2c), "TLS rotation server handshake");
        c2s.clear();
        require(client.feed_encrypted(s2c, client_text, c2s), "TLS rotation client handshake");
        s2c.clear();
    }
    require(client.is_complete() && server.is_complete() && client.take_received_ticket().has_value(),
            "One NewSessionTicket uses the first server application nonce");

    constexpr std::size_t limit = 1u << 23;
    std::array<std::uint8_t, 1> byte{};
    const std::array parts{std::span<const std::uint8_t>(byte)};
    std::array<std::uint8_t, 1 + Server::kRecordOverhead> wire;
    for (std::size_t i = 0; i < limit - 2; ++i) {
        byte[0] = static_cast<std::uint8_t>(i * 17);
        client_text.clear();
        if (server.encrypt_app_data_into(parts, wire.data(), wire.size()) != wire.size() ||
            !client.feed_encrypted(wire, client_text, c2s) || client_text.size() != 1 || client_text[0] != byte[0]) {
            require(false, "TCP TLS record lost before automatic rotation");
        }
    }
    std::vector<std::uint8_t> payload(Server::kMaxRecordPlaintext + 1, 0x3a);
    const std::array batch{std::span<const std::uint8_t>(payload)};
    s2c.assign(payload.size() + 2 * Server::kRecordOverhead + Server::kKeyUpdateWireBytes, 0xaa);
    require(server.encrypt_app_data_burst(batch, std::span(s2c).first(s2c.size() - 1)) == 0 &&
            std::ranges::all_of(s2c, [](auto v) { return v == 0xaa; }),
            "Short TLS burst cannot consume a traffic key or write a partial KeyUpdate");
    client_text.clear();
    require(server.encrypt_app_data_burst(batch, s2c) == s2c.size() &&
            client.feed_encrypted(std::span(s2c).first(11), client_text, c2s) && client_text.empty() &&
            client.feed_encrypted(std::span(s2c).subspan(11), client_text, c2s) && client_text == payload,
            "Split KeyUpdate precedes the full two-record burst");
    s2c.clear();
    for (std::size_t i = 0; i <= limit; ++i) {
        c2s.clear();
        server_text.clear();
        byte[0] = static_cast<std::uint8_t>(i * 31);
        client.encrypt_app_data(byte, c2s);
        const auto expected = wire.size() + (i == limit ? Server::kKeyUpdateWireBytes : 0);
        if (c2s.size() != expected || !server.feed_encrypted(c2s, server_text, s2c) ||
            server_text.size() != 1 || static_cast<std::uint8_t>(server_text[0]) != byte[0]) {
            require(false, "Vector-backed TLS key rotation changed application data");
        }
    }
    require(s2c.empty(), "An unrequested update does not create a reply loop");
}

void test_phase43_tls13_psk_resumption() {
    auto mldsa_id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("resume.fsus.test"));

    auto run_handshake = [&](bool srv_pq_only, bool cli_pq_only,
                             std::optional<tls::Tls13SessionTicket> ticket,
                             bool tamper_binder,
                             std::size_t& out_server_flight_bytes,
                             bool& out_srv_resumed,
                             bool& out_cli_resumed,
                             std::optional<tls::Tls13SessionTicket>& out_next_ticket) -> bool {
        tls::TlsTcpServerConfig scfg{};
        scfg.identity = mldsa_id;
        scfg.supported_alpns = {"h2", "http/1.1"};
        scfg.pq_only = srv_pq_only;

        tls::TlsTcpClientConfig ccfg{};
        ccfg.sni = "resume.fsus.test";
        ccfg.alpns = {"h2", "http/1.1"};
        ccfg.pq_only = cli_pq_only;
        ccfg.verify_peer = true;
        ccfg.verify_hostname = true;
        ccfg.trust_roots_der = {mldsa_id->cert_chain_der[0]};
        ccfg.resumption_ticket = std::move(ticket);

        tls::Tls13TcpServer srv(scfg);
        tls::Tls13TcpClient cli(ccfg);
        std::vector<std::uint8_t> c2s, s2c, cli_plain;
        std::string srv_plain;
        cli.start(c2s);
        if (tamper_binder && !c2s.empty()) {
            c2s.back() ^= 0x01u; // Flip 1 bit in PSK binder at very end of ClientHello
        }

        out_server_flight_bytes = 0;
        for (int round = 0; round < 8 && !(srv.is_complete() && cli.is_complete()); ++round) {
            if (!c2s.empty()) {
                std::vector<std::uint8_t> out;
                if (!srv.feed_encrypted(c2s, srv_plain, out)) return false;
                if (round == 0) out_server_flight_bytes = out.size();
                c2s.clear();
                s2c.insert(s2c.end(), out.begin(), out.end());
            }
            if (!s2c.empty()) {
                std::vector<std::uint8_t> out;
                if (!cli.feed_encrypted(s2c, cli_plain, out)) return false;
                s2c.clear();
                c2s.insert(c2s.end(), out.begin(), out.end());
            }
        }
        // Drain any remaining post-handshake NewSessionTicket from server -> client
        if (!s2c.empty()) {
            std::vector<std::uint8_t> out;
            if (!cli.feed_encrypted(s2c, cli_plain, out)) return false;
            s2c.clear();
        }
        if (!srv.is_complete() || !cli.is_complete()) return false;
        require(srv.is_pq_kex() && cli.is_pq_kex() &&
                srv.negotiated_alpn() == "h2" && cli.negotiated_alpn() == "h2",
                "PQ-TLS 1.3 PSK/full handshake preserves fresh X25519MLKEM768 KEX and ALPN h2");

        // Verify bidirectional encrypted app data works bit-exact
        c2s.clear();
        cli.encrypt_app_data(as_bytes("PING_PSK_43"), c2s);
        std::vector<std::uint8_t> ack;
        require(srv.feed_encrypted(c2s, srv_plain, ack) && srv_plain == "PING_PSK_43",
                "Server decrypted app data on PQ-TLS 1.3 connection");
        s2c.clear();
        srv.encrypt_app_data(as_bytes("PONG_PSK_43"), s2c);
        cli_plain.clear();
        require(cli.feed_encrypted(s2c, cli_plain, ack) &&
                std::string_view(reinterpret_cast<const char*>(cli_plain.data()), cli_plain.size()) == "PONG_PSK_43",
                "Client decrypted app data on PQ-TLS 1.3 connection");

        out_srv_resumed = srv.resumed_psk();
        out_cli_resumed = cli.resumed_psk();
        out_next_ticket = cli.take_received_ticket();
        return true;
    };

    // 1. Full handshake mints stateless AEAD NewSessionTicket
    std::size_t full_flight_bytes = 0;
    bool srv_res1 = false, cli_res1 = false;
    std::optional<tls::Tls13SessionTicket> ticket1;
    require(run_handshake(true, true, std::nullopt, false, full_flight_bytes, srv_res1, cli_res1, ticket1),
            "Initial full PQ-TLS 1.3 handshake succeeds");
    require(!srv_res1 && !cli_res1 && ticket1.has_value() && !ticket1->ticket.empty() && ticket1->psk_len == 48,
            "Initial full handshake emits AES-256-GCM stateless NewSessionTicket with 48-byte SHA-384 PSK");

    // 2. Resumed handshake via psk_dhe_ke skips ML-DSA-65 Certificate + CertificateVerify!
    std::size_t resumed_flight_bytes = 0;
    bool srv_res2 = false, cli_res2 = false;
    std::optional<tls::Tls13SessionTicket> ticket2;
    require(run_handshake(true, true, *ticket1, false, resumed_flight_bytes, srv_res2, cli_res2, ticket2),
            "Resumed PQ-TLS 1.3 psk_dhe_ke handshake succeeds");
    require(srv_res2 && cli_res2 && ticket2.has_value() &&
            resumed_flight_bytes + 5000 < full_flight_bytes,
            "Resumed PQ-TLS 1.3 skips ML-DSA-65 Certificate+CertificateVerify (>5 KiB smaller flight) and mints rotated ticket");

    // 3. Tampered PSK binder MUST fail closed with decrypt_error alert (RFC 8446 §4.2.11.2)!
    {
        std::size_t dummy_sz = 0;
        bool sr = false, cr = false;
        std::optional<tls::Tls13SessionTicket> dummy_tkt;
        require(!run_handshake(true, true, *ticket2, true, dummy_sz, sr, cr, dummy_tkt),
                "Server fails closed when PSK binder is tampered by 1 bit");
    }

    // 4. Corrupted ticket bytes gracefully fall back to full ML-DSA-65 authenticated handshake!
    {
        auto bad_tkt = *ticket2;
        bad_tkt.ticket[bad_tkt.ticket.size() / 2] ^= 0xFFu;
        std::size_t fb_sz = 0;
        bool sr = false, cr = false;
        std::optional<tls::Tls13SessionTicket> next_tkt;
        require(run_handshake(true, true, bad_tkt, false, fb_sz, sr, cr, next_tkt) && !sr && !cr,
                "Corrupted ticket falls back cleanly to full authenticated handshake");
    }

    // 5. pq_only policy isolation: ticket minted on non-pq_only server MUST NOT resume on pq_only=true server!
    {
        std::size_t sz1 = 0, sz2 = 0;
        bool sr1 = false, cr1 = false, sr2 = false, cr2 = false;
        std::optional<tls::Tls13SessionTicket> non_pq_tkt, next_tkt;
        require(run_handshake(false, false, std::nullopt, false, sz1, sr1, cr1, non_pq_tkt) && non_pq_tkt.has_value(),
                "Non-pq_only full handshake mints ticket");
        require(run_handshake(true, true, *non_pq_tkt, false, sz2, sr2, cr2, next_tkt) && !sr2 && !cr2,
                "pq_only=true server rejects non-pq_only ticket and falls back to full PQ handshake");
    }

    std::cout << "  [PASS] Phase 43 TLS 1.3 Incremental Transcript & Stateless AEAD PSK (psk_dhe_ke) Resumption (full="
              << full_flight_bytes << "B vs resumed=" << resumed_flight_bytes << "B)\n";
}

const fsus::test::Registrar reg_aes_gcm{"crypto", "aes_gcm_boundaries", fsus::test::Tier::Fast, test_aes_gcm_boundaries};
const fsus::test::Registrar reg_pqc_post{"pqc", "post_and_acvp_kats", fsus::test::Tier::Fast, test_pqc_post_and_acvp_kats};
const fsus::test::Registrar reg_pqc_life{"pqc", "mlkem768_mldsa65_slhdsa_lifecycle", fsus::test::Tier::Fast, test_pqc_mlkem768_and_mldsa65_lifecycle};
const fsus::test::Registrar reg_pqc_sec{"pqc", "secure_mem_drbg_envelope_v3", fsus::test::Tier::Fast, test_pqc_secure_mem_drbg_and_envelope_v3};
const fsus::test::Registrar reg_pqc_ct{"pqc", "dudect_constant_time", fsus::test::Tier::Fast, test_pqc_dudect_constant_time};
const fsus::test::Registrar reg_pqc_hsm{"pqc", "pkcs11_hsm_and_keystore", fsus::test::Tier::Fast, test_pqc_pkcs11_hsm_and_keystore};
const fsus::test::Registrar reg_tls_key_soak{"pqc", "tls13_key_update_soak", fsus::test::Tier::Soak, test_tls13_key_update_soak};
const fsus::test::Registrar reg_pqc_tls{"pqc", "tls13_tcp_and_x509", fsus::test::Tier::Fast, test_pqc_tls13_tcp_and_x509};
const fsus::test::Registrar reg_pqc_webauthn{"pqc", "webauthn_cose_mldsa65", fsus::test::Tier::Fast, test_pqc_webauthn_cose_mldsa65};
const fsus::test::Registrar reg_pqc_p30{"pqc", "phase30_flat_lru_and_key_zeroization", fsus::test::Tier::Fast, test_phase30_flat_lru_and_key_zeroization};
const fsus::test::Registrar reg_pqc_p31{"pqc", "phase31_pqc_asm_and_stitched_siv", fsus::test::Tier::Fast, test_phase31_pqc_asm_and_stitched_siv};
const fsus::test::Registrar reg_pqc_p38{"pqc", "phase38_slh_kem_dsa_parity", fsus::test::Tier::Fast, test_phase38_slh_kem_dsa_parity};
const fsus::test::Registrar reg_pqc_p43{"pqc", "phase43_tls13_psk_resumption", fsus::test::Tier::Fast, test_phase43_tls13_psk_resumption};

} // namespace
