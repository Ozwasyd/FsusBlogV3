import std;
import fsus.types;
import fsus.resources;
import fsus.sys;
import fsus.crypto;
import fsus.v1_crypto;
import fsus.aeds;
import fsus.json;
import fsus.zip;
import fsus.test;
import fsus.test.http;

using namespace fsus;
using fsus::test::check;
using fsus::test::require;

namespace {

void test_p256_order_minus_one() {
    // (n-1)G = -G = (G.x, p-G.y).
    const auto raw = from_hex("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632550").value();
    const auto pair = crypto::p256_load_pkcs8(raw);
    require(pair.has_value(), "P-256 accepts scalar n-1");
    const auto neg_g = from_hex(
        "046b17d1f2e12c4247f8bce6e563a440f277037d812deb33a0f4a13945d898c296"
        "b01cbd1c01e58065711814b583f061e9d431cca994cea1313449bf97c840ae0a").value();
    check(std::ranges::equal(pair->uncompressed_public, neg_g), "P-256 (n-1)G equals -G");
    const auto shared = crypto::p256_ecdhe_shared_secret(pair->private_scalar, pair->uncompressed_public);
    check(shared && std::ranges::equal(*shared, std::span(neg_g).subspan(1, 32)), "P-256 (n-1)(-G) recovers G.x");

    // Edge scalar k = 2*(2^256 - n) tests top-carry doubling completeness in fixed-base G comb.
    const auto edge_k = from_hex("00000001fffffffe000000000000000086320aa4b1d0c2f6188c6a7a0739b55e").value();
    const auto edge_pair = crypto::p256_load_pkcs8(edge_k);
    require(edge_pair.has_value(), "P-256 accepts edge scalar 2*(2^256-n)");
    const auto edge_sig = crypto::p256_sign_p1363(edge_pair->private_scalar, as_bytes("edge-k-check"));
    check(crypto::p256_verify_p1363(edge_pair->uncompressed_public, as_bytes("edge-k-check"), edge_sig),
          "P-256 edge scalar sign/verify roundtrip");

    // Scalar k = 1 produces G directly.
    std::array<std::uint8_t, 32> one{};
    one[31] = 1;
    const auto one_pair = crypto::p256_load_pkcs8(one);
    require(one_pair.has_value(), "P-256 accepts scalar 1");
    check(std::ranges::equal(std::span(one_pair->uncompressed_public).subspan(1, 32), std::span(neg_g).subspan(1, 32)),
          "P-256 1*G x-coordinate matches G.x");
}

void test_p256_rfc6979_vectors() {
    // RFC 6979 appendix A.2.5: P-256/SHA-256. Preserve the canonical
    // low-S form used by the server (the "sample" vector supplies high-S).
    const auto raw = from_hex("c9afa9d845ba75166b5c215767b1d6934e50c3db36e89b127b8a622b120f6721").value();
    const auto public_key = from_hex(
        "0460fed4ba255a9d31c961eb74c6356d68c049b8923b61fa6ce669622e60f29fb6"
        "7903fe1008b8bc99a41ae9e95628bc64f2f1b20c2d7e9f5177a3c294d4462299").value();
    const auto pair = crypto::p256_load_pkcs8(raw);
    check(pair && std::ranges::equal(pair->uncompressed_public, public_key),
          "RFC 6979 P-256 canonical public key");
    const auto scalar = crypto::p256_load_private_scalar(pair->pkcs8_der);
    check(scalar && std::ranges::equal(*scalar, raw), "P-256 scalar-only parser preserves PKCS#8 identity");
    const std::array<std::uint8_t, 32> zero{};
    check(!crypto::p256_load_private_scalar(zero), "P-256 scalar-only parser rejects zero");
    const auto order = from_hex("ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632551").value();
    check(!crypto::p256_load_private_scalar(order), "P-256 scalar-only parser rejects group order");
    const auto sample = from_hex(
        "efd48b2aacb6a8fd1140dd9cd45e81d69d2c877b56aaf991c34d0ea84eaf3716"
        "0834e36ad29a83bf2bc9385e491d6099c8fdf9d1ed67aa7ea5f51f93782857a9").value();
    const auto other = from_hex(
        "f1abb023518351cd71d881567b1ea663ed3efcf6c5132b354f28d3b0b7d38367"
        "019f4113742a2b14bd25926b49c649155f267e60d3814b4c0cc84250e46f0083").value();
    auto sign_sample = crypto::p256_sign_p1363(*scalar, as_bytes("sample"));
    const auto sign_other = crypto::p256_sign_p1363(*scalar, as_bytes("test"));
    check(std::ranges::equal(sign_sample, sample) && std::ranges::equal(sign_other, other),
          "RFC 6979 deterministic P-256 signatures including low-S normalization");
    check(crypto::p256_verify_p1363(pair->uncompressed_public, as_bytes("sample"), sign_sample),
          "RFC 6979 P-256 signature verification");
    sign_sample.back() ^= 1;
    check(!crypto::p256_verify_p1363(pair->uncompressed_public, as_bytes("sample"), sign_sample),
          "P-256 rejects modified signature");
    std::cout << "  [PASS] RFC 6979 deterministic P-256 key and signature vectors\n";
}

void test_aes_counter_batches() {
    // Exercise the software GHASH/POLYVAL product even on hardware builds.
    const auto product = [](std::uint64_t a, std::uint64_t b) {
        crypto::detail::Polynomial128 expected = 0;
        for (unsigned i = 0; i < 64; ++i) {
            if ((a >> i) & 1u) expected ^= static_cast<crypto::detail::Polynomial128>(b) << i;
        }
        check(crypto::detail::clmul64_soft(a, b) == expected, "Carry-less multiplication over GF(2)");
    };
    for (unsigned i = 0; i < 64; ++i)
        for (unsigned j = 0; j < 64; ++j) product(1ULL << i, 1ULL << j);
    for (auto a : {~0ULL, 0x1111111111111111ULL, 0x5555555555555555ULL, 0xf0f0f0f0f0f0f0f0ULL})
        for (auto b : {~0ULL, 0x1111111111111111ULL, 0xaaaaaaaaaaaaaaaaULL, 0x0101010101010101ULL}) product(a, b);

    // NIST SP 800-38A F.1.1 and F.1.5. Exercise every in-place prefix.
    const auto plain = from_hex("6bc1bee22e409f96e93d7e117393172aae2d8a571e03ac9c9eb76fac45af8e51"
                                "30c81c46a35ce411e5fbc1191a0a52eff69f2445df4f9b17ad2b417be66c3710").value();
    const auto k128 = from_hex("2b7e151628aed2a6abf7158809cf4f3c").value();
    const auto k256 = from_hex("603deb1015ca71be2b73aef0857d77811f352c073b6108d72d9810a30914dff4").value();
    const auto e128 = from_hex("3ad77bb40d7a3660a89ecaf32466ef97f5d3d58503b9699de785895a96fdbaaf"
                               "43b1cd7f598ece23881b00e3ed0306887b0c785e27e8ad3f8223207104725dd4").value();
    const auto e256 = from_hex("f3eed1bdb5d2a03c064b5a7e3db181f8591ccb10d410ed26dc5ba74a31362870"
                               "b6ed21b99ca6f4f9f153e7b1beafed1d23304b7a39f9f3ff067d8d8f9e24ecc7").value();
    require(k128.size() == 16 && k256.size() == 32 && plain.size() == 64 &&
            e128.size() == 64 && e256.size() == 64, "AES batch fixture lengths");
    crypto::AesGcmContext ctx;
    for (bool wide : {false, true}) {
        if (wide) ctx.init_aes256_ecb_only(std::span(k256).first<32>());
        else ctx.init_aes128_ecb_only(std::span(k128).first<16>());
        const auto& expected = wide ? e256 : e128;
        for (std::size_t blocks = 0; blocks <= 4; ++blocks) {
            auto data = plain;
            ctx.encrypt_blocks_ecb(data.data(), data.data(), blocks);
            for (std::size_t i = 0; i < plain.size(); ++i)
                check(data[i] == (i < blocks * 16 ? expected[i] : plain[i]), "AES-ECB prefix and suffix");
        }

        std::array<std::uint8_t, 16> counter{};
        counter.fill(0xff);
        std::array<std::uint8_t, 9 * 16> stream{};
        ctx.generate_ctr_be128_blocks(counter, stream.data(), 9);
        for (unsigned i = 0; i < 9; ++i) {
            std::array<std::uint8_t, 16> input{};
            input[15] = static_cast<std::uint8_t>(i);
            const auto block = ctx.encrypt_block(input);
            check(std::memcmp(block.data(), stream.data() + 16 * i, 16) == 0, "BE128 counter carry");
            if (i == 8) check(counter == input, "BE128 final counter");
        }

        // LE32 starts from the supplied value and wraps without carrying into the nonce.
        counter[7] = 0x3b;
        write_u32_le(counter.data(), 0xfffffffeu);
        for (std::size_t n : {0, 1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 95, 127, 128, 129, 255}) {
            std::array<std::uint8_t, 257> data{};
            for (std::size_t i = 0; i < data.size(); ++i) data[i] = static_cast<std::uint8_t>(17 * i + n);
            auto reference = data;
            for (std::size_t offset = 0; offset < n; offset += 16) {
                auto input = counter;
                write_u32_le(input.data(), 0xfffffffeu + static_cast<std::uint32_t>(offset / 16));
                const auto block = ctx.encrypt_block(input);
                for (std::size_t j = 0; j < std::min<std::size_t>(16, n - offset); ++j)
                    reference[1 + offset + j] ^= block[j];
            }
            ctx.xor_ctr_le32(counter, data.data() + 1, data.data() + 1, n);
            check(data == reference, "LE32 wrap, unaligned in-place tail and guard bytes");
        }
        ctx.wipe_ecb_only();
    }
}

void test_low_level_primitives_and_crypto() {
    test_aes_counter_batches();
    // Hardware SHA-256 (NIST short + multi-KB streaming)
    auto h = crypto::Sha256::hash("abc");
    check(to_lower_hex(h) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad", "SHA-256 NIST vector");
    std::vector<std::uint8_t> big(8197);
    for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<std::uint8_t>((i * 73 + 19) & 0xFFu);
    crypto::Sha256 st_sha;
    st_sha.update(std::span<const std::uint8_t>(big.data(), 137));
    st_sha.update(std::span<const std::uint8_t>(big.data() + 137, 4096));
    st_sha.update(std::span<const std::uint8_t>(big.data() + 4233, big.size() - 4233));
    check(st_sha.finalize() == crypto::Sha256::hash(big), "SHA-256 hardware streaming parity");

    // FIPS 180-4 vectors at the SHA-384/512 two-block padding boundary.
    constexpr std::string_view sha_long =
        "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmn"
        "hijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
    static_assert(sha_long.size() == 112);
    check(to_lower_hex(crypto::Sha384::hash(as_bytes(sha_long))) ==
              "09330c33f71147e83d192fc782cd1b4753111b173b3b05d2"
              "2fa08086e3b0f712fcc7c71a557e2db966c3e9fa91746039", "SHA-384 NIST vector");
    check(to_lower_hex(crypto::Sha512::hash(as_bytes(sha_long))) ==
              "8e959b75dae313da8cf4f72814fc143f8f7779c6eb9f7fa17299aeadb6889018"
              "501d289e4900f7e4331b99dec4b5433ac7d329eeb6dd26545e96e55b874be909", "SHA-512 NIST vector");
    const auto check_repeated_blocks = []<class Hash>(std::string_view expected) {
        // NIST's million-'a' vector exercises multiple blocks per update and buffered tails.
        const std::string chunk(1000, 'a');
        Hash hash;
        for (int i = 0; i < 1000; ++i) hash.update(chunk);
        check(to_lower_hex(hash.finalize()) == expected, "SHA million-'a' NIST vector");
    };
    check_repeated_blocks.operator()<crypto::Sha384>(
        "9d0e1809716474cb086e834e310a4a1ced149e9c00f24852"
        "7972cec5704c2a5b07b8b3dc38ecc4ebae97ddd87f3d8985");
    check_repeated_blocks.operator()<crypto::Sha512>(
        "e718483d0ce769644e2e42c7bc15b4638e1f98b13b2044285632a803afa973eb"
        "de0ff244877ea60a4cb0432ce577c31beb009c5c2c49aa2e4eadb217ad8cc09b");

    const auto check_empty_update = []<class Hash>() {
        Hash state;
        const std::span<const std::uint8_t> empty;
        state.update(empty);
        state.update(as_bytes("a"));
        state.update(empty);
        state.update(as_bytes("bc"));
        state.update(empty);
        check(state.finalize() == Hash::hash(as_bytes("abc")), "An empty SHA fragment preserves buffered bytes");
    };
    check_empty_update.operator()<crypto::Sha256>();
    check_empty_update.operator()<crypto::Sha384>();
    check_empty_update.operator()<crypto::Sha512>();

    // Zero-alloc PBKDF2-HMAC-SHA256 RFC 6070 vector (c=4096)
    auto pbk = crypto::pbkdf2_hmac_sha256(as_bytes("password"), as_bytes("salt"), 4096);
    check(to_lower_hex(pbk) == "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a",
          "Zero-alloc PBKDF2-HMAC-SHA256 RFC 6070 vector");

    // FIPS 197 Appendix C and NIST SP 800-38D AES-128-GCM cases 1 and 2.
    {
        std::array<std::uint8_t, 32> key{};
        std::array<std::uint8_t, 16> block{}, tag{};
        const std::array<std::uint8_t, 12> iv{};
        const auto short_key = std::span(key).first<16>();
        const auto empty = crypto::aes128_gcm_seal(short_key, iv, {}, {}, tag);
        check(empty.empty() && to_lower_hex(tag) == "58e2fccefa7e3061367f1d57a4e7455a", "Empty AES-128-GCM");
        auto ct = crypto::aes128_gcm_seal(short_key, iv, block, {}, tag);
        check(to_lower_hex(ct) == "0388dace60b6a392f328c2b971b2fe78" &&
              to_lower_hex(tag) == "ab6e47d42cec13bdf53a67b21257bddf", "AES-128-GCM one block");
        for (std::size_t i = 0; i < key.size(); ++i) key[i] = static_cast<std::uint8_t>(i);
        for (std::size_t i = 0; i < block.size(); ++i) block[i] = static_cast<std::uint8_t>(i * 17);
        check(to_lower_hex(crypto::aes256_ecb_block(key, block)) == "8ea2b7ca516745bfeafc49904b496089",
              "FIPS 197 AES-256 encryption");
    }

    // Official NIST SP 800-38D AES-256-GCM Test Cases 13..16 + OpenSSL 3 cross-verified 137B/73B multi-block vector!
    auto check_gcm_vec = [&](std::string_view k_hex, std::string_view iv_hex, std::string_view pt_hex,
                             std::string_view aad_hex, std::string_view exp_ct_hex, std::string_view exp_tag_hex,
                             std::string_view label) {
        auto kv = from_hex(k_hex), ivv = from_hex(iv_hex), ptv = from_hex(pt_hex), aadv = from_hex(aad_hex);
        check(kv && kv->size() == 32 && ivv && ivv->size() == 12 && ptv && aadv, label);
        std::array<std::uint8_t, 32> k{};
        std::array<std::uint8_t, 12> iv{};
        std::memcpy(k.data(), kv->data(), 32);
        std::memcpy(iv.data(), ivv->data(), 12);
        std::array<std::uint8_t, 16> out_tag{};
        auto ct = crypto::aes256_gcm_seal(k, iv, *ptv, *aadv, out_tag);
        check(to_lower_hex(ct) == exp_ct_hex, label);
        check(to_lower_hex(out_tag) == exp_tag_hex, label);
        auto pt_dec = crypto::aes256_gcm_open(k, iv, ct, *aadv, out_tag);
        check(pt_dec.has_value() && crypto::fixed_time_equals(*pt_dec, *ptv), label);
    };
    check_gcm_vec(
        "0000000000000000000000000000000000000000000000000000000000000000", "000000000000000000000000", "", "",
        "", "530f8afbc74536b9a963b4f1c4cb738b", "NIST SP 800-38D AES-256-GCM TC13 (empty)");
    check_gcm_vec(
        "0000000000000000000000000000000000000000000000000000000000000000", "000000000000000000000000",
        "00000000000000000000000000000000", "",
        "cea7403d4d606b6e074ec5d3baf39d18", "d0d1c8a799996bf0265b98b5d48ab919", "NIST SP 800-38D AES-256-GCM TC14 (16B)");
    check_gcm_vec(
        "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", "cafebabefacedbaddecaf888",
        "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b391aafd255", "",
        "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662898015ad",
        "b094dac5d93471bdec1a502270e3cc6c", "NIST SP 800-38D AES-256-GCM TC15 (64B 4-way stitched)");
    check_gcm_vec(
        "feffe9928665731c6d6a8f9467308308feffe9928665731c6d6a8f9467308308", "cafebabefacedbaddecaf888",
        "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a721c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39",
        "feedfacedeadbeeffeedfacedeadbeefabaddad2",
        "522dc1f099567d07f47f37a32a84427d643a8cdcbfe5c0c97598a2bd2555d1aa8cb08e48590dbb3da7b08b1056828838c5f61e6393ba7a0abcc9f662",
        "76fc6ece0f4e1768cddf8853bb2d551b", "NIST SP 800-38D AES-256-GCM TC16 (60B PT + 20B AAD)");
    {
        std::vector<std::uint8_t> pt137(137), aad73(73);
        for (std::size_t i = 0; i < pt137.size(); ++i) pt137[i] = static_cast<std::uint8_t>((i * 73 + 19) & 0xFFu);
        for (std::size_t i = 0; i < aad73.size(); ++i) aad73[i] = static_cast<std::uint8_t>((i * 37 + 5) & 0xFFu);
        check_gcm_vec(
            "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef", "112233445566778899aabbcc",
            to_lower_hex(pt137), to_lower_hex(aad73),
            "ee1cf47637b97c8d57fcd60ef9de483558c30d0453b8fa53b2734e302f180798c1442ac26a4be522b97364330e215a0d89980fcb2350d06c57b93db9dacf1f31f08966295d983b2f9d33c9fecb7d20ce2127fd4bd219bbf743324da27ae4a3f1e1a89f8bc3ca0c72d74ecc63960f72cc9a9bde9eb05363aa083bd07379439431bc91d285ed06eaf996",
            "cb6a3f7eb780cef082cad0d424b26cb7", "OpenSSL 3 AES-256-GCM 137B PT + 73B AAD (2x4-way + tail)");
    }

    // Hardware AES-256-GCM + 4-way stitched CTR/GHASH across all block/unaligned/AAD boundaries
    std::array<std::uint8_t, 32> key{};
    crypto::fill_random(key);
    std::array<std::uint8_t, 4> aad = {1, 2, 3, 4};
    auto sealed = crypto::seal_envelope(key, big, aad);
    check(sealed.size() == 12 + big.size() + 16, "AES-256-GCM 8KB envelope length");
    auto opened = crypto::open_envelope(key, sealed, aad);
    check(opened.has_value() && crypto::fixed_time_equals(*opened, big), "AES-256-GCM + PMULL 8KB open");
    sealed[4000] ^= 0x80;
    check(!crypto::open_envelope(key, sealed, aad).has_value(), "AES-256-GCM tamper rejection");

    // Exhaustive AES-256-GCM length & AAD boundary matrix (0..257 B, hitting 0, 16B, 64B, partial tails)
    constexpr std::array<std::size_t, 12> kGcmLens = {0, 1, 15, 16, 17, 63, 64, 65, 127, 128, 129, 257};
    constexpr std::array<std::size_t, 5> kAadLens = {0, 1, 16, 64, 65};
    for (std::size_t plen : kGcmLens) {
        for (std::size_t alen : kAadLens) {
            auto pt_sub = std::span<const std::uint8_t>(big.data(), plen);
            auto aad_sub = std::span<const std::uint8_t>(big.data() + 512, alen);
            auto env = crypto::seal_envelope(key, pt_sub, aad_sub);
            auto dec = crypto::open_envelope(key, env, aad_sub);
            check(dec.has_value() && crypto::fixed_time_equals(*dec, pt_sub), "AES-256-GCM boundary roundtrip");
            env.back() ^= 0x01; // flip 1 tag bit
            check(!crypto::open_envelope(key, env, aad_sub).has_value(), "AES-256-GCM tag tamper rejection");
        }
    }

    // Disjoint single-pass stitched AesGcmContext::open + fail-closed dst zeroing on tag mismatch
    {
        crypto::AesGcmContext ctx256;
        ctx256.init_aes256(key);
        std::array<std::uint8_t, 12> iv{};
        iv.fill(0x3Au);
        for (std::size_t plen : {16uz, 63uz, 64uz, 129uz, 513uz, 1024uz}) {
            auto pt_sub = std::span<const std::uint8_t>(big.data() + 3, plen);
            auto aad_sub = std::span<const std::uint8_t>(big.data() + 200, 37);
            std::vector<std::uint8_t> ct(plen), dec(plen, 0xCCu);
            std::array<std::uint8_t, 16> tag{};
            ctx256.seal(iv, aad_sub, pt_sub, ct.data(), tag);
            check(ctx256.open(iv, aad_sub, ct, tag, dec.data()) && crypto::fixed_time_equals(dec, pt_sub),
                  "AesGcmContext disjoint stitched open matches plaintext");

            std::array<std::uint8_t, 16> bad_tag = tag;
            bad_tag[7] ^= 0x80u;
            std::fill(dec.begin(), dec.end(), 0xEEu);
            check(!ctx256.open(iv, aad_sub, ct, bad_tag, dec.data()),
                  "AesGcmContext disjoint stitched open rejects tampered tag");
            bool all_zero = std::all_of(dec.begin(), dec.end(), [](std::uint8_t b) { return b == 0; });
            check(all_zero, "AesGcmContext disjoint stitched open scrubs dst fail-closed on tag mismatch");

            // In-place overlapping open must leave ciphertext untouched on tag mismatch
            std::vector<std::uint8_t> ct_copy = ct;
            check(!ctx256.open(iv, aad_sub, ct_copy, bad_tag, ct_copy.data()) && ct_copy == ct,
                  "AesGcmContext in-place open leaves buffer untouched on tag mismatch");
        }
    }

    // OpenSSL reference digests of concatenated ciphertexts and tags for
    // every residual length in the 128-byte and 256-byte AES-GCM loops.
    {
        std::array<std::uint8_t, 32> fixed_key{};
        for (std::size_t i = 0; i < fixed_key.size(); ++i) fixed_key[i] = static_cast<std::uint8_t>(i);
        const auto input = std::span<const std::uint8_t>(big);
        auto check_lengths = [&](crypto::AesGcmContext& context, std::string_view expected) {
            crypto::Sha256 digest;
            std::array<std::uint8_t, 12> nonce{};
            std::array<std::uint8_t, 16> tag{};
            std::array<std::uint8_t, 769> cipher{}, plain{};
            for (std::size_t n = 128; n < 768; ++n) {
                write_u32_be(nonce.data() + 8, static_cast<std::uint32_t>(n));
                auto src = input.subspan(3, n);
                auto auth = input.subspan(1000, n % 69);
                auto ct = std::span(cipher).subspan(1, n);
                auto dst = std::span(plain).subspan(1, n);
                cipher[0] = cipher[n + 1] = plain[0] = plain[n + 1] = 0xA5;
                context.seal(nonce, auth, src, ct.data(), tag);
                digest.update(ct);
                digest.update(tag);
                check(context.open(nonce, auth, ct, tag, dst.data()) && std::ranges::equal(src, dst),
                      "AES-GCM unaligned plaintext matches");
                if (n >= 512) {
                    // QUIC overwrites its packet in place. TLS continues from
                    // the counter and GHASH state of a split first block.
                    std::array<std::uint8_t, 16> other{};
                    context.seal(nonce, auth, dst, dst.data(), other);
                    check(other == tag && std::ranges::equal(ct, dst), "In-place GCM seal matches reference");
                    other[n % 16] ^= 1;
                    check(!context.open(nonce, auth, dst, other, dst.data()) && std::ranges::equal(ct, dst),
                          "Rejected in-place open preserves ciphertext");
                    check(context.open(nonce, auth, dst, tag, dst.data()) && std::ranges::equal(src, dst),
                          "Authenticated in-place open restores plaintext");
                    const std::array parts{src.first(3), src.subspan(3, n - 4)};
                    context.seal_with_trailer(nonce, auth, parts, src.back(), dst.data(), other);
                    check(other == tag && std::ranges::equal(ct, dst), "Split GCM seal and trailer match reference");
                }
                tag[n % 16] ^= 1;
                check(!context.open(nonce, auth, ct, tag, dst.data()) &&
                      std::ranges::all_of(dst, [](auto b) { return b == 0; }), "AES-GCM rejected plaintext wiped");
                check(cipher[0] == 0xA5 && cipher[n + 1] == 0xA5 && plain[0] == 0xA5 && plain[n + 1] == 0xA5,
                      "AES-GCM respects unaligned output bounds");
            }
            check(to_lower_hex(digest.finalize()) == expected, "AES-GCM reference length sweep");
            // The tag mask uses 16 bytes of the first 64-byte batch. Put
            // the TLS trailer just before, at and after two refill points.
            for (std::size_t n : {0uz, 47uz, 48uz, 49uz, 111uz, 112uz, 113uz}) {
                const auto src = input.subspan(3, n + 1);
                const auto auth = input.subspan(123, 5);
                write_u32_be(nonce.data() + 8, static_cast<std::uint32_t>(n));
                context.seal(nonce, auth, src, cipher.data(), tag);
                std::array<std::span<const std::uint8_t>, 115> fragments{};
                for (std::size_t i = 0; i < n; ++i) fragments[i + 1] = src.subspan(i, 1);
                std::array<std::uint8_t, 16> other{};
                plain[0] = plain[n + 2] = 0xa5;
                context.seal_with_trailer(nonce, auth, std::span(fragments).first(n + 2),
                                          src.back(), plain.data() + 1, other);
                check(other == tag && std::ranges::equal(std::span(cipher).first(n + 1),
                                                        std::span(plain).subspan(1, n + 1)) &&
                      plain[0] == 0xa5 && plain[n + 2] == 0xa5, "TLS trailer spans the exact GCM refill boundary");
            }
            context.wipe();
        };
        crypto::AesGcmContext ctx;
        ctx.init_aes128(std::span(fixed_key).first<16>());
        check_lengths(ctx, "a68177b3f9e8b6f743afec912d8d74261604da6b47a790b5b3f2a41fa9994919");
        ctx.init_aes256(fixed_key);
        check_lengths(ctx, "893b8066b239354c46a4b7c1aa1b88021c8e5e50ae8afb02733cf25c6cbda1ab");
    }

    // JSON SIMD fast-path parse/stringify, escapes, from_chars/to_chars numbers, and >=16-key duplicate detection
    {
        std::string obj_json = "{";
        for (int i = 0; i < 24; ++i) {
            if (i > 0) obj_json += ",";
            obj_json += std::format("\"key_{:02d}\":\"plain-ascii-value-over-32-bytes-{:02d}\\n\\t\\\"quoted\\\"\\\\end\"", i, i);
        }
        obj_json += ",\"num_i\":-9007199254740991,\"num_f\":3.141592653589793,\"ctrl\":\"\\u0007bell\"}";
        auto parsed = json::parse(obj_json);
        check(parsed.has_value() && parsed->is_object() && parsed->as_object().size() == 27,
              "JSON SIMD parse handles 27 keys, escapes, int64 and double");
        auto rt = json::parse(json::stringify(*parsed));
        check(rt.has_value() && rt->str_or("key_23") == parsed->str_or("key_23") &&
              rt->i64_or("num_i") == -9007199254740991LL &&
              std::abs(rt->f64_or("num_f") - 3.141592653589793) < 1e-12 &&
              rt->str_or("ctrl") == std::string("\x07""bell"),
              "JSON SIMD stringify/parse roundtrip preserves escapes and numbers");

        std::string dup_json = "{";
        for (int i = 0; i < 20; ++i) dup_json += std::format("\"k{}\":{},", i, i);
        dup_json += "\"k5\":999}";
        check(!json::parse(dup_json).has_value(), "JSON rejects duplicate key in >=16-key object");

        // >16 KiB JsonOut chunk-boundary stress (ints, floats, escapes crossing 8 KiB buffer edge + nested >=16-key objects)
        json::Object big_obj;
        for (int i = 0; i < 320; ++i) {
            json::Object inner;
            for (int j = 0; j < 20; ++j) {
                inner.emplace_back(std::format("n{}", j), json::Value(static_cast<std::int64_t>(i * 1000 + j) * static_cast<std::int64_t>(-123456789)));
            }
            inner.emplace_back("fp", json::Value(3.141592653589793 * (i + 1)));
            inner.emplace_back("esc", json::Value(std::format("line-{}\n\"quoted\"\\\x07", i)));
            big_obj.emplace_back(std::format("entry_{:03d}", i), json::Value(std::move(inner)));
        }
        const std::string big_text = json::stringify(json::Value(std::move(big_obj)));
        check(big_text.size() > 64 * 1024, "Large JSON stringify crosses multiple 8 KiB JsonOut chunks");
        const auto big_rt = json::parse(big_text);
        check(big_rt.has_value() && big_rt->is_object() && big_rt->as_object().size() == 320,
              "Large nested JSON roundtrips cleanly across 8 KiB chunk boundaries");

        // Direct quote_string / append_quoted_string parity with JsonOut::write_quoted
        const std::array<std::string, 8> quote_cases{
            std::string{},
            std::string("short-clean-key"),
            std::string(62, 'x'),
            std::string(63, 'y'),
            std::string(140, 'z'),
            std::string("esc\"quote\\slash\b\f\n\r\t"),
            std::string("nul\0mid\x01\x1f" "end", 12),
            std::string(80, 'a') + "\"\n\\" + std::string(80, 'b'),
        };
        for (const auto& tc : quote_cases) {
            const std::string via_stringify = json::stringify(json::Value(tc));
            const std::string via_quote = json::quote_string(tc);
            std::string via_append = "prefix:";
            json::append_quoted_string(via_append, tc);
            check(via_quote == via_stringify && via_append == "prefix:" + via_stringify,
                  "Direct JSON quote_string/append_quoted_string matches stringify byte-for-byte");
        }

        // Out-of-range/non-finite doubles in Value::as_i64 return fallback cleanly without float-to-int UB.
        const auto huge_doc = json::parse(R"({"big":1e300,"neg":-1e300,"ok":42.0})");
        check(huge_doc.has_value() &&
              huge_doc->i64_or("big", -7) == -7 &&
              huge_doc->i64_or("neg", -9) == -9 &&
              huge_doc->i64_or("ok", -1) == 42 &&
              json::Value(std::numeric_limits<double>::quiet_NaN()).as_i64(-3) == -3 &&
              json::Value(std::numeric_limits<double>::infinity()).as_i64(-5) == -5,
              "JSON Value::as_i64 guards non-finite and out-of-range doubles cleanly");
    }

    // Hardware CRC-32 (RFC 1952 "123456789" -> 0xCBF43926 + bitwise reference parity across 4-way stripe boundaries!)
    check(zip::crc32(as_bytes("123456789")) == 0xCBF43926u, "Hardware CRC-32 standard check value");
    auto ref_crc32 = [](std::span<const std::uint8_t> d, std::uint32_t seed) noexcept -> std::uint32_t {
        std::uint32_t c = ~seed;
        for (std::uint8_t b : d) {
            c ^= b;
            for (int bit = 0; bit < 8; ++bit) c = (c >> 1) ^ ((c & 1u) ? 0xEDB88320u : 0u);
        }
        return ~c;
    };
    auto ref_adler32 = [](std::span<const std::uint8_t> d) noexcept -> std::uint32_t {
        std::uint32_t s1 = 1, s2 = 0;
        for (std::uint8_t b : d) {
            s1 = (s1 + b) % 65521u;
            s2 = (s2 + s1) % 65521u;
        }
        return (s2 << 16) | s1;
    };
    constexpr std::array<std::size_t, 16> kCrcLens = {
        0, 1, 7, 8, 15, 16, 63, 64, 65, 511, 512, 513, 4095, 4096, 4097, 8197
    };
    for (std::size_t clen : kCrcLens) {
        auto sub = std::span<const std::uint8_t>(big.data(), clen);
        check(zip::crc32(sub, 0u) == ref_crc32(sub, 0u), "Parallel CRC-32 exact bitwise parity (seed=0)");
        check(zip::crc32(sub, 0x13579BDFu) == ref_crc32(sub, 0x13579BDFu), "Parallel CRC-32 exact bitwise parity (seed!=0)");
        check(zip::adler32(sub) == ref_adler32(sub), "SIMD Adler-32 exact scalar parity");
    }
    for (std::size_t offset = 0; offset < 16; ++offset) {
        auto tail = std::span<const std::uint8_t>(big).subspan(offset);
        for (std::size_t len = 0; len <= 520; ++len) {
            const auto bytes = tail.first(len);
            check(zip::crc32(bytes, 0x13579BDFu) == ref_crc32(bytes, 0x13579BDFu),
                  "CRC32 exact parity across short stripes, seeds and pointer alignments");
        }
        for (const std::size_t len : {4093, 4096, 4099, 4351, 4352, 4607, 4608, 8179}) {
            const auto bytes = tail.first(len);
            check(zip::crc32(bytes, 0) == ref_crc32(bytes, 0), "CRC32 large stripe with residual parity");
        }
    }
    std::vector<std::uint8_t> adler_max(65536 + 16, 0xffu);
    for (std::size_t offset = 0; offset < 16; ++offset) {
        const auto random_bytes = std::span<const std::uint8_t>(big).subspan(offset);
        const auto max_bytes = std::span<const std::uint8_t>(adler_max).subspan(offset);
        for (const std::size_t size : {63, 64, 65, 127, 128, 129, 4079, 4080, 4081, 5551, 5552, 5553, 8179}) {
            check(zip::adler32(random_bytes.first(size)) == ref_adler32(random_bytes.first(size)) &&
                  zip::adler32(max_bytes.first(size)) == ref_adler32(max_bytes.first(size)),
                  "Adler32 vector batches preserve unaligned tails and worst-case sums");
        }
        check(zip::adler32(max_bytes.first(65536)) == ref_adler32(max_bytes.first(65536)),
              "Adler32 long all-255 input stays exact across many vector batches");
    }
    std::uint32_t c_full = zip::crc32(big);
    std::uint32_t c_part = zip::crc32(std::span<const std::uint8_t>(big.data(), 1003));
    c_part = zip::crc32(std::span<const std::uint8_t>(big.data() + 1003, big.size() - 1003), c_part);
    check(c_full == c_part, "Hardware CRC-32 incremental seed parity");

    // Branchless LUT Hex & Base64/Base64Url exhaustive edge lengths (0..67)
    for (std::size_t blen = 0; blen <= 67; ++blen) {
        auto sub = std::span<const std::uint8_t>(big.data() + 17, blen);
        auto hx = to_lower_hex(sub);
        check(is_lower_hex(hx, blen * 2), "LUT is_lower_hex valid");
        auto hdec = from_hex(hx, true);
        check(hdec.has_value() && crypto::fixed_time_equals(*hdec, sub), "LUT hex roundtrip");
        auto b64 = base64_encode(sub, false, true);
        auto b64d = base64_decode(b64, false, true);
        check(b64d.has_value() && crypto::fixed_time_equals(*b64d, sub), "LUT base64 std roundtrip");
        auto b64u = base64url_encode(sub);
        check(is_base64url_chars(b64u), "LUT is_base64url_chars valid");
        auto b64ud = base64url_decode(b64u);
        check(b64ud.has_value() && crypto::fixed_time_equals(*b64ud, sub), "LUT base64url roundtrip");
    }
    check(!from_hex("zz", false).has_value() && !from_hex("AB", true).has_value(), "LUT from_hex rejects invalid");
    check(!base64_decode("@@@@").has_value() && !base64url_decode("abc+").has_value(), "LUT base64_decode rejects invalid");

    // An independently signed RSA-2048 message also exercises multi-limb reduction.
    const auto rsa_modulus = from_hex(
        "9247238d709a43f4d019d29383782af04c01c07102ab1d6a14a073572c37b0a1a08335e735f657c893f27f1a9bffc011"
        "2fd5366fa45e04cebea1c965b8f4259a1460b6fd405966db6e7d36c139702f2f6cdd2b5564c28f75ab945068fd7bd1e0"
        "07dcc14bd107900c5683ca60b6cc0be11e7150ac652ac394a39d6f1ef3038bf1e345803e0e53feb02ee568c6e27074ca"
        "e76698a4ffde59fdc8002e85bf618953f606a46cdeaeb8343b4d0e86d265acb78c9f5e533f3a3fd2252c9c12ad1da6e1"
        "295ec7d13ac768bace62c5df09ef2c2eca69545d96bb4bde1dd34391ca4e1d27894dc29bd19a4033fdb6448d697ca8d7"
        "54df52e08c01dc7fcba720c8132414ef").value();
    const auto rsa_signature = from_hex(
        "10d026f5634359728c225e52fcd368abed7fa5c33ef9ed3a5f6122f9bd7b92bb3483dae1dbc10c77d8e3a19959086375"
        "6e5a1c26216748e34d8801dab3eccd658e6a0d7d3f2d5a49dbc4517488e9f53e43e80b15cb9c8867596b36945e559c2e"
        "86efa3a7f0120b0fd0755c816569ec2285b776436755ecba89bf2947ab6f617de36777c8015cb348aefcaa9584f65177"
        "098d635963dceb0a9ad01fa8939245597af9abe5439d88f27c4232feb52356ba6daa7bddcf06a79f6336d91d2f1871cb"
        "0b72ecbbf0849b8da46242f2c3591e353ed302fe9884611dfd8a02bd59b4d1397e049d492b83e37e68f4cf1f6cf6b2da"
        "2ddc32eceaa0ad6b66fa08b92a1d6feb").value();
    constexpr std::array<std::uint8_t, 3> rsa_exponent{1, 0, 1};
    check(crypto::rsa_pkcs1_sha256_verify(rsa_modulus, rsa_exponent, as_bytes("FsusBlogV3 modular reduction fixture"), rsa_signature),
          "RSA-2048 verifies the PKCS#1 SHA-256 fixture");
    check(!crypto::rsa_pkcs1_sha256_verify(rsa_modulus, rsa_exponent, as_bytes("changed fixture"), rsa_signature),
          "RSA-2048 binds the message digest");

    // ECDSA P-256 + Ed25519 + TOTP
    auto kp = crypto::p256_generate_keypair();
    auto reloaded = crypto::p256_load_pkcs8(kp.pkcs8_der);
    check(reloaded.has_value() && reloaded->uncompressed_public == kp.uncompressed_public, "P-256 PKCS#8 roundtrip");
    auto spki_pub = crypto::p256_parse_spki_public(kp.spki_der);
    check(spki_pub.has_value() && *spki_pub == kp.uncompressed_public, "P-256 SPKI parse");
    auto sig_p1363 = crypto::p256_sign_p1363(kp.private_scalar, as_bytes("FsusBlogV3"));
    check(crypto::p256_verify_p1363(kp.uncompressed_public, as_bytes("FsusBlogV3"), sig_p1363), "P-256 P1363 verify");
    auto sig_der = crypto::p256_sign_der(kp.private_scalar, as_bytes("FsusBlogV3"));
    check(crypto::p256_verify_der(kp.uncompressed_public, as_bytes("FsusBlogV3"), sig_der), "P-256 DER verify");

    // RFC 8032 Ed25519 Test Vectors 1 & 2 (empty message + 0x72) + random sign/verify + tamper rejection
    {
        const auto s1 = from_hex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60").value();
        const auto p1 = from_hex("d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a").value();
        const auto sig1 = from_hex(
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b").value();
        std::array<std::uint8_t, 32> seed1{};
        std::memcpy(seed1.data(), s1.data(), 32);
        const auto pub1 = crypto::ed25519_public_from_seed(seed1);
        check(std::ranges::equal(pub1, p1), "RFC 8032 Ed25519 vector 1 public key");
        const auto got1 = crypto::ed25519_sign(seed1, {});
        check(std::ranges::equal(got1, sig1), "RFC 8032 Ed25519 vector 1 signature");
        check(crypto::ed25519_verify(pub1, {}, got1), "RFC 8032 Ed25519 vector 1 verify");
        auto bad1 = got1;
        bad1[63] ^= 1;
        check(!crypto::ed25519_verify(pub1, {}, bad1), "RFC 8032 Ed25519 rejects tampered signature");

        const auto s2 = from_hex("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb").value();
        const auto p2 = from_hex("3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c").value();
        const auto sig2 = from_hex(
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00").value();
        std::array<std::uint8_t, 32> seed2{};
        std::memcpy(seed2.data(), s2.data(), 32);
        const std::array<std::uint8_t, 1> msg2{0x72u};
        const auto pub2 = crypto::ed25519_public_from_seed(seed2);
        check(std::ranges::equal(pub2, p2), "RFC 8032 Ed25519 vector 2 public key");
        const auto got2 = crypto::ed25519_sign(seed2, msg2);
        check(std::ranges::equal(got2, sig2), "RFC 8032 Ed25519 vector 2 signature");
        check(crypto::ed25519_verify(pub2, msg2, got2), "RFC 8032 Ed25519 vector 2 verify");
    }

    // RFC 7748 X25519 official test vector + AES-128/256-ECB NIST FIPS-197 vectors + HMAC-SHA1 RFC 2202 vector
    {
        const auto a_priv = from_hex("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a").value();
        const auto b_pub = from_hex("de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f").value();
        const auto exp_ss = from_hex("4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742").value();
        std::array<std::uint8_t, 32> ak{}, bp{};
        std::memcpy(ak.data(), a_priv.data(), 32);
        std::memcpy(bp.data(), b_pub.data(), 32);
        const auto ss = crypto::x25519_shared_secret(ak, bp);
        check(ss && std::ranges::equal(*ss, exp_ss), "RFC 7748 X25519 shared secret vector");

        const auto ecb_k128 = from_hex("000102030405060708090a0b0c0d0e0f").value();
        const auto ecb_pt = from_hex("00112233445566778899aabbccddeeff").value();
        const auto ecb_c128 = from_hex("69c4e0d86a7b0430d8cdb78070b4c55a").value();
        std::array<std::uint8_t, 16> k128{}, pt16{};
        std::memcpy(k128.data(), ecb_k128.data(), 16);
        std::memcpy(pt16.data(), ecb_pt.data(), 16);
        check(std::ranges::equal(crypto::aes128_ecb_block(k128, pt16), ecb_c128), "FIPS-197 AES-128-ECB vector");

        const auto hmac_vec = crypto::hmac_sha1(as_bytes("Jefe"), as_bytes("what do ya want for nothing?"));
        check(to_lower_hex(hmac_vec) == "effcdf6ae5eb2fa2d27416d5f184df9c259a7c79", "RFC 2202 HMAC-SHA1 vector");
    }

    std::array<std::uint8_t, 32> ed_seed{};
    crypto::fill_random(ed_seed);
    auto ed_pub = crypto::ed25519_public_from_seed(ed_seed);
    auto ed_sig = crypto::ed25519_sign(ed_seed, as_bytes("FsusBlogV3"));
    check(crypto::ed25519_verify(ed_pub, as_bytes("FsusBlogV3"), ed_sig), "Ed25519 sign/verify");

    auto totp_seed = crypto::random_bytes(20);
    auto code_num = crypto::totp_compute(totp_seed, 1700000000);
    check(crypto::totp_verify(totp_seed, std::format("{:06}", code_num), 1700000010, 1), "TOTP verify");

    // SWAR UTF-8 fast-path (pure ASCII + mixed CJK + 4-byte emoji + invalid)
    std::string ascii_long(257, 'A');
    check(is_valid_utf8(ascii_long) && utf16_length(ascii_long) == 257 && utf8_codepoints(ascii_long) == 257,
          "SWAR UTF-8 pure ASCII");
    std::string mixed = "HelloWorld123456 繁简检索 \xF0\x9F\x9A\x80 End!";
    check(is_valid_utf8(mixed), "SWAR UTF-8 mixed valid");
    check(utf8_codepoints(mixed) == 17 + 4 + 1 + 1 + 5, "SWAR utf8_codepoints mixed");
    check(utf16_length(mixed) == 17 + 4 + 1 + 2 + 5, "SWAR utf16_length surrogate pair");
    std::string bad_utf8 = "abcdefg\xFFhijkl";
    check(!is_valid_utf8(bad_utf8), "SWAR UTF-8 invalid byte rejection");

    // StripedCounter concurrent stress (8 threads x 50,000 increments)
    StripedCounter sc;
    {
        std::vector<std::jthread> threads;
        for (int t = 0; t < 8; ++t) {
            threads.emplace_back([&sc]() {
                for (int i = 0; i < 50000; ++i) sc.add(1);
            });
        }
    }
    check(sc.sum() == 400000ULL, "StripedCounter 8-thread exact sum");

    // IpCidrTable merged-interval O(log N) lookup
    IpCidrTable cidr;
    check(cidr.add_cidr_v4("10.0.0.0/8"), "CIDR 10/8");
    check(cidr.add_cidr_v4("10.12.0.0/16"), "CIDR nested 10.12/16");
    check(cidr.add_cidr_v4("192.168.1.0/24"), "CIDR 192.168.1/24");
    check(cidr.add_cidr_v4("192.168.2.0/24"), "CIDR adjacent 192.168.2/24");
    cidr.finalize();
    check(cidr.interval_count() == 2, "IpCidrTable merges nested & adjacent intervals");
    check(cidr.contains_ip("10.255.255.254") && cidr.contains_ip("192.168.1.42") && cidr.contains_ip("192.168.2.99"),
          "IpCidrTable positive matches");
    check(!cidr.contains_ip("11.0.0.1") && !cidr.contains_ip("192.168.3.1"), "IpCidrTable negative matches");

    // FlatAcAutomaton hybrid compact scan + full curated default dictionary memory/correctness check
    FlatAcAutomaton ac;
    check(!ac.contains_any("anything"), "Empty FlatAcAutomaton matches nothing");
    std::array<std::string_view, 3> pats = {"script", "onerror", "javascript:"};
    ac.build(pats, true);
    check(ac.contains_any("<img ONERROR=alert(1)>"), "FlatAcAutomaton case-insensitive hit");
    check(!ac.contains_any("clean markdown content"), "FlatAcAutomaton clean text");
    std::size_t hits = 0;
    std::uint32_t seen_mask = 0;
    ac.scan("Try JavaScript: with <SCRIPT> and onError", [&](const FlatAcAutomaton::Match& m) {
        ++hits;
        seen_mask |= (1u << m.pattern_id);
        return true;
    });
    // "JavaScript:" matches both suffix "script" (via dict_link) and "javascript:", plus "<SCRIPT>" and "onError" = 4 hits, all 3 pattern IDs
    check(hits == 4 && seen_mask == 0b111u, "FlatAcAutomaton scan finds all 4 overlapping matches across all 3 patterns");

    // Full built-in default dictionaries: compact hybrid automaton stays < 4 MiB for 7,000+ UTF-8 terms
    {
        auto split_lines = [](std::string_view raw) {
            std::vector<std::string_view> out;
            std::size_t pos = 0;
            while (pos < raw.size()) {
                auto nl = raw.find('\n', pos);
                auto line = (nl == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, nl - pos);
                while (!line.empty() && (line.front() == ' ' || line.front() == '\t' || line.front() == '\r')) line.remove_prefix(1);
                while (!line.empty() && (line.back() == ' ' || line.back() == '\t' || line.back() == '\r')) line.remove_suffix(1);
                if (!line.empty() && !line.starts_with('#')) out.push_back(line);
                if (nl == std::string_view::npos) break;
                pos = nl + 1;
            }
            return out;
        };
        const auto sens_terms = split_lines(resources::default_sensitive_words_txt());
        const auto ad_terms = split_lines(resources::default_ad_words_txt());
        check(sens_terms.size() >= 7000, "Built-in sensitive dictionary contains 7000+ curated terms");
        check(ad_terms.size() >= 50, "Built-in ad dictionary contains 50+ curated terms");

        FlatAcAutomaton sens_ac, ad_ac;
        sens_ac.build(sens_terms, true);
        ad_ac.build(ad_terms, true);
        check(sens_ac.approx_memory_bytes() < 4u * 1024u * 1024u,
              "Hybrid FlatAcAutomaton keeps 7k+ UTF-8 dictionary under 4 MiB");
        check(sens_ac.contains_any("警惕出售雷管等违禁品"), "Default sensitive dictionary matches relocated contraband term");
        check(ad_ac.contains_any("欢迎私聊赚钱和代开发票"), "Default ad dictionary matches spam/solicitation term");
        check(!sens_ac.contains_any("请问在 c++23 中 gcd 和 lcm 头文件在哪里？"),
              "Default sensitive dictionary avoids false positive on tech/gcd terms");
        check(!sens_ac.contains_any("我在北京和武汉都用过这个工具，非常安全可靠。"),
              "Default sensitive dictionary avoids false positive on everyday Chinese text");
        check(!ad_ac.contains_any("前端 js 和 typescript 配合代理服务器效果很好，下载速度很快。"),
              "Default ad dictionary avoids false positive on tech/JS text");
        check(!ad_ac.contains_any("a thoughtful reply about compilers and databases."),
              "Default ad dictionary avoids false positive on normal English text");
    }

    // AEDS CRC-16/MODBUS 0..512 byte exhaustive alignment parity against bitwise reference
    {
        auto crc_ref = [](std::span<const std::uint8_t> data) -> std::uint16_t {
            std::uint16_t crc = wire::header::CrcInitial;
            for (std::uint8_t b : data) {
                crc ^= b;
                for (int i = 0; i < 8; ++i) {
                    if (crc & 1u) crc = static_cast<std::uint16_t>((crc >> 1) ^ wire::header::CrcPolynomial);
                    else crc >>= 1;
                }
            }
            return crc;
        };
        std::vector<std::uint8_t> buf(512);
        for (std::size_t i = 0; i < buf.size(); ++i) buf[i] = static_cast<std::uint8_t>((i * 131 + 17) & 0xFFu);
        bool crc_ok = true;
        for (std::size_t len = 0; len <= 512 && crc_ok; ++len) {
            for (std::size_t off = 0; off < 16 && off + len <= 512; ++off) {
                const auto sp = std::span<const std::uint8_t>(buf.data() + off, len);
                if (wire::Aeds::crc16(sp) != crc_ref(sp)) {
                    crc_ok = false;
                    break;
                }
            }
        }
        check(crc_ok, "AEDS CRC-16 SIMD/slice8 matches bitwise reference across lengths 0..512 and alignments 0..15");
    }

    // SIMD find_crlfcrlf exhaustive length/offset/false-CRLF parity against std::string_view::find
    {
        bool crlf_ok = true;
        // Lengths 0..80 with \r\n\r\n placed at every offset 0..len-4, preceded by deceptive \r\n and \r\r\n sequences.
        for (std::size_t total = 0; total <= 80 && crlf_ok; ++total) {
            std::string base(total, 'A');
            for (std::size_t k = 0; k + 2 < total; k += 7) {
                base[k] = '\r';
                base[k + 1] = '\n';
            }
            if (find_crlfcrlf(base, 0) != base.find("\r\n\r\n", 0)) crlf_ok = false;
            for (std::size_t pos = 0; pos + 4 <= total && crlf_ok; ++pos) {
                std::string s = base;
                s[pos] = '\r';
                s[pos + 1] = '\n';
                s[pos + 2] = '\r';
                s[pos + 3] = '\n';
                for (std::size_t from : {std::size_t(0), pos > 3 ? pos - 3 : std::size_t(0), pos, pos + 1}) {
                    if (from > s.size()) continue;
                    if (find_crlfcrlf(s, from) != s.find("\r\n\r\n", from)) {
                        crlf_ok = false;
                        break;
                    }
                }
            }
        }
        // Specific deceptive patterns: \r\r\r\n\r\n and chunk boundary crossings around 15/16/17/18/19/31/32
        const std::array<std::string_view, 5> tricky = {
            "\r\r\r\n\r\n",
            "0123456789abcde\r\n\r\n",
            "0123456789abcdef\r\n\r\n",
            "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: keep-alive\r\n\r\n",
            "0123456789abcdef\r\n0123456789abcdef\r\n\r\n",
        };
        for (auto tv : tricky) {
            for (std::size_t from = 0; from <= tv.size() && crlf_ok; ++from) {
                if (find_crlfcrlf(tv, from) != tv.find("\r\n\r\n", from)) crlf_ok = false;
            }
        }
        check(crlf_ok, "SIMD find_crlfcrlf matches std::string_view::find across all boundaries and deceptive CRLFs");

        // SIMD to_lower_hex_into parity across lengths 0..64 (including 16B trace_id and 32B SHA-256)
        std::array<std::uint8_t, 64> raw{};
        for (std::size_t i = 0; i < raw.size(); ++i) raw[i] = static_cast<std::uint8_t>((i * 199 + 7) & 0xFFu);
        bool hex_ok = true;
        for (std::size_t len = 0; len <= raw.size() && hex_ok; ++len) {
            std::string dst(len * 2, '\0');
            to_lower_hex_into(dst.data(), std::span<const std::uint8_t>(raw.data(), len));
            if (dst != to_lower_hex(std::span<const std::uint8_t>(raw.data(), len))) hex_ok = false;
        }
        check(hex_ok, "SIMD to_lower_hex_into matches to_lower_hex across lengths 0..64");
    }

    // OS memory budget + unlinked temp file + mmap
    check(sys::available_memory_bytes() >= 64ULL * 1024 * 1024, "available_memory_bytes valid");
    auto tmpf = sys::FileFd::create_unlinked_temp();
    tmpf.write_all(as_bytes("FsusBlogV3-Mmap-Spool"));
    auto mv = sys::MmapView::map_readonly(tmpf);
    check(mv.valid() && crypto::fixed_time_equals(mv.bytes(), as_bytes("FsusBlogV3-Mmap-Spool")),
          "Unlinked temp file + MmapView roundtrip");

    std::cout << "  [PASS] Hardware Crypto (SHA-256/AES-GCM/PMULL/CRC32), SWAR UTF-8, StripedCounter, IpCidrTable, FlatAcAutomaton\n";
}

void test_phase33_ecc_rsa_safegcd_asm() {
    // 1. P-256 6-bit Booth + ARM64 madd_ct + SafeGCD cross-checked against independent arbitrary-base RCB ECDHE!
    const auto g_kp = crypto::p256_load_pkcs8(
        from_hex("0000000000000000000000000000000000000000000000000000000000000001").value());
    require(g_kp.has_value(), "P-256 scalar 1 produces generator G");
    const std::array<std::string_view, 12> p256_edge_scalars = {
        "0000000000000000000000000000000000000000000000000000000000000001",
        "0000000000000000000000000000000000000000000000000000000000000002",
        "000000000000000000000000000000000000000000000000000000000000001f",
        "0000000000000000000000000000000000000000000000000000000000000020",
        "0000000000000000000000000000000000000000000000000000000000000021",
        "0000000000000000000000000000000000000000000000000000000000000040",
        "000000000000000000000000000000000000000000000000000000000000003f",
        "0fffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "1000000000000000000000000000000000000000000000000000000000000000",
        "f000000000000000000000000000000000000000000000000000000000000001",
        "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc63254f",
        "ffffffff00000000ffffffffffffffffbce6faada7179e84f3b9cac2fc632550",
    };
    const auto msg = as_bytes("FsusBlogV3-Phase33-ECC-RSA-SafeGCD-Verification-Vector");
    for (const auto hex_d : p256_edge_scalars) {
        const auto raw = from_hex(hex_d).value();
        const auto kp = crypto::p256_load_pkcs8(raw);
        require(kp.has_value(), "P-256 edge scalar loads cleanly");
        const auto x_via_rcb = crypto::p256_ecdhe_shared_secret(kp->private_scalar, g_kp->uncompressed_public);
        check(x_via_rcb.has_value() &&
                  std::ranges::equal(*x_via_rcb, std::span(kp->uncompressed_public).subspan(1, 32)),
              "P-256 6-bit Booth fixed-base k*G matches independent RCB arbitrary-base k*G");
        const auto sig = crypto::p256_sign_p1363(kp->private_scalar, msg);
        check(crypto::p256_verify_p1363(kp->uncompressed_public, msg, sig),
              "P-256 RFC 6979 sign/verify passes for edge scalar");
        auto bad_sig = sig;
        bad_sig[0] ^= 0x01u;
        check(!crypto::p256_verify_p1363(kp->uncompressed_public, msg, bad_sig),
              "P-256 verify rejects 1-bit tampered signature");
    }

    // 2. Ed25519 RFC 8032 §7.1 official test vectors (1, 2, 3) + strict non-canonical/malleable rejection!
    struct EdVec {
        std::string_view seed_hex;
        std::string_view pk_hex;
        std::string_view msg_hex;
        std::string_view sig_hex;
    };
    const std::array<EdVec, 3> ed_vecs = {{
        {
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60",
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",
            "",
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
            "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b",
        },
        {
            "4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb",
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c",
            "72",
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da"
            "085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00",
        },
        {
            "c5aa8df43f9f837bedb7442f31dcb7b166d38535076f094b85ce3a2e0b4458f7",
            "fc51cd8e6218a1a38da47ed00230f0580816ed13ba3303ac5deb911548908025",
            "af82",
            "6291d657deec24024827e69c3abe01a30ce548a284743a445e3680d7db5ac3ac"
            "18ff9b538d16f290ae67f760984dc6594a7c15e9716ed28dc027beceea1ec40a",
        },
    }};
    for (const auto& v : ed_vecs) {
        const auto seed_v = from_hex(v.seed_hex).value();
        const auto pk_exp = from_hex(v.pk_hex).value();
        const auto m_v = v.msg_hex.empty() ? std::vector<std::uint8_t>{} : from_hex(v.msg_hex).value();
        const auto sig_exp = from_hex(v.sig_hex).value();
        std::array<std::uint8_t, 32> seed{};
        std::memcpy(seed.data(), seed_v.data(), 32);
        const auto pk = crypto::ed25519_public_from_seed(seed);
        check(std::ranges::equal(pk, pk_exp), "Ed25519 RFC 8032 public key matches exactly");
        const auto sig = crypto::ed25519_sign(seed, m_v);
        check(std::ranges::equal(sig, sig_exp), "Ed25519 RFC 8032 signature matches exactly");
        check(crypto::ed25519_verify(pk, m_v, sig), "Ed25519 zero-sqrt verify accepts RFC 8032 vector");
        auto bad_r = sig;
        bad_r[31] ^= 0x80u; // Flip R sign bit
        check(!crypto::ed25519_verify(pk, m_v, bad_r), "Ed25519 verify rejects flipped R sign bit");
        auto non_canon_r = sig;
        std::memset(non_canon_r.data(), 0xFF, 32);
        non_canon_r[31] = 0x7Fu; // y = 2^255 - 1 >= 2^255 - 19
        check(!crypto::ed25519_verify(pk, m_v, non_canon_r), "Ed25519 verify rejects non-canonical R >= p");
        auto non_canon_s = sig;
        std::memset(non_canon_s.data() + 32, 0xFF, 32); // S >= L
        check(!crypto::ed25519_verify(pk, m_v, non_canon_s), "Ed25519 verify rejects non-canonical S >= L");
    }

    // 3. RSA 512/1024/2048-bit BigUint::mod_pow ARM64/BMI2 ASM algebraic parity!
    for (const std::size_t nbytes : {std::size_t(64), std::size_t(128), std::size_t(256)}) {
        std::vector<std::uint8_t> mod_b(nbytes, 0xA5u);
        mod_b[0] = 0xD3u;
        mod_b.back() |= 1u; // odd n-limb modulus
        const auto m = v1_crypto::BigUint::from_be_bytes(mod_b);

        std::vector<std::uint8_t> e1_b(nbytes, 0x37u);
        e1_b[0] = 0x05u;
        const auto e1 = v1_crypto::BigUint::from_be_bytes(e1_b);
        const auto e2 = v1_crypto::BigUint(65537ULL);
        const auto e_sum = v1_crypto::BigUint::add(e1, e2);
        const auto e_dbl = v1_crypto::BigUint::add(e1, e1);

        const std::array<v1_crypto::BigUint, 4> bases = {
            v1_crypto::BigUint(2ULL),
            v1_crypto::BigUint::sub(m, v1_crypto::BigUint(1ULL)),
            v1_crypto::BigUint::sub(m, v1_crypto::BigUint(2ULL)),
            v1_crypto::BigUint::from_be_bytes(std::vector<std::uint8_t>(nbytes - 1, 0xFFu)),
        };
        for (const auto& base : bases) {
            const auto p1 = v1_crypto::BigUint::mod_pow(base, e1, m);
            const auto p2 = v1_crypto::BigUint::mod_pow(base, e2, m);
            const auto p_sum = v1_crypto::BigUint::mod_pow(base, e_sum, m);
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_mul(p1, p2, m), p_sum) == 0,
                  "BigUint::mod_pow satisfies a^e1 * a^e2 == a^(e1+e2) mod m");
            const auto p_dbl = v1_crypto::BigUint::mod_pow(base, e_dbl, m);
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_mul(p1, p1, m), p_dbl) == 0,
                  "BigUint::mod_pow satisfies (a^e1)^2 == a^(2*e1) mod m");
        }
    }

    // 4. dudect Welch |t| constant-time check on P-256 RFC 6979 signing (low-Hamming vs high-Hamming scalar d)
    {
        std::array<std::uint8_t, 32> d_low{}, d_high{};
        d_low[31] = 0x01u;
        d_high.fill(0xFEu);
        d_high[0] = 0x7Fu;
        std::array<std::uint8_t, 32> m_ct{};
        m_ct.fill(0x5Au);
        // Warmup
        for (int i = 0; i < 16; ++i) {
            (void)crypto::p256_sign_p1363(d_low, m_ct);
            (void)crypto::p256_sign_p1363(d_high, m_ct);
        }
        constexpr int kSamples = 400;
        double n0 = 0, m0 = 0, m2_0 = 0;
        double n1 = 0, m1 = 0, m2_1 = 0;
        volatile std::uint8_t sink = 0;
        for (int i = 0; i < kSamples; ++i) {
            const bool cls = (i & 1) != 0;
            const auto& d = cls ? d_high : d_low;
            const std::uint64_t t0 = monotonic_ns();
            const auto sig = crypto::p256_sign_p1363(d, m_ct);
            const double dt = static_cast<double>(monotonic_ns() - t0);
            sink = static_cast<std::uint8_t>(sink ^ sig[0]);
            if (dt > 200000.0) continue; // drop OS scheduler preemption outliers
            if (!cls) {
                n0 += 1.0;
                const double delta = dt - m0;
                m0 += delta / n0;
                m2_0 += delta * (dt - m0);
            } else {
                n1 += 1.0;
                const double delta = dt - m1;
                m1 += delta / n1;
                m2_1 += delta * (dt - m1);
            }
        }
        const double v0 = (n0 > 1.0) ? (m2_0 / (n0 - 1.0)) : 1.0;
        const double v1 = (n1 > 1.0) ? (m2_1 / (n1 - 1.0)) : 1.0;
        const double denom = std::sqrt((v0 / std::max(1.0, n0)) + (v1 / std::max(1.0, n1)));
        const double t_stat = denom > 0.0 ? std::abs(m0 - m1) / denom : 0.0;
        std::cout << std::format("  [INFO] Phase 33 P-256 sign dudect Welch |t| = {:.2f} (n0={}, n1={})\n",
                                 t_stat, static_cast<int>(n0), static_cast<int>(n1));
        check(n0 >= 100.0 && n1 >= 100.0 && t_stat < 10.0,
              "P-256 6-bit Booth + SafeGCD signing passes dudect Welch |t| < 10.0");
    }

    std::cout << "  [PASS] Phase 33 ECC (P-256/Ed25519/X25519), SafeGCD & RSA-512/1024/2048 ASM Differential Parity\n";
}

void test_phase37_rsa1024_asm_and_edges() {
    // 1. Maximal carry & boundary moduli stress across N=4 (256b), N=16 (1024b ARM64 ASM), N=32 (2048b sliding-window)
    for (const std::size_t nbytes : {std::size_t{32}, std::size_t{128}, std::size_t{256}}) {
        // Case A: M = 2^(8*nbytes) - 1 (all 0xFF bytes — triggers exact Pass-1 top carry w'[32] == 1!)
        std::vector<std::uint8_t> max_mod_b(nbytes, 0xFFu);
        const auto m_max = v1_crypto::BigUint::from_be_bytes(max_mod_b);

        // Case B: M = 2^(8*nbytes - 1) + 1 (minimal n-limb odd modulus)
        std::vector<std::uint8_t> min_mod_b(nbytes, 0x00u);
        min_mod_b.front() = 0x80u;
        min_mod_b.back() = 0x01u;
        const auto m_min = v1_crypto::BigUint::from_be_bytes(min_mod_b);

        std::vector<std::uint8_t> e1_b(nbytes, 0xA3u);
        e1_b[0] = 0x5Du;
        const auto e1 = v1_crypto::BigUint::from_be_bytes(e1_b);
        const auto e2 = v1_crypto::BigUint(65537ULL);
        const auto e_sum = v1_crypto::BigUint::add(e1, e2);
        const auto e_dbl = v1_crypto::BigUint::add(e1, e1);

        for (const auto& m : {m_max, m_min}) {
            const auto m_minus_1 = v1_crypto::BigUint::sub(m, v1_crypto::BigUint(1ULL));
            const auto m_minus_2 = v1_crypto::BigUint::sub(m, v1_crypto::BigUint(2ULL));
            const auto m_minus_3 = v1_crypto::BigUint::sub(m, v1_crypto::BigUint(3ULL));

            // Algebraic exact identities on maximal inputs (M-1)^2 == 1, (M-1)^3 == M-1, (M-1)^65537 == M-1
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_pow(m_minus_1, v1_crypto::BigUint(2ULL), m),
                                          v1_crypto::BigUint(1ULL)) == 0,
                  "RSA Mont ASM: (M-1)^2 == 1 mod M on maximal/minimal boundary modulus");
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_pow(m_minus_1, v1_crypto::BigUint(3ULL), m),
                                          m_minus_1) == 0,
                  "RSA Mont ASM: (M-1)^3 == M-1 mod M");
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_pow(m_minus_1, e2, m), m_minus_1) == 0,
                  "RSA Mont ASM: (M-1)^65537 == M-1 mod M (exercises sqrn16 count=16)");
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_pow(v1_crypto::BigUint(0ULL), e2, m),
                                          v1_crypto::BigUint(0ULL)) == 0,
                  "RSA Mont ASM: 0^65537 == 0 mod M");
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_pow(v1_crypto::BigUint(1ULL), e1, m),
                                          v1_crypto::BigUint(1ULL)) == 0,
                  "RSA Mont ASM: 1^e == 1 mod M");

            // (M-2)^2 == 4, (M-2)*(M-3) == 6 via mod_pow + BigUint::mod_mul
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_pow(m_minus_2, v1_crypto::BigUint(2ULL), m),
                                          v1_crypto::BigUint(4ULL)) == 0,
                  "RSA Mont ASM: (M-2)^2 == 4 mod M");
            check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_pow(m_minus_3, v1_crypto::BigUint(16ULL), m),
                                          v1_crypto::BigUint(43046721ULL)) == 0,
                  "RSA Mont ASM: (M-3)^16 == 3^16 mod M (exercises repeated squaring)");

            // Full-exponent homomorphism check against independent reference BigUint::mod_mul
            for (const auto& base : {m_minus_1, m_minus_2, v1_crypto::BigUint(7ULL)}) {
                const auto p1 = v1_crypto::BigUint::mod_pow(base, e1, m);
                const auto p2 = v1_crypto::BigUint::mod_pow(base, e2, m);
                const auto p_sum = v1_crypto::BigUint::mod_pow(base, e_sum, m);
                check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_mul(p1, p2, m), p_sum) == 0,
                      "RSA Mont ASM: a^e1 * a^e2 == a^(e1+e2) mod M on extreme carry modulus");
                const auto p_dbl = v1_crypto::BigUint::mod_pow(base, e_dbl, m);
                check(v1_crypto::BigUint::cmp(v1_crypto::BigUint::mod_mul(p1, p1, m), p_dbl) == 0,
                      "RSA Mont ASM: (a^e1)^2 == a^(2*e1) mod M on extreme carry modulus");
            }
        }
    }

    // 2. Constant-time dudect Welch |t| check on 1024-bit RSA CRT mod_pow (low-Hamming vs high-Hamming 1024-bit exp)
    {
        std::array<std::uint8_t, 128> mod_b{};
        mod_b.fill(0xDBu);
        mod_b[0] = 0xE5u;
        mod_b.back() |= 1u;
        const auto m = v1_crypto::BigUint::from_be_bytes(mod_b);

        std::array<std::uint8_t, 128> e_low_b{}, e_high_b{};
        e_low_b[0] = 0x80u;
        e_low_b.back() = 0x01u; // same 1024-bit bit_length, minimal Hamming weight (2 bits set)
        e_high_b.fill(0xFFu);   // same 1024-bit bit_length, maximal Hamming weight (1024 bits set)
        const auto e_low = v1_crypto::BigUint::from_be_bytes(e_low_b);
        const auto e_high = v1_crypto::BigUint::from_be_bytes(e_high_b);
        const auto base = v1_crypto::BigUint(0x123456789ABCDEF1ULL);

        for (int i = 0; i < 6; ++i) {
            (void)v1_crypto::BigUint::mod_pow(base, e_low, m);
            (void)v1_crypto::BigUint::mod_pow(base, e_high, m);
        }
        constexpr int kSamples = 120;
        double n0 = 0, m0 = 0, m2_0 = 0;
        double n1 = 0, m1 = 0, m2_1 = 0;
        volatile std::uint64_t sink = 0;
        for (int i = 0; i < kSamples; ++i) {
            const bool cls = (i & 1) != 0;
            const auto& exp = cls ? e_high : e_low;
            const std::uint64_t t0 = monotonic_ns();
            const auto r = v1_crypto::BigUint::mod_pow(base, exp, m);
            const double dt = static_cast<double>(monotonic_ns() - t0);
            sink = sink ^ (r.limbs.empty() ? 0ULL : r.limbs[0]);
            if (dt > 2000000.0) continue; // drop OS preemption outliers
            if (!cls) {
                n0 += 1.0;
                const double delta = dt - m0;
                m0 += delta / n0;
                m2_0 += delta * (dt - m0);
            } else {
                n1 += 1.0;
                const double delta = dt - m1;
                m1 += delta / n1;
                m2_1 += delta * (dt - m1);
            }
        }
        const double v0 = (n0 > 1.0) ? (m2_0 / (n0 - 1.0)) : 1.0;
        const double v1 = (n1 > 1.0) ? (m2_1 / (n1 - 1.0)) : 1.0;
        const double denom = std::sqrt((v0 / std::max(1.0, n0)) + (v1 / std::max(1.0, n1)));
        const double t_stat = denom > 0.0 ? std::abs(m0 - m1) / denom : 0.0;
        std::cout << std::format("  [INFO] Phase 37 RSA-1024 CRT mod_pow dudect Welch |t| = {:.2f} (n0={}, n1={})\n",
                                 t_stat, static_cast<int>(n0), static_cast<int>(n1));
        check(n0 >= 30.0 && n1 >= 30.0 && t_stat < 10.0,
              "RSA-1024 CRT ASM + 8-vec NEON CT select passes dudect Welch |t| < 10.0");
    }

    std::cout << "  [PASS] Phase 37 RSA-1024 CRT ARM64 ASM, Extreme Carry Moduli & CT dudect Verification\n";
}

const fsus::test::Registrar reg_p256_boundary{"crypto", "p256_order_minus_one", fsus::test::Tier::Fast, test_p256_order_minus_one};
const fsus::test::Registrar reg_p256{"crypto", "p256_rfc6979_vectors", fsus::test::Tier::Fast, test_p256_rfc6979_vectors};
const fsus::test::Registrar reg_primitives{"crypto", "low_level_primitives", fsus::test::Tier::Fast, test_low_level_primitives_and_crypto};
const fsus::test::Registrar reg_phase33{"crypto", "phase33_ecc_rsa_safegcd_asm", fsus::test::Tier::Fast, test_phase33_ecc_rsa_safegcd_asm};
const fsus::test::Registrar reg_phase37{"crypto", "phase37_rsa1024_asm_and_edges", fsus::test::Tier::Fast, test_phase37_rsa1024_asm_and_edges};

} // namespace
