export module fsus.crypto;

import std;
import fsus.types;
import fsus.secure_mem;

export namespace fsus::crypto {

// Constant-time comparison & CSPRNG
[[nodiscard]] bool fixed_time_equals(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b) noexcept;
[[nodiscard]] std::vector<std::uint8_t> random_bytes(std::size_t count);
void fill_random(std::span<std::uint8_t> out);

// Cryptographic Hashes (Pure C++23)
class Sha256 {
public:
    Sha256() noexcept { reset(); }
    void reset() noexcept;
    void update(std::span<const std::uint8_t> data) noexcept;
    void update(std::string_view text) noexcept {
        update(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    }
    [[nodiscard]] std::array<std::uint8_t, 32> finalize() noexcept;
    [[nodiscard]] static std::array<std::uint8_t, 32> hash(std::span<const std::uint8_t> data) noexcept;
    [[nodiscard]] static std::array<std::uint8_t, 32> hash(std::string_view text) noexcept {
        return hash(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    }

private:
    std::array<std::uint32_t, 8> state_{};
    std::array<std::uint8_t, 64> block_{};
    std::uint64_t total_bytes_ = 0;
    std::size_t buf_len_ = 0;
};

class Sha512 {
public:
    Sha512() noexcept { reset(); }
    void reset() noexcept;
    void update(std::span<const std::uint8_t> data) noexcept;
    void update(std::string_view text) noexcept {
        update(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    }
    [[nodiscard]] std::array<std::uint8_t, 64> finalize() noexcept;
    [[nodiscard]] static std::array<std::uint8_t, 64> hash(std::span<const std::uint8_t> data) noexcept;

private:
    std::array<std::uint64_t, 8> state_{};
    std::array<std::uint8_t, 128> block_{};
    std::uint64_t total_lo_ = 0;
    std::uint64_t total_hi_ = 0;
    std::size_t buf_len_ = 0;
};

class Sha384 {
public:
    Sha384() noexcept { reset(); }
    void reset() noexcept;
    void update(std::span<const std::uint8_t> data) noexcept;
    void update(std::string_view text) noexcept {
        update(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    }
    [[nodiscard]] std::array<std::uint8_t, 48> finalize() noexcept;
    [[nodiscard]] static std::array<std::uint8_t, 48> hash(std::span<const std::uint8_t> data) noexcept;
    [[nodiscard]] static std::array<std::uint8_t, 48> hash(std::string_view text) noexcept {
        return hash(std::span<const std::uint8_t>(reinterpret_cast<const std::uint8_t*>(text.data()), text.size()));
    }

private:
    std::array<std::uint64_t, 8> state_{};
    std::array<std::uint8_t, 128> block_{};
    std::uint64_t total_lo_ = 0;
    std::uint64_t total_hi_ = 0;
    std::size_t buf_len_ = 0;
};

// RFC 6455 WebSocket handshake & TOTP SHA-1
[[nodiscard]] std::array<std::uint8_t, 20> sha1(std::span<const std::uint8_t> data) noexcept;
[[nodiscard]] std::array<std::uint8_t, 20> hmac_sha1(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept;

// HMAC, PBKDF2, HKDF (including RFC 8446 / RFC 9001 TLS 1.3 & QUIC HKDF-Expand-Label)
[[nodiscard]] std::array<std::uint8_t, 32> hmac_sha256(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept;
[[nodiscard]] std::array<std::uint8_t, 48> hmac_sha384(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept;
[[nodiscard]] std::array<std::uint8_t, 64> hmac_sha512(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg) noexcept;
[[nodiscard]] std::array<std::uint8_t, 32> pbkdf2_hmac_sha256(
    std::span<const std::uint8_t> password,
    std::span<const std::uint8_t> salt,
    std::uint32_t iterations);
[[nodiscard]] std::vector<std::uint8_t> hkdf_sha256(
    std::span<const std::uint8_t> ikm,
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> info,
    std::size_t length);
[[nodiscard]] std::array<std::uint8_t, 32> hkdf_extract_sha256(
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> ikm) noexcept;
void hkdf_expand_sha256(
    std::span<const std::uint8_t, 32> prk,
    std::span<const std::uint8_t> info,
    std::span<std::uint8_t> out) noexcept;
void hkdf_expand_label_sha256(
    std::span<const std::uint8_t, 32> secret,
    std::string_view label,
    std::span<const std::uint8_t> context,
    std::span<std::uint8_t> out) noexcept;
[[nodiscard]] std::vector<std::uint8_t> hkdf_sha384(
    std::span<const std::uint8_t> ikm,
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> info,
    std::size_t length);
[[nodiscard]] std::array<std::uint8_t, 48> hkdf_extract_sha384(
    std::span<const std::uint8_t> salt,
    std::span<const std::uint8_t> ikm) noexcept;
void hkdf_expand_sha384(
    std::span<const std::uint8_t, 48> prk,
    std::span<const std::uint8_t> info,
    std::span<std::uint8_t> out) noexcept;
void hkdf_expand_label_sha384(
    std::span<const std::uint8_t, 48> secret,
    std::string_view label,
    std::span<const std::uint8_t> context,
    std::span<std::uint8_t> out) noexcept;

namespace detail {

// Shared by the GHASH and POLYVAL fallbacks. Their bit orders and
// reduction polynomials differ, but the unreduced product is the same.
__extension__ using Polynomial128 = unsigned __int128;

// Software carry-less product on 64-bit targets. A residue class has
// one coefficient every four bits. Omit one nibble from x so at most
// fifteen partial products can meet in any digit of an integer product.
// Mask off the parity bits before adding the omitted terms over GF(2).
[[nodiscard]] inline Polynomial128 clmul64_soft(std::uint64_t x, std::uint64_t y) noexcept {
    constexpr std::uint64_t stripe = 0x1111111111111111ULL;
    constexpr auto wide = static_cast<Polynomial128>(stripe) | (static_cast<Polynomial128>(stripe) << 64);
    Polynomial128 result = 0;
    for (unsigned i = 0; i < 4; ++i) {
        const auto mask = sec::ct_barrier_u64(0ULL - ((x >> i) & 1));
        result ^= static_cast<Polynomial128>(mask & y) << i;
    }
    x &= ~std::uint64_t{15};
    for (unsigned i = 0; i < 4; ++i) {
        Polynomial128 products = 0;
        for (unsigned j = 0; j < 4; ++j) {
            const auto a = x & (stripe << j);
            const auto b = y & (stripe << ((i + 4 - j) & 3));
            products ^= static_cast<Polynomial128>(a) * b;
        }
        result ^= products & (wide << i);
    }
    return result;
}

} // namespace detail

// Pre-expanded hardware-accelerated AES-128/256-GCM + ECB/CTR context (zero-alloc QUIC/DRBG/SIV crypto)
class alignas(16) AesGcmContext {
public:
    AesGcmContext() noexcept = default;
    void init_aes128(std::span<const std::uint8_t, 16> key) noexcept;
    void init_aes256(std::span<const std::uint8_t, 32> key) noexcept;
    // Key-schedule-only initialization (skips GHASH H^1..H^8 precomputation for ECB/CTR/DRBG/QUIC-HP/SIV)
    void init_aes128_ecb_only(std::span<const std::uint8_t, 16> key) noexcept;
    void init_aes256_ecb_only(std::span<const std::uint8_t, 32> key) noexcept;
    void wipe() noexcept;
    void wipe_ecb_only() noexcept;
    [[nodiscard]] bool initialized() const noexcept { return rounds_ == 10 || rounds_ == 14; }
    [[nodiscard]] std::uint8_t rounds() const noexcept { return rounds_; }

    // Single-block AES-ECB (used for RFC 9001 §5.4.3 QUIC header protection mask generation)
    [[nodiscard]] std::array<std::uint8_t, 16> encrypt_block(std::span<const std::uint8_t, 16> in) const noexcept;
    // Pipelined multi-block AES-ECB (in_blocks and out_blocks may alias)
    void encrypt_blocks_ecb(const std::uint8_t* in_blocks, std::uint8_t* out_blocks, std::size_t nblocks) const noexcept;
    // Pipelined NIST SP 800-90A CTR_DRBG big-endian 128-bit pre-increment counter block generation
    void generate_ctr_be128_blocks(std::span<std::uint8_t, 16> v_inout, std::uint8_t* out_blocks, std::size_t nblocks) const noexcept;
    // Pipelined RFC 8452 AES-GCM-SIV little-endian 32-bit counter stream XOR (dst may alias src)
    void xor_ctr_le32(std::span<const std::uint8_t, 16> init_ctr, const std::uint8_t* src, std::uint8_t* dst, std::size_t len) const noexcept;
    // Single-pass stitched hardware AES-CTR (LE32) decrypt + 8-way Karatsuba POLYVAL over decrypted plaintext.
    // Returns true if executed on hardware crypto (updating s_inout across the entire payload including zero-padded tail);
    // returns false on scalar-only builds so the caller falls back to separate xor_ctr_le32 + scalar POLYVAL.
    [[nodiscard]] bool xor_ctr_le32_polyval(
        std::span<const std::uint8_t, 16> init_ctr,
        const std::uint8_t* src,
        std::uint8_t* dst,
        std::size_t len,
        std::span<const std::uint8_t, 128> h_powers_1_to_8,
        std::span<std::uint8_t, 16> s_inout) const noexcept;

    // Zero-allocation in-place/buffer-to-buffer AEAD seal & open (dst may alias src for in-place QUIC crypto)
    void seal(
        std::span<const std::uint8_t, 12> nonce,
        std::span<const std::uint8_t> aad,
        std::span<const std::uint8_t> plaintext,
        std::uint8_t* dst_ciphertext,
        std::array<std::uint8_t, 16>& out_tag) const noexcept;
    // Scatter-gather zero-allocation AEAD seal appending a 1-byte trailer (RFC 8446 §5.2 TLS 1.3 inner content type).
    // Writes exactly (sum(part.size()) + 1) ciphertext bytes into dst_ciphertext without any heap allocation or payload copy.
    void seal_with_trailer(
        std::span<const std::uint8_t, 12> nonce,
        std::span<const std::uint8_t> aad,
        std::span<const std::span<const std::uint8_t>> parts,
        std::uint8_t trailer,
        std::uint8_t* dst_ciphertext,
        std::array<std::uint8_t, 16>& out_tag) const noexcept;
    [[nodiscard]] bool open(
        std::span<const std::uint8_t, 12> nonce,
        std::span<const std::uint8_t> aad,
        std::span<const std::uint8_t> ciphertext,
        std::span<const std::uint8_t, 16> tag,
        std::uint8_t* dst_plaintext) const noexcept;

private:
    alignas(16) std::array<std::uint8_t, 240> rk_{};
    // 8 precomputed GHASH powers H^1..H^8 (128 B) + 8 Karatsuba half-XORs H^1x..H^8x (128 B)
    alignas(16) std::array<std::uint8_t, 256> ghash_powers_{};
    std::uint8_t rounds_ = 0;
};

// AES-128-GCM & AES-256-GCM (12-byte nonce, 16-byte authentication tag) + single-block ECB helpers
[[nodiscard]] std::array<std::uint8_t, 16> aes128_ecb_block(
    std::span<const std::uint8_t, 16> key,
    std::span<const std::uint8_t, 16> in) noexcept;
[[nodiscard]] std::array<std::uint8_t, 16> aes256_ecb_block(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t, 16> in) noexcept;

[[nodiscard]] std::vector<std::uint8_t> aes128_gcm_seal(
    std::span<const std::uint8_t, 16> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> plaintext,
    std::span<const std::uint8_t> aad,
    std::array<std::uint8_t, 16>& out_tag);

[[nodiscard]] std::optional<std::vector<std::uint8_t>> aes128_gcm_open(
    std::span<const std::uint8_t, 16> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> ciphertext,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t, 16> tag);

[[nodiscard]] std::vector<std::uint8_t> aes256_gcm_seal(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> plaintext,
    std::span<const std::uint8_t> aad,
    std::array<std::uint8_t, 16>& out_tag);

[[nodiscard]] std::optional<std::vector<std::uint8_t>> aes256_gcm_open(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t, 12> nonce,
    std::span<const std::uint8_t> ciphertext,
    std::span<const std::uint8_t> aad,
    std::span<const std::uint8_t, 16> tag);

// Convenience envelope: [12-byte random nonce][ciphertext][16-byte tag]
[[nodiscard]] std::vector<std::uint8_t> seal_envelope(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t> plaintext,
    std::span<const std::uint8_t> aad = {});

[[nodiscard]] std::optional<std::vector<std::uint8_t>> open_envelope(
    std::span<const std::uint8_t, 32> key,
    std::span<const std::uint8_t> envelope,
    std::span<const std::uint8_t> aad = {});

// ECDSA P-256 (secp256r1) with SHA-256 (supports IEEE P1363 64-byte r||s & ASN.1 DER signatures, PKCS#8 & SPKI DER keys)
struct P256KeyPair {
    std::array<std::uint8_t, 32> private_scalar{};
    std::array<std::uint8_t, 65> uncompressed_public{}; // 0x04 || X(32) || Y(32)
    std::vector<std::uint8_t> spki_der;
    std::vector<std::uint8_t> pkcs8_der;
};

[[nodiscard]] P256KeyPair p256_generate_keypair();
[[nodiscard]] std::optional<std::array<std::uint8_t, 32>> p256_load_private_scalar(std::span<const std::uint8_t> pkcs8_or_pem);
[[nodiscard]] std::optional<P256KeyPair> p256_load_pkcs8(std::span<const std::uint8_t> pkcs8_or_pem);
[[nodiscard]] std::optional<std::array<std::uint8_t, 65>> p256_parse_spki_public(std::span<const std::uint8_t> spki_der);
[[nodiscard]] std::vector<std::uint8_t> p256_encode_spki(std::span<const std::uint8_t, 65> uncompressed_public);

// Signs message using SHA-256 + deterministic RFC 6979 / hedged P-256 ECDSA; returns IEEE P1363 (64 bytes r||s) or DER
[[nodiscard]] std::array<std::uint8_t, 64> p256_sign_p1363(
    std::span<const std::uint8_t, 32> private_scalar,
    std::span<const std::uint8_t> message);
[[nodiscard]] std::vector<std::uint8_t> p256_sign_der(
    std::span<const std::uint8_t, 32> private_scalar,
    std::span<const std::uint8_t> message);

[[nodiscard]] bool p256_verify_p1363(
    std::span<const std::uint8_t, 65> uncompressed_public,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t, 64> sig_r_s);
[[nodiscard]] bool p256_verify_der(
    std::span<const std::uint8_t, 65> uncompressed_public,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t> der_sig);

// Ed25519 (COSE alg -8) & RSASSA-PKCS1-v1_5 SHA-256 (COSE alg -257) verification for WebAuthn Passkeys
[[nodiscard]] bool ed25519_verify(
    std::span<const std::uint8_t, 32> public_key,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t, 64> signature);
[[nodiscard]] std::array<std::uint8_t, 64> ed25519_sign(
    std::span<const std::uint8_t, 32> seed,
    std::span<const std::uint8_t> message);
[[nodiscard]] std::array<std::uint8_t, 32> ed25519_public_from_seed(std::span<const std::uint8_t, 32> seed);

// Constant-time X25519 (RFC 7748) & P-256 ECDHE key exchange for TLS 1.3 / QUIC
[[nodiscard]] std::array<std::uint8_t, 32> x25519_public_from_private(std::span<const std::uint8_t, 32> private_key) noexcept;
[[nodiscard]] std::optional<std::array<std::uint8_t, 32>> x25519_shared_secret(
    std::span<const std::uint8_t, 32> private_key,
    std::span<const std::uint8_t, 32> peer_public) noexcept;
[[nodiscard]] std::optional<std::array<std::uint8_t, 32>> p256_ecdhe_shared_secret(
    std::span<const std::uint8_t, 32> private_scalar,
    std::span<const std::uint8_t, 65> peer_uncompressed_public);

// TLS 1.3 server identity (PEM/DER X.509 certificate chain + P-256, Ed25519, or ML-DSA-65 private key)
enum class TlsKeyType : std::uint8_t { P256 = 0, Ed25519 = 1, MlDsa65 = 2 };

struct TlsIdentity {
    TlsKeyType key_type = TlsKeyType::P256;
    std::array<std::uint8_t, 32> private_key{}; // P-256 scalar, Ed25519 seed, or ML-DSA-65 32B seed
    std::vector<std::uint8_t> extended_private_key; // Optional full 4032B ML-DSA-65 sk (when not seed-backed)
    std::shared_ptr<const void> preexpanded_mldsa65; // Optional immutable pqc::MlDsa65SigningContext (zero Matrix A expand per handshake)
    std::vector<std::vector<std::uint8_t>> cert_chain_der; // Leaf certificate first
    std::vector<std::uint8_t> tls13_cert_handshake_msg; // Pre-serialized RFC 8446 Certificate handshake message
};

[[nodiscard]] std::vector<std::uint8_t> encode_tls13_certificate_message(
    std::span<const std::vector<std::uint8_t>> cert_chain_der);

[[nodiscard]] std::optional<std::vector<std::vector<std::uint8_t>>> load_pem_certificates(std::string_view pem);
[[nodiscard]] std::optional<std::array<std::uint8_t, 32>> load_tls_private_key(
    std::span<const std::uint8_t> pem_or_der,
    TlsKeyType& out_type);
[[nodiscard]] std::optional<TlsIdentity> load_tls_identity_pem(
    std::string_view cert_pem,
    std::span<const std::uint8_t> key_pem_or_der);
[[nodiscard]] std::string encode_der_cert_to_pem(std::span<const std::uint8_t> der);
[[nodiscard]] TlsIdentity generate_self_signed_p256_identity(
    std::string_view common_name = "localhost",
    std::span<const std::string_view> dns_sans = {},
    std::span<const std::array<std::uint8_t, 4>> ipv4_sans = {});

[[nodiscard]] bool rsa_pkcs1_sha256_verify(
    std::span<const std::uint8_t> modulus_be,
    std::span<const std::uint8_t> exponent_be,
    std::span<const std::uint8_t> message,
    std::span<const std::uint8_t> signature);

// TOTP (RFC 6238, 6 digits, 30s period, Base32 secret helper)
[[nodiscard]] std::string base32_encode(std::span<const std::uint8_t> bytes);
[[nodiscard]] std::optional<std::vector<std::uint8_t>> base32_decode(std::string_view text);
[[nodiscard]] std::uint32_t totp_compute(std::span<const std::uint8_t> secret, std::int64_t unix_seconds, int digits = 6, int step_seconds = 30);
[[nodiscard]] bool totp_verify(std::span<const std::uint8_t> secret, std::string_view code, std::int64_t unix_seconds, int window_steps = 1);
[[nodiscard]] std::uint32_t totp_compute_sha512(std::span<const std::uint8_t> secret, std::int64_t unix_seconds, int digits = 6, int step_seconds = 30);
[[nodiscard]] bool totp_verify_sha512(std::span<const std::uint8_t> secret, std::string_view code, std::int64_t unix_seconds, int window_steps = 1);

// WebAuthn / FIDO2 Passkey Ceremonies (CBOR + COSE + AuthenticatorData + ClientDataJSON, matching Fido2 4.0.1 in V2)
struct WebAuthnAttestationResult {
    std::vector<std::uint8_t> credential_id;
    std::vector<std::uint8_t> cose_public_key;
    std::uint32_t sign_count = 0;
    Uuid aaguid{};
    bool user_verified = false;
    bool backup_eligible = false;
    bool backup_state = false;
};

struct WebAuthnAssertionResult {
    std::uint32_t sign_count = 0;
    bool user_verified = false;
    bool backup_eligible = false;
    bool backup_state = false;
};

// Supported COSE algorithms: ML-DSA-65 (-49, IETF draft-ietf-cose-dilithium) + ES256 (-7), EdDSA (-8), RS256 (-257)
inline constexpr std::array<std::int32_t, 4> DefaultCoseAlgorithms = {-49, -7, -8, -257};

using WebAuthnMlDsa65VerifyHook = bool(*)(
    std::span<const std::uint8_t> pk,
    std::span<const std::uint8_t> msg,
    std::span<const std::uint8_t> sig) noexcept;

void register_webauthn_mldsa65_verifier(WebAuthnMlDsa65VerifyHook fn) noexcept;

[[nodiscard]] std::optional<WebAuthnAttestationResult> verify_webauthn_registration(
    std::string_view expected_rp_id,
    std::string_view expected_origin,
    std::span<const std::uint8_t> expected_challenge,
    std::span<const std::uint8_t> raw_id,
    std::span<const std::uint8_t> client_data_json,
    std::span<const std::uint8_t> attestation_object_cbor,
    bool require_user_verification = true);

[[nodiscard]] std::optional<WebAuthnAssertionResult> verify_webauthn_assertion(
    std::string_view expected_rp_id,
    std::string_view expected_origin,
    std::span<const std::uint8_t> expected_challenge,
    std::span<const std::uint8_t> stored_cose_public_key,
    std::uint32_t stored_sign_count,
    std::span<const std::uint8_t> authenticator_data,
    std::span<const std::uint8_t> client_data_json,
    std::span<const std::uint8_t> signature,
    bool require_user_verification = true);

// Scoped PoW SHA-256 (legacy) and SHA-384 (unified 384-bit PQ) leading zero bits verification
[[nodiscard]] bool verify_leading_zero_bits(std::span<const std::uint8_t, 32> digest, std::uint32_t difficulty_bits) noexcept;
[[nodiscard]] bool verify_leading_zero_bits_384(std::span<const std::uint8_t, 48> digest, std::uint32_t difficulty_bits) noexcept;

// Unified 384-bit session token generation & hashing (SHA-384, 48 B)
[[nodiscard]] inline std::pair<std::string, std::array<std::uint8_t, 48>> generate_token_43_sha384() {
    auto raw = random_bytes(32);
    std::string tok = base64url_encode(raw);
    auto dig = Sha384::hash(raw);
    sec::secure_zero(raw);
    return {std::move(tok), dig};
}

[[nodiscard]] inline std::pair<std::string, std::array<std::uint8_t, 48>> generate_token_hex_sha384() {
    auto raw = random_bytes(32);
    std::string tok = to_lower_hex(raw);
    auto dig = Sha384::hash(raw);
    sec::secure_zero(raw);
    return {std::move(tok), dig};
}

[[nodiscard]] inline std::optional<std::array<std::uint8_t, 48>> hash_session_token_384(std::string_view tok) {
    if (tok.empty() || tok.size() > 256) return std::nullopt;
    if (tok.size() == 64) {
        if (auto b = from_hex(tok, true); b && b->size() == 32) {
            auto d = Sha384::hash(*b);
            sec::secure_zero(*b);
            return d;
        }
    }
    if (tok.size() == 43) {
        if (auto b = base64url_decode(tok); b && b->size() == 32) {
            auto d = Sha384::hash(*b);
            sec::secure_zero(*b);
            return d;
        }
    }
    return Sha384::hash(tok);
}

// Shared UUIDv4, session token, and HMAC-authenticated binary cursor templates
[[nodiscard]] inline Uuid make_uuid_v4() {
    Uuid u{};
    fill_random(u.bytes);
    u.bytes[6] = static_cast<std::uint8_t>((u.bytes[6] & 0x0Fu) | 0x40u);
    u.bytes[8] = static_cast<std::uint8_t>((u.bytes[8] & 0x3Fu) | 0x80u);
    return u;
}

[[nodiscard]] inline std::pair<std::string, std::array<std::uint8_t, 32>> generate_token_43() {
    auto raw = random_bytes(32);
    std::string tok = base64url_encode(raw);
    return {std::move(tok), Sha256::hash(raw)};
}

[[nodiscard]] inline std::pair<std::string, std::array<std::uint8_t, 32>> generate_token_hex() {
    auto raw = random_bytes(32);
    std::string tok = to_lower_hex(raw);
    return {std::move(tok), Sha256::hash(raw)};
}

[[nodiscard]] inline std::optional<std::array<std::uint8_t, 32>> hash_session_token(std::string_view tok) {
    if (tok.empty() || tok.size() > 256) return std::nullopt;
    if (tok.size() == 64) {
        if (auto b = from_hex(tok, true); b && b->size() == 32) return Sha256::hash(*b);
    }
    if (tok.size() == 43) {
        if (auto b = base64url_decode(tok); b && b->size() == 32) return Sha256::hash(*b);
    }
    return Sha256::hash(tok);
}

namespace detail {
template <typename T>
struct CursorFieldCodec;

template <std::integral T>
struct CursorFieldCodec<T> {
    static constexpr std::size_t Size = sizeof(T);
    static void write(std::uint8_t* dst, T v) noexcept { write_int<T, std::endian::little>(dst, v); }
    static T read(const std::uint8_t* src) noexcept { return read_int<T, std::endian::little>(src); }
};

template <std::size_t N>
struct CursorFieldCodec<std::array<std::uint8_t, N>> {
    static constexpr std::size_t Size = N;
    static void write(std::uint8_t* dst, const std::array<std::uint8_t, N>& v) noexcept { std::memcpy(dst, v.data(), N); }
    static std::array<std::uint8_t, N> read(const std::uint8_t* src) noexcept {
        std::array<std::uint8_t, N> out{};
        std::memcpy(out.data(), src, N);
        return out;
    }
};
} // namespace detail

template <std::size_t MacBytes, typename... Fields>
struct SignedCursor {
    static_assert(MacBytes > 0 && MacBytes <= 48);
    static constexpr std::size_t PayloadBytes = (0uz + ... + detail::CursorFieldCodec<Fields>::Size);

    [[nodiscard]] static std::string encode_scoped(
        std::span<const std::uint8_t> key,
        std::string_view scope,
        const Fields&... vals) {
        std::vector<std::uint8_t> buf(PayloadBytes + scope.size() + MacBytes);
        std::size_t off = 0;
        ((detail::CursorFieldCodec<Fields>::write(buf.data() + off, vals), off += detail::CursorFieldCodec<Fields>::Size), ...);
        if (!scope.empty()) std::memcpy(buf.data() + off, scope.data(), scope.size());
        auto mac = hmac_sha384(key, std::span<const std::uint8_t>(buf.data(), PayloadBytes + scope.size()));
        std::memcpy(buf.data() + PayloadBytes + scope.size(), mac.data(), MacBytes);
        return base64url_encode(buf);
    }

    [[nodiscard]] static std::string encode(std::span<const std::uint8_t> key, const Fields&... vals) {
        return encode_scoped(key, {}, vals...);
    }

    [[nodiscard]] static std::optional<std::tuple<Fields...>> decode_scoped(
        std::span<const std::uint8_t> key,
        std::string_view token,
        std::string_view expected_scope) {
        auto raw = base64url_decode(token);
        if (!raw || raw->size() != PayloadBytes + expected_scope.size() + MacBytes) return std::nullopt;
        const std::size_t signed_len = PayloadBytes + expected_scope.size();
        auto mac = hmac_sha384(key, std::span<const std::uint8_t>(raw->data(), signed_len));
        if (!fixed_time_equals(std::span<const std::uint8_t>(raw->data() + signed_len, MacBytes),
                               std::span<const std::uint8_t>(mac.data(), MacBytes))) {
            return std::nullopt;
        }
        if (!expected_scope.empty() &&
            std::string_view(reinterpret_cast<const char*>(raw->data() + PayloadBytes), expected_scope.size()) != expected_scope) {
            return std::nullopt;
        }
        std::size_t off = 0;
        std::tuple<Fields...> out{};
        auto read_one = [&]<typename F>(F& dst) {
            dst = detail::CursorFieldCodec<F>::read(raw->data() + off);
            off += detail::CursorFieldCodec<F>::Size;
        };
        std::apply([&](auto&... elem) { (read_one(elem), ...); }, out);
        return out;
    }

    [[nodiscard]] static std::optional<std::tuple<Fields...>> decode(
        std::span<const std::uint8_t> key,
        std::string_view token) {
        return decode_scoped(key, token, {});
    }
};

// Unified 384-bit HMAC-SHA384 authenticated binary cursor (up to 48-byte MAC).
template <std::size_t MacBytes, typename... Fields>
struct SignedCursor384 {
    static_assert(MacBytes > 0 && MacBytes <= 48);
    static constexpr std::size_t PayloadBytes = (0uz + ... + detail::CursorFieldCodec<Fields>::Size);

    [[nodiscard]] static std::string encode_scoped(
        std::span<const std::uint8_t> key,
        std::string_view scope,
        const Fields&... vals) {
        std::vector<std::uint8_t> buf(PayloadBytes + scope.size() + MacBytes);
        std::size_t off = 0;
        ((detail::CursorFieldCodec<Fields>::write(buf.data() + off, vals), off += detail::CursorFieldCodec<Fields>::Size), ...);
        if (!scope.empty()) std::memcpy(buf.data() + off, scope.data(), scope.size());
        auto mac = hmac_sha384(key, std::span<const std::uint8_t>(buf.data(), PayloadBytes + scope.size()));
        std::memcpy(buf.data() + PayloadBytes + scope.size(), mac.data(), MacBytes);
        return base64url_encode(buf);
    }

    [[nodiscard]] static std::string encode(std::span<const std::uint8_t> key, const Fields&... vals) {
        return encode_scoped(key, {}, vals...);
    }

    [[nodiscard]] static std::optional<std::tuple<Fields...>> decode_scoped(
        std::span<const std::uint8_t> key,
        std::string_view token,
        std::string_view expected_scope) {
        auto raw = base64url_decode(token);
        if (!raw || raw->size() != PayloadBytes + expected_scope.size() + MacBytes) return std::nullopt;
        const std::size_t signed_len = PayloadBytes + expected_scope.size();
        auto mac = hmac_sha384(key, std::span<const std::uint8_t>(raw->data(), signed_len));
        if (!fixed_time_equals(std::span<const std::uint8_t>(raw->data() + signed_len, MacBytes),
                               std::span<const std::uint8_t>(mac.data(), MacBytes))) {
            return std::nullopt;
        }
        if (!expected_scope.empty() &&
            std::string_view(reinterpret_cast<const char*>(raw->data() + PayloadBytes), expected_scope.size()) != expected_scope) {
            return std::nullopt;
        }
        std::size_t off = 0;
        std::tuple<Fields...> out{};
        auto read_one = [&]<typename F>(F& dst) {
            dst = detail::CursorFieldCodec<F>::read(raw->data() + off);
            off += detail::CursorFieldCodec<F>::Size;
        };
        std::apply([&](auto&... elem) { (read_one(elem), ...); }, out);
        return out;
    }

    [[nodiscard]] static std::optional<std::tuple<Fields...>> decode(
        std::span<const std::uint8_t> key,
        std::string_view token) {
        return decode_scoped(key, token, {});
    }
};

} // namespace fsus::crypto
