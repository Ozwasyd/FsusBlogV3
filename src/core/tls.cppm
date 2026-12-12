export module fsus.tls;

import std;
import fsus.types;
import fsus.secure_mem;
import fsus.crypto;
import fsus.pqc;
import fsus.keystore;

export namespace fsus::tls {

// =============================================================================
// IETF TLS 1.3 Post-Quantum & Classical Constants
// =============================================================================
inline constexpr std::uint16_t kCipherAes128GcmSha256 = 0x1301u;
inline constexpr std::uint16_t kCipherAes256GcmSha384 = 0x1302u;

inline constexpr std::uint16_t kGroupSecp256r1        = 0x0017u;
inline constexpr std::uint16_t kGroupX25519           = 0x001Du;
inline constexpr std::uint16_t kGroupMlKem768         = 0x0201u; // FIPS 203 pure ML-KEM-768
inline constexpr std::uint16_t kGroupX25519MlKem768   = 0x11ECu; // IETF hybrid ML-KEM-768 || X25519

inline constexpr std::uint16_t kSigRsaPkcs1Sha256     = 0x0401u;
inline constexpr std::uint16_t kSigEcdsaP256Sha256    = 0x0403u;
inline constexpr std::uint16_t kSigRsaPkcs1Sha384     = 0x0501u;
inline constexpr std::uint16_t kSigEcdsaP384Sha384    = 0x0503u;
inline constexpr std::uint16_t kSigRsaPkcs1Sha512     = 0x0601u;
inline constexpr std::uint16_t kSigRsaPssSha256       = 0x0804u;
inline constexpr std::uint16_t kSigRsaPssSha384       = 0x0805u;
inline constexpr std::uint16_t kSigRsaPssSha512       = 0x0806u;
inline constexpr std::uint16_t kSigEd25519            = 0x0807u;
inline constexpr std::uint16_t kSigMlDsa65            = 0x0905u; // IETF draft-ietf-tls-mldsa

[[nodiscard]] constexpr bool is_pq_group(std::uint16_t group) noexcept {
    return group == kGroupX25519MlKem768 || group == kGroupMlKem768;
}

[[nodiscard]] constexpr std::string_view group_name(std::uint16_t group) noexcept {
    switch (group) {
        case kGroupX25519MlKem768: return "X25519MLKEM768";
        case kGroupMlKem768:       return "MLKEM768";
        case kGroupX25519:         return "X25519";
        case kGroupSecp256r1:      return "secp256r1";
        default:                   return "unknown";
    }
}

// =============================================================================
// X.509 v3 Certificate Parser, Chain/Hostname Verifier & ML-DSA-65 Identity Codec
// =============================================================================
enum class X509PubKeyAlg : std::uint8_t {
    Unknown = 0,
    MlDsa65 = 1,
    Ed25519 = 2,
    EcdsaP256 = 3,
    Rsa = 4,
};

enum class X509SigAlg : std::uint8_t {
    Unknown = 0,
    MlDsa65 = 1,
    Ed25519 = 2,
    EcdsaSha256 = 3,
    EcdsaSha384 = 4,
    RsaPkcs1Sha256 = 5,
    RsaPkcs1Sha384 = 6,
    RsaPkcs1Sha512 = 7,
    RsaPss = 8,
};

struct ParsedX509Cert {
    std::vector<std::uint8_t> raw_der;
    std::vector<std::uint8_t> tbs_der;
    std::vector<std::uint8_t> issuer_der;
    std::vector<std::uint8_t> subject_der;
    std::string subject_cn;
    std::int64_t not_before_unix_s = 0;
    std::int64_t not_after_unix_s = 0;
    bool is_ca = false;

    X509PubKeyAlg pub_alg = X509PubKeyAlg::Unknown;
    std::vector<std::uint8_t> pub_key_raw; // ML-DSA-65 1952B, Ed25519 32B, P-256 65B uncompressed
    std::vector<std::uint8_t> rsa_n;
    std::vector<std::uint8_t> rsa_e;

    X509SigAlg sig_alg = X509SigAlg::Unknown;
    std::uint16_t rsa_pss_hash_bits = 256; // 256, 384, or 512 when sig_alg == RsaPss
    std::vector<std::uint8_t> signature;

    std::vector<std::string> san_dns;
    std::vector<std::vector<std::uint8_t>> san_ips; // 4B IPv4 or 16B IPv6
};

[[nodiscard]] std::optional<ParsedX509Cert> parse_x509_der(std::span<const std::uint8_t> der);

[[nodiscard]] bool verify_x509_hostname(const ParsedX509Cert& cert, std::string_view hostname) noexcept;

[[nodiscard]] bool verify_x509_chain(
    std::span<const std::vector<std::uint8_t>> chain_der,
    std::span<const std::vector<std::uint8_t>> trust_roots_der,
    std::string_view expected_hostname,
    bool check_hostname,
    std::int64_t now_unix_s = 0,
    std::string* out_error = nullptr);

[[nodiscard]] bool verify_tls_certificate_verify(
    const ParsedX509Cert& leaf,
    std::uint16_t sig_scheme,
    std::span<const std::uint8_t> cv_input,
    std::span<const std::uint8_t> signature) noexcept;

// RFC 5929 §4.1 tls-server-end-point channel binding digest (matches PostgreSQL 18 SCRAM-SHA-256-PLUS!)
[[nodiscard]] std::vector<std::uint8_t> compute_tls_server_end_point_hash(
    std::span<const std::uint8_t> leaf_cert_der);

// Unified TLS identity loader supporting ML-DSA-65 (RFC 9881 PKCS#8 DER/PEM/EnvelopeV3), Ed25519, and P-256.
[[nodiscard]] std::optional<crypto::TlsIdentity> load_tls_identity_any(
    std::string_view cert_pem,
    std::span<const std::uint8_t> key_pem_or_der,
    const keystore::MasterKeyring* keyring = nullptr);

// Generates a standards-compliant RFC 9881 X.509 v3 self-signed ML-DSA-65 certificate + keypair.
[[nodiscard]] crypto::TlsIdentity generate_self_signed_mldsa65_identity(
    std::string_view common_name = "localhost",
    std::span<const std::string_view> dns_sans = {},
    std::span<const std::array<std::uint8_t, 4>> ipv4_sans = {});

// Helper for TLS 1.3 CertificateVerify signing across P-256, Ed25519, and ML-DSA-65.
[[nodiscard]] std::vector<std::uint8_t> sign_tls_cert_verify(
    const crypto::TlsIdentity& id,
    std::span<const std::uint8_t> cv_input,
    std::uint16_t& out_sig_scheme);
// Zero-allocation variant writing directly into a caller-provided stack buffer (returns bytes written, 0 on failure).
[[nodiscard]] std::size_t sign_tls_cert_verify_into(
    const crypto::TlsIdentity& id,
    std::span<const std::uint8_t> cv_input,
    std::span<std::uint8_t> out_sig,
    std::uint16_t& out_sig_scheme);

// Process-local wait-free RCU STEK stateless ticket sealer/opener shared by TCP TLS 1.3 and QUIC/HTTP/3.
struct TlsSealedTicketPayload {
    std::uint16_t cipher = 0;
    bool pq_only = false;
    std::array<std::uint8_t, 48> psk{};
    std::size_t psk_len = 0;
    std::int64_t issued_s = 0;
    std::int64_t expires_s = 0;
    std::uint32_t age_add = 0;
    std::string alpn;
    std::string sni;
};

inline constexpr std::uint32_t kDefaultTlsTicketLifetimeS = 3600;
[[nodiscard]] std::vector<std::uint8_t> seal_stateless_session_ticket(const TlsSealedTicketPayload& payload);
[[nodiscard]] bool open_stateless_session_ticket(std::span<const std::uint8_t> wire, TlsSealedTicketPayload& out);

// =============================================================================
// Zero-Allocation Incremental TLS 1.3 Transcript Hasher (SHA-256 / SHA-384)
// =============================================================================
class TlsTranscriptHash {
public:
    TlsTranscriptHash() noexcept { reset(); }

    void reset() noexcept {
        sha256_.reset();
        sha384_.reset();
        mode_ = Mode::Both;
    }

    void select_hash(bool use_sha384) noexcept {
        mode_ = use_sha384 ? Mode::Sha384 : Mode::Sha256;
    }

    void update(std::span<const std::uint8_t> data) noexcept {
        if (data.empty()) return;
        if (mode_ == Mode::Sha384) {
            sha384_.update(data);
        } else if (mode_ == Mode::Sha256) {
            sha256_.update(data);
        } else {
            sha256_.update(data);
            sha384_.update(data);
        }
    }

    void snapshot(std::span<std::uint8_t> out, bool use_sha384) const noexcept {
        if (use_sha384) {
            crypto::Sha384 copy = sha384_;
            const auto d = copy.finalize();
            std::memcpy(out.data(), d.data(), 48);
        } else {
            crypto::Sha256 copy = sha256_;
            const auto d = copy.finalize();
            std::memcpy(out.data(), d.data(), 32);
        }
    }

    void snapshot_with_extra(std::span<const std::uint8_t> extra, std::span<std::uint8_t> out, bool use_sha384) const noexcept {
        if (use_sha384) {
            crypto::Sha384 copy = sha384_;
            if (!extra.empty()) copy.update(extra);
            const auto d = copy.finalize();
            std::memcpy(out.data(), d.data(), 48);
        } else {
            crypto::Sha256 copy = sha256_;
            if (!extra.empty()) copy.update(extra);
            const auto d = copy.finalize();
            std::memcpy(out.data(), d.data(), 32);
        }
    }

    // RFC 8446 §4.4.1: Replace transcript containing CH1 with message_hash(Hash(CH1)).
    void replace_with_current_message_hash(bool use_sha384) noexcept {
        std::array<std::uint8_t, 48> h{};
        const std::size_t hlen = use_sha384 ? 48u : 32u;
        snapshot(std::span(h).first(hlen), use_sha384);
        reset();
        select_hash(use_sha384);
        const std::array<std::uint8_t, 4> hdr = {
            254u, 0u, 0u, static_cast<std::uint8_t>(hlen)
        };
        update(hdr);
        update(std::span(h).first(hlen));
    }

    void init_from_message_hash(std::span<const std::uint8_t> ch1_full, bool use_sha384) noexcept {
        reset();
        select_hash(use_sha384);
        update(ch1_full);
        replace_with_current_message_hash(use_sha384);
    }

    void wipe() noexcept {
        sec::secure_zero(&sha256_, sizeof(sha256_));
        sec::secure_zero(&sha384_, sizeof(sha384_));
        reset();
    }

private:
    enum class Mode : std::uint8_t { Both = 0, Sha256 = 1, Sha384 = 2 };
    crypto::Sha256 sha256_{};
    crypto::Sha384 sha384_{};
    Mode mode_ = Mode::Both;
};

// RFC 8446 §4.6.1 TLS 1.3 Session Resumption Ticket (psk_dhe_ke only; zero 0-RTT early_data)
struct Tls13SessionTicket {
    std::vector<std::uint8_t> ticket;
    std::array<std::uint8_t, 48> psk{};
    std::size_t psk_len = 0;
    std::uint16_t cipher = 0;
    std::uint32_t lifetime_s = 0;
    std::uint32_t age_add = 0;
    std::int64_t received_mono_ms = 0;
    std::string alpn;
    std::string sni;
};

// =============================================================================
// Full-Chain RFC 8446 §5 Native PQ-TLS 1.3 TCP Server & Client State Machines
// =============================================================================
struct TlsTcpServerConfig {
    std::shared_ptr<const crypto::TlsIdentity> identity;
    std::vector<std::string> supported_alpns = {"h2", "http/1.1"};
    bool pq_only = false; // If true (FSUSBLOG_TLS_PQ_ONLY=1), reject classical-only KEX and AES-128-GCM!
};

class Tls13TcpServer {
public:
    static constexpr std::size_t kMaxRecordPlaintext = 16384;
    static constexpr std::size_t kRecordOverhead = 5 + 1 + 16; // header, inner type, AES-GCM tag
    static constexpr std::size_t kBurstMaxParts = 64;
    static constexpr std::size_t kBurstPlaintext = 4 * kMaxRecordPlaintext;
    static constexpr std::size_t kKeyUpdateWireBytes = 5 + kRecordOverhead;
    static constexpr std::size_t kBurstWireBytes = 4 * (kMaxRecordPlaintext + kRecordOverhead) + kKeyUpdateWireBytes;

    explicit Tls13TcpServer(TlsTcpServerConfig cfg);
    ~Tls13TcpServer() noexcept;

    Tls13TcpServer(const Tls13TcpServer&) = delete;
    Tls13TcpServer& operator=(const Tls13TcpServer&) = delete;

    // Securely wipes all cryptographic state and resets buffers for connection-pool reuse.
    void reset_for_reuse(TlsTcpServerConfig cfg) noexcept;

    // Feeds encrypted TCP bytes from the wire.
    // Appends decrypted application bytes to out_app_plain (once handshake completes) and
    // appends outgoing encrypted/handshake TLS records to out_wire_tx.
    // Returns false on fatal TLS error (alert already queued into out_wire_tx when possible).
    [[nodiscard]] bool feed_encrypted(
        std::span<const std::uint8_t> wire_rx,
        std::string& out_app_plain,
        std::vector<std::uint8_t>& out_wire_tx);
    // Direct binary RX overload (e.g., H2-over-TLS decrypting straight into h2.input without intermediate copy).
    [[nodiscard]] bool feed_encrypted_into(
        std::span<const std::uint8_t> wire_rx,
        std::uint8_t* dst,
        std::size_t& dst_end,
        std::size_t dst_cap,
        std::string& overflow_plain,
        std::vector<std::uint8_t>& out_wire_tx);

    // Encrypts application plaintext into one or more RFC 8446 §5 TLS 1.3 application records.
    void encrypt_app_data(std::span<const std::uint8_t> plain, std::vector<std::uint8_t>& out_wire_tx);
    // Zero-copy coalesced scatter-gather encryption packing multiple spans into minimal <=16 KiB TLS 1.3 records.
    void encrypt_app_data_iov(std::span<const std::span<const std::uint8_t>> parts, std::vector<std::uint8_t>& out_wire_tx);
    // Seal one application record plus an optional leading KeyUpdate. A short
    // destination returns zero without writing bytes or changing keys.
    [[nodiscard]] std::size_t encrypt_app_data_into(
        std::span<const std::span<const std::uint8_t>> parts,
        std::uint8_t* dst,
        std::size_t dst_cap) noexcept;

    // Seal up to four application records plus an optional KeyUpdate. The destination must not overlap
    // the input. Rejection returns zero before writing or consuming any record sequence number.
    [[nodiscard]] std::size_t encrypt_app_data_burst(
        std::span<const std::span<const std::uint8_t>> parts, std::span<std::uint8_t> dst) noexcept;

    // Appends an encrypted close_notify alert record.
    void append_close_notify(std::vector<std::uint8_t>& out_wire_tx);

    [[nodiscard]] bool is_complete() const noexcept { return state_ == State::Complete; }
    // Pending wire bytes or an authenticated fragment of a handshake message.
    [[nodiscard]] bool has_partial_input() const noexcept {
        return !peer_closed_ && (!wire_rx_buf_.empty() || hs_rx_head_ < hs_rx_buf_.size());
    }
    [[nodiscard]] bool is_failed() const noexcept { return state_ == State::Failed; }
    [[nodiscard]] bool peer_closed() const noexcept { return peer_closed_; }
    [[nodiscard]] bool resumed_psk() const noexcept { return resumed_psk_; }
    [[nodiscard]] std::uint16_t negotiated_cipher() const noexcept { return cipher_; }
    [[nodiscard]] std::uint16_t negotiated_group() const noexcept { return selected_group_; }
    [[nodiscard]] bool is_pq_kex() const noexcept { return is_pq_group(selected_group_); }
    [[nodiscard]] const std::string& negotiated_alpn() const noexcept { return negotiated_alpn_; }
    [[nodiscard]] const std::string& client_sni() const noexcept { return client_sni_; }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }

private:
    enum class State : std::uint8_t {
        ExpectClientHello = 0,
        ExpectClientHelloAfterHrr = 1,
        ExpectClientFinished = 2,
        Complete = 3,
        Failed = 4,
    };

    struct RecordKeys {
        crypto::AesGcmContext aead{};
        std::array<std::uint8_t, 12> iv{};
        std::uint64_t seq = 0;
        std::array<std::uint8_t, 48> traffic_secret{};
        std::size_t hash_len = 48;
        bool active = false;

        void init(std::uint16_t cipher, std::span<const std::uint8_t> secret) noexcept;
        void rotate(std::uint16_t cipher) noexcept;
        void wipe() noexcept;
    };

    TlsTcpServerConfig cfg_;
    State state_ = State::ExpectClientHello;
    std::uint16_t cipher_ = kCipherAes256GcmSha384;
    std::size_t hash_len_ = 48;
    std::uint16_t selected_group_ = 0;
    std::uint16_t hrr_group_ = 0;
    std::string client_sni_;
    std::string negotiated_alpn_;
    std::string error_;
    bool peer_closed_ = false;
    bool resumed_psk_ = false;

    std::vector<std::uint8_t> wire_rx_buf_;
    std::vector<std::uint8_t> hs_rx_buf_;
    std::size_t hs_rx_head_ = 0;
    TlsTranscriptHash transcript_{};
    std::array<std::uint8_t, 48> client_hs_secret_{};
    std::array<std::uint8_t, 48> server_hs_secret_{};
    std::array<std::uint8_t, 48> master_secret_{};
    std::array<std::uint8_t, 48> th_server_finished_{};

    RecordKeys rx_hs_keys_{};
    RecordKeys tx_hs_keys_{};
    RecordKeys rx_app_keys_{};
    RecordKeys tx_app_keys_{};

    bool fail_with_alert(std::uint8_t alert_desc, std::string_view reason, std::vector<std::uint8_t>& out_tx);
    void write_plaintext_record(std::uint8_t content_type, std::span<const std::uint8_t> payload, std::vector<std::uint8_t>& out_tx);
    void write_encrypted_record(RecordKeys& keys, std::uint8_t inner_type, std::span<const std::uint8_t> payload, std::vector<std::uint8_t>& out_tx);
    [[nodiscard]] bool process_handshake_bytes(std::span<const std::uint8_t> data, bool encrypted, std::vector<std::uint8_t>& out_tx);
    [[nodiscard]] bool handle_client_hello(std::span<const std::uint8_t> full_msg, std::span<const std::uint8_t> body, std::vector<std::uint8_t>& out_tx);
    [[nodiscard]] bool handle_client_finished(std::span<const std::uint8_t> full_msg, std::span<const std::uint8_t> body, std::vector<std::uint8_t>& out_tx);

    void compute_transcript_hash(std::span<std::uint8_t> out) const noexcept;
    void compute_empty_hash(std::span<std::uint8_t> out) const noexcept;
    void hkdf_extract(std::span<const std::uint8_t> salt, std::span<const std::uint8_t> ikm, std::span<std::uint8_t> out) const noexcept;
    void hkdf_expand_label(std::span<const std::uint8_t> secret, std::string_view label, std::span<const std::uint8_t> ctx, std::span<std::uint8_t> out) const noexcept;
    void hmac_hash(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg, std::span<std::uint8_t> out) const noexcept;
};

struct TlsTcpClientConfig {
    std::string sni;
    std::vector<std::string> alpns; // Empty for PostgreSQL; {"h2", "http/1.1"} for HTTPS
    bool pq_only = false;           // If true, offer ONLY X25519MLKEM768 / ML-KEM-768 and AES-256-GCM-SHA384
    bool verify_peer = true;        // Verify certificate chain against trust_roots_der
    bool verify_hostname = true;    // Verify SNI / hostname against certificate SAN/CN
    std::vector<std::vector<std::uint8_t>> trust_roots_der; // Root CA DER certs
    std::optional<Tls13SessionTicket> resumption_ticket;    // Optional PSK (psk_dhe_ke) resumption ticket
};

class Tls13TcpClient {
public:
    static constexpr std::size_t kMaxRecordPlaintext = 16384;

    explicit Tls13TcpClient(TlsTcpClientConfig cfg);
    ~Tls13TcpClient() noexcept;

    Tls13TcpClient(const Tls13TcpClient&) = delete;
    Tls13TcpClient& operator=(const Tls13TcpClient&) = delete;

    // Emits initial ClientHello record(s) into out_wire_tx.
    void start(std::vector<std::uint8_t>& out_wire_tx);

    // Feeds encrypted bytes from the wire; writes decrypted application bytes to out_app_plain
    // and any response handshake/alert records to out_wire_tx.
    [[nodiscard]] bool feed_encrypted(
        std::span<const std::uint8_t> wire_rx,
        std::vector<std::uint8_t>& out_app_plain,
        std::vector<std::uint8_t>& out_wire_tx);

    void encrypt_app_data(std::span<const std::uint8_t> plain, std::vector<std::uint8_t>& out_wire_tx);
    void encrypt_app_data_iov(std::span<const std::span<const std::uint8_t>> parts, std::vector<std::uint8_t>& out_wire_tx);
    void append_close_notify(std::vector<std::uint8_t>& out_wire_tx);

    [[nodiscard]] bool is_complete() const noexcept { return complete_; }
    [[nodiscard]] bool is_failed() const noexcept { return failed_; }
    [[nodiscard]] bool peer_closed() const noexcept { return peer_closed_; }
    [[nodiscard]] bool resumed_psk() const noexcept { return resumed_psk_; }
    [[nodiscard]] std::uint16_t negotiated_cipher() const noexcept { return cipher_; }
    [[nodiscard]] std::uint16_t negotiated_group() const noexcept { return selected_group_; }
    [[nodiscard]] bool is_pq_kex() const noexcept { return is_pq_group(selected_group_); }
    [[nodiscard]] const std::string& negotiated_alpn() const noexcept { return negotiated_alpn_; }
    [[nodiscard]] const std::vector<std::uint8_t>& peer_leaf_cert_der() const noexcept { return peer_leaf_cert_der_; }
    [[nodiscard]] const std::string& error() const noexcept { return error_; }
    [[nodiscard]] std::optional<Tls13SessionTicket> take_received_ticket() noexcept {
        auto t = std::move(received_ticket_);
        received_ticket_.reset();
        return t;
    }

private:
    struct RecordKeys {
        crypto::AesGcmContext aead{};
        std::array<std::uint8_t, 12> iv{};
        std::uint64_t seq = 0;
        std::array<std::uint8_t, 48> traffic_secret{};
        std::size_t hash_len = 48;
        bool active = false;

        void init(std::uint16_t cipher, std::span<const std::uint8_t> secret) noexcept;
        void rotate(std::uint16_t cipher) noexcept;
        void wipe() noexcept;
    };

    TlsTcpClientConfig cfg_;
    std::uint16_t cipher_ = kCipherAes256GcmSha384;
    std::size_t hash_len_ = 48;
    std::uint16_t selected_group_ = 0;
    std::string negotiated_alpn_;
    std::string error_;
    bool saw_server_hello_ = false;
    bool did_hrr_ = false;
    bool saw_ee_ = false;
    bool saw_cert_ = false;
    bool saw_cv_ = false;
    bool offered_psk_ = false;
    bool resumed_psk_ = false;
    bool complete_ = false;
    bool failed_ = false;
    bool peer_closed_ = false;

    std::array<std::uint8_t, 32> legacy_session_id_{};
    sec::SecretBytes<32> x25519_priv_{};
    std::array<std::uint8_t, 32> x25519_pub_{};
    pqc::MlKem768KeyPair mlkem_kp_{};
    crypto::P256KeyPair p256_kp_{};
    bool has_p256_kp_ = false;

    std::vector<std::uint8_t> wire_rx_buf_;
    std::vector<std::uint8_t> hs_rx_buf_;
    std::size_t hs_rx_head_ = 0;
    TlsTranscriptHash transcript_{};
    std::array<std::uint8_t, 48> handshake_secret_{};
    std::array<std::uint8_t, 48> client_hs_secret_{};
    std::array<std::uint8_t, 48> server_hs_secret_{};
    std::array<std::uint8_t, 48> resumption_master_secret_{};
    std::optional<Tls13SessionTicket> received_ticket_;

    std::vector<std::vector<std::uint8_t>> peer_chain_der_;
    std::vector<std::uint8_t> peer_leaf_cert_der_;
    std::optional<ParsedX509Cert> peer_leaf_parsed_;

    RecordKeys rx_hs_keys_{};
    RecordKeys tx_hs_keys_{};
    RecordKeys rx_app_keys_{};
    RecordKeys tx_app_keys_{};

    bool fail(std::string_view reason) noexcept;
    std::vector<std::uint8_t> build_client_hello(std::uint16_t hrr_group);
    void write_plaintext_record(std::uint8_t content_type, std::span<const std::uint8_t> payload, std::vector<std::uint8_t>& out_tx);
    void write_encrypted_record(RecordKeys& keys, std::uint8_t inner_type, std::span<const std::uint8_t> payload, std::vector<std::uint8_t>& out_tx);
    [[nodiscard]] bool process_handshake_bytes(std::span<const std::uint8_t> data, bool encrypted, std::vector<std::uint8_t>& out_tx);
    [[nodiscard]] bool handle_server_hello(std::span<const std::uint8_t> full_msg, std::span<const std::uint8_t> body, std::vector<std::uint8_t>& out_tx);

    void compute_transcript_hash(std::span<std::uint8_t> out) const noexcept;
    void compute_empty_hash(std::span<std::uint8_t> out) const noexcept;
    void hkdf_extract(std::span<const std::uint8_t> salt, std::span<const std::uint8_t> ikm, std::span<std::uint8_t> out) const noexcept;
    void hkdf_expand_label(std::span<const std::uint8_t> secret, std::string_view label, std::span<const std::uint8_t> ctx, std::span<std::uint8_t> out) const noexcept;
    void hmac_hash(std::span<const std::uint8_t> key, std::span<const std::uint8_t> msg, std::span<std::uint8_t> out) const noexcept;
};

} // namespace fsus::tls
