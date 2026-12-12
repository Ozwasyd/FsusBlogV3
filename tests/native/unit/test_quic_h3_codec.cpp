import std;
import fsus.types;
import fsus.sys;
import fsus.crypto;
import fsus.pqc;
import fsus.tls;
import fsus.http;
import fsus.quic.wire;
import fsus.quic.crypto;
import fsus.quic.tls;
import fsus.quic.connection;
import fsus.http2.hpack;
import fsus.http3.qpack;
import fsus.http3.connection;
import fsus.test;
import fsus.test.http;

using namespace fsus;
using fsus::test::check;
using fsus::test::require;
using fsus::test::resp_body_span;
using fsus::test::resp_header;

namespace {

void test_quic_tls_crypto_and_udp_primitives() {
    auto hex_arr32 = [](std::string_view hex) {
        auto v = from_hex(hex).value();
        check(v.size() == 32, "Expected 32-byte hex vector");
        std::array<std::uint8_t, 32> out{};
        std::memcpy(out.data(), v.data(), 32);
        return out;
    };
    auto hex_arr16 = [](std::string_view hex) {
        auto v = from_hex(hex).value();
        check(v.size() == 16, "Expected 16-byte hex vector");
        std::array<std::uint8_t, 16> out{};
        std::memcpy(out.data(), v.data(), 16);
        return out;
    };
    auto hex_arr12 = [](std::string_view hex) {
        auto v = from_hex(hex).value();
        check(v.size() == 12, "Expected 12-byte hex vector");
        std::array<std::uint8_t, 12> out{};
        std::memcpy(out.data(), v.data(), 12);
        return out;
    };

    // 1. FIPS 180-4 SHA-384 + HMAC-SHA384 + HKDF-SHA384
    {
        auto d384 = crypto::Sha384::hash(as_bytes("abc"));
        check(to_lower_hex(d384) ==
              "cb00753f45a35e8bb5a03d699ac65007272c32ab0eded1631a8b605a43ff5bed8086072ba1e7cc2358baeca134c825a7",
              "SHA-384('abc') matches FIPS 180-4 vector");
        auto prk384 = crypto::hkdf_extract_sha384(as_bytes("salt"), as_bytes("ikm"));
        std::array<std::uint8_t, 32> key384{};
        crypto::hkdf_expand_label_sha384(prk384, "quic key", {}, key384);
        check(key384 != std::array<std::uint8_t, 32>{}, "HKDF-SHA384 Expand-Label produces non-zero key");
    }

    // 2. RFC 7748 §6.1 X25519 Official Diffie-Hellman Test Vector + low-order rejection
    {
        const auto a_priv = hex_arr32("77076d0a7318a57d3c16c17251b26645df4c2f87ebc0992ab177fba51db92c2a");
        const auto a_pub = crypto::x25519_public_from_private(a_priv);
        check(to_lower_hex(a_pub) == "8520f0098930a754748b7ddcb43ef75a0dbf3a0d26381af4eba4a98eaa9b4e6a",
              "RFC 7748 X25519 Alice public key exact match");

        const auto b_priv = hex_arr32("5dab087e624a8a4b79e17f8b83800ee66f3bb1292618b6fd1c2f8b27ff88e0eb");
        const auto b_pub = crypto::x25519_public_from_private(b_priv);
        check(to_lower_hex(b_pub) == "de9edb7d7b7dc1b4d35b61c2ece435373f8343c85b78674dadfc7e146f882b4f",
              "RFC 7748 X25519 Bob public key exact match");

        const auto shared_ab = crypto::x25519_shared_secret(a_priv, b_pub);
        const auto shared_ba = crypto::x25519_shared_secret(b_priv, a_pub);
        check(shared_ab.has_value() && shared_ba.has_value() && *shared_ab == *shared_ba &&
              to_lower_hex(*shared_ab) == "4a5d9d5ba4ce2de1728e3bf480350f25e07e21c947d19e3376f09b3c1e161742",
              "RFC 7748 X25519 shared secret exact match");

        // Low-order peer point (all zeros) must be rejected per RFC 7748 §6.1
        constexpr std::array<std::uint8_t, 32> zero_pub{};
        check(!crypto::x25519_shared_secret(a_priv, zero_pub).has_value(),
              "X25519 rejects all-zero low-order peer public key");
    }

    // 3. P-256 ECDHE agreement + off-curve rejection
    {
        auto kp1 = crypto::p256_generate_keypair();
        auto kp2 = crypto::p256_generate_keypair();
        auto s12 = crypto::p256_ecdhe_shared_secret(kp1.private_scalar, kp2.uncompressed_public);
        auto s21 = crypto::p256_ecdhe_shared_secret(kp2.private_scalar, kp1.uncompressed_public);
        check(s12.has_value() && s21.has_value() && *s12 == *s21, "P-256 ECDHE shared secrets agree");
        auto bad_pub = kp2.uncompressed_public;
        bad_pub[64] ^= 0x01u;
        check(!crypto::p256_ecdhe_shared_secret(kp1.private_scalar, bad_pub).has_value(),
              "P-256 ECDHE rejects off-curve peer public key");
    }

    // 4. NIST SP 800-38D AES-128-GCM official Test Case 4 (60B PT + 20B AAD) & in-place AesGcmContext
    {
        const auto k = hex_arr16("feffe9928665731c6d6a8f9467308308");
        const auto iv = hex_arr12("cafebabefacedbaddecaf888");
        const auto pt = from_hex(
            "d9313225f88406e5a55909c5aff5269a86a7a9531534f7da2e4c303d8a318a72"
            "1c3c0c95956809532fcf0e2449a6b525b16aedf5aa0de657ba637b39").value();
        const auto aad = from_hex("feedfacedeadbeeffeedfacedeadbeefabaddad2").value();
        std::array<std::uint8_t, 16> tag{};
        auto ct = crypto::aes128_gcm_seal(k, iv, pt, aad, tag);
        check(to_lower_hex(ct) ==
              "42831ec2217774244b7221b784d0d49ce3aa212f2c02a4e035c17e2329aca12e"
              "21d514b25466931c7d8f6a5aac84aa051ba30b396a0aac973d58e091" &&
              to_lower_hex(tag) == "5bc94fbc3221a5db94fae95ae7121a47",
              "AES-128-GCM matches NIST SP 800-38D Test Case 4 bit-exact");

        // In-place AesGcmContext seal + open + tamper check (AES-128 & AES-256)
        crypto::AesGcmContext ctx128;
        ctx128.init_aes128(k);
        std::vector<std::uint8_t> buf = pt;
        std::array<std::uint8_t, 16> tag2{};
        ctx128.seal(iv, aad, buf, buf.data(), tag2);
        check(buf == ct && tag2 == tag, "In-place AesGcmContext AES-128 seal matches NIST vector");
        std::array<std::uint8_t, 16> bad_tag = tag2;
        bad_tag[0] ^= 0x80u;
        check(!ctx128.open(iv, aad, buf, bad_tag, buf.data()) && buf == ct,
              "In-place AesGcmContext open rejects tampered tag without modifying ciphertext");
        check(ctx128.open(iv, aad, buf, tag2, buf.data()) && buf == pt,
              "In-place AesGcmContext open decrypts bit-exact");

        // Multi-block (>64B stitched 4-way loop) AES-128-GCM round-trip
        std::vector<std::uint8_t> big(1234, 0xA5u);
        for (std::size_t i = 0; i < big.size(); ++i) big[i] = static_cast<std::uint8_t>(i * 31 + 7);
        std::vector<std::uint8_t> big_buf = big;
        ctx128.seal(iv, aad, big_buf, big_buf.data(), tag2);
        check(big_buf != big && ctx128.open(iv, aad, big_buf, tag2, big_buf.data()) && big_buf == big,
              "4-way stitched AES-128-GCM handles 1234-byte QUIC payload in place");
    }

    // 5. RFC 9001 Appendix A.1 QUIC v1 Initial Secrets + Header Protection Keys Exact Vectors
    {
        const auto dcid = from_hex("8394c8f03e515708").value();
        const auto salt = from_hex("38762cf7f55934b34d179ae6a4c80cadccbb7f0a").value();
        const auto initial_secret = crypto::hkdf_extract_sha256(salt, dcid);
        check(to_lower_hex(initial_secret) == "7db5df06e7a69e432496adedb00851923595221596ae2ae9fb8115c1e9ed0a44",
              "RFC 9001 A.1 initial_secret exact match");

        std::array<std::uint8_t, 32> client_sec{}, server_sec{};
        crypto::hkdf_expand_label_sha256(initial_secret, "client in", {}, client_sec);
        crypto::hkdf_expand_label_sha256(initial_secret, "server in", {}, server_sec);
        check(to_lower_hex(client_sec) == "c00cf151ca5be075ed0ebfb5c80323c42d6b7db67881289af4008f1f6c357aea" &&
              to_lower_hex(server_sec) == "3c199828fd139efd216c155ad844cc81fb82fa8d7446fa7d78be803acdda951b",
              "RFC 9001 A.1 client/server initial secrets exact match");

        std::array<std::uint8_t, 16> c_key{}, c_hp{}, s_key{}, s_hp{};
        std::array<std::uint8_t, 12> c_iv{}, s_iv{};
        crypto::hkdf_expand_label_sha256(client_sec, "quic key", {}, c_key);
        crypto::hkdf_expand_label_sha256(client_sec, "quic iv", {}, c_iv);
        crypto::hkdf_expand_label_sha256(client_sec, "quic hp", {}, c_hp);
        crypto::hkdf_expand_label_sha256(server_sec, "quic key", {}, s_key);
        crypto::hkdf_expand_label_sha256(server_sec, "quic iv", {}, s_iv);
        crypto::hkdf_expand_label_sha256(server_sec, "quic hp", {}, s_hp);
        check(to_lower_hex(c_key) == "1f369613dd76d5467730efcbe3b1a22d" &&
              to_lower_hex(c_iv)  == "fa044b2f42a3fd3b46fb255c" &&
              to_lower_hex(c_hp)  == "9f50449e04a0e810283a1e9933adedd2" &&
              to_lower_hex(s_key) == "cf3a5331653c364c88f0f379b6067e37" &&
              to_lower_hex(s_iv)  == "0ac1493ca1905853b0bba03e" &&
              to_lower_hex(s_hp)  == "c206b8d9b9f0f37644430b490eeaa314",
              "RFC 9001 A.1 client/server quic key, iv, hp exact match");

        // RFC 9001 Appendix A.2 header protection mask check on sample
        const auto sample = hex_arr16("d1b1c98dd7689fb8ec11d242b123dc9b");
        const auto mask = crypto::aes128_ecb_block(c_hp, sample);
        check(to_lower_hex(std::span<const std::uint8_t>(mask.data(), 5)) == "437b9aec36",
              "RFC 9001 A.2 AES-128-ECB header protection mask exact match");
    }

    // 6. Self-signed X.509 v3 P-256 cert + PEM round-trip + Ed25519 PKCS#8 loader
    {
        auto id = crypto::generate_self_signed_p256_identity("localhost");
        check(id.key_type == crypto::TlsKeyType::P256 && id.cert_chain_der.size() == 1 && id.cert_chain_der[0][0] == 0x30,
              "Generated self-signed X.509 v3 P-256 identity");
        const std::string cert_pem = crypto::encode_der_cert_to_pem(id.cert_chain_der[0]);
        auto kp = crypto::p256_load_pkcs8(id.private_key);
        check(kp.has_value(), "Reload P-256 PKCS#8");
        auto reloaded = crypto::load_tls_identity_pem(cert_pem, kp->pkcs8_der);
        check(reloaded.has_value() && reloaded->key_type == crypto::TlsKeyType::P256 &&
              reloaded->private_key == id.private_key && reloaded->cert_chain_der == id.cert_chain_der,
              "TLS identity PEM/PKCS#8 round-trip matches bit-exact");

        // Ed25519 PKCS#8 DER parse check (RFC 8410)
        std::vector<std::uint8_t> ed_pkcs8{
            0x30, 0x2E, 0x02, 0x01, 0x00, 0x30, 0x05, 0x06, 0x03, 0x2B, 0x65, 0x70,
            0x04, 0x22, 0x04, 0x20,
        };
        std::array<std::uint8_t, 32> ed_seed{};
        for (std::size_t i = 0; i < 32; ++i) { ed_seed[i] = static_cast<std::uint8_t>(i + 1); ed_pkcs8.push_back(ed_seed[i]); }
        crypto::TlsKeyType kt = crypto::TlsKeyType::P256;
        auto parsed_ed = crypto::load_tls_private_key(ed_pkcs8, kt);
        check(parsed_ed.has_value() && kt == crypto::TlsKeyType::Ed25519 && *parsed_ed == ed_seed,
              "Ed25519 PKCS#8 private key loader extracts exact 32-byte seed");
    }

    // 7. Non-blocking UDP loopback send/recv + batch recv
    {
        int srv_fd = sys::create_nonblocking_udp_listener("127.0.0.1", 0, false);
        int cli_fd = sys::create_nonblocking_udp_client(false);
        const std::uint16_t port = sys::socket_local_port(srv_fd);
        check(port != 0, "UDP listener bound ephemeral loopback port");
        auto dst = sys::udp_endpoint_from_ip("127.0.0.1", port);
        check(dst.has_value() && dst->is_loopback && dst->to_ip_string() == "127.0.0.1", "Parsed IPv4 loopback UdpEndpoint");

        bool wb = false;
        std::array<std::uint8_t, 64> rx{};
        sys::UdpEndpoint peer{};
        check(sys::udp_recvfrom_nonblocking(srv_fd, rx, peer, wb) == 0 && wb, "Empty UDP recv returns would_block");

        const auto msg1 = as_bytes("fsus-quic-udp-1");
        const auto msg2 = as_bytes("fsus-quic-udp-22");
        check(sys::udp_sendto_nonblocking(cli_fd, msg1, *dst, wb) == static_cast<std::ptrdiff_t>(msg1.size()) && !wb,
              "UDP client sends datagram 1");
        check(sys::udp_sendto_nonblocking(cli_fd, msg2, *dst, wb) == static_cast<std::ptrdiff_t>(msg2.size()) && !wb,
              "UDP client sends datagram 2");

        std::array<std::array<std::uint8_t, 64>, 4> batch_bufs{};
        std::array<std::uint8_t*, 4> ptrs{batch_bufs[0].data(), batch_bufs[1].data(), batch_bufs[2].data(), batch_bufs[3].data()};
        std::array<sys::UdpPacketMeta, 4> meta{};
        std::size_t got = 0;
        for (int retry = 0; retry < 20 && got < 2; ++retry) {
            std::size_t n = sys::udp_recv_batch(srv_fd, std::span(ptrs).subspan(got), 64, std::span(meta).subspan(got), wb);
            got += n;
            if (got < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        check(got == 2 && meta[0].size == msg1.size() && meta[1].size == msg2.size() &&
              std::ranges::equal(std::span(batch_bufs[0].data(), meta[0].size), msg1) &&
              std::ranges::equal(std::span(batch_bufs[1].data(), meta[1].size), msg2) &&
              meta[0].peer.is_loopback && meta[0].peer.port != 0,
              "UDP batch recv receives both datagrams bit-exact with loopback peer address");

        sys::UdpReceiveBatch receiver(ptrs, batch_bufs[0].size());
        const auto port_from = meta[0].peer.port;
        const auto receive_one = [&] {
            for (int retry = 0; retry < 20; ++retry) {
                if (receiver.receive(srv_fd, std::span(meta).first(1), wb) == 1) return true;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            return false;
        };
        std::array<std::uint8_t, 65> large{};
        require(sys::udp_sendto_nonblocking(cli_fd, large, *dst, wb) == 65 &&
                sys::udp_sendto_nonblocking(cli_fd, msg2, *dst, wb) == static_cast<std::ptrdiff_t>(msg2.size()),
                "Send an oversized datagram before a valid one");
        check(receive_one() && !wb && meta[0].truncated && !meta[0].data && meta[0].size == 0,
              "A truncated UDP datagram never exposes a parseable prefix");
        check(receive_one() && !wb && !meta[0].truncated && meta[0].size == msg2.size() &&
              meta[0].data == batch_bufs[0].data() && meta[0].peer.is_loopback && meta[0].peer.port == port_from &&
              std::ranges::equal(std::span(batch_bufs[0]).first(meta[0].size), msg2),
              "Reusing the slot restores the address, length and flags");
        check(receiver.receive(srv_fd, meta, wb) == 0 && wb, "An empty prepared batch reports would-block");

        sys::close_fd(cli_fd);
        sys::close_fd(srv_fd);
    }

    std::cout << "  [PASS] QUIC/TLS 1.3 Crypto & UDP Primitives (SHA-384, RFC 7748 X25519, P-256 ECDHE, NIST AES-128-GCM, RFC 9001 A.1/A.2, X.509 v3, Nonblocking UDP)\n";
}

void test_quic_wire_and_packet_crypto() {
    using namespace quic;

    // 1. RFC 9000 §A.1 VarInt exact vectors
    {
        const std::pair<std::uint64_t, std::string_view> vectors[] = {
            {37ULL, "25"},
            {15293ULL, "7bbd"},
            {494878333ULL, "9d7f3e7d"},
            {151288809941952652ULL, "c2197c5eff14e88c"},
        };
        for (const auto& [val, hex] : vectors) {
            std::vector<std::uint8_t> enc;
            append_varint(enc, val);
            check(to_lower_hex(enc) == hex, "QUIC varint encoding matches RFC 9000 A.1");
            std::size_t pos = 0;
            std::uint64_t dec = 0;
            check(read_varint(enc, pos, dec) && pos == enc.size() && dec == val, "QUIC varint decoding matches RFC 9000 A.1");
        }
        // RFC 9000 §16: non-minimal 2-byte encoding of 37 (`40 25`) must still decode to 37 cleanly
        const auto non_min = from_hex("4025").value();
        std::size_t pos = 0;
        std::uint64_t val = 0;
        check(read_varint(non_min, pos, val) && pos == 2 && val == 37, "QUIC varint accepts non-minimal encodings");
    }

    // 2. RFC 9000 Appendix A.3 Packet Number Reconstruction exact vector
    {
        check(decode_packet_number(0xa82f30eaULL, 0x9b32u, 16) == 0xa82f9b32ULL,
              "RFC 9000 A.3 packet number reconstruction exact match");
        check(packet_number_length(0, std::nullopt) == 1 &&
              packet_number_length(200, 0ULL) == 2 &&
              packet_number_length(40000, 0ULL) == 3,
              "RFC 9000 A.2 packet number encoding lengths");
    }

    // 3. QUIC Frame Codec (all frame types round-trip + multi-range ACK + malformed rejection)
    {
        std::array<std::uint8_t, 512> buf{};
        std::size_t len = 0;
        len += write_ping_frame(std::span(buf).subspan(len));
        const std::array<AckRange, 3> ranges{{{100, 105}, {90, 95}, {10, 12}}};
        len += write_ack_frame(std::span(buf).subspan(len), ranges, 42);
        len += write_crypto_frame(std::span(buf).subspan(len), 16, as_bytes("client-hello-frag"));
        len += write_stream_frame(std::span(buf).subspan(len), 4, 128, as_bytes("http3-body"), true, true);
        len += write_max_data_frame(std::span(buf).subspan(len), 4 * 1024 * 1024);
        len += write_max_stream_data_frame(std::span(buf).subspan(len), 4, 512 * 1024);
        len += write_max_streams_frame(std::span(buf).subspan(len), true, 64);
        len += write_reset_stream_frame(std::span(buf).subspan(len), 8, 0x010C, 2048);
        len += write_stop_sending_frame(std::span(buf).subspan(len), 12, 0x010C);
        constexpr std::array<std::uint8_t, 8> pchal{1, 2, 3, 4, 5, 6, 7, 8};
        len += write_path_challenge_frame(std::span(buf).subspan(len), pchal);
        len += write_path_response_frame(std::span(buf).subspan(len), pchal);
        constexpr std::array<std::uint8_t, 16> rtok{0xAA};
        const auto ncid = ConnectionId::from_span(as_bytes("cid12345")).value();
        len += write_new_connection_id_frame(std::span(buf).subspan(len), 2, 1, ncid, rtok);
        len += write_handshake_done_frame(std::span(buf).subspan(len));
        len += write_connection_close_frame(std::span(buf).subspan(len), false, transport_error::ProtocolViolation, 0x06, "bad");
        // Trailing padding
        buf[len++] = 0; buf[len++] = 0; buf[len++] = 0;

        std::size_t pos = 0;
        ParsedFrame f{};
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::Ping, "Parse PING");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::Ack &&
              f.largest_acked == 105 && f.ack_delay == 42 && f.ack_ranges().size() == 3 &&
              f.ack_ranges()[0].smallest == 100 && f.ack_ranges()[1].largest == 95 && f.ack_ranges()[1].smallest == 90 &&
              f.ack_ranges()[2].largest == 12 && f.ack_ranges()[2].smallest == 10, "Parse multi-range ACK");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::Crypto &&
              f.ack_ranges().empty() && f.offset == 16 && std::ranges::equal(f.data, as_bytes("client-hello-frag")), "Parse CRYPTO");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::Stream &&
              f.stream_id == 4 && f.offset == 128 && f.fin && std::ranges::equal(f.data, as_bytes("http3-body")), "Parse STREAM");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::MaxData && f.value == 4 * 1024 * 1024, "Parse MAX_DATA");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::MaxStreamData && f.stream_id == 4 && f.value == 512 * 1024, "Parse MAX_STREAM_DATA");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::MaxStreamsBidi && f.value == 64, "Parse MAX_STREAMS");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::ResetStream && f.stream_id == 8 && f.value == 0x010C && f.value2 == 2048, "Parse RESET_STREAM");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::StopSending && f.stream_id == 12 && f.value == 0x010C, "Parse STOP_SENDING");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::PathChallenge && f.path_data == pchal, "Parse PATH_CHALLENGE");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::PathResponse && f.path_data == pchal, "Parse PATH_RESPONSE");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::NewConnectionId && f.value == 2 && f.value2 == 1 && f.new_cid == ncid && f.reset_token == rtok, "Parse NEW_CONNECTION_ID");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::HandshakeDone, "Parse HANDSHAKE_DONE");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::ConnectionCloseTransport &&
              f.value == transport_error::ProtocolViolation && f.value2 == 0x06 && std::ranges::equal(f.data, as_bytes("bad")), "Parse CONNECTION_CLOSE");
        check(parse_frame(std::span(buf).first(len), pos, f) && f.kind == FrameKind::Padding && pos == len, "Parse coalesced PADDING");

        constexpr std::array<std::uint8_t, 10> partial_ack{0x02, 5, 0, 0, 0, 0x03, 7, 0, 0, 0};
        std::size_t ack_pos = 0;
        require(parse_frame(partial_ack, ack_pos, f) && f.ack_ranges().size() == 1 &&
                f.ack_ranges().front().largest == 5 && f.data.empty() && !f.fin,
                "A reused frame publishes only the new ACK ranges");
        check(!parse_frame(partial_ack, ack_pos, f) && f.ack_ranges().empty(),
              "A truncated ECN counter cannot expose a partial or previous ACK");

        // Reject unknown frame type
        constexpr std::array<std::uint8_t, 2> bad_frame{0x3F, 0x00};
        std::size_t bpos = 0;
        check(!parse_frame(bad_frame, bpos, f), "Reject unknown QUIC frame type");
    }

    // 4. QUIC Transport Parameters round-trip + GREASE skip + invalid rejection
    {
        TransportParameters tp{};
        tp.original_destination_connection_id = ConnectionId::from_span(as_bytes("origdcid")).value();
        tp.initial_source_connection_id = ConnectionId::from_span(as_bytes("initscid")).value();
        tp.max_idle_timeout_ms = 30'000;
        tp.initial_max_data = 2 * 1024 * 1024;
        tp.initial_max_stream_data_bidi_remote = 512 * 1024;
        tp.initial_max_streams_bidi = 64;
        tp.disable_active_migration = true;
        auto encoded = encode_transport_parameters(tp);
        // Append an unknown GREASE transport parameter (id = 0x1B07, 2 bytes)
        append_varint(encoded, 0x1B07ULL);
        append_varint(encoded, 2);
        encoded.push_back(0xDE); encoded.push_back(0xAD);

        TransportParameters decoded{};
        check(decode_transport_parameters(encoded, decoded) &&
              decoded.original_destination_connection_id == tp.original_destination_connection_id &&
              decoded.initial_source_connection_id == tp.initial_source_connection_id &&
              decoded.max_idle_timeout_ms == 30'000 &&
              decoded.initial_max_data == 2 * 1024 * 1024 &&
              decoded.initial_max_stream_data_bidi_remote == 512 * 1024 &&
              decoded.initial_max_streams_bidi == 64 &&
              decoded.disable_active_migration,
              "QUIC TransportParameters round-trip preserves all values and ignores GREASE");

        // Reject max_udp_payload_size < 1200 (RFC 9000 §18.2)
        std::vector<std::uint8_t> bad_tp;
        append_varint(bad_tp, 0x03);
        append_varint(bad_tp, 2);
        append_varint(bad_tp, 1000);
        check(!decode_transport_parameters(bad_tp, decoded), "Reject max_udp_payload_size < 1200");
    }

    // 5. QUIC Packet Protection (Initial + Handshake + Coalesced + 1-RTT AES-128 & AES-256 + Key Phase Rotation)
    {
        const auto dcid_raw = from_hex("8394c8f03e515708").value();
        const auto dcid = ConnectionId::from_span(dcid_raw).value();
        const auto scid = ConnectionId::from_span(as_bytes("srv12345")).value();
        const auto init_keys = derive_initial_keys(dcid.span());

        // Cross-check RFC 9001 A.2 header mask via PacketKeys directly
        const auto sample_vec = from_hex("d1b1c98dd7689fb8ec11d242b123dc9b").value();
        std::array<std::uint8_t, 16> sample{};
        std::memcpy(sample.data(), sample_vec.data(), 16);
        check(to_lower_hex(init_keys.client.header_mask(sample)) == "437b9aec36",
              "PacketKeys::header_mask matches RFC 9001 Appendix A.2 exact bytes");

        // Build coalesced datagram: [Client Initial (pn=2)] + [Handshake (pn=0)]
        std::array<std::uint8_t, 512> dgram{};
        std::size_t p1_pn_off = 0;
        const std::string p1_payload = "CRYPTO_CLIENT_HELLO_PAYLOAD_0123456789";
        const std::size_t p1_hdr = write_long_header(dgram, PacketType::Initial, dcid, scid, {}, 2, 2, p1_payload.size(), p1_pn_off);
        std::memcpy(dgram.data() + p1_hdr, p1_payload.data(), p1_payload.size());
        const std::size_t p1_total = p1_hdr + p1_payload.size() + AeadTagSize;
        check(protect_packet(init_keys.client, std::span(dgram).first(p1_total), p1_hdr, p1_pn_off, 2, 2, p1_payload.size()),
              "Protect Client Initial packet in place");

        // Second coalesced packet: Handshake with AES-256-GCM-SHA384
        PacketKeys hs_keys{};
        std::array<std::uint8_t, 48> hs_sec{};
        for (std::size_t i = 0; i < 48; ++i) hs_sec[i] = static_cast<std::uint8_t>(i * 7 + 3);
        hs_keys.init_from_secret(CipherSuite::Aes256GcmSha384, hs_sec);
        const std::string p2_payload = "HANDSHAKE_FINISHED_PAYLOAD_ABCDEF";
        std::size_t p2_pn_off = 0;
        const std::size_t p2_hdr = write_long_header(std::span(dgram).subspan(p1_total), PacketType::Handshake, dcid, scid, {}, 0, 1, p2_payload.size(), p2_pn_off);
        std::memcpy(dgram.data() + p1_total + p2_hdr, p2_payload.data(), p2_payload.size());
        const std::size_t p2_total = p2_hdr + p2_payload.size() + AeadTagSize;
        check(protect_packet(hs_keys, std::span(dgram).subspan(p1_total, p2_total), p2_hdr, p2_pn_off, 1, 0, p2_payload.size()),
              "Protect coalesced Handshake AES-256-GCM packet in place");

        // Parse & decrypt both coalesced packets cleanly
        const std::size_t dgram_len = p1_total + p2_total;
        ParsedPacketHeader h1{};
        check(parse_packet_header(std::span(dgram).first(dgram_len), scid.len, h1) &&
              h1.type == PacketType::Initial && h1.dcid == dcid && h1.scid == scid && h1.payload_end == p1_total,
              "Parse first coalesced Initial packet boundary");
        std::uint64_t pn1 = 999;
        std::size_t off1 = 0, len1 = 0;
        check(unprotect_packet(init_keys.client, std::span(dgram).first(h1.payload_end), h1.pn_offset, 0, pn1, off1, len1) &&
              pn1 == 2 && len1 == p1_payload.size() &&
              std::ranges::equal(std::span(dgram).subspan(off1, len1), as_bytes(p1_payload)),
              "Unprotect Client Initial packet recovers exact PN and payload");

        ParsedPacketHeader h2{};
        auto tail = std::span(dgram).subspan(h1.payload_end, dgram_len - h1.payload_end);
        check(parse_packet_header(tail, scid.len, h2) && h2.type == PacketType::Handshake && h2.payload_end == p2_total,
              "Parse second coalesced Handshake packet boundary");
        std::uint64_t pn2 = 999;
        std::size_t off2 = 0, len2 = 0;
        check(unprotect_packet(hs_keys, tail.first(h2.payload_end), h2.pn_offset, 0, pn2, off2, len2) &&
              pn2 == 0 && len2 == p2_payload.size() &&
              std::ranges::equal(tail.subspan(off2, len2), as_bytes(p2_payload)),
              "Unprotect Handshake AES-256-GCM packet recovers exact PN and payload");

        // 1-RTT Short Header + Key Phase 0 -> 1 Rotation (RFC 9001 §6)
        PacketKeys app0 = init_keys.server;
        PacketKeys app1 = derive_next_key_phase(app0);
        std::array<std::uint8_t, 128> pkt1{};
        const std::string app_msg = "HTTP3_STREAM_FRAME_DATA_KEY_PHASE_1";
        std::size_t s_pn_off = 0;
        const std::size_t s_hdr = write_short_header(pkt1, scid, true, 42, 2, s_pn_off);
        std::memcpy(pkt1.data() + s_hdr, app_msg.data(), app_msg.size());
        const std::size_t s_total = s_hdr + app_msg.size() + AeadTagSize;
        check(protect_packet(app1, std::span(pkt1).first(s_total), s_hdr, s_pn_off, 2, 42, app_msg.size()),
              "Protect 1-RTT packet with rotated Key Phase 1");

        ParsedPacketHeader hs{};
        check(parse_packet_header(std::span(pkt1).first(s_total), scid.len, hs) && hs.type == PacketType::OneRtt && hs.dcid == scid,
              "Parse 1-RTT short header");
        UnprotectedHeaderInfo uinfo{};
        // Note: Header protection uses app0.hp (unchanged across key updates per RFC 9001 §6.1!)
        check(remove_header_protection(app0, std::span(pkt1).first(s_total), hs.pn_offset, 40, uinfo) &&
              uinfo.packet_number == 42 && uinfo.key_phase == true,
              "1-RTT header protection key remains valid across Key Phase 0 -> 1 update");
        std::size_t app_len = 0;
        check(!decrypt_packet_payload(app0, std::span(pkt1).first(s_total), uinfo, app_len),
              "Old key phase 0 rejects key phase 1 ciphertext");
        check(decrypt_packet_payload(app1, std::span(pkt1).first(s_total), uinfo, app_len) &&
              app_len == app_msg.size() &&
              std::ranges::equal(std::span(pkt1).subspan(uinfo.header_len, app_len), as_bytes(app_msg)),
              "Rotated key phase 1 decrypts 1-RTT payload bit-exact");
    }

    std::cout << "  [PASS] QUIC v1 Wire, Frames, Transport Parameters & Packet Crypto (RFC 9000 A.1/A.3, RFC 9001 A.2/Key-Phase, Coalesced AES-128/256-GCM)\n";
}

void test_quic_tls13_handshake() {
    using namespace quic;
    auto p256_id = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));

    // Build an Ed25519 identity fixture to verify Ed25519 CertificateVerify signing path
    auto ed_id = std::make_shared<crypto::TlsIdentity>(*p256_id);
    ed_id->key_type = crypto::TlsKeyType::Ed25519;
    crypto::fill_random(ed_id->private_key);

    // Build an authentic RFC 9881 ML-DSA-65 X.509 v3 self-signed identity fixture
    auto mldsa_id = std::make_shared<crypto::TlsIdentity>(tls::generate_self_signed_mldsa65_identity("localhost"));

    auto run_handshake = [&](const std::shared_ptr<const crypto::TlsIdentity>& id,
                             CipherSuite pref_cs, std::uint16_t share_group, bool expect_hrr,
                             bool pq_only = false) {
        TlsServerConfig scfg{};
        scfg.identity = id;
        scfg.alpn = "h3";
        scfg.pq_only = pq_only;
        scfg.local_transport_params.initial_max_data = 2 * 1024 * 1024;
        scfg.local_transport_params.initial_source_connection_id = ConnectionId::from_span(as_bytes("srv00001")).value();
        scfg.local_transport_params.original_destination_connection_id = ConnectionId::from_span(as_bytes("origdcid")).value();

        TlsClientConfig ccfg{};
        ccfg.sni = "localhost";
        ccfg.alpn = "h3";
        ccfg.preferred_cipher = pref_cs;
        ccfg.key_share_group = share_group;
        ccfg.pq_only = pq_only;
        ccfg.local_transport_params.initial_max_data = 1024 * 1024;
        ccfg.local_transport_params.initial_source_connection_id = ConnectionId::from_span(as_bytes("cli00001")).value();

        Tls13QuicServer srv(scfg);
        Tls13QuicClient cli(ccfg);
        TlsClientOutput cout{};
        check(cli.start(cout) && !cout.initial_crypto.empty(), "TLS 1.3 client emits ClientHello");

        TlsHandshakeOutput sout{};
        check(srv.on_crypto_data(EncryptionLevel::Initial, cout.initial_crypto, sout),
              "TLS 1.3 server accepts ClientHello");
        check(sout.sent_hello_retry_request == expect_hrr, "HelloRetryRequest expectation matches");

        if (expect_hrr) {
            TlsClientOutput cout2{};
            check(cli.on_crypto_data(EncryptionLevel::Initial, sout.initial_crypto, cout2) &&
                  !cout2.initial_crypto.empty(), "TLS 1.3 client responds to HelloRetryRequest with CH2");
            sout = TlsHandshakeOutput{};
            check(srv.on_crypto_data(EncryptionLevel::Initial, cout2.initial_crypto, sout) &&
                  !sout.sent_hello_retry_request, "TLS 1.3 server completes ServerHello flight after HRR");
        }

        check(sout.client_handshake_keys && sout.server_handshake_keys &&
              sout.client_app_keys && sout.server_app_keys &&
              !sout.initial_crypto.empty() && !sout.handshake_crypto.empty(),
              "TLS 1.3 server derives Handshake + 1-RTT keys and emits EE/Cert/CV/Finished");

        TlsClientOutput cout3{};
        check(cli.on_crypto_data(EncryptionLevel::Initial, sout.initial_crypto, cout3) &&
              cout3.client_handshake_keys && cout3.server_handshake_keys,
              "TLS 1.3 client processes ServerHello and derives Handshake keys");
        check(cli.on_crypto_data(EncryptionLevel::Handshake, sout.handshake_crypto, cout3) &&
              cout3.handshake_complete && cout3.client_app_keys && cout3.server_app_keys &&
              !cout3.handshake_crypto.empty(),
              "TLS 1.3 client verifies Server Finished and derives 1-RTT keys");

        TlsHandshakeOutput sout2{};
        check(srv.on_crypto_data(EncryptionLevel::Handshake, cout3.handshake_crypto, sout2) &&
              sout2.handshake_complete && srv.is_complete(),
              "TLS 1.3 server verifies Client Finished and completes handshake");
        // Server enforces NIST Level-3 preference (TLS_AES_256_GCM_SHA384 whenever offered by client).
        const CipherSuite expected_cs = CipherSuite::Aes256GcmSha384;
        check(srv.selected_cipher() == expected_cs && cli.negotiated_cipher() == expected_cs &&
              srv.negotiated_alpn() == "h3" && cli.negotiated_alpn() == "h3" &&
              srv.client_sni() == "localhost" &&
              srv.peer_transport_params().initial_max_data == 1024 * 1024 &&
              cli.peer_transport_params().initial_max_data == 2 * 1024 * 1024,
              "Negotiated cipher, ALPN, SNI, and bidirectional QUIC transport parameters match");

        // Cross-check 1-RTT packet protection key parity: server seals -> client opens!
        const auto dcid = ConnectionId::from_span(as_bytes("cli00001")).value();
        std::array<std::uint8_t, 128> pkt{};
        const std::string payload = "HELLO_HTTP3_OVER_TLS13_1RTT";
        std::size_t pn_off = 0;
        const std::size_t hlen = write_short_header(pkt, dcid, false, 7, 1, pn_off);
        std::memcpy(pkt.data() + hlen, payload.data(), payload.size());
        const std::size_t total = hlen + payload.size() + AeadTagSize;
        check(protect_packet(*sout.server_app_keys, std::span(pkt).first(total), hlen, pn_off, 1, 7, payload.size()),
              "Server seals 1-RTT packet with derived application traffic key");
        std::uint64_t pn = 0;
        std::size_t poff = 0, plen = 0;
        check(unprotect_packet(*cout3.server_app_keys, std::span(pkt).first(total), pn_off, 0, pn, poff, plen) &&
              pn == 7 && plen == payload.size() &&
              std::ranges::equal(std::span(pkt).subspan(poff, plen), as_bytes(payload)),
              "Client opens server 1-RTT packet bit-exact (confirms full TLS 1.3 key schedule parity)");
    };

    // 1. Hybrid Post-Quantum X25519MLKEM768 (0x11EC) + TLS_AES_256_GCM_SHA384 + ML-DSA-65 (0x0905)
    run_handshake(mldsa_id, CipherSuite::Aes256GcmSha384, tls::kGroupX25519MlKem768, false, true);
    // 2. Pure Post-Quantum ML-KEM-768 (0x0201) + TLS_AES_256_GCM_SHA384 + ML-DSA-65 (0x0905)
    run_handshake(mldsa_id, CipherSuite::Aes256GcmSha384, tls::kGroupMlKem768, false, true);
    // 3. Classical X25519 + ECDSA P-256 (server upgrades cipher to TLS_AES_256_GCM_SHA384)
    run_handshake(p256_id, CipherSuite::Aes128GcmSha256, 0x001D, false);
    // 4. P-256 ECDHE + TLS_AES_256_GCM_SHA384 + ECDSA P-256
    run_handshake(p256_id, CipherSuite::Aes256GcmSha384, 0x0017, false);
    // 5. Empty key_share -> HelloRetryRequest -> X25519MLKEM768 + Ed25519 CertificateVerify
    run_handshake(ed_id, CipherSuite::Aes256GcmSha384, 0, true);

    // 6. Anti-downgrade: pq_only server forces HRR to X25519MLKEM768 when client sends classical X25519 key_share
    {
        TlsServerConfig scfg{};
        scfg.identity = mldsa_id;
        scfg.alpn = "h3";
        scfg.pq_only = true;
        TlsClientConfig ccfg{};
        ccfg.alpn = "h3";
        ccfg.key_share_group = 0x001D;
        ccfg.pq_only = false;
        Tls13QuicServer srv(scfg);
        Tls13QuicClient cli(ccfg);
        TlsClientOutput cout{};
        check(cli.start(cout), "Start hybrid-capable client offering X25519 share");
        TlsHandshakeOutput sout{};
        check(srv.on_crypto_data(EncryptionLevel::Initial, cout.initial_crypto, sout) &&
              sout.sent_hello_retry_request,
              "PQ-only QUIC server forces HRR to X25519MLKEM768 when client sends classical X25519 key_share");
    }

    // 4. Fail-closed checks: ALPN mismatch & tampered Client Finished
    {
        TlsServerConfig scfg{};
        scfg.identity = p256_id;
        scfg.alpn = "h3";
        TlsClientConfig ccfg{};
        ccfg.alpn = "h2"; // Wrong ALPN!
        Tls13QuicServer srv(scfg);
        Tls13QuicClient cli(ccfg);
        TlsClientOutput cout{};
        check(cli.start(cout), "Start wrong-ALPN client");
        TlsHandshakeOutput sout{};
        check(!srv.on_crypto_data(EncryptionLevel::Initial, cout.initial_crypto, sout) &&
              srv.quic_error_code() == transport_error::CryptoErrorBase + tls_alert::NoApplicationProtocol,
              "ALPN mismatch fails closed with no_application_protocol alert");
    }
    {
        TlsServerConfig scfg{};
        scfg.identity = p256_id;
        TlsClientConfig ccfg{};
        Tls13QuicServer srv(scfg);
        Tls13QuicClient cli(ccfg);
        TlsClientOutput cout{};
        check(cli.start(cout), "Start tamper-Finished client");
        TlsHandshakeOutput sout{};
        check(srv.on_crypto_data(EncryptionLevel::Initial, cout.initial_crypto, sout), "ServerHello succeeds");
        TlsClientOutput cout2{};
        check(cli.on_crypto_data(EncryptionLevel::Initial, sout.initial_crypto, cout2) &&
              cli.on_crypto_data(EncryptionLevel::Handshake, sout.handshake_crypto, cout2), "Client produces Finished");
        cout2.handshake_crypto.back() ^= 0xFFu; // Tamper client Finished MAC
        TlsHandshakeOutput sout2{};
        check(!srv.on_crypto_data(EncryptionLevel::Handshake, cout2.handshake_crypto, sout2) &&
              srv.quic_error_code() == transport_error::CryptoErrorBase + tls_alert::DecryptError,
              "Tampered Client Finished fails closed with decrypt_error alert");
    }

    std::cout << "  [PASS] Native TLS 1.3 QUIC Handshake (X25519/P-256, AES-128/256-GCM, ECDSA/Ed25519, HelloRetryRequest, 1-RTT Key Parity, Fail-Closed Alerts)\n";
}

// Use the real production threshold and authenticated packets, without
// lowering limits or injecting synthetic sequence numbers into the transport.
void test_quic_key_update_soak() {
    using namespace quic;
    std::int64_t now = 1'000'000'000LL;
    const auto local = ConnectionId::from_span(as_bytes("client01")).value();
    const auto initial = ConnectionId::from_span(as_bytes("initial1")).value();
    const auto remote = ConnectionId::from_span(as_bytes("server01")).value();
    QuicConnectionConfig cfg{};
    cfg.role = QuicRole::Client;
    cfg.client_preferred_cipher = CipherSuite::Aes128GcmSha256;
    QuicConnection cli(cfg, local, initial, now);
    cfg.role = QuicRole::Server;
    cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    QuicConnection srv(cfg, remote, initial, local, now);
    const auto exchange = [&]() {
        cli.on_timeout(now);
        srv.on_timeout(now);
        cli.poll_transmit(now, [&](auto dg) { return srv.on_datagram(dg, now); });
        now += 50'000;
        srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); });
        now += 50'000;
    };
    for (int i = 0; i < 20; ++i) {
        exchange();
        now += 5'000'000;
    }
    check(cli.is_established() && srv.is_established(), "Key limit soak handshake");
    const auto sid = cli.open_local_uni_stream().value();
    constexpr std::size_t rounds = (1ULL << 22) + 128;
    std::vector<std::uint8_t> output;
    output.reserve(rounds);
    bool fin = false;
    for (std::size_t i = 0; i < rounds; ++i) {
        const std::array byte{static_cast<std::uint8_t>(i * 13 + i / 271)};
        check(cli.write_stream(sid, byte, i + 1 == rounds) == 1, "Key limit soak write");
        exchange();
        check(srv.read_stream(sid, output, 1, fin) == 1 && output.back() == byte.front() &&
              fin == (i + 1 == rounds), "Key limit soak delivers every byte and FIN");
        if (i == (1ULL << 21)) check(cli.stats().key_updates == 0, "Early rotation is unnecessary");
    }
    const auto cs = cli.stats(), ss = srv.stats();
    check(ss.packets_in >= rounds && ss.key_updates == 1 && cs.key_updates == 1 &&
          !cs.failed_auth && !ss.failed_auth && ss.recovery_slots <= 16 && cs.recovery_slots <= 16,
          "Automatic 1-RTT rotation at the actual AES-GCM threshold bounds recovery storage");
}

void test_stream_slots() {
    struct Slot {
        std::uint64_t id = 0;
        std::size_t slot_idx = 0;
        bool dirty = false;
        void reset_for_reuse() noexcept { dirty = false; }
    };
    using Slots = quic::StreamSlots<Slot>;
    Slots slots;
    constexpr std::size_t count = 65;
    constexpr auto last = (std::uint64_t{1} << 62) - 1;
    std::array<Slot*, count> addresses{};
    std::array<std::uint64_t, count> ids;
    ids.fill(Slots::empty);
    const auto verify = [&] {
        std::size_t active = 0;
        for (std::size_t i = 0; i < slots.size(); ++i) {
            require(slots.id(i) == ids[i] && &slots[i] == addresses[i], "Growing the index preserves slot identity");
            if (ids[i] == Slots::empty) continue;
            ++active;
            require(slots.find(ids[i]) == i && slots[i].id == ids[i] && slots[i].dirty,
                    "Lookup preserves the full stream ID across collisions and reuse");
        }
        require(slots.active() == active && slots.find(Slots::empty) == Slots::missing,
                "Free slots never match a lookup or count as active");
    };
    // Force one long chain across the promotion and two table growths.
    for (std::size_t i = 0; i < count; ++i) {
        const auto id = last - 2048 * i;
        auto& slot = slots.open(id);
        require(slot.slot_idx == i, "New stream slots are dense");
        slot.dirty = true;
        addresses[i] = &slot;
        ids[i] = id;
        verify();
    }
    for (std::size_t round = 0; round < 12; ++round) {
        for (std::size_t i = 0; i < count; ++i) {
            const auto idx = (i * 17 + round) % count;
            const auto old = std::exchange(ids[idx], Slots::empty);
            slots.release(idx);
            slots.release(idx); // A redundant release must not duplicate a free slot.
            require(slots.find(old) == Slots::missing, "Removed IDs cannot alias recycled streams");
            verify();
        }
        for (std::size_t i = 0; i < count; ++i) {
            const auto id = ((round * count + i) << 2) | (i % 4);
            auto& slot = slots.open(id);
            require(slot.slot_idx < count && !slot.dirty, "Recycled slots start clean without growing the pool");
            ids[slot.slot_idx] = id;
            slot.dirty = true;
            verify();
        }
    }
}


void test_stream_writes() {
    using namespace quic;
    using Result = QuicConnection::InlineH3WriteResult;
    std::int64_t now = 1'000'000'000;
    const auto client_id = ConnectionId::from_span(as_bytes("writes01")).value();
    const auto initial = ConnectionId::from_span(as_bytes("writes02")).value();
    const auto server_id = ConnectionId::from_span(as_bytes("writes03")).value();
    QuicConnectionConfig cfg{};
    cfg.role = QuicRole::Client;
    QuicConnection cli(cfg, client_id, initial, now);
    cfg.role = QuicRole::Server;
    cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    QuicConnection srv(cfg, server_id, initial, client_id, now);
    const auto pump = [&](int turns) {
        for (int i = 0; i < turns; ++i) {
            cli.on_timeout(now);
            cli.poll_transmit(now, [&](auto dg) { return srv.on_datagram(dg, now); }, 64);
            now += 500'000;
            srv.on_timeout(now);
            srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); }, 64);
            now += 500'000;
        }
    };
    pump(16);
    require(cli.is_established() && srv.is_established(), "Stream write handshake");
    const auto open = [&] {
        const auto sid = cli.open_local_bidi_stream().value();
        require(cli.write_stream(sid, as_bytes("Q"), true) == 1, "Submit a request");
        pump(4);
        std::vector<std::uint8_t> bytes;
        bool fin = false;
        require(srv.read_stream(sid, bytes, 1, fin) == 1 && fin, "Read request through FIN");
        return sid;
    };
    const auto deliver = [&](std::uint64_t sid, std::string_view expected) {
        require(!srv.stream_can_send_more(sid) && !srv.write_stream(sid, as_bytes("extra")),
                "A queued FIN prevents further writes");
        pump(8);
        std::vector<std::uint8_t> bytes;
        bool fin = false;
        require(cli.read_stream(sid, bytes, 1024, fin) == expected.size() && fin &&
                std::ranges::equal(bytes, as_bytes(expected)), "Stream parts arrive in order with one final offset");
    };
    const auto prefix = as_bytes("H"), block = as_bytes("123"), data = as_bytes("D"), body = as_bytes("abc");
    const auto hinted = open();
    require(srv.write_stream_pair(hinted, prefix, block, false, std::numeric_limits<std::size_t>::max() - 4) == 4,
            "A capacity hint cannot overflow or inflate the accepted prefix");
    const auto window = srv.stream_send_window(hinted);
    require(window.buffered == 4 && window.room == QuicConnection::MaxStreamSendBuffer - 4 &&
            srv.write_stream_pair(hinted, data, body, true) == 4, "Reservation leaves the tail unqueued");
    deliver(hinted, "H123Dabc");
    const auto sid = open();
    require(srv.write_h3_response_inline(sid, prefix, block, false, data, body, 5) == Result::Complete,
            "One byte below high water allows the complete DATA frame");
    deliver(sid, "H123Dabc");
    const auto headers = open();
    require(srv.write_h3_response_inline(headers, prefix, block, true, data, body, 5) == Result::Complete,
            "HEADERS with FIN exclude any supplied DATA");
    deliver(headers, "H123");
    const auto pending = open();
    require(srv.write_stream(pending, as_bytes("x")) == 1 &&
            srv.write_h3_response_inline(pending, prefix, block, false, data, body, 5) == Result::HeadersOnly &&
            srv.stream_send_buffered(pending) == 5 && srv.write_stream_pair(pending, data, body, true) == 4,
            "High water includes the old queue and both header parts");
    deliver(pending, "xH123Dabc");

    // Vary the size and overwrite the source immediately. A reused buffer
    // must not borrow the old owner or expose any bytes from the previous send.
    for (std::size_t n : {48uz * 1024, 40uz * 1024, 64uz * 1024, 33uz * 1024}) {
        const auto next = open();
        const auto tag = static_cast<std::uint8_t>(n >> 10);
        std::vector<std::uint8_t> payload(n, tag);
        require(srv.write_h3_response_inline(next, prefix, block, false, data, payload, 5) == Result::Complete,
                "Queue a complete inline response above the slot retention limit");
        std::ranges::fill(payload, 0);
        pump(128);
        std::vector<std::uint8_t> received;
        bool fin = false;
        require(cli.read_stream(next, received, n + 64, fin) == n + 5 && fin &&
                std::ranges::equal(std::span(received).first(5), as_bytes("H123D")) &&
                std::ranges::all_of(std::span(received).subspan(5), [tag](auto byte) { return byte == tag; }),
                "An inline send owns exactly its original bytes through acknowledgement");
    }

    const auto full = open();
    constexpr auto limit = QuicConnection::MaxStreamSendBuffer;
    std::vector<std::uint8_t> fill(limit - 6, 0x53);
    require(srv.write_stream(full, fill) == fill.size() &&
            srv.write_h3_response_inline(full, prefix, block, false, data, body, limit) == Result::HeadersOnly &&
            srv.stream_send_room(full) == 2, "An oversized DATA frame leaves both of its parts unqueued");
    require(srv.write_h3_response_inline(full, prefix, block, false, {}, {}, limit) == Result::Failed &&
            srv.stream_send_room(full) == 2, "A short buffer rejects both header parts atomically");
    // Hold the ACK. Packetization reduces unsent bytes but must not give
    // an HTTP/3 DATA producer extra room in the retained send buffer.
    now += 500'000;
    srv.on_timeout(now);
    srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); }, 4);
    const auto retained = srv.stream_send_window(full);
    require(retained.buffered < limit - 2 && retained.room == 2,
            "Only acknowledgements can release the retained stream prefix");
    require(srv.write_stream_pair(full, data, body, true) == 2 && srv.stream_send_room(full) == 0,
            "A partial pair fills the remaining space");
    pump(12);
    require(srv.stream_can_send_more(full) && srv.write_stream(full, body.subspan(1), true) == 2,
            "An ACK opens space and a partial pair did not prematurely queue FIN");
}


void test_quic_connection_and_recovery() {
    using namespace quic;
    auto id = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));

    // 1. End-to-end 1-RTT QUIC v1 Handshake + 512 KiB Bidirectional Stream + Flow Control + BDP Auto-Tuning
    {
        std::int64_t now = 1'000'000'000LL;
        const auto cli_cid = ConnectionId::from_span(as_bytes("cli00001")).value();
        const auto init_dcid = ConnectionId::from_span(as_bytes("initdcid")).value();
        const auto srv_cid = ConnectionId::from_span(as_bytes("srv00001")).value();

        QuicConnectionConfig ccfg{};
        ccfg.role = QuicRole::Client;
        ccfg.alpn = "h3";
        QuicConnection cli(ccfg, cli_cid, init_dcid, now);

        QuicConnectionConfig scfg{};
        scfg.role = QuicRole::Server;
        scfg.tls_identity = id;
        scfg.alpn = "h3";
        QuicConnection srv(scfg, srv_cid, init_dcid, cli_cid, now);

        auto pump_pair = [&](int rounds, std::int64_t rtt_half_ns, bool drop_every_7th = false, bool reorder = false) {
            std::uint64_t seq = 0;
            for (int r = 0; r < rounds; ++r) {
                std::vector<std::vector<std::uint8_t>> c2s, s2c;
                cli.poll_transmit(now, [&](auto dg) {
                    if (drop_every_7th && (++seq % 7 == 0)) return true;
                    c2s.emplace_back(dg.begin(), dg.end());
                    return true;
                }, 128);
                if (reorder && c2s.size() >= 2) std::swap(c2s[0], c2s[1]);
                now += rtt_half_ns;
                for (const auto& dg : c2s) check(srv.on_datagram(dg, now), "Server processes client datagram");

                srv.poll_transmit(now, [&](auto dg) {
                    if (drop_every_7th && (++seq % 7 == 0)) return true;
                    if (srv.is_established()) {
                        ParsedPacketHeader header{};
                        check(parse_packet_header(dg, cli_cid.len, header) && header.type == PacketType::OneRtt,
                              "Server sends only 1-RTT packets after confirming the handshake");
                    }
                    s2c.emplace_back(dg.begin(), dg.end());
                    return true;
                }, 128);
                if (reorder && s2c.size() >= 2) std::swap(s2c[0], s2c[1]);
                now += rtt_half_ns;
                for (const auto& dg : s2c) check(cli.on_datagram(dg, now), "Client processes server datagram");

                cli.on_timeout(now);
                srv.on_timeout(now);
            }
        };

        check(!cli.initiate_key_update(now) && !srv.initiate_key_update(now),
              "An unconfirmed handshake cannot initiate a key update");

        // Complete 1-RTT QUIC v1 + TLS 1.3 handshake (with 10ms simulated RTT)
        pump_pair(4, 5'000'000LL);
        check(cli.is_established() && srv.is_established(),
              "QUIC v1 client and server establish 1-RTT connection seamlessly");
        check(srv.stats().smoothed_rtt_ns > 0 && cli.stats().smoothed_rtt_ns > 0,
              "RFC 9002 RTT estimator measures live RTT during handshake");

        const auto spare = ConnectionId::from_span(as_bytes("srv00002")).value();
        check(!srv.offer_registered_cid(srv_cid) && !srv.offer_registered_cid(init_dcid) &&
              !srv.offer_registered_cid({}) && !cli.offer_registered_cid(spare) &&
              srv.offer_registered_cid(spare) && !srv.offer_registered_cid(spare),
              "One registered, distinct server ID can be offered after confirmation");
        std::vector<std::uint8_t> delayed_offer;
        check(srv.poll_transmit(now, [&](auto dg) {
            delayed_offer.assign(dg.begin(), dg.end());
            return true;
        }, 1) == 1, "Hold the first connection ID announcement in flight");
        check(!cli.rotate_peer_cid(), "The client cannot use an unreceived ID");
        auto corrupt = delayed_offer;
        corrupt.back() ^= 1;
        const auto before = cli.stats().packets_in;
        check(!cli.inspect_path(corrupt, nullptr) && cli.on_datagram(corrupt, now) &&
              !cli.accepted_datagram() && cli.stats().packets_in == before,
              "Authentication failure cannot admit a path or count as forward progress");
        pump_pair(60, 5'000'000LL);
        check(cli.rotate_peer_cid() && cli.peer_cid() == spare && !cli.rotate_peer_cid(),
              "Loss recovery resends the registered server ID");
        check(cli.on_datagram(delayed_offer, now) && cli.is_established() && cli.peer_cid() == spare,
              "The reordered original announcement keeps the same ID and reset token");

        // Open client bidirectional stream 0, upload 512 KiB (>2x initial 256 KiB stream window), echo back 512 KiB!
        auto sid_opt = cli.open_local_bidi_stream();
        check(sid_opt.has_value() && *sid_opt == 0, "Client opens bidirectional stream 0");
        const std::uint64_t sid = *sid_opt;
        std::vector<std::uint8_t> payload(512 * 1024);
        for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::uint8_t>((i * 131 + 17) & 0xFFu);

        std::size_t cli_written = cli.write_stream(sid, payload, true);
        check(cli_written == payload.size(), "Client queues full 512 KiB upload on stream 0");

        std::vector<std::uint8_t> srv_got;
        bool srv_fin = false;
        std::vector<std::uint8_t> cli_got;
        bool cli_fin = false;
        bool srv_replied = false;

        for (int iter = 0; iter < 120 && !cli_fin; ++iter) {
            pump_pair(1, 5'000'000LL);
            if (!srv_fin) {
                bool fin = false;
                (void)srv.read_stream(sid, srv_got, 65536, fin);
                if (fin) {
                    srv_fin = true;
                    check(srv_got == payload, "Server receives 512 KiB QUIC upload bit-exact across flow-control updates");
                    check(srv.write_stream(sid, srv_got, true) == srv_got.size(), "Server queues 512 KiB echo response");
                    srv_replied = true;
                }
            }
            if (srv_replied && !cli_fin) {
                bool fin = false;
                (void)cli.read_stream(sid, cli_got, 65536, fin);
                if (fin) cli_fin = true;
            }
        }
        check(srv_fin && cli_fin && cli_got == payload,
              "Full-duplex 512 KiB QUIC stream crosses MAX_STREAM_DATA / MAX_DATA windows bit-exact");
        check(srv.target_stream_recv_window() > QuicConnection::InitialStreamRecvWindow &&
              srv.stats().bdp_window_grows >= 1,
              "QUIC adaptive BDP receive window auto-tunes upward on sustained upload");

        // High-pressure clamp resets BDP receive window target back to conservative 256 KiB / 1 MiB
        srv.apply_pressure(http::ServerPressureLevel::High);
        check(srv.target_stream_recv_window() == QuicConnection::InitialStreamRecvWindow &&
              srv.target_conn_recv_window() == QuicConnection::InitialConnRecvWindow,
              "QUIC ServerPressureLevel::High clamps BDP receive windows");

        const auto short_message = as_bytes("small terminal QUIC stream");
        const auto whole_id = cli.open_local_uni_stream().value();
        const auto split_id = cli.open_local_uni_stream().value();
        check(cli.write_stream(whole_id, short_message, true) == short_message.size() &&
              cli.write_stream(split_id, short_message, true) == short_message.size(),
              "Client queues two short finished streams");
        pump_pair(4, 5'000'000LL);
        bool fin = false;
        std::vector<std::uint8_t> whole;
        check(srv.read_stream(whole_id, whole, 65536, fin) == short_message.size() && fin,
              "Full small read delivers bytes and FIN together");
        check(srv.read_stream(whole_id, whole, 65536, fin) == 0 && !fin &&
              std::ranges::equal(whole, short_message),
              "Receiver retains owned bytes after the peer unidirectional stream is reaped");

        std::vector<std::uint8_t> split;
        check(srv.read_stream(split_id, split, 5, fin) == 5 && !fin &&
              std::ranges::equal(split, short_message.first(5)),
              "A short read preserves the unread suffix and withholds FIN");
        check(srv.read_stream(split_id, split, 65536, fin) == short_message.size() - 5 && fin &&
              std::ranges::equal(split, short_message),
              "Final read appends the suffix after bytes already in the caller's buffer");

        // A four-byte offset leaves exactly 1,200 bytes without a STREAM length.
        // Sending the final two bytes in another packet doubles the packet rate.
        pump_pair(12, 5'000'000LL);
        const auto full_id = cli.open_local_uni_stream().value();
        std::vector<std::uint8_t> full;
        const auto start_packets = srv.stats().packets_in;
        for (std::size_t i = 0; i < 32; ++i) {
            const auto n = i == 30 ? 1199u : 1200u;
            const auto part = std::span(payload).subspan(full.size(), n);
            check(cli.write_stream(full_id, part, i == 31) == n, "Queue a packet-sized STREAM");
            pump_pair(1, 500'000LL);
            check(srv.read_stream(full_id, full, 1200, fin) == n && fin == (i == 31),
                  "Terminal STREAM without LEN preserves its exact boundary and FIN");
        }
        check(srv.stats().packets_in == start_packets + 32 &&
              std::ranges::equal(full, std::span(payload).first(full.size())),
              "Thirty-two packet-sized writes use thirty-two authenticated packets");

        // Fill several holes on both sides of a queue compaction. Deliver
        // the FIN packet first, and keep two different gaps in the suffix.
        pump_pair(12, 5'000'000LL);
        const auto gaps_id = cli.open_local_uni_stream().value();
        std::array<std::vector<std::uint8_t>, 16> packets;
        for (std::size_t i = 0; i < packets.size(); ++i) {
            const auto part = std::span(payload).subspan(i * 1024, 1024);
            require(cli.write_stream(gaps_id, part, i + 1 == packets.size()) == part.size() &&
                    cli.poll_transmit(now, [&](auto dg) {
                        packets[i].assign(dg.begin(), dg.end());
                        return true;
                    }, 1) == 1, "Prepare one packet per reassembly segment");
        }
        const auto deliver_segment = [&](std::size_t index) {
            require(srv.on_datagram(packets[index], now), "Accept reordered STREAM segment");
        };
        for (auto i : {15, 13, 11, 10, 7, 5, 3, 1, 6, 4, 2, 8}) deliver_segment(i);
        std::vector<std::uint8_t> reconstructed;
        check(srv.stream_readable_bytes(gaps_id) == 0 && !srv.stream_is_fin(gaps_id) &&
              srv.read_stream(gaps_id, reconstructed, 65536, fin) == 0 && !fin,
              "A missing prefix hides all subsequent bytes and FIN");
        deliver_segment(0);
        const auto view = srv.peek_stream(gaps_id);
        check(!view.fin && std::ranges::equal(view.bytes, std::span(payload).first(9 * 1024)) &&
              !srv.consume_stream(gaps_id, 9 * 1024 + 1), "Borrowed reads cannot cross a hole");
        check(srv.stream_readable_bytes(gaps_id) == 9 * 1024 &&
              srv.read_stream(gaps_id, reconstructed, 8500, fin) == 8500 && !fin,
              "A partial read compacts the queue without exposing gaps");
        deliver_segment(12);
        deliver_segment(9);
        check(srv.read_stream(gaps_id, reconstructed, 65536, fin) == 14 * 1024 - 8500 && !fin,
              "Bridging multiple runs exposes only the contiguous prefix");
        deliver_segment(14);
        check(srv.read_stream(gaps_id, reconstructed, 65536, fin) == 2048 && fin &&
              std::ranges::equal(reconstructed, std::span(payload).first(16 * 1024)),
              "Filling the last gap preserves all payload bytes and the original FIN");

        // Leave one STREAM packet outstanding across a wide interval of ACK-only PNs.
        pump_pair(12, 5'000'000LL);
        const auto early = srv.open_local_uni_stream().value();
        check(srv.write_stream(early, as_bytes("lost-")) == 5 &&
              srv.poll_transmit(now, [](auto) { return true; }, 1) == 1,
              "Drop an ack-eliciting packet before one-way traffic");
        const auto pending = srv.stats();
        const auto single_id = cli.open_local_uni_stream().value();
        for (std::size_t i = 0; i < 4096; ++i) {
            check(cli.write_stream(single_id, std::span(payload).subspan(i, 1), i == 4095) == 1,
                  "Queue a single STREAM byte");
            pump_pair(1, 1'000LL);
        }
        const auto remaining = srv.stats();
        check(remaining.packets_out >= pending.packets_out + 2048 && pending.recovery_packets == 1 &&
              remaining.recovery_packets == 1 && remaining.bytes_in_flight == pending.bytes_in_flight &&
              remaining.recovery_slots == pending.recovery_slots,
              "ACK-only sends neither occupy recovery slots nor advance the congestion window");
        check(srv.write_stream(early, as_bytes("suffix"), true) == 6, "Queue data after sparse packet numbers");
        pump_pair(24, 5'000'000LL);
        std::vector<std::uint8_t> recovered;
        check(cli.read_stream(early, recovered, 32, fin) == 11 && fin &&
              std::ranges::equal(recovered, as_bytes("lost-suffix")) &&
              srv.stats().recovery_packets == 0 && srv.stats().recovery_slots == pending.recovery_slots,
              "Sparse ACK ranges retire the suffix and recover the missing prefix without growing storage");

        // Forward traffic that does not ACK the lost server packet must not move its PTO.
        pump_pair(12, 5'000'000LL);
        const auto probe_id = srv.open_local_uni_stream().value();
        check(srv.write_stream(probe_id, as_bytes("retry"), true) == 5 &&
              srv.poll_transmit(now, [](auto) { return true; }, 1) == 1,
              "Drop the last server STREAM packet");
        const auto deadline = srv.next_deadline_ns();
        const auto noise = cli.open_local_uni_stream().value();
        for (int i = 0; i < 4; ++i) {
            check(cli.write_stream(noise, as_bytes("a"), i == 3) == 1, "Queue unrelated peer bytes");
            pump_pair(1, 500'000LL);
        }
        check(deadline > now && srv.next_deadline_ns() == deadline,
              "Incoming data and outgoing pure ACKs do not extend the original PTO");
        now = deadline;
        srv.on_timeout(now);
        pump_pair(1, 500'000LL);
        std::vector<std::uint8_t> retry;
        check(cli.read_stream(probe_id, retry, 32, fin) == 5 && fin &&
              std::ranges::equal(retry, as_bytes("retry")), "The due PTO sends the missing terminal bytes");

        pump_pair(12, 5'000'000LL);
        const auto phase_packet = [&]() {
            const QuicConnection::PathToken token{1, 3, 5, 7, 9, 11, 13, 15};
            std::vector<std::uint8_t> out(MinInitialDatagramBytes);
            out.resize(cli.build_path_probe(out, now, nullptr, &token, 100));
            check(!out.empty(), "Construct a delayed authenticated packet");
            return out;
        };
        const auto delayed = phase_packet();
        const auto expired = phase_packet();
        check(cli.initiate_key_update(now) && !cli.initiate_key_update(now),
              "Start a single key update pending confirmation");
        const auto updated = phase_packet();
        const auto failed_before = srv.stats().failed_auth;
        auto invalid = updated;
        invalid[0] ^= 0x08; // Reserved short-header bit; HP sample remains unchanged.
        check(srv.on_datagram(invalid, now) && !srv.accepted_datagram() &&
              srv.stats().failed_auth == failed_before && srv.stats().key_updates == 0,
              "A rejected header cannot trigger a phase update");
        invalid = updated;
        invalid.back() ^= 1; // A tag byte outside the HP sample.
        check(srv.on_datagram(invalid, now) && !srv.accepted_datagram() &&
              srv.stats().failed_auth == failed_before + 1 && srv.stats().key_updates == 0,
              "A failed open counts against the connection budget without advancing the phase");
        check(!srv.inspect_path(invalid, nullptr) && srv.stats().failed_auth == failed_before + 2 &&
              srv.inspect_path(updated, nullptr).has_value() && srv.stats().key_updates == 0,
              "Path inspection accounts for failures without promoting keys");
        check(srv.on_datagram(updated, now) && srv.accepted_datagram() && srv.stats().key_updates == 1 &&
              srv.on_datagram(delayed, now) && srv.accepted_datagram() && srv.stats().key_updates == 1,
              "Authenticate the new phase and tolerate reordering without rolling keys back");
        pump_pair(1, 1'000'000LL);
        check(!cli.initiate_key_update(now), "Do not initiate another update within the reordering window");
        pump_pair(100, 5'000'000LL);
        check(srv.on_datagram(expired, now) && !srv.accepted_datagram() && srv.stats().key_updates == 1,
              "A packet authenticated only by the expired phase is discarded");
        check(cli.initiate_key_update(now), "Rotate again after ACK and three PTOs");
        pump_pair(12, 5'000'000LL);
        check(srv.stats().key_updates == 2 && cli.stats().key_updates == 2 &&
              cli.is_established() && srv.is_established(), "Key phase wrap preserves the connection");

        // Graceful CONNECTION_CLOSE transitions peer to Draining
        cli.close(true, 0x0100, "graceful");
        pump_pair(2, 5'000'000LL);
        check(srv.is_draining() || srv.is_closed(), "Graceful CONNECTION_CLOSE drains server cleanly");
    }

    // 2. Simulated 14% Packet Loss + Reordering + RFC 9002 Loss Recovery & Retransmission + RESET_STREAM
    {
        std::int64_t now = 2'000'000'000LL;
        const auto cli_cid = ConnectionId::from_span(as_bytes("losscli1")).value();
        const auto init_dcid = ConnectionId::from_span(as_bytes("lossdcid")).value();
        const auto srv_cid = ConnectionId::from_span(as_bytes("losssrv1")).value();

        QuicConnectionConfig ccfg{};
        ccfg.role = QuicRole::Client;
        ccfg.client_preferred_cipher = CipherSuite::Aes256GcmSha384;
        ccfg.client_key_share_group = 0; // Also exercise HelloRetryRequest over full QUIC Initial transport!
        QuicConnection cli(ccfg, cli_cid, init_dcid, now);

        QuicConnectionConfig scfg{};
        scfg.role = QuicRole::Server;
        scfg.tls_identity = id;
        QuicConnection srv(scfg, srv_cid, init_dcid, cli_cid, now);

        // Complete HRR + AES-256-GCM handshake cleanly first
        for (int r = 0; r < 6 && !(cli.is_established() && srv.is_established()); ++r) {
            std::vector<std::vector<std::uint8_t>> c2s, s2c;
            cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 8);
            now += 5'000'000LL;
            for (const auto& dg : c2s) check(srv.on_datagram(dg, now), "HRR server RX");
            srv.poll_transmit(now, [&](auto dg) { s2c.emplace_back(dg.begin(), dg.end()); return true; }, 8);
            now += 5'000'000LL;
            for (const auto& dg : s2c) check(cli.on_datagram(dg, now), "HRR client RX");
        }
        check(cli.is_established() && srv.is_established(),
              "QUIC v1 completes HelloRetryRequest + AES-256-GCM handshake seamlessly");

        // Now send 128 KiB over a lossy (every 7th datagram dropped) & reordered channel!
        const std::uint64_t sid = cli.open_local_bidi_stream().value();
        std::vector<std::uint8_t> lossy_data(128 * 1024);
        for (std::size_t i = 0; i < lossy_data.size(); ++i) lossy_data[i] = static_cast<std::uint8_t>((i * 53 + 9) & 0xFFu);
        check(cli.write_stream(sid, lossy_data, true) == lossy_data.size(), "Queue 128 KiB over lossy channel");

        std::vector<std::uint8_t> srv_got;
        bool srv_fin = false;
        std::uint64_t drop_counter = 0;
        for (int iter = 0; iter < 180 && !srv_fin; ++iter) {
            std::vector<std::vector<std::uint8_t>> c2s, s2c;
            cli.poll_transmit(now, [&](auto dg) {
                if ((++drop_counter % 7) == 3) return true; // Drop ~14% of client datagrams!
                c2s.emplace_back(dg.begin(), dg.end());
                return true;
            }, 8);
            if (c2s.size() >= 2) std::swap(c2s[0], c2s[1]); // Out-of-order delivery!
            now += 10'000'000LL;
            for (const auto& dg : c2s) check(srv.on_datagram(dg, now), "Lossy server RX");

            srv.poll_transmit(now, [&](auto dg) { s2c.emplace_back(dg.begin(), dg.end()); return true; }, 8);
            now += 10'000'000LL;
            for (const auto& dg : s2c) check(cli.on_datagram(dg, now), "Lossy client RX");

            // Advance PTO / loss timers when idle
            const auto dl = cli.next_deadline_ns();
            if (dl > now && c2s.empty()) now = dl;
            cli.on_timeout(now);
            srv.on_timeout(now);

            bool fin = false;
            (void)srv.read_stream(sid, srv_got, 65536, fin);
            if (fin) srv_fin = true;
        }
        check(srv_fin && srv_got == lossy_data && cli.stats().packets_lost >= 1,
              "RFC 9002 loss detection + PTO recovery delivers 128 KiB bit-exact under 14% packet loss and reordering");

        // Verify RESET_STREAM event propagation
        const std::uint64_t sid2 = cli.open_local_bidi_stream().value();
        (void)cli.write_stream(sid2, as_bytes("partial"), false);
        cli.reset_stream(sid2, 0x010C);
        bool saw_reset = false;
        for (int r = 0; r < 6 && !saw_reset; ++r) {
            std::vector<std::vector<std::uint8_t>> c2s;
            cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 8);
            now += 5'000'000LL;
            for (const auto& dg : c2s) check(srv.on_datagram(dg, now), "Server RX reset");
            for (const auto& ev : srv.take_stream_events()) {
                if (ev.stream_id == sid2 && ev.reset_by_peer && ev.peer_error_code == 0x010C) saw_reset = true;
            }
        }
        check(saw_reset, "RESET_STREAM propagates exact application error code to peer");
    }

    // Warming a connection changes future credit updates, never the initial
    // receive permission of a new stream in either direction.
    {
        std::int64_t now = 2'000'000'000LL;
        const auto client_id = ConnectionId::from_span(as_bytes("warmcli1")).value();
        const auto initial = ConnectionId::from_span(as_bytes("warmdcid")).value();
        const auto server_id = ConnectionId::from_span(as_bytes("warmsrv1")).value();
        QuicConnectionConfig cfg{};
        cfg.role = QuicRole::Client;
        QuicConnection cli(cfg, client_id, initial, now);
        cfg.role = QuicRole::Server;
        cfg.tls_identity = id;
        QuicConnection srv(cfg, server_id, initial, client_id, now);
        const auto pump = [&] {
            cli.on_timeout(now);
            srv.on_timeout(now);
            cli.poll_transmit(now, [&](auto dg) { return srv.on_datagram(dg, now); }, 64);
            now += 500'000;
            srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); }, 64);
            now += 500'000;
        };
        for (int n = 0; n < 32; ++n) pump();
        require(cli.is_established() && srv.is_established(), "Warm link handshake");
        std::vector<std::uint8_t> payload(2 * 1024 * 1024);
        for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::uint8_t>(i / 2017 + i * 47);
        const auto transfer = [&](QuicConnection& from, QuicConnection& to, std::uint64_t sid) {
            require(from.write_stream(sid, payload, true) == payload.size(), "Queue warm-link transfer");
            std::vector<std::uint8_t> out;
            bool fin = false;
            for (int n = 0; n < 512 && !fin; ++n) {
                pump();
                (void)to.read_stream(sid, out, 128 * 1024, fin);
            }
            require(fin && out == payload, "A fresh stream advances beyond the advertised initial window");
        };
        // Unread bytes from cancelled uploads consume connection credit up to
        // the final size, even when the application never reads the suffix.
        srv.apply_pressure(http::ServerPressureLevel::High);
        const auto upload = std::span(payload).first(192 * 1024);
        for (int i = 0; i < 8; ++i) {
            const auto cancelled = cli.open_local_uni_stream().value();
            require(cli.write_stream(cancelled, upload) == upload.size(), "Queue cancellable upload");
            for (int n = 0; n < 128 && srv.stream_readable_bytes(cancelled) < upload.size(); ++n) pump();
            require(srv.stream_readable_bytes(cancelled) == upload.size(),
                    "Cancelled streams release connection credit for the next upload");
            if (i % 2) {
                std::vector<std::uint8_t> prefix;
                bool fin = false;
                require(srv.read_stream(cancelled, prefix, 73, fin) == 73 && !fin,
                        "Consume a prefix before cancelling an upload");
            }
            cli.reset_stream(cancelled, 0x010C);
            pump();
            const auto events = srv.take_stream_events();
            require(events.size() == 1 && events.front().stream_id == cancelled &&
                    events.front().reset_by_peer && events.front().peer_error_code == 0x010C &&
                    !events.front().readable && !events.front().fin && srv.stream_readable_bytes(cancelled) == 0,
                    "Discard unread bytes and any pending read event on reset");
        }
        // Data may already be in flight when a local reader stops. It must
        // not create a new readable event after the application has detached.
        const auto detached = cli.open_local_uni_stream().value();
        require(cli.write_stream(detached, as_bytes("first")) == 5, "Queue an unread prefix");
        pump();
        srv.stop_sending(detached, 0x010C);
        require(srv.stream_readable_bytes(detached) == 0, "A stopped reader releases its buffered prefix");
        require(cli.write_stream(detached, as_bytes("late"), true) == 4, "Complete before the stop reaches the peer");
        pump();
        require(srv.take_stream_events().empty() && srv.stream_readable_bytes(detached) == 0,
                "In-flight bytes cannot reopen a stopped reader");

        // Lose each direction of stream cancellation in isolation. The peer
        // must receive the original error code on the very first PTO probe.
        const auto stopping = cli.open_local_uni_stream().value();
        require(cli.write_stream(stopping, as_bytes("unfinished")) == 10, "Start a cancellable stream");
        for (int n = 0; n < 64; ++n) pump();
        (void)srv.take_stream_events();
        (void)cli.take_stream_events();
        const auto probe = [&](QuicConnection& sender, QuicConnection& receiver) {
            std::vector<std::uint8_t> delayed;
            require(sender.stats().recovery_packets == 0 &&
                    sender.poll_transmit(now, [&](auto dg) {
                        delayed.assign(dg.begin(), dg.end());
                        return true;
                    }, 1) == 1 && sender.stats().recovery_packets == 1, "Withhold the control frame");
            now = sender.next_deadline_ns();
            sender.on_timeout(now);
            require(sender.poll_transmit(now, [&](auto dg) { return receiver.on_datagram(dg, now); }, 1) == 1,
                    "Deliver one cancellation probe");
            return delayed;
        };
        srv.stop_sending(stopping, 0x010C);
        const auto late_stop = probe(srv, cli);
        const auto stops = cli.take_stream_events();
        require(stops.size() == 1 && stops[0].stream_id == stopping && stops[0].stop_sending_by_peer &&
                stops[0].peer_error_code == 0x010C, "First PTO restores STOP_SENDING");
        const auto late_reset = probe(cli, srv);
        const auto resets = srv.take_stream_events();
        require(resets.size() == 1 && resets[0].stream_id == stopping && resets[0].reset_by_peer &&
                resets[0].peer_error_code == 0x010C, "First PTO restores RESET_STREAM");
        require(cli.on_datagram(late_stop, now) && srv.on_datagram(late_reset, now) &&
                cli.take_stream_events().empty() && srv.take_stream_events().empty(),
                "Reordered originals do not notify the application twice");
        for (int n = 0; n < 64; ++n) pump();
        require(cli.stats().recovery_packets == 0 && srv.stats().recovery_packets == 0,
                "Cancellation probes and their delayed originals retire");
        srv.apply_pressure(http::ServerPressureLevel::Normal);
        const auto warm = cli.open_local_bidi_stream().value();
        transfer(cli, srv, warm);
        transfer(srv, cli, warm);
        constexpr auto window = QuicConnection::InitialStreamRecvWindow;
        require(srv.target_stream_recv_window() >= 4 * window && cli.target_stream_recv_window() >= 4 * window,
                "Both adaptive targets exceed twice the initial grant");
        payload.resize(window + 1);
        const auto next = cli.open_local_bidi_stream().value();
        transfer(cli, srv, next);
        transfer(srv, cli, next);
        transfer(cli, srv, cli.open_local_uni_stream().value());
    }

    // 3. Drop just the credit updates, with no further application reads to
    // replenish them. The sender must resume on the first PTO probe or loss.
    {
        std::int64_t now = 2'250'000'000LL;
        const auto client_id = ConnectionId::from_span(as_bytes("flowcli1")).value();
        const auto initial = ConnectionId::from_span(as_bytes("flowdcid")).value();
        const auto server_id = ConnectionId::from_span(as_bytes("flowsrv1")).value();
        QuicConnectionConfig cfg{};
        cfg.role = QuicRole::Client;
        cfg.adaptive_transport = false;
        cfg.max_concurrent_uni_streams = cfg.max_concurrent_bidi_streams = 4;
        QuicConnection cli(cfg, client_id, initial, now);
        cfg.role = QuicRole::Server;
        cfg.tls_identity = id;
        QuicConnection srv(cfg, server_id, initial, client_id, now);
        const auto to_server = [&](auto dg) { return srv.on_datagram(dg, now); };
        const auto to_client = [&](auto dg) { return cli.on_datagram(dg, now); };
        const auto pump = [&](int rounds) {
            for (int i = 0; i < rounds; ++i) {
                cli.on_timeout(now);
                cli.poll_transmit(now, to_server, 128);
                now += 1'000'000;
                srv.on_timeout(now);
                srv.poll_transmit(now, to_client, 128);
                now += 1'000'000;
            }
        };
        const auto drop_grant = [&] {
            require(srv.stats().recovery_packets == 0 &&
                    srv.poll_transmit(now, [](auto) { return true; }, 1) == 1 &&
                    srv.stats().recovery_packets == 1, "Drop exactly one outstanding credit packet");
        };
        pump(64);
        require(cli.is_established() && srv.is_established(), "Credit recovery handshake");

        constexpr std::size_t window = QuicConnection::InitialStreamRecvWindow;
        static_assert(4 * window == QuicConnection::InitialConnRecvWindow);
        std::array<std::uint64_t, 4> streams{};
        std::vector<std::uint8_t> payload(window + 1, 0x35);
        payload.back() = 0x73;
        for (auto& sid : streams) {
            sid = cli.open_local_uni_stream().value();
            require(cli.write_stream(sid, payload, true) == payload.size(), "Queue one byte past the stream window");
        }
        pump(256);
        bool fin = false;
        std::vector<std::uint8_t> out;
        for (const auto sid : streams) {
            out.clear();
            require(cli.stream_send_buffered(sid) == 1 &&
                    srv.read_stream(sid, out, window, fin) == window && !fin,
                    "Exhaust both connection and stream credit before reading");
        }
        drop_grant();
        now = srv.next_deadline_ns();
        srv.on_timeout(now);
        require(srv.poll_transmit(now, to_client, 1) == 1, "Deliver the first PTO probe");
        now += 1'000'000;
        cli.poll_transmit(now, to_server);
        for (const auto sid : streams) {
            require(srv.stream_readable_bytes(sid) == 1,
                    "First PTO restores MAX_DATA and every MAX_STREAM_DATA limit");
        }

        // Keep the final bytes unread until a bidirectional stream is also
        // complete, then batch both MAX_STREAMS updates in one lost packet.
        const auto bidi = cli.open_local_bidi_stream().value();
        for (int i = 1; i < 4; ++i) require(cli.open_local_bidi_stream().has_value(), "Use all bidi credit");
        require(cli.write_stream(bidi, as_bytes("x"), true) == 1, "Queue bidi FIN");
        pump(64);
        require(srv.write_stream(bidi, as_bytes("y"), true) == 1, "Queue peer FIN");
        pump(64);
        for (const auto sid : streams) {
            out.clear();
            require(srv.read_stream(sid, out, 1, fin) == 1 && fin && out.front() == payload.back(),
                    "Recovered credit delivers the final byte and FIN");
        }
        require(srv.read_stream(bidi, out, 1, fin) == 1 && fin, "Retire a bidirectional stream");
        require(!cli.open_local_uni_stream() && !cli.open_local_bidi_stream(), "Both stream limits are exhausted");
        const auto lost = srv.stats().packets_lost;
        drop_grant();
        const auto probe = srv.open_local_uni_stream().value();
        require(srv.write_stream(probe, std::span(payload).first(8192), true) == 8192,
                "Send later packets to trigger packet-threshold loss");
        pump(64);
        check(srv.stats().packets_lost > lost && cli.open_local_uni_stream() && cli.open_local_bidi_stream(),
              "Loss recovery restores both MAX_STREAMS limits at minimum concurrency");
    }

    std::cout << "  [PASS] QUIC v1 Connection & RFC 9002 Recovery (1-RTT Handshake, HRR+AES-256, 512KB Flow-Control+BDP, 14% Loss+Reordering Retransmit, RESET_STREAM, Close)\n";
}

void test_http3_critical_streams() {
    using namespace http3;
    using namespace quic;
    const auto identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    const auto client_id = ConnectionId::from_span(as_bytes("control1")).value();
    const auto initial = ConnectionId::from_span(as_bytes("control2")).value();
    const auto server_id = ConnectionId::from_span(as_bytes("control3")).value();
    enum class Case { Gap, DuplicateSmall, DuplicateLarge, Capacity, Stop };
    for (auto scenario : {Case::Gap, Case::DuplicateSmall, Case::DuplicateLarge, Case::Capacity, Case::Stop}) {
        std::int64_t now = 1'000'000'000;
        QuicConnectionConfig cfg{};
        cfg.role = QuicRole::Client;
        QuicConnection cli(cfg, client_id, initial, now);
        cfg.role = QuicRole::Server;
        cfg.tls_identity = identity;
        ServerConnection srv(cfg, server_id, initial, client_id, now);
        const auto dispatch = [](std::uint64_t, http::Request&) -> std::optional<http::Response> {
            require(false, "Control bytes never dispatch a request");
            return std::nullopt;
        };
        const auto receive = [&](auto dg) {
            if (!srv.is_draining()) (void)srv.on_datagram(dg, now, dispatch);
            return true;
        };
        const auto pump = [&](int turns) {
            for (int i = 0; i < turns && !srv.is_draining(); ++i) {
                cli.on_timeout(now);
                srv.on_timeout(now);
                cli.poll_transmit(now, receive, 128);
                now += 500'000;
                srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); }, 128);
                now += 500'000;
            }
        };
        pump(16);
        require(cli.is_established() && srv.is_established(), "Control stream handshake");
        if (scenario == Case::Stop) {
            require(cli.stream_readable_bytes(3) > 0, "Server opened its control stream");
            cli.stop_sending(3, h3_error::RequestCancelled);
            pump(4);
            check(srv.is_draining(), "STOP_SENDING on a critical stream closes HTTP/3");
            continue;
        }

        const auto sid = cli.open_local_uni_stream().value();
        const auto send = [&](std::span<const std::uint8_t> bytes) {
            require(cli.write_stream(sid, bytes) == bytes.size(), "Queue control bytes");
            pump(32);
        };
        if (scenario == Case::Capacity) {
            send(std::array<std::uint8_t, 3>{0x02, 0x20, 0x20});
            require(srv.is_established(), "Set Capacity(0) may be repeated");
            send(std::array<std::uint8_t, 1>{0x3f});
            check(srv.is_draining(), "The prefix already exceeds a zero QPACK capacity");
            continue;
        }

        // Split a non-minimal stream type across two packets.
        send(std::array<std::uint8_t, 1>{0x40});
        std::vector<std::uint8_t> fields{1, 0, 63, 0};
        for (unsigned n = 0; n < 4096; ++n) {
            append_varint(fields, 64 + (n * 37) % 4096);
            append_varint(fields, 0);
        }
        if (scenario != Case::Gap) {
            append_varint(fields, scenario == Case::DuplicateSmall ? 63 : 2047);
            append_varint(fields, 1);
        }
        std::vector<std::uint8_t> wire{0, 4};
        append_varint(wire, fields.size());
        wire.insert(wire.end(), fields.begin(), fields.end());
        send(wire);
        if (scenario != Case::Gap) {
            check(srv.is_draining(), "Reject repeated identifiers in both SETTINGS ranges");
            continue;
        }
        require(srv.is_established(), "Unique SETTINGS and split type accepted");

        // A coalesced read event can expose more than 64 KiB when a gap closes.
        // Hold back one packet without giving the sender any ACKs for the flight.
        constexpr std::size_t warm = 1024 * 1024, tail = 96 * 1024;
        wire.assign(1, 0x21);
        append_varint(wire, warm + tail);
        wire.resize(wire.size() + warm);
        send(wire);
        require(cli.stream_send_buffered(sid) == 0 && srv.is_established(), "Warm the control stream");
        wire.assign(tail, 0);
        require(cli.write_stream(sid, wire) == tail, "Queue the unknown frame tail");
        std::vector<std::uint8_t> first;
        cli.poll_transmit(now, [&](auto dg) {
            if (first.empty()) first.assign(dg.begin(), dg.end());
            else receive(dg);
            return true;
        }, 128);
        require(!first.empty() && cli.stream_send_buffered(sid) == 0 && srv.quic().stream_readable_bytes(sid) == 0,
                "The first packet withholds the contiguous suffix");
        receive(std::span(first));
        check(srv.is_established() && srv.quic().stream_readable_bytes(sid) == 0,
              "Drain the entire recovered control event without a future read");
        send(std::array<std::uint8_t, 2>{4, 0});
        check(srv.is_draining(), "Second SETTINGS after a skipped extension closes HTTP/3");
    }
}

void run_http3_response_room(bool file) {
    using namespace http3;
    using namespace quic;
    constexpr auto cap = QuicConnection::MaxStreamSendBuffer;
    constexpr auto chunk = ServerConnection::OutboundDataFrameChunk;
    static_assert(cap % chunk == 0);
    std::int64_t now = 1'000'000'000;
    const auto client_id = ConnectionId::from_span(as_bytes("roomcli1")).value();
    const auto initial = ConnectionId::from_span(as_bytes("roomdcid")).value();
    const auto server_id = ConnectionId::from_span(as_bytes("roomsrv1")).value();
    QuicConnectionConfig cfg{};
    cfg.role = QuicRole::Client;
    ClientConnection cli(cfg, client_id, initial, now);
    cfg.role = QuicRole::Server;
    cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    ServerConnection srv(cfg, server_id, initial, client_id, now);

    std::optional<std::uint64_t> waiting;
    const auto dispatch = [&](std::uint64_t id, http::Request&) -> std::optional<http::Response> {
        require(!waiting, "Dispatch the request exactly once");
        waiting = id;
        return std::nullopt;
    };
    constexpr std::uint64_t file_base = 37;
    std::size_t requested = 0;
    std::shared_ptr<ServerConnection::FileRead> pending;
    const ServerConnection::FileReader reader = [&](std::uint64_t id, const auto& fd,
                                                     std::uint64_t offset, std::size_t length) {
        require(file && waiting == id && !pending && offset == file_base + requested &&
                length && length <= cap - requested, "Issue one contiguous file window within the body");
        pending = std::make_shared<ServerConnection::FileRead>();
        pending->length = length;
        pending->bytes = std::make_unique_for_overwrite<std::uint8_t[]>(length);
        pending->received = fd->pread_exact({pending->bytes.get(), length}, offset);
        requested += length;
        return pending;
    };
    const auto publish = [&] {
        require(!pending->cancel.stop_requested() && srv.complete_file_read(*waiting, pending),
                "Publish the completed read on a later turn");
        pending.reset();
    };
    const auto to_server = [&](auto dg) { return srv.on_datagram(dg, now, dispatch, {}, reader) && !srv.is_draining(); };
    const auto to_client = [&](auto dg) { return cli.on_datagram(dg, now) && !cli.is_draining(); };
    const auto exchange = [&](int turns) {
        for (int i = 0; i < turns; ++i) {
            if (pending) publish();
            cli.on_timeout(now);
            cli.poll_transmit(now, to_server, 64);
            now += 500'000;
            srv.on_timeout(now, reader);
            srv.poll_transmit(now, to_client, 64, reader);
            now += 500'000;
        }
    };
    exchange(32);
    require(cli.is_established() && srv.is_established() && cli.peer_settings_received(), "Complete H3 setup");
    const auto sid = cli.send_request("GET", "localhost", "/room").value();
    require(cli.poll_transmit(now, to_server, 8) && waiting == sid, "Defer the response");
    auto body = std::make_shared<std::vector<std::uint8_t>>(cap);
    for (std::size_t i = 0; i < cap; ++i) (*body)[i] = static_cast<std::uint8_t>(i * 57 + i / 347);
    http::Response response;
    if (file) {
        response.sendfile_fd = sys::FileFd::create_unlinked_temp();
        response.sendfile_fd.pwrite_all(*body, file_base);
        response.sendfile_offset = file_base;
        response.sendfile_length = body->size();
    } else {
        response = http::Response::aeds_shared(body, std::span(*body));
    }
    require(srv.complete(sid, std::move(response)) && srv.has_responding_streams(), "Queue response HEADERS");
    const auto queue = [&] {
        const auto frames = srv.pump(now, reader);
        if (!pending) return frames;
        require(!frames, "Do not queue DATA before read completion");
        publish();
        return srv.pump(now, reader);
    };

    // Keep one hole in the sender's ACKed stream prefix. Delay the first
    // packet of each flight until the following packets' ACK declares it
    // lost, then deliver it so the client can read and return flow credit.
    // Subsequent flights start with a retransmission of the same prefix.
    // Use one clock tick to exercise packet-threshold recovery without PTO.
    auto& tx = srv.quic();
    std::vector<std::uint8_t> late;
    const auto drain = [&] {
        while (tx.stream_send_buffered(sid) >= ServerConnection::StreamSendHighWater) {
            const auto buffered = tx.stream_send_buffered(sid);
            late.clear();
            const auto n = tx.poll_transmit(now, [&](auto dg) {
                if (!late.empty()) return to_client(dg);
                late.assign(dg.begin(), dg.end());
                return true;
            }, 12);
            require(n >= 4 && tx.stream_send_buffered(sid) < buffered, "Send fresh bytes beyond the gap");
            const auto lost = tx.stats().packets_lost;
            require(cli.poll_transmit(now, [&](auto dg) { return tx.on_datagram(dg, now); }, 8) &&
                    tx.stats().packets_lost > lost && to_client(late), "Deliver the late prefix after recovery starts");
        }
    };
    // Advance HTTP/3 separately from QUIC to observe the final frame boundary.
    for (std::size_t i = 0; i < cap / chunk - 1; ++i) {
        drain();
        require(queue() == 1, "Queue one full DATA frame");
    }
    drain();
    constexpr auto header = varint_encoded_len(frame_type::Data) + varint_encoded_len(chunk);
    const auto window = tx.stream_send_window(sid);
    require(window.room > header && window.room < chunk && window.buffered < ServerConnection::StreamSendHighWater,
            "Sent bytes and frame headers leave less than one DATA frame of actual room");
    require(queue() == 1 && tx.stream_send_room(sid) <= header && !srv.pump(now, reader) &&
            !pending && requested < cap && srv.has_responding_streams() && srv.active_stream_count() == 1 &&
            !srv.take_streams_completed_delta(), "A short final write cannot retire the response");

    exchange(128);
    const auto* view = cli.response(sid);
    require(cli.is_established() && srv.is_established() && view && view->complete && !view->reset &&
            view->status == 200 && view->body == *body && srv.take_streams_completed_delta() == 1 &&
            !pending && requested == (file ? cap : 0) && !srv.active_stream_count() &&
            !srv.has_responding_streams() && cli.release_response(sid),
            "Acknowledging the prefix frees room for the complete response through FIN");
}

void test_http3_response_room() {
    run_http3_response_room(false);
    run_http3_response_room(true);
}

void test_http3_recovered_response() {
    using namespace http3;
    using namespace quic;
    std::int64_t now = 1'000'000'000;
    const auto client_id = ConnectionId::from_span(as_bytes("return01")).value();
    const auto initial = ConnectionId::from_span(as_bytes("return02")).value();
    const auto server_id = ConnectionId::from_span(as_bytes("return03")).value();
    QuicConnectionConfig cfg{};
    cfg.role = QuicRole::Client;
    ClientConnection cli(cfg, client_id, initial, now);
    cfg.role = QuicRole::Server;
    cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    QuicConnection srv(cfg, server_id, initial, client_id, now);
    std::array<std::uint8_t, MaxUdpDatagramBytes> packet;
    const auto acquire = [&] { return std::span(packet); };
    const auto pump = [&](int turns) {
        for (int i = 0; i < turns; ++i) {
            cli.on_timeout(now);
            srv.on_timeout(now);
            cli.poll_transmit(now, [&](auto dg) { return srv.on_datagram(dg, now); }, 64);
            now += 500'000;
            srv.poll_transmit_direct(now, acquire, [&](std::size_t n) {
                return cli.on_datagram_inplace(std::span(packet).first(n), now);
            }, 64);
            now += 500'000;
        }
    };
    pump(16);
    const auto sid = cli.send_request("GET", "localhost", "/download").value();
    pump(8);
    std::vector<std::uint8_t> request, block, wire;
    bool fin = false;
    require(srv.read_stream(sid, request, 4096, fin) && fin, "Complete the download request");

    constexpr std::size_t warm = 4 * 1024 * 1024;
    std::vector<std::uint8_t> payload(warm + 768 * 1024);
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::uint8_t>(i ^ (i >> 11));
    qpack::ResponseEncoder enc(block);
    require(enc.begin(200) && enc.append_content_length(payload.size()), "Encode download headers");
    append_varint(wire, frame_type::Headers);
    append_varint(wire, block.size());
    wire.insert(wire.end(), block.begin(), block.end());
    append_varint(wire, frame_type::Data);
    append_varint(wire, payload.size());
    require(srv.write_stream_pair(sid, wire, std::span(payload).first(warm), false) == wire.size() + warm,
            "Queue the download prefix");
    pump(192);
    const auto* view = cli.response(sid);
    require(view && view->status == 200 && !view->complete && view->body.size() == warm,
            "Partial HTTP/3 response remains incomplete");
    require(!cli.release_response(sid) && cli.response(sid) == view, "Reject early release of a partial response");

    const auto tail = std::span(payload).subspan(warm);
    require(srv.write_stream(sid, tail, true) == tail.size(), "Queue the response tail");
    bool lost = false;
    const auto sent = srv.poll_transmit(now, [&](auto dg) {
        if (!std::exchange(lost, true)) return true;
        return cli.on_datagram(dg, now);
    }, 1024);
    require(sent > 512 && srv.stream_send_buffered(sid) == 0 && !view->complete && view->body.size() == warm,
            "A gap withholds the entire last flight");
    pump(128);
    require(view->complete && view->body == payload &&
            cli.quic().stream_readable_bytes(sid) == 0, "Complete only after consuming all bytes up to FIN");

    {
        const std::vector<std::uint8_t> too_large(QuicConnection::MaxStreamSendBuffer);
        require(!cli.send_request("POST", "localhost", "/large", {}, too_large),
                "Framing plus body must fit the stream buffer");
    }
    const auto other = cli.send_request("GET", "localhost", "/short").value();
    require(other == sid + 4, "Rejected request did not consume stream credit");
    pump(8);
    require(srv.write_stream(other, wire, true) == wire.size(), "End the stream at the DATA frame header");
    pump(8);
    const auto* truncated = cli.response(other);
    require(truncated && !truncated->complete && truncated->reset &&
            truncated->reset_error_code == h3_error::FrameError, "FIN does not complete a truncated frame");
    require(cli.release_response(other) && !cli.response(other) && cli.response(sid) == view,
            "Releasing a reset response preserves other views");
    require(cli.release_response(sid) && !cli.response(sid) && !cli.release_response(sid),
            "Release a completed response exactly once");

    // Fragment a multi-byte frame prefix and a field section. A partial
    // field section returns its transport credit before the frame completes.
    const auto pieces = cli.send_request("GET", "localhost", "/pieces").value();
    pump(8);
    std::vector<std::uint8_t> split, fields;
    qpack::ResponseEncoder split_enc(fields);
    const std::string field(180, 'x');
    require(split_enc.begin(200) && split_enc.append("x-test", field) && fields.size() > 64,
            "Encode a multi-byte QPACK field section length");
    append_varint(split, frame_type::Headers);
    append_varint(split, fields.size());
    const auto prefix = split.size();
    split.insert(split.end(), fields.begin(), fields.end());
    append_varint(split, 0x7e);
    append_varint(split, 3);
    split.insert(split.end(), {7, 8, 9});
    append_varint(split, frame_type::Data);
    append_varint(split, 2);
    split.insert(split.end(), {'o', 'k'});
    std::size_t sent_up_to = 0;
    const auto fragment = [&](std::size_t end) {
        auto bytes = std::span(split).subspan(sent_up_to, end - sent_up_to);
        require(srv.write_stream(pieces, bytes, end == split.size()) == bytes.size(), "Queue response fragment");
        sent_up_to = end;
        pump(6);
    };
    fragment(prefix - 1);
    require(cli.quic().stream_readable_bytes(pieces) == prefix - 1 && !cli.response(pieces)->headers_received,
            "Keep the partial frame prefix in QUIC");
    fragment(prefix + fields.size() / 2);
    require(cli.quic().stream_readable_bytes(pieces) == 0 && !cli.response(pieces)->headers_received,
            "Consume a split field section without publishing headers");
    fragment(prefix + fields.size() + 1);
    fragment(split.size() - 1);
    require(cli.response(pieces)->body == std::vector<std::uint8_t>{'o'} && !cli.response(pieces)->complete,
            "Consume extension bytes separately from partial DATA");
    fragment(split.size());
    const auto* complete = cli.response(pieces);
    require(complete && complete->complete && complete->status == 200 && complete->headers.size() == 1 &&
            complete->headers[0].value == field && std::ranges::equal(complete->body, as_bytes("ok")) &&
            cli.quic().stream_readable_bytes(pieces) == 0 && cli.release_response(pieces),
            "Decode split response headers and deliver DATA once");

    const auto invalid = [&](std::span<const std::uint8_t> bytes, std::uint64_t error) {
        const auto id = cli.send_request("GET", "localhost", "/invalid").value();
        pump(8);
        require(srv.write_stream(id, bytes, true) == bytes.size(), "Queue invalid response");
        pump(4);
        const auto* rejected = cli.response(id);
        require(rejected && !rejected->complete && rejected->reset && rejected->reset_error_code == error &&
                cli.release_response(id), "Reject an invalid response without publishing a complete view");
    };
    invalid(std::array<std::uint8_t, 1>{0x7f}, h3_error::FrameError);
    std::vector<std::uint8_t> oversized;
    append_varint(oversized, frame_type::Headers);
    append_varint(oversized, qpack::MaxBlockBytes + 1);
    invalid(oversized, h3_error::ExcessiveLoad);
    invalid(std::array<std::uint8_t, 4>{1, 2, 1, 0}, h3_error::QpackDecompressionFailed);
    require(!cli.is_established(), "Invalid QPACK requires a connection error");
}

void test_http3_fragmented_upload() {
    using namespace http3;
    using namespace quic;
    std::int64_t now = 1'000'000'000;
    const auto client_id = ConnectionId::from_span(as_bytes("upload01")).value();
    const auto initial = ConnectionId::from_span(as_bytes("upload02")).value();
    const auto server_id = ConnectionId::from_span(as_bytes("upload03")).value();
    QuicConnectionConfig cfg{};
    cfg.max_concurrent_bidi_streams = 128;
    cfg.role = QuicRole::Client;
    ClientConnection cli(cfg, client_id, initial, now);
    cfg.role = QuicRole::Server;
    cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    ServerConnection srv(cfg, server_id, initial, client_id, now);

    constexpr std::size_t warm = 4 * 1024 * 1024;
    std::vector<std::uint8_t> payload(warm + 768 * 1024);
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<std::uint8_t>(i / 271 + 57 * i);
    int dispatched = 0;
    std::vector<std::pair<std::uint64_t, http::OwnedBody>> workers;
    const auto dispatch = [&](std::uint64_t sid, http::Request& req) -> std::optional<http::Response> {
        if (req.path == "/hold") {
            workers.emplace_back(sid, std::move(req.body));
            return std::nullopt;
        }
        ++dispatched;
        require(req.method == http::Method::Post && req.path == "/split" && std::ranges::equal(req.body, payload),
                "Dispatch one complete body after filling the QUIC gap");
        http::Response response;
        response.status = 204;
        return response;
    };
    std::optional<std::uint64_t> cancelled;
    const auto on_reset = [&](std::uint64_t sid) {
        require(!cancelled && !workers.empty() && workers.back().first == sid, "Cancel the corresponding upload worker");
        workers.pop_back();
        cancelled = sid;
    };
    const auto receive = [&](auto dg) {
        require(srv.on_datagram(dg, now, dispatch, on_reset) && !srv.is_draining(),
                "HTTP/3 does not truncate a newly contiguous request at the old drain boundary");
        return true;
    };
    const auto pump = [&](int turns) {
        for (int n = 0; n < turns; ++n) {
            cli.on_timeout(now);
            srv.on_timeout(now);
            cli.poll_transmit(now, receive, 64);
            now += 500'000;
            srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); }, 64);
            now += 500'000;
        }
    };
    pump(16);
    require(cli.is_established() && srv.is_established(), "Upload handshake");

    const auto sid = cli.quic().open_local_bidi_stream().value();
    std::vector<std::uint8_t> block, wire;
    qpack::RequestEncoder enc(block);
    require(enc.begin("POST", "https", "localhost", "/split") &&
            enc.append("content-length", std::to_string(payload.size())), "Encode upload headers");
    append_varint(wire, 0x7E);
    append_varint(wire, 0);
    append_varint(wire, frame_type::Headers);
    append_varint(wire, block.size());
    wire.insert(wire.end(), block.begin(), block.end());
    append_varint(wire, frame_type::Data);
    append_varint(wire, payload.size());
    for (const auto byte : wire) {
        require(cli.quic().write_stream(sid, std::span(&byte, 1)) == 1, "Split a frame header at every byte");
        pump(1);
    }
    require(cli.quic().write_stream(sid, std::span(payload).first(warm)) == warm, "Queue the in-order upload prefix");
    pump(192);
    require(!dispatched && cli.quic().stream_send_buffered(sid) == 0 &&
            srv.quic().target_stream_recv_window() > 1024 * 1024, "Warm the receive window on this stream");

    // A single missing packet can hold back much more than 8 x 64 KiB.
    // Deliver the FIN above that gap, then let ACK-based recovery fill it.
    const auto suffix = std::span(payload).subspan(warm);
    require(cli.quic().write_stream(sid, suffix, true) == suffix.size(), "Queue the final upload flight");
    bool lost = false;
    const auto count = cli.poll_transmit(now, [&](auto dg) {
        if (!std::exchange(lost, true)) return true;
        return receive(dg);
    }, 1024);
    require(count > 512 && cli.quic().stream_send_buffered(sid) == 0 && !dispatched &&
            srv.quic().stream_readable_bytes(sid) == 0, "A gap withholds the entire last flight and FIN");
    pump(128);
    require(dispatched == 1 && !srv.is_draining() && srv.active_stream_count() == 0,
            "A recovered upload reaches the application once and retires");

    // Model the worker taking ownership. Moving a request out of the parser
    // must not free the connection budget before completion or cancellation.
    static_assert(http::kMaxHttpBodyBytes == 6 * warm);
    const auto post = [&](std::size_t bytes) {
        const auto length = std::to_string(bytes);
        const std::array<std::pair<std::string_view, std::string_view>, 1> headers{{{"content-length", length}}};
        const auto id = cli.send_request("POST", "localhost", "/hold", headers, std::span(payload).first(bytes)).value();
        pump(128);
        return id;
    };
    for (int i = 0; i < 6; ++i) {
        const auto id = post(warm);
        require(workers.size() == static_cast<std::size_t>(i + 1) && workers.back().first == id &&
                std::ranges::equal(workers.back().second, std::span(payload).first(warm)),
                "Dispatch up to the exact aggregate upload limit");
    }
    const auto overflow = post(1);
    const auto* rejected = cli.response(overflow);
    require(workers.size() == 6 && srv.active_stream_count() == 6 && rejected && rejected->reset &&
            rejected->reset_error_code == h3_error::ExcessiveLoad && !srv.is_draining(),
            "Reject only the over-budget upload stream");
    const auto finish_worker = [&] {
        const auto id = workers.back().first;
        workers.pop_back();
        http::Response response;
        response.status = 204;
        require(srv.complete(id, std::move(response)), "Complete an upload worker");
        pump(4);
    };
    finish_worker();
    const auto retry = post(warm);
    require(workers.size() == 6 && workers.back().first == retry, "Worker completion returns its exact upload budget");
    cli.quic().stop_sending(retry, h3_error::RequestCancelled);
    pump(8);
    require(cancelled == retry && workers.size() == 5 && srv.active_stream_count() == 5,
            "A peer cancelling the response releases a deferred request");
    const auto next = post(warm);
    require(workers.size() == 6 && workers.back().first == next &&
            srv.complete(retry, http::Response{}) && srv.active_stream_count() == 6,
            "A late worker completion cannot consume the replacement stream's budget");
    while (!workers.empty()) finish_worker();
    require(srv.active_stream_count() == 0 && !srv.is_draining(), "All upload slots retire");

    // Complete several worker responses together, without a QUIC transmit
    // between them. Each body needs one full DATA frame and a short tail.
    (void)srv.take_streams_completed_delta();
    constexpr auto chunk = ServerConnection::OutboundDataFrameChunk;
    for (std::size_t width : {2u, 3u, 65u}) {
        std::vector<std::uint64_t> ids;
        std::vector<std::weak_ptr<http::OwnedBody>> owners;
        for (std::size_t i = 0; i < width; ++i) ids.push_back(post(chunk + i + 1));
        require(workers.size() == width, "Hold every upload until all responses are ready");
        for (std::size_t i = 0; i < width; ++i) {
            auto owner = std::make_shared<http::OwnedBody>(std::move(workers[i].second));
            owners.emplace_back(owner);
            require(workers[i].first == ids[i] &&
                    srv.complete(ids[i], http::Response::aeds_shared(owner, owner->bytes())),
                    "Publish a shared echo response for each worker");
        }
        workers.clear();
        const auto first = std::min(width, 64uz);
        require(srv.pump(now) == first && srv.take_streams_completed_delta() == 0 &&
                srv.active_stream_count() == width, "Start at most 64 distinct responses per sweep");
        for (std::size_t i = 0; i < width; ++i) {
            require(!owners[i].expired() && (srv.quic().stream_send_buffered(ids[i]) > chunk) == (i < first),
                    "Only the first group starts DATA and all owners remain live");
        }
        if (width > first) {
            // The next sweep first reaches the previously skipped stream,
            // leaving room for only 63 tails. Two responses still need their tails.
            require(srv.pump(now) == first && srv.take_streams_completed_delta() == first - 1 &&
                    srv.active_stream_count() == 2 && srv.quic().stream_send_buffered(ids.back()) > chunk &&
                    !owners[first - 1].expired() && !owners.back().expired(),
                    "Resume after a capped sweep without skipping the last response");
        }
        const auto tails = width > first ? 2 : width;
        require(srv.pump(now) == tails && srv.take_streams_completed_delta() == tails &&
                !srv.active_stream_count() && !srv.has_responding_streams() &&
                std::ranges::all_of(owners, [](const auto& owner) { return owner.expired(); }),
                "Every short tail queues FIN and releases its owner exactly once");
        pump(128);
        for (std::size_t i = 0; i < width; ++i) {
            const auto* response = cli.response(ids[i]);
            require(response && response->complete && response->status == 200 &&
                    std::ranges::equal(response->body, std::span(payload).first(chunk + i + 1)) &&
                    cli.release_response(ids[i]), "Deliver the complete echo after releasing its owner");
        }
    }
}

void test_http3_qpack_and_connection() {
    using namespace http3;
    using namespace quic;

    // 1. RFC 9204 QPACK Static Table & Stateless Field Section Codec
    {
        const auto st = qpack::static_table();
        check(st.size() == 99 &&
              st[0].name == ":authority" &&
              st[17].name == ":method" && st[17].value == "GET" &&
              st[25].name == ":status" && st[25].value == "200" &&
              st[61].name == "x-content-type-options" && st[61].value == "nosniff" &&
              st[70].name == ":status" && st[70].value == "425" &&
              st[86].name == "early-data" && st[86].value == "1" &&
              st[97].name == "x-frame-options" && st[97].value == "deny" &&
              st[98].name == "x-frame-options" && st[98].value == "sameorigin",
              "QPACK RFC 9204 Appendix A static table indices match spec");

        std::vector<std::uint8_t> block;
        qpack::ResponseEncoder enc(block);
        check(enc.begin(200) &&
              enc.append("content-type", "text/html; charset=utf-8") &&
              enc.append("content-length", "42") &&
              enc.append("Set-Cookie", "sid=secret; HttpOnly; Secure") &&
              enc.append("X-Custom-Header", "hello-h3") &&
              enc.append_static_security_headers(),
              "QPACK ResponseEncoder encodes standard, sensitive, custom and pre-encoded security headers");

        std::vector<qpack::Header> decoded;
        check(qpack::decode_field_section(block, decoded) == qpack::DecodeStatus::Ok,
              "QPACK decode_field_section round-trips ResponseEncoder output");
        auto find_hdr = [&](std::string_view name) -> const qpack::Header* {
            for (const auto& h : decoded) if (h.name == name) return &h;
            return nullptr;
        };
        check(find_hdr(":status") && find_hdr(":status")->value == "200" &&
              find_hdr("content-type") && find_hdr("content-type")->value == "text/html; charset=utf-8" &&
              find_hdr("content-length") && find_hdr("content-length")->value == "42" &&
              find_hdr("set-cookie") && find_hdr("set-cookie")->never_index &&
              find_hdr("x-custom-header") && find_hdr("x-custom-header")->value == "hello-h3" &&
              find_hdr("x-content-type-options") && find_hdr("x-content-type-options")->value == "nosniff" &&
              find_hdr("x-frame-options") && find_hdr("x-frame-options")->value == "DENY" &&
              find_hdr("referrer-policy") && find_hdr("referrer-policy")->value == "same-origin" &&
              find_hdr("content-security-policy") && find_hdr("content-security-policy")->value == http::kStaticCspHeader,
              "QPACK decoded response headers match HTTP/1.1 & HTTP/2 security header parity");

        // Phase 37: Pre-baked append_content_type & zero-scan append_content_length exact parity + fail-closed checks
        {
            const std::array<std::pair<std::string_view, bool>, 10> mime_cases{{
                {"text/html; charset=utf-8", true},
                {"application/json", true},
                {"image/png", true},
                {"image/jpeg", true},
                {"application/octet-stream", false},
                {"text/plain; charset=utf-8", false},
                {"text/css; charset=utf-8", false},
                {"application/javascript; charset=utf-8", false},
                {"application/wasm", false},
                {"image/webp", false},
            }};
            for (const auto& [mime, is_static_1b] : mime_cases) {
                std::vector<std::uint8_t> ct_block;
                qpack::ResponseEncoder ct_enc(ct_block);
                check(ct_enc.begin(200) && ct_enc.append_content_type(mime),
                      "QPACK append_content_type encodes MIME cleanly");
                if (is_static_1b) {
                    // Prefix (2B) + :status 200 (1B) + static indexed content-type (1B) == 4B
                    check(ct_block.size() == 4, "QPACK static-indexed MIME encodes as exact 1-byte representation");
                }
                std::vector<qpack::Header> ct_dec;
                check(qpack::decode_field_section(ct_block, ct_dec) == qpack::DecodeStatus::Ok &&
                      ct_dec.size() == 2 && ct_dec[1].name == "content-type" && ct_dec[1].value == mime,
                      "QPACK append_content_type round-trips byte-exact through decode_field_section");
            }
            std::vector<std::uint8_t> bad_ct;
            qpack::ResponseEncoder bad_enc(bad_ct);
            check(bad_enc.begin(200) && !bad_enc.append_content_type("text/plain\r\nX-Inject: 1"),
                  "QPACK append_content_type rejects CRLF header injection fail-closed");

            const std::array<std::size_t, 7> len_cases{0, 1, 9, 42, 1024, 16777216, 999999999999ULL};
            for (const std::size_t sz : len_cases) {
                std::vector<std::uint8_t> cl_block;
                qpack::ResponseEncoder cl_enc(cl_block);
                check(cl_enc.begin(200) && cl_enc.append_content_length(sz),
                      "QPACK append_content_length encodes numeric length cleanly");
                if (sz == 0) {
                    check(cl_block.size() == 4 && cl_block[3] == 0xC4u,
                          "QPACK append_content_length(0) uses 1-byte static table index 4 (0xC4)");
                }
                std::vector<qpack::Header> cl_dec;
                check(qpack::decode_field_section(cl_block, cl_dec) == qpack::DecodeStatus::Ok &&
                      cl_dec.size() == 2 && cl_dec[1].name == "content-length" &&
                      cl_dec[1].value == std::to_string(sz),
                      "QPACK append_content_length round-trips exact decimal value");
            }
        }

        // Huffman-encoded literal name + value decoding (RFC 9204 §4.5.6: "www.example.com" = f1e3c2e5f23a6ba0ab90f4ff)
        // Name "x-h": raw len 3; Value Huffman "www.example.com" (12 bytes):
        const std::vector<std::uint8_t> huff_block{
            0x00, 0x00,             // RIC=0, DeltaBase=0
            0x50,                   // 01 | N=0 | T=1 | idx=0 (:authority)
            0x8C,                   // H=1 | len=12
            0xF1, 0xE3, 0xC2, 0xE5, 0xF2, 0x3A, 0x6B, 0xA0, 0xAB, 0x90, 0xF4, 0xFF
        };
        check(qpack::decode_field_section(huff_block, decoded) == qpack::DecodeStatus::Ok &&
              decoded.size() == 1 && decoded[0].name == ":authority" && decoded[0].value == "www.example.com",
              "QPACK decoder decodes RFC 7541 Huffman strings via shared consteval automaton");

        // Reject non-zero Required Insert Count & dynamic table references cleanly
        const std::vector<std::uint8_t> bad_ric{0x01, 0x00, 0xC0 | 25};
        check(qpack::decode_field_section(bad_ric, decoded) == qpack::DecodeStatus::DecompressionFailed,
              "QPACK rejects non-zero Required Insert Count when dynamic table capacity is 0");
        const std::vector<std::uint8_t> bad_dyn{0x00, 0x00, 0x80}; // T=0 dynamic indexed
        check(qpack::decode_field_section(bad_dyn, decoded) == qpack::DecodeStatus::DecompressionFailed,
              "QPACK rejects dynamic indexed references when dynamic table capacity is 0");
        const std::vector<std::uint8_t> bad_postbase{0x00, 0x00, 0x10};
        check(qpack::decode_field_section(bad_postbase, decoded) == qpack::DecodeStatus::DecompressionFailed,
              "QPACK rejects post-base references when dynamic table capacity is 0");
    }

    // Separate the client's final Handshake flight from the first 1-RTT
    // request to exercise reordering before Finished and after CONNECTION_CLOSE.
    // The server has discarded its Handshake keys in both close cases.
    for (const bool deliver_handshake_done : {false, true}) {
        std::int64_t now = 2'500'000'000LL;
        const auto client_id = ConnectionId::from_span(as_bytes("h3cli002")).value();
        const auto initial = ConnectionId::from_span(as_bytes("h3dcid02")).value();
        const auto server_id = ConnectionId::from_span(as_bytes("h3srv002")).value();
        QuicConnectionConfig cfg{};
        cfg.role = QuicRole::Client;
        ClientConnection cli(cfg, client_id, initial, now);
        cfg.role = QuicRole::Server;
        cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
        ServerConnection srv(cfg, server_id, initial, client_id, now);
        std::size_t dispatched = 0;
        const auto dispatch = [&](std::uint64_t, http::Request&) -> std::optional<http::Response> {
            ++dispatched;
            return std::nullopt;
        };
        const auto to_server = [&](auto dg) { return srv.on_datagram(dg, now, dispatch); };
        require(!cli.send_request("GET", "localhost", "/before"),
                "No request stream before transport parameters are established");
        for (int i = 0; i < 8 && !cli.is_established(); ++i) {
            cli.poll_transmit(now, to_server);
            now += 1'000'000;
            srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); });
            now += 1'000'000;
        }
        require(cli.is_established() && !srv.is_established(), "Hold Client Finished before HTTP/3 admission");
        require(cli.send_request("GET", "localhost", "/first").has_value(), "Queue first 1-RTT request");
        std::vector<std::vector<std::uint8_t>> handshake, requests;
        cli.poll_transmit(now, [&](auto dg) {
            while (!dg.empty()) {
                ParsedPacketHeader hdr{};
                require(parse_packet_header(dg, server_id.len, hdr) && hdr.payload_end && hdr.payload_end <= dg.size(),
                        "Split coalesced Handshake and 1-RTT packets at the packet boundary");
                auto& flight = hdr.type == PacketType::OneRtt ? requests : handshake;
                const auto packet = dg.first(hdr.payload_end);
                flight.emplace_back(packet.begin(), packet.end());
                dg = dg.subspan(hdr.payload_end);
            }
            return true;
        });
        require(!handshake.empty() && !requests.empty(), "Capture both encryption levels");
        for (auto& packet : requests) {
            check(srv.on_datagram_inplace(packet, now, dispatch) && !srv.quic().accepted_datagram() &&
                  !srv.quic().allocated_stream_slots() && dispatched == 0,
                  "A 1-RTT packet before Finished cannot allocate streams or dispatch");
        }
        for (const auto& packet : handshake) require(to_server(packet), "Deliver Client Finished");
        require(srv.is_established() && dispatched == 0, "Finish the handshake without consuming the held request");
        for (const auto& packet : requests) require(to_server(packet), "Deliver the held request after Finished");
        check(dispatched == 1, "The first admitted request is dispatched exactly once");

        if (deliver_handshake_done) {
            now += 1'000'000;
            require(srv.poll_transmit(now, [&](auto dg) { return cli.on_datagram(dg, now); }) &&
                    cli.quic().accepted_datagram() && cli.is_established(),
                    "Deliver HANDSHAKE_DONE before the delayed request");
            now += 1'000'000;
        }
        require(cli.send_request("GET", "localhost", "/late").has_value(), "Queue a delayed request");
        std::vector<std::uint8_t> late;
        require(cli.poll_transmit(now, [&](auto dg) {
            late.assign(dg.begin(), dg.end());
            return true;
        }, 1) == 1, "Hold an authenticated request until after the close");
        cli.quic().close(true, h3_error::NoError);
        require(!cli.send_request("GET", "localhost", "/closed"), "No new request after local close");
        require(cli.poll_transmit(now, to_server) && srv.is_draining(),
                deliver_handshake_done ? "Peer accepts CONNECTION_CLOSE after HANDSHAKE_DONE"
                                       : "Peer accepts CONNECTION_CLOSE before HANDSHAKE_DONE");
        const auto received = srv.quic().stats().packets_in;
        check(to_server(late) && !srv.quic().accepted_datagram() &&
              srv.on_datagram_inplace(late, now, dispatch) && !srv.quic().accepted_datagram() &&
              srv.quic().stats().packets_in == received && dispatched == 1,
              "Neither HTTP/3 input path can dispatch a late request while draining");
    }

    // 2. Full End-to-End RFC 9114 HTTP/3 Connection over Native QUIC v1
    {
        auto id = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
        std::int64_t now = 3'000'000'000LL;
        const auto cli_cid = ConnectionId::from_span(as_bytes("h3cli001")).value();
        const auto init_dcid = ConnectionId::from_span(as_bytes("h3dcid01")).value();
        const auto srv_cid = ConnectionId::from_span(as_bytes("h3srv001")).value();

        QuicConnectionConfig ccfg{};
        ccfg.role = QuicRole::Client;
        ccfg.alpn = "h3";
        ClientConnection cli(ccfg, cli_cid, init_dcid, now);

        QuicConnectionConfig scfg{};
        scfg.role = QuicRole::Server;
        scfg.tls_identity = id;
        scfg.alpn = "h3";
        ServerConnection srv(scfg, srv_cid, init_dcid, cli_cid, now);

        // Prepare temporary 128 KiB file for paced sendfile_fd & mid-stream revocation test
        const auto tmp_dir = std::filesystem::temp_directory_path() /
                             std::format("fsus-h3-test-{}", monotonic_ns());
        std::filesystem::create_directories(tmp_dir);
        struct DirCleanup {
            std::filesystem::path p;
            ~DirCleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
        } cleanup{tmp_dir};
        const auto file_path = tmp_dir / "asset.bin";
        std::vector<std::uint8_t> file_bytes(128 * 1024);
        for (std::size_t i = 0; i < file_bytes.size(); ++i) file_bytes[i] = static_cast<std::uint8_t>((i * 29 + 7) & 0xFFu);
        {
            std::ofstream ofs(file_path, std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(file_bytes.data()), static_cast<std::streamsize>(file_bytes.size()));
        }

        std::atomic<bool> file_valid_flag{true};
        std::optional<std::uint64_t> deferred_sid;

        ServerConnection::Dispatch dispatch = [&](std::uint64_t sid, http::Request& req) -> std::optional<http::Response> {
            check(req.is_https && req.scheme == "https", "HTTP/3 requests always carry is_https=true and scheme=https");
            req.trace_id = "h3-trace-001";
            if (req.path == "/hello") {
                const auto name = req.query_bounded("who", 32).value_or("world");
                const auto ck = req.cookie("session").value_or("none");
                http::Response r;
                r.status = 200;
                r.use_static_security_headers = true;
                r.set_content_type("text/plain; charset=utf-8");
                const std::string body = std::format("hi:{}:{}", name, ck);
                r.owned_body.assign(body.begin(), body.end());
                return r;
            }
            if (req.path == "/echo") {
                http::Response r;
                r.status = 200;
                r.set_content_type("application/octet-stream");
                r.owned_body = std::move(req.body);
                return r;
            }
            if (req.path == "/deferred") {
                deferred_sid = sid;
                return std::nullopt;
            }
            if (req.path == "/asset" || req.path == "/asset-revoke" || req.path == "/asset-window") {
                const bool revocable = (req.path == "/asset-revoke");
                auto dir = sys::DirFd::open_dir(tmp_dir.string());
                auto fd = dir.open_readonly_no_follow("asset.bin");
                check(fd.valid(), "Open temporary H3 sendfile asset");
                http::Response r;
                r.status = 200;
                r.set_content_type("application/octet-stream");
                r.sendfile_fd = std::move(fd);
                r.sendfile_offset = 0;
                r.sendfile_length = file_bytes.size();
                if (req.path != "/asset-window") {
                    r.sendfile_burst_bytes = 32 * 1024;
                    r.sendfile_pace_bytes_per_sec = 512 * 1024;
                }
                if (revocable) {
                    r.sendfile_still_valid = [&]() { return file_valid_flag.load(std::memory_order_relaxed); };
                }
                return r;
            }
            http::Response nf;
            nf.status = 404;
            nf.set_content_type("text/plain");
            return nf;
        };

        auto pump = [&](int rounds, std::int64_t step_ns = 5'000'000LL,
                        const ServerConnection::FileReader& read_file = {}) {
            for (int r = 0; r < rounds; ++r) {
                std::vector<std::vector<std::uint8_t>> c2s, s2c;
                cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 64);
                now += step_ns;
                for (const auto& dg : c2s) check(srv.on_datagram(dg, now, dispatch, {}, read_file), "H3 server RX");
                srv.poll_transmit(now, [&](auto dg) { s2c.emplace_back(dg.begin(), dg.end()); return true; }, 64, read_file);
                now += step_ns;
                for (const auto& dg : s2c) check(cli.on_datagram(dg, now), "H3 client RX");
                cli.on_timeout(now);
                srv.on_timeout(now, read_file);
            }
        };

        // Handshake + HTTP/3 SETTINGS exchange
        pump(5);
        check(cli.is_established() && srv.is_established() && cli.peer_settings_received(),
              "HTTP/3 client & server establish QUIC v1 and exchange Control SETTINGS");

        // GREASE uni stream + GET with GREASE frame, query, cookies + HEAD + POST with trailers
        check(cli.send_grease_uni_stream(), "Client sends RFC 9114 §6.2 GREASE unidirectional stream");

        const std::array<std::pair<std::string_view, std::string_view>, 1> get_hdrs{{{"cookie", "session=abc123"}}};
        const auto s_get = cli.send_request("GET", "localhost", "/hello?who=h3", get_hdrs, {}, {}, true).value();
        const auto s_head = cli.send_request("HEAD", "localhost", "/hello?who=head").value();

        const std::string post_str = "h3-payload-with-trailers";
        const std::array<std::pair<std::string_view, std::string_view>, 1> trl{{{"x-checksum", "ok"}}};
        const auto s_post = cli.send_request("POST", "localhost", "/echo", {}, as_bytes(post_str), trl).value();

        const auto s_def = cli.send_request("GET", "localhost", "/deferred").value();

        // 8 concurrent multiplexed GET streams over the SAME QUIC connection!
        std::vector<std::uint64_t> mux_sids;
        for (int i = 0; i < 8; ++i) {
            const std::string p = std::format("/hello?who=m{}", i);
            mux_sids.push_back(cli.send_request("GET", "localhost", p).value());
        }

        // Declared Content-Length > 24 MiB -> early HTTP 413 rejection!
        const std::array<std::pair<std::string_view, std::string_view>, 1> huge_cl{{{"content-length", "30000000"}}};
        const auto s_413 = cli.send_request("POST", "localhost", "/echo", huge_cl).value();

        pump(12);

        const auto* r_get = cli.response(s_get);
        check(r_get && r_get->complete && r_get->status == 200 &&
              std::string_view(reinterpret_cast<const char*>(r_get->body.data()), r_get->body.size()) == "hi:h3:abc123",
              "HTTP/3 GET with GREASE frame, query string, and cookie returns 200 with exact body");
        auto has_resp_hdr = [](const ClientConnection::ResponseView* rv, std::string_view k, std::string_view v) {
            if (!rv) return false;
            for (const auto& h : rv->headers) if (h.name == k && h.value == v) return true;
            return false;
        };
        check(has_resp_hdr(r_get, "x-frame-options", "DENY") &&
              has_resp_hdr(r_get, "x-content-type-options", "nosniff") &&
              has_resp_hdr(r_get, "strict-transport-security", http::kStaticHstsHeader) &&
              has_resp_hdr(r_get, "x-fsus-trace-id", "h3-trace-001"),
              "HTTP/3 responses inject static security headers, HSTS, and X-Fsus-Trace-Id");

        const auto* r_head = cli.response(s_head);
        check(r_head && r_head->complete && r_head->status == 200 && r_head->body.empty() &&
              has_resp_hdr(r_head, "content-length", "12"),
              "HTTP/3 HEAD emits Content-Length with zero body bytes");

        const auto* r_post = cli.response(s_post);
        check(r_post && r_post->complete && r_post->status == 200 &&
              std::string_view(reinterpret_cast<const char*>(r_post->body.data()), r_post->body.size()) == post_str,
              "HTTP/3 POST with DATA + trailing HEADERS echoes body bit-exact");

        const auto* r_413 = cli.response(s_413);
        check(r_413 && r_413->complete && r_413->status == 413,
              "HTTP/3 rejects oversize declared Content-Length early with HTTP 413");

        for (int i = 0; i < 8; ++i) {
            const auto* rm = cli.response(mux_sids[static_cast<std::size_t>(i)]);
            const std::string exp = std::format("hi:m{}:none", i);
            check(rm && rm->complete && rm->status == 200 &&
                  std::string_view(reinterpret_cast<const char*>(rm->body.data()), rm->body.size()) == exp,
                  "HTTP/3 multiplexes 8 concurrent streams concurrently over 1 QUIC connection");
        }

        // Complete async deferred stream
        check(deferred_sid.has_value() && *deferred_sid == s_def, "HTTP/3 offloads deferred request without blocking");
        {
            http::Response dr;
            dr.status = 200;
            dr.set_content_type("text/plain");
            const std::string db = "async-h3-done";
            dr.owned_body.assign(db.begin(), db.end());
            check(srv.complete(s_def, std::move(dr), ResponseMeta{"h3-async", {}}), "Server completes deferred H3 stream");
        }
        pump(6);
        const auto* r_def = cli.response(s_def);
        check(r_def && r_def->complete && r_def->status == 200 &&
              std::string_view(reinterpret_cast<const char*>(r_def->body.data()), r_def->body.size()) == "async-h3-done",
              "Client receives async deferred HTTP/3 response");

        // 256 KiB POST binary upload + echo + 128 KiB paced sendfile_fd + mid-stream revocation
        std::vector<std::uint8_t> big_post(256 * 1024);
        for (std::size_t i = 0; i < big_post.size(); ++i) big_post[i] = static_cast<std::uint8_t>((i * 41 + 3) & 0xFFu);
        const auto s_big = cli.send_request("POST", "localhost", "/echo", {}, big_post).value();
        const auto s_file = cli.send_request("GET", "localhost", "/asset").value();
        const auto s_rev = cli.send_request("GET", "localhost", "/asset-revoke").value();

        pump(2, 5'000'000LL);
        file_valid_flag.store(false, std::memory_order_relaxed); // Revoke mid-transfer!
        pump(45, 8'000'000LL);

        const auto* r_big = cli.response(s_big);
        check(r_big && r_big->complete && r_big->status == 200 && r_big->body == big_post,
              "HTTP/3 256 KiB binary POST upload/echo succeeds bit-exact");
        const auto* r_file = cli.response(s_file);
        check(r_file && r_file->complete && r_file->status == 200 && r_file->body == file_bytes,
              "HTTP/3 128 KiB burst+paced sendfile_fd streams bit-exact");
        const auto* r_rev = cli.response(s_rev);
        check(r_rev && r_rev->reset && r_rev->reset_error_code == h3_error::InternalError,
              "HTTP/3 mid-stream sendfile_still_valid revocation resets stream with H3_INTERNAL_ERROR");

        const auto s_window = cli.send_request("GET", "localhost", "/asset-window").value();
        auto expected_file_stream = s_window;
        std::shared_ptr<ServerConnection::FileRead> pending_read;
        std::size_t read_requests = 0;
        const ServerConnection::FileReader read_file = [&](std::uint64_t sid, const auto& fd,
                                                            std::uint64_t offset, std::size_t length) {
            check(sid == expected_file_stream && !pending_read && offset == 0 && length == file_bytes.size(),
                  "Unpaced H3 sends one async read for the complete 128 KiB file window");
            ++read_requests;
            pending_read = std::make_shared<ServerConnection::FileRead>();
            pending_read->length = length;
            pending_read->bytes = std::make_unique_for_overwrite<std::uint8_t[]>(length);
            pending_read->received = fd->pread_exact({pending_read->bytes.get(), length}, offset);
            return pending_read;
        };
        bool refused = false;
        const ServerConnection::FileReader refuse_file = [&](std::uint64_t, const auto&, std::uint64_t, std::size_t) {
            refused = true;
            return std::shared_ptr<ServerConnection::FileRead>{};
        };
        for (int turn = 0; turn < 16 && !refused; ++turn) pump(1, 500'000LL, refuse_file);
        require(refused && !srv.complete_file_read(s_window, {}), "An empty file window cannot signal readiness");
        for (int turn = 0; turn < 48; ++turn) {
            if (pending_read) {
                check(srv.complete_file_read(s_window, pending_read), "H3 accepts the async file window completion");
                pending_read.reset();
            }
            pump(1, 5'000'000LL, read_file);
            const auto* response = cli.response(s_window);
            if (response && response->complete) break;
        }
        const auto* r_window = cli.response(s_window);
        check(read_requests == 1 && r_window && r_window->complete && r_window->status == 200 &&
              r_window->body == file_bytes, "H3 drains the async file window across DATA frames bit-exact");

        const auto s_cancel = cli.send_request("GET", "localhost", "/asset-window").value();
        expected_file_stream = s_cancel;
        for (int turn = 0; turn < 16 && !pending_read; ++turn) pump(1, 5'000'000LL, read_file);
        check(pending_read && read_requests == 2, "H3 response has an asynchronous file window to cancel");
        cli.quic().stop_sending(s_cancel, h3_error::RequestCancelled);
        for (int turn = 0; turn < 16 && !pending_read->cancel.stop_requested(); ++turn) {
            pump(1, 5'000'000LL, read_file);
        }
        check(pending_read->cancel.stop_requested() && !srv.complete_file_read(s_cancel, pending_read),
              "Cancelling the response releases its window and discards a late file completion");
        pending_read.reset();

        const auto s_ready_cancel = cli.send_request("GET", "localhost", "/asset-window").value();
        expected_file_stream = s_ready_cancel;
        for (int turn = 0; turn < 16 && !pending_read; ++turn) pump(1, 5'000'000LL, read_file);
        check(pending_read && read_requests == 3, "H3 response has another asynchronous file window");
        const auto buffered_before = srv.quic().stream_send_buffered(s_ready_cancel);
        require(pending_read && !srv.pump(now) && !pending_read->cancel.stop_requested() &&
                srv.quic().stream_send_buffered(s_ready_cancel) == buffered_before,
                "An omitted reader cannot bypass a pending async window");
        check(srv.complete_file_read(s_ready_cancel, pending_read) && srv.has_responding_streams() &&
              srv.quic().stream_send_buffered(s_ready_cancel) == buffered_before,
              "H3 marks the file window ready without adding DATA to the stream");

        // Process the peer's cancellation before the next server transmit pass.
        cli.quic().stop_sending(s_ready_cancel, h3_error::RequestCancelled);
        for (int turn = 0; turn < 16 && !pending_read->cancel.stop_requested(); ++turn) {
            cli.poll_transmit(now, [&](auto dg) {
                check(srv.on_datagram(dg, now, dispatch, {}, read_file), "H3 server receives client cancellation");
                return true;
            }, 64);
            now += 5'000'000LL;
        }
        check(pending_read->cancel.stop_requested() && !srv.has_responding_streams() &&
              !srv.complete_file_read(s_ready_cancel, pending_read),
              "Cancelling a ready file releases the response slot and rejects a stale completion");
        pending_read.reset();

        pump(16);
        const auto* r_ready_cancel = cli.response(s_ready_cancel);
        check(r_ready_cancel && r_ready_cancel->reset && r_ready_cancel->body.empty() &&
              r_ready_cancel->reset_error_code == h3_error::RequestCancelled,
              "H3 cancels the ready file before sending any DATA");

        // Delay the final paced window by exhausting the async file queue.
        // Once its pacing delay has elapsed, only the queue backoff should
        // wake the connection. Cancelling before the retry must disarm it.
        (void)srv.take_streams_completed_delta();
        const auto paced_id = cli.send_request("GET", "localhost", "/asset").value();
        std::size_t attempts = 0;
        const ServerConnection::FileReader limited = [&](std::uint64_t sid, const auto& fd,
                std::uint64_t offset, std::size_t length) -> std::shared_ptr<ServerConnection::FileRead> {
            constexpr std::array<std::size_t, 3> starts{0, 32768, 98304};
            constexpr std::array<std::size_t, 3> sizes{32768, 65536, 32768};
            require(!pending_read && sid == paced_id && attempts < starts.size() &&
                    offset == starts[attempts] && length == sizes[attempts], "Submit each paced window once");
            if (++attempts == 3) return {};
            pending_read = std::make_shared<ServerConnection::FileRead>();
            pending_read->length = length;
            pending_read->bytes = std::make_unique_for_overwrite<std::uint8_t[]>(length);
            pending_read->received = fd->pread_exact({pending_read->bytes.get(), length}, offset);
            return pending_read;
        };
        for (int turn = 0; turn < 16 && !pending_read; ++turn) pump(1, 500'000LL, limited);
        const auto finish_read = [&] {
            require(pending_read && srv.complete_file_read(paced_id, pending_read), "Publish a paced file window");
            pending_read.reset();
            require(srv.pump(now, limited) == 1, "Write exactly one frame from the ready window");
        };
        finish_read();
        require(!srv.pump(now, limited) && attempts == 2, "Start the first paced read after the burst");
        finish_read();
        // 64 KiB at 512 KiB/s costs 125 ms. Drain the first two windows
        // while advancing only the simulated clock, up to 5 ms before expiry.
        pump(12, 5'000'000LL, limited);
        require(attempts == 2, "Respect the full pacing interval");
        now += 5'000'000LL;
        require(!srv.pump(now, limited) && attempts == 3 && srv.quic().next_deadline_ns() > now + 5'000'000LL &&
                srv.next_deadline_ns() == now + 5'000'000LL, "Queue backoff supersedes the expired pace timer");
        cli.quic().stop_sending(paced_id, h3_error::RequestCancelled);
        pump(16, 500'000LL, limited);
        const auto* stopped = cli.response(paced_id);
        require(stopped && stopped->reset && stopped->reset_error_code == h3_error::RequestCancelled &&
                attempts == 3 && !srv.has_responding_streams() && !srv.take_streams_completed_delta() &&
                srv.next_deadline_ns() == srv.quic().next_deadline_ns() && srv.next_deadline_ns() > now,
                "Cancelling during backoff cannot report FIN or leave an expired file timer");

        const auto s_neighbor = cli.send_request("GET", "localhost", "/hello").value();
        pump(16);
        const auto* r_neighbor = cli.response(s_neighbor);
        check(r_neighbor && r_neighbor->complete && r_neighbor->status == 200,
              "Cancelling a file response leaves other requests on the connection usable");

        // RFC 9114 §5.2 GOAWAY: client sees GOAWAY limit and new requests are rejected with H3_REQUEST_REJECTED
        srv.goaway();
        pump(4);
        check(cli.peer_goaway_id().has_value() && *cli.peer_goaway_id() == s_neighbor + 4,
              "HTTP/3 server GOAWAY advertises exact next client bidirectional stream ID");
        const auto s_after = cli.send_request("GET", "localhost", "/hello").value();
        pump(4);
        const auto* r_after = cli.response(s_after);
        check(r_after && r_after->reset && r_after->reset_error_code == h3_error::RequestRejected,
              "HTTP/3 rejects requests >= GOAWAY stream ID with H3_REQUEST_REJECTED (0x010B)");
    }

    // 3. Wave 4 hardening: H3/QUIC 200-stream pool churn, delayed-packet closed-stream replay protection,
    //    and unmaterialized RcuBorrowPin promotion on >64 KiB buffered H3 responses!
    {
        struct H3Snap {
            std::vector<std::uint8_t> body;
            std::atomic<bool>* alive = nullptr;
            ~H3Snap() {
                if (alive) alive->store(false, std::memory_order_release);
            }
        };
        std::atomic<bool> big_snap_alive{true};
        WaitFreeStripedRcu<H3Snap> rcu;
        {
            auto s1 = std::make_shared<H3Snap>();
            s1->body.resize(96 * 1024);
            for (std::size_t i = 0; i < s1->body.size(); ++i) {
                s1->body[i] = static_cast<std::uint8_t>((i * 31 + 11) & 0xFFu);
            }
            s1->alive = &big_snap_alive;
            rcu.store(std::move(s1));
        }

        auto id = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
        std::int64_t now = 6'000'000'000LL;
        const auto cli_cid = ConnectionId::from_span(as_bytes("w4cli001")).value();
        const auto init_dcid = ConnectionId::from_span(as_bytes("w4dcid01")).value();
        const auto srv_cid = ConnectionId::from_span(as_bytes("w4srv001")).value();

        QuicConnectionConfig ccfg{};
        ccfg.role = QuicRole::Client;
        ccfg.alpn = "h3";
        ClientConnection cli(ccfg, cli_cid, init_dcid, now);

        QuicConnectionConfig scfg{};
        scfg.role = QuicRole::Server;
        scfg.tls_identity = id;
        scfg.alpn = "h3";
        ServerConnection srv(scfg, srv_cid, init_dcid, cli_cid, now);

        std::weak_ptr<std::vector<std::uint8_t>> inline_owner;
        int once_dispatches = 0;
        ServerConnection::Dispatch dispatch = [&](std::uint64_t, http::Request& req) -> std::optional<http::Response> {
            req.trace_id = "w4-h3";
            if (req.path == "/once") {
                ++once_dispatches;
                return http::Response::text("executed-once", 200);
            }
            if (req.path == "/inline") {
                auto owner = std::make_shared<std::vector<std::uint8_t>>(1536, 0xA7);
                inline_owner = owner;
                auto r = http::Response::aeds_shared(owner, std::span(*owner));
                r.set_header("ETag", "\"inline\"");
                return r;
            }
            if (req.path == "/pinned-big") {
                auto guard = rcu.read_guard();
                const auto span = std::span<const std::uint8_t>(guard->body);
                return http::Response::aeds_shared_pinned(guard.detach_pin(), span, 200);
            }
            if (req.path == "/no-content") {
                http::Response r;
                r.status = 204;
                return r;
            }
            return http::Response::text("ok-small", 200);
        };

        auto pump = [&](int rounds, std::int64_t step_ns = 5'000'000LL) {
            for (int r = 0; r < rounds; ++r) {
                std::vector<std::vector<std::uint8_t>> c2s, s2c;
                cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 64);
                now += step_ns;
                for (const auto& dg : c2s) check(srv.on_datagram(dg, now, dispatch), "W4 H3 server RX");
                srv.poll_transmit(now, [&](auto dg) { s2c.emplace_back(dg.begin(), dg.end()); return true; }, 64);
                now += step_ns;
                for (const auto& dg : s2c) check(cli.on_datagram(dg, now), "W4 H3 client RX");
                cli.on_timeout(now);
                srv.on_timeout(now);
            }
        };

        pump(5);
        check(cli.is_established() && srv.is_established(), "Wave 4 H3 handshake established");

        // 3a. Delayed-packet closed-stream replay protection (RFC 9000 §3.2):
        // Hold the original GET /once datagram in flight, let client PTO retransmit GET /once at a fresh PN
        // until stream completes & closes on server, then deliver the delayed original datagram!
        const auto s_once = cli.send_request("GET", "localhost", "/once").value();
        std::vector<std::vector<std::uint8_t>> delayed_dgrams;
        cli.poll_transmit(now, [&](auto dg) { delayed_dgrams.emplace_back(dg.begin(), dg.end()); return true; }, 8);
        check(!delayed_dgrams.empty(), "Captured original GET /once datagram to delay across PTO");

        // Advance past client PTO so client retransmits GET /once at a new packet number and completes it
        for (int iter = 0; iter < 12; ++iter) {
            const auto dl = cli.next_deadline_ns();
            if (dl > now) now = dl;
            cli.on_timeout(now);
            pump(2);
            const auto* rv = cli.response(s_once);
            if (rv && rv->complete) break;
        }
        // Pump extra ACKs so server closes s_once and frees its slot
        pump(4);
        const auto* r_once = cli.response(s_once);
        check(r_once && r_once->complete && r_once->status == 200 && once_dispatches == 1 &&
              srv.active_stream_count() == 0,
              "GET /once completed via PTO retransmit and closed on server");

        // Now deliver the delayed original datagram (valid unseen PN, valid AEAD, STREAM(s_once, FIN))!
        for (const auto& dg : delayed_dgrams) {
            check(srv.on_datagram(dg, now, dispatch), "Server ignores delayed STREAM for closed peer stream cleanly");
        }
        pump(3);
        check(once_dispatches == 1 && srv.active_stream_count() == 0 && !srv.is_closed(),
              "Delayed STREAM datagram for already-closed peer stream does NOT re-open stream or replay request");

        // 3b. Unmaterialized RcuBorrowPin on >64 KiB buffered H3 response (promoted before st.response buffering!)
        const auto s_big = cli.send_request("GET", "localhost", "/pinned-big").value();
        // Deliver client request to server so respond_on_stream buffers st.response (96 KiB > 64 KiB immediate threshold)
        {
            std::vector<std::vector<std::uint8_t>> c2s;
            cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 8);
            now += 5'000'000LL;
            for (const auto& dg : c2s) check(srv.on_datagram(dg, now, dispatch), "H3 server RX /pinned-big");
        }
        // Swap RCU 20 times & reclaim retired slots BEFORE pumping 96 KiB across QUIC!
        for (int g = 0; g < 20; ++g) {
            auto s_next = std::make_shared<H3Snap>();
            s_next->body.assign(32, static_cast<std::uint8_t>(g));
            rcu.store(std::move(s_next));
        }
        rcu.try_reclaim_retired([](std::shared_ptr<const H3Snap>) noexcept {});
        check(big_snap_alive.load(std::memory_order_acquire),
              "H3 ServerConnection promoted RcuBorrowPin so 96 KiB snapshot stays alive across RCU swaps");

        pump(25);
        const auto* r_big = cli.response(s_big);
        check(r_big && r_big->complete && r_big->status == 200 && r_big->body.size() == 96 * 1024 &&
              r_big->body[0] == 11 && r_big->body[96 * 1024 - 1] == static_cast<std::uint8_t>(((96 * 1024 - 1) * 31 + 11) & 0xFFu),
              "H3 96 KiB promoted RcuBorrowPin response delivered bit-exact");
        check(!big_snap_alive.load(std::memory_order_acquire),
              "H3 promoted 96 KiB snapshot released cleanly once stream finished");

        // Reuse the buffered response slot. QUIC must own the complete
        // inline response before any packet is sent to the client.
        const auto slots = srv.allocated_req_slots();
        (void)srv.take_streams_completed_delta();
        const auto s_inline = cli.send_request("GET", "localhost", "/inline").value();
        require(cli.poll_transmit(now, [&](auto dg) { return srv.on_datagram(dg, now, dispatch); }, 8) &&
                srv.take_streams_completed_delta() == 1 && srv.allocated_req_slots() == slots &&
                !srv.active_stream_count() && !srv.has_responding_streams() &&
                srv.quic().stream_send_buffered(s_inline) > 1536 && inline_owner.expired(),
                "Inline completion releases the application owner before transmission");
        pump(8);
        const auto* r_inline = cli.response(s_inline);
        require(r_inline && r_inline->complete && !r_inline->reset && r_inline->status == 200 &&
                r_inline->body.size() == 1536 &&
                std::ranges::all_of(r_inline->body, [](auto b) { return b == 0xA7; }) &&
                std::ranges::any_of(r_inline->headers, [](const auto& h) {
                    return h.name == "etag" && h.value == "\"inline\"";
                }) && cli.release_response(s_inline), "The recycled slot delivers the new body and ETag through FIN");

        // 3c. 200-stream rapid churn (50 waves x 4 streams: GET, HEAD, 204, RESET_STREAM)
        // Verifies flat pooled stream tables recycle slots without leaking or growing linearly!
        for (int wave = 0; wave < 50; ++wave) {
            const auto s1 = cli.send_request("GET", "localhost", "/ok").value();
            const auto s2 = cli.send_request("HEAD", "localhost", "/ok").value();
            const auto s3 = cli.send_request("GET", "localhost", "/no-content").value();
            const auto s4 = cli.send_request("POST", "localhost", "/ok", {}, {}, {}, false).value();
            cli.quic().reset_stream(s4, h3_error::RequestCancelled);
            pump(4);
            const auto* rv1 = cli.response(s1);
            const auto* rv2 = cli.response(s2);
            const auto* rv3 = cli.response(s3);
            check(rv1 && rv1->complete && rv1->status == 200 &&
                  rv2 && rv2->complete && rv2->status == 200 && rv2->body.empty() &&
                  rv3 && rv3->complete && rv3->status == 204,
                  "H3 wave churn responses completed accurately");
            const auto* cancelled = cli.response(s4);
            require(cancelled && cancelled->reset && cancelled->reset_error_code == h3_error::RequestCancelled,
                    "Peer confirms cancellation on each wave");
            require(cli.release_response(s1) && cli.release_response(s2) && cli.release_response(s3) &&
                    cli.release_response(s4) && !cli.response(s4),
                    "Finished and reset client responses can be discarded on each wave");
        }
        pump(4);
        check(srv.active_stream_count() == 0 &&
              srv.allocated_req_slots() <= 8 &&
              srv.quic().allocated_stream_slots() <= 20,
              "H3/QUIC 200-stream churn recycled flat pool slots with bounded memory (zero leak)");
    }

    std::cout << "  [PASS] HTTP/3 & QPACK (RFC 9204 Static/Huffman/Security, RFC 9114 SETTINGS/GREASE/Trailers/413/8-Mux/256KB-POST/Sendfile+Revoke/GOAWAY, Wave4 Churn/Replay/RcuPin)\n";
}

void test_udp_receive_batch() {
    const sys::FileFd server(sys::create_nonblocking_udp_listener("127.0.0.1", 0, false));
    const auto dst = sys::udp_endpoint_from_ip("127.0.0.1", sys::socket_local_port(server.native())).value();
    constexpr std::size_t cap = 64;
    std::array<std::array<std::uint8_t, cap>, 3> buffers;
    std::array<std::uint8_t*, 3> ptrs;
    for (std::size_t i = 0; i < buffers.size(); ++i) ptrs[i] = buffers[i].data();
    sys::UdpReceiveBatch receiver(ptrs, cap);
    check(!receiver.enable_coalescing(-1), "invalid socket cannot enable UDP coalescing");
    // Unsupported kernels use the same fixed-size receive path as ordinary clients.
    const bool enabled = receiver.enable_coalescing(server.native());
    check(!enabled || receiver.enable_coalescing(server.native()), "coalescing setup is idempotent");

    std::array<sys::UdpPacketMeta, 3> packets;
    std::array<std::uint8_t, sys::UdpSendBatch::Capacity * 96> arena;
    sys::UdpSendBatch sender(arena);
    constexpr std::array<std::size_t, 18> lengths{
        64, 64, 64, 64, 64, 64, 64, 11, 65, 65, 17, 0, 41, 41, 41, 5, 0, 1
    };
    for (unsigned trial = 0; trial < 3; ++trial) {
        // Queue both source ports before the first receive. A batch may
        // contain an unfinished group followed by a different peer.
        const std::array<sys::FileFd, 2> clients{
            sys::FileFd(sys::create_nonblocking_udp_client(false)),
            sys::FileFd(sys::create_nonblocking_udp_client(false))
        };
        const auto value = [trial](std::size_t peer, std::size_t packet, std::size_t offset) {
            return static_cast<std::uint8_t>(trial * 71 + peer * 89 + packet * 17 + offset);
        };
        std::array<std::uint16_t, 2> ports;
        for (std::size_t peer = 0; peer < clients.size(); ++peer) {
            for (std::size_t i = 0; i < lengths.size(); ++i) {
                const auto slot = sender.acquire();
                require(slot.size() >= lengths[i], "UDP test transmit slot available");
                for (std::size_t j = 0; j < lengths[i]; ++j) slot[j] = value(peer, i, j);
                require(sender.commit(lengths[i], dst), "UDP test datagram committed");
            }
            require(sender.send(clients[peer].native()) == lengths.size(), "mixed UDP runs submitted");
            ports[peer] = sys::socket_local_port(clients[peer].native());
        }
        require(ports[0] && ports[1] && ports[0] != ports[1], "independent UDP sources");
        std::array<std::size_t, 2> received{};
        bool blocked = false;
        const auto complete = [&] { return received[0] == lengths.size() && received[1] == lengths.size(); };
        for (unsigned turn = 0; !complete() && turn < 96; ++turn) {
            const auto limit = 1 + (turn % packets.size());
            const auto n = receiver.receive(server.native(), std::span(packets).first(limit), blocked);
            if (!n) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
                continue;
            }
            require(!blocked && n <= limit, "UDP output limit respected");
            for (const auto& datagram : std::span(packets).first(n)) {
                const auto peer = datagram.peer.port == ports[0] ? 0u : 1u;
                require(datagram.peer.is_loopback && datagram.peer.port == ports[peer] && received[peer] < lengths.size(),
                        "UDP source preserved across turns");
                const auto index = received[peer]++;
                const auto size = lengths[index];
                if (size > cap) {
                    check(datagram.truncated && !datagram.data && !datagram.size, "oversized segment never exposes a prefix");
                } else {
                    require(!datagram.truncated && datagram.size == size && (!size || datagram.data),
                            "original segment length including empty data and short final segments");
                    for (std::size_t j = 0; j < size; ++j) {
                        require(datagram.data[j] == value(peer, index, j), "UDP packet bytes preserved across turns");
                        datagram.data[j] = 0; // QUIC packet protection also changes its own view in place.
                    }
                }
            }
            const bool buffered = receiver.buffered();
            check(!receiver.receive(server.native(), {}, blocked) && buffered == receiver.buffered(),
                  "empty output span cannot consume a pending datagram");
        }
        check(complete() && !receiver.buffered() &&
              receiver.receive(server.native(), packets, blocked) == 0 && blocked,
              "UDP batch drained in order without duplicates");
    }
}

void test_udp_send_batch() {
    constexpr auto count = sys::UdpSendBatch::Capacity;
    std::array<std::uint8_t, count * 8> storage{};
    sys::UdpSendBatch sender(storage);
    auto peer = sys::udp_endpoint_from_ip("127.0.0.1", 8000).value();
    check(sender.acquire().size() == 8 && !sender.commit(9, peer) && !sender.pending(),
          "oversized UDP datagrams cannot advance the batch");
    for (unsigned i = 0; i < 6; ++i) {
        auto slot = sender.acquire();
        require(slot.size() == 8, "UDP packet can use an entire slot");
        std::fill_n(slot.begin(), i + 1, static_cast<std::uint8_t>(i));
        ++peer.port;
        require(sender.commit(i + 1, peer), "UDP packet committed");
    }

    // First two accepted, one hard failure, then a blocked socket. Neither
    // the accepted prefix nor the failed packet may be submitted again.
    unsigned calls = 0;
    bool valid = true;
    const auto submit = [&](std::span<const sys::UdpTxDatagram> packets, bool& wb) -> std::size_t {
        const std::size_t first = 6 - packets.size();
        for (std::size_t i = first; i < 6; ++i) {
            const auto& packet = packets[i - first];
            valid &= packet.size == i + 1 && packet.peer.port == 8001 + i &&
                packet.data == storage.data() + i * (i + 1) / 2 &&
                std::all_of(packet.data, packet.data + packet.size, [i](auto b) { return b == i; });
        }
        switch (++calls) {
            case 1: valid &= first == 0; return 2;
            case 2: valid &= first == 2; return 0;
            case 3: valid &= first == 3; wb = true; return 0;
            case 4: valid &= first == 3; wb = true; return 1;
            default: valid &= first == 4; return packets.size();
        }
    };
    check(sender.drain(submit) == 2 && sender.blocked() && sender.pending() == 3 && calls == 3,
          "partial sends preserve the first unsubmitted datagram");
    check(sender.acquire().empty() && !sender.commit(1, peer), "blocked UDP batch cannot be overwritten");
    check(sender.drain(submit) == 1 && sender.blocked() && sender.pending() == 2 && calls == 4,
          "would-block can follow an accepted prefix");
    check(sender.drain(submit) == 2 && valid && calls == 5 && !sender.blocked() && !sender.pending(),
          "UDP suffix retains original bytes and destination until accepted");
    check(sender.drain(submit) == 0 && calls == 5, "empty batches do not issue socket calls");

    for (std::size_t i = 0; i < count; ++i) {
        require(sender.acquire().data() == storage.data() + i * 8 && sender.commit(8, peer),
                "every full packet fits in the original arena");
    }
    check(sender.full() && sender.acquire().empty() && !sender.commit(0, peer), "no overwrite at the batch limit");
    const auto block = [](auto, bool& wb) { wb = true; return std::size_t{0}; };
    check(sender.drain(block) == 0 && sender.pending() == count && sender.blocked(), "full blocked batch retained");
    sender.clear();
    check(!sender.full() && !sender.blocked() && sender.acquire().data() == storage.data(),
          "expired batch can be abandoned in constant space");
    for (std::size_t i = 0; i < count; ++i) require(sender.commit(0, peer), "empty UDP packet committed");
    unsigned failures = 0;
    check(sender.drain([&](auto, bool&) { ++failures; return std::size_t{0}; }) == 0 &&
          failures == count && !sender.pending(), "permanent errors make bounded progress");
}

void test_phase6_platform_io_and_request_headers() {
    // 1. Request O(1) indexed fast header slots (hit, miss, first-wins, reset_for_reuse, and unindexed fallback)
    http::Request req;
    req.add_header_sv("Host", "example.test");
    req.add_header_sv("user-agent", "FsusBench/3.0");
    req.add_header_sv("Accept-Encoding", "gzip, br");
    req.add_header_sv("X-Fsus-Client-Mutation-Id", "mut-1");
    req.add_header_sv("X-Fsus-Client-Mutation-Id", "mut-2");
    req.add_header_sv("X-Custom-Header", "custom-val");
    req.mark_headers_indexed();

    check(req.header("host") == "example.test" &&
          req.header("User-Agent") == "FsusBench/3.0" &&
          req.header("accept-encoding") == "gzip, br" &&
          req.header("X-Fsus-Client-Mutation-Id") == "mut-1" &&
          req.header("x-custom-header") == "custom-val" &&
          !req.header("If-None-Match").has_value() &&
          !req.header("Early-Data").has_value() &&
          !req.header("Range").has_value(),
          "Indexed Request::header handles hits, misses, case-insensitivity, and first-wins");

    check(req.header_count("X-fsus-client-mutation-id") == 2 &&
          req.header_count("User-AGENT") == 1 && !req.header_count("Origin") &&
          req.match_header("x-custom-header").first == "custom-val",
          "Indexed and unindexed names retain exact multiplicity");
    req.add_header_sv("Origin", "https://first.example");
    req.add_header_sv("oRIgin", "https://second.example");
    check(req.match_header("origin").first == "https://first.example" && req.header_count("Origin") == 2,
          "Appending fields after indexing preserves first value and count");
    req.reset_for_reuse();
    for (unsigned i = 0; i < 256; ++i) req.add_header_sv("Origin", "https://one.example");
    req.add_header_sv("Sec-Fetch-Site", "same-origin");
    req.mark_headers_indexed();
    check(req.header_count("Origin") == 256 && req.header("sec-fetch-site") == "same-origin",
          "Synthetic oversized header lists fall back to exact scans");
    req.reset_for_reuse();
    req.headers.emplace_back("User-Agent", "ManualUnindexed");
    check(req.header("user-agent") == "ManualUnindexed" && req.header_count("Origin") == 0,
          "Request::header falls back seamlessly when headers are populated manually without indexing");

    // 2. UDP batch TX (sendmmsg on Linux / loop on macOS) + batch RX > 32 datagrams (48-packet batch)
    int srv_fd = sys::create_nonblocking_udp_listener("127.0.0.1", 0, false);
    int cli_fd = sys::create_nonblocking_udp_client(false);
    const std::uint16_t srv_port = sys::socket_local_port(srv_fd);
    const auto dst_ep = sys::udp_endpoint_from_ip("127.0.0.1", srv_port).value();
    constexpr std::size_t kCount = 48;
    std::array<std::array<std::uint8_t, 32>, kCount> payloads{};
    std::array<sys::UdpTxDatagram, kCount> tx{};
    for (std::size_t i = 0; i < kCount; ++i) {
        payloads[i].fill(static_cast<std::uint8_t>(i + 1));
        tx[i] = sys::UdpTxDatagram{payloads[i].data(), payloads[i].size(), dst_ep};
    }
    bool wb = false;
    const std::size_t sent = sys::udp_send_batch(cli_fd, tx, wb);
    check(sent == kCount && !wb, "udp_send_batch transmits 48-datagram batch");

    std::array<std::array<std::uint8_t, 64>, 64> rx_bufs{};
    std::array<std::uint8_t*, 64> rx_ptrs{};
    for (std::size_t i = 0; i < 64; ++i) rx_ptrs[i] = rx_bufs[i].data();
    std::array<sys::UdpPacketMeta, 64> rx_meta{};
    std::size_t total_rx = 0;
    for (int tries = 0; tries < 20 && total_rx < kCount; ++tries) {
        bool rwb = false;
        std::size_t got = sys::udp_recv_batch(srv_fd, rx_ptrs, 64, rx_meta, rwb);
        total_rx += got;
        if (got == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    check(total_rx == kCount, "udp_recv_batch receives full 48-datagram batch (> 32 cap)");

    constexpr std::size_t kFullSize = quic::DefaultMaxUdpPayload;
    std::vector<std::array<std::uint8_t, kFullSize>> segmented_payloads(65);
    std::array<sys::UdpTxDatagram, 65> segmented{};
    for (std::size_t i = 0; i < segmented.size(); ++i) {
        segmented_payloads[i].fill(static_cast<std::uint8_t>(i + 1));
        segmented[i] = {segmented_payloads[i].data(), kFullSize, dst_ep};
    }

    auto check_received = [&](std::span<const sys::UdpTxDatagram> expected) {
        std::array<std::uint8_t, kFullSize + 1> received;
        sys::UdpEndpoint from;
        for (const auto& packet : expected) {
            bool blocked = false;
            std::ptrdiff_t size = 0;
            for (int tries = 0; tries < 20; ++tries) {
                size = sys::udp_recvfrom_nonblocking(srv_fd, received, from, blocked);
                if (!blocked) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            check(!blocked && size == static_cast<std::ptrdiff_t>(packet.size) &&
                  std::equal(received.begin(), received.begin() + size, packet.data),
                  "UDP received the original length and payload in submission order");
        }
        bool blocked = false;
        (void)sys::udp_recvfrom_nonblocking(srv_fd, received, from, blocked);
        check(blocked, "UDP receiver has no duplicate or out-of-prefix datagrams");
    };

    std::vector<std::uint8_t> arena(kFullSize * sys::UdpSendBatch::Capacity);
    sys::UdpSendBatch sender(arena);
    const auto enqueue = [&](std::span<const sys::UdpTxDatagram> packets) {
        for (const auto& packet : packets) {
            const auto slot = sender.acquire();
            require(slot.size() >= packet.size, "room for original UDP datagram");
            std::copy_n(packet.data, packet.size, slot.data());
            require(sender.commit(packet.size, packet.peer), "original UDP datagram committed");
        }
    };
    const std::array<std::size_t, 7> sizes{kFullSize, kFullSize, 257, kFullSize, kFullSize, 19, 0};
    auto varied = std::span(segmented).first(sizes.size());
    for (std::size_t i = 0; i < sizes.size(); ++i) varied[i].size = sizes[i];
    enqueue(varied);
    check(sender.send(cli_fd) == varied.size() && !sender.pending(), "UDP sends mixed sizes in one arena");
    check_received(varied);
    enqueue(varied.last(1));
    check(sender.send(cli_fd) == 1 && !sender.pending(), "empty UDP datagram accepted");
    check_received(varied.last(1));

#if defined(__linux__)
    check(sys::udp_send_segmented_batch(cli_fd, varied, wb) == varied.size() && !wb,
          "UDP segmentation preserves mixed-size and empty datagrams");
    check_received(varied);
    for (auto& packet : varied) packet.size = kFullSize;
    enqueue(std::span(segmented).first(64));
    check(sender.send(cli_fd) == 64 && !sender.pending(), "UDP sends more than one full-size GSO group");
    check_received(std::span(segmented).first(64));
    check(sys::udp_send_segmented_batch(cli_fd, segmented, wb) == 64 && !wb,
          "UDP segmentation respects the 64-datagram batch cap");
    check_received(std::span(segmented).first(64));
    check(sys::udp_send_segmented_batch(cli_fd, std::span(segmented).last(1), wb) == 1 && !wb,
          "UDP one-datagram tail uses the ordinary send path");
    check_received(std::span(segmented).last(1));

    auto partial = std::span(segmented).first(5);
    partial[2].peer.port = 0;
    partial[3].peer.port = 0;
    check(sys::udp_send_segmented_batch(cli_fd, partial, wb) == 2 && !wb,
          "UDP segmentation reports only the original prefix accepted before a rejected destination");
    check_received(partial.first(2));
    enqueue(partial);
    check(sender.send(cli_fd) == 3 && !sender.pending(), "UDP isolates destinations rejected by the kernel");
    const std::array accepted{partial[0], partial[1], partial[4]};
    check_received(accepted);
#endif

    // 3. Tracked EventPoller add_or_modify / queue_modify / queue_remove + wake()
    {
        sys::EventPoller poller;
        poller.add_or_modify(srv_fd, static_cast<std::uint64_t>(srv_fd), true, false);
        poller.add_or_modify(srv_fd, static_cast<std::uint64_t>(srv_fd), true, false); // no-op tracked hit
        poller.queue_modify(srv_fd, static_cast<std::uint64_t>(srv_fd), true, true);
        poller.queue_remove(srv_fd);
        poller.wake();
        std::array<sys::EventPoller::Event, 4> evs{};
        (void)poller.wait(evs, 5);
    }
    // 4. Phase 12: Request O(1) Upgrade / Sec-Fetch-Site slots + disjoint QUIC AES-GCM tamper preservation
    {
        http::Request req2;
        req2.add_header_sv("Upgrade", "websocket");
        req2.add_header_sv("Sec-Fetch-Site", "same-origin");
        req2.mark_headers_indexed();
        check(req2.header("upgrade") == "websocket" && req2.header("sec-fetch-site") == "same-origin",
              "Indexed Request::header covers Upgrade and Sec-Fetch-Site in O(1)");

        std::array<std::uint8_t, 8> dcid{1, 2, 3, 4, 5, 6, 7, 8};
        auto init_keys = quic::derive_initial_keys(dcid);
        std::array<std::uint8_t, 256> pt{};
        for (std::size_t i = 0; i < pt.size(); ++i) pt[i] = static_cast<std::uint8_t>(i * 7 + 3);
        std::vector<std::uint8_t> pkt(12 + pt.size() + quic::AeadTagSize, 0);
        pkt[0] = 0x41; // Short header, 2-byte PN
        std::memcpy(pkt.data() + 1, dcid.data(), 8);
        pkt[9] = 0x00; pkt[10] = 0x2A; // PN=42 (offset 9, len 2 -> header_len 11)
        const std::size_t hdr_len = 11;
        pkt.resize(hdr_len + pt.size() + quic::AeadTagSize);
        check(quic::protect_packet_from(init_keys.client, pkt, hdr_len, 9, 2, 42, pt),
              "protect_packet_from seals disjoint plaintext");
        auto tampered = pkt;
        tampered.back() ^= 0x01;
        quic::UnprotectedHeaderInfo bad_info{};
        check(quic::remove_header_protection(init_keys.client, tampered, 9, 0, bad_info),
              "Header protection removal succeeds before AEAD verify");
        const std::vector<std::uint8_t> ct_before(tampered.begin() + hdr_len, tampered.end() - quic::AeadTagSize);
        std::size_t bad_len = 0;
        check(!quic::decrypt_packet_payload(init_keys.client, tampered, bad_info, bad_len),
              "Tampered QUIC tag fails AEAD verification");
        check(std::equal(ct_before.begin(), ct_before.end(), tampered.begin() + hdr_len),
              "Disjoint decrypt_packet_payload leaves ciphertext untouched on auth failure");

        std::uint64_t dec_pn = 0;
        std::size_t dec_off = 0, dec_len = 0;
        check(quic::unprotect_packet(init_keys.client, pkt, 9, 0, dec_pn, dec_off, dec_len) &&
              dec_pn == 42 && dec_off == hdr_len && dec_len == pt.size() &&
              std::memcmp(pkt.data() + dec_off, pt.data(), pt.size()) == 0,
              "Disjoint stitched QUIC protect_packet_from + unprotect_packet round-trip matches bit-exact");
    }
    sys::close_fd(cli_fd);
    sys::close_fd(srv_fd);
}

void test_phase43_quic_large_stream_and_scalability() {
    using namespace quic;
    auto id = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    std::int64_t now = 10'000'000'000LL;

    // 1. >8 MiB (9 MiB) single-stream QUIC transfer (previously deadlocked at MaxStreamSendBuffer!)
    //    Verifies incremental record_stream_tx_ack O(1) tx_buf trimming, SentPacketRing wraparound, and ByteQueue O(N).
    {
        const auto cli_cid = ConnectionId::from_span(as_bytes("p43cli01")).value();
        const auto init_dcid = ConnectionId::from_span(as_bytes("p43dcid1")).value();
        const auto srv_cid = ConnectionId::from_span(as_bytes("p43srv01")).value();

        QuicConnectionConfig ccfg{};
        ccfg.role = QuicRole::Client;
        ccfg.alpn = "h3";
        QuicConnection cli(ccfg, cli_cid, init_dcid, now);

        QuicConnectionConfig scfg{};
        scfg.role = QuicRole::Server;
        scfg.tls_identity = id;
        scfg.alpn = "h3";
        QuicConnection srv(scfg, srv_cid, init_dcid, cli_cid, now);

        auto pump_once = [&](std::int64_t step_ns = 1'000'000LL) -> std::size_t {
            std::vector<std::vector<std::uint8_t>> c2s, s2c;
            cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 64);
            now += step_ns;
            for (const auto& dg : c2s) require(srv.on_datagram(dg, now), "Phase 43 9MiB server RX");
            srv.poll_transmit(now, [&](auto dg) { s2c.emplace_back(dg.begin(), dg.end()); return true; }, 64);
            now += step_ns;
            for (const auto& dg : s2c) require(cli.on_datagram(dg, now), "Phase 43 9MiB client RX");
            cli.on_timeout(now);
            srv.on_timeout(now);
            return c2s.size() + s2c.size();
        };

        for (int r = 0; r < 10 && !(cli.is_established() && srv.is_established()); ++r) (void)pump_once(5'000'000LL);
        require(cli.is_established() && srv.is_established(), "Phase 43 9MiB QUIC handshake established");

        constexpr std::size_t kTotalBytes = 9u * 1024u * 1024u; // 9 MiB > 8 MiB MaxStreamSendBuffer!
        constexpr std::size_t kChunkBytes = 64u * 1024u;
        std::vector<std::uint8_t> chunk(kChunkBytes);
        const auto sid = cli.open_local_bidi_stream().value();

        crypto::Sha256 tx_sha, rx_sha;
        std::size_t sent_bytes = 0;
        std::size_t recv_bytes = 0;
        bool recv_fin = false;
        std::vector<std::uint8_t> rx_buf;

        for (int iter = 0; iter < 4000 && !recv_fin; ++iter) {
            while (sent_bytes < kTotalBytes) {
                const std::size_t rem = kTotalBytes - sent_bytes;
                const std::size_t want = std::min(rem, kChunkBytes);
                for (std::size_t i = 0; i < want; ++i) {
                    chunk[i] = static_cast<std::uint8_t>(((sent_bytes + i) * 131u + 17u) & 0xFFu);
                }
                const bool is_fin = (sent_bytes + want == kTotalBytes);
                const std::size_t wrote = cli.write_stream(sid, std::span(chunk).first(want), is_fin);
                if (wrote == 0) break;
                tx_sha.update(std::span(chunk).first(wrote));
                sent_bytes += wrote;
                if (wrote < want) break;
            }
            (void)pump_once(500'000LL);
            (void)srv.take_stream_events();
            for (;;) {
                rx_buf.clear();
                bool f = false;
                const std::size_t got = srv.read_stream(sid, rx_buf, 256 * 1024, f);
                if (got > 0) {
                    rx_sha.update(rx_buf);
                    recv_bytes += got;
                }
                if (f) { recv_fin = true; break; }
                if (got == 0) break;
            }
        }
        const auto tx_dig = tx_sha.finalize();
        const auto rx_dig = rx_sha.finalize();
        require(sent_bytes == kTotalBytes && recv_bytes == kTotalBytes && recv_fin &&
                crypto::fixed_time_equals(tx_dig, rx_dig),
                "QUIC 9 MiB single-stream (>8 MiB MaxStreamSendBuffer) completes deadlock-free and SHA-256 bit-exact");
    }

    // 2. 10% packet loss + out-of-order ACK recovery (exercises tx_acked_gaps merge + SentPacketRing loss)
    //    plus 256 idle + 2 active streams O(1) active-only tx_ready_slots_ scheduling!
    {
        const auto cli_cid = ConnectionId::from_span(as_bytes("p43cli02")).value();
        const auto init_dcid = ConnectionId::from_span(as_bytes("p43dcid2")).value();
        const auto srv_cid = ConnectionId::from_span(as_bytes("p43srv02")).value();

        QuicConnectionConfig ccfg{};
        ccfg.role = QuicRole::Client;
        ccfg.alpn = "h3";
        ccfg.max_concurrent_bidi_streams = 512;
        QuicConnection cli(ccfg, cli_cid, init_dcid, now);

        QuicConnectionConfig scfg{};
        scfg.role = QuicRole::Server;
        scfg.tls_identity = id;
        scfg.alpn = "h3";
        scfg.max_concurrent_bidi_streams = 512;
        QuicConnection srv(scfg, srv_cid, init_dcid, cli_cid, now);

        for (int r = 0; r < 10 && !(cli.is_established() && srv.is_established()); ++r) {
            std::vector<std::vector<std::uint8_t>> c2s, s2c;
            cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 32);
            now += 5'000'000LL;
            for (const auto& dg : c2s) require(srv.on_datagram(dg, now), "Phase 43 loss/scale handshake srv RX");
            srv.poll_transmit(now, [&](auto dg) { s2c.emplace_back(dg.begin(), dg.end()); return true; }, 32);
            now += 5'000'000LL;
            for (const auto& dg : s2c) require(cli.on_datagram(dg, now), "Phase 43 loss/scale handshake cli RX");
        }
        require(cli.is_established() && srv.is_established(), "Phase 43 loss/scale handshake established");

        // Exercise the promoted stream index with 250 idle streams and two active streams.
        for (int i = 0; i < 250; ++i) {
            require(cli.open_local_bidi_stream().has_value(), "Open idle stream in 256-stream pool");
        }
        const auto active_a = cli.open_local_bidi_stream().value();
        const auto active_b = cli.open_local_bidi_stream().value();

        std::vector<std::uint8_t> pay_a(512 * 1024), pay_b(512 * 1024);
        for (std::size_t i = 0; i < pay_a.size(); ++i) {
            pay_a[i] = static_cast<std::uint8_t>((i * 41 + 3) & 0xFFu);
            pay_b[i] = static_cast<std::uint8_t>((i * 73 + 9) & 0xFFu);
        }
        require(cli.write_stream(active_a, pay_a, true) == pay_a.size(), "Queue 512 KiB on active stream A");
        require(cli.write_stream(active_b, pay_b, true) == pay_b.size(), "Queue 512 KiB on active stream B");

        std::vector<std::uint8_t> rx_a, rx_b;
        bool fin_a = false, fin_b = false;
        std::size_t pkt_seq = 0;
        for (int iter = 0; iter < 1500 && !(fin_a && fin_b); ++iter) {
            std::vector<std::vector<std::uint8_t>> c2s, s2c;
            cli.poll_transmit(now, [&](auto dg) { c2s.emplace_back(dg.begin(), dg.end()); return true; }, 32);
            now += 4'000'000LL;
            // Drop every 10th client datagram and reverse pairs to force out-of-order ACKs & tx_acked_gaps!
            if (c2s.size() >= 2) std::swap(c2s[0], c2s[1]);
            for (const auto& dg : c2s) {
                ++pkt_seq;
                if (pkt_seq <= 600 && (pkt_seq % 10 == 0)) continue; // 10% deterministic loss
                require(srv.on_datagram(dg, now), "Phase 43 lossy server RX");
            }
            srv.poll_transmit(now, [&](auto dg) { s2c.emplace_back(dg.begin(), dg.end()); return true; }, 32);
            now += 4'000'000LL;
            for (const auto& dg : s2c) require(cli.on_datagram(dg, now), "Phase 43 lossy client RX");
            cli.on_timeout(now);
            srv.on_timeout(now);
            (void)srv.take_stream_events();
            while (!fin_a) {
                bool f = false;
                const std::size_t got = srv.read_stream(active_a, rx_a, 128 * 1024, f);
                if (f) fin_a = true;
                if (got == 0) break;
            }
            while (!fin_b) {
                bool f = false;
                const std::size_t got = srv.read_stream(active_b, rx_b, 128 * 1024, f);
                if (f) fin_b = true;
                if (got == 0) break;
            }
        }
        require(fin_a && fin_b && rx_a == pay_a && rx_b == pay_b,
                "QUIC 256-idle + 2-active streams recover 10% loss + out-of-order ACKs bit-exact");
    }

    std::cout << "  [PASS] Phase 43 QUIC 9 MiB Single-Stream Deadlock Fix, SentPacketRing O(1) ACK/Loss & 256-Stream O(1) Scheduling\n";
}

void test_phase47_huffman_hpack_qpack_and_tls_cert() {
    using namespace http3;
    // 1. RFC 7541 Appendix C.4.1 exact Huffman wire vector: "www.example.com"
    {
        constexpr std::string_view kSample = "www.example.com";
        const auto expected = from_hex("f1e3c2e5f23a6ba0ab90f4ff").value();
        require(http2::hpack::huffman_encoded_len(kSample) == expected.size(),
                "RFC 7541 Huffman encoded length for www.example.com is 12 bytes");
        std::vector<std::uint8_t> encoded(expected.size());
        http2::hpack::huffman_encode_into(kSample, encoded.data());
        require(encoded == expected, "RFC 7541 Huffman encoding matches Appendix C.4.1 byte-for-byte");

        // All 256 byte values round-trip cleanly through Huffman encode -> HPACK decode
        std::string all_bytes(256, '\0');
        for (std::size_t i = 0; i < 256; ++i) all_bytes[i] = static_cast<char>(i);
        const std::size_t all_len = http2::hpack::huffman_encoded_len(all_bytes);
        std::vector<std::uint8_t> all_enc(all_len);
        http2::hpack::huffman_encode_into(all_bytes, all_enc.data());
        std::string decoded_all;
        require(http2::hpack::huffman_decode(all_enc, decoded_all, 1024) == http2::hpack::DecodeStatus::Ok &&
                decoded_all == all_bytes,
                "All 256 byte values round-trip bit-exact through RFC 7541 Huffman codec");
    }

    // 2. HPACK ResponseEncoder Huffman compression & BREACH/CRIME never-index non-compression invariant
    std::size_t h2_wire_bytes = 0;
    std::size_t h3_wire_bytes = 0;
    {
        std::vector<std::uint8_t> h2_block;
        http2::hpack::ResponseEncoder enc(h2_block);
        require(enc.begin(200) &&
                enc.append_content_type("application/octet-stream") &&
                enc.append("x-custom-huffman-header", "public, max-age=31536000, immutable") &&
                enc.append("set-cookie", "__Host-FsusSession=secret-token-value-123456; HttpOnly; Secure") &&
                enc.append_static_security_headers(),
                "HPACK ResponseEncoder encodes standard, custom, sensitive, and static security headers");
        h2_wire_bytes = h2_block.size();

        // Exact raw (uncompressed literal) bytes for these headers in HPACK (none of the 5 security headers are in RFC 7541 static table):
        const std::size_t raw_h2_bytes =
            std::string_view("application/octet-stream").size() +
            std::string_view("x-custom-huffman-header").size() +
            std::string_view("public, max-age=31536000, immutable").size() +
            std::string_view("__Host-FsusSession=secret-token-value-123456; HttpOnly; Secure").size() +
            std::string_view("x-content-type-options").size() + std::string_view("nosniff").size() +
            std::string_view("x-frame-options").size() + std::string_view("DENY").size() +
            std::string_view("referrer-policy").size() + std::string_view("same-origin").size() +
            std::string_view("permissions-policy").size() + std::string_view("camera=(), microphone=(), geolocation=()").size() +
            std::string_view("content-security-policy").size() + http::kStaticCspHeader.size();
        require(h2_block.size() + 65u < raw_h2_bytes,
                "HPACK Huffman compresses static security + custom headers significantly");

        // Verify sensitive Set-Cookie header value appears verbatim (NOT Huffman-compressed, H=0) for BREACH/CRIME safety!
        const std::string_view secret = "__Host-FsusSession=secret-token-value-123456; HttpOnly; Secure";
        const std::string_view wire_view(reinterpret_cast<const char*>(h2_block.data()), h2_block.size());
        require(wire_view.find(secret) != std::string_view::npos,
                "HPACK never_index Set-Cookie secret value MUST remain uncompressed (H=0) for BREACH/CRIME defense");

        http2::hpack::Decoder dec;
        std::vector<http2::hpack::Header> fields;
        require(dec.decode(h2_block, fields) == http2::hpack::DecodeStatus::Ok,
                "HPACK Huffman-encoded response block decodes cleanly");
        auto find_h2 = [&](std::string_view n) -> const http2::hpack::Header* {
            for (const auto& h : fields) if (h.name == n) return &h;
            return nullptr;
        };
        require(find_h2(":status") && find_h2(":status")->value == "200" &&
                find_h2("content-type") && find_h2("content-type")->value == "application/octet-stream" &&
                find_h2("x-custom-huffman-header") &&
                find_h2("x-custom-huffman-header")->value == "public, max-age=31536000, immutable" &&
                find_h2("set-cookie") && find_h2("set-cookie")->never_index && find_h2("set-cookie")->value == secret &&
                find_h2("content-security-policy") && find_h2("content-security-policy")->value == http::kStaticCspHeader,
                "HPACK Huffman-encoded response round-trips with exact field values and never_index flag");
    }

    // 3. QPACK ResponseEncoder Huffman compression & BREACH/CRIME never-index non-compression invariant
    {
        std::vector<std::uint8_t> h3_block;
        qpack::ResponseEncoder enc(h3_block);
        require(enc.begin(200) &&
                enc.append_content_type("application/octet-stream") &&
                enc.append("x-custom-huffman-header", "public, max-age=31536000, immutable") &&
                enc.append("set-cookie", "__Host-FsusSession=secret-token-value-123456; HttpOnly; Secure") &&
                enc.append_static_security_headers(),
                "QPACK ResponseEncoder encodes standard, custom, sensitive, and static security headers");
        h3_wire_bytes = h3_block.size();

        // QPACK static table already indexes x-content-type-options:nosniff, x-frame-options, content-security-policy name;
        // Huffman still saves >80 bytes on the remaining literal values + names!
        const std::size_t raw_h3_literals =
            std::string_view("application/octet-stream").size() +
            std::string_view("x-custom-huffman-header").size() +
            std::string_view("public, max-age=31536000, immutable").size() +
            std::string_view("__Host-FsusSession=secret-token-value-123456; HttpOnly; Secure").size() +
            std::string_view("DENY").size() +
            std::string_view("referrer-policy").size() + std::string_view("same-origin").size() +
            std::string_view("permissions-policy").size() + std::string_view("camera=(), microphone=(), geolocation=()").size() +
            http::kStaticCspHeader.size();
        require(h3_block.size() + 55u < raw_h3_literals,
                "QPACK Huffman compresses static security + custom headers beyond static table");

        const std::string_view secret = "__Host-FsusSession=secret-token-value-123456; HttpOnly; Secure";
        const std::string_view wire_view(reinterpret_cast<const char*>(h3_block.data()), h3_block.size());
        require(wire_view.find(secret) != std::string_view::npos,
                "QPACK never_index Set-Cookie secret value MUST remain uncompressed (H=0) for BREACH/CRIME defense");

        std::vector<qpack::Header> fields;
        require(qpack::decode_field_section(h3_block, fields) == qpack::DecodeStatus::Ok,
                "QPACK Huffman-encoded response block decodes cleanly");
        auto find_h3 = [&](std::string_view n) -> const qpack::Header* {
            for (const auto& h : fields) if (h.name == n) return &h;
            return nullptr;
        };
        require(find_h3(":status") && find_h3(":status")->value == "200" &&
                find_h3("content-type") && find_h3("content-type")->value == "application/octet-stream" &&
                find_h3("x-custom-huffman-header") &&
                find_h3("x-custom-huffman-header")->value == "public, max-age=31536000, immutable" &&
                find_h3("set-cookie") && find_h3("set-cookie")->never_index && find_h3("set-cookie")->value == secret &&
                find_h3("content-security-policy") && find_h3("content-security-policy")->value == http::kStaticCspHeader,
                "QPACK Huffman-encoded response round-trips with exact field values and never_index flag");
    }

    // 4. Pre-serialized RFC 8446 Certificate handshake message parity (P-256 & ML-DSA-65)
    {
        auto p256_id = crypto::generate_self_signed_p256_identity("localhost");
        auto pq_id = tls::generate_self_signed_mldsa65_identity("localhost");
        for (const auto* id : {&p256_id, &pq_id}) {
            require(!id->tls13_cert_handshake_msg.empty(), "TlsIdentity pre-serializes RFC 8446 Certificate message");
            const auto rebuilt = crypto::encode_tls13_certificate_message(id->cert_chain_der);
            require(id->tls13_cert_handshake_msg == rebuilt && id->tls13_cert_handshake_msg[0] == 11u,
                    "Pre-serialized Certificate message matches RFC 8446 Certificate wire layout byte-for-byte");
        }
    }

    std::cout << "  [PASS] Phase 47 RFC 7541 Huffman HPACK(" << h2_wire_bytes << "B)/QPACK(" << h3_wire_bytes
              << "B) (BREACH-Safe) & Pre-Serialized TLS 1.3 Certificate\n";
}

void test_phase51_quic_psk_resumption_qpack_and_direct_tx() {
    using namespace fsus::quic;
    using namespace fsus::http3;
    using fsus::test::check;
    using fsus::test::require;

    // 1. Pre-expanded ML-DSA-65 TlsIdentity + zero-alloc sign_tls_cert_verify_into + verify
    auto pq_id = std::make_shared<crypto::TlsIdentity>(tls::generate_self_signed_mldsa65_identity("resume.h3.test"));
    require(pq_id->preexpanded_mldsa65 != nullptr, "ML-DSA-65 TlsIdentity pre-expands signing context at load/keygen");
    {
        std::array<std::uint8_t, 128> cv_in{};
        for (std::size_t i = 0; i < cv_in.size(); ++i) cv_in[i] = static_cast<std::uint8_t>(i * 7 + 3);
        std::array<std::uint8_t, 4096> sig_buf{};
        std::uint16_t sig_scheme = 0;
        const std::size_t sig_len = tls::sign_tls_cert_verify_into(*pq_id, cv_in, sig_buf, sig_scheme);
        require(sig_len == pqc::kMlDsa65SigBytes && sig_scheme == 0x0905u,
                "sign_tls_cert_verify_into writes ML-DSA-65 signature directly into stack buffer");
        auto parsed_leaf = tls::parse_x509_der(pq_id->cert_chain_der[0]);
        require(parsed_leaf.has_value() &&
                tls::verify_tls_certificate_verify(*parsed_leaf, sig_scheme, cv_in, std::span(sig_buf).first(sig_len)),
                "Pre-expanded ML-DSA-65 stack signature verifies cleanly against X.509 leaf");
    }

    // 2. QUIC Stateless psk_dhe_ke Session Resumption (Full -> NST -> Resumed + Tampered Fallback + Zero 0-RTT)
    auto run_quic_hs = [&](std::optional<tls::Tls13SessionTicket> ticket,
                           std::size_t& out_srv_tx_bytes,
                           bool& out_srv_resumed,
                           bool& out_cli_resumed,
                           std::optional<tls::Tls13SessionTicket>& out_ticket) -> bool {
        std::int64_t now = 5'000'000'000LL;
        const auto cli_cid = ConnectionId::from_span(as_bytes("q51cli01")).value();
        const auto init_dcid = ConnectionId::from_span(as_bytes("q51dci01")).value();
        const auto srv_cid = ConnectionId::from_span(as_bytes("q51srv01")).value();

        QuicConnectionConfig ccfg{};
        ccfg.role = QuicRole::Client;
        ccfg.alpn = "h3";
        ccfg.client_sni = "resume.h3.test";
        ccfg.resumption_ticket = std::move(ticket);
        QuicConnection cli(ccfg, cli_cid, init_dcid, now);

        QuicConnectionConfig scfg{};
        scfg.role = QuicRole::Server;
        scfg.tls_identity = pq_id;
        scfg.alpn = "h3";
        QuicConnection srv(scfg, srv_cid, init_dcid, cli_cid, now);

        out_srv_tx_bytes = 0;
        std::array<std::uint8_t, MaxUdpDatagramBytes> direct_buf{};
        for (int round = 0; round < 16; ++round) {
            std::size_t moved = 0;
            // Client -> Server using poll_transmit_direct (tests zero-memcpy direct slot emission!)
            (void)cli.poll_transmit_direct(
                now,
                [&]() noexcept { return std::span<std::uint8_t>(direct_buf); },
                [&](std::size_t n) noexcept -> bool {
                    if (n > 0) {
                        ++moved;
                        (void)srv.on_datagram_inplace(std::span<std::uint8_t>(direct_buf.data(), n), now);
                    }
                    return true;
                },
                32);
            // Server -> Client using poll_transmit_direct
            (void)srv.poll_transmit_direct(
                now,
                [&]() noexcept { return std::span<std::uint8_t>(direct_buf); },
                [&](std::size_t n) noexcept -> bool {
                    if (n > 0) {
                        ++moved;
                        out_srv_tx_bytes += n;
                        (void)cli.on_datagram_inplace(std::span<std::uint8_t>(direct_buf.data(), n), now);
                    }
                    return true;
                },
                32);
            if (cli.is_established() && srv.is_established() && moved == 0) break;
            now += 5'000'000LL;
        }
        if (!cli.is_established() || !srv.is_established()) return false;
        out_srv_resumed = srv.resumed_psk();
        out_cli_resumed = cli.resumed_psk();
        out_ticket = cli.take_received_ticket();
        return true;
    };

    std::size_t full_tx = 0, resumed_tx = 0, bad_tx = 0;
    bool sr1 = false, cr1 = false, sr2 = false, cr2 = false, sr3 = false, cr3 = false;
    std::optional<tls::Tls13SessionTicket> tkt1, tkt2, tkt3;
    require(run_quic_hs(std::nullopt, full_tx, sr1, cr1, tkt1), "Full QUIC PQ-TLS 1.3 handshake succeeds");
    require(!sr1 && !cr1 && tkt1.has_value() && !tkt1->ticket.empty() && tkt1->alpn == "h3",
            "Full QUIC handshake mints stateless NewSessionTicket bound to ALPN h3");

    require(run_quic_hs(*tkt1, resumed_tx, sr2, cr2, tkt2), "Resumed QUIC psk_dhe_ke handshake succeeds");
    require(sr2 && cr2 && resumed_tx + 4000 < full_tx && tkt2.has_value(),
            "Resumed QUIC handshake skips ML-DSA-65 Certificate+CertificateVerify (>4 KiB smaller) and rotates ticket");

    auto bad_tkt = *tkt2;
    bad_tkt.ticket[bad_tkt.ticket.size() / 2] ^= 0xFFu;
    require(run_quic_hs(bad_tkt, bad_tx, sr3, cr3, tkt3) && !sr3 && !cr3,
            "Tampered QUIC resumption ticket gracefully falls back to full authenticated handshake");

    // 3. QPACK fixed "text/javascript; charset=utf-8" content-type + 98B inline SHA-384 ETag round-trip over H3
    {
        std::vector<std::uint8_t> block;
        qpack::ResponseEncoder enc(block);
        const std::string sha384_etag = "\"" + std::string(96, 'f') + "\"";
        require(enc.begin(200) &&
                enc.append_content_type("text/javascript; charset=utf-8") &&
                enc.append_fast_header(7, "etag", sha384_etag),
                "QPACK encodes text/javascript; charset=utf-8 and 98B ETag via static index 7");
        std::vector<qpack::Header> decoded;
        require(qpack::decode_field_section(block, decoded) == qpack::DecodeStatus::Ok,
                "QPACK block decodes cleanly");
        bool saw_js = false, saw_etag = false;
        for (const auto& h : decoded) {
            if (h.name == "content-type" && h.value == "text/javascript; charset=utf-8") saw_js = true;
            if (h.name == "etag" && h.value == sha384_etag) saw_etag = true;
        }
        require(saw_js && saw_etag, "QPACK preserves exact text/javascript; charset=utf-8 and 98B ETag");
    }

    // 4. Queue-aware EventPoller wakeup + DirWatcher synchronous rename detection
    {
        sys::EventPoller ep(sys::EventPoller::WakeMode::RecheckQueues);
        // Wake while NOT in wait_ns: elided cleanly with zero block
        ep.wake();
        ep.enter_wait_check();
        ep.cancel_wait();
        // Wake from another thread while inside wait_ns: wakes immediately!
        std::jthread waker([&ep]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
            ep.wake();
        });
        std::array<sys::EventPoller::Event, 4> evs{};
        const auto t0 = monotonic_ns();
        ep.enter_wait_check();
        (void)ep.wait_ns(evs, 2'000'000'000LL);
        const auto dt_ms = (monotonic_ns() - t0) / 1'000'000LL;
        require(dt_ms < 1000, "Queue publication wakes a sleeping reactor promptly");
    }
    {
        const auto wdir = std::filesystem::temp_directory_path() / std::format("fsus-dw-{}", monotonic_ns());
        std::filesystem::create_directories(wdir);
        struct WCleanup {
            std::filesystem::path p;
            ~WCleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
        } wc{wdir};
        sys::DirWatcher dw;
        require(dw.valid() && dw.watch_dir(wdir.string()), "DirWatcher watches temp directory");
        (void)dw.poll_dirty();
        require(!dw.has_pending_nonblocking(), "DirWatcher starts clean");
        {
            std::ofstream ofs(wdir / "a.tmp", std::ios::binary);
            ofs << "hello";
        }
        std::filesystem::rename(wdir / "a.tmp", wdir / "a.js");
        require(dw.has_pending_nonblocking() && dw.poll_dirty(),
                "DirWatcher detects atomic rename immediately and non-destructively via has_pending_nonblocking()");
        require(!dw.has_pending_nonblocking(), "DirWatcher returns clean after poll_dirty()");
    }

    std::cout << "  [PASS] Phase 51 QUIC Stateless PSK Resumption (full=" << full_tx
              << "B vs resumed=" << resumed_tx << "B), Pre-Expanded ML-DSA-65, QPACK & DirWatcher\n";
}

const fsus::test::Registrar reg_quic_crypto{"quic", "tls_crypto_udp_primitives", fsus::test::Tier::Fast, test_quic_tls_crypto_and_udp_primitives};
const fsus::test::Registrar reg_quic_wire{"quic", "wire_and_packet_crypto", fsus::test::Tier::Fast, test_quic_wire_and_packet_crypto};
const fsus::test::Registrar reg_quic_tls{"quic", "tls13_handshake", fsus::test::Tier::Fast, test_quic_tls13_handshake};
const fsus::test::Registrar reg_quic_key_soak{"quic", "key_update_soak", fsus::test::Tier::Soak, test_quic_key_update_soak};
const fsus::test::Registrar reg_quic_slots{"quic", "stream_slots", fsus::test::Tier::Fast, test_stream_slots};
const fsus::test::Registrar reg_quic_writes{"quic", "stream_writes", fsus::test::Tier::Fast, test_stream_writes};
const fsus::test::Registrar reg_quic_conn{"quic", "connection_and_recovery", fsus::test::Tier::Fast, test_quic_connection_and_recovery};
const fsus::test::Registrar reg_quic_p43{"quic", "phase43_large_stream_and_scalability", fsus::test::Tier::Fast, test_phase43_quic_large_stream_and_scalability};
const fsus::test::Registrar reg_h3_critical{"http3", "critical_streams", fsus::test::Tier::Fast, test_http3_critical_streams};
const fsus::test::Registrar reg_h3_room{"http3", "response_room", fsus::test::Tier::Fast, test_http3_response_room};
const fsus::test::Registrar reg_h3_download{"http3", "recovered_response", fsus::test::Tier::Fast, test_http3_recovered_response};
const fsus::test::Registrar reg_h3_upload{"http3", "fragmented_upload", fsus::test::Tier::Fast, test_http3_fragmented_upload};
const fsus::test::Registrar reg_h3_qpack{"http3", "qpack_and_connection", fsus::test::Tier::Fast, test_http3_qpack_and_connection};
const fsus::test::Registrar reg_udp_recv{"http3", "udp_receive_batch", fsus::test::Tier::Fast, test_udp_receive_batch};
const fsus::test::Registrar reg_udp_send{"http3", "udp_send_batch", fsus::test::Tier::Fast, test_udp_send_batch};
const fsus::test::Registrar reg_p6_io{"http3", "phase6_platform_io_and_headers", fsus::test::Tier::Fast, test_phase6_platform_io_and_request_headers};
const fsus::test::Registrar reg_p47_net{"http3", "phase47_huffman_hpack_qpack_and_tls_cert", fsus::test::Tier::Fast, test_phase47_huffman_hpack_qpack_and_tls_cert};
const fsus::test::Registrar reg_p51_quic{"http3", "phase51_quic_psk_resumption_qpack_and_direct_tx", fsus::test::Tier::Fast, test_phase51_quic_psk_resumption_qpack_and_direct_tx};

} // namespace
