# Native PQ-TLS 1.3 and HTTP/3 (QUIC v1 + TLS 1.3 + QPACK) Architecture

> **Role**: Architecture specification
> **Audience**: Maintainers, security engineers, and site operators
> **Authority**: Implemented in `src/core/pqc.cpp{,m}`, `src/core/tls13.cpp{,m}`, `src/core/crypto.cpp{,m}`, `src/http_public/quic_*.cpp{,m}`, `src/http_public/http3_*.cpp{,m}`, `src/http_public/http_engine.cpp`, and `src/server_main/server_main.cpp`.

`fsusblog-server` ships a complete, **zero-dependency**, RFC-compliant native **PQ-TLS 1.3** (`fsus.tls`, serving TCP HTTPS `h2`/`http/1.1`/`WSS` and PostgreSQL `SSLRequest`) and **HTTP/3 / QUIC v1 / PQ-TLS 1.3 / QPACK** engine written in C++23 Named Modules (`fsus.pqc`, `fsus.tls`, `fsus.crypto`, `fsus.quic.wire`, `fsus.quic.crypto`, `fsus.quic.tls`, `fsus.quic.connection`, `fsus.http3.qpack`, `fsus.http3.connection`). It requires no OpenSSL, BoringSSL, ngtcp2, nghttp3, or quiche libraries.

## 1. Protocol & Cryptographic Coverage

### 1.1 Cryptography (`fsus.pqc`, `fsus.tls`, `fsus.crypto`, `fsus.quic.crypto`)

- **Authenticated Encryption** uses **AES-256-GCM** (preferred, `TLS_AES_256_GCM_SHA384`) or **AES-128-GCM**, plus single-block **AES-ECB** for QUIC header protection.
  - ARM64 Crypto Extensions use stitched CTR and PMULL. The stitched x86_64 backend requires AES-NI, PCLMULQDQ and SSSE3. When CPUID reports AVX2, VAES and VPCLMULQDQ, it can also use the 8-block engine. AVX-512F/BW/DQ enable the 16-block engine on spans of at least 512 bytes. It handles irregular authenticated tails with masked loads and stores. The existing tag check and failed-open buffer policy apply across all widths.
  - The fallback processes four AES blocks per batch and uses AES-NI or PCLMULQDQ independently where available. Software AES uses a bit-sliced S-box for key expansion and encryption. Software GHASH uses fixed-width integer products and a two-step polynomial reduction. Neither algorithm indexes memory by key or state bytes. A short payload and the tag mask share one counter batch. Decryption still verifies the complete ciphertext before applying the fallback keystream. Instruction timing depends on the target and compiler. Deployments requiring constant-time primitives should validate the selected binary and hardware.
- **Hashes & Key Derivation**: Hardware-accelerated **SHA-384** (primary TLS 1.3 transcript/HKDF hash), **SHA-256**, **HMAC-SHA384/256**, and RFC 8446 / RFC 9001 **HKDF-Extract / Expand / Expand-Label**. The AVX2/BMI2 SHA-384 and SHA-512 compressor interleaves the round computations with a 16-word schedule.
- **Post-Quantum & Hybrid Key Exchange & Signatures**:
  - **Hybrid `X25519MLKEM768` (`0x11EC`)** (NIST FIPS 203 ML-KEM-768 + constant-time radix-$2^{51}$ X25519) and **pure `ML-KEM-768` (`0x0201`)** (for strict PQ-only deployments with `FSUSBLOG_TLS_PQ_ONLY=1`), plus classical fallback (`X25519`, `secp256r1`) when PQ-only is not enforced.
  - **RFC 9881 ML-DSA-65 (`0x0905`)** (FIPS 204), **ECDSA P-256** (deterministic RFC 6979), and **Ed25519** (RFC 8032) for TLS 1.3 `CertificateVerify` and X.509 v3 verification.
  - PEM/DER X.509 certificate chain and private key loaders (`crypto::load_tls_identity_pem`), RFC 5280 self-signed ML-DSA-65 & P-256 X.509 v3 certificate generators, and RFC 5929 `tls-server-end-point` channel binding digests.

### 1.2 Native TCP PQ-TLS 1.3 (`fsus.tls`) & QUIC v1 Transport (`fsus.quic.*`)

- **Native TCP PQ-TLS 1.3 Record Engine (`fsus.tls`)**:
  - Full client and server TLS 1.3 state machine over TCP records (`0x17` encrypted records, `0x16` handshake, `0x15` alert, `0x14` middlebox CCS compat) shared by `fsusblog-server` TCP HTTPS (`ALPN h2` / `http/1.1`, `WSS`) and `fsus.pg` PostgreSQL `SSLRequest` (`sslmode=verify-full`, hostname/SAN check, CA chain validation, RFC 5929 channel binding for `SCRAM-SHA-256-PLUS`).
  - Client, HTTP/1.1 and HTTP/2 reads share a record parser. It copies only a split record, authenticates complete records from the input buffer and enforces the 16,385-byte TLSInnerPlaintext limit including padding. Key transitions must end on a record boundary. Once protection is active, only an authenticated alert can signal a clean shutdown.
  - TCP endpoints send an authenticated KeyUpdate before exceeding 2^23 application records on a traffic key. A bounded burst reserves the entire update before writing anything. The receive side enforces the RFC 8446 §5.5 AES-GCM budget of 2^24.5 records per traffic key.
  - Automatic first-byte protocol sniffing on the TCP listener seamlessly handles plaintext (`h1`/`h2c` on loopback) or native TLS 1.3 (`ClientHello` byte `0x16`) when TLS certs are configured.
- **Packet & Wire Codec (RFC 9000 / RFC 9001)**:
  - Each AES-GCM packet key has a hard limit of 2^23 seals. At 2^22 the confirmed connection attempts a 1-RTT key update, retaining packet numbers and header protection. Subsequent local rotations wait for an ACK in the new phase and three PTOs. If rotation is unavailable the final invocation is reserved for connection closure.
  - QUIC precomputes the next receive key. Only an authenticated newer packet can advance the phase. The previous receive key is limited to reordered packet numbers and erased after three PTOs at the latest. The failed authentication budget is 2^52 for the connection across all keys, including changed-path authentication.
  - Long Header (`Initial`, `Handshake`, `Version Negotiation`) and 1-RTT Short Header packet protection, packet number reconstruction, coalesced datagrams, and 1-RTT Key Phase rotation.
  - Local Connection ID length `kLocalCidLen = 8` bytes; `max_datagram_size = 1200` bytes.
  - The UDP reactor reserves one additional random server CID in its routing table after handshake confirmation, before advertising sequence 1 in NEW_CONNECTION_ID. A retransmission uses the same CID and stateless reset token. Both IDs refer to one connection and its stream, rate and recovery state. Retired IDs cannot carry 1-RTT traffic. The reactor removes the aliases on teardown.
  - Each new stream starts with the receive credit advertised in the handshake, even after the bandwidth-delay product increases. Only an explicit `MAX_STREAM_DATA` frame grants a larger limit.
  - Out-of-order STREAM fragments go directly into a single receive buffer at their stream offsets. Only the contiguous prefix is visible to a reader. The advertised stream and connection windows bound the outstanding extent, including gaps. Each stream tracks at most 4,096 disjoint intervals beyond the prefix. Exhausting that metadata budget closes the connection with `INTERNAL_ERROR`.
  - Stopping a reader discards any unread data and pending read notification. In-flight bytes are still validated and charged to flow control but no longer trigger application reads. HTTP/3 immediately releases the decoder state of an ignored unidirectional stream.
  - A reset charges the final stream size against both receive limits, discards buffered data, and releases connection credit for the unread suffix exactly once. This includes any gaps before the final offset.
  - A stream emits one receive FIN notification when bytes through its final offset become contiguous. The read API reports end of stream after the receive buffer drains.
- **Native PQ-TLS 1.3 over QUIC CRYPTO Frames (RFC 8446 / RFC 9001)**:
  - Cipher suites: `TLS_AES_256_GCM_SHA384` (preferred) and `TLS_AES_128_GCM_SHA256`.
  - Groups: `X25519MLKEM768` (`0x11EC`, preferred), pure `ML-KEM-768` (`0x0201`), plus classical `X25519` / `secp256r1` (rejected when `FSUSBLOG_TLS_PQ_ONLY=1`), with full **`HelloRetryRequest` (HRR)** support.
  - Enforces strict `h3` ALPN negotiation and QUIC Transport Parameters extension (`0x0039`).
  - The server accepts 1-RTT application traffic only after verifying Client Finished and retires the Handshake packet number space on confirmation. A close before confirmation uses available encryption levels, with application details restricted to 1-RTT. Draining stops request delivery. Subsequent recovery uses the application space, including retransmission of `HANDSHAKE_DONE`.
- **Loss Recovery, Congestion Control & Pacing (RFC 9002)**:
  - Live `srtt` / `min_rtt` / `rttvar` estimator, packet-threshold and time-threshold loss detection, and PTO probe recovery. Each packet space anchors PTO to its last ack-eliciting send. Unrelated peer traffic and pure ACKs cannot postpone recovery.
  - QUIC streams and HTTP/3 requests use the same slot pool. It scans up to 16 contiguous IDs, then indexes the stream sequence and type with a power-of-two array of bucket heads and slot links. Lookups check the entire ID, including across collisions and slot reuse. Growth preserves addresses of live stream objects. Closing a stream unlinks only its entry and recycles the slot.
  - Each stream caches its event index for the current drain. Every use verifies the full stream ID. Recovery records also carry a slot hint checked against that ID. Only the last outstanding data or reset reference needs to check for stream retirement. Multiplexed packets can reuse the next retired ring slot's overflow storage.
  - Recovery stores in-flight packets in send order with a limit of 16,384 live packets per number space. Pure ACKs retain only the last send time and packet number for mixed RTT samples. A gap in packet numbers costs no additional slots. Retiring a handshake space releases its recovery storage.
  - Loss and PTO recovery repeat outstanding STOP_SENDING and RESET_STREAM frames with the original application error code. Acknowledging a FIN or reset retires the terminal send once the corresponding bytes and outstanding packet references are accounted for.
  - Loss and PTO recovery re-advertise current connection and stream limits. Obsolete stream credits and completed receivers are skipped. Small unidirectional stream budgets replenish before the peer exhausts its initial allowance.
  - NewReno congestion control (initial `cwnd = 14,720` bytes) with token-bucket pacing (`1.25 * cwnd / srtt`).
  - Strict **3x anti-amplification** ceiling prior to client address validation.
  - The UDP reactor pins an incomplete handshake to its initial source endpoint. A new authenticated Handshake packet validates the endpoint after successful transport processing.
  - An established connection keeps its validated address during rebinding. Only a fresh, authenticated, non-probing 1-RTT packet can start a change. The reactor defers at most one datagram per peer and sends a control-only probe subject to the new endpoint's own 3x limit. Probes to the same candidate reuse the original token until its three-second deadline. A matching PATH_RESPONSE from that endpoint must arrive before either request dispatch or a remote IP and rate-limit context change. Ordinary traffic on the validated endpoint requires no probe.
  - Adaptive BDP receive-window auto-tuning: under `ServerPressureLevel::Normal`, doubles stream receive window from `256 KiB` up to `4 MiB` and connection window from `1 MiB` up to `8 MiB` when `>= 50%` of the window arrives within `max(2 * srtt, 10 ms)` (cooldown `max(srtt, 2 ms)`).

### 1.3 QPACK & HTTP/3 Framing (`fsus.http3.*`)

- **Stateless QPACK (RFC 9204)**:
  - Full 99-entry RFC 9204 Appendix A static table, shared compile-time Huffman decoder from `fsus.http2.hpack`, and **zero dynamic table** (`SETTINGS_QPACK_MAX_TABLE_CAPACITY = 0`, `SETTINGS_QPACK_BLOCKED_STREAMS = 0`) for **zero cross-stream head-of-line blocking**.
  - Bounds: `MaxBlockBytes = 32 KiB`, `MaxHeaderListBytes = 32 KiB`, `MaxFields = 96`.
  - Pre-encoded static FsusBlog security header block matching HTTP/1.1 and HTTP/2 parity.
- **HTTP/3 Connection Layer (RFC 9114)**:
  - Control and QPACK streams drain all contiguous data after gap recovery. A split stream type stays in QUIC. Unknown unidirectional types stop reading, and unknown control frames are skipped incrementally. Closing or stopping a critical stream terminates HTTP/3.
  - SETTINGS payloads are limited to 16 KiB. A mask detects duplicate IDs below 64, and a sorted list detects duplicate extension IDs. The zero-capacity encoder stream accepts only Set Dynamic Table Capacity(0) without buffering instructions.
  - Request bodies grow at power-of-two boundaries from an initial window of at most 16 KiB. Declared length limits allocation without preallocating the rest of a large upload.
  - Each HTTP/3 connection budgets 24 MiB for active request body capacity across all streams. An upload exceeding the remaining budget receives H3_EXCESSIVE_LOAD on its stream. An individual request larger than 24 MiB still gets HTTP 413. Moving a body to a worker keeps the charge until response or cancellation. Peer cancellation detaches the worker or file read and releases the request slot. The body budget excludes QUIC receive buffers, allocator overhead and idle pooled storage.
  - After the connection is established, the native HTTP/3 test client queues request headers and optional DATA directly into QUIC retransmission storage, using a contiguous frame sequence for requests with trailers. A response view stays valid until the client is destroyed or `release_response` discards that completed or reset stream. Release cannot discard a partial response. The response parser reads DATA and complete field sections in the QUIC receive window. Incomplete frame prefixes stay in QUIC. A split field section returns flow credit for each fragment and uses up to 32 KiB of payload storage per stream.
  - Concurrent bidirectional stream multiplexing (capped by `FSUSBLOG_H2_MAX_STREAMS`, default `64`), trailing `HEADERS`, early HTTP `413` body-cap rejection (`24 MiB`), burst+paced revocable `sendfile_fd` streaming (`OutboundDataFrameChunk = 64 KiB`, `StreamSendHighWater = 256 KiB`, `MaxStreamSendBuffer = 8 MiB`, `MaxBufferedResponseBytes = 8 MiB`), async `WorkPool` offload with `RESET_STREAM` cancellation, and graceful `GOAWAY`.
  - HTTP/3 request parsing borrows the contiguous QUIC receive prefix through its actual final offset, including data released by gap recovery. Complete QPACK blocks decode in place. A split field section retains at most 32 KiB of payload between datagrams. DATA is copied directly into the owned request body. QUIC advances by the parsed byte count before dispatch, keeping an incomplete frame type or length for the next datagram.
  - A response that fits in one inline QUIC write needs no response object in the HTTP/3 stream slot. QUIC owns the bytes before the application releases the body. If a memory response still has DATA to send, the slot acquires a lifetime guard and keeps the response until its last frame is queued or the stream is released. File responses keep their own descriptor and read state.
  - When the QUIC send buffer needs to grow, a memory response or a completed file read can reserve space for the rest of the response if it is already available and fits in three more 64 KiB frames. A file can also reserve the remainder of a full initial 256 KiB read. Partial initial reads of larger files keep the normal growth pattern. This hint includes frame headers. QUIC limits the hint to 256 KiB and the remaining stream capacity. It never queues data, consumes flow credit, starts a read or skips pacing and revocation checks.
  - Each response sweep visits a stream at most once and queues at most 64 DATA frames in total. The 256 KiB watermark measures unsent data. The 8 MiB stream buffer also retains bytes awaiting acknowledgment. A single stream lookup returns both limits. The writer reserves space for the DATA header, advances only after queuing the full frame and counts completion only after queuing FIN. A short write resets the stream.
  - Async file reads can group up to 256 KiB within the first MiB of an unpaced send, bounded by available send space and the 64 KiB file I/O slots shared with HTTP/1.1 over TLS and HTTP/2. DATA frames retain the 64 KiB limit and each frame checks revocation and pacing. An outstanding read remains worker-owned until publication, even if a pump omits its reader callback. Cancelling the response cancels the pending read and releases the window. Expired pacing deadlines give way to read completion or queue backoff. An idle connection ignores file retries.

## 2. Dedicated UDP Reactor & Security Parity

- Runs on a dedicated nonblocking UDP reactor thread inside `HttpServer`:
  - Up to `kMaxQuicConnections = 4096` concurrent QUIC connections.
  - The reactor applies completed file reads before UDP receive. The receive path or the active response sweep can send the ready file data in the same turn when pacing and flow control allow it.
  - CID routing uses a per-reactor random hash seed and a fixed-width lookup for eight-byte server IDs. A table hit still requires full connection ID equality. Header protection, authenticated packet processing and endpoint validation run on the connection.
  - The reactor owns a prepared `sys::UdpReceiveBatch`. Each turn reads up to four batches of 64 original datagrams. Each logical datagram has a 2,048-byte limit. Linux reuses `recvmmsg` descriptors and macOS uses nonblocking `recvmsg`. Both discard truncated datagrams before routing.
  - On a dedicated Linux socket, the reader can opt into `UDP_GRO`. It preserves the full 64-entry receive width for ordinary traffic and reserves up to 64 payload slots of 64 KiB, staggered by 64 bytes (4 MiB + 4 KiB per reader, allocated without pre-filling). It splits kernel aggregates into mutable views using the reported segment length. The last segment can be shorter. Missing ancillary data denotes an ordinary datagram. Truncated payload or control data and invalid segment metadata cause the affected entry to be discarded. Each segment independently passes CID routing, packet authentication, path and amplification checks. If the packet budget runs out, the reader drains pending segments before waiting for another socket event. Failed setup and other platforms retain the 64 fixed receive slots.
  - On macOS, a peer with an active response can yield after one full send batch during receive processing. The response sweep resumes the peer. After a short read, the reactor can take one extra receive round within the existing four-round cap.
  - A 64-datagram transmit batch reserves space before packet protection. QUIC writes consecutive encrypted datagrams into one reactor-owned arena. On Linux a run of equal-size datagrams to one endpoint, optionally ending with one shorter datagram, uses one iovec per UDP segment group in `sendmmsg`. Rejected groups can fall back to separate sends. The general API also accepts noncontiguous buffers. macOS sends individual datagrams.
  - A short send consumes only its accepted prefix. A permanent error skips one failed datagram so other peers can progress. On socket backpressure, the reactor stops reserving slots, watches for writability, and retries the encrypted suffix at most once on the next turn if less than 1 ms has elapsed. It keeps the original destinations by value. Expired or repeatedly blocked packets are left to normal QUIC loss recovery. The active sweep resumes interrupted peers, including those with only handshake or ACK output. Packet-out telemetry counts datagrams accepted by the socket.
  - A final STREAM frame can consume the entire remaining payload without an explicit LEN field (RFC 9000 §19.8). This avoids splitting off one or two bytes into a separate protected datagram. Later frames cannot follow that stream in the same packet.
  - QUIC bounds each part of a write against the remaining stream budget before adding lengths. A header and its payload share a single capacity check and append directly from their spans. Inline HTTP/3 responses check the high-water mark after accounting for HEADERS and add DATA only if the entire frame fits. Partial writes never send a premature FIN. ACKs advance the send offset without moving the remaining data. A later append can compact the queue.
  - Each pooled stream retains at most 32 KiB of send capacity after reset. A sending thread may keep one larger buffer up to 96 KiB for an inline HTTP/3 response. Only a fully acknowledged buffer covering the entire stream from offset zero is eligible. Its bytes are securely cleared before reuse. The spare cannot exceed twice the new response size.
  - Lock-free `LockFreeMpscQueue<CompletedH3Resp>` for worker-lane completions.
- **Full Pipeline & Security Parity**:
  - Shares the identical `Router`, inline `PublicSnapshot` fast path (`GET`/`HEAD` with empty body), `general_work` / `cold_work` / `bulk_export_work` pools, GCRA per-IP rate limiters, `ImmediateConcurrencyLimiter`, pre-route V1 WAF shield, and canonical origin checks.
  - Enforces `:scheme == "https"` and marks `req.is_https = true` (`prepare_h3_request`).
  - Uniformly enforces **RFC 8470**: any `Early-Data` field on `POST`/`PUT`/`DELETE` fails closed with `425 Too Early`.
  - Receives `ServerPressureLevel` feedback every `100 ms`: under `High` pressure, clamps BDP receive windows back to `256 KiB` / `1 MiB`, throttles bidirectional stream replenishment headroom (`Normal: base`, `Elevated: max(8, base/2)`, `High: max(4, base/4)`), and tightens idle timeout while honoring the RFC 9000 `>= 3 * PTO` floor.
  - When active and `FSUSBLOG_ALT_SVC=1` (default), advertises `Alt-Svc: h3=":<local_h3_port>"; ma=86400` on HTTP/1.1, HTTP/2, and HTTP/3 responses.

## 3. Configuration & Fail-Closed Startup Rules

All TLS and HTTP/3 settings are validated **before** connecting to PostgreSQL (`src/server_main/server_main.cpp`):

| Variable | Default | Allowed / Constraints | Behavior |
| --- | --- | --- | --- |
| `FSUSBLOG_TLS_CERT_PATH` | unset | PEM cert chain file, `1..524,288 B` | Must be paired with `FSUSBLOG_TLS_KEY_PATH` (setting only one fails closed) |
| `FSUSBLOG_TLS_KEY_PATH` | unset | ML-DSA-65 (RFC 9881), ECDSA P-256, or Ed25519 PEM/DER, `1..65,536 B` | Validated at startup via `crypto::load_tls_identity_pem` |
| `FSUSBLOG_TLS_PQ_ONLY` | `0` | bool | When `1`, rejects classical-only TLS 1.3 handshakes and requires `X25519MLKEM768` (`0x11EC`) or pure `ML-KEM-768` (`0x0201`) |
| `FSUSBLOG_HTTP3` | `1` if cert+key set, else `0` | bool | Explicitly setting `1` without both TLS paths fails closed |
| `FSUSBLOG_HTTP3_PORT` | `0` (auto) | `0..65535` | `0` binds UDP on the TCP listener port (falling back to ephemeral UDP only when TCP port is also `0`); explicit port bind failure aborts startup |
| `FSUSBLOG_ALT_SVC` | `1` | bool | Emits `Alt-Svc: h3=":<port>"; ma=86400` on H1/H2/H3 when HTTP/3 is bound |
| `FSUSBLOG_H2_MAX_STREAMS` | `64` | `4..64` | Sets initial QUIC `max_concurrent_bidi_streams` ceiling |

Example startup:

```sh
export FSUSBLOG_TLS_CERT_PATH="/etc/ssl/certs/blog.example.com.pem"
export FSUSBLOG_TLS_KEY_PATH="/etc/ssl/private/blog.example.com.key"
export FSUSBLOG_HTTP3=1
export FSUSBLOG_HTTP3_PORT=443
export FSUSBLOG_ALT_SVC=1
./build/bin/fsusblog-server --host 0.0.0.0 --port 443
```

Startup banner confirms active protocols:
`[fsusblog-server] Listening on 0.0.0.0:443 (protocols=http/1.1+ws+h2c+h3, h3=udp:443, ...)`

## 4. Interoperability & Verification

- **Unconditional CI Coverage**: `python3 tools/test.py native --filter 'quic.*' --filter 'http3.*' --filter 'pqc.tls13*'` (`fsusblog-test-native`) runs native PQ-TLS 1.3 (TCP + QUIC + X.509 ML-DSA-65), QPACK, and HTTP/3 test cases (`pqc.tls13_tcp_and_x509`, `quic.tls_crypto_udp_primitives` through `http3.integrated_pipeline`, and `http3.tcp_tls13_curl_interop`) on both Linux x86_64 and macOS ARM64.
- **External `ngtcp2`/`nghttp3` Interop**: `http3.curl_interop` detects an HTTP/3-capable `curl` (via `FSUSBLOG_H3_CURL`, `/opt/homebrew/opt/curl/bin/curl`, or `PATH`) and runs strict `--cacert --http3-only` end-to-end checks verifying `GET`, `HEAD`, `--compressed` dynamic gzip, 128 KiB paced `sendfile_fd`, 2 MiB binary `POST` echo, 16 multiplexed streams over 1 QUIC connection, and RFC 8470 `Early-Data: 1` -> `425 Too Early` (reports explicit `SKIP` when unavailable unless `--require-h3-interop` is passed).
- **Paired Protocol Benchmark**: Run `python3 tests/bench/bench_http_protocols.py http://127.0.0.1:<H1> http://127.0.0.1:<H2> /feed/rss.xml --h3 https://127.0.0.1:<H3> --cacert <CERT.pem>` to compare HTTP/1.1, HTTP/2 (`h2c`), and HTTP/3 against a live loopback server.
