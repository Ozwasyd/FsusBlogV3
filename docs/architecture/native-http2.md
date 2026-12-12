# Native HTTP/1.1, WebSocket, and HTTP/2 (`h2c`) Architecture

> **Role**: Architecture specification
> **Audience**: Maintainers, performance engineers, and site operators
> **Authority**: Implemented in `src/http_public/http_engine.cpp`, `src/http_public/http2_*.cpp{,m}`, `src/http_public/http_types.cpp{,m}`, and `src/server_main/server_main.cpp`.

`fsusblog-server` natively serves **HTTP/1.1**, **RFC 6455 WebSockets**, and **cleartext HTTP/2 prior knowledge (`h2c`, RFC 9113)** on its primary TCP listener port (`--host` / `--port`, default `127.0.0.1:5080`) with zero external HTTP libraries.

## 1. Shared-Port Protocol Selection

Every accepted TCP connection enters `ConnProtocol::Probing` on its owning `kqueue`/`epoll` reactor (with zero cross-thread handoff) when `FSUSBLOG_HTTP2=1` (default):

- The reactor inspects the opening bytes against the 24-byte RFC 9113 client connection preface (`PRI * HTTP/2.0\r\n\r\nSM\r\n\r\n`).
- A partial matching prefix waits for additional bytes rather than misclassifying as HTTP/1.1.
- An exact match promotes the socket in place to `ConnProtocol::Http2` (`H2ConnState`).
- Any non-matching prefix falls through immediately to `ConnProtocol::Http1` (HTTP/1.1 + WebSocket upgrade).
- Setting `FSUSBLOG_HTTP2=0` disables probing and serves HTTP/1.1 + WebSocket exclusively.
- The former experimental sidecar option `FSUSBLOG_H2_LOOPBACK_PORT` is **retired** and fails closed at startup; `FSUSBLOG_H2_SHARED_LOOPBACK=1` combined with `FSUSBLOG_HTTP2=0` also fails closed at startup.

TCP TLS 1.3 negotiates `h2` or `http/1.1` by ALPN. When enabled, a reactor shares one 65,651-byte scratch buffer including space for a KeyUpdate across synchronous receives and sends. A single receive can collect four standard 16 KiB TLS application records during HTTP/2 or large HTTP/1.1 uploads. Level-triggered socket readiness resumes reads without an extra empty receive. Incomplete records remain in the connection's TLS decoder.

The same buffer accepts up to 64 plaintext spans and 64 KiB from HTTP/1.1 or HTTP/2 output. The TLS layer validates the full destination capacity before advancing sequence numbers. It seals at most four records consecutively for a single contiguous send. On backpressure the connection copies only the remaining ciphertext and drains it before sealing further application data. HTTP/2 releases the accepted plaintext from its queue once. A blocked socket resumes from ciphertext without repeating encryption. A TLS reactor handles readable events before write-only continuations in the same poll batch and accepts new sockets after processing existing descriptors. This keeps a second kqueue event for a closed descriptor away from a newly accepted socket. HTTP/1.1 can seal three bursts (192 KiB) before checking for new work, or four (256 KiB) when several events arrived together. An HTTP/2 drive can seal up to four bursts. Level-triggered writable readiness resumes output. Linux sets `MSG_MORE` only between consecutive HTTP/1.1 memory bursts within the same turn. Saved suffixes, files and final bursts use ordinary sends.

> **TLS & WebSocket boundaries**: HTTPS can also terminate at a reverse proxy or over [native UDP HTTP/3](native-http3.md). RFC 8441 HTTP/2 WebSockets are not implemented; WebSocket wake endpoints (`/api/v2/notifications/inbox/wake`, `/api/v2/admin/identity/inbox/wake`, `/api/v2/admin/identity/inbox/{id}/wake`) remain HTTP/1.1 Upgrade on the same TCP port.

## 2. HTTP/1.1 & RFC 6455 WebSocket Engine

- **Incremental Parsing & Hard Budgets**:
  - `kMaxHttpHeaderBytes = 32 KiB`, max `96` headers, `kMaxHttpBodyBytes = 24 MiB` (oversized bodies receive `413`).
  - Rejects `Transfer-Encoding` and duplicate `Host` or `Content-Length` headers fail-closed with `400`.
  - The parser remembers the header delimiter scan offset across fragmented reads. Once framing is validated, it retains the parsed request and waits for exactly the declared body length under the original read deadline.
  - After TLS negotiation an incomplete record or post-handshake message on an idle HTTP/1.1 reader starts the same fixed read deadline. More fragments do not renew it. A complete control message without pending input returns to keep-alive timing. Waiting on a worker or flushing a prior response postpones the next read deadline. WebSocket and HTTP/2 retain their own timers.
- **Adaptive Socket I/O Buffering**:
  - The cleartext path parses a borrowed 16 KiB receive window directly when the connection buffer is empty. Incomplete input and the unconsumed suffix after a handoff survive in connection storage. Established TLS connections with no buffered request can feed authenticated plaintext directly from a separate 32,812-byte region per TLS reactor. This holds one new wire window and a previously fragmented record. Inline replies use disjoint wire storage. The reactor wipes consumed and retained plaintext in the borrowed region before switching clients.
  - Each reactor can collect up to 16 ready, persistent inline replies of at most 4 KiB each in one lazy 64 KiB scratch buffer. It flushes at the end of the available input and before worker handoff, upgrades, errors, files and larger responses. A short write retains only the ordered wire suffix. At 64 inline requests the reactor yields to other sockets before resuming buffered input on writable readiness.
  - Large uploads use power-of-two reservations bounded by the declared length and the next receive window and read directly into `cs.in_buf`. Cleartext reads use up to 64 KiB at a time, or 32 KiB for bodies larger than 1 MiB. Both paths yield after at most 256 KiB per event. A TLS read can take a second wire burst only if the first was full, the body is still incomplete and no control output is pending.
  - Fragmented bodies of 16 KiB or more transfer the receive buffer into the request. Only pipelined bytes after the body stay with the connection. The worker receives this same request, including its original header and origin metadata.
  - HTTP/1, HTTP/2 and HTTP/3 share one spare upload allocation per receiving thread. An upload of at least 64 KiB may leave at most 2 MiB plus 64 bytes of alignment and terminator space. The body is wiped before it enters the slot. Reuse normally replaces a reservation at the same growth boundary. After 256 KiB of actual HTTP/1 body data, one incomplete request per reactor may take an already wiped string matching its declared size early. This never allocates a buffer from a declaration. Completion or close releases the slot. While a slow reader occupies it, other requests grow normally and can replenish the separate idle spare.
  - The reactor clears live header bytes before pooling a worker request. At most one idle request retains up to 16 empty field slots with string capacities capped at 64 bytes for names and 128 bytes for values. Both HTTP/1 and HTTP/2 reset the header index and discard unused slots before dispatch.
  - On request completion, buffers exceeding `64 KiB` (`in_buf`) or `8 KiB` (`resp_header_bytes`) are reclaimed so persistent keep-alive connections do not retain multi-MiB buffers.
- **Owned bodies** retain the byte vector from an encoder or the string from a text renderer. Every protocol obtains a view from the current owner, including after a move of a short string. Output and export budgets account for the allocated capacity, including string terminators.
- **File responses**: The response owns its `sys::FileFd` throughout dispatch and queuing. Moves transfer ownership, and an explicit response copy duplicates the open descriptor with `F_DUPFD_CLOEXEC`. Discarded completions and cancelled responses release it automatically. Cleartext sockets keep native nonblocking `sendfile` and check revocation before the first burst and every continuation. TLS uses one outstanding read of up to `64 KiB` per connection from the shared file workers. The first window leaves room for response headers in the same TLS burst. The paced region uses at most one `16 KiB` record at a time. Before reading and again before sealing, the reactor checks the revocation callback. A short read or revocation closes the connection. After a successful transfer, the reactor resumes buffered pipelined requests in order.
- **RFC 6455 WebSockets (`SocketWsConn`)**:
  - Requires `Sec-WebSocket-Version: 13`, optionally negotiates subprotocol `fsus-inbox-wake.v2`.
  - With `FSUSBLOG_TRUST_LOOPBACK_PROXY=1`, validates the loopback peer and forwarding headers before applying the same-origin check to the HTTPS upgrade.
  - Per-connection outbound queue limits: `kMaxPendingFrames = 64` and `kMaxPendingBytes = 512 KiB`; max inbound frame payload `64 KiB`.

## 3. Native HTTP/2 (`h2c`) Architecture

`fsus.http2.frames`, `fsus.http2.hpack`, `fsus.http2.ingress`, `fsus.http2.connection`, and `fsus.http2.output` implement RFC 9113 and RFC 7541 directly on the main reactor loops:

- **Full Execution-Lane Parity**: HTTP/2 shares the exact inline fast-path reactor dispatch (for `GET`/`HEAD` routes with `nonblocking_fast_path == true`), `general_work`, `cold_work` (including SingleFlight `deferred_registration` followers), `bulk_export_work` (shared `256 MiB` `BulkSendBudget` and `RST_STREAM` cancellation), and `deferred_work` (`PgPool::acquire_idle_async` + `PgQueryScheduler`). Frame assembly uses the response already owned by synchronous dispatch or completion.
- **Stream & Flow-Control Model**:
  - Up to `FSUSBLOG_H2_MAX_STREAMS` concurrent streams per connection (default `64`, allowed `4..64`), stored in a contiguous compact stream-ID table with SIMD 4-way lookup.
  - Default receive windows: `256 KiB` per stream (`LocalStreamRecvWindow`) and `1 MiB` per connection (`LocalConnRecvWindow`), with half-window batched `WINDOW_UPDATE`s and strict `FLOW_CONTROL_ERROR` enforcement.
  - Round-robin outbound DATA scheduler using a bitmask of ready streams with positive credit.
- **HPACK Codec (`fsus.http2.hpack`)**:
  - **Inbound Decoder**: Enforces `32 KiB` compressed block cap, `32 KiB` decoded header list budget (including 32-octet RFC 7541 per-field overhead), `96` fields max, `4 KiB` dynamic table cap, and `64` `CONTINUATION` fragments max. Uses a 31 KiB fused 2-nibble Huffman LUT for shallow states with nibble fallback. Failed decoders are terminal for the connection.
  - **Outbound Encoder**: Uses literals and static-table references for response fields and can reuse one dynamic entry for the default FsusBlog Content-Security-Policy. The fixed entry uses at most 294 bytes of peer table capacity. Capacity updates precede the next field block, and the connection commits the encoder state after accepting the complete block into its output queue. Custom CSP values use the literal encoder. Cookies and authentication headers stay never-indexed. The encoder strips forbidden hop-by-hop headers. Generated 32-digit lowercase hexadecimal trace IDs use a pre-encoded Huffman name and pack the value in groups of eight digits. Inline `X-Fsus-Search-Index-Generation` fields also use a pre-encoded Huffman name and share the generic value validation and encoding. The encoder accounts for each full decoded header and honors explicit trace overrides, HSTS, and Alt-Svc.
- **Bounded Output Queue & Gather Writes (`fsus.http2.output`)**:
  - Caps: `FrameCap = 128` queued frames, `WireCap = 512 KiB` queued wire bytes, `OwnerCap = 16 MiB` referenced owned response bodies (`BufferedBodyCap = 8 MiB` per connection; immutable `PublicSnapshot` `shared_body` incurs zero per-connection heap charge; single bulk export drains under `BulkExportSendBudgetBytes`).
  - Each 64-byte queue entry can pin a borrowed response or an overflow copy. TLS gathers directly into a bounded list of plaintext spans and stops at the current record budget, even inside a frame. Only adjacent regions of the same copy slab coalesce. The queue releases each frame after all its bytes are accepted.
  - Inline storage for <= 8-byte control payloads (`PING`, `WINDOW_UPDATE`), shared single reference charge across adjacent DATA frames of the same response, and up to 64 spans per nonblocking socket `writev` call flushed in the same reactor turn.
- **Paced Revocable File Streaming (`sendfile_fd`)**:
  - Public media, private media (`/api/v2/media/raw/{id}`), and `web_dist_dir` static files stream from `FileFd` using four dedicated read workers. Each stream can hold one pending or buffered read within the requested file bounds and current stream and connection credit. The first read uses up to `64 KiB` so the first DATA can ship promptly. Subsequent reads can group up to `256 KiB` within a declared burst and use up to `64 KiB` at or after the burst boundary. The 128 read slots shared by HTTP/1.1 over TLS, HTTP/2 and HTTP/3 each cover up to `64 KiB` of payload. Admission uses the available slots, bounding prefetch payload storage to `8 MiB`. Queued HTTP/2 DATA holds its read slots until the last queued frame releases the window.
  - The reactor emits ordered DATA frames with the current flow credit and pacing deadlines. Public media uses a `1 MiB` burst and an `8 MiB/s` pace. The reactor checks `sendfile_still_valid()` before queuing DATA and emits `RST_STREAM(CANCEL)` on revocation. Peer resets and disconnects cancel queued reads and discard pending results. A read already inside `pread` can finish on its worker.
- **DoS & Protocol Hardening**:
  - DATA grows request storage at power-of-two boundaries, starting at up to 16 KiB. The stream length and remaining connection budget cap each reservation. The request body cap matches HTTP/1.1 (`24 MiB`); oversized `Content-Length` responds with early HTTP `413` + `RST_STREAM(NO_ERROR)`.
  - Supports RFC 9113 request trailers and validates `PRIORITY` frames (discarding deprecated metadata).
  - Rapid-reset (CVE-2023-44487) cutoff at `MaxRapidResetScore = 128` and control-frame flood cutoff at `MaxControlFloodScore = 256` emit `GOAWAY(ENHANCE_YOUR_CALM)` and close.
  - Enforces Slowloris/stalled-window eviction, header-read (`10 s`), idle keep-alive (`30 s`), and write-stall (`30 s`) timeouts, and emits graceful `GOAWAY(NO_ERROR)` on idle close and `HttpServer::stop()`.
  - Uniformly enforces RFC 8470 (any `Early-Data` field on `POST`/`PUT`/`DELETE` -> `425 Too Early`).

## 4. Closed-Loop Adaptive Transport (`FSUSBLOG_ADAPTIVE_TRANSPORT=1`)

Enabled by default, closed-loop adaptation continuously adjusts framing, windows, concurrency, and timeouts based on live runtime load without locks:

### 4.1 `ServerPressureLevel` Hysteresis

Evaluated at most once every `20 ms` (CAS-throttled) from three lock-free signals—`queue_pct = max(general_work %, cold_work %)`, `bulk_send_pct = bulk_send_budget.outstanding / 256 MiB`, and `lim_pct = max(query_limiter %, command_limiter %)` (`bulk_export_work` stays lane-isolated):

| Transition | Condition |
| --- | --- |
| Enter `High` | `queue_pct >= 75` OR `bulk_send_pct >= 80` OR `lim_pct >= 85` |
| Leave `High` | `queue_pct < 60` AND `bulk_send_pct < 65` AND `lim_pct < 70` |
| Enter `Elevated` | `queue_pct >= 40` OR `bulk_send_pct >= 50` OR `lim_pct >= 60` |
| Leave `Elevated` -> `Normal` | `queue_pct < 25` AND `bulk_send_pct < 35` AND `lim_pct < 45` |

### 4.2 Adaptive Actions

- **HTTP/2 `SETTINGS_MAX_CONCURRENT_STREAMS` Throttling**:
  - `Normal`: `ceiling` (default `64`); `Elevated`: `max(4, ceiling / 2)`; `High`: `max(4, ceiling / 4)`.
  - Tightening applies immediately; relaxation requires a `2 s` cooldown (`PressureSettingsCooldownNs`) to avoid `SETTINGS` oscillation.
  - Enforces RFC 9113 `SETTINGS ACK` FIFO fencing (`pending_local_settings_` depth 8) so in-flight peer streams opened under the prior limit are never spuriously rejected with `REFUSED_STREAM`.
- **HTTP/2 BDP Receive-Window Auto-Tuning**:
  - Under `Normal` pressure during sustained uploads, half-window `WINDOW_UPDATE` refills emit a tagged `PING` (`"FSUS" + seq`, spaced by `>= max(100 ms, 2 * srtt)`) to estimate EWMA RTT.
  - When inbound bytes fill at least half the active stream window within one RTT, receive windows smoothly grow up to `4 MiB` (stream, 64 KiB aligned) and `8 MiB` (connection).
  - Entering `High` pressure immediately clamps targets back to `256 KiB` / `1 MiB`. Unsolicited `PING ACK` frames remain charged to the control-flood budget.
- **Adaptive Outbound DATA Framing**:
  - Dynamically sizes outbound DATA payloads (clamped by peer `SETTINGS_MAX_FRAME_SIZE`) based on concurrently ready streams:
    - `1` ready stream: up to `64 KiB` (`MaxAdaptiveDataFrame`)
    - `2..8` ready streams: up to `16 KiB`
    - `9..23` ready streams: up to `8 KiB`
    - `>= 24` ready streams: up to `4 KiB` (minimizes head-of-line jitter)
- **Adaptive Idle Keep-Alive Deadlines**:
  - Applies uniformly to HTTP/1.1 and HTTP/2: `Normal` -> `1x` (`30 s`); `Elevated` -> `max(1 s, base / 2)`; `High` -> `max(1 s, base / 4)`.

## 5. Configuration & Verification Entry Points

- **Runtime variables**: `FSUSBLOG_HTTP2`, `FSUSBLOG_ADAPTIVE_TRANSPORT`, `FSUSBLOG_H2_MAX_STREAMS`, `FSUSBLOG_IO_THREADS`, `FSUSBLOG_WORK_THREADS`, `FSUSBLOG_H2_SHARED_LOOPBACK` (compatibility check only). See [Configuration Reference](../reference/configuration.md).
- **Automated tests**: `python3 tools/test.py native --filter 'http*'` (`fsusblog-test-native`) runs the protocol suites, including `http1.tls_file_pipeline` and `http2.file_prefetch`. The `test_02_public_content` E2E suite exercises HTTP/1.1 and `h2c` on the same port. Run paired protocol comparisons with `python3 tools/test.py bench --suite http-protocols`.
