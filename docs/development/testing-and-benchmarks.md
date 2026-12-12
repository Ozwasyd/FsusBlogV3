# Testing, Concurrency Suites, and Benchmarks

> **Role**: Testing and benchmarking guide
> **Audience**: Contributors, performance engineers, and release verifiers
> **Authority**: Implemented in `tools/test.py`, `tests/native/`, `tests/e2e/`, `tests/web/`, `tests/support/`, `tests/bench/`, and `tools/ops-verify-release.sh`.

FsusBlogV3 organizes all automated verification and performance benchmarking behind a single standard-library CLI (`tools/test.py`) across five clean layers. Every PostgreSQL 18 and browser suite runs against isolated disposable clusters and directories with guaranteed cleanup (`TempPgCluster` / `ServerFixture`).

## 1. Unified Test Runner (`tools/test.py`)

```sh
# Discover all native, PG 18 integration, E2E, and benchmark suites
python3 tools/test.py list

# Static gate (docs parity, wire codegen parity, embedded resource parity, wasm32 PQC parity, tests/support unit tests)
python3 tools/test.py static

# Fast local development loop (no-LTO incremental build; fast tier across static + native + pg-int + e2e)
python3 tools/test.py fast

# Exact CI gate (clean -O3 ThinLTO + static + native + pg-int + pg-explain + e2e)
python3 tools/test.py ci --clean --junit build/test-results

# Full regression gate (clean -O3 ThinLTO + concurrency, fault-injection & 1-slot contention suites)
python3 tools/test.py full --clean --junit build/test-results

# Frontend gate (vue-tsc + Vite production build + Playwright 4-quadrant smoke)
python3 tools/test.py web

# Standalone performance benchmarks
python3 tools/test.py bench --suite micro,transport,http1,h2-upload,http3,h3-udp,h3-udp-upload,crc16,aeds,aead,worker-queue,handoff,handoff-idle,tls-fairness,quic,quic-reorder,pg-explain,http-protocols,mixed-arrivals
```

### Common Runner Flags

- `--tier fast|full|soak|all`: Selects registered case depth across `native`, `pg-int`, and `e2e`.
- `--filter <glob>`: Repeatable case or module filter (e.g., `--filter 'http2.*'`, `--filter 'pg.query_scheduler'`, `--filter test_06_v1_moderation_zk`).
- `--fail-fast`: Stops on the first failing test.
- `--strict-skip`: Fails the run if any test reports `SKIP`.
- `--require-h3-interop`: Causes `http3.curl_interop` to fail instead of `SKIP` when an HTTP/3-capable `curl` is unavailable.
- `--junit <dir>`: Emits JUnit XML reports (`native-tests.xml`, `pg-integration.xml`, `e2e.xml`, `web-playwright.xml`).
- `--clean`, `--no-build`, `--no-lto`, `--lto`, `-j N`: Controls `tools/build.py` target builds cleanly without touching `build/pcm/` production caches (test PCMs and objects compile under isolated `build/pcm_test/` and `build/obj_test/`).

## 2. Native C++23 Unit & Loopback Suite (`build/bin/fsusblog-test-native`)

Built from domain-scoped files under `tests/native/harness/` (`fsus.test`, `fsus.test.http`), `tests/native/unit/` (12 files), and `tests/native/integration/` (3 files). Registers **120** cases (`114 fast`, `3 full`, `3 soak`) with zero external C/C++ dependencies:

- **AEDS, Wire & Checksums (`test_aeds_wire.cpp`)**: `aeds.wire_records`, `aeds.crc16_fold_boundaries`.
- **Post-Quantum Cryptography, Constant-Time `dudect`, PKCS#11 HSM & PQ-TLS 1.3 (`test_pqc.cpp`)**: `pqc.post_and_acvp_kats` (FIPS 202/203/204/205 & RFC 8452 KATs), `pqc.mlkem768_mldsa65_slhdsa_lifecycle`, `pqc.secure_mem_drbg_envelope_v3`, `pqc.dudect_constant_time` (Welch's $t$-test side-channel verification), `pqc.pkcs11_hsm_and_keystore` (`dlopen` mock PKCS#11 v3.2 token + `MasterKeyring`), `pqc.tls13_tcp_and_x509` (hybrid `X25519MLKEM768`, pure `ML-KEM-768`, RFC 9881 ML-DSA-65 X.509 v3, RFC 5929 channel binding), `pqc.webauthn_cose_mldsa65` (COSE `-49`).
- **Classical Cryptography & V1 Engines (`test_crypto_primitives.cpp`, `test_v1_engines.cpp`)**: `crypto.p256_rfc6979_vectors`, `crypto.p256_order_minus_one`, `crypto.low_level_primitives`, `engines.fixed_huffman_parity`, `engines.zip_image_js`, `engines.v1_biguint_division`, `engines.v1_public_rsa_pss`, `engines.v1_crypto_redis_js_lua`, `engines.redis_lockfree_pool_and_pipeline`, `engines.wave3_vm_safety_and_quota`.
- **HTTP/1.1, HTTP/2 (`h2c`), TCP PQ-TLS 1.3, QUIC v1, QPACK & HTTP/3 (`test_http2_codec.cpp`, `test_quic_h3_codec.cpp`, `test_http1_http2_live.cpp`, `test_http3_live.cpp`)**: HTTP/1.1 & HTTP/2 codec/hardening/loopback suites plus QUIC/PQ-TLS 1.3/QPACK/HTTP/3 suites (`http3.tcp_tls13_curl_interop` and `http3.curl_interop` use `FSUSBLOG_H3_CURL`, `/opt/homebrew/opt/curl/bin/curl`, or `PATH` and report an explicit `SKIP` when unavailable unless `--require-h3-interop` is passed). `http1.tls_input_lifetime` checks two TLS clients sharing one reactor across a worker handoff. `http1.tls_record_deadline` covers incomplete encrypted input, idle keep-alive and protocol changes.
- **TCP TLS key lifetime** (`pqc.tls13_key_update_soak`, `tier=soak`) verifies automatic key changes at the production threshold for vector and fixed output, including an undersized buffer and a split KeyUpdate.
- **QUIC key lifetime** (`quic.key_update_soak`, `tier=soak`) sends more than 2^22 authenticated packets over a single 1-RTT connection, checking each byte and FIN, bounded ACK history and automatic key rotation in both directions.
- **Markdown, Search & Caches (`test_markdown_html.cpp`, `test_search_cache.cpp`)**: Article timestamps, shell splicing, grouped prose, summary and inline Markdown rendering, authoring budget parity (`markdown.author_budget`), UTF-8 ASCII prefix boundaries, WAND/LSM/FSPT search, ranked posting blocks with exact and lower-bound count checks, filtered list frame & tiered caches, plus `search.disk_spool_over_cap` (`tier=full`).
- **Concurrency, Reactor & PG Wire Codecs (`test_concurrency.cpp`, `test_pg_wire_codec.cpp`, `test_reactor_tail.cpp`)**: Publication reaper lifetimes, wait-free striped RCU, lock-free primitives, PG incremental reader, TLS DSN config parsing (`pg_codec.tls_config_parsing`), binary array codecs, adversarial tail latency, plus `reactor.cold_flight_contention` and `reactor.cold_render_isolation` (`tier=full`) and `reactor.cold_first_hit_probe` (`tier=soak`).
- **Harness Self-Tests (`test_harness_self.cpp`)**: Glob matching, tier parsing, and `std::source_location` diagnostics.

The `reactor.adversarial_tail_latency` cold burst starts eight cold drivers after the first successful hot reply. The hot probes keep running until each driver has completed both passes over its 75 keys and a successful hot request has been issued after the final driver completes. The first 2,000 hot probes and the complete cold-to-warm window each require successful responses and a client round-trip p99 below 2.5 ms. The test reports incomplete cold coverage separately if the bounded window expires.

The snapshot-swap scenario connects four sticky TCP clients and requires each preflight request to read generation 1. The swapper opens measurement immediately before its first store. One client makes 25 measured attempts after each store returns and must successfully read the installed generation before the next store. The other three clients can issue one request each as the first store starts, then probe continuously after it returns. The swapper waits at least 2 ms between stores and advances only after the witness's attempts finish. The initial cohort is each client's first 500 measured attempts and includes responses from all 20 installed generations. The full window continues through a successful request issued after the final store. Successful replies must carry a generation available during the request and match its exact AEDS body. Both cohorts retain the round-trip p99 limit of 2.5 ms, at most 1% transient 503 responses, and zero transport errors, timeouts, or other HTTP errors. The probe deadline applies to the coordination waits and all measured requests.

Both paced-file runs connect the file clients before the common barrier and send file requests after the first successful hot reply. In the closed-loop run, each hot client completes its first request and then waits outside the measured round trip for the first paced send callback. The wait is bounded and cancelled on driver failure. The scheduled run uses four sticky TCP clients and shares the formatted request bytes before starting the 170 ms issue schedule. The first 2,000 probes must include requests issued between the first paced send attempt and the first file completion. Probing continues until a successful hot request has been issued after all 16 paced files complete. Each scheduled probe client retains up to three intervals of schedule lag and shifts subsequent issues by any excess. The receipt reports actual overlap and how many scheduled probes were issued within the nominal span. It reports the issue span of the first 2,000 probes separately from the final successful issue's offset from the start of the full window. For initial scheduled waits, it reports how many started after the deadline and their entry lateness. For the waits entered by the deadline, it reports the time past the deadline when the wait returned. The wait counts use the observed initial waits and the latency gate still measures the complete client round trip. Successful requests used to verify coverage must finish within the probe deadline. The paced-file scenarios apply their latency and error limits separately to the original probes and the complete window.

For the swap and paced-file runs, the fixture pairs each successful client's trace ID with timestamps from the existing WAF and traffic-observation hooks. Its diagnostic report separates client issue to the pre-route WAF hook, that hook to response readiness, and response readiness to client completion. The first segment includes client scheduling, socket delivery, and early server admission; the last includes response delivery and client scheduling. The single-reactor fixture appends timestamp slots through server shutdown, so a timed-out request cannot cause a slot to be reused during a later run. Each stage's p99 comes from its own sorted samples and must not be added to the other stage p99s. The report also counts which stage was longest for each request exceeding 2.5 ms. These figures explain outliers but do not replace the client round-trip p99 gate or alter its limit.

For each probe cohort, the fixture reports how many replies with paired server stamps also have both client socket stamps. It reports separate p99s for issue to send return, send return to the pre-route hook, readiness to the last receive return, and last receive return to completion. The pre-route hook can precede the client's send return, so that interval is signed. Response readiness precedes HTTP/1.1 header encoding and the socket write. The time from readiness to the last receive return includes server send work, socket delivery, and client wakeup. The remaining time through probe completion includes client processing and any scheduling after the last receive. The report lists up to the 32 slowest matched replies at or above 2.5 ms, with the original issue, server, and completion stamps and signed differences in monotonic nanoseconds. The round-trip gate uses the original issue and completion boundaries.

The snapshot-swap report records each store's entry and return, the actual gaps between stores, and the payload destruction interval of the initial snapshot warmed by the cold burst. For each store it reports overlapping successful requests in the initial and full cohorts and the witness reply count. It groups successful probes by issue time before the first store, during the exchange window, and after the last store returns. It reports round trips of at least 2.5 ms for each group and for requests overlapping the destruction interval. The earliest 2,000 successful issues across all clients are also reported for comparison. Destruction overlap is a timing correlation.

## 3. Native PostgreSQL 18 Integration Suite (`build/bin/fsusblog-test-pg`)

Built from `tests/native/pg/` (`pg_test_common.cppm` exporting `fsus.test.pg` plus 4 domain `.cpp` files) and orchestrated by `tools/test.py pg-int` against an isolated `TempPgCluster` (`--uds` switches from loopback TCP to Unix domain sockets). Registers **24** real-database tests:

- **`fast` tier (12 cases)**: Includes `pg.commit_confirmation` (an aborted transaction returns a rollback tag and the connection can commit a later transaction), `pg.vanilla_gucs_and_extensions`, `pg.int4_array_pipeline`, `pg.public_media_projection`, `pg.hot_articles_refresh_parity`, `pg.cold_artifact_format_parity`, `pg.cold_html_reuse` (cold HTML and AEDS reuse and invalidation across snapshots), `pg.audit_log_advisory_order_and_rollback`, `pg.snapshot_incremental_read_and_taxonomy`, and `pg.tls13_scram_plus` (native PostgreSQL 18 `SSLRequest` PQ-TLS 1.3 + `sslmode=verify-full` + `SCRAM-SHA-256-PLUS` RFC 5929 channel binding).
- **`full` tier (12 cases)**: `pg.pipeline_duplex`, `pg.stepped_query`, `pg.query_scheduler`, `pg.phase7_prepared_async_and_pool_recovery`, `pg.phase13_lockfree_pool_l0_cache_and_pipeline_commit`, `pg.snapshot_lease_release`, `pg.background_refresh_coalesce`, `pg.pool_async_wait_and_cancel`, `pg.pool_wait_worker_contention`, `pg.prewarm_parallel_parity`, `pg.sitemap_page_boundary`, `pg.comment_roots_pipeline_timeout`.
- **`soak` tier (1 case)**: `pg.snapshot_read_10k_soak` covers incremental body loading on a 10,000-article corpus, rights and category changes, and popularity order after sparse and dense view changes, a deletion, and a leading publication. It compares the complete order with PostgreSQL, checks that view changes preserve the popular list cursor, and rejects the old cursor after publication.

## 4. Modular PostgreSQL 18 Full-Stack E2E Suite (`tests/e2e/`)

Pure-stdlib Python `unittest` suites reusing shared helpers in `tests/support/` (`pg_cluster.py`, `server_fixture.py`, `webauthn.py`, `aeds_client.py`, `http_client.py`, `junit_runner.py`). Every module can run standalone via `--filter` (lazy idempotent prerequisites in `tests/e2e/base.py`) or together in a shared stack:

| Module | Tier | Coverage |
| --- | --- | --- |
| `test_01_security_auth.py` | `fast` | Invalid env fail-closed, security gates, Passkey provision/login/signout, handle rename Step-Up, reader registration/refresh rotation, subscriptions |
| `test_02_public_content.py` | `fast` | RSS/Atom/JSON Feed/Sitemap/robots, gzip, integrated HTTP/2 (`h2c`) 8-stream multiplex, LSM search corpus & warm summary retention |
| `test_03_comments_visibility.py` | `fast` | Bounded roots & cursors, reader moderation/Step-Up/reports/author lifecycle, PoW policy & admin direct comment exemption |
| `test_04_media_exports.py` | `fast` | Private media HTTP/2 parity & 409 guard, Canvas workspace, async exports & crash recovery, admin governance & permanent trash purge, exact revision metadata comparison & owner isolation |
| `test_05_integrity_theme_cli.py` | `fast` | Publication proofs v2 & daily Merkle checkpoints, signed `.fstheme`/`.fsfont` appearance, sandboxed plugin preview, offline CLI & SQLite legacy migration |
| `test_06_v1_moderation_zk.py` | `fast` | Aho-Corasick/TC-SC/logistic content filter, regional policy, PQ ML-DSA-65 + SHA-384 mix-pool anonymous comments & governance, concurrent first issuer reads and restart parity |
| `test_07_v1_shield_audit.py` | `fast` | 8 security challenge providers (`pow_sha384`), pre-route WAF shield, anti-spoof/CSP, persistent HMAC-SHA384 & ML-DSA-65 hash-chained audit verification |
| `test_08_v1_ops_plugins.py` | `fast` | Cluster/circuit breaker/RUM/stats, JS+Lua plugins, themes/fonts/customization, bulk ZIP H2 parity, import/Vault/AOT SSR/shells/burst |
| `test_09_concurrency_faults.py` | `full` | Author/property text batches, shared H1/H2 bulk export queue & reset, 8-way publish transparency head contention & key-permission rollback, scheduled head batch & manual interleave, 1-slot PG pool media contention, paused PDF export cancellation/fencing, background refresh & Vault isolation |
| `test_10_pqc_tls_pg.py` | `fast` | Full-chain zero-plaintext PQ-TLS 1.3 (TCP + PG `SCRAM-SHA-256-PLUS`), per-device ML-DSA-65 Passkey binding/enrollment/revocation/recovery, RFC 9106 Argon2id recovery key, and `EnvelopeV3`-sealed TOTP `SHA-512` |

## 5. Web Frontend & Playwright Smoke Suite (`tests/web/`)

Executed via `python3 tools/test.py web` (or `tests/web/run_web_e2e.py`):

1. `vue-tsc --noEmit` strict TypeScript/SFC typecheck.
2. `vite build` production Rollup bundle with fail-closed verification of all 7 `@ozwasyd/fsusui@2.0.1` bundled Wasm assets.
3. Playwright (`tests/web/playwright.config.ts` + `tests/web/smoke.spec.ts` + `tests/web/pq-crypto.spec.ts`) running against an isolated `TempPgCluster` + `fsusblog-server` serving `web/dist` across 4 projects: `desktop-light`, `desktop-dark`, `mobile-light`, `mobile-dark`, covering both UI smoke flows and freestanding `wasm32` ML-DSA-65 / SHA-384 / PoW / IndexedDB device-key verification.

See [Web Build and End-to-End Validation](../web-validation.md) for visual and interactive acceptance criteria.

## 6. Standalone Performance Benchmarks (`tests/bench/`)

Benchmarks are strictly separated from pass/fail correctness suites and invoked via `python3 tools/test.py bench --suite <list>`:

- **`micro`** (`tests/bench/native_microbench.cpp` -> `build/bin/fsusblog-bench-native`): Native PQC (ML-KEM-768 keygen/encaps/decaps, ML-DSA-65 pre-expanded HFT sign/verify, SLH-DSA-192s, AES-256-GCM-SIV, SHA-384, Keccak-f[1600]) and classical crypto, AEDS framing and CRC-16 (64 bytes to 1 MiB), plain and mixed Markdown search-text extraction, and search microbenchmarks (pass `--search-compare` for 1-vs-4 worker search build comparison).
- **AEDS CRC-16** (suite `crc16`) checks a non-aligned sample against the scalar implementation, then times about 64 MiB per payload size. Starts cycle across a cache line. Compare printed sums for identical input across builds. The reported ns/op is the average over the timed loop.
- **AEDS round trips** (suite `aeds`) time frame construction, validation and destruction. The `one` and `split` cases use a contiguous source or a 16-byte prefix plus a tail. The `copy` and `seal` cases use equivalent writers, with the latter reserving the header to transfer heap storage in place. Compare sums across all four cases. Percentiles are per frame in nanoseconds and include clock overhead. The largest sizes use 128 iterations per run, so repeat runs before comparing tails.
- **Web frame decoding**: Run `node tests/bench/bench_aeds.mjs` on Node 24 or newer. Add `--baseline` followed by the path to a trusted checkout to alternate the two implementations on identical input. Each row gives payload bytes, stream chunk bytes (zero for a contiguous view), then median microseconds per frame after two warmup rounds. Stream chunks use separate backing buffers prepared before timing. This isolates validation, stream handling and checksum work from browser rendering and network latency.
- **AEAD** (suite `aead`): AES-256-GCM record sealing and disjoint authenticated opening from 64 bytes through 1 MiB. Reuses one expanded key, increments the nonce for each seal, checks every open and verifies the final plaintext. Reports MiB/s without handshake or socket time. Compare a range of lengths on the same pinned core to detect short-record regressions.
- **QUIC stream** (suite `quic`): Two in-memory endpoints complete a TLS handshake before timing 65,536 one-byte writes and 16,384 1,200-byte writes. Each write runs both directions of packet protection, ACK processing, flow control and delivery with a simulated 200 μs RTT. A third case times 4,096 batches of 16-byte writes across 64 concurrent streams, including stream event delivery and batch p50/p99. The benchmark verifies every byte and FIN. It excludes UDP socket and operating system scheduling costs.
- **TLS fairness** (suite `tls-fairness`): One reactor serves two persistent TLS 1.3 HTTP/1.1 clients. First measure 32 consecutive downloads of 4 MiB each with an idle second client. Repeat the transfer while the second client continuously probes a 1,536-byte response. Report the probe rate because faster service changes the load in this closed loop. The two clients validate every body. Report bulk MiB/s and overlapping probe p50 and p99 together, because a long uninterrupted send can delay other connections.
- **Worker queue** (suite `worker-queue`): Four general workers consume batches from one producer (1 or 16 tasks) or four producers (32 each). Each producer waits for its own batch. Throughput includes these acknowledgements. Latency runs from the first submission attempt to callback entry and includes any retries. The fixture checks each delivery exactly once and reports p50, p95 and p99 in nanoseconds.
- **Worker handoff** (suite `handoff`): Two TCP reactors, four general workers and either one or eight persistent cleartext HTTP/1.1 clients. Each client makes 128 warmup and 4,096 timed sequential requests. The benchmark checks each response ID and the server's total worker dispatch count. The reported throughput, p50 and p99 include both ends of the loopback connection.
- **Idle worker handoff** (suite `handoff-idle`): Use the default worker count with one persistent client and the same dispatch and response checks. After 128 warmup requests, wait 500 µs before each of 1,024 timed requests. The round-trip percentiles exclude this wait. The observed request rate includes the waits and is not a saturation measurement.
- **UDP loopback HTTP/3** (suite `h3-udp`) runs the real server reactor and a nonblocking encrypted client. A warm connection carries 1,536-byte responses at depths 1 and 16 and 48 KiB responses at depth 1. Each batch checks the status and body on every stream. Results include client work, socket I/O, batch p50/p95/p99, maximum latency, packet counts and the client's QUIC loss counter. The client releases each completed response after validation.
- **UDP loopback uploads** (suite `h3-udp-upload`) use separate warm connections for ordinary sends and the segmentation-capable sender. Both use the same QUIC packet builder, worker dispatch and byte-for-byte verification. Each size runs eight warmups and 1,024 × 4 KiB, 512 × 64 KiB, 256 × 256 KiB or 256 × 2 MiB measured POSTs. The segmented sender falls back on unsupported platforms. The label denotes a submission mode. Verifying hardware offload or kernel coalescing requires separate observation. Both endpoints share one process, so these timings include the client and server.
- **Reordered QUIC streams** (suite `quic-reorder`) use a single encrypted stream with 2,048 writes of 19,200 bytes. The receiver processes each flight of up to 16 client datagrams in reverse order and verifies the full stream and FIN. Check packet counts alongside throughput.
- **HTTP/3 exchanges** (suite `http3`) use one persistent encrypted QUIC connection over an in-memory link. Each GET, 256 KiB POST and 2 MiB POST receives a 1,536-byte response. Both ends validate every payload. Wall time includes both endpoints and excludes the handshake, sockets and storage. Simulated time drives QUIC deadlines only. Packet counts provide a check on the work done.
- **HTTP/2 uploads** (suite `h2-upload`) measure 64 successive 2 MiB POSTs in 1 KiB and 16 KiB DATA frames on one connection after four warmups. The timed path includes header decoding, flow control, dispatch, byte validation and response framing. It excludes sockets, encryption and worker scheduling.
- **HTTP/1.1 batches and uploads** (suite `http1`) use one persistent connection to one reactor for each of cleartext and TLS. A batch holds either one or 16 ordered 1,536-byte GET responses with browser-style request headers, or one 64 KiB or 2 MiB POST checked by a worker. The benchmark validates every payload, HTTP status and length. Throughput counts individual requests. Both latency percentiles cover complete batches, including the client, after warmup.
- **`transport`** (`tests/bench/native_microbench.cpp`): One persistent loopback connection per protocol with native TLS 1.3, hybrid key exchange, verified ML-DSA-65 identity and ALPN. The client checks each 1,536-byte and 49,152-byte synthetic response over HTTP/1.1 and HTTP/2. Each case warms up for 128 requests and reports throughput plus p50 and p99 round trips for 4,096 serial requests. The timed interval includes client crypto and validation. It excludes handshakes and database access. Use the same build flags and alternate baseline and candidate runs on the same host. On Linux, count socket calls separately with `strace -f -c -e trace=recvfrom,sendto,writev build/bin/fsusblog-bench-native --transport`. The counts include both ends. Discard timings from traced runs.
- **`pg-explain`** (`tests/bench/pg_explain_bench.cpp` + `tests/bench/run_pg_bench.py`): Vanilla PostgreSQL 18 `EXPLAIN (ANALYZE, BUFFERS)` query-plan & wire-engine latency proof (pass `--tcp` to benchmark loopback TCP instead of UDS).
- **`http-protocols`** (`tests/bench/bench_http_protocols.py` via `tests/bench/run_http_bench.py`): Paired HTTP/1.1 vs. HTTP/2 (`h2c`) (and optional `--h3` when invoked directly) byte-equality and throughput comparison at `q=1` and `q=8`.
- **`mixed-arrivals`** (`tests/bench/bench_http_arrivals.py` via `tests/bench/run_http_bench.py`): Fixed-arrival 50 req/s mixed workload separating client scheduling/queue delay from server service latency across RSS, article detail, private media, publish, and ZIP export.
