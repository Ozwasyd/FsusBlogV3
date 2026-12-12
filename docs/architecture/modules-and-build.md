# C++23 Modules and Build System

> **Role**: Architecture and build specification
> **Audience**: Contributors, maintainers, and release engineers
> **Authority**: Authoritative build graph and code generators live in `tools/build.py`, `tools/generate_wire.py`, `tools/embed_resources.py`, and `src/**/*.cppm`.

FsusBlogV3 is structured as **39 C++23 Named Modules** (`export module fsus.*`) importing `std` (`libc++` `std.cppm`) plus 11 hand-written ARM64/x86_64 `.S` assembly kernels (`src/core/asm/`) with zero third-party C/C++ compile/link-time libraries. The build script parses module declarations directly, validates acyclicity, precompiles `.cppm` interfaces in topological order, compiles `.cpp` partitions and `.S` kernels in parallel, and links three production binaries plus four test/benchmark binaries with ThinLTO.

## 1. Complete C++23 Named Module DAG (39 Modules)

Every `export module fsus.*` file under `src/` and its exact direct module imports (excluding `std`):

| Module Name | Interface File | Direct `fsus.*` Imports | Layer & Responsibility |
| --- | --- | --- | --- |
| `fsus.types` | `src/base/types.cppm` | *(std only)* | `Uuid`, `Writer`/`Reader`, `WaitFreeStripedRcu`, `LockFreeMpscQueue`, `StripedCounter`, `ShardedLruCache`, `FlatAcAutomaton`, `TcScNormalizer`, UTF-8/base64url/hex, errors |
| `fsus.resources` | `src/base/resources.cppm` | *(std only)* | Generated embedded static byte arrays (`sql/01..05`, optional SQL, contracts JSON, Unicode 17 `CaseFolding.txt`, PDF helpers) |
| `fsus.cli` | `src/cli_worker/cli.cppm` | *(std only)* | CLI entrypoint declaration `fsus::cli::run_cli` |
| `fsus.http2.frames` | `src/http_public/http2_frames.cppm` | *(std only)* | RFC 9113 HTTP/2 9-byte frame header codec & error code constants |
| `fsus.http2.hpack` | `src/http_public/http2_hpack.cppm` | *(std only)* | RFC 7541 HPACK bounded decoder (fused nibble Huffman LUT) & stateless response encoder |
| `fsus.sys` | `src/sys/sys.cppm` | `fsus.types` | POSIX/kqueue/epoll `EventPoller`, TCP/UDP sockets (`recvmmsg`, `writev`, `sendfile`), `FileFd` (`O_NOFOLLOW`, `pread`, `0600` secure reads, unlinked temp files), `WorkPool`, bounded CPU batch runner, OS subprocess sandboxing, cgroup memory query |
| `fsus.wire.generated` | `src/wire/wire_generated.cppm` | `fsus.types` | Generated from `contracts/wire.schema.json`: header constants, 248 `FrameType`s, `KnownFrameBits`, 278 routes, 50 headers, limits, layouts, 5 enums, 90 descriptor-driven records |
| `fsus.secure_mem` | `src/core/secure_mem.cppm` | `fsus.types` | Bank-grade memory hygiene: `explicit_bzero` / `memset_s` / compiler-barrier `secure_zero`, `mlock` / `MADV_DONTDUMP` `LockedArena`, `SecretBytes<N>` / `SecretBuffer`, constant-time primitives, `harden_process_memory` (`RLIMIT_CORE=0`, `PR_SET_DUMPABLE=0`, `PT_DENY_ATTACH`) |
| `fsus.crypto` | `src/core/crypto.cppm` | `fsus.types`, `fsus.secure_mem` | CSPRNG, SHA-1/256(HW)/384(HW)/512(HW), HMAC-SHA256/384/512, PBKDF2, HKDF-SHA256/384, AES-128/256-GCM(HW), AES-ECB, ECDSA P-256 (RFC 6979), Ed25519, X25519, RSASSA-PKCS1-v1_5, X.509v3/PEM (P-256, Ed25519, RFC 9881 ML-DSA-65), TOTP (SHA-512 & SHA-1), WebAuthn CBOR/COSE (incl. COSE `-49` ML-DSA-65), `SignedCursor` (HMAC-SHA384) |
| `fsus.drbg` | `src/core/drbg.cppm` | `fsus.types`, `fsus.secure_mem`, `fsus.crypto` | Lock-free per-thread NIST SP 800-90A `AES-256-CTR_DRBG` (OS CSPRNG seeded, automatic reseed on `fork()` PID change & 2^20 requests, continuous health checks) |
| `fsus.pqc` | `src/core/pqc.cppm` | `fsus.types`, `fsus.secure_mem`, `fsus.crypto`, `fsus.drbg` | Zero-dep NIST PQC suite: FIPS 202 Keccak-f[1600]/SHA3/SHAKE128/256 (`Shake4x` + ARM64 FEAT_SHA3 / x86_64 AVX2 `.S`), FIPS 203 ML-KEM-768, FIPS 204 ML-DSA-65 (`MlDsa65SigningContext` & `MlDsa65VerifyContext` pre-expanded HFT NTT caches + RFC 9881 SPKI/PKCS#8 DER), FIPS 205 SLH-DSA-SHAKE-192s, RFC 8452 AES-256-GCM-SIV + `EnvelopeV3`, and FIPS 140-3 startup POST/ACVP KAT self-tests |
| `fsus.pkcs11` | `src/core/pkcs11.cppm` | `fsus.types`, `fsus.secure_mem`, `fsus.pqc` | Zero-link-dep PKCS#11 v3.2 HSM provider loaded dynamically at runtime via POSIX `dlopen` (`CKM_ML_DSA`, locked PIN wiping, fail-closed session/login error handling) |
| `fsus.keystore` | `src/core/keystore.cppm` | `fsus.types`, `fsus.sys`, `fsus.secure_mem`, `fsus.crypto`, `fsus.pqc`, `fsus.pkcs11` | Layered `MasterKeyring` (primary + retired KEKs, `EnvelopeV3` seal/open/rewrap), HFT `PqSigningProvider` (local locked `MlDsa65SigningContext` with live `0600` permission re-check OR PKCS#11 v3.2 HSM), SLH-DSA-192s offline key codec, pinned ML-DSA-65 trust store |
| `fsus.tls` | `src/core/tls.cppm` | `fsus.types`, `fsus.secure_mem`, `fsus.crypto`, `fsus.pqc`, `fsus.drbg` | Full-chain zero-dep RFC 8446 PQ-TLS 1.3 record & handshake engine (server + client, `X25519MLKEM768` `0x11EC`, pure `ML-KEM-768` `0x0201`, `TLS_AES_256_GCM_SHA384`, RFC 9881 ML-DSA-65 X.509 v3 cert verification, `verify-ca`/`verify-full`, RFC 5929 `tls-server-end-point` channel binding) |
| `fsus.v1_crypto` | `src/core/v1_crypto.cppm` | `fsus.types`, `fsus.secure_mem` | Pure-std 64-bit `BigUint`, RFC 7693 BLAKE2b, and RFC 9106 Argon2id (legacy Blind RSA-1024 and BN254 Groth16 permanently retired in favor of `fsus.pqc`) |
| `fsus.image` | `src/core/image.cppm` | `fsus.types` | Zero-dep PNG, baseline JPEG (Q90), and static VP8L lossless WebP decoder/re-encoder + metadata stripping + SHA-384 content hashing + pixel/dimension/animation enforcement |
| `fsus.js` | `src/core/js.cppm` | `fsus.types` | Pure-std deterministic ES module subset AST interpreter with statement/memory/recursion/timeout quotas (V2 pure render & V1 hooks) |
| `fsus.json` | `src/core/json.cppm` | `fsus.types` | Strict RFC 8259 JSON parser (`max_depth=32`, duplicate-key rejection, surrogate/UTF-8 validation) and serializer |
| `fsus.lua` | `src/core/lua.cppm` | `fsus.types` | Pure-std sandboxed Lua 5.4 subset AST interpreter, 29 canonical V1 hooks, 17 canonical V1 capability gates |
| `fsus.zip` | `src/core/zip.cppm` | `fsus.types` | Hardware CRC-32 (`__crc32d` + PMULL), SIMD Adler-32, RFC 1951 DEFLATE/INFLATE, Zlib, Gzip, deterministic ZIP reader/writer (ZipSlip & bomb checks) |
| `fsus.markdown` | `src/markdown/markdown.cppm` | `fsus.types` | Markdown authoring budget validation, ATX heading & syntax analyzer, safe HTML, search text, and UTF-8 summaries with NEON/SSSE3 inline run scanning |
| `fsus.pg` | `src/pg_storage/pg.cppm` | `fsus.types`, `fsus.tls` | Native PostgreSQL 18 v3 wire protocol, `SSLRequest` PQ-TLS 1.3 (`sslmode=verify-full`), `SCRAM-SHA-256-PLUS` (RFC 5929 channel binding) & `SCRAM-SHA-256`, duplex pipeline, resumable framer, binary `COPY`, `LISTEN`, 4-class `PgPool`, `PgQueryScheduler`, exclusive advisory lease, read-only schema verification |
| `fsus.quic.wire` | `src/http_public/quic_wire.cppm` | `fsus.types` | RFC 9000 QUIC v1 variable-length ints, packet headers, transport parameters, and frame codecs |
| `fsus.redis` | `src/core/redis_resp.cppm` | `fsus.types`, `fsus.sys` | Native RESP2/RESP3 TCP client, pooled commands, Pub/Sub subscriber thread, `TieredL2Cache` |
| `fsus.aeds` | `src/wire/aeds.cppm` | `fsus.types`, `fsus.wire.generated` | AEDS v2 framing, ARM64 PMULL / x86_64 PCLMULQDQ / slice-by-8 CRC-16/MODBUS, `EmptySuccess` / `ApiError` codecs, symmetric record validation |
| `fsus.http2.ingress` | `src/http_public/http2_ingress.cppm` | `fsus.http2.frames`, `fsus.http2.hpack` | Bounded HTTP/2 SETTINGS/PING/HEADERS/CONTINUATION ingress state machine |
| `fsus.http3.qpack` | `src/http_public/http3_qpack.cppm` | `fsus.http2.hpack` | RFC 9204 QPACK stateless encoder/decoder (99-entry static table, zero dynamic table, zero-HOL) |
| `fsus.quic.crypto` | `src/http_public/quic_crypto.cppm` | `fsus.types`, `fsus.crypto`, `fsus.quic.wire` | RFC 9001 QUIC Initial/Handshake/1-RTT packet & AES-ECB header protection, Key Phase rotation |
| `fsus.quic.tls` | `src/http_public/quic_tls.cppm` | `fsus.types`, `fsus.crypto`, `fsus.pqc`, `fsus.quic.wire`, `fsus.quic.crypto` | Native RFC 8446 / RFC 9001 PQ-TLS 1.3 handshake over QUIC CRYPTO frames (`h3` ALPN, `X25519MLKEM768` / `ML-KEM-768`, HRR, ML-DSA-65 / P-256 / Ed25519) |
| `fsus.contracts` | `src/contracts/contracts.cppm` | `fsus.types`, `fsus.aeds` | Custom POD AEDS codecs (`wire_custom.cpp`), canonical hashing, Merkle roots, and LSM BM25+WAND / FSPK v4 / FSPT v4 `PublicSearchEngine` |
| `fsus.http.types` | `src/http_public/http_types.cppm` | `fsus.types`, `fsus.sys`, `fsus.crypto`, `fsus.aeds`, `fsus.http2.hpack` | `Request`, `Response`, `Router`, `RatePolicy`, `ShardedGcraLimiter`, `ImmediateConcurrencyLimiter`, `ServerPressureLevel` |
| `fsus.http.work` | `src/http_public/http_work.cppm` | `fsus.types` | Bounded MPMC dispatch for general, cold and file workers, and a separate cancellation-aware bulk queue |
| `fsus.http` | `src/http_public/http.cppm` | `fsus.http.types` | `HttpServer`, `RequestPipelineConfig`, multi-reactor TCP/UDP server lifecycle |
| `fsus.http2.connection` | `src/http_public/http2_connection.cppm` | `fsus.http.types`, `fsus.http2.frames`, `fsus.http2.hpack`, `fsus.http2.ingress`, `fsus.sys` | HTTP/2 stream table (64 streams), flow control, BDP PING RTT probing, pressure-driven `SETTINGS` fencing, DoS guards |
| `fsus.http2.output` | `src/http_public/http2_output.cppm` | `fsus.http.types`, `fsus.http2.connection`, `fsus.http2.frames`, `fsus.sys` | Bounded HTTP/2 `OutputQueue` (128 frames / 512 KiB wire / 16 MiB owners), inline control frames, `writev` gather batching |
| `fsus.quic.connection` | `src/http_public/quic_connection.cppm` | `fsus.types`, `fsus.crypto`, `fsus.http.types`, `fsus.quic.wire`, `fsus.quic.crypto`, `fsus.quic.tls` | RFC 9000/9002 QUIC connection state machine, streams, RTT/PTO loss recovery, NewReno, token-bucket pacing, 3x anti-amplification, BDP |
| `fsus.http3.connection` | `src/http_public/http3_connection.cppm` | `fsus.http.types`, `fsus.http3.qpack`, `fsus.quic.wire`, `fsus.quic.connection`, `fsus.sys` | RFC 9114 HTTP/3 control/QPACK/request streams, GREASE tolerance, paced revocable `sendfile`, async offload |
| `fsus.server.context` | `src/http_public/server_context.cppm` | `fsus.types`, `fsus.aeds`, `fsus.pg`, `fsus.http`, `fsus.contracts` | `SiteCapabilities`, `PublicSnapshot`, `ColdArticleCache`, `Publications`, `SessionProjection`, `InboxStreamHub`, `ServerRuntime` |
| `fsus.server.domains` | `src/server_domains/domains.cppm` | `fsus.types`, `fsus.crypto`, `fsus.json`, `fsus.aeds`, `fsus.contracts`, `fsus.pg`, `fsus.http`, `fsus.server.context` | Route mappers and runtime services for all V2 and V1-Fusion domains |

HTTP responses share the fixed AEDS, HTML, JavaScript and CSS media type strings. Each response owns any other media type, including an explicitly empty value.

## 2. Code & Resource Generation Pipelines

Two Python 3 zero-dependency generators produce checked-in C++23 modules (automatically invoked by `tools/build.py` if outputs are absent, and runnable standalone after source edits):

1. **Wire Protocol Generator (`python3 tools/generate_wire.py`)**:
   - Reads `contracts/wire.schema.json`.
   - Emits `src/wire/wire_generated.cppm` (`export module fsus.wire.generated`) containing compile-time `KnownFrameBits`, `FrameHeader`, descriptor-driven `FieldDesc` record codecs, and semantic validator declarations.
   - Never hand-edit `src/wire/wire_generated.cppm`.
2. **Embedded Resource Generator (`python3 tools/embed_resources.py`)**:
   - Embeds **16** repository files as `alignas(64)` static byte arrays into `src/base/resources.cppm` and `src/base/resources.cpp` (`export module fsus.resources`):
     - `sql/01-core.sql` (`sql_01_core`), `sql/02-authoring.sql` (`sql_02_authoring`), `sql/03-community.sql` (`sql_03_community`), `sql/04-operations.sql` (`sql_04_operations`), `sql/05-v1-fusion.sql` (`sql_05_v1_fusion`), `sql/optional/private-media-import-origin.sql` (`sql_opt_private_media_import_origin`)
     - `contracts/comment_v5.circuit.json` (`zk_comment_v5_circuit_json`), `contracts/site-locales.json` (`site_locales_json`), `contracts/public-navigation.json` (`public_navigation_json`), `contracts/search-lexicon.json` (`search_lexicon_json`), `contracts/search-sc-tc-map.json` (`search_sc_tc_map_json`)
     - `data/CaseFolding.txt` (`unicode17_case_folding_txt`), `data/pdf-render.py` (`pdf_render_py`), `data/linux-pdf-fonts.conf` (`linux_pdf_fonts_conf`), `data/default-sensitive-words.txt` (`default_sensitive_words_txt`), `data/default-ad-words.txt` (`default_ad_words_txt`)
   - Always rerun `python3 tools/embed_resources.py` after modifying any of those 16 files.

3. **Freestanding Browser PQC Wasm Generator (`python3 tools/build_wasm.py`)**:
   - Compiles freestanding zero-libc `wasm/pq_wasm.cpp` (`--target=wasm32 -O3 -flto -nostdlib -fuse-ld=wasm-ld`) into `web/contracts/pq-crypto.generated.ts`, embedding FIPS 202 (Keccak/SHAKE), FIPS 204 ML-DSA-65 (keygen/sign/verify + RFC 9881 SPKI parser), and FIPS 180-4 SHA-384 + batched SHA-384 PoW solver.
   - `python3 tools/build_wasm.py --check` verifies source & binary SHA-384 parity in `tools/test.py static`.

## 3. Build System (`tools/build.py`)

### Compiler Auto-Detection & Override Variables

`tools/build.py` probes in order:
1. Explicit `CLANGXX` and `STD_CPPM` (plus optional `LIBCXX_DIR`).
2. Homebrew LLVM on macOS (`/opt/homebrew/opt/llvm/...`, `/usr/local/opt/llvm/...`).
3. System Clang 20 then Clang 19 on Linux (`/usr/bin/clang++-20`, `/usr/bin/clang++-19` with `/usr/lib/llvm-{20,19}/share/libc++/v1/std.cppm`).

### Compilation Flags & Architecture Tuning

- Base flags: `-std=c++23 -O3 -fomit-frame-pointer` and warnings `-Wall -Wextra -Wpedantic -Wno-unused-parameter`.
- Linux adds `-stdlib=libc++ -pthread` (plus `-fexperimental-library` on Clang < 20 for `std::jthread`) and links with `lld` (`-fuse-ld=ld.lld-20|ld.lld-19|lld`) when ThinLTO is enabled.
- Target ISA flags:
  - Host-specific builds use `-mcpu=native` (ARM64) or `-march=native` (x86_64) by default.
  - Portable ARM64 builds use `-march=armv8-a+crc+crypto` (hardware AES, PMULL, SHA-256, CRC-32, NEON).
  - Portable x86_64 builds use `-march=x86-64 -msse4.2 -maes -mpclmul` (plus `-fno-plt` on Linux).
- ThinLTO (`-flto=thin`) is enabled by default for cross-module inlining across C++23 named modules. The build records the flags, toolchain paths and a digest of Clang’s resolved target in `build/flags.stamp`. Moving a native build cache between CPUs with different instruction sets invalidates stale modules, objects and binaries even when the literal flag stays `-march=native` or `-mcpu=native`.

### CLI Options for `tools/build.py`

| Flag | Effect |
| --- | --- |
| `--clean` | Deletes `build/` before building |
| `--pcm-only` | Precompiles `std.pcm` and all 39 `fsus.*.pcm` interfaces without linking |
| `--no-lto` | Disables `-flto=thin` for faster incremental local iteration |
| `--native` | Enables host-specific `-mcpu=native` / `-march=native` codegen |
| `--portable` | Selects the architecture baseline used by release archives |
| `--pgo-gen` | Compiles and links with `-fprofile-instr-generate` |
| `--pgo-use <PROFDATA>` | Compiles and links with `-fprofile-instr-use=<PROFDATA>` |
| `--targets <LIST>` | Comma-separated target groups to compile/link: `prod`, `native-tests`, `pg-tests`, `bench`, `all` (default `prod`) |
| `--native-tests` | Shorthand to add `native-tests` (`build/bin/fsusblog-test-native`) |
| `--pg-tests` | Shorthand to add `pg-tests` (`build/bin/fsusblog-test-pg`) |
| `--bench` | Shorthand to add `bench` (`build/bin/fsusblog-bench-native`, `build/bin/fsusblog-bench-pg`) |
| `-j <N>` / `--jobs <N>` | Parallel compilation worker count (default `clamp(cpu_count, 1, 8)`) |

### Output Artifacts (`build/bin/`)

- `build/bin/fsusblog-server` (`src/server_main/server_main.cpp`)
- `build/bin/fsusblog-cli` (`src/cli_worker/cli_main.cpp`)
- `build/bin/fsusblog-plugin-worker` (`src/cli_worker/plugin_worker_main.cpp`)
- `build/bin/fsusblog-test-native` (`tests/native/harness/`, `unit/`, `integration/`)
- `build/bin/fsusblog-test-pg` (`tests/native/pg/`)
- `build/bin/fsusblog-bench-native` (`tests/bench/native_microbench.cpp`)
- `build/bin/fsusblog-bench-pg` (`tests/bench/pg_explain_bench.cpp`)

Test and benchmark PCMs/objects compile under isolated `build/pcm_test/` and `build/obj_test/` directories so they never invalidate production `build/pcm/` caches. See [Testing and Benchmarks](../development/testing-and-benchmarks.md) for the unified `tools/test.py` runner.

## 4. Zero-Dependency Core Engine Highlights

- **Post-Quantum & Classical Cryptography (`fsus.secure_mem`, `fsus.drbg`, `fsus.crypto`, `fsus.pqc`, `fsus.pkcs11`, `fsus.keystore`, `fsus.tls`, `fsus.v1_crypto`)**: Hand-written ARM64 NEON/FEAT_SHA3/FEAT_SHA512 and x86_64 AVX2 assembly kernels (`src/core/asm/{arm64,x86_64}/*.S`) powering FIPS 202 Keccak-f[1600]/SHAKE, FIPS 203 ML-KEM-768, FIPS 204 ML-DSA-65 (with pre-expanded HFT NTT contexts), FIPS 205 SLH-DSA-SHAKE-192s, RFC 8452 AES-256-GCM-SIV (`EnvelopeV3`), hardware SHA-384/SHA-512 & SHA-256, hardware AES-128/256-GCM, SP 800-90A `AES-256-CTR_DRBG`, full-chain PQ-TLS 1.3 (`X25519MLKEM768` / `ML-KEM-768`), PKCS#11 v3.2 `dlopen` HSM, RFC 9106 Argon2id, and FIPS 140-3 startup POST/KAT self-tests.
- **Record encryption** on x86-64 combines AES-NI, PCLMULQDQ and SSSE3. AVX2 with VAES and VPCLMULQDQ handles eight blocks at a time starting at 128 bytes. AVX-512F, BW and DQ allow 16 parallel counters and four GHASH accumulators at 512 bytes. This path can use masked loads and stores for irregular authenticated tails. The x86 portable build targets SSE4.2, AES-NI and PCLMULQDQ and checks the optional vector extensions at runtime. ARM64 retains its AES and PMULL kernels. In-place opening authenticates before overwriting ciphertext.
- **Software cryptography** uses the existing 240-byte AES schedule. Four blocks share one bit-sliced round function. GCM combines the tag mask and the first three payload counters, reusing unconsumed bytes across TLS fragments. The GHASH and POLYVAL fallbacks share a carry-less product but use different bit orders and reductions. Serial POLYVAL skips the powers that only batched authentication needs. A target with just AES-NI or just PCLMULQDQ can still use that instruction family.
- **Compression & Checksums (`fsus.zip`, `fsus.aeds`)**: CRC-16/MODBUS uses ARM64 PMULL or x86_64 PCLMULQDQ from 16 bytes, with slice-by-8 on shorter inputs and unsupported targets. On x86_64 the compiler target selects 128-bit PCLMULQDQ or 256/512-bit VPCLMULQDQ for inputs of at least 192 bytes. The portable x86_64 build retains 128-bit instructions. CRC-32 uses ARM64 `__crc32d` + PMULL or x86_64 `pclmulqdq`. The module pair also implements NEON/SSSE3 Adler-32, thread-local hash-chain DEFLATE/INFLATE/Gzip/Zlib, and a deterministic ZIP reader/writer.
- **Sandboxed Interpreters (`fsus.js`, `fsus.lua`)**: Pure-std AST interpreters with strict statement/instruction, memory (8 MiB), recursion, and timeout limits and zero access to host I/O, network, clocks, or RNG.
- **Media & Text (`fsus.image`, `fsus.markdown`, `fsus.json`)**: Pure-std PNG/JPEG/static-VP8L-WebP decoding & metadata-stripped re-encoding, SIMD-accelerated safe Markdown rendering and text extraction, strict RFC 8259 JSON parser.
- **Public Search (`fsus.contracts`)**: Server ranking merges bounded Top-K results from immutable posting segments. Each segment records whether its document order follows publication time and article ID. Unfiltered latest queries with one indexed term can take only the first K live matches per ordered segment and use live document frequency for exact counts. Relevance ranking can count an ordered posting block without evaluating each score when its positive-IDF upper bound exactly equals the heap cutoff and its newest document cannot improve the heap. This retains the original Block-Max WAND count relation.
