import std;
import fsus.types;
import fsus.secure_mem;
import fsus.crypto;
import fsus.drbg;
import fsus.pqc;
import fsus.v1_crypto;
import fsus.zip;
import fsus.json;
import fsus.image;
import fsus.js;
import fsus.lua;
import fsus.redis;
import fsus.aeds;
import fsus.contracts;
import fsus.http;
import fsus.http.work;
import fsus.sys;
import fsus.tls;
import fsus.http2.frames;
import fsus.http2.connection;
import fsus.http2.hpack;
import fsus.http3.connection;
import fsus.quic.wire;
import fsus.quic.connection;
import fsus.markdown;
import fsus.test.http;

using namespace fsus;

namespace {

// Vary the start within a cache line and verify unaligned tails separately
// from timing. Keep enough calls together to amortize the clock read.
void run_crc16_benchmarks() {
    std::vector<std::uint8_t> input(4 * 1024 * 1024 + 64);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<std::uint8_t>(i * 37 + (i >> 8));
    const std::span<const std::uint8_t> bytes(input);
    for (const std::size_t size : {16, 31, 63, 64, 79, 128, 255, 256, 471, 512, 1536, 4096, 65536, 1048576, 4194304}) {
        const auto sample = bytes.subspan(3, size);
        if (wire::Aeds::crc16(sample) != wire::detail::crc16_scalar(sample, wire::header::CrcInitial)) {
            throw std::runtime_error("CRC-16 measurement failed scalar cross-check");
        }
        const auto count = 64 * 1024 * 1024 / size;
        std::uint32_t sum = 0;
        const auto start = monotonic_ns();
        for (std::size_t i = 0; i < count; ++i) {
            sum += wire::Aeds::crc16(bytes.subspan(i & 63, size));
        }
        const auto ns = static_cast<double>(monotonic_ns() - start) / count;
        std::cout << std::format("CRC16 bytes={} n={} {:.2f} ns/op {:.1f} MiB/s sum={}\n",
            size, count, ns, 1e9 * size / (ns * 1048576.0), sum);
    }
}

// Encode and validate a whole frame. The payload is opaque to this layer.
// Compare one contiguous source, two sources, and equivalent field writers.
void run_aeds_benchmarks() {
    constexpr auto type = wire::FrameType::ArticleDetail;
    std::vector<std::uint8_t> source(wire::limits::MaxPayloadBytes + 64);
    for (std::size_t i = 0; i < source.size(); ++i) source[i] = static_cast<std::uint8_t>(i * 41 + (i >> 7));
    const std::span<const std::uint8_t> bytes(source);
    for (const std::size_t size : {64, 496, 512, 1536, 16384, 65536, 1048576, 4194304}) {
        const auto count = std::clamp<std::size_t>((32 * 1024 * 1024) / size, 128, 32768);
        auto measure = [&](std::string_view mode, auto encode) {
            const auto expected = wire::Aeds::encode(type, bytes.first(size));
            if (encode(bytes.first(size)) != expected) throw std::runtime_error("AEDS framing bytes differ");
            std::vector<std::uint64_t> times(count);
            std::uint32_t sum = 0;
            const auto start = monotonic_ns();
            for (std::size_t i = 0; i < count; ++i) {
                const auto payload = bytes.subspan(i & 63, size);
                const auto before = monotonic_ns();
                {
                    auto frame = encode(payload);
                    const auto decoded = wire::Aeds::decode(frame, type);
                    if (decoded.size() != size || decoded.back() != payload.back()) {
                        throw std::runtime_error("AEDS round-trip mismatch");
                    }
                    sum += (frame[wire::header::CrcOffset] | (frame[wire::header::CrcOffset + 1] << 8));
                }
                times[i] = monotonic_ns() - before;
            }
            const auto elapsed = monotonic_ns() - start;
            std::ranges::sort(times);
            std::cout << std::format("AEDS {} bytes={} n={} {:.0f} frames/s p50={} p95={} p99={} ns sum={}\n",
                mode, size, count, 1e9 * count / elapsed, times[count / 2], times[count * 95 / 100],
                times[count * 99 / 100], sum);
        };
        measure("one", [=](auto data) { return wire::Aeds::encode(type, data); });
        measure("split", [=](auto data) { return wire::Aeds::encode(type, data.first(16), data.subspan(16)); });
        measure("copy", [=](auto data) {
            wire::Writer w;
            w.fixed_bytes(data.first(16)).fixed_bytes(data.subspan(16));
            return wire::Aeds::encode(type, w.written());
        });
        measure("seal", [=](auto data) {
            auto w = wire::Writer::for_aeds_frame();
            w.fixed_bytes(data.first(16)).fixed_bytes(data.subspan(16));
            return wire::Aeds::seal_writer(std::move(w), type);
        });
    }
}

// No DNS, process startup, certificate generation, or handshakes in the timed region.
// Measure a single outstanding request, including client crypto and response validation.
void run_transport_benchmarks() {
    const std::array<std::string_view, 1> names{"localhost"};
    auto identity = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    http::Router router;
    const auto body = std::make_shared<std::vector<std::uint8_t>>(48 * 1024);
    for (std::size_t i = 0; i < body->size(); ++i) (*body)[i] = static_cast<std::uint8_t>(i * 59 + i / 431);
    router.add(http::Method::Get, "/blob/{size:int}", [body](const http::Request& request) {
        const auto size = request.route_i32("size").value_or(0);
        if (size != 1536 && size != 48 * 1024) return http::Response::text("Bad size", 400);
        return http::Response::aeds_shared(body, std::span(*body).first(size));
    }, {.rate_policy = http::RatePolicy::Query, .nonblocking_fast_path = true});
    http::RequestPipelineConfig cfg;
    cfg.enable_http2 = true;
    cfg.enable_tcp_tls = true;
    cfg.tls_pq_only = true;
    cfg.tls_identity = identity;
    cfg.query_rate_per_sec = 1'000'000;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);
    for (const bool h2 : {false, true}) {
        const std::string protocol = h2 ? "h2" : "http/1.1";
        test::LoopbackTlsClient client(server.bound_port(), identity->cert_chain_der.front(), protocol);
        http2::hpack::Decoder decoder;
        std::vector<http2::hpack::Header> headers;
        std::uint32_t stream = 1;
        if (h2) {
            std::vector<std::uint8_t> preface(http2::ClientPreface.begin(), http2::ClientPreface.end());
            // Empty SETTINGS and enough connection credit for both runs. Each stream uses < 65535 bytes.
            preface.insert(preface.end(), {0,0,0,4,0,0,0,0,0, 0,0,4,8,0,0,0,0,0, 0x20,0,0,0});
            client.send(preface);
        }
        for (const std::size_t bytes : {1536, 48 * 1024}) {
            const auto path = std::format("/blob/{}", bytes);
            const auto expected = std::span<const std::uint8_t>(*body).first(bytes);
            const auto get = std::format("GET {} HTTP/1.1\r\nHost: localhost\r\n\r\n", path);
            std::vector<std::uint8_t> req(get.begin(), get.end());
            if (h2) {
                req.resize(http2::FrameHeaderSize);
                // Indexed GET and https, literal :authority and :path with static names.
                req.insert(req.end(), {0x82, 0x87, 1, 9, 'l','o','c','a','l','h','o','s','t', 4,
                                       static_cast<std::uint8_t>(path.size())});
                req.insert(req.end(), path.begin(), path.end());
            }
            const auto get_one = [&] {
                client.plain.clear();
                if (h2 && !http2::write_frame_header(std::span(req).first<9>(), req.size() - 9, 1, 5, stream))
                    throw std::runtime_error("Invalid benchmark stream");
                client.send(req);
                if (!h2) {
                    for (;;) {
                        client.receive();
                        const std::string_view response(reinterpret_cast<const char*>(client.plain.data()), client.plain.size());
                        const auto sep = response.find("\r\n\r\n");
                        if (sep == response.npos || response.size() < sep + 4 + bytes) continue;
                        if (!response.starts_with("HTTP/1.1 200 ") || !std::ranges::equal(
                            std::span(client.plain).subspan(sep + 4), expected)) throw std::runtime_error("Bad HTTP/1.1 response");
                        return;
                    }
                }
                bool ok = false;
                std::size_t cursor = 0, received = 0;
                for (;;) {
                    http2::FrameView frame;
                    const auto state = http2::read_frame(std::span(client.plain).subspan(cursor),
                                                         http2::DefaultMaxFramePayload, frame);
                    if (state == http2::FrameState::Incomplete) {
                        client.receive();
                        continue;
                    }
                    if (state != http2::FrameState::Ready) throw std::runtime_error("Bad HTTP/2 frame");
                    cursor += frame.wire_size();
                    if (frame.type == 4) {
                        if (!(frame.flags & 1)) client.send(std::array<std::uint8_t, 9>{0,0,0,4,1,0,0,0,0});
                        continue;
                    }
                    if (frame.type == 8) continue;
                    if (frame.stream_id != stream) throw std::runtime_error("Wrong HTTP/2 stream");
                    if (frame.type == 1) {
                        ok = decoder.decode(frame.payload, headers) == http2::hpack::DecodeStatus::Ok &&
                             !headers.empty() && headers[0].name == ":status" && headers[0].value == "200";
                        if (!ok || (frame.flags & 1)) throw std::runtime_error("Bad HTTP/2 status");
                        continue;
                    }
                    if (!ok || frame.type != 0 || frame.payload.size() > bytes - received ||
                        !std::ranges::equal(frame.payload, expected.subspan(received, frame.payload.size())))
                        throw std::runtime_error("Bad HTTP/2 DATA");
                    received += frame.payload.size();
                    if (frame.flags & 1) {
                        if (received != bytes || cursor != client.plain.size()) throw std::runtime_error("Bad HTTP/2 length");
                        stream += 2;
                        return;
                    }
                }
            };
            for (int i = 0; i < 128; ++i) get_one();
            std::vector<std::int64_t> samples(4096);
            const auto start = monotonic_ns();
            for (auto& sample : samples) {
                const auto issue = monotonic_ns();
                get_one();
                sample = monotonic_ns() - issue;
            }
            const auto elapsed = monotonic_ns() - start;
            std::ranges::sort(samples);
            std::cout << std::format("TLS {} {} B n={} {:.0f} req/s p50={:.2f} us p99={:.2f} us\n",
                protocol, bytes, samples.size(), 1e9 * samples.size() / elapsed,
                samples[samples.size() / 2] / 1e3, samples[samples.size() * 99 / 100] / 1e3);
        }
    }
    server.stop();
}

// Measure complete batches. Check the body of every response, including its
// position in the batch. Never infer response boundaries from TCP/TLS reads.
void run_http1_benchmarks() {
    constexpr std::size_t page = 1536, max_depth = 16, max_upload = 2 * 1024 * 1024;
    const std::array<std::string_view, 1> names{"localhost"};
    auto identity = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    auto data = std::make_shared<std::vector<std::uint8_t>>(max_upload);
    for (std::size_t i = 0; i < data->size(); ++i) (*data)[i] = static_cast<std::uint8_t>(i * 59 + i / 431);
    http::Router router;
    router.add(http::Method::Get, "/page/{id:int}", [data](const http::Request& req) {
        const auto id = static_cast<std::size_t>(req.route_i32("id").value_or(-1));
        if (id >= max_depth || !req.on_reactor_thread) return http::Response::text("Invalid page", 400);
        return http::Response::aeds_shared(data, std::span(*data).subspan(id * page, page));
    }, {.rate_policy = http::RatePolicy::Query, .nonblocking_fast_path = true});
    router.add(http::Method::Post, "/upload/{bytes:int}", [data](const http::Request& req) {
        const auto size = static_cast<std::size_t>(req.route_i32("bytes").value_or(-1));
        if (size > data->size() || req.on_reactor_thread ||
            !std::ranges::equal(req.body, std::span(*data).first(size))) return http::Response::text("Bad upload", 400);
        return http::Response::text("ok");
    }, {.rate_policy = http::RatePolicy::Query});

    for (const bool encrypted : {false, true}) {
        http::RequestPipelineConfig cfg;
        cfg.enable_tcp_tls = encrypted;
        cfg.tls_pq_only = true;
        cfg.tls_identity = identity;
        cfg.work_threads = 2;
        cfg.query_rate_per_sec = 2'000'000;
        http::HttpServer server(router, std::move(cfg));
        server.bind_and_start("127.0.0.1", 0, 1);
        std::optional<test::LoopbackTlsClient> tls_client;
        std::optional<sys::BlockingSocket> tcp;
        if (encrypted) tls_client.emplace(server.bound_port(), identity->cert_chain_der.front(), "http/1.1");
        else tcp.emplace(sys::BlockingSocket::connect_tcp("127.0.0.1", server.bound_port(), 5000));
        std::array<std::uint8_t, 64 * 1024> buffer;
        std::vector<std::uint8_t> received;
        auto& plain = encrypted ? tls_client->plain : received;
        plain.reserve(buffer.size());
        struct Case { std::size_t depth, upload, batches; };
        for (const auto [depth, upload, batches] :
             {Case{1, 0, 4096}, Case{max_depth, 0, 2048}, Case{1, 65536, 1024}, Case{1, max_upload, 128}}) {
            std::string wire;
            if (upload) {
                wire = std::format("POST /upload/{} HTTP/1.1\r\nHost: localhost\r\nOrigin: {}://localhost\r\n"
                                   "Content-Type: application/octet-stream\r\nContent-Length: {}\r\n\r\n",
                                   upload, encrypted ? "https" : "http", upload);
                wire.append(reinterpret_cast<const char*>(data->data()), upload);
            } else {
                for (std::size_t i = 0; i < depth; ++i)
                    wire += std::format("GET /page/{} HTTP/1.1\r\nHost: localhost\r\n"
                        "User-Agent: FsusBlog loopback benchmark\r\nAccept: application/octet-stream\r\n"
                        "Accept-Encoding: gzip, deflate, br\r\nAccept-Language: en-US,en;q=0.9\r\n"
                        "Sec-Fetch-Site: same-origin\r\nConnection: keep-alive\r\n\r\n", i);
            }
            const auto length = std::format("\r\nContent-Length: {}\r\n", upload ? 2 : page);
            auto exchange = [&] {
                plain.clear();
                if (encrypted) tls_client->send(as_bytes(wire));
                else tcp->write_all(as_bytes(wire));
                std::size_t pos = 0;
                for (std::size_t i = 0; i < depth; ++i) {
                    const auto expected = upload ? as_bytes("ok") : std::span<const std::uint8_t>(*data).subspan(i * page, page);
                    for (;;) {
                        if (pos < plain.size()) {
                            const std::string_view response(reinterpret_cast<const char*>(plain.data() + pos), plain.size() - pos);
                            const auto end = response.find("\r\n\r\n");
                            if (end != response.npos) {
                                if (!response.starts_with("HTTP/1.1 200 ") || !response.substr(0, end + 2).contains(length))
                                    throw std::runtime_error("Bad HTTP/1.1 status or length");
                                if (response.size() >= end + 4 + expected.size()) {
                                    pos += end + 4;
                                    if (!std::ranges::equal(std::span(plain).subspan(pos, expected.size()), expected))
                                        throw std::runtime_error("Bad HTTP/1.1 response order or body");
                                    pos += expected.size();
                                    break;
                                }
                            }
                        }
                        if (plain.size() >= buffer.size()) throw std::runtime_error("Oversize HTTP/1.1 batch");
                        if (encrypted) tls_client->receive();
                        else {
                            const auto n = tcp->read_some(buffer);
                            if (!n) throw std::runtime_error("Short HTTP/1.1 batch");
                            plain.insert(plain.end(), buffer.begin(), buffer.begin() + n);
                        }
                    }
                }
                if (pos != plain.size()) throw std::runtime_error("Unexpected HTTP/1.1 batch suffix");
            };
            for (std::size_t i = 0; i < batches / 16; ++i) exchange();
            std::vector<std::int64_t> samples(batches);
            const auto start = monotonic_ns();
            for (auto& sample : samples) {
                const auto issue = monotonic_ns();
                exchange();
                sample = monotonic_ns() - issue;
            }
            const auto elapsed = monotonic_ns() - start;
            std::ranges::sort(samples);
            std::cout << std::format("H1 {} depth={} upload={} batches={} {:.0f} req/s batch p50={:.2f} us p99={:.2f} us\n",
                encrypted ? "tls" : "tcp", depth, upload, batches, 1e9 * batches * depth / elapsed,
                samples[batches / 2] / 1e3, samples[batches * 99 / 100] / 1e3);
        }
        server.stop();
    }
}

// Isolate DATA framing, body growth and flow control from sockets and TLS.
void run_h2_upload_benchmarks() {
    constexpr std::size_t bytes = 2 * 1024 * 1024;
    std::vector<std::uint8_t> body(bytes);
    for (std::size_t i = 0; i < bytes; ++i) body[i] = static_cast<std::uint8_t>(i * 31 + i / 1231);
    // Static POST, http, /, then literal :authority and content-length.
    std::vector<std::uint8_t> headers{0x83, 0x86, 0x84, 1, 1, 'x', 15, 13};
    const auto length = std::to_string(bytes);
    headers.push_back(static_cast<std::uint8_t>(length.size()));
    headers.insert(headers.end(), length.begin(), length.end());
    for (const std::size_t chunk : {1024, 16384}) {
        http2::Connection conn;
        std::uint32_t stream = 1;
        unsigned dispatched = 0, replies = 0;
        const auto sink = [&](auto header, auto, const http2::Connection::Owner&) {
            if (header[3] == 1 && (header[4] & 1)) ++replies;
            return header[3] != 3 && header[3] != 7;
        };
        const auto dispatch = [&](std::uint32_t id, http::Request& req) -> std::optional<http::Response> {
            if (id != stream || req.method != http::Method::Post || !std::ranges::equal(req.body, body))
                throw std::runtime_error("Invalid HTTP/2 upload");
            ++dispatched;
            return http::Response::text("", 204);
        };
        if (!conn.begin(sink) || !conn.accept({{}, 0, 4, 0}, sink, dispatch))
            throw std::runtime_error("Bad upload settings");
        auto upload = [&] {
            if (!conn.accept({headers, stream, 1, 4}, sink, dispatch))
                throw std::runtime_error("Bad upload headers");
            for (std::size_t pos = 0; pos < bytes; pos += chunk) {
                const auto flags = static_cast<std::uint8_t>(pos + chunk == bytes);
                if (!conn.accept({std::span(body).subspan(pos, chunk), stream, 0, flags}, sink, dispatch))
                    throw std::runtime_error("Bad upload DATA");
            }
            if (dispatched != stream / 2 + 1 || replies != dispatched)
                throw std::runtime_error("Incomplete HTTP/2 upload");
            stream += 2;
        };
        for (int i = 0; i < 4; ++i) upload();
        std::array<std::int64_t, 64> samples;
        const auto start = monotonic_ns();
        for (auto& sample : samples) {
            const auto issue = monotonic_ns();
            upload();
            sample = monotonic_ns() - issue;
        }
        const auto elapsed = monotonic_ns() - start;
        std::ranges::sort(samples);
        std::cout << std::format("H2 upload={} chunk={} n={} {:.1f} MiB/s p50={:.2f} us p95={:.2f} us\n",
            bytes, chunk, samples.size(), 1e9 * bytes * samples.size() / (elapsed * 1048576.0),
            samples[samples.size() / 2] / 1e3, samples[samples.size() * 95 / 100] / 1e3);
    }
}

// Keep a latency-sensitive TLS client on the reactor that is also serving
// full-speed multi-megabyte downloads. Validate every byte on both sockets.
void run_tls_fairness_benchmarks() {
    constexpr std::size_t bulk_mib = 4, downloads = 32, probe_size = 1536;
    const std::array<std::string_view, 1> names{"localhost"};
    auto identity = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    const auto body = std::make_shared<std::vector<std::uint8_t>>(bulk_mib * 1024 * 1024);
    for (std::size_t i = 0; i < body->size(); ++i) (*body)[i] = static_cast<std::uint8_t>(i * 59 + i / 431);
    http::Router router;
    router.add(http::Method::Get, "/bulk", [body](const http::Request&) {
        return http::Response::aeds_shared(body, *body);
    }, {.nonblocking_fast_path = true});
    router.add(http::Method::Get, "/probe", [body](const http::Request&) {
        return http::Response::aeds_shared(body, std::span(*body).first(probe_size));
    }, {.nonblocking_fast_path = true});
    http::RequestPipelineConfig cfg;
    cfg.enable_tcp_tls = true;
    cfg.tls_pq_only = true;
    cfg.tls_identity = identity;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);
    test::LoopbackTlsClient bulk(server.bound_port(), identity->cert_chain_der.front(), "http/1.1");
    test::LoopbackTlsClient probe(server.bound_port(), identity->cert_chain_der.front(), "http/1.1");
    bulk.plain.reserve(body->size() + 8192);
    probe.plain.reserve(probe_size + 8192);
    auto exchange = [&](test::LoopbackTlsClient& client, std::string_view request, std::size_t size) {
        client.plain.clear();
        client.send(as_bytes(request));
        do {
            client.receive();
            if (client.plain.size() < size) continue;
            const std::string_view wire(reinterpret_cast<const char*>(client.plain.data()), client.plain.size());
            const auto sep = wire.find("\r\n\r\n");
            if (sep == wire.npos || wire.size() < sep + 4 + size) continue;
            if (wire.starts_with("HTTP/1.1 200 ") &&
                std::ranges::equal(as_bytes(wire.substr(sep + 4)), std::span(*body).first(size))) return;
            break;
        } while (client.plain.size() < size + 8192);
        throw std::runtime_error("Incorrect TLS fairness response");
    };
    const auto transfer = [&] { exchange(bulk, "GET /bulk HTTP/1.1\r\nHost: localhost\r\n\r\n", body->size()); };
    const auto ping = [&] { exchange(probe, "GET /probe HTTP/1.1\r\nHost: localhost\r\n\r\n", probe_size); };
    transfer();
    const auto solo_begin = monotonic_ns();
    for (std::size_t i = 0; i < downloads; ++i) transfer();
    const auto solo_elapsed = monotonic_ns() - solo_begin;
    for (int i = 0; i < 64; ++i) ping();
    std::vector<std::int64_t> samples;
    samples.reserve(16384);
    std::atomic<bool> done{false};
    std::int64_t elapsed = 0;
    std::exception_ptr error;
    std::latch start(2);
    std::jthread download([&] {
        start.arrive_and_wait();
        const auto begin = monotonic_ns();
        try {
            for (std::size_t i = 0; i < downloads; ++i) transfer();
        } catch (...) {
            error = std::current_exception();
        }
        elapsed = monotonic_ns() - begin;
        done.store(true, std::memory_order_release);
    });
    start.arrive_and_wait();
    while (!done.load(std::memory_order_acquire)) {
        const auto begin = monotonic_ns();
        ping();
        samples.push_back(monotonic_ns() - begin);
    }
    download.join();
    if (error) std::rethrow_exception(error);
    if (samples.empty()) throw std::runtime_error("No overlapping TLS probes");
    std::ranges::sort(samples);
    std::cout << std::format("TLS solo {:.1f} MiB/s, mixed probe rate {:.0f} req/s\n",
        1e9 * (bulk_mib * downloads) / solo_elapsed, 1e9 * samples.size() / elapsed);
    std::cout << std::format("TLS mixed {}x{} MiB {:.1f} MiB/s probes={} p50={:.2f} us p99={:.2f} us\n",
        downloads, bulk_mib, 1e9 * (bulk_mib * downloads) / elapsed, samples.size(),
        samples[samples.size() / 2] / 1e3, samples[samples.size() * 99 / 100] / 1e3);
    server.stop();
}

// One in-flight HTTP/1.1 request per socket. Each request crosses the reactor,
// general worker pool and reactor completion queue with a distinct sequence ID.
// Time from the first enqueue attempt to callback entry, independently of
// transport. Each producer waits for its own batch and records backpressure.
void run_worker_queue_benchmarks() {
    struct Scenario { std::size_t producers, batch, rounds; };
    struct alignas(kCacheLine) Producer {
        std::atomic<std::size_t> pending{0};
        std::binary_semaphore done{0};
        std::size_t retries = 0;
    };
    for (const auto [producers, batch, rounds] : {Scenario{1, 1, 8192}, Scenario{1, 16, 2048}, Scenario{4, 32, 1024}}) {
        const auto count = producers * batch * rounds;
        std::vector<std::atomic<std::int64_t>> delays(count);
        std::vector<Producer> state(producers);
        std::atomic<bool> failed{false};
        http::work::Pool pool(256);
        pool.start(4);
        std::latch ready(producers), go(1);
        std::vector<std::jthread> threads;
        for (std::size_t p = 0; p < producers; ++p) {
            threads.emplace_back([&, p] {
                auto& owner = state[p];
                ready.count_down();
                go.wait();
                for (std::size_t r = 0; r < rounds; ++r) {
                    owner.pending.store(batch, std::memory_order_relaxed);
                    for (std::size_t i = 0; i < batch; ++i) {
                        const auto idx = (p * rounds + r) * batch + i;
                        const auto submitted = monotonic_ns();
                        auto work = [&, submitted, idx] {
                            const auto ns = monotonic_ns() - submitted;
                            if (delays[idx].exchange(ns + 1, std::memory_order_relaxed) != 0) {
                                failed.store(true);
                                return;
                            }
                            if (owner.pending.fetch_sub(1, std::memory_order_relaxed) == 1) owner.done.release();
                        };
                        while (!pool.enqueue_inline(work)) {
                            if (monotonic_ns() - submitted > 5'000'000'000LL) {
                                failed.store(true);
                                return;
                            }
                            ++owner.retries;
                            std::this_thread::yield();
                        }
                    }
                    if (!owner.done.try_acquire_for(std::chrono::seconds(5))) {
                        failed.store(true);
                        return;
                    }
                }
            });
        }
        ready.wait();
        const auto start = monotonic_ns();
        go.count_down();
        threads.clear();
        const auto elapsed = monotonic_ns() - start;
        pool.close(true);
        pool.join();
        if (failed.load() || pool.approx_depth()) throw std::runtime_error("Worker queue delivery failed");
        std::vector<std::int64_t> samples;
        samples.reserve(count);
        for (const auto& delay : delays) {
            const auto ns = delay.load(std::memory_order_relaxed) - 1;
            if (ns < 0) throw std::runtime_error("Missing worker queue sample");
            samples.push_back(ns);
        }
        std::size_t retries = 0;
        for (const auto& owner : state) retries += owner.retries;
        std::ranges::sort(samples);
        std::cout << std::format("Queue workers=4 producers={} batch={} n={} {:.0f} tasks/s p50={} p95={} p99={} ns retries={}\n",
            producers, batch, count, count * 1e9 / elapsed, samples[count / 2], samples[count * 95 / 100],
            samples[count * 99 / 100], retries);
    }
}

template<bool Idle>
void run_handoff_benchmarks() {
    http::Router router;
    router.add(http::Method::Get, "/handoff/{id:int}", [](const http::Request& request) {
        if (request.on_reactor_thread) throw std::runtime_error("Expected worker handoff");
        return http::Response::text(std::to_string(request.route_i32("id").value_or(-1)));
    }, {.rate_policy = http::RatePolicy::Query, .nonblocking_fast_path = false});
    http::RequestPipelineConfig cfg;
    if constexpr (!Idle) cfg.work_threads = 4;
    cfg.query_rate_per_sec = 1'000'000;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 2);

    constexpr std::size_t warm = 128, count = Idle ? 1024 : 4096;
    for (const std::size_t concurrency : {1, 8}) {
        if (Idle && concurrency != 1) break;
        const auto before = server.stats().worker_pool_total;
        std::vector<std::int64_t> samples(count * concurrency);
        std::vector<std::exception_ptr> errors(concurrency);
        std::vector<std::jthread> clients;
        std::latch ready(concurrency), go(1);
        for (std::size_t i = 0; i < concurrency; ++i) {
            clients.emplace_back([&, i] {
                bool ready_sent = false;
                try {
                    auto socket = sys::BlockingSocket::connect_tcp("127.0.0.1", server.bound_port(), 5000);
                    auto exchange = [&](std::size_t number) {
                        const auto expected = std::to_string(100000 + i * (count + warm) + number);
                        const auto request = std::format("GET /handoff/{} HTTP/1.1\r\nHost: localhost\r\n\r\n", expected);
                        std::array<std::uint8_t, 4096> response;
                        socket.write_all(as_bytes(request));
                        std::size_t used = 0;
                        while (used < response.size()) {
                            const auto got = socket.read_some(std::span(response).subspan(used));
                            if (!got) break;
                            used += got;
                            std::string_view wire(reinterpret_cast<const char*>(response.data()), used);
                            const auto sep = wire.find("\r\n\r\n");
                            if (sep == wire.npos || used < sep + 4 + expected.size()) continue;
                            if (wire.starts_with("HTTP/1.1 200 ") && wire.substr(sep + 4) == expected) return;
                            break;
                        }
                        throw std::runtime_error("Incorrect worker response");
                    };
                    for (std::size_t n = 0; n < warm; ++n) exchange(n);
                    ready_sent = true;
                    ready.count_down();
                    go.wait();
                    for (std::size_t n = 0; n < count; ++n) {
                        // Let the general lane park between requests. Keep this
                        // delay out of the round trip, but include it in wall time.
                        if constexpr (Idle) std::this_thread::sleep_for(std::chrono::microseconds(500));
                        const auto start = monotonic_ns();
                        exchange(n + warm);
                        samples[i * count + n] = monotonic_ns() - start;
                    }
                } catch (...) {
                    errors[i] = std::current_exception();
                    if (!ready_sent) ready.count_down();
                }
            });
        }
        ready.wait();
        const auto start = monotonic_ns();
        go.count_down();
        clients.clear();
        const auto elapsed = monotonic_ns() - start;
        for (const auto& error : errors) if (error) std::rethrow_exception(error);
        if (server.stats().worker_pool_total - before != (warm + count) * concurrency)
            throw std::runtime_error("Missing worker handoff");
        std::ranges::sort(samples);
        std::cout << std::format("HTTP/1.1 workers={} clients={} n={} {:.0f} req/s p50={:.2f} us p99={:.2f} us\n",
            Idle ? "auto" : "4", concurrency, samples.size(), 1e9 * samples.size() / elapsed,
            samples[samples.size() / 2] / 1e3, samples[samples.size() * 99 / 100] / 1e3);
    }
    server.stop();
}

// Many small writes share one ACK and one event drain. Include both ends
// of the stream lookup and completion paths in each measured batch.
void run_quic_multiplex(quic::QuicConnection& client, quic::QuicConnection& server, auto&& exchange) {
    constexpr std::size_t streams = 64, bytes = 16, rounds = 4096;
    std::array<std::uint64_t, streams> ids;
    std::array<std::vector<std::uint8_t>, streams> out;
    std::vector<std::uint8_t> input(streams * bytes * rounds);
    for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<std::uint8_t>(i / 137 + i * 13);
    for (std::size_t i = 0; i < streams; ++i) {
        ids[i] = client.open_local_bidi_stream().value();
        out[i].reserve(rounds * bytes);
    }
    std::vector<quic::QuicStreamEvent> events;
    std::vector<double> samples(rounds);
    const auto before = server.stats();
    const auto begin = std::chrono::steady_clock::now();
    for (std::size_t n = 0; n < rounds; ++n) {
        const auto start = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < streams; ++i) {
            const auto data = std::span(input).subspan((i * rounds + n) * bytes, bytes);
            if (client.write_stream(ids[i], data, n + 1 == rounds) != bytes)
                throw std::runtime_error("QUIC multiplex write stalled");
        }
        exchange();
        server.drain_stream_events_into(events);
        if (events.size() != streams) throw std::runtime_error("QUIC missing stream events");
        for (const auto& event : events) {
            const auto i = event.stream_id >> 2;
            bool fin = false;
            if (i >= streams || event.stream_id != ids[i] || !event.readable ||
                server.read_stream(ids[i], out[i], bytes, fin) != bytes || fin != (n + 1 == rounds) || event.fin != fin)
                throw std::runtime_error("QUIC multiplex delivery failed");
        }
        samples[n] = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    }
    const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    const auto after = server.stats();
    for (std::size_t i = 0; i < streams; ++i) {
        if (!std::ranges::equal(out[i], std::span(input).subspan(i * rounds * bytes, rounds * bytes)))
            throw std::runtime_error("QUIC multiplex stream corruption");
    }
    std::ranges::sort(samples);
    std::cout << std::format("  QUIC mux streams={} bytes={} batches={} {:.0f} writes/s batch p50={:.2f} us p99={:.2f} us rx={} tx={}\n",
        streams, bytes, rounds, streams * rounds / elapsed, samples[rounds / 2], samples[rounds * 99 / 100],
        after.packets_in - before.packets_in, after.packets_out - before.packets_out);
}

// Exercise both endpoints of a persistent encrypted stream without socket or scheduler noise.
// One-byte sends stress sparse ACK history. Full packets stress the bulk data and credit paths.
void run_quic_benchmarks(bool reorder = false) {
    using namespace quic;
    const auto identity = std::make_shared<crypto::TlsIdentity>(
        crypto::generate_self_signed_p256_identity("localhost"));
    const auto client_id = ConnectionId::from_span(as_bytes("client01")).value();
    const auto initial = ConnectionId::from_span(as_bytes("initial1")).value();
    const auto server_id = ConnectionId::from_span(as_bytes("server01")).value();
    for (const std::size_t bytes : {1, 1200, 16 * 1200, 0}) {
        if ((bytes > 1200) != reorder) continue;
        std::int64_t now = 1'000'000'000;
        QuicConnectionConfig cfg{};
        cfg.role = QuicRole::Client;
        QuicConnection client(cfg, client_id, initial, now);
        cfg.role = QuicRole::Server;
        cfg.tls_identity = identity;
        QuicConnection server(cfg, server_id, initial, client_id, now);
        std::array<std::array<std::uint8_t, MaxUdpDatagramBytes>, 16> packets;
        std::array<std::size_t, 16> lengths;
        std::size_t reversed = 0;
        const auto deliver = [&](QuicConnection& src, QuicConnection& dst) {
            std::size_t count = 0;
            const auto slot = [&]() noexcept { return std::span<std::uint8_t>(packets[count]); };
            const auto receive = [&](std::size_t index, std::size_t len) {
                if (!dst.on_datagram_inplace(std::span(packets[index]).first(len), now))
                    throw std::runtime_error("QUIC benchmark peer rejected a packet");
                return true;
            };
            const auto send = [&](std::size_t len) {
                if (!reorder || &src != &client || !client.is_established()) return receive(0, len);
                lengths[count++] = len;
                return true;
            };
            src.poll_transmit_direct(now, slot, send, packets.size());
            if (count > 1) ++reversed;
            while (count) {
                --count;
                receive(count, lengths[count]);
            }
        };
        const auto exchange = [&]() {
            client.on_timeout(now);
            server.on_timeout(now);
            deliver(client, server);
            now += 100'000;
            deliver(server, client);
            now += 100'000;
        };
        for (int i = 0; i < 16; ++i) {
            exchange();
            now += 5'000'000;
        }
        if (!client.is_established() || !server.is_established()) throw std::runtime_error("QUIC handshake");
        if (bytes == 0) {
            run_quic_multiplex(client, server, exchange);
            continue;
        }
        const auto stream = client.open_local_bidi_stream().value();
        const std::size_t rounds = reorder ? 2048 : (bytes == 1 ? 65536 : 16384);
        std::vector<std::uint8_t> input(rounds * bytes);
        for (std::size_t i = 0; i < input.size(); ++i) input[i] = static_cast<std::uint8_t>(i * 13 + i / 277);
        std::vector<std::uint8_t> output;
        output.reserve(input.size());
        bool fin = false;
        const auto before = server.stats();
        const auto begin = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < rounds; ++i) {
            if (client.write_stream(stream, std::span(input).subspan(i * bytes, bytes), i + 1 == rounds) != bytes) {
                throw std::runtime_error("QUIC stream stalled");
            }
            const auto end = (i + 1) * bytes;
            for (unsigned turn = 0; output.size() < end && turn < (reorder ? 256u : 1u); ++turn) {
                exchange();
                (void)server.read_stream(stream, output, end - output.size(), fin);
            }
            if (output.size() != end || fin != (i + 1 == rounds)) throw std::runtime_error("QUIC stream truncated");
        }
        const auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        if (output != input || (reorder && reversed < rounds)) throw std::runtime_error("QUIC stream corruption or missing reorder");
        const auto after = server.stats();
        std::cout << std::format("  QUIC {} B n={} {:.0f} writes/s {:.2f} MiB/s rx={} tx={}\n",
            bytes, rounds, rounds / elapsed, input.size() / (1048576.0 * elapsed),
            after.packets_in - before.packets_in, after.packets_out - before.packets_out);
    }
}

// Real UDP loopback through the production HTTP/3 reactor. The client waits
// for socket readiness or recovery deadlines instead of spinning between sends.
enum class UdpWorkload { Download, UploadPlain, UploadSegmented };

void run_http3_udp_benchmarks(UdpWorkload mode) {
    using namespace quic;
    constexpr std::size_t depth_limit = 16, bulk = 48 * 1024;
    const bool uploading = mode != UdpWorkload::Download;
    auto content = std::make_shared<std::vector<std::uint8_t>>(uploading ? 2 * 1024 * 1024 : bulk + depth_limit);
    for (std::size_t i = 0; i < content->size(); ++i) (*content)[i] = static_cast<std::uint8_t>(i * 13 + i / 191);
    http::Router router;
    router.add(http::Method::Get, "/udp/{offset:int}", [content](const http::Request& req) {
        const auto index = req.route_i32("offset").value_or(-1);
        if (index < 0 || index > static_cast<int>(depth_limit)) return http::Response::text("Bad index", 400);
        const auto size = index == static_cast<int>(depth_limit) ? bulk : 1536;
        return http::Response::aeds_shared(content, std::span(*content).subspan(index, size));
    }, {.rate_policy = http::RatePolicy::Query, .nonblocking_fast_path = true});
    if (uploading) {
        router.add(http::Method::Post, "/upload/{bytes:int}", [content](const http::Request& req) {
            const auto size = static_cast<std::size_t>(req.route_i32("bytes").value_or(-1));
            if (!size || size > content->size() || req.on_reactor_thread ||
                !std::ranges::equal(req.body, std::span(*content).first(size)))
                return http::Response::text("Bad upload", 400);
            return http::Response::text("ok");
        }, {.rate_policy = http::RatePolicy::Query});
    }
    http::RequestPipelineConfig cfg{};
    cfg.enable_http3 = true;
    cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    cfg.query_rate_per_sec = 1'000'000;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 2);
    if (!server.bound_http3_port()) throw std::runtime_error("HTTP/3 UDP listener");
    const auto endpoint = sys::udp_endpoint_from_ip("127.0.0.1", server.bound_http3_port()).value();
    const sys::FileFd socket(sys::create_nonblocking_udp_client(false));
    const auto fd = socket.native();
    if (fd < 0) throw std::runtime_error("HTTP/3 UDP socket");
    sys::EventPoller poller;
    poller.add_or_modify(fd, 1, true, false);
    std::array<sys::EventPoller::Event, 4> ready;
    std::array<std::array<std::uint8_t, 2048>, 64> packets;
    std::array<std::uint8_t*, 64> buffers;
    for (std::size_t i = 0; i < buffers.size(); ++i) buffers[i] = packets[i].data();
    std::array<sys::UdpPacketMeta, 64> meta;
    sys::UdpReceiveBatch receiver(buffers, packets.front().size());
    QuicConnectionConfig ccfg{};
    ccfg.role = QuicRole::Client;
    http3::ClientConnection client(ccfg, ConnectionId::from_span(as_bytes("udpcli01")).value(),
                                   ConnectionId::from_span(as_bytes("udpinit1")).value(), monotonic_ns());
    // Both upload modes seal into the same slots. Only the socket submission differs.
    std::vector<std::uint8_t> arena(sys::UdpSendBatch::Capacity * MaxUdpDatagramBytes);
    sys::UdpSendBatch sender(arena);
    const auto acquire = [&] { return sender.acquire(); };
    const auto commit = [&](std::size_t n) {
        if (!sender.commit(n, endpoint)) throw std::runtime_error("HTTP/3 UDP transmit capacity");
        return true;
    };
    const auto plain = [&](auto queue, bool& blocked) noexcept {
        return sys::udp_send_batch(fd, queue, blocked);
    };
    const auto transmit = [&](std::int64_t now) {
        // Retry a blocked suffix in place. Its packet numbers have already been committed.
        const bool retry = sender.pending() != 0;
        if (!retry) client.quic().poll_transmit_direct(now, acquire, commit, sys::UdpSendBatch::Capacity);
        const auto pending = sender.pending();
        if (!pending) return;
        const auto accepted = mode == UdpWorkload::UploadSegmented ? sender.send(fd) : sender.drain(plain);
        if (accepted + sender.pending() != pending) throw std::runtime_error("HTTP/3 UDP send failed");
        if (retry != (sender.pending() != 0)) poller.add_or_modify(fd, 1, true, !retry);
    };
    const auto drive = [&](auto done) {
        const auto deadline = monotonic_ns() + 5'000'000'000LL;
        for (;;) {
            const auto now = monotonic_ns();
            if (now >= deadline || client.is_closed() || client.is_draining())
                throw std::runtime_error("HTTP/3 UDP deadline or close");
            client.on_timeout(now);
            transmit(now);
            if (!sender.pending() && done()) return;
            bool blocked = false;
            const auto count = receiver.receive(fd, meta, blocked);
            const auto received_at = monotonic_ns();
            if (!count) {
                if (!blocked) throw std::runtime_error("HTTP/3 UDP receive");
                const auto wait = std::clamp<std::int64_t>(client.next_deadline_ns() - received_at, 10'000, 10'000'000);
                (void)poller.wait_ns(ready, wait);
                continue;
            }
            for (std::size_t i = 0; i < count; ++i) {
                if (meta[i].truncated || meta[i].peer != endpoint ||
                    !client.on_datagram_inplace({meta[i].data, meta[i].size}, received_at))
                    throw std::runtime_error("HTTP/3 UDP datagram");
            }
        }
    };
    drive([&] { return client.is_established() && client.peer_settings_received(); });
    struct Case { std::size_t depth, bytes, rounds; };
    constexpr std::array downloads{Case{1, 1536, 2048}, Case{16, 1536, 512}, Case{1, bulk, 512}};
    constexpr std::array uploads{Case{1, 4096, 1024}, Case{1, 65536, 512}, Case{1, 262144, 256}, Case{1, 2097152, 256}};
    const std::span<const Case> cases = uploading ? std::span<const Case>(uploads) : std::span<const Case>(downloads);
    for (const auto [depth, bytes, rounds] : cases) {
        std::array<std::string, depth_limit> paths;
        std::array<std::uint64_t, depth_limit> ids;
        const auto first = bytes == bulk ? depth_limit : 0;
        for (std::size_t i = 0; i < depth; ++i)
            paths[i] = uploading ? std::format("/upload/{}", bytes) : std::format("/udp/{}", first + i);
        const auto declaration = std::to_string(bytes);
        const std::array<std::pair<std::string_view, std::string_view>, 3> headers{{
            {"origin", "https://localhost"}, {"content-length", declaration}, {"content-type", "application/octet-stream"}
        }};
        const auto batch = [&] {
            for (std::size_t i = 0; i < depth; ++i) {
                const auto id = uploading
                    ? client.send_request("POST", "localhost", paths[i], headers, std::span(*content).first(bytes))
                    : client.send_request("GET", "localhost", paths[i]);
                if (!id) throw std::runtime_error("HTTP/3 UDP request rejected");
                ids[i] = *id;
            }
            drive([&] {
                for (std::size_t i = 0; i < depth; ++i) {
                    const auto* r = client.response(ids[i]);
                    if (!r || r->reset) throw std::runtime_error("HTTP/3 UDP stream reset");
                    if (!r->complete) return false;
                }
                return true;
            });
            for (std::size_t i = 0; i < depth; ++i) {
                const auto* r = client.response(ids[i]);
                const auto expected = uploading ? as_bytes("ok") : std::span<const std::uint8_t>(*content).subspan(first + i, bytes);
                if (r->status != 200 || !std::ranges::equal(r->body, expected))
                    throw std::runtime_error("Incorrect HTTP/3 UDP response");
                if (!client.release_response(ids[i])) throw std::runtime_error("HTTP/3 UDP incomplete response");
            }
        };
        for (int n = 0; n < (uploading ? 8 : 32); ++n) batch();
        std::vector<std::int64_t> samples(rounds);
        const auto before = client.quic().stats();
        const auto start = monotonic_ns();
        for (auto& sample : samples) {
            const auto issue = monotonic_ns();
            batch();
            sample = monotonic_ns() - issue;
        }
        const auto elapsed = monotonic_ns() - start;
        const auto after = client.quic().stats();
        std::ranges::sort(samples);
        if (after.failed_auth) throw std::runtime_error("HTTP/3 UDP authentication failure");
        const auto label = mode == UdpWorkload::Download ? "H3 UDP" :
            (mode == UdpWorkload::UploadPlain ? "H3 UDP upload plain" : "H3 UDP upload segmented");
        std::cout << std::format("{} depth={} bytes={} batches={} {:.1f} req/s batch p50={:.2f} us p99={:.2f} us "
            "rx={} tx={} p95={:.2f} us max={:.2f} us lost={}\n",
            label, depth, bytes, rounds, 1e9 * rounds * depth / elapsed, samples[rounds / 2] / 1e3,
            samples[rounds * 99 / 100] / 1e3, after.packets_in - before.packets_in, after.packets_out - before.packets_out,
            samples[rounds * 95 / 100] / 1e3, samples.back() / 1e3, after.packets_lost - before.packets_lost);
    }
    server.stop();
}

// Authenticated HTTP/3 over an in-memory link. Wall time measures CPU work
// at both endpoints. The synthetic clock supplies transport deadlines only.
void run_http3_benchmarks() {
    using namespace quic;
    std::int64_t now = 1'000'000'000;
    const auto client_id = ConnectionId::from_span(as_bytes("client01")).value();
    const auto initial = ConnectionId::from_span(as_bytes("initial1")).value();
    const auto server_id = ConnectionId::from_span(as_bytes("server01")).value();
    QuicConnectionConfig cfg{};
    cfg.role = QuicRole::Client;
    cfg.alpn = "h3";
    http3::ClientConnection client(cfg, client_id, initial, now);
    cfg.role = QuicRole::Server;
    cfg.tls_identity = std::make_shared<crypto::TlsIdentity>(crypto::generate_self_signed_p256_identity("localhost"));
    http3::ServerConnection server(cfg, server_id, initial, client_id, now);
    auto content = std::make_shared<std::vector<std::uint8_t>>(2 * 1024 * 1024);
    for (std::size_t i = 0; i < content->size(); ++i) (*content)[i] = static_cast<std::uint8_t>(i * 53 + i / 197);
    const auto page = std::span<const std::uint8_t>(*content).first(1536);
    std::span<const std::uint8_t> upload;
    unsigned dispatched = 0;
    const auto dispatch = [&](std::uint64_t, http::Request& req) -> std::optional<http::Response> {
        if (req.method != (upload.empty() ? http::Method::Get : http::Method::Post) ||
            req.path != "/bench" || !std::ranges::equal(req.body, upload))
            throw std::runtime_error("Incorrect HTTP/3 request");
        ++dispatched;
        return http::Response::aeds_shared(content, page);
    };
    std::array<std::uint8_t, MaxUdpDatagramBytes> packet;
    const auto slot = [&]() noexcept { return std::span(packet); };
    const auto exchange = [&] {
        client.on_timeout(now);
        server.on_timeout(now);
        client.quic().poll_transmit_direct(now, slot, [&](std::size_t n) {
            if (!server.on_datagram_inplace(std::span(packet).first(n), now, dispatch))
                throw std::runtime_error("HTTP/3 server receive");
            return true;
        }, 64);
        now += 100'000;
        server.poll_transmit_direct(now, slot, [&](std::size_t n) {
            if (!client.on_datagram_inplace(std::span(packet).first(n), now))
                throw std::runtime_error("HTTP/3 client receive");
            return true;
        }, 64);
        now += 100'000;
    };
    for (int i = 0; i < 16; ++i) { exchange(); now += 5'000'000; }
    if (!client.is_established() || !server.is_established() || !client.peer_settings_received())
        throw std::runtime_error("HTTP/3 handshake");
    struct Case { std::size_t size, requests; };
    for (const auto [size, requests] : {Case{0, 2048}, Case{256 * 1024, 128}, Case{2 * 1024 * 1024, 32}}) {
        upload = std::span(*content).first(size);
        const auto declared = std::to_string(size);
        const std::array<std::pair<std::string_view, std::string_view>, 1> headers{{{"content-length", declared}}};
        const auto request = [&] {
            const auto previous = dispatched;
            const auto id = client.send_request(size ? "POST" : "GET", "localhost", "/bench", headers, upload);
            if (!id) throw std::runtime_error("HTTP/3 request rejected");
            for (unsigned round = 0; round < 4096; ++round) {
                exchange();
                const auto* r = client.response(*id);
                if (r && r->reset) throw std::runtime_error(std::format("HTTP/3 reset {}", r->reset_error_code));
                if (!r || !r->complete) continue;
                if (dispatched != previous + 1 || r->reset || r->status != 200 || !std::ranges::equal(r->body, page))
                    throw std::runtime_error("Incorrect HTTP/3 response");
                if (!client.release_response(*id)) throw std::runtime_error("HTTP/3 incomplete response");
                return;
            }
            throw std::runtime_error(std::format("HTTP/3 stalled: upload={} id={} dispatched={} active={} queued={} pending={} "
                "server-tx={} client-tx={} loss={}+{} inflight={}+{} window={} updates={}",
                size, *id, dispatched, server.active_stream_count(), client.quic().stream_send_buffered(*id),
                server.quic().stream_readable_bytes(*id), server.quic().stats().packets_out, client.quic().stats().packets_out,
                server.quic().stats().packets_lost, client.quic().stats().packets_lost,
                server.quic().stats().bytes_in_flight, client.quic().stats().bytes_in_flight,
                client.quic().stats().cwnd_bytes, server.quic().stats().bdp_window_grows));
        };
        for (std::size_t i = 0; i < requests / 8; ++i) request();
        std::vector<std::int64_t> samples(requests);
        const auto before = server.quic().stats();
        const auto start = monotonic_ns();
        for (auto& sample : samples) {
            const auto issue = monotonic_ns();
            request();
            sample = monotonic_ns() - issue;
        }
        const auto elapsed = monotonic_ns() - start;
        const auto after = server.quic().stats();
        std::ranges::sort(samples);
        std::cout << std::format("H3 upload={} n={} {:.1f} req/s p50={:.2f} us p95={:.2f} us rx={} tx={}\n",
            size, requests, 1e9 * requests / elapsed, samples[requests / 2] / 1e3, samples[requests * 95 / 100] / 1e3,
            after.packets_in - before.packets_in, after.packets_out - before.packets_out);
    }
}

// Time complete one-shot hashes, including padding and finalization.
// Check complete digests during warmup. Rotate the input offset across 64 bytes.
void run_sha2_benchmarks() {
    std::vector<std::uint8_t> storage(1048576 + 64);
    for (std::size_t i = 0; i < storage.size(); ++i)
        storage[i] = static_cast<std::uint8_t>(i * 29 + i / 257 + 19);
    const std::span<const std::uint8_t> input(storage);
    auto measure = [&]<class Hash>(std::string_view algorithm) {
        for (const std::size_t size : {32, 48, 111, 112, 128, 240, 1024, 4096, 16384, 1048576}) {
            const std::size_t count = std::max<std::size_t>(16, 16 * 1048576 / (size + 128));
            std::uint32_t checksum = 0;
            for (std::size_t i = 0; i < 16; ++i) {
                const auto data = input.subspan(i, size);
                Hash streaming;
                streaming.update(data.first(size / 3));
                streaming.update(data.subspan(size / 3));
                if (Hash::hash(data) != streaming.finalize()) throw std::runtime_error("SHA streaming mismatch");
            }
            const auto start = monotonic_ns();
            for (std::size_t i = 0; i < count; ++i) {
                const auto digest = Hash::hash(input.subspan(i & 63, size));
                checksum += digest[i % digest.size()];
            }
            const auto ns = static_cast<double>(monotonic_ns() - start) / count;
            std::cout << std::format("{} bytes={} n={} {:.2f} ns/op {:.1f} MiB/s sum={}\n",
                algorithm, size, count, ns, 1e9 * size / (ns * 1048576.0), checksum);
        }
    };
    measure.operator()<crypto::Sha384>("SHA-384");
    measure.operator()<crypto::Sha512>("SHA-512");
}

// Keep context setup outside the measurement, as on a persistent TLS/QUIC connection.
void run_aead_benchmarks() {
    using Byte = std::uint8_t;
    std::array<Byte, 32> key{};
    std::array<Byte, 12> nonce{};
    std::array<Byte, 16> tag{};
    const std::array<Byte, 5> aad{23, 3, 3, 0x40, 17};
    crypto::AesGcmContext ctx;
    ctx.init_aes256(key);
    std::uint64_t sequence = 0;
    volatile Byte sink = 0;
    for (std::size_t size : {64, 256, 512, 528, 640, 752, 768, 1008, 1024, 1200, 1232, 1520, 1536,
                             4096, 16383, 16384, 65536, 1048576}) {
        std::vector<Byte> src(size), cipher(size), plain(size);
        for (std::size_t i = 0; i < size; ++i) src[i] = static_cast<Byte>(i * 29u + i / 257u + 19);
        const auto count = std::clamp<std::size_t>((32 * 1024 * 1024) / size, 128, 131072);
        auto seal = [&] {
            ++sequence;
            std::memcpy(nonce.data() + 4, &sequence, sizeof(sequence));
            ctx.seal(nonce, aad, src, cipher.data(), tag);
            sink = static_cast<Byte>(sink ^ cipher.front() ^ tag.back());
        };
        for (int round = 0; round < 16; ++round) seal();
        const auto start = monotonic_ns();
        for (std::size_t i = 0; i < count; ++i) seal();
        const auto middle = monotonic_ns();
        for (std::size_t i = 0; i < count; ++i) {
            if (!ctx.open(nonce, aad, cipher, tag, plain.data())) throw std::runtime_error("Invalid GCM tag");
            sink = static_cast<Byte>(sink ^ plain.back());
        }
        const auto end = monotonic_ns();
        if (plain != src) throw std::runtime_error("Invalid GCM plaintext");
        const auto mib_ns = static_cast<double>(size) * count * 1e9 / (1024 * 1024);
        std::cout << std::format("AES-256-GCM {} B n={} seal={:.1f} open={:.1f} MiB/s\n",
                                 size, count, mib_ns / (middle - start), mib_ns / (end - middle));
    }
}

void run_markdown_microbenchmarks() {
    std::string prose;
    std::string mixed;
    for (int i = 0; i < 64; ++i) {
        prose += "The design describes background processing and indexing. After a publication the reactor can "
                 "continue receiving requests while the worker prepares the read snapshot. Readers can navigate immediately.\n";
        mixed += "## Publication title with *an emphasis*\n\n"
                 "- A `worker runs` and [reads a snapshot](/read/route) before the change is fetched.\n"
                 "> **Important**: there is a ~~deprecated~~ value and an ![image](/image).\n"
                 "~~~cpp\nif (value > 0) { run(); }\n~~~\n\n";
    }
    constexpr int iterations = 12000;
    for (const auto& [label, input] : std::array{
             std::pair{"prose", std::string_view(prose)},
             std::pair{"mixed", std::string_view(mixed)},
         }) {
        volatile std::size_t sink = 0;
        const auto start = monotonic_ns();
        for (int i = 0; i < iterations; ++i) {
            const auto extracted = markdown::extract_for_search(input);
            sink = sink + extracted.body_text.size();
        }
        const double micros = static_cast<double>(monotonic_ns() - start) / (iterations * 1000.0);
        std::cout << std::format("  Markdown search ({:5s})    : {:8.2f} us/op\n", label, micros);
    }
}

void run_microbenchmarks() {
    std::cout << "\n--- FsusBlogV3 Low-Level Native Microbenchmarks ---\n";

    // 1. SHA-256 throughput (1 MiB x 16 = 16 MiB)
    std::vector<std::uint8_t> buf(1024 * 1024, 0x5Au);
    auto t0 = monotonic_ns();
    volatile std::uint8_t sink = 0;
    for (int i = 0; i < 16; ++i) {
        buf[0] = static_cast<std::uint8_t>(i);
        sink = static_cast<std::uint8_t>(sink ^ crypto::Sha256::hash(buf)[0]);
    }
    double sha_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  SHA-256 (HW/SW)             : {:8.1f} MB/s\n", 16.0 / sha_s);

    // 1b. PQC HFT Kernels: SHA-384 ASM, SHAKE256, AES-256-GCM-SIV, CTR_DRBG, ML-KEM-768, ML-DSA-65, SLH-DSA-192s
    t0 = monotonic_ns();
    for (int i = 0; i < 16; ++i) {
        buf[0] = static_cast<std::uint8_t>(i);
        sink = static_cast<std::uint8_t>(sink ^ crypto::Sha384::hash(buf)[0]);
    }
    double sha384_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  SHA-384 (ASM HW)            : {:8.1f} MB/s\n", 16.0 / sha384_s);

    std::array<std::uint8_t, 48> s3_out{};
    t0 = monotonic_ns();
    for (int i = 0; i < 8; ++i) {
        buf[0] = static_cast<std::uint8_t>(i);
        pqc::shake256(buf, s3_out);
        sink = static_cast<std::uint8_t>(sink ^ s3_out[0]);
    }
    double shake_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  SHAKE256 (ASM FEAT_SHA3)    : {:8.1f} MB/s\n", 8.0 / shake_s);

    {
        std::array<std::uint8_t, 32> skey{};
        std::array<std::uint8_t, 12> snonce{};
        std::array<std::uint8_t, 16> stag{};
        std::vector<std::uint8_t> sct(16384), spt(16384, 0x33u);
        pqc::Aes256GcmSivContext siv;
        siv.init(skey);
        constexpr int siv_iters = 512; // 8 MiB
        t0 = monotonic_ns();
        for (int i = 0; i < siv_iters; ++i) {
            snonce[0] = static_cast<std::uint8_t>(i);
            siv.seal(snonce, {}, spt, sct.data(), stag);
            sink = static_cast<std::uint8_t>(sink ^ stag[0]);
        }
        double siv_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
        std::cout << std::format("  AES-256-GCM-SIV seal (16KiB): {:8.1f} MB/s\n", 8.0 / siv_s);

        t0 = monotonic_ns();
        for (int i = 0; i < siv_iters; ++i) {
            snonce[0] = static_cast<std::uint8_t>(i);
            bool ok = siv.open(snonce, {}, sct, stag, spt.data());
            sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(ok));
        }
        double siv_open_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
        std::cout << std::format("  AES-256-GCM-SIV open (16KiB): {:8.1f} MB/s\n", 8.0 / siv_open_s);
    }

    {
        std::array<std::uint8_t, 32> rnd{};
        constexpr int drbg_iters = 10000;
        t0 = monotonic_ns();
        for (int i = 0; i < drbg_iters; ++i) {
            drbg::fill_random(rnd);
            sink = static_cast<std::uint8_t>(sink ^ rnd[0]);
        }
        const double drbg_ns = static_cast<double>(monotonic_ns() - t0) / drbg_iters;
        std::cout << std::format("  CTR_DRBG-AES256-df (32 B)   : {:8.1f} ns/op\n", drbg_ns);
    }

    {
        constexpr int kem_iters = 2000;
        std::array<std::uint8_t, 32> d_seed{}, z_seed{}, m_seed{};
        d_seed[0] = 1; z_seed[0] = 2; m_seed[0] = 3;
        auto kp = pqc::ml_kem_768_keygen_internal(d_seed, z_seed);
        t0 = monotonic_ns();
        for (int i = 0; i < kem_iters; ++i) {
            d_seed[1] = static_cast<std::uint8_t>(i);
            kp = pqc::ml_kem_768_keygen_internal(d_seed, z_seed);
            sink = static_cast<std::uint8_t>(sink ^ kp.ek[0]);
        }
        const double kg_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * kem_iters);

        pqc::MlKem768EncapsResult enc{};
        t0 = monotonic_ns();
        for (int i = 0; i < kem_iters; ++i) {
            m_seed[1] = static_cast<std::uint8_t>(i);
            enc = pqc::ml_kem_768_encaps_internal(kp.ek, m_seed).value();
            sink = static_cast<std::uint8_t>(sink ^ enc.ct[0]);
        }
        const double enc_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * kem_iters);

        std::array<std::uint8_t, 32> ss{};
        t0 = monotonic_ns();
        for (int i = 0; i < kem_iters; ++i) {
            (void)pqc::ml_kem_768_decaps_internal(kp.dk.cspan(), enc.ct, ss);
            sink = static_cast<std::uint8_t>(sink ^ ss[0]);
        }
        const double dec_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * kem_iters);
        std::cout << std::format("  ML-KEM-768 KeyGen           : {:8.2f} us/op\n", kg_us);
        std::cout << std::format("  ML-KEM-768 Encaps           : {:8.2f} us/op\n", enc_us);
        std::cout << std::format("  ML-KEM-768 Decaps           : {:8.2f} us/op\n", dec_us);
    }

    {
        std::array<std::uint8_t, 32> xi{};
        xi[0] = 0x42u;
        const auto dsa_kp = pqc::ml_dsa_65_keygen_internal(xi);
        pqc::MlDsa65SigningContext sctx;
        (void)sctx.init_from_sk(dsa_kp.sk.cspan());
        pqc::MlDsa65VerifyContext vctx;
        (void)vctx.init_from_pk(dsa_kp.pk);
        std::array<std::uint8_t, 384> msg384{};
        std::array<std::uint8_t, pqc::kMlDsa65SigBytes> sig{};
        constexpr int dsa_iters = 500;
        t0 = monotonic_ns();
        for (int i = 0; i < dsa_iters; ++i) {
            msg384[0] = static_cast<std::uint8_t>(i);
            msg384[1] = static_cast<std::uint8_t>(i >> 8);
            (void)sctx.sign_hedged(msg384, sig);
            sink = static_cast<std::uint8_t>(sink ^ sig[0]);
        }
        const double dsa_sign_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * dsa_iters);

        t0 = monotonic_ns();
        for (int i = 0; i < dsa_iters; ++i) {
            const bool ok = vctx.verify(msg384, sig);
            sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(ok));
        }
        const double dsa_vfy_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * dsa_iters);
        std::cout << std::format("  ML-DSA-65 Sign (pre-exp)    : {:8.2f} us/op\n", dsa_sign_us);
        std::cout << std::format("  ML-DSA-65 Verify (pre-exp)  : {:8.2f} us/op\n", dsa_vfy_us);
    }

    {
        std::array<std::uint8_t, 24> s1{}, s2{}, s3{};
        s1[0] = 1; s2[0] = 2; s3[0] = 3;
        const auto slh_kp = pqc::slh_dsa_shake_192s_keygen_internal(s1, s2, s3);
        std::array<std::uint8_t, 24> opt{};
        std::vector<std::uint8_t> slh_sig(pqc::kSlhDsa192sSigBytes);
        const auto slh_msg = as_bytes("FsusBlogV3-SLH-Bench");
        t0 = monotonic_ns();
        (void)pqc::slh_dsa_shake_192s_sign_internal(
            slh_kp.sk.cspan(), slh_msg, {}, opt,
            std::span<std::uint8_t, pqc::kSlhDsa192sSigBytes>(slh_sig.data(), slh_sig.size()));
        const double slh_sign_ms = static_cast<double>(monotonic_ns() - t0) / 1e6;
        constexpr int slh_vfy_iters = 50;
        t0 = monotonic_ns();
        for (int i = 0; i < slh_vfy_iters; ++i) {
            const bool ok = pqc::slh_dsa_shake_192s_verify(
                slh_kp.pk, slh_msg,
                std::span<const std::uint8_t, pqc::kSlhDsa192sSigBytes>(slh_sig.data(), slh_sig.size()));
            sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(ok));
        }
        const double slh_vfy_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * slh_vfy_iters);
        std::cout << std::format("  SLH-DSA-192s Sign (offline) : {:8.2f} ms/op\n", slh_sign_ms);
        std::cout << std::format("  SLH-DSA-192s Verify         : {:8.3f} ms/op\n", slh_vfy_ms);
    }

    // Sign & verify distinct receipt-sized messages (includes RFC 6979 nonce generation).
    std::array<std::uint8_t, 32> signing_scalar;
    signing_scalar.fill(0x5a);
    const auto p256_kp = crypto::p256_load_pkcs8(signing_scalar).value();
    std::array<std::uint8_t, 384> receipt{};
    constexpr int sign_count = 64;
    std::array<std::uint8_t, 64> last_sig{};
    t0 = monotonic_ns();
    for (int i = 0; i < sign_count; ++i) {
        receipt[0] = static_cast<std::uint8_t>(i);
        last_sig = crypto::p256_sign_p1363(signing_scalar, receipt);
        sink = static_cast<std::uint8_t>(sink ^ last_sig[0]);
    }
    const double sign_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * sign_count);
    std::cout << std::format("  P-256 RFC 6979 sign (384 B) : {:8.3f} ms/op\n", sign_ms);

    t0 = monotonic_ns();
    for (int i = 0; i < sign_count; ++i) {
        const bool ok = crypto::p256_verify_p1363(p256_kp.uncompressed_public, receipt, last_sig);
        sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(ok));
    }
    const double p256_vfy_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * sign_count);
    std::cout << std::format("  P-256 ECDSA verify (384 B)  : {:8.3f} ms/op\n", p256_vfy_ms);

    std::array<std::uint8_t, 32> ed_seed{};
    ed_seed.fill(0x3c);
    const auto ed_pub = crypto::ed25519_public_from_seed(ed_seed);
    std::array<std::uint8_t, 64> last_ed_sig{};
    t0 = monotonic_ns();
    for (int i = 0; i < sign_count; ++i) {
        receipt[0] = static_cast<std::uint8_t>(i);
        last_ed_sig = crypto::ed25519_sign(ed_seed, receipt);
        sink = static_cast<std::uint8_t>(sink ^ last_ed_sig[0]);
    }
    const double ed_sign_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * sign_count);
    std::cout << std::format("  Ed25519 sign (384 B)        : {:8.3f} ms/op\n", ed_sign_ms);

    t0 = monotonic_ns();
    for (int i = 0; i < sign_count; ++i) {
        const bool ok = crypto::ed25519_verify(ed_pub, receipt, last_ed_sig);
        sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(ok));
    }
    const double ed_vfy_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * sign_count);
    std::cout << std::format("  Ed25519 verify (384 B)      : {:8.3f} ms/op\n", ed_vfy_ms);

    std::array<std::uint8_t, 64> rsa_bytes;
    rsa_bytes.fill(0xdb);
    const auto rsa_modulus = v1_crypto::BigUint::from_be_bytes(rsa_bytes);
    rsa_bytes.fill(0xa5);
    const auto rsa_exponent = v1_crypto::BigUint::from_be_bytes(rsa_bytes);
    constexpr int rsa_power_count = 8;
    t0 = monotonic_ns();
    for (int i = 0; i < rsa_power_count; ++i) {
        const auto result = v1_crypto::BigUint::mod_pow(v1_crypto::BigUint(3 + i), rsa_exponent, rsa_modulus);
        sink = static_cast<std::uint8_t>(sink ^ result.get_bit(i));
    }
    const double rsa_power_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * rsa_power_count);
    std::cout << std::format("  V1 RSA mod_pow (512-bit) : {:8.3f} ms/op\n", rsa_power_ms);

    std::array<std::uint8_t, 128> rsa1024_bytes;
    rsa1024_bytes.fill(0xdb);
    const auto rsa1024_mod = v1_crypto::BigUint::from_be_bytes(rsa1024_bytes);
    rsa1024_bytes.fill(0xa5);
    const auto rsa1024_exp = v1_crypto::BigUint::from_be_bytes(rsa1024_bytes);
    constexpr int rsa1024_count = 8;
    t0 = monotonic_ns();
    for (int i = 0; i < rsa1024_count; ++i) {
        const auto result = v1_crypto::BigUint::mod_pow(v1_crypto::BigUint(3 + i), rsa1024_exp, rsa1024_mod);
        sink = static_cast<std::uint8_t>(sink ^ result.get_bit(i));
    }
    const double rsa1024_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * rsa1024_count);
    std::cout << std::format("  V1 RSA mod_pow (1024-bit): {:8.3f} ms/op\n", rsa1024_ms);

    // V1 Argon2id (64 KiB, t=2, p=1, 48-byte SHA-384-aligned tag)
    std::array<std::uint8_t, 16> a2_pass{};
    std::array<std::uint8_t, 16> a2_salt{};
    a2_pass.fill(0x41);
    a2_salt.fill(0x52);
    const v1_crypto::Argon2Params a2_params{.time_cost = 2, .memory_kib = 64, .parallelism = 1, .tag_len = 48};
    constexpr int a2_iters = 16;
    t0 = monotonic_ns();
    for (int i = 0; i < a2_iters; ++i) {
        a2_pass[0] = static_cast<std::uint8_t>(i);
        const auto tag_a2 = v1_crypto::argon2id_hash(a2_pass, a2_salt, a2_params);
        sink = static_cast<std::uint8_t>(sink ^ tag_a2[0]);
    }
    const double a2_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * a2_iters);
    std::cout << std::format("  V1 Argon2id (64KiB t=2 p=1) : {:8.3f} ms/op\n", a2_ms);

    // 2. AES-256-GCM throughput (1 MiB x 8 = 8 MiB seal + disjoint single-pass open)
    std::array<std::uint8_t, 32> key{};
    std::array<std::uint8_t, 12> nonce{};
    std::array<std::uint8_t, 16> tag{};
    std::vector<std::uint8_t> gcm_ct(buf.size()), gcm_pt(buf.size());
    crypto::AesGcmContext gcm_ctx;
    gcm_ctx.init_aes256(key);
    t0 = monotonic_ns();
    for (int i = 0; i < 8; ++i) {
        nonce[0] = static_cast<std::uint8_t>(i);
        gcm_ctx.seal(nonce, {}, buf, gcm_ct.data(), tag);
        sink = static_cast<std::uint8_t>(sink ^ gcm_ct[0] ^ tag[0]);
    }
    double aes_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  AES-256-GCM seal (1 MiB)    : {:8.1f} MB/s\n", 8.0 / aes_s);

    t0 = monotonic_ns();
    for (int i = 0; i < 8; ++i) {
        bool ok = gcm_ctx.open(nonce, {}, gcm_ct, tag, gcm_pt.data());
        sink = static_cast<std::uint8_t>(sink ^ gcm_pt[0] ^ static_cast<std::uint8_t>(ok));
    }
    double aes_open_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  AES-256-GCM open (1 MiB)    : {:8.1f} MB/s\n", 8.0 / aes_open_s);

    // 2b. SIMD UTF-8 validation (64 KiB dense CJK+ASCII x 256 = 16 MiB)
    std::string utf8_cjk;
    utf8_cjk.reserve(65536);
    while (utf8_cjk.size() < 65536) {
        utf8_cjk += "FsusBlogV3 极致性能优化与 C++23 模块化引擎测试 😀 ";
    }
    utf8_cjk.resize(65532); // valid UTF-8 boundary
    while (!utf8_cjk.empty() && !is_valid_utf8(utf8_cjk)) utf8_cjk.pop_back();
    t0 = monotonic_ns();
    for (int i = 0; i < 256; ++i) {
        utf8_cjk[0] = static_cast<char>('A' + (i & 15));
        sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(is_valid_utf8(utf8_cjk)));
    }
    double utf8_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  UTF-8 SIMD (CJK 64 KiB)     : {:8.1f} MB/s\n", (256.0 * static_cast<double>(utf8_cjk.size()) / (1024.0 * 1024.0)) / utf8_s);

    // 3. CRC-32 throughput (1 MiB x 64 = 64 MiB; mutate input byte + volatile sink to prevent ThinLTO LICM/DCE!)
    t0 = monotonic_ns();
    volatile std::uint32_t crc_sink = 0;
    for (int i = 0; i < 64; ++i) {
        buf[0] = static_cast<std::uint8_t>(i);
        crc_sink = crc_sink ^ zip::crc32(buf);
    }
    double crc_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  CRC-32 (HW/Slice-8)         : {:8.1f} MB/s\n", 64.0 / crc_s);

    // 3b. DEFLATE level-1 compress & inflate throughput (16 KiB text x 256 = 4 MiB)
    std::string def_sample;
    def_sample.reserve(16384);
    while (def_sample.size() < 16384) {
        def_sample += "<h2>FsusBlogV3 Machine-Code Performance</h2><p>Pure C++23 named module reactor with zero external dependencies.</p>\n";
    }
    def_sample.resize(16384);
    std::vector<std::uint8_t> gz_last;
    t0 = monotonic_ns();
    for (int i = 0; i < 256; ++i) {
        def_sample[0] = static_cast<char>('A' + (i & 15));
        gz_last = zip::gzip_compress(as_bytes(def_sample), 1);
        sink = static_cast<std::uint8_t>(sink ^ gz_last.back());
    }
    double gz_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  Gzip Level-1 (16 KiB)       : {:8.1f} MB/s\n", 4.0 / gz_s);

    t0 = monotonic_ns();
    for (int i = 0; i < 256; ++i) {
        auto out = zip::gzip_decompress(gz_last);
        sink = static_cast<std::uint8_t>(sink ^ (*out)[0]);
    }
    double gunz_s = static_cast<double>(monotonic_ns() - t0) / 1e9;
    std::cout << std::format("  Gzip Inflate (16 KiB)       : {:8.1f} MB/s\n", 4.0 / gunz_s);

    // 3c. JSON parse + stringify (4 KiB payload) & Markdown HTML render & JPEG Q90 128x128 roundtrip
    std::string json_sample = "{\"items\":[";
    for (int i = 0; i < 40; ++i) {
        if (i > 0) json_sample += ",";
        json_sample += std::format("{{\"id\":{},\"slug\":\"perf-article-{}\",\"title\":\"Zero-Dependency C++23 Engine Note {}\",\"views\":{},\"score\":98.75}}", i, i, i, 1000 + i * 7);
    }
    json_sample += "]}";
    constexpr int json_iters = 2000;
    t0 = monotonic_ns();
    for (int i = 0; i < json_iters; ++i) {
        auto v = json::parse(json_sample);
        auto s = json::stringify(*v);
        sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(s.size()));
    }
    double json_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * json_iters);
    std::cout << std::format("  JSON parse+stringify (5 KiB): {:8.2f} us/op\n", json_us);

    std::string md_html_input;
    for (int i = 0; i < 32; ++i) {
        md_html_input += "## Section Title *italic* & `code`\n\n"
                         "Paragraph with **strong text**, [a link](/article/1), and <literal> chars.\n\n"
                         "- List item one with ~~strike~~\n- List item two\n\n";
    }
    constexpr int md_iters = 1000;
    t0 = monotonic_ns();
    for (int i = 0; i < md_iters; ++i) {
        auto h = markdown::render_safe_html(md_html_input);
        sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(h.size()));
    }
    double md_html_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * md_iters);
    std::cout << std::format("  Markdown HTML render (6 KiB): {:8.2f} us/op\n", md_html_us);

    image::RgbaBitmap jb{128, 128, std::vector<std::uint8_t>(128 * 128 * 4, 255)};
    for (int y = 0; y < 128; ++y) {
        for (int x = 0; x < 128; ++x) {
            std::size_t off = (static_cast<std::size_t>(y) * 128 + static_cast<std::size_t>(x)) * 4;
            jb.pixels[off + 0] = static_cast<std::uint8_t>(x * 2);
            jb.pixels[off + 1] = static_cast<std::uint8_t>(255 - y * 2);
            jb.pixels[off + 2] = static_cast<std::uint8_t>((x + y) & 255);
        }
    }
    constexpr int jpg_iters = 64;
    std::vector<std::uint8_t> jpg_enc;
    t0 = monotonic_ns();
    for (int i = 0; i < jpg_iters; ++i) {
        jpg_enc = image::encode_jpeg_q90(jb);
        sink = static_cast<std::uint8_t>(sink ^ jpg_enc.back());
    }
    double jpg_enc_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * jpg_iters);
    t0 = monotonic_ns();
    for (int i = 0; i < jpg_iters; ++i) {
        auto dec = image::decode_jpeg(jpg_enc);
        sink = static_cast<std::uint8_t>(sink ^ dec->pixels[0]);
    }
    double jpg_dec_ms = static_cast<double>(monotonic_ns() - t0) / (1e6 * jpg_iters);
    std::cout << std::format("  JPEG Q90 encode (128x128)   : {:8.3f} ms/op\n", jpg_enc_ms);
    std::cout << std::format("  JPEG Q90 decode (128x128)   : {:8.3f} ms/op\n", jpg_dec_ms);

    // 4. CRC-16/MODBUS latency across frame sizes (16 MiB per size).
    for (const std::size_t size : {64u, 256u, 4096u, 65536u, 1048576u}) {
        const auto payload = std::span<const std::uint8_t>(buf).first(size);
        const auto iterations = 16 * 1024 * 1024 / size;
        t0 = monotonic_ns();
        for (std::size_t i = 0; i < iterations; ++i) {
            buf[0] = static_cast<std::uint8_t>(i);
            crc_sink = crc_sink ^ wire::Aeds::crc16(payload);
        }
        const auto ns = static_cast<double>(monotonic_ns() - t0) / static_cast<double>(iterations);
        std::cout << std::format("  AEDS CRC-16 ({:7} B)     : {:8.1f} ns/op\n", size, ns);
    }

    // 4b. In-place AEDS encode_record latency (100,000 ops)
    wire::Draft draft{42, 7, "FsusBlogV3 Benchmark", "Short payload body for AEDS v2 framing.", true};
    t0 = monotonic_ns();
    for (int i = 0; i < 100000; ++i) {
        draft.id = 42 + i;
        auto f = wire::Aeds::encode_record(draft);
        sink = static_cast<std::uint8_t>(sink ^ f[15]);
    }
    double aeds_ns = static_cast<double>(monotonic_ns() - t0) / 100000.0;
    std::cout << std::format("  AEDS v2 In-Place Encode     : {:8.1f} ns/op\n", aeds_ns);

    // 5. Radix Trie Router lookup latency (200,000 lookups)
    http::Router r;
    auto dummy_h = [](const http::Request&) { return http::Response::aeds_empty_success(); };
    r.add(http::Method::Get, "/api/binary/articles.aeds", dummy_h);
    r.add(http::Method::Get, "/api/binary/article/{id:int}.aeds", dummy_h);
    r.add(http::Method::Get, "/api/v2/public/search.aeds", dummy_h);
    r.add(http::Method::Get, "/public-media/{articleId:int}/{publicationId:long}/{digest}", dummy_h);
    std::vector<std::pair<std::string, std::string>> params;
    t0 = monotonic_ns();
    for (int i = 0; i < 200000; ++i) {
        auto m = r.match(http::Method::Get, "/api/binary/article/12345.aeds", params);
        sink = static_cast<std::uint8_t>(sink ^ static_cast<std::uint8_t>(m.handler != nullptr));
    }
    double route_ns = static_cast<double>(monotonic_ns() - t0) / 200000.0;
    std::cout << std::format("  Radix Router Param Match    : {:8.1f} ns/op\n", route_ns);

    // Indexed field multiplicity is part of proxy and mutation admission.
    http::Request headers;
    for (int i = 0; i < 20; ++i) headers.add_header(std::format("X-Field-{}", i), "value");
    headers.add_header_sv("x-forwarded-for", "192.0.2.58");
    headers.add_header_sv("x-forwarded-proto", "https");
    headers.add_header_sv("origin", "https://example.test");
    headers.mark_headers_indexed();
    t0 = monotonic_ns();
    for (int i = 0; i < 200000; ++i) {
        const auto n = headers.header_count("X-Forwarded-For") + headers.header_count("X-Forwarded-Proto") +
                       headers.header_count("Origin") + headers.header_count("Sec-Fetch-Site");
        sink = static_cast<std::uint8_t>(sink ^ n);
    }
    const auto counts_ns = static_cast<double>(monotonic_ns() - t0) / 200000.0;
    std::cout << std::format("  Admission header counts (4) : {:8.1f} ns/op\n", counts_ns);

    // 6. Block-Max WAND search latency & LSM incremental 1-doc rebuild on 1,500 docs
    std::vector<contracts::PublishedArticleRecord> docs(1500);
    for (std::size_t i = 0; i < docs.size(); ++i) {
        docs[i].id = static_cast<std::int32_t>(1500 - i);
        docs[i].revision = 1;
        docs[i].published_generation = docs[i].id;
        docs[i].published_at_ms = 1730000000000LL - static_cast<std::int64_t>(i) * 1000LL;
        docs[i].revision_text = std::make_shared<const contracts::PublishedRevisionText>(
            contracts::PublishedRevisionText{
                std::format("System Engine Architecture Article {}", i),
                std::format("Detailed benchmark body {} for PostgreSQL wire and HTTP kqueue reactor.", i),
                "Native C++23 module search and storage engine performance notes."});
    }
    contracts::PublicSearchEngine e1;
    e1.build_incremental(1, docs, nullptr, false, false);
    t0 = monotonic_ns();
    for (int i = 0; i < 1000; ++i) {
        auto p = e1.search_page("engine reactor", std::nullopt, std::nullopt, false, 0, 10);
        sink ^= static_cast<std::uint8_t>(p.page_hits.size());
    }
    double wand_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * 1000.0);
    std::cout << std::format("  Block-Max WAND (1500 docs)  : {:8.1f} us/query\n", wand_us);

    docs[0].revision = 2;
    docs[0].revision_text = std::make_shared<const contracts::PublishedRevisionText>(
        contracts::PublishedRevisionText{"Updated System Engine Architecture Article 0",
                                        std::string(docs[0].body_markdown()), std::string(docs[0].summary())});
    contracts::PublicSearchEngine e2;
    t0 = monotonic_ns();
    e2.build_incremental(2, docs, &e1, false, false);
    double lsm_ms = static_cast<double>(monotonic_ns() - t0) / 1e6;
    std::cout << std::format("  LSM 1-Doc Incremental Index : {:8.3f} ms (1500 docs, {} reused)\n",
                             lsm_ms, e2.build_stats().reused_docs);

    // 7. LockFreeMpscQueue steady-state handoff latency & TieredL2Cache 16-shard L1 lookup
    {
        LockFreeMpscQueue<std::uint64_t> q;
        constexpr int q_iters = 500000;
        std::uint64_t q_sum = 0;
        t0 = monotonic_ns();
        for (int i = 0; i < q_iters; ++i) {
            q.emplace(static_cast<std::uint64_t>(i));
            q.try_drain([&](std::uint64_t& v) noexcept { q_sum += v; });
        }
        double q_ns = static_cast<double>(monotonic_ns() - t0) / q_iters;
        std::cout << std::format("  LockFreeMpscQueue push+pop  : {:8.1f} ns/op\n", q_ns);
        sink ^= static_cast<std::uint8_t>(q_sum);

        redis::TieredL2Cache l2(1024, nullptr);
        l2.put("hot-key-alpha", "cached-payload-value", 300);
        constexpr int l2_iters = 200000;
        t0 = monotonic_ns();
        for (int i = 0; i < l2_iters; ++i) {
            auto v = l2.get("hot-key-alpha");
            sink ^= static_cast<std::uint8_t>(v ? v->size() : 0);
        }
        double l2_ns = static_cast<double>(monotonic_ns() - t0) / l2_iters;
        std::cout << std::format("  TieredL2Cache 16-shard L1   : {:8.1f} ns/op\n", l2_ns);

        // Phase 5: Zero-exception Lua & JS VM microbenchmarks
        constexpr std::string_view lua_script = R"(
            local function step(x)
                if x % 3 == 0 then return x + 1 end
                return x * 2
            end
            local t = {}
            local acc = 0
            for i = 1, 200 do
                t[i] = step(i)
                acc = acc + t[i]
                if i == 180 then break end
            end
            return acc + #t
        )";
        constexpr int vm_iters = 50;
        t0 = monotonic_ns();
        for (int i = 0; i < vm_iters; ++i) {
            auto r = lua::eval_sandboxed_lua(lua_script, 500);
            sink ^= static_cast<std::uint8_t>(r.result_json.size());
        }
        double lua_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * vm_iters);
        std::cout << std::format("  Lua 5.4 Loop+Table+Ret (180): {:8.2f} us/op\n", lua_us);

        js::JsHookRequest js_req{
            .plugin_id = "bench-js",
            .source = R"(export default {
                id: "bench-js",
                hooks: {
                    "comment.submit.before": (ctx) => {
                        const rx = new RegExp("v3|fast", "i");
                        const step = (x) => { if (x % 3 === 0) return x + 1; return x * 2; };
                        let acc = 0;
                        const s = "  hello V3 fast  ";
                        for (let i = 1; i <= 100; i++) {
                            if (i === 50) continue;
                            acc += step(i);
                            if (rx.test(s.trim())) acc += 1;
                            if (i === 90) break;
                        }
                        return { acc, u: typeof missingVar };
                    }
                }
            };)",
            .hook_name = "comment.submit.before",
            .payload_json = "{}",
            .config_json = "{}",
            .capabilities = {},
            .timeout_ms = 500,
        };
        t0 = monotonic_ns();
        for (int i = 0; i < vm_iters; ++i) {
            auto r = js::run_v1_plugin_hook(js_req);
            sink ^= static_cast<std::uint8_t>(r.result_json.size());
        }
        double js_us = static_cast<double>(monotonic_ns() - t0) / (1000.0 * vm_iters);
        std::cout << std::format("  JS Loop+Ret+Method+Rx (90)  : {:8.2f} us/op\n", js_us);
    }

    if (sink == 0xFF && crc_sink == 0xFFFFFFFFu) std::cout << "";
}

void run_search_worker_compare() {
    std::vector<contracts::PublishedArticleRecord> docs(1500);
    for (std::size_t i = 0; i < docs.size(); ++i) {
        docs[i].id = static_cast<std::int32_t>(1500 - i);
        docs[i].revision = 1;
        docs[i].published_generation = docs[i].id;
        docs[i].published_at_ms = 1730000000000LL - static_cast<std::int64_t>(i) * 1000LL;
        docs[i].category_id = static_cast<std::int32_t>(1 + (i % 5));
        docs[i].category_name = std::format("Category {}", docs[i].category_id);
        docs[i].tags = {{static_cast<std::int32_t>(1 + (i % 7)), std::format("tag-{}", 1 + (i % 7))}};
        docs[i].revision_text = std::make_shared<const contracts::PublishedRevisionText>(
            contracts::PublishedRevisionText{
                std::format("System Engine Architecture Article {}", i),
                std::format("Detailed benchmark body {} for PostgreSQL wire and HTTP kqueue reactor.", i),
                "Native C++23 module search and storage engine performance notes."});
    }
    std::array<std::array<double, 3>, 2> samples{};
    for (std::size_t round = 0; round < 3; ++round) {
        for (std::size_t offset = 0; offset < 2; ++offset) {
            const auto mode = (round + offset) % 2;
            contracts::PublicSearchEngine engine;
            const auto start = std::chrono::steady_clock::now();
            engine.build_incremental(1, docs, nullptr, true, true, 32 * 1024, mode == 0 ? 1 : 4);
            samples[mode][round] = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - start).count();
        }
    }
    for (auto& timings : samples) std::sort(timings.begin(), timings.end());
    std::cout << std::format("  Search index cold build (3 paired runs): 1 worker={:.2f} ms | 4 workers={:.2f} ms | {:.2f}x\n",
                             samples[0][1], samples[1][1], samples[0][1] / samples[1][1]);
}

} // namespace

int main(int argc, char** argv) {
    bool compare_search = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--aeds") {
            run_aeds_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--crc16") {
            run_crc16_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--h3-udp") {
            run_http3_udp_benchmarks(UdpWorkload::Download);
            return 0;
        }
        if (std::string_view(argv[i]) == "--h3-udp-upload") {
            run_http3_udp_benchmarks(UdpWorkload::UploadPlain);
            run_http3_udp_benchmarks(UdpWorkload::UploadSegmented);
            return 0;
        }
        if (std::string_view(argv[i]) == "--http3") {
            run_http3_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--quic-reorder") {
            run_quic_benchmarks(true);
            return 0;
        }
        if (std::string_view(argv[i]) == "--quic") {
            run_quic_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--tls-fairness") {
            run_tls_fairness_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--worker-queue") {
            run_worker_queue_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--handoff") {
            run_handoff_benchmarks<false>();
            return 0;
        }
        if (std::string_view(argv[i]) == "--handoff-idle") {
            run_handoff_benchmarks<true>();
            return 0;
        }
        if (std::string_view(argv[i]) == "--sha2") {
            run_sha2_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--aead") {
            run_aead_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--h2-upload") {
            run_h2_upload_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--http1") {
            run_http1_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--transport") {
            run_transport_benchmarks();
            return 0;
        }
        if (std::string_view(argv[i]) == "--search-compare") compare_search = true;
    }
    run_microbenchmarks();
    run_markdown_microbenchmarks();
    if (compare_search) run_search_worker_compare();
    return 0;
}
