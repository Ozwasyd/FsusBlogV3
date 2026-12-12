import std;
import fsus.types;
import fsus.sys;
import fsus.tls;
import fsus.crypto;
import fsus.zip;
import fsus.markdown;
import fsus.aeds;
import fsus.contracts;
import fsus.pg;
import fsus.http;
import fsus.http2.frames;
import fsus.http2.hpack;
import fsus.http2.connection;
import fsus.server.context;
import fsus.server.domains;
import fsus.test;
import fsus.test.http;

using namespace fsus;
using fsus::test::check;
using fsus::test::require;
using fsus::test::ascii_iequals;
using fsus::test::resp_body_span;
using fsus::test::resp_header;
using fsus::test::RawHttpResult;
using fsus::test::read_loopback_response;
using fsus::test::http_loopback_request;

namespace {

void test_http1_pipeline_boundaries() {
    const std::array<std::string_view, 1> names{"localhost"};
    auto id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    auto body = [](int i) {
        return std::to_string(i) + std::string(i == 79 ? 4096 : 3072, static_cast<char>(i % 251));
    };
    http::Router router;
    const auto reply = [&](const http::Request& req) {
        const auto i = req.route_i32("id").value_or(-1);
        if (i == 65 && req.on_reactor_thread) return http::Response::defer_to_work_pool();
        return http::Response::text(body(i));
    };
    router.add(http::Method::Get, "/p/{id:int}", reply,
               {.rate_policy = http::RatePolicy::None, .nonblocking_fast_path = true});
    router.add(http::Method::Get, "/w/{id:int}", reply, {.rate_policy = http::RatePolicy::None});
    for (const bool encrypted : {false, true}) {
        http::RequestPipelineConfig cfg;
        cfg.enable_tcp_tls = encrypted;
        cfg.tls_identity = id;
        cfg.tls_pq_only = true;
        cfg.work_threads = 2;
        http::HttpServer server(router, std::move(cfg));
        server.bind_and_start("127.0.0.1", 0, 1);
        auto exchange = [&](std::string_view request) {
            std::string result;
            if (encrypted) {
                test::LoopbackTlsClient client(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
                client.send(as_bytes(request));
                while (client.receive_some()) require(client.plain.size() < 8 * 1024 * 1024, "Bound TLS pipeline");
                result.assign(client.plain.begin(), client.plain.end());
            } else {
                auto client = sys::BlockingSocket::connect_tcp("127.0.0.1", server.bound_port(), 5000);
                client.write_all(as_bytes(request));
                std::array<std::uint8_t, 65536> buffer;
                while (const auto n = client.read_some(buffer)) {
                    result.append(reinterpret_cast<const char*>(buffer.data()), n);
                    require(result.size() < 8 * 1024 * 1024, "Bound cleartext pipeline");
                }
            }
            return result;
        };
        // Responses exceed typical send queues. Exercise partial batches, the
        // per-turn limit, HEAD, worker and deferred barriers and a large reply.
        constexpr int count = 1537;
        std::string requests;
        for (int i = 0; i < count; ++i) {
            requests += std::format("{} /{}/{} HTTP/1.1\r\nHost: x\r\n{}\r\n",
                i == 18 ? "HEAD" : "GET", i == 89 ? "w" : "p", i, i == count - 1 ? "Connection: close\r\n" : "");
        }
        const auto result = exchange(requests);
        std::string_view remaining(result);
        auto consume = [&](int i) {
            const auto split = remaining.find("\r\n\r\n");
            const auto expected = body(i);
            require(remaining.starts_with("HTTP/1.1 200 ") && split != remaining.npos &&
                    remaining.substr(0, split + 2).contains(std::format("\r\nContent-Length: {}\r\n", expected.size())) &&
                    remaining.substr(0, split).contains("Content-Security-Policy: "),
                    "Each pipelined reply retains its status, framing and security headers");
            remaining.remove_prefix(split + 4);
            if (i == 18) return;
            require(remaining.starts_with(expected), "Pipeline preserves binary data and order across backpressure");
            remaining.remove_prefix(expected.size());
        };
        for (int i = 0; i < count; ++i) consume(i);
        require(remaining.empty(), "Closing pipeline has no duplicate suffix");

        const auto malformed = exchange("GET /p/3 HTTP/1.1\r\nHost: x\r\n\r\n"
                                        "GET /p/4 HTTP/1.1\r\nHost: x\r\nHost: y\r\n\r\n"
                                        "GET /p/5 HTTP/1.1\r\nHost: x\r\n\r\n");
        remaining = malformed;
        consume(3);
        require(remaining.starts_with("HTTP/1.1 400 ") && !remaining.contains("HTTP/1.1 200 "),
                "A framing rejection follows accepted responses and stops dispatch");
        server.stop();
    }
}

void test_http1_tls_file_pipeline() {
    const std::array<std::string_view, 1> names{"localhost"};
    auto id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    std::string payload(192 * 1024 + 53, '\0');
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<char>(i * 13 + i / 439);
    std::atomic<unsigned> permits{0};
    http::Router router;
    router.add(http::Method::Get, "/file/{mode}", [&](const http::Request& req) {
        auto fd = sys::FileFd::create_unlinked_temp();
        fd.write_all(as_bytes("skip"));
        fd.write_all(as_bytes(payload));
        http::Response r;
        r.sendfile_offset = 4;
        r.sendfile_length = payload.size();
        r.sendfile_burst_bytes = 80 * 1024 + 23;
        r.sendfile_pace_bytes_per_sec = 8 * 1024 * 1024;
        if (req.route_param("mode") == "revoke") {
            // The first read is authorized, then the snapshot is revoked before encryption.
            r.sendfile_still_valid = [&] { return permits.fetch_add(1) == 0; };
        } else if (req.route_param("mode") == "short") {
            r.sendfile_offset = payload.size();
        } else if (req.route_param("mode") == "overflow") {
            r.sendfile_offset = std::numeric_limits<std::uint64_t>::max();
        }
        r.sendfile_fd = std::move(fd);
        return r;
    });
    router.add(http::Method::Get, "/next", [](const http::Request&) {
        return http::Response::text("after-file");
    }, {.nonblocking_fast_path = true});
    http::RequestPipelineConfig cfg;
    cfg.enable_http2 = false;
    cfg.enable_http3 = false;
    cfg.enable_tcp_tls = true;
    cfg.tls_pq_only = true;
    cfg.tls_identity = id;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);

    const auto exchange = [&](std::string_view target) {
        test::LoopbackTlsClient client(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
        client.send(as_bytes(std::format(
            "GET /file/{} HTTP/1.1\r\nHost: localhost\r\n\r\n"
            "GET /next HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", target)));
        while (client.receive_some()) {
            require(client.plain.size() <= payload.size() + 8192, "Bounded TLS file response");
        }
        return std::string(client.plain.begin(), client.plain.end());
    };
    require(exchange("revoke").empty() && permits == 2, "Revoked pending TLS read releases no file or later reply");
    require(exchange("short").empty(), "Short TLS pread fails closed before response headers");
    require(exchange("overflow").empty(), "Overflowing file range fails closed without retrying as queue pressure");
    const auto reply = exchange("ok");
    const auto sep = reply.find("\r\n\r\n");
    require(sep != reply.npos && reply.starts_with("HTTP/1.1 200 ") &&
            reply.substr(0, sep).contains(std::format("Content-Length: {}", payload.size())),
            "TLS file response retains declared size");
    const auto body = std::string_view(reply).substr(sep + 4);
    require(body.starts_with(payload) && body.substr(payload.size()).starts_with("HTTP/1.1 200 ") &&
            body.ends_with("\r\n\r\nafter-file"), "Paced TLS file preserves offset, bytes and pipelined request order");
    server.stop();
}

void test_http1_tls_record_deadline() {
    using namespace std::chrono_literals;
    const std::array<std::string_view, 1> names{"localhost"};
    auto id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    std::binary_semaphore entered(0), resume(0);
    http::Router router;
    router.add_websocket("/socket", {});
    router.add(http::Method::Get, "/hold", [&](const http::Request&) {
        entered.release();
        if (!resume.try_acquire_for(5s)) return http::Response::text("worker timeout", 500);
        return http::Response::text("done");
    });
    router.add(http::Method::Get, "/ping", [](const http::Request&) {
        return http::Response::text("done");
    }, {.nonblocking_fast_path = true});
    http::RequestPipelineConfig cfg;
    cfg.enable_tcp_tls = true;
    cfg.tls_pq_only = true;
    cfg.tls_identity = id;
    cfg.work_threads = 1;
    cfg.header_read_timeout_ms = 250;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);

    const auto ping = as_bytes("GET /ping HTTP/1.1\r\nHost: localhost\r\n\r\n");
    const auto reply = [](test::LoopbackTlsClient& conn) {
        while (conn.plain.empty()) conn.receive();
        const std::string_view msg(reinterpret_cast<const char*>(conn.plain.data()), conn.plain.size());
        require(msg.starts_with("HTTP/1.1 200 ") && msg.ends_with("\r\n\r\ndone"), "Complete TLS response");
        conn.plain.clear();
    };
    const auto closed = [](test::LoopbackTlsClient& conn) {
        while (conn.receive_some()) require(conn.plain.empty(), "No response to a partial request");
    };
    test::LoopbackTlsClient idle(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    test::LoopbackTlsClient worker(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    test::LoopbackTlsClient split(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    worker.send(ping);
    reply(worker);
    split.send(ping);
    reply(split);

    // TLS record fragments after protocol selection belong to that protocol.
    test::LoopbackTlsClient ws(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    constexpr std::array<std::uint8_t, 6> ws_ping{0x89, 0x80, 1, 2, 3, 4};
    auto finish_ws = ws.begin_record(ws_ping, 3, as_bytes(
        "GET /socket HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nOrigin: https://localhost\r\n\r\n"));
    while (ws.plain.empty()) ws.receive();
    require(std::string_view(reinterpret_cast<const char*>(ws.plain.data()), ws.plain.size()).starts_with("HTTP/1.1 101 "),
            "WebSocket upgrade finished");
    ws.plain.clear();
    test::LoopbackTlsClient h2(server.bound_port(), id->cert_chain_der.front(), "h2");
    std::string preface(http2::ClientPreface);
    preface.append("\x00\x00\x00\x04\x00\x00\x00\x00\x00", 9); // SETTINGS
    std::array<std::uint8_t, 17> h2_ping{0, 0, 8, 6, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8};
    auto finish_h2 = h2.begin_record(h2_ping, 3, as_bytes(preface));
    while (h2.plain.empty()) h2.receive();

    // The next record cannot be processed until the first request's worker finishes.
    worker.begin_record(ping, 3, as_bytes("GET /hold HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    require(entered.try_acquire_for(5s), "Worker started");
    split.expect_record_timeout(ping);
    require(server.stats().slow_clients_evicted_total == 1, "Only the incomplete record expires");
    resume.release();
    reply(worker);

    finish_ws();
    while (ws.plain.empty()) ws.receive();
    require(ws.plain.size() == 2 && ws.plain[0] == 0x8a && ws.plain[1] == 0, "WebSocket PONG after HTTP timeout");
    finish_h2();
    h2_ping[4] = 1; // ACK
    while (std::ranges::search(h2.plain, h2_ping).empty()) {
        require(h2.plain.size() < 4096, "Bound pending HTTP/2 frames before PING ACK");
        h2.receive();
    }
    h2.send_close_notify();

    // A complete Finished leaves the connection idle. Normal split delivery
    // still works, and a completed request returns to the keep-alive timeout.
    auto finish = idle.begin_record(ping, 4);
    finish();
    reply(idle);
    closed(worker);
    require(server.stats().slow_clients_evicted_total == 2, "Record deadline resumes after worker completion");
    idle.send(ping);
    reply(idle);
    idle.send_close_notify();
    closed(idle);
    require(server.stats().slow_clients_evicted_total == 2, "Authenticated close_notify is not a timeout");
    server.stop();
}

void test_http1_tls_backpressure() {
    using namespace std::chrono_literals;
    const std::array<std::string_view, 1> names{"localhost"};
    auto id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    auto payload = std::make_shared<std::vector<std::uint8_t>>(8 * 1024 * 1024 + 173);
    for (std::size_t i = 0; i < payload->size(); ++i) (*payload)[i] = static_cast<std::uint8_t>(i * 23 + i / 347);
    std::binary_semaphore requested(0);
    http::Router router;
    router.add(http::Method::Get, "/large", [&](const http::Request&) {
        requested.release();
        return http::Response::aeds_shared(payload, *payload);
    }, {.nonblocking_fast_path = true});
    router.add(http::Method::Get, "/ping", [](const http::Request&) {
        return http::Response::text("small");
    }, {.nonblocking_fast_path = true});
    http::RequestPipelineConfig cfg;
    cfg.enable_tcp_tls = true;
    cfg.tls_pq_only = true;
    cfg.tls_identity = id;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);

    test::LoopbackTlsClient stalled(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    test::LoopbackTlsClient peer(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    const auto ping = as_bytes("GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    stalled.send(as_bytes(
        "GET /large HTTP/1.1\r\nHost: localhost\r\n\r\n"
        "GET /ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"));
    require(requested.try_acquire_for(2s), "Start the large response before probing the same reactor");
    peer.send(ping);
    while (peer.receive_some()) require(peer.plain.size() < 8192, "Bound peer response size");
    const std::string_view small(reinterpret_cast<const char*>(peer.plain.data()), peer.plain.size());
    require(small.starts_with("HTTP/1.1 200 ") && small.ends_with("\r\n\r\nsmall"),
            "A peer finishes while the large TLS client is not reading");

    while (stalled.receive_some()) require(stalled.plain.size() < payload->size() + 8192, "Bound the large response");
    const std::string_view wire(reinterpret_cast<const char*>(stalled.plain.data()), stalled.plain.size());
    const auto sep = wire.find("\r\n\r\n");
    require(wire.starts_with("HTTP/1.1 200 ") && sep != wire.npos && wire.size() >= sep + 4 + payload->size(),
            "Large TLS response includes all records");
    require(std::ranges::equal(as_bytes(wire.substr(sep + 4, payload->size())), *payload),
            "Resuming a blocked ciphertext tail neither drops nor repeats bytes");
    const auto next = wire.substr(sep + 4 + payload->size());
    require(next.starts_with("HTTP/1.1 200 ") && next.ends_with("\r\n\r\nsmall"),
            "A buffered pipeline request follows the final large response record");
    server.stop();
}

void test_http1_sendfile_revocation() {
    std::atomic<unsigned> checks{0};
    http::Router router;
    router.add(http::Method::Get, "/revoked", [&](const http::Request&) {
        http::Response r;
        r.sendfile_fd = sys::FileFd::create_unlinked_temp();
        r.sendfile_fd.write_all(as_bytes("revoked"));
        r.sendfile_length = 7;
        r.sendfile_still_valid = [&] { ++checks; return false; };
        return r;
    });
    http::HttpServer server(router, {});
    server.bind_and_start("127.0.0.1", 0, 1);
    auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", server.bound_port(), 3000);
    sock.write_all(as_bytes("GET /revoked HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"));
    std::array<std::uint8_t, 512> out{};
    require(sock.read_some(out) == 0 && checks.load() == 1,
            "Revoked cleartext media releases neither headers nor a first sendfile burst");
    server.stop();
}

void test_http1_deferred_lifecycle() {
    using namespace std::chrono_literals;
    using Reply = http::Response::DeferredReply;
    using Resume = http::Response::DeferredResume;
    using Post = http::Response::DeferredPost;
    std::promise<Reply> retained_reply;
    std::promise<std::pair<Resume, Post>> retained_work;
    auto retained_ready = retained_work.get_future();
    std::promise<Reply> parked_reply;
    auto reply_ready = parked_reply.get_future();
    std::promise<std::pair<Resume, Post>> parked_work;
    auto work_ready = parked_work.get_future();
    std::atomic<unsigned> resumed{0}, leases{0};
    http::Router router;
    router.add(http::Method::Get, "/twice", [&](const auto&) {
        http::Response pending;
        pending.deferred_registration = std::make_shared<http::Response::DeferredRegistration>([&](Reply reply) {
            retained_reply.set_value(reply);
            reply(http::Response::text("first"), {});
            reply(http::Response::text("duplicate"), {});
            throw std::runtime_error("registration failed after synchronous completion");
        });
        return pending;
    }, {http::RatePolicy::Query});
    router.add(http::Method::Get, "/retained", [&](const auto&) {
        http::Response pending;
        pending.deferred_work = std::make_shared<http::Response::DeferredWorkRegistration>(
            [&](const auto&, std::stop_token, Resume resume, Post post) {
                retained_work.set_value({std::move(resume), std::move(post)});
            });
        return pending;
    }, {http::RatePolicy::Query});
    router.add(http::Method::Get, "/parked", [&](const auto&) {
        http::Response pending;
        pending.deferred_registration = std::make_shared<http::Response::DeferredRegistration>(
            [&](Reply reply) { parked_reply.set_value(std::move(reply)); });
        return pending;
    });
    router.add(http::Method::Get, "/work", [&](const auto&) {
        http::Response pending;
        pending.deferred_work = std::make_shared<http::Response::DeferredWorkRegistration>(
            [&](const auto&, std::stop_token, Resume resume, Post post) {
                parked_work.set_value({std::move(resume), std::move(post)});
            });
        return pending;
    });
    router.add(http::Method::Get, "/ok", [](const auto&) { return http::Response::text("fresh"); },
               {http::RatePolicy::Query});
    http::RequestPipelineConfig cfg;
    cfg.work_threads = 2;
    cfg.query_permits = 1;
    cfg.lease_is_current = [&] { ++leases; return true; };
    auto server = std::make_unique<http::HttpServer>(router, std::move(cfg));
    server->bind_and_start("127.0.0.1", 0, 1);
    auto request = [&](std::string_view path) {
        auto socket = sys::BlockingSocket::connect_tcp("127.0.0.1", server->bound_port(), 3000);
        socket.write_all(as_bytes(std::format("GET /{} HTTP/1.1\r\nHost: localhost\r\n\r\n", path)));
        return socket;
    };
    auto twice = request("twice");
    twice.write_all(as_bytes("GET /ok HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"));
    const auto first = read_loopback_response(twice, "GET");
    const auto second = read_loopback_response(twice, "GET");
    require(first.status == 200 && std::ranges::equal(first.body, as_bytes("first")) &&
            second.status == 200 && std::ranges::equal(second.body, as_bytes("fresh")),
            "A retained reply, duplicate call and exception leave the next pipelined query admissible");

    auto retained = request("retained");
    require(retained_ready.wait_for(3s) == std::future_status::ready, "Park a query with a single permit");
    auto [finish, submit] = retained_ready.get();
    auto duplicate = retained_reply.get_future().get();
    duplicate(http::Response::text("expired"), {});
    const auto port = server->bound_port();
    require(http_loopback_request(port, "GET", "/ok").status == 503,
            "A stale reply cannot release the parked query's permit");
    finish([srv = server.get()] {
        http::Request probe;
        probe.method = http::Method::Get;
        probe.path = "/ok";
        probe.remote_ip = "127.0.0.1";
        return http::Response::text("done", srv->dispatch_through_pipeline(probe).status == 503 ? 200 : 500);
    });
    require(read_loopback_response(retained, "GET").status == 200 &&
            !submit([] {}) && http_loopback_request(port, "GET", "/ok").status == 200,
            "Resumed work holds its permit until completion, independent of retained callbacks");

    auto awaiting_reply = request("parked");
    auto awaiting_work = request("work");
    require(reply_ready.wait_for(3s) == std::future_status::ready &&
            work_ready.wait_for(3s) == std::future_status::ready, "Park both forms of deferred completion");
    auto reply = reply_ready.get();
    auto [resume, post] = work_ready.get();
    server->stop();
    server->bind_and_start("127.0.0.1", 0, 1);
    auto late = [&] {
        require(!post([&] { ++resumed; }), "A prior listener cannot post to a replacement pool");
        resume([&] { ++resumed; return http::Response::text("expired"); });
        const auto before = leases.load();
        reply(http::Response::text("expired"), {});
        require(leases.load() == before, "An expired callback never enters the application pipeline");
    };
    late();
    const auto fresh = http_loopback_request(server->bound_port(), "GET", "/ok");
    require(fresh.status == 200 && std::ranges::equal(fresh.body, as_bytes("fresh")),
            "New listener accepts its own worker completions");
    server.reset();
    late();
    require(resumed == 0, "Late callbacks stay inert after restart and server destruction");
}

void test_http1_fragmented_body_pipeline() {
    http::Router router;
    router.add(http::Method::Post, "/frag", [](const http::Request& req) {
        check(req.cookie("session") == "test" && req.query_bounded("a", 32) == "A B",
              "Fragmented HTTP/1.1 retains decoded headers and query");
        return http::Response::bytes_owned(req.body, "application/octet-stream");
    });
    router.add(http::Method::Get, "/after", [](const http::Request&) { return http::Response::text("next"); });
    router.add(http::Method::Get, "/path/{value}", [](const http::Request& req) {
        return http::Response::text(std::format("{}|{}", req.path, req.query_bounded("q", 32).value_or("")));
    });
    http::HttpServer server(router,{});
    server.bind_and_start("127.0.0.1",0,1);
    auto socket = sys::BlockingSocket::connect_tcp("127.0.0.1",server.bound_port(),3000);
    socket.write_all(as_bytes("POST /frag?a=A+B HTTP/1.1\r\nHost: localhost\r\nCookie: session=test\r\nContent-Length: 9\r\n\r"));
    check(!socket.poll_readable(20), "An incomplete header delimiter is not rejected");
    socket.write_all(as_bytes("\nabc"));
    check(!socket.poll_readable(20), "An incomplete body does not dispatch");
    socket.write_all(as_bytes("def"));
    check(!socket.poll_readable(20), "A second fragment still does not dispatch early");
    socket.write_all(as_bytes("ghiGET /after HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"));
    auto one = read_loopback_response(socket, "POST");
    auto two = read_loopback_response(socket, "GET");
    check(one.status == 200 && std::ranges::equal(one.body, as_bytes("abcdefghi")) &&
          two.status == 200 && std::ranges::equal(two.body, as_bytes("next")),
          "HTTP/1.1 resumes body offsets and resets its scan for the pipelined request");
    for (const auto& [target, expected] : std::array{
        std::pair{"/path/a", "/path/a|"},
        std::pair{"/path/ab", "/path/ab|"},
        std::pair{"/path/abc", "/path/abc|"},
        std::pair{"/path/abcdefghijk", "/path/abcdefghijk|"},
        std::pair{"/path/file.aeds?q=a+b", "/path/file.aeds|a b"},
        std::pair{"/path/中文", "/path/中文|"},
        std::pair{"/path/%E4%B8%AD%E6%96%87", "/path/中文|"},
    }) {
        auto client = sys::BlockingSocket::connect_tcp("127.0.0.1", server.bound_port(), 3000);
        client.write_all(as_bytes(std::format("GET {} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n", target)));
        const auto result = read_loopback_response(client, "GET");
        check(result.status == 200 && std::ranges::equal(result.body, as_bytes(expected)),
              "HTTP/1.1 target fast path retains decoded UTF-8, dotted paths and queries");
    }
    server.stop();

    const std::array<std::string_view, 1> names{"localhost"};
    auto id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    http::RequestPipelineConfig cfg;
    cfg.enable_tcp_tls = true;
    cfg.tls_pq_only = true;
    cfg.tls_identity = id;
    cfg.work_threads = 2;
    http::HttpServer secure(router, std::move(cfg));
    secure.bind_and_start("127.0.0.1", 0, 1);
    auto exchange = [&](std::size_t n, std::string_view extra, std::string_view status) {
        test::LoopbackTlsClient client(secure.bound_port(), id->cert_chain_der.front(), "http/1.1");
        const auto header = std::format("POST /frag?a=A+B HTTP/1.1\r\nHost: localhost\r\nCookie: session=test\r\n"
                                        "{}Content-Length: {}\r\n\r\n", extra, n);
        std::string body(n, '\0');
        for (std::size_t i = 0; i < n; ++i) body[i] = static_cast<char>(i * 53 + i / 586);
        // Put the final body byte and a following request in one TLS record.
        client.send(as_bytes(header));
        client.send(as_bytes(std::string_view(body).substr(0, n - 1)));
        client.send(as_bytes(body.substr(n - 1) + "GET /after HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"));
        while (client.receive_some()) require(client.plain.size() < n + 8192, "Bound upload echo");
        const std::string_view result(reinterpret_cast<const char*>(client.plain.data()), client.plain.size());
        const auto sep = result.find("\r\n\r\n");
        require(result.starts_with(status) && sep != result.npos, "Fragmented mutations retain admission checks");
        if (status == "HTTP/1.1 200 ") {
            const auto content = result.substr(sep + 4);
            require(content.starts_with(body) && content.substr(n).starts_with("HTTP/1.1 200 "),
                    "Transferred upload excludes all pipeline bytes and retains the last body byte");
        }
        require(result.ends_with("\r\n\r\nnext"), "The next request survives a fragmented TLS upload");
    };
    // Both sides of the reactor turn budget, then a second large
    // request on a fresh connection to exercise the warmed spare.
    for (const auto n : {16383, 16384, 16385, 65535, 65536, 65537, 262143, 262144, 262145,
                         2 * 1024 * 1024, 2 * 1024 * 1024})
        exchange(n, "Origin: https://localhost\r\n", "HTTP/1.1 200 ");
    exchange(65537, "Early-Data: 1\r\n", "HTTP/1.1 425 ");
    exchange(65537, "Origin: https://other.example\r\n", "HTTP/1.1 403 ");
    exchange(65537, "Early-Data: unknown\r\n", "HTTP/1.1 425 ");
    exchange(65537, "Early-Data: 0\r\nearly-data: 1\r\n", "HTTP/1.1 425 ");
    exchange(65537, "Origin: https://localhost\r\norigin: https://localhost\r\n", "HTTP/1.1 403 ");
    exchange(65537, "Sec-Fetch-Site: same-origin\r\nsec-fetch-site: cross-site\r\n", "HTTP/1.1 403 ");
    secure.stop();
}

void test_http1_tls_input_lifetime() {
    using namespace std::chrono_literals;
    const std::array<std::string_view, 1> names{"localhost"};
    auto id = std::make_shared<crypto::TlsIdentity>(
        tls::generate_self_signed_mldsa65_identity("localhost", names, {}));
    std::string payload(65537, '\0');
    for (std::size_t i = 0; i < payload.size(); ++i) payload[i] = static_cast<char>(i * 19 + i / 313);
    std::binary_semaphore entered(0), resume(0);
    http::Router router;
    constexpr auto record = tls::Tls13TcpServer::kMaxRecordPlaintext;
    constexpr std::string_view wide_start = "GET /mark/wide HTTP/1.1\r\nHost: localhost\r\nX-Wide: ";
    constexpr auto fill = record - wide_start.size() - 4;
    router.add(http::Method::Get, "/mark/{id}", [](const http::Request& req) {
        if (req.path == "/mark/wide") {
            const auto field = req.header("X-Wide").value_or("");
            if (field.empty() || field.size() != (field.front() == 'L' ? fill : fill - 256) ||
                field.find_first_not_of(field.front()) != field.npos)
                return http::Response::text("corrupt header", 500);
            return http::Response::text(std::string(1, field.front()));
        }
        if (req.path == "/mark/clean" && (req.headers.size() != 1 || req.header("Cookie") ||
            req.header("Authorization") || req.header("Content-Length") || !req.body.empty())) {
            return http::Response::text("stale request", 500);
        }
        return http::Response::text(req.path);
    }, {.nonblocking_fast_path = true});
    router.add(http::Method::Post, "/work/{id}", [&](const http::Request& req) {
        const bool first = req.path == "/work/small";
        if (first) {
            entered.release();
            if (!resume.try_acquire_for(5s)) return http::Response::text("worker timeout", 500);
        }
        const auto expected = std::string_view(payload).substr(0, first ? 257 : payload.size());
        if (req.on_reactor_thread || !req.is_https || req.route_param("id") != (first ? "small" : "large") ||
            req.query_bounded("q", 16) != "a b" || req.cookie("session") != "test" ||
            req.header("Authorization") != "Bearer loopback-test-value" ||
            !std::ranges::equal(req.body.bytes(), as_bytes(expected))) {
            return http::Response::text("corrupt request", 500);
        }
        return http::Response::text(req.path);
    });
    router.add(http::Method::Get, "/limited", [](const http::Request&) {
        return http::Response::text("unexpected admission", 500);
    }, {.rate_policy = http::RatePolicy::Query, .nonblocking_fast_path = true});
    http::RequestPipelineConfig cfg;
    cfg.enable_tcp_tls = true;
    cfg.tls_pq_only = true;
    cfg.tls_identity = id;
    cfg.work_threads = 1;
    cfg.query_rate_per_sec = 0;
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);

    test::LoopbackTlsClient client(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    test::LoopbackTlsClient peer(server.bound_port(), id->cert_chain_der.front(), "http/1.1");
    const auto expect = [](test::LoopbackTlsClient& conn, std::string_view body, int status = 200) {
        for (;;) {
            require(conn.plain.size() < 16384, "Bound pending TLS replies");
            const std::string_view wire(reinterpret_cast<const char*>(conn.plain.data()), conn.plain.size());
            const auto end = wire.find("\r\n\r\n");
            if (end != wire.npos && wire.size() >= end + 4 + body.size()) {
                require(wire.starts_with(std::format("HTTP/1.1 {} ", status)) &&
                        wire.substr(0, end + 2).contains(std::format("\r\nContent-Length: {}\r\n", body.size())) &&
                        wire.substr(end + 4).starts_with(body), "Ordered, complete TLS pipeline response");
                conn.plain.erase(conn.plain.begin(), conn.plain.begin() + end + 4 + body.size());
                return;
            }
            conn.receive();
        }
    };
    for (auto* conn : {&client, &peer}) {
        conn->send(as_bytes("GET /mark/warm HTTP/1.1\r\nHost: localhost\r\n\r\n"));
        expect(*conn, "/mark/warm");
    }
    const auto probe = [&] {
        peer.send(as_bytes("GET /mark/probe HTTP/1.1\r\nHost: localhost\r\nX-Fill: " +
                           std::string(2048, 'z') + "\r\n\r\n"));
        expect(peer, "/mark/probe");
    };
    const auto post = [](std::string_view id, std::size_t size) {
        return std::format("POST /work/{}?q=a+b HTTP/1.1\r\nHost: localhost\r\nOrigin: https://localhost\r\n"
                           "Cookie: session=test\r\nAuthorization: Bearer loopback-test-value\r\n"
                           "Content-Length: {}\r\n\r\n", id, size);
    };

    // The second record leaves room in one read for the end of the first.
    // A reply on the preceding record proves the first read has taken place.
    const auto wide = [&](char c) {
        return std::string(wide_start) + std::string(c == 'L' ? fill : fill - 256, c) + "\r\n\r\n";
    };
    auto finish_wide = client.begin_record(as_bytes(wide('L') + wide('R')),
        record + tls::Tls13TcpServer::kRecordOverhead - 1,
        as_bytes("GET /mark/before HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    expect(client, "/mark/before");
    probe();
    finish_wide();
    expect(client, "L");
    expect(client, "R");

    // One authenticated record spans inline dispatch, worker handoff and a pending request.
    client.send(as_bytes("GET /mark/first HTTP/1.1\r\nHost: localhost\r\n\r\n" +
                         post("small", 257) + payload.substr(0, 257) + "GET /mark/next HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    require(entered.try_acquire_for(5s), "Worker received the small upload");
    probe(); // Reuse the same reactor's receive storage before the worker inspects its request.
    resume.release();
    expect(client, "/mark/first");
    expect(client, "/work/small");
    expect(client, "/mark/next");

    // Exceed both the retained field count and the vector capacity limit.
    // A following inline request must observe exactly its own Host field.
    for (unsigned count : {18u, 66u}) {
        auto request = post("large", payload.size());
        request.resize(request.size() - 2);
        for (unsigned i = 0; i < count; ++i)
            request += std::format("X-{}-{}: {}\r\n", std::string(72, 'k'), i, std::string(160, 'v'));
        request += "\r\n" + payload + "GET /mark/clean HTTP/1.1\r\nHost: localhost\r\n\r\n";
        client.send(as_bytes(request));
        expect(client, "/work/large");
        expect(client, "/mark/clean");
    }

    // Wait for a reply before completing each fragment, independent of TCP coalescing.
    client.send(as_bytes("GET /mark/idle HTTP/1.1\r\nHost: localhost\r\n\r\nGE"));
    expect(client, "/mark/idle");
    probe();
    client.send(as_bytes("T /mark/tail HTTP/1.1\r\nHost: localhost\r\n\r\n"));
    expect(client, "/mark/tail");
    client.send(as_bytes("GET /mark/begin HTTP/1.1\r\nHost: localhost\r\n\r\n" +
                         post("large", payload.size()) + payload.substr(0, 1)));
    expect(client, "/mark/begin");
    probe();
    client.send(as_bytes(std::string_view(payload).substr(1, payload.size() - 2)));
    client.send(as_bytes(payload.substr(payload.size() - 1) + "GET /mark/clean HTTP/1.1\r\nHost: localhost\r\n\r\n"
                         "GET /limited HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"));
    expect(client, "/work/large");
    expect(client, "/mark/clean");
    expect(client, "Too many requests.", 429);
    while (client.receive_some()) require(client.plain.empty(), "No data follows the last response");
    require(client.plain.empty(), "TLS pipeline closes without extra bytes");
    const auto stats = server.stats();
    require(stats.worker_pool_total == 4 && stats.rate_limited_total == 1, "Dispatch and admission occur once per request");
    server.stop();
}

void test_websocket_trusted_loopback_proxy() {
    using namespace std::chrono_literals;
    using Connection = std::shared_ptr<http::WebSocketConnection>;
    std::array<std::promise<Connection>, 2> opened;
    std::size_t next = 0;
    http::Router router;
    http::WebSocketHandler handler{};
    handler.on_open = [&](Connection conn, const http::Request&) {
        opened.at(next++).set_value(std::move(conn));
    };
    handler.authorize = [](const http::Request& req, http::Response& rejection) {
        check(req.is_https && req.scheme == "https" && req.remote_ip == "192.0.2.1",
              "The WebSocket authorizer receives the admitted HTTPS peer");
        if (req.cookie("session") == "test") return true;
        rejection = http::Response::text("Authentication required", 401);
        return false;
    };
    router.add_websocket("/wake", std::move(handler), true);
    http::RequestPipelineConfig cfg;
    cfg.trust_loopback_proxy = true;
    cfg.public_origin_authority = "blog.example.com";
    cfg.public_origin_scheme = "https";
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);

    auto connect = [&](std::string_view origin, std::string_view headers) {
        auto socket = sys::BlockingSocket::connect_tcp("127.0.0.1", server.bound_port(), 3000);
        socket.write_all(as_bytes(std::format(
            "GET /wake HTTP/1.1\r\nHost: blog.example.com\r\nConnection: Upgrade\r\nUpgrade: websocket\r\n"
            "Sec-WebSocket-Version: 13\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
            "Sec-WebSocket-Protocol: fsus-inbox-wake.v2\r\nOrigin: {}\r\n{}\r\n", origin, headers)));
        return socket;
    };
    auto upgrade = [&](std::string_view origin, std::string_view headers) {
        auto socket = connect(origin, headers);
        return read_loopback_response(socket, "GET");
    };
    constexpr std::string_view origin = "https://blog.example.com";
    constexpr std::string_view forwarded = "X-Forwarded-For: 192.0.2.1\r\nX-Forwarded-Proto: https\r\n";
    std::string authenticated(forwarded);
    authenticated += "Cookie: session=test\r\n";
    auto live = connect(origin, authenticated);
    auto accepted = read_loopback_response(live, "GET");
    check(accepted.status == 101 && accepted.header("Sec-WebSocket-Protocol") == "fsus-inbox-wake.v2",
          "Authenticated HTTPS browser upgrades work through the loopback proxy");
    auto ready = opened[0].get_future();
    require(ready.wait_for(3s) == std::future_status::ready, "Retain an upgraded socket on a publisher thread");
    auto retained = ready.get();
    for (std::uint8_t i = 0; i < 32; ++i) {
        require(retained->send_binary(std::array{i}), "Publish a burst of WebSocket frames");
    }
    for (std::uint8_t i = 0; i < 32; ++i) {
        std::array<std::uint8_t, 3> frame{};
        live.read_exact(frame);
        require(frame[0] == 0x82 && frame[1] == 1 && frame[2] == i, "Coalesced wakes preserve WebSocket order");
    }
    const std::vector<std::uint8_t> oversized(512 * 1024, 0x42);
    std::array<std::uint8_t, 1> extra{};
    require(!retained->send_binary(oversized) && live.read_some(extra) == 0,
            "An oversized frame wakes the reactor to close an otherwise idle socket");
    check(upgrade(origin, forwarded).status == 401, "Forwarded HTTPS still requires WebSocket authorization");
    check(upgrade("https://other.example.com", authenticated).status == 403, "Cross-origin upgrades are rejected");
    check(upgrade(origin, "Cookie: session=test\r\n").status == 400, "Missing forwarding headers are rejected");
    check(upgrade(origin, authenticated + "X-Forwarded-Proto: https\r\n").status == 400,
          "Duplicate forwarding headers are rejected");
    check(upgrade(origin, "X-Forwarded-For: 192.0.2.1\r\nX-Forwarded-Proto: http\r\n").status == 403,
          "Forwarded plaintext upgrades are rejected");

    auto closing = connect(origin, authenticated);
    require(read_loopback_response(closing, "GET").status == 101, "Upgrade a second socket for shutdown");
    auto connected = opened[1].get_future();
    require(connected.wait_for(3s) == std::future_status::ready, "Publisher acquired the shutdown socket");
    auto publisher = connected.get();
    std::latch start(2);
    std::jthread sender([&] {
        start.arrive_and_wait();
        for (int i = 0; i < 32 && publisher->send_text("pending"); ++i) {}
        publisher->close();
    });
    start.arrive_and_wait();
    server.stop();
    sender.join();
    require(!publisher->is_open() && !publisher->send_text("late") && !retained->send_text("late"),
            "Retained WebSockets detach cleanly from a stopped reactor");
}

void test_http2_integrated_pipeline() {
    using namespace http2;
    http::Router router;
    router.add(http::Method::Get, "/hello", [](const http::Request& req) {
        return http::Response::text(req.query_bounded("name", 32) == "V3" ? "hello V3" : "hello");
    });
    router.add(http::Method::Get, "/large", [](const http::Request&) {
        return http::Response::text(std::string(110'000, 'Z'));
    });
    router.add(http::Method::Get, "/gzip-test", [](const http::Request&) {
        auto r = http::Response::text(std::string(4096, 'G'), 200, "text/plain; charset=utf-8");
        r.allow_dynamic_gzip = true;
        return r;
    }, {http::RatePolicy::None, false, false, true});
    router.add(http::Method::Post, "/echo", [](const http::Request& req) {
        return http::Response::bytes_owned(req.body, "application/octet-stream");
    });
    router.add(http::Method::Get, "/no-content-type", [](const http::Request&) {
        return http::Response::text("untyped", 200, {});
    });

    std::string sf_payload(128 * 1024, '\0');
    for (std::size_t i = 0; i < sf_payload.size(); ++i) sf_payload[i] = static_cast<char>('A' + (i % 26));
    router.add(http::Method::Get, "/sendfile", [sf_payload](const http::Request&) {
        auto f = sys::FileFd::create_unlinked_temp();
        f.write_all(as_bytes(sf_payload));
        http::Response r;
        r.status = 200;
        r.set_content_type("application/octet-stream");
        r.sendfile_fd = std::move(f);
        r.sendfile_offset = 0;
        r.sendfile_length = sf_payload.size();
        r.sendfile_burst_bytes = 64 * 1024;
        r.sendfile_pace_bytes_per_sec = 8 * 1024 * 1024;
        return r;
    }, {http::RatePolicy::None, false, false, false});

    std::promise<void> started;
    auto started_ack = started.get_future();
    std::promise<void> unblock;
    auto gate = unblock.get_future().share();
    router.add(http::Method::Get, "/paused", [&](const http::Request&) {
        started.set_value();
        gate.wait();
        return http::Response::text("resumed");
    });

    std::promise<void> deferred_entered;
    auto deferred_entered_fut = deferred_entered.get_future();
    std::promise<void> deferred_cancelled;
    auto deferred_cancelled_fut = deferred_cancelled.get_future();
    router.add(http::Method::Get, "/deferred-cancel", [&](const http::Request& req) {
        check(req.allow_deferred_response, "HTTP/2 worker dispatch enables deferred responses");
        http::Response pending;
        pending.deferred_work = std::make_shared<http::Response::DeferredWorkRegistration>(
            [&](const http::Request&, std::stop_token cancel, http::Response::DeferredResume, http::Response::DeferredPost) {
                deferred_entered.set_value();
                std::jthread([cancel, &deferred_cancelled] {
                    for (int i = 0; i < 200 && !cancel.stop_requested(); ++i) {
                        std::this_thread::sleep_for(std::chrono::milliseconds(10));
                    }
                    if (cancel.stop_requested()) deferred_cancelled.set_value();
                }).detach();
            });
        return pending;
    }, {http::RatePolicy::None, false, false, false, true});

    constexpr http::RouteMetadata inline_read{http::RatePolicy::Query, false, false, true};
    std::atomic<unsigned> shield_visits{0}, inline_visits{0}, worker_visits{0};
    router.add(http::Method::Get, "/fast-read", [](const http::Request& req) {
        return http::Response::text(req.on_reactor_thread ? "inline" : "worker");
    }, inline_read);
    router.add(http::Method::Get, "/cold-read/{id:int}", [&](const http::Request& req) {
        if (req.on_reactor_thread) {
            ++inline_visits;
            return http::Response::defer_to_work_pool(http::WorkerLane::ColdArticle);
        }
        ++worker_visits;
        return http::Response::text(req.route_i32("id") == 7 && req.allow_deferred_response ? "resumed once" : "missing");
    }, inline_read);

    http::RequestPipelineConfig cfg;
    cfg.lease_is_current = []() { return true; };
    cfg.work_threads = 4;
    cfg.pre_route_shield = [&](const http::Request& req) -> std::optional<http::Response> {
        if (req.path == "/cold-read/7") ++shield_visits;
        return std::nullopt;
    };
    http::HttpServer server(router, std::move(cfg));
    server.bind_and_start("127.0.0.1", 0, 1);
    const auto port = server.bound_port();

    // 1. Both HTTP/1.1 and HTTP/2 prior knowledge share the exact same HttpServer port
    auto h1_res = http_loopback_request(port, "GET", "/hello?name=V3");
    check(h1_res.status == 200 && h1_res.header("Content-Type") == "text/plain; charset=utf-8" &&
          std::ranges::equal(h1_res.body, as_bytes("hello V3")),
          "HTTP/1.1 continues working on unified HttpServer port");
    const auto h1_untyped = http_loopback_request(port, "GET", "/no-content-type");
    check(h1_untyped.status == 200 && !h1_untyped.header("Content-Type") &&
          std::ranges::equal(h1_untyped.body, as_bytes("untyped")),
          "HTTP/1.1 omits an explicitly empty media type");

    // 1b. HTTP/1.1 adaptive large-body direct-recv (512 KiB POST) + keep-alive buffer reclamation + pipelined GET
    {
        std::string h1_big(512 * 1024 + 37, '\0');
        for (std::size_t i = 0; i < h1_big.size(); ++i) {
            h1_big[i] = static_cast<char>((i * 73 + 19) & 255);
        }
        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 3000);
        const std::string post_req = std::format(
            "POST /echo HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n",
            port, h1_big.size());
        sock.write_all(as_bytes(post_req));
        sock.write_all(as_bytes(h1_big));
        auto post_resp = read_loopback_response(sock, "POST");
        check(post_resp.status == 200 && std::ranges::equal(post_resp.body, as_bytes(h1_big)),
              "HTTP/1.1 adaptive 64 KiB direct-recv echoes 512 KiB POST bit-exact");
        // Reuse same keep-alive socket after post-request buffer shrink
        const std::string follow_get = std::format(
            "GET /hello?name=V3 HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\n\r\n", port);
        sock.write_all(as_bytes(follow_get));
        auto get_resp = read_loopback_response(sock, "GET");
        check(get_resp.status == 200 && std::ranges::equal(get_resp.body, as_bytes("hello V3")),
              "HTTP/1.1 keep-alive connection stays healthy after large-body buffer shrink");
    }

    const std::vector<std::string> common{"--silent", "--show-error", "--fail", "--noproxy", "*",
        "--http2-prior-knowledge", "--max-time", "6", "--dump-header", "-"};
    auto request = [&](std::string_view path, std::span<const std::string> options = {},
                       std::span<const std::uint8_t> stdin_bytes = {}, std::size_t max_out = 256 * 1024) {
        auto args = common;
        args.insert(args.end(), options.begin(), options.end());
        args.push_back(std::format("http://127.0.0.1:{}{}", port, path));
        auto result = sys::run_subprocess("/usr/bin/curl", args, {}, stdin_bytes, 7000, max_out);
        const std::string text(result.stdout_bytes.begin(), result.stdout_bytes.end());
        check(result.exit_code == 0 && !result.timed_out && text.starts_with("HTTP/2 200"),
              std::format("curl HTTP/2 request failed for {}", path));
        return text;
    };

    check(request("/hello?name=V3").ends_with("\r\n\r\nhello V3"), "Integrated HTTP/2 GET reaches the router");
    const std::array<std::string, 1> head{"--head"};
    const auto headers = request("/hello", head);
    check(headers.ends_with("\r\n\r\n") && headers.contains("content-length: 5\r\n") &&
          headers.contains("content-type: text/plain; charset=utf-8\r\n") &&
          headers.contains("x-content-type-options: nosniff\r\n") &&
          headers.contains("x-fsus-trace-id: "),
          "Integrated HTTP/2 HEAD sends security/trace headers and no DATA");
    const auto h2_untyped = request("/no-content-type");
    check(!h2_untyped.contains("\r\ncontent-type:") && h2_untyped.ends_with("\r\n\r\nuntyped"),
          "HTTP/2 omits an explicitly empty media type");
    check(request("/large").ends_with(std::string(110'000, 'Z')), "Integrated HTTP/2 GET crosses the initial window");

    // Gzip negotiation over integrated HTTP/2
    {
        const std::array<std::string, 2> gz_hdr{"-H", "Accept-Encoding: gzip"};
        const auto resp = request("/gzip-test", gz_hdr);
        const auto sep = resp.find("\r\n\r\n");
        check(sep != std::string::npos && resp.substr(0, sep).contains("content-encoding: gzip"),
              "Integrated HTTP/2 dynamic gzip header emitted");
        const auto body_bytes = as_bytes(std::string_view(resp).substr(sep + 4));
        auto ungz = zip::gzip_decompress(body_bytes);
        check(ungz.has_value() && ungz->size() == 4096 && (*ungz)[0] == 'G',
              "Integrated HTTP/2 dynamic gzip payload decompresses bit-exact");
    }

    // Progressive paced sendfile_fd delivery over integrated HTTP/2!
    const auto h2_file = request("/sendfile");
    check(h2_file.contains("\r\ncontent-type: application/octet-stream\r\n") && h2_file.ends_with(sf_payload),
          "Integrated HTTP/2 delivers paced 128 KiB sendfile_fd byte-for-byte");

    // 190 KB binary POST + 5 MB POST exceeding the old 4 MiB cap
    const std::array<std::string, 2> post{"--data-binary", "@-"};
    std::string upload(190'001, '\0');
    for (std::size_t i = 0; i < upload.size(); ++i) {
        upload[i] = static_cast<char>((i * 131 + i / 251) & 255);
    }
    check(request("/echo", post, as_bytes(upload)).ends_with(upload),
          "Integrated HTTP/2 binary POST crosses receive-buffer and flow-control boundaries byte-for-byte");

    std::string big_upload(5 * 1024 * 1024 + 17, 'Q');
    check(request("/echo", post, as_bytes(big_upload), 6 * 1024 * 1024).ends_with(big_upload),
          "Integrated HTTP/2 supports >4 MiB uploads and downloads matching HTTP/1.1 budget");

    // Paused blocking route on WorkPool does not block unrelated HTTP/2 or HTTP/1.1 requests
    auto paused = std::async(std::launch::async, [&] { return request("/paused"); });
    try {
        check(started_ack.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
              "Integrated HTTP/2 worker enters gated route");
        check(request("/hello?name=V3").ends_with("\r\n\r\nhello V3"),
              "A paused HTTP/2 handler does not block unrelated HTTP/2 I/O");
    } catch (...) {
        unblock.set_value();
        paused.wait();
        throw;
    }
    unblock.set_value();
    check(paused.get().ends_with("\r\n\r\nresumed"), "Integrated HTTP/2 gated route completes after release");

    // Inline fast-path vs ColdArticle offload retaining single shield check
    check(request("/fast-read").ends_with("\r\n\r\ninline"), "Integrated HTTP/2 nonblocking route runs inline on I/O reactor");
    check(request("/cold-read/7").ends_with("\r\n\r\nresumed once") &&
          shield_visits == 1 && inline_visits == 1 && worker_visits == 1,
          "Integrated HTTP/2 cold lane retains admission without a second shield check");

    // Raw HTTP/2 wire check: fragmented preface + deferred_work RST_STREAM cancellation + PING ACK
    {
        auto h2_frame = [](std::uint8_t type, std::uint8_t flags, std::uint32_t stream,
                           std::span<const std::uint8_t> payload = {}) {
            std::vector<std::uint8_t> out(FrameHeaderSize + payload.size());
            (void)write_frame_header(std::span<std::uint8_t, FrameHeaderSize>(out.data(), FrameHeaderSize),
                                     static_cast<std::uint32_t>(payload.size()), type, flags, stream);
            if (!payload.empty()) std::memcpy(out.data() + FrameHeaderSize, payload.data(), payload.size());
            return out;
        };
        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 3000);
        sock.write_all(as_bytes("PRI * HTTP/"));
        check(!sock.poll_readable(20), "Fragmented HTTP/2 preface on shared port waits without premature response");
        sock.write_all(as_bytes("2.0\r\n\r\nSM\r\n\r\n"));
        sock.write_all(h2_frame(4, 0, 0)); // Empty peer SETTINGS
        // Build HEADERS for GET /deferred-cancel
        std::vector<std::uint8_t> blk = from_hex("828641096c6f63616c686f7374").value();
        blk.push_back(0x04); // static :path
        constexpr std::string_view p = "/deferred-cancel";
        blk.push_back(static_cast<std::uint8_t>(p.size()));
        for (char c : p) blk.push_back(static_cast<std::uint8_t>(c));
        sock.write_all(h2_frame(1, 5, 1, blk));
        check(deferred_entered_fut.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
              "HTTP/2 deferred_work entered on shared worker pool");
        constexpr std::array<std::uint8_t, 4> cancel_code{0, 0, 0, 8};
        constexpr std::array<std::uint8_t, 8> ping_data{'p', 'i', 'n', 'g', '1', '2', '3', '4'};
        sock.write_all(h2_frame(3, 0, 1, cancel_code));
        sock.write_all(h2_frame(6, 0, 0, ping_data));
        check(deferred_cancelled_fut.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
              "HTTP/2 RST_STREAM triggers stop_token for parked deferred_work");
        bool saw_ping_ack = false;
        for (int i = 0; i < 8 && !saw_ping_ack; ++i) {
            std::array<std::uint8_t, 9> hdr{};
            sock.read_exact(hdr);
            const std::size_t len = (std::size_t{hdr[0]} << 16) | (std::size_t{hdr[1]} << 8) | hdr[2];
            std::vector<std::uint8_t> pay(len);
            if (len > 0) sock.read_exact(pay);
            if (hdr[3] == 6 && (hdr[4] & 1) != 0 && std::ranges::equal(pay, ping_data)) saw_ping_ack = true;
        }
        check(saw_ping_ack, "HTTP/2 connection stays healthy after RST_STREAM cancellation");

        // Graceful shutdown emits GOAWAY(NO_ERROR) to connected HTTP/2 peer!
        auto stats = server.stats();
        check(stats.h2_connections_total >= 1 && stats.h2_streams_total >= 10 &&
              stats.pressure_level == http::ServerPressureLevel::Normal,
              "HttpServerStats records HTTP/2 connections, streams, and live pressure level");
        server.stop();
        bool saw_goaway = false;
        try {
            for (int i = 0; i < 4 && !saw_goaway; ++i) {
                std::array<std::uint8_t, 9> hdr{};
                sock.read_exact(hdr);
                const std::size_t len = (std::size_t{hdr[0]} << 16) | (std::size_t{hdr[1]} << 8) | hdr[2];
                std::vector<std::uint8_t> pay(len);
                if (len > 0) sock.read_exact(pay);
                if (hdr[3] == 7 && len >= 8 && pay[4] == 0 && pay[5] == 0 && pay[6] == 0 && pay[7] == 0) {
                    saw_goaway = true;
                }
            }
        } catch (...) {}
        check(saw_goaway, "HttpServer::stop() emits graceful GOAWAY(NO_ERROR) on live HTTP/2 connections");
    }

    // 2. Kill-switch: enable_http2 = false rejects HTTP/2 prior-knowledge preface as bad HTTP/1.1
    {
        http::RequestPipelineConfig no_h2_cfg;
        no_h2_cfg.enable_http2 = false;
        http::HttpServer h1_only(router, std::move(no_h2_cfg));
        h1_only.bind_and_start("127.0.0.1", 0, 1);
        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", h1_only.bound_port(), 2000);
        sock.write_all(as_bytes(ClientPreface));
        auto resp = read_loopback_response(sock, "PRI");
        check(resp.status == 400, "enable_http2=false rejects h2c preface cleanly with HTTP/1.1 400");
        h1_only.stop();
    }

    // 3. Live closed-loop pressure adaptation: saturating query_limiter pushes dynamic SETTINGS(16) over wire
    {
        http::Router pressure_router;
        std::atomic<int> in_hold{0};
        std::promise<void> all_entered;
        auto all_entered_fut = all_entered.get_future();
        std::promise<void> release_hold;
        auto release_fut = release_hold.get_future().share();
        pressure_router.add(http::Method::Get, "/hold", [&](const http::Request&) {
            if (in_hold.fetch_add(1, std::memory_order_acq_rel) + 1 == 4) {
                all_entered.set_value();
            }
            release_fut.wait();
            return http::Response::text("released");
        }, {http::RatePolicy::Query, false, false, false});

        http::RequestPipelineConfig pcfg;
        pcfg.query_permits = 4;
        pcfg.work_threads = 6;
        pcfg.idle_keepalive_timeout_ms = 200; // 50ms periodic sweep for fast deterministic test
        pcfg.adaptive_transport = true;
        http::HttpServer pserver(pressure_router, std::move(pcfg));
        pserver.bind_and_start("127.0.0.1", 0, 1);

        auto h2_frame = [](std::uint8_t type, std::uint8_t flags, std::uint32_t stream,
                           std::span<const std::uint8_t> payload = {}) {
            std::vector<std::uint8_t> out(FrameHeaderSize + payload.size());
            (void)write_frame_header(std::span<std::uint8_t, FrameHeaderSize>(out.data(), FrameHeaderSize),
                                     static_cast<std::uint32_t>(payload.size()), type, flags, stream);
            if (!payload.empty()) std::memcpy(out.data() + FrameHeaderSize, payload.data(), payload.size());
            return out;
        };

        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", pserver.bound_port(), 3000);
        sock.write_all(as_bytes(ClientPreface));
        sock.write_all(h2_frame(4, 0, 0)); // Peer empty SETTINGS
        sock.write_all(h2_frame(4, 1, 0)); // Peer SETTINGS ACK for initial server SETTINGS

        // Drain server's initial SETTINGS + WINDOW_UPDATE + SETTINGS ACK
        for (int i = 0; i < 3; ++i) {
            std::array<std::uint8_t, 9> hdr{};
            sock.read_exact(hdr);
            const std::size_t len = (std::size_t{hdr[0]} << 16) | (std::size_t{hdr[1]} << 8) | hdr[2];
            if (len > 0) {
                std::vector<std::uint8_t> pay(len);
                sock.read_exact(pay);
            }
        }

        // Open 4 concurrent /hold streams to saturate query_limiter (4/4 = 100% -> High pressure)
        std::vector<std::uint8_t> hold_blk = from_hex("828641096c6f63616c686f7374").value();
        hold_blk.push_back(0x04);
        constexpr std::string_view hp = "/hold";
        hold_blk.push_back(static_cast<std::uint8_t>(hp.size()));
        for (char c : hp) hold_blk.push_back(static_cast<std::uint8_t>(c));
        for (std::uint32_t id : {1u, 3u, 5u, 7u}) {
            sock.write_all(h2_frame(1, 5, id, hold_blk));
        }

        try {
            check(all_entered_fut.wait_for(std::chrono::seconds(3)) == std::future_status::ready,
                  "All 4 /hold streams saturated query_limiter");
            bool saw_throttled_settings = false;
            for (int i = 0; i < 8 && !saw_throttled_settings; ++i) {
                check(sock.poll_readable(1500), "Reactor periodic sweep pushes adaptive SETTINGS under High pressure");
                std::array<std::uint8_t, 9> hdr{};
                sock.read_exact(hdr);
                const std::size_t len = (std::size_t{hdr[0]} << 16) | (std::size_t{hdr[1]} << 8) | hdr[2];
                std::vector<std::uint8_t> pay(len);
                if (len > 0) sock.read_exact(pay);
                if (hdr[3] == 4 && hdr[4] == 0) {
                    for (std::size_t off = 0; off + 6 <= pay.size(); off += 6) {
                        const std::uint16_t k = static_cast<std::uint16_t>((std::uint16_t{pay[off]} << 8) | pay[off + 1]);
                        const std::uint32_t v = (std::uint32_t{pay[off + 2]} << 24) | (std::uint32_t{pay[off + 3]} << 16) |
                                                (std::uint32_t{pay[off + 4]} << 8) | pay[off + 5];
                        if (k == 3 && v == 16) saw_throttled_settings = true;
                    }
                }
            }
            const auto pstats = pserver.stats();
            check(saw_throttled_settings &&
                  pstats.pressure_level == http::ServerPressureLevel::High &&
                  pstats.h2_settings_adjustments_total >= 1,
                  "Live closed-loop pressure pushes SETTINGS(MAX_CONCURRENT_STREAMS=16) and updates stats");
        } catch (...) {
            release_hold.set_value();
            pserver.stop();
            throw;
        }
        release_hold.set_value();
        bool recovered = false;
        for (int i = 0; i < 30; ++i) {
            if (pserver.stats().pressure_level == http::ServerPressureLevel::Normal) {
                recovered = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
        check(recovered, "Server pressure level recovers smoothly to Normal after saturation clears");
        pserver.stop();
    }

    std::cout << "  [PASS] Integrated HTTP/2 Pipeline (Shared Port h1+h2c, 512KB H1 Direct-Recv, Gzip, 128KB Paced Sendfile, 5MB POST, Cold/Deferred+RST Cancel, Live Pressure SETTINGS, Graceful GOAWAY, Kill-Switch)\n";
}

void check_web_dist_replacements() {
    namespace fs = std::filesystem;
    const auto tmp = fs::canonical(fs::temp_directory_path()) /
                     std::format("fsus-static-{}-{}", sys::current_pid(), monotonic_ns());
    require(fs::create_directory(tmp), "Create isolated web dist fixture");
    struct Cleanup {
        fs::path path;
        ~Cleanup() { std::error_code ec; fs::remove_all(path, ec); }
    } cleanup{tmp};

    const auto releases = tmp / "releases";
    const auto root = releases / "dist";
    fs::create_directories(root / "assets/favicon");
    fs::create_directory(root / "public");
    auto write = [](const fs::path& path, std::string_view text) {
        std::ofstream file(path, std::ios::binary);
        file << text;
        file.close();
        require(file.good(), "Write static asset fixture");
    };
    write(root / "index.html", "first index");
    write(root / "assets/main.js", "first script");
    write(root / "favicon.ico", "root icon");
    write(root / "assets/favicon/favicon.ico", "asset icon");
    write(root / "public/favicon.ico", "public icon");

    http::Router router;
    http::RequestPipelineConfig cfg;
    cfg.web_dist_dir = root.string();
    http::HttpServer server(router, cfg);
    server.bind_and_start("127.0.0.1", 0, 1);
    const auto port = server.bound_port();
    constexpr std::string_view immutable = "public, max-age=31536000, immutable";
    constexpr std::string_view daily = "public, max-age=86400";
    auto check_asset = [&](std::string_view path, std::string_view expected, std::string_view mime,
                           std::optional<std::string_view> cache = {}) {
        const auto response = http_loopback_request(port, "GET", path);
        require(response.status == 200 && response.header("Content-Type") == mime &&
                response.header("Cache-Control") == cache &&
                response.header("Content-Length") == std::to_string(expected.size()) &&
                std::ranges::equal(response.body, as_bytes(expected)), std::format("Static GET {}", path));
    };
    // A deployment may address the dist through a symlink in its configured parent path.
    const auto release_link = tmp / "current";
    fs::create_directory_symlink(releases, release_link);
    auto through_parent = sys::try_open_static_file((release_link / "dist").string(), "assets/main.js");
    require(through_parent && through_parent->size == 12 &&
            std::ranges::equal(through_parent->file.read_all(), as_bytes("first script")),
            "A trusted configured ancestor can name the current dist");
    check_asset("/", "first index", "text/html; charset=utf-8");
    check_asset("/assets/main.js", "first script", "text/javascript; charset=utf-8", immutable);
    check_asset("/favicon.ico", "root icon", "image/x-icon", daily);
    fs::remove(root / "favicon.ico");
    check_asset("/favicon.ico", "asset icon", "image/x-icon", daily);
    check_asset("/assets/favicon/favicon.ico", "asset icon", "image/x-icon", daily);
    fs::remove(root / "assets/favicon/favicon.ico");
    check_asset("/favicon.ico", "public icon", "image/x-icon", daily);
    fs::remove(root / "public/favicon.ico");
    for (const auto path : {"/favicon.ico", "/missing", "/assets/missing.js", "/assets", "/assets/favicon/"}) {
        require(http_loopback_request(port, "GET", path).status == 404, "Missing static asset");
    }

    http::Request request;
    request.path = "/assets/main.js";
    auto previous = server.dispatch_through_pipeline(request);
    auto copied = previous;
    require(copied.sendfile_fd.valid() && copied.sendfile_fd.native() != previous.sendfile_fd.native(),
            "Copying a file response independently owns the same opened file");
    auto previous_fd = std::move(previous.sendfile_fd);
    require(!previous.sendfile_fd.valid(), "A moved response never closes the transferred file");
    require(previous.status == 200 && previous_fd.valid(), "Static response owns its open file");
    write(root / "assets/staged.js", "replacement script");
    fs::rename(root / "assets/staged.js", root / "assets/main.js");
    check_asset("/assets/main.js", "replacement script", "text/javascript; charset=utf-8", immutable);
    require(previous.sendfile_length == previous_fd.fstat_info().size &&
            std::ranges::equal(previous_fd.read_all(), as_bytes("first script")),
            "Pending response retains its selected version and matching length after a file rename");
    previous_fd.close();
    require(std::ranges::equal(copied.sendfile_fd.read_all(), as_bytes("first script")),
            "A response copy survives both pathname replacement and original descriptor release");

    fs::rename(root, tmp / "retired");
    fs::create_directories(root / "assets");
    write(root / "assets/main.js", "new release");
    check_asset("/assets/main.js", "new release", "text/javascript; charset=utf-8", immutable);
    auto socket = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 5000);
    socket.write_all(as_bytes("HEAD /assets/main.js HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n"));
    const auto head = read_loopback_response(socket, "HEAD");
    std::array<std::uint8_t, 1> trailing{};
    require(head.status == 200 && head.header("Content-Length") == "11" &&
            head.header("Content-Type") == "text/javascript; charset=utf-8" &&
            head.header("Cache-Control") == immutable && socket.read_some(trailing) == 0,
            "Static HEAD serves the new dist metadata and ends before any body bytes");
}

std::vector<std::uint8_t> check_related_reading_order(server::Publications& publications, const auto& dispatch) {
    auto snapshot = std::make_shared<server::PublicSnapshot>();
    snapshot->generation = 4;
    snapshot->generation_header = "4";
    // The date order deliberately differs from the ID tie-break order.
    for (int id : {30, 60, 80, 40, 90, 10, 70, 20, 100, 50}) {
        const auto pos = static_cast<std::uint32_t>(snapshot->articles.size());
        auto& article = snapshot->articles.emplace_back();
        article.id = id;
        article.revision_text = std::make_shared<const contracts::PublishedRevisionText>(
            contracts::PublishedRevisionText{std::format("Article {}", id), {}, std::format("Summary of article {}", id)});
        article.created_at_ms = 1000 - pos;
        article.published_generation = 1;
        article.category_id = 1;
        article.category_name = id == 70 ? "" : "Systems";
        if (id == 40 || id == 10 || id == 20) article.tags.push_back({1, "Network"});
        if (id == 40 || id == 10 || id == 30) article.tags.push_back({2, "Storage"});
        snapshot->article_index_by_id[id] = pos;
        snapshot->articles_by_category[1].push_back(pos);
        for (const auto& tag : article.tags) snapshot->articles_by_tag[tag.id].push_back(pos);
    }
    publications.store_snapshot(snapshot);

    const auto path = [](int id) { return std::format("/api/binary/article/{}/related.aeds", id); };
    const auto entry = [&](int id, std::string_view reason) {
        const auto& article = snapshot->articles.at(snapshot->article_index_by_id.at(id));
        return contracts::RelatedReadingEntry{id, article.created_at_ms, article.title(), article.summary(), reason};
    };
    const auto verify = [&](int source, int older, int newer, std::initializer_list<contracts::RelatedReadingEntry> related,
                            std::string query = "publication=1") {
        const auto response = dispatch(http::Method::Get, path(source), std::move(query));
        const auto expected = contracts::encode_related_reading_frame(snapshot->generation,
            entry(older, "chronological"), entry(newer, "chronological"), related);
        require(response.status == 200 && std::ranges::equal(resp_body_span(response), expected),
                "Related reading returns the ranked six, their reasons and chronological neighbors");
    };
    const auto verify_neighbors = [&](int source, std::optional<int> older, std::optional<int> newer) {
        const auto neighbor = [&](std::optional<int> id) -> std::optional<contracts::RelatedReadingEntry> {
            if (!id) return std::nullopt;
            auto item = entry(*id, "chronological");
            item.summary.reset();
            return item;
        };
        auto expected = contracts::encode_related_reading_frame(snapshot->generation, neighbor(older), neighbor(newer), {});
        const auto response = dispatch(http::Method::Get, path(source), "publication=1&neighbors=1");
        require(response.status == 200 && resp_header(response, wire::headers::SearchIndexGeneration) == snapshot->generation_header &&
                std::ranges::equal(resp_body_span(response), expected),
                "Compact reading returns the chronological neighbors without ranks or summaries");
        return expected;
    };
    const auto ranked_40 = {entry(10, "Storage"), entry(30, "Storage"), entry(20, "Network"),
                            entry(100, "Systems"), entry(90, "Systems"), entry(80, "Systems")};
    verify(40, 90, 80, ranked_40);
    (void)verify_neighbors(40, 90, 80);
    verify(40, 90, 80, ranked_40, "");
    (void)verify_neighbors(70, 20, 10);
    verify(70, 20, 10, {entry(100, "category"), entry(90, "category"), entry(80, "category"),
                        entry(60, "category"), entry(50, "category"), entry(40, "category")});
    (void)verify_neighbors(30, 60, std::nullopt);
    (void)verify_neighbors(50, std::nullopt, 100);

    for (const auto& [query, status] : {std::pair{"publication=2&neighbors=1", 409},
                                      std::pair{"neighbors=1", 400},
                                      std::pair{"publication=1&neighbors=0", 400},
                                      std::pair{"publication=1&neighbors=", 400},
                                      std::pair{"publication=1&neighbors=1&neighbors=1", 400},
                                      std::pair{"publication=1&publication=1&neighbors=1", 400}}) {
        check(dispatch(http::Method::Get, path(40), query).status == status,
              std::format("Compact reading rejects query {} with {}", query, status));
    }
    check(dispatch(http::Method::Get, path(999), "publication=1&neighbors=1").status == 404 &&
          dispatch(http::Method::Get, path(999), "neighbors=0").status == 404,
          "Compact reading preserves article lookup before validating its selector");

    snapshot = std::make_shared<server::PublicSnapshot>();
    snapshot->generation = 5;
    snapshot->generation_header = "5";
    const auto append = [&](int id) {
        const auto pos = static_cast<std::uint32_t>(snapshot->articles.size());
        auto& article = snapshot->articles.emplace_back();
        article.id = id;
        article.revision_text = std::make_shared<const contracts::PublishedRevisionText>(
            contracts::PublishedRevisionText{std::format("Article {}", id), {}, {}});
        article.created_at_ms = 1000 - pos;
        article.published_generation = 1;
        article.category_id = 1;
        article.tags.push_back({1, "Network"});
        snapshot->article_index_by_id[id] = pos;
        snapshot->articles_by_category[1].push_back(pos);
        snapshot->articles_by_tag[1].push_back(pos);
    };
    append(1);
    append(5000);
    for (int id = 2; id <= 119; ++id) append(id);
    append(2000); // The 121st member remains eligible.
    append(3000);
    append(4000);
    publications.store_snapshot(snapshot);

    const auto best = {entry(2000, "Network"), entry(119, "Network"), entry(118, "Network"),
                       entry(117, "Network"), entry(116, "Network"), entry(115, "Network")};
    verify(5000, 2, 1, best);
    verify(3000, 4000, 2000, {entry(5000, "Network"), entry(2000, "Network"), entry(119, "Network"),
                              entry(118, "Network"), entry(117, "Network"), entry(116, "Network")});
    (void)verify_neighbors(40, 41, 39);
    return verify_neighbors(5000, 2, 1);
}

void test_http_pipeline_router_gzip_and_live_reactor() {
    {
        constexpr std::string_view html = "text/html; charset=utf-8";
        auto response = http::Response::html_shared_gz({}, {}, {});
        check(response.content_type() == html && http::Response::html_shared({}, {}).content_type() == html,
              "Shared HTML response factories select the canonical media type");
        std::string custom = "application/x-fsus-fixture; parameter=source";
        response.set_content_type(custom);
        auto copy = response;
        custom.clear();
        response.set_content_type("");
        check(copy.content_type() == "application/x-fsus-fixture; parameter=source" && response.content_type().empty(),
              "Response copies own custom media types and an explicit empty type");
        for (auto type : {std::string_view("text/javascript; charset=utf-8"),
                          std::string_view("text/css; charset=utf-8"), wire::Aeds::ContentType}) {
            response.set_content_type(type);
            check(response.content_type() == type, "Media type replacement preserves the exact bytes");
        }
    }

    check_web_dist_replacements();
    auto caps = server::SiteCapabilities{};
    std::string origin = std::format("{}://127.0.0.1:5080", "http");
    caps.public_origin = origin;
    caps.public_scheme = "http";
    caps.public_authority = "127.0.0.1:5080";
    caps.admin_enabled = true;
    caps.local_search_corpus = true;
    caps.wide_search_corpus = true;
    caps.public_hot_articles = true;

    auto kp = crypto::p256_generate_keypair();
    caps.current_signing_key_id = "k-2026";
    caps.integrity_keys.push_back(server::IntegrityKeyConfig{
        "k-2026",
        base64url_encode(kp.spki_der),
        "ECDSA_P256_SHA256",
        1,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
    });

    pg::PgConnectionConfig dummy_pg;
    pg::InstanceLease lease(dummy_pg);
    pg::PgPool pool(dummy_pg, 4);
    server::Publications publications(caps, lease);

    auto snap = std::make_shared<server::PublicSnapshot>();
    snap->generation = 3;
    snap->generation_header = "3";
    snap->seo.title = "FsusBlog V3";
    snap->seo.base_url = origin;

    contracts::PublishedArticleRecord art;
    art.id = 1;
    art.revision = 2;
    art.revision_no = 2;
    art.published_generation = 10;
    art.publication_no = 1;
    art.views = 128;
    art.created_at_ms = 1730000000000LL;
    art.published_at_ms = 1730000000000LL;
    art.updated_at_ms = 1730000000000LL;
    art.category_id = 1;
    art.category_name = "系统架构";
    std::string search_summary = "零外部依赖下探 AEDS v2、InstanceLease 与 BM25 检索。 ";
    for (int i = 0; i < 200; ++i) search_summary += "缓存";
    art.revision_text = std::make_shared<const contracts::PublishedRevisionText>(
        contracts::PublishedRevisionText{
            "FsusBlogV3 纯标准库 C++23 模块化特殊化引擎",
            "## 核心设计\n\n采用 C++23 `export module` 与繁简折叠检索（軟體 / 软件）实现极致吞吐。\n"
            "重复填充文本用于验证 Gzip 预压缩与动态压缩协商生效。FsusBlogV3 ZeroCopy AEDS2 Engine!\n"
            "重复填充文本用于验证 Gzip 预压缩与动态压缩协商生效。FsusBlogV3 ZeroCopy AEDS2 Engine!\n"
            "重复填充文本用于验证 Gzip 预压缩与动态压缩协商生效。FsusBlogV3 ZeroCopy AEDS2 Engine!\n",
            std::move(search_summary)});
    art.body_html = markdown::render_safe_html(art.body_markdown());
    art.tags.push_back({1, "C++23"});

    snap->articles.push_back(art);
    snap->article_index_by_id[1] = 0;
    snap->categories.push_back({1, "系统架构", "", 1});
    snap->category_index_by_id[1] = 0;
    snap->tags.push_back({1, "C++23", "Modules"});
    snap->tag_counts.push_back(1);
    snap->tag_index_by_id[1] = 0;
    snap->tag_index_by_name["c++23"] = 0;

    auto art_blob = std::make_shared<server::PublishedArticleArtifact>();
    art_blob->detail_aeds = contracts::encode_article_detail_frame(snap->generation, art);
    art_blob->detail_aeds_gzip = zip::gzip_compress(art_blob->detail_aeds, 1);
    art_blob->page_html = std::vector<std::uint8_t>(art.body_html.begin(), art.body_html.end());
    art_blob->page_html_gzip = zip::gzip_compress(art_blob->page_html, 1);
    snap->prewarmed_articles[1] = art_blob;

    snap->preencoded_categories_aeds = contracts::encode_category_list_frame(snap->generation, snap->categories);
    snap->preencoded_tags_aeds = contracts::encode_tag_list_frame(snap->generation, snap->tags, snap->tag_counts);
    snap->preencoded_seo_aeds = contracts::encode_seo_config_frame(snap->seo);
    snap->preencoded_compliance_aeds = contracts::encode_compliance_config_frame(snap->compliance);
    snap->preencoded_rss.raw = {'<', 'r', 's', 's', '/', '>'};
    snap->preencoded_atom.raw = {'<', 'f', 'e', 'e', 'd', '/', '>'};
    snap->preencoded_feed_json_blob.raw = {'{', '}'};
    auto sitemap = std::make_shared<server::SitemapProjection>();
    sitemap->root.raw = {'<', 'u', '/', '>'};
    snap->sitemap = std::move(sitemap);
    snap->preencoded_robots_txt = {'O', 'K'};
    snap->preencoded_manifest_json = {'{', '}'};
    snap->preencoded_index_shell_html = {'<', 'h', 't', 'm', 'l', '/', '>'};
    snap->search_engine.build(snap->generation, snap->articles, true, true);
    publications.store_snapshot(snap);

    server::InboxStreamHub hub;
    server::ServerRuntimeContext runtime{
        .capabilities = caps,
        .lease = lease,
        .pool = pool,
        .publications = publications,
        .inbox_hub = hub,
    };
    crypto::fill_random(runtime.cursor_key);
    crypto::fill_random(runtime.pow_hmac_key);

    http::Router router;
    server::map_public_and_media_endpoints(router, runtime);
    router.set_fallback([](const http::Request& req) {
        if (req.path.starts_with("/api/")) return http::Response::aeds_error(404, "Unknown API route.", {}, req.trace_id);
        return http::Response::text("Not found.", 404);
    });

    // Verify Radix Router nonblocking_fast_path classification & Work Pool offload
    check(router.is_nonblocking_fast_path(http::Method::Get, "/api/binary/article/1.aeds"),
          "Radix Router classifies ArticleDetail as nonblocking_fast_path");
    check(router.is_nonblocking_fast_path(http::Method::Get, "/api/v2/public/search-corpus"),
          "Radix Router classifies PublicSearchCorpus as nonblocking_fast_path");
    check(router.is_nonblocking_fast_path(http::Method::Get, "/api/binary/article/hot/10.aeds"),
          "Radix Router classifies PublicArticleHot as nonblocking_fast_path");
    check(router.is_nonblocking_fast_path(http::Method::Get, "/api/v2/public/search.aeds"),
          "Radix Router enables nonblocking cache-hit fast path on PublicSearchV2 (misses defer to work pool)");
    check(!router.is_nonblocking_fast_path(http::Method::Post, "/api/v2/media/upload.aeds"),
          "Radix Router offloads media upload to Work Thread Pool");

    http::RequestPipelineConfig pcfg;
    pcfg.lease_is_current = []() { return true; };
    pcfg.public_origin_scheme = "http";
    pcfg.public_origin_authority = "127.0.0.1:5080";
    pcfg.admin_enabled = true;

    http::HttpServer srv(router, pcfg);

    auto dispatch = [&](http::Method m, std::string path, std::string query = {}, std::vector<http::HeaderPair> hdrs = {}, bool on_reactor = false) {
        http::Request req;
        req.method = m;
        req.raw_method = (m == http::Method::Get) ? "GET" : (m == http::Method::Head ? "HEAD" : "POST");
        req.scheme = "http";
        req.host = "127.0.0.1:5080";
        req.path = std::move(path);
        req.raw_query = std::move(query);
        req.peer_is_loopback = true;
        req.on_reactor_thread = on_reactor;
        req.headers = std::move(hdrs);
        if (!req.raw_query.empty()) {
            std::string_view q = req.raw_query;
            while (!q.empty()) {
                auto amp = q.find('&');
                auto part = (amp == std::string_view::npos) ? q : q.substr(0, amp);
                auto eq = part.find('=');
                if (eq != std::string_view::npos) {
                    req.query_params.emplace_back(
                        http::url_decode(part.substr(0, eq)).value_or(""),
                        http::url_decode(part.substr(eq + 1)).value_or(""));
                }
                if (amp == std::string_view::npos) break;
                q.remove_prefix(amp + 1);
            }
        }
        return srv.dispatch_through_pipeline(req);
    };

    // 1. ARD5 ArticleDetail (raw + precompressed gzip negotiation)
    auto r_det = dispatch(http::Method::Get, "/api/binary/article/1.aeds");
    check(r_det.status == 200 && !r_det.shared_body.empty(), "ARD5 zero-copy shared_body");
    auto det_pay = wire::Aeds::decode(r_det.shared_body, wire::FrameType::ArticleDetail);
    check(read_u32_le(det_pay.data()) == wire::layouts::ArticleDetailV5Magic, "ARD5 magic verified");

    auto r_det_gz = dispatch(http::Method::Get, "/api/binary/article/1.aeds", "", {{"Accept-Encoding", "br, gzip"}});
    check(r_det_gz.status == 200 && resp_header(r_det_gz, "Content-Encoding") == "gzip",
          "Precompressed Gzip negotiation on ArticleDetail");
    auto det_ungz = zip::gzip_decompress(resp_body_span(r_det_gz));
    check(det_ungz.has_value() && crypto::fixed_time_equals(*det_ungz, r_det.shared_body),
          "Precompressed Gzip body decompresses bit-exact to raw ARD5 frame");

    // 2. SC/TC Folding Search (reactor-thread miss defers to work pool; warm hit completes inline zero-copy!)
    auto r_v2_cold_reactor = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件", {}, true);
    check(r_v2_cold_reactor.worker_lane != http::WorkerLane::None,
          "Cold PublicSearchV2 on reactor defers to Work Thread Pool");
    auto r_v2 = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件");
    check(r_v2.status == 200 && !r_v2.shared_body.empty(), "PublicSearchV2 200 zero-copy cached frame");
    auto r_v2_warm_reactor = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件", {}, true);
    check(r_v2_warm_reactor.worker_lane == http::WorkerLane::None && r_v2_warm_reactor.status == 200 &&
          r_v2_warm_reactor.shared_body.data() == r_v2.shared_body.data(),
          "Warm PublicSearchV2 identity hit serves zero-copy inline on reactor");
    auto r_v2_gz_cold_reactor = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件", {{"Accept-Encoding", "gzip"}}, true);
    check(r_v2_gz_cold_reactor.worker_lane != http::WorkerLane::None,
          "Warm PublicSearchV2 defers first-time gzip compression to Work Thread Pool");
    auto sr = wire::Aeds::decode_record<wire::PublicSearchResult>(resp_body_span(r_v2));
    check(sr.total_count == 1 && sr.items.size() == 1 && sr.items[0].id == 1 && !sr.items[0].highlights.empty(),
          "BM25 SC/TC search + UTF-16 highlight verified");
    check(r_v2.shared_body.size() >= 1024 && r_v2.precompressed_gzip_body.empty(),
          "An identity search populates raw bytes without starting gzip");
    auto v2_head = dispatch(http::Method::Head, "/api/v2/public/search.aeds", "q=软件", {{"Accept-Encoding", "gzip"}});
    check(v2_head.status == 200 && !resp_header(v2_head, "Content-Encoding") && v2_head.precompressed_gzip_body.empty(),
          "Search HEAD keeps the raw representation and skips gzip preparation");
    auto v2_rejected = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件",
                                {{"Accept-Encoding", "br, gzip;q=0"}, {"If-None-Match", "*"}});
    check(v2_rejected.status == 200 && !resp_header(v2_rejected, "Content-Encoding") &&
          !resp_header(v2_rejected, "Vary") && !resp_header(v2_rejected, "ETag") &&
          std::ranges::equal(resp_body_span(v2_rejected), r_v2.shared_body),
          "Rejected gzip keeps search bytes and the existing no-validator response");

    const auto gzip_before = srv.stats().gzip_responses_total;
    auto v2_cold_gzip = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件",
                                 {{"Accept-Encoding", "br, gzip"}});
    auto v2_warm_gzip = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件",
                                 {{"Accept-Encoding", "x-gzip"}});
    check(v2_cold_gzip.status == 200 && v2_warm_gzip.status == 200 &&
          resp_header(v2_cold_gzip, "Content-Encoding") == "gzip" &&
          resp_header(v2_warm_gzip, "Content-Encoding") == "gzip" &&
          resp_header(v2_warm_gzip, "Vary") == "Accept-Encoding" &&
          resp_header(v2_warm_gzip, "Cache-Control") == "no-store" &&
          srv.stats().gzip_responses_total == gzip_before + 2,
          "Both variants use the ordinary gzip finalizer and count one encoded response each");
    check(!v2_cold_gzip.shared_body.empty() && v2_warm_gzip.shared_body.data() == v2_cold_gzip.shared_body.data() &&
          std::ranges::equal(v2_warm_gzip.shared_body, zip::gzip_compress(r_v2.shared_body, 1)),
          "Cold and warm search share the existing level-1 wire representation");
    auto r_v2_gz_warm_reactor = dispatch(http::Method::Get, "/api/v2/public/search.aeds", "q=软件", {{"Accept-Encoding", "gzip"}}, true);
    check(r_v2_gz_warm_reactor.worker_lane == http::WorkerLane::None && r_v2_gz_warm_reactor.status == 200 &&
          resp_header(r_v2_gz_warm_reactor, "Content-Encoding") == "gzip" &&
          r_v2_gz_warm_reactor.shared_body.data() == v2_cold_gzip.shared_body.data(),
          "Warm PublicSearchV2 precompressed gzip hit serves zero-copy inline on reactor");

    // 3. FSPK v4 Local Search Corpus + ETag + 304 + HEAD 204
    auto r_corp = dispatch(http::Method::Get, "/api/v2/public/search-corpus");
    check(r_corp.status == 200 && !r_corp.shared_body.empty(), "FSPK v4 corpus 200");
    auto corp_etag = resp_header(r_corp, "ETag");
    check(corp_etag.has_value() && !corp_etag->empty(), "FSPK v4 ETag present");
    auto r_304 = dispatch(http::Method::Get, "/api/v2/public/search-corpus", "", {{"If-None-Match", std::string(*corp_etag)}});
    check(r_304.status == 304, "FSPK v4 If-None-Match 304");
    auto r_head = dispatch(http::Method::Head, "/api/v2/public/search-corpus", "generation=3");
    check(r_head.status == 204, "FSPK v4 HEAD 204");

    // 4. Wide Search Corpus Manifest (33004), FHS2 v4 Shard & InstanceLease 503 Fence
    auto wman = snap->search_engine.wide_manifest_frame();
    auto wman_pay = wire::Aeds::decode(wman, wire::FrameType::PublicSearchWideManifest);
    check(wman_pay.size() >= wire::layouts::SearchWideManifestHeaderSize, "Wide manifest 33004 frame valid");
    auto wpage0 = snap->search_engine.wide_shard_page(0);
    check(wpage0.has_value() && wpage0->size() >= wire::layouts::SearchShardHeaderSize, "Wide shard page 0 present");
    check(read_u32_le(wpage0->data()) == wire::layouts::SearchPackageMagic &&
          read_u32_le(wpage0->data() + wire::layouts::SearchPackagePayloadOffset) == wire::layouts::SearchShardMagic,
          "Wide shard FSPK v4 + FHS2 v4 magic verified");
    check(to_lower_hex(crypto::Sha256::hash(*wpage0)) == snap->search_engine.wide_shard_page_sha256(0),
          "Wide shard SHA-256 verified");

    std::string wide_dig(snap->search_engine.wide_manifest_digest());
    auto r_wide_unleased = dispatch(http::Method::Get, "/api/v2/public/search-corpus/wide/v1/pages/1",
                                    std::format("generation=3&digest={}", wide_dig));
    check(r_wide_unleased.status == 503, "InstanceLease monotonic fence 503 verified");

    auto cfg_kv = pg::PgConnectionConfig::parse("Host=127.0.0.1;Port=5433;Database=fsus_v3;Username=app;Password=sec");
    check(cfg_kv.host == "127.0.0.1" && cfg_kv.port == 5433 && cfg_kv.database == "fsus_v3" && cfg_kv.username == "app",
          "PgConnectionConfig Npgsql parser verified");

    // 5. Security Guards: /legacy-media -> 404, Cross-origin POST -> 403
    auto r_leg = dispatch(http::Method::Get, "/legacy-media/test.png");
    check(r_leg.status == 404, "/legacy-media hard 404");
    std::string bad_orig = std::format("{}://evil.invalid", "https");
    auto r_csrf = dispatch(http::Method::Post, "/api/v2/media/upload.aeds", "", {{"Origin", bad_orig}});
    check(r_csrf.status == 403, "Cross-origin POST CSRF 403");

    const auto expected_neighbors = check_related_reading_order(publications, dispatch);

    // 6. Live TCP Loopback Reactor Test: Hybrid Fast-Path vs Work Thread Pool Isolation + Dynamic Gzip + sendfile
    http::Router live_router;
    server::map_public_and_media_endpoints(live_router, runtime);
    std::string gzip_sample(4096, 'Z');
    live_router.add(http::Method::Get, "/fast", [gzip_sample](const http::Request&) {
        auto r = http::Response::text(gzip_sample, 200, "text/plain; charset=utf-8");
        r.allow_dynamic_gzip = true;
        return r;
    }, {http::RatePolicy::None, false, false, true});

    live_router.add(http::Method::Get, "/slow-blocking", [](const http::Request&) {
        std::this_thread::sleep_for(std::chrono::milliseconds(160));
        return http::Response::text("slow-ok", 200);
    }, {http::RatePolicy::None, false, false, false});

    // Progressive sendfile test backed by an unlinked temp file
    std::string sf_payload(128 * 1024, 'M');
    live_router.add(http::Method::Get, "/sendfile-test", [sf_payload](const http::Request&) {
        auto f = sys::FileFd::create_unlinked_temp();
        f.write_all(as_bytes(sf_payload));
        http::Response r;
        r.status = 200;
        r.set_content_type("application/octet-stream");
        r.sendfile_fd = std::move(f);
        r.sendfile_offset = 0;
        r.sendfile_length = sf_payload.size();
        r.sendfile_burst_bytes = 64 * 1024;
        r.sendfile_pace_bytes_per_sec = 8 * 1024 * 1024;
        return r;
    }, {http::RatePolicy::None, false, false, true});

    http::RequestPipelineConfig live_cfg;
    live_cfg.lease_is_current = []() { return true; };
    live_cfg.work_threads = 4;

    http::HttpServer live_srv(live_router, live_cfg);
    // Use 1 I/O reactor thread intentionally to PROVE that a 160ms blocking route on the Work Pool
    // NEVER blocks inline fast-path requests on the single kqueue/epoll reactor!
    live_srv.bind_and_start("127.0.0.1", 0, 1);
    const std::uint16_t port = live_srv.bound_port();

    std::atomic<bool> slow_ok{false};
    std::jthread slow_client([&]() {
        auto res = http_loopback_request(port, "GET", "/slow-blocking");
        slow_ok.store(res.status == 200 && res.body.size() == 7, std::memory_order_release);
    });
    std::this_thread::sleep_for(std::chrono::milliseconds(20));

    // Fire 10 inline fast-path requests with Accept-Encoding: gzip while /slow-blocking is sleeping!
    const auto t0 = monotonic_ns();
    for (int i = 0; i < 10; ++i) {
        auto res = http_loopback_request(port, "GET", "/fast", "Accept-Encoding: gzip\r\n");
        check(res.status == 200 && res.header("Content-Encoding") == "gzip", "Live TCP dynamic Gzip 200");
        auto ungz = zip::gzip_decompress(res.body);
        check(ungz.has_value() && ungz->size() == gzip_sample.size(), "Live TCP Gzip payload intact");
    }
    const double fast_ms = static_cast<double>(monotonic_ns() - t0) / 1'000'000.0;
    check(fast_ms < 100.0, "10 fast-path requests completed on 1 reactor thread while 160ms slow request ran on Work Pool");

    // Verify progressive sendfile over live TCP
    auto sf_res = http_loopback_request(port, "GET", "/sendfile-test");
    check(sf_res.status == 200 && sf_res.header("Content-Type") == "application/octet-stream" &&
          sf_res.body.size() == sf_payload.size() && sf_res.body[0] == 'M' && sf_res.body.back() == 'M',
          "Live TCP progressive sendfile 128 KiB verified");

    slow_client.join();
    check(slow_ok.load(std::memory_order_acquire), "Slow work-pool request completed cleanly");
    auto stats = live_srv.stats();
    check(stats.fast_path_inline_total >= 11 && stats.worker_pool_total >= 1 && stats.gzip_responses_total >= 10,
          "StripedCounter HttpServer telemetry accurate");

    constexpr std::string_view neighbors_target = "/api/binary/article/5000/related.aeds?publication=1&neighbors=1";
    const auto neighbors = http_loopback_request(port, "GET", neighbors_target, "If-None-Match: *\r\n");
    auto head_socket = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 5000);
    head_socket.write_all(as_bytes(std::format(
        "HEAD {} HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nConnection: close\r\nAccept-Encoding: gzip\r\n\r\n", neighbors_target, port)));
    const auto head = read_loopback_response(head_socket, "HEAD");
    std::array<std::uint8_t, 1> trailing{};
    require(neighbors.status == 200 && neighbors.body == expected_neighbors &&
            head.status == 200 && head.header("Content-Length") == std::to_string(expected_neighbors.size()) &&
            head.header(wire::headers::SearchIndexGeneration) == "5" && head_socket.read_some(trailing) == 0,
            "Live compact reading preserves the default GET conditional behavior and HEAD ends after the headers");
    live_srv.stop();

    std::cout << std::format(
        "  [PASS] Radix Router, Hybrid Reactor/WorkPool Isolation ({:.1f} ms for 10 fast reqs during 160ms block), Gzip & Sendfile\n",
        fast_ms);
}

void test_http1_wave4_smuggling_boundaries_and_inline_flush() {
    http::Router router;
    router.add(http::Method::Get, "/ping", [](const http::Request&) {
        return http::Response::text("pong", 200);
    }, {http::RatePolicy::None, false, false, true});

    // Parametric body-size fast-path route to exercise exact tx_buf[4096] coalescing boundaries
    router.add(http::Method::Get, "/sized/{len:int}", [](const http::Request& req) {
        const int n = std::clamp(req.route_i32("len").value_or(0), 0, 16384);
        std::string body(static_cast<std::size_t>(n), 'X');
        for (int i = 0; i < n; ++i) body[static_cast<std::size_t>(i)] = static_cast<char>('A' + (i % 26));
        return http::Response::text(std::move(body), 200);
    }, {http::RatePolicy::None, false, false, true});

    router.add(http::Method::Post, "/echo-post", [](const http::Request& req) {
        return http::Response::bytes_owned(req.body, "application/octet-stream", 200);
    }, {http::RatePolicy::None, false, false, false});

    http::RequestPipelineConfig cfg;
    cfg.lease_is_current = []() { return true; };
    cfg.work_threads = 2;

    http::HttpServer srv(router, cfg);
    srv.bind_and_start("127.0.0.1", 0, 1);
    const std::uint16_t port = srv.bound_port();

    auto send_raw_once = [&](std::string_view wire) {
        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 5000);
        sock.write_all(as_bytes(wire));
        return read_loopback_response(sock, "GET");
    };

    // 1. RFC 9112 Anti-Smuggling & Raw NUL/CTL Fail-Closed Rejections (all MUST return 400!)
    const std::string host = std::format("127.0.0.1:{}", port);
    const std::vector<std::pair<std::string_view, std::string>> bad_requests = {
        {"space_before_colon_cl", std::format("POST /echo-post HTTP/1.1\r\nHost: {}\r\nContent-Length : 0\r\n\r\n", host)},
        {"space_before_colon_te", std::format("POST /echo-post HTTP/1.1\r\nHost: {}\r\nTransfer-Encoding : chunked\r\n\r\n", host)},
        {"invalid_hname_space", std::format("GET /ping HTTP/1.1\r\nHost: {}\r\nBad Header: 1\r\n\r\n", host)},
        {"bare_lf_in_headers", std::format("GET /ping HTTP/1.1\r\nHost: {}\nX-Evil: 1\r\n\r\n", host)},
        {"bare_cr_in_hval", std::format("GET /ping HTTP/1.1\r\nHost: {}\r\nX-Evil: a\rb\r\n\r\n", host)},
        {"nul_in_path", std::string("GET /ping\0/x HTTP/1.1\r\nHost: ", 29) + host + "\r\n\r\n"},
        {"nul_in_path_query", std::string("GET /ping\0/x?a=1 HTTP/1.1\r\nHost: ", 33) + host + "\r\n\r\n"},
        {"ctl_in_path", std::format("GET /ping\x01/x HTTP/1.1\r\nHost: {}\r\n\r\n", host)},
        {"del_in_path", std::format("GET /ping\x7f/x HTTP/1.1\r\nHost: {}\r\n\r\n", host)},
        {"invalid_method_ctl", std::format("GE\tT /ping HTTP/1.1\r\nHost: {}\r\n\r\n", host)},
        {"dup_host", std::format("GET /ping HTTP/1.1\r\nHost: {}\r\nHost: evil\r\n\r\n", host)},
        {"dup_empty_host", std::format("GET /ping HTTP/1.1\r\nHost:\r\nHost: {}\r\n\r\n", host)},
        {"dup_cl", std::format("POST /echo-post HTTP/1.1\r\nHost: {}\r\nContent-Length: 0\r\nContent-Length: 0\r\n\r\n", host)},
        {"te_chunked", std::format("POST /echo-post HTTP/1.1\r\nHost: {}\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n", host)},
    };
    for (const auto& [label, wire] : bad_requests) {
        const auto resp = send_raw_once(wire);
        check(resp.status == 400, std::format("HTTP/1.1 anti-smuggling rejects {} with 400", label));
    }

    // 2. Comma-delimited Connection: foo, close MUST close connection (RFC 9110 §7.6.1)
    {
        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 5000);
        const std::string wire = std::format(
            "GET /ping HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive, close\r\n\r\n", host);
        sock.write_all(as_bytes(wire));
        const auto resp = read_loopback_response(sock, "GET");
        std::array<std::uint8_t, 1> eof_probe{};
        check(resp.status == 200 && resp.header("Connection") == "close" && sock.read_some(eof_probe) == 0,
              "HTTP/1.1 comma-delimited Connection: keep-alive, close closes socket cleanly");
    }

    // 3. Exact tx_buf[4096] coalescing boundary sweep (body sizes 3350..3650 + 4095/4096/4097/8192) on pipelined keep-alive!
    {
        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 5000);
        std::vector<int> sizes;
        for (int s = 3450; s <= 3620; ++s) sizes.push_back(s); // spans exact hdr_len + body == 4095/4096/4097!
        sizes.push_back(4095);
        sizes.push_back(4096);
        sizes.push_back(4097);
        sizes.push_back(8192);

        std::string batch;
        for (int sz : sizes) {
            batch += std::format("GET /sized/{} HTTP/1.1\r\nHost: {}\r\nConnection: keep-alive\r\n\r\n", sz, host);
        }
        sock.write_all(as_bytes(batch));
        for (int sz : sizes) {
            auto resp = read_loopback_response(sock, "GET");
            bool body_ok = (resp.status == 200 && static_cast<int>(resp.body.size()) == sz);
            for (int i = 0; i < sz && body_ok; ++i) {
                if (resp.body[static_cast<std::size_t>(i)] != static_cast<std::uint8_t>('A' + (i % 26))) body_ok = false;
            }
            check(body_ok, std::format("Pipelined inline tx_buf boundary size {} delivered bit-exact", sz));
        }
    }

    // 4. Split-packet CRLF across SIMD boundaries + pipelined POST + GET in one segment
    {
        auto sock = sys::BlockingSocket::connect_tcp("127.0.0.1", port, 5000);
        const std::string p1 = std::format(
            "POST /echo-post HTTP/1.1\r\nHost: {}\r\nContent-Length: 6\r\n\r\nhello!", host);
        const std::string p2 = std::format(
            "GET /ping HTTP/1.1\r\nHost: {}\r\nX-Pad: 0123456789abcdef\r\n\r\n", host);
        const std::string combined = p1 + p2;
        // Split p2 right inside final \r\n\r\n (after \r)
        const std::size_t cut = combined.size() - 3;
        sock.write_all(as_bytes(std::string_view(combined).substr(0, cut)));
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
        sock.write_all(as_bytes(std::string_view(combined).substr(cut)));

        const auto r1 = read_loopback_response(sock, "POST");
        const auto r2 = read_loopback_response(sock, "GET");
        check(r1.status == 200 && r1.body.size() == 6 &&
              std::string_view(reinterpret_cast<const char*>(r1.body.data()), 6) == "hello!" &&
              r2.status == 200 && r2.body.size() == 4 &&
              std::string_view(reinterpret_cast<const char*>(r2.body.data()), 4) == "pong",
              "Pipelined POST + split-CRLF GET delivers both responses accurately");
    }

    srv.stop();
    std::cout << "  [PASS] HTTP/1.1 Wave 4 Hardening (RFC 9112 Smuggling/NUL/CTL 400s, Connection token list, 4096B tx_buf boundary sweep, split pipelining)\n";
}

void test_static_dist_shared_budget() {
    constexpr std::size_t shard_count = 16;
    constexpr std::size_t limit = 64;
    http::StaticDistCacheBudget budget(limit);
    std::array<std::size_t, shard_count> retained{};
    {
        std::latch start(1);
        std::array<std::jthread, shard_count> workers;
        for (std::size_t i = 0; i < workers.size(); ++i) {
            workers[i] = std::jthread([&, i] {
                start.wait();
                if (budget.try_replace(0, 8)) retained[i] = 8;
            });
        }
        start.count_down();
    }
    check(std::ranges::count(retained, 8u) == 8 && budget.used() == limit,
          "Concurrent shard admissions share an exact global capacity");

    {
        std::latch start(1);
        std::array<std::jthread, shard_count> workers;
        for (std::size_t i = 0; i < workers.size(); ++i) {
            workers[i] = std::jthread([&, i] {
                start.wait();
                auto& cost = retained[i];
                if (cost == 8) {
                    if (budget.try_replace(8, 4)) cost = 4;
                } else {
                    if (budget.try_replace(0, 4)) cost = 4;
                }
            });
        }
        start.count_down();
    }
    check(budget.used() == std::accumulate(retained.begin(), retained.end(), std::size_t{0}) &&
              budget.used() <= limit,
          "Replacing one shard entry never loses concurrent charges from another");

    for (auto cost : retained) budget.release(cost);
    check(budget.used() == 0 && budget.try_replace(0, limit),
          "Eviction releases the entire reservation and leaves capacity reusable");
    check(!budget.try_replace(limit, limit + 1) && budget.used() == limit,
          "A rejected replacement leaves the existing entry charged");
}

void test_phase43_static_dist_cache_and_fallback() {
    const auto tmp_dir = std::filesystem::temp_directory_path() /
                         std::format("fsus-p43-static-{}", monotonic_ns());
    std::filesystem::create_directories(tmp_dir / "assets");
    struct DirCleanup {
        std::filesystem::path p;
        ~DirCleanup() { std::error_code ec; std::filesystem::remove_all(p, ec); }
    } cleanup{tmp_dir};

    std::string app_js;
    app_js.reserve(8192);
    for (int i = 0; i < 120; ++i) {
        app_js += std::format("export const fsusChunk{} = 'precompressed-static-dist-cache-line-0123456789';\n", i);
    }
    {
        std::ofstream ofs(tmp_dir / "assets" / "app.js", std::ios::binary);
        ofs.write(app_js.data(), static_cast<std::streamsize>(app_js.size()));
    }
    {
        std::ofstream ofs(tmp_dir / "index.html", std::ios::binary);
        ofs << "<!doctype html><html><body>FsusBlogV3-Static-Cache</body></html>";
    }
    std::error_code sym_ec;
    std::filesystem::create_symlink("/etc/hosts", tmp_dir / "assets" / "escape.js", sym_ec);

    http::Router router;
    http::RequestPipelineConfig cfg{};
    cfg.web_dist_dir = tmp_dir.string();
    cfg.enable_http2 = false;
    cfg.enable_http3 = false;
    cfg.query_rate_per_sec = 5000;

    http::HttpServer srv(router, std::move(cfg));
    srv.bind_and_start("127.0.0.1", 0, 1);
    const std::uint16_t port = srv.bound_port();
    const std::string host = std::format("127.0.0.1:{}", port);

    // 1. Precompressed level-6 gzip hit + weak ETag + immutable Cache-Control
    const auto gz_resp = http_loopback_request(port, "GET", "/assets/app.js", "Accept-Encoding: br, gzip\r\n");
    const auto etag = gz_resp.header("ETag");
    check(gz_resp.status == 200 &&
          gz_resp.header("Content-Encoding") == "gzip" &&
          gz_resp.header("Vary") == "Accept-Encoding" &&
          gz_resp.header("Cache-Control") == "public, max-age=31536000, immutable" &&
          etag.has_value() && etag->starts_with("W/\""),
          "StaticDistCache serves precompressed level-6 gzip asset with weak ETag");
    const auto gunzipped = zip::gzip_decompress(gz_resp.body);
    check(gunzipped.has_value() &&
          std::string_view(reinterpret_cast<const char*>(gunzipped->data()), gunzipped->size()) == app_js,
          "Precompressed StaticDistCache gzip payload decompresses bit-exact");

    // 2. If-None-Match -> 304 Not Modified (served strictly inline on reactor via WaitFreeStripedRcu!)
    const auto r304 = http_loopback_request(port, "GET", "/assets/app.js",
                                            std::format("If-None-Match: {}\r\n", *etag));
    check(r304.status == 304 && r304.body.empty() && r304.header("ETag") == *etag,
          "StaticDistCache returns 304 Not Modified on matching If-None-Match");
    const auto st_after_hits = srv.stats();
    check(st_after_hits.fast_path_inline_total >= 2 && st_after_hits.worker_pool_total == 0,
          "StaticDistCache serves clean prewarmed 200+304 strictly inline on reactor with zero WorkPool handoffs");

    // 3. Symlink file MUST NOT be cached or served (O_NOFOLLOW fail-closed)
    const auto r_sym = http_loopback_request(port, "GET", "/assets/escape.js");
    check(r_sym.status == 404, "StaticDistCache skips and blocks symlinks fail-closed");

    // 4. Atomic live replacement immediately refreshes cache + ETag without restart!
    std::string app_js_v2;
    for (int i = 0; i < 120; ++i) {
        app_js_v2 += std::format("export const fsusChunkV2_{} = 'atomic-release-swap-refreshed-asset-9876543210';\n", i);
    }
    {
        std::ofstream ofs(tmp_dir / "assets" / "app.js.staged", std::ios::binary);
        ofs.write(app_js_v2.data(), static_cast<std::streamsize>(app_js_v2.size()));
    }
    std::filesystem::rename(tmp_dir / "assets" / "app.js.staged", tmp_dir / "assets" / "app.js");
    const auto r_v2 = http_loopback_request(port, "GET", "/assets/app.js",
                                            std::format("Accept-Encoding: gzip\r\nIf-None-Match: {}\r\n", *etag));
    const auto gunz_v2 = zip::gzip_decompress(r_v2.body);
    check(r_v2.status == 200 && r_v2.header("ETag").has_value() && *r_v2.header("ETag") != *etag &&
          gunz_v2.has_value() &&
          std::string_view(reinterpret_cast<const char*>(gunz_v2->data()), gunz_v2->size()) == app_js_v2,
          "Atomic file replacement immediately invalidates old ETag and refreshes precompressed cache");

    // 5. Small file created AFTER startup serves cleanly via kernel sendfile_fd
    const std::string late_body = "late-created-disk-fallback-ok";
    {
        std::ofstream ofs(tmp_dir / "assets" / "late.txt", std::ios::binary);
        ofs << late_body;
    }
    const auto r_late = http_loopback_request(port, "GET", "/assets/late.txt");
    check(r_late.status == 200 &&
          std::string_view(reinterpret_cast<const char*>(r_late.body.data()), r_late.body.size()) == late_body,
          "Small post-startup static file serves cleanly via sendfile fallback");

    // 6. Unlinking a previously cached asset immediately evicts it from WaitFreeStripedRcu and returns 404!
    std::filesystem::remove(tmp_dir / "assets" / "app.js");
    const auto r_deleted = http_loopback_request(port, "GET", "/assets/app.js", "Accept-Encoding: gzip\r\n");
    check(r_deleted.status == 404, "Deleting a cached static asset immediately evicts RCU entry and returns 404");
    (void)host;

    srv.stop();
    std::cout << "  [PASS] Phase 43 Stat-Validated Precompressed StaticDistCache (gzip, ETag 304, O_NOFOLLOW, live atomic swap)\n";
}

// Opt-in topology probe, not an absolute latency gate or a production load test.

const fsus::test::Registrar reg_h1_pipeline{"http1", "pipeline_boundaries", fsus::test::Tier::Fast, test_http1_pipeline_boundaries};
const fsus::test::Registrar reg_h1_tls_deadline{"http1", "tls_record_deadline", fsus::test::Tier::Fast, test_http1_tls_record_deadline};
const fsus::test::Registrar reg_h1_backpressure{"http1", "tls_backpressure", fsus::test::Tier::Fast, test_http1_tls_backpressure};
const fsus::test::Registrar reg_h1_revoked{"http1", "sendfile_revocation", fsus::test::Tier::Fast, test_http1_sendfile_revocation};
const fsus::test::Registrar reg_h1_deferred{"http1", "deferred_lifecycle", fsus::test::Tier::Fast, test_http1_deferred_lifecycle};
const fsus::test::Registrar reg_h1_tls_file{"http1", "tls_file_pipeline", fsus::test::Tier::Fast, test_http1_tls_file_pipeline};
const fsus::test::Registrar reg_h1_frag{"http1", "fragmented_body_pipeline", fsus::test::Tier::Fast, test_http1_fragmented_body_pipeline};
const fsus::test::Registrar reg_h1_tls_input{"http1", "tls_input_lifetime", fsus::test::Tier::Fast, test_http1_tls_input_lifetime};
const fsus::test::Registrar reg_ws_proxy{"http1", "websocket_trusted_loopback_proxy", fsus::test::Tier::Fast, test_websocket_trusted_loopback_proxy};
const fsus::test::Registrar reg_h2_live{"http2", "integrated_pipeline", fsus::test::Tier::Fast, test_http2_integrated_pipeline};
const fsus::test::Registrar reg_h1_live{"http1", "pipeline_router_gzip_reactor", fsus::test::Tier::Fast, test_http_pipeline_router_gzip_and_live_reactor};
const fsus::test::Registrar reg_h1_w4{"http1", "wave4_smuggling_and_boundaries", fsus::test::Tier::Fast, test_http1_wave4_smuggling_boundaries_and_inline_flush};
const fsus::test::Registrar reg_h1_dist_budget{"http1", "static_dist_shared_budget", fsus::test::Tier::Fast, test_static_dist_shared_budget};
const fsus::test::Registrar reg_h1_p43{"http1", "phase43_static_dist_cache_and_fallback", fsus::test::Tier::Fast, test_phase43_static_dist_cache_and_fallback};

} // namespace
