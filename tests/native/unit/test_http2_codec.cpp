import std;
import fsus.types;
import fsus.sys;
import fsus.http;
import fsus.http2.frames;
import fsus.http2.hpack;
import fsus.http2.ingress;
import fsus.http2.connection;
import fsus.http2.output;
import fsus.test;
import fsus.test.http;

using namespace fsus;
using fsus::test::check;
using fsus::test::require;
using fsus::test::resp_body_span;
using fsus::test::resp_header;

namespace {

void test_http2_frame_codec() {
    using namespace http2;
    const auto preface = as_bytes(ClientPreface);
    for (std::size_t n = 0; n < preface.size(); ++n) {
        check(probe_preface(preface.first(n)) == PrefaceState::Incomplete, "Fragmented HTTP/2 preface");
    }
    check(probe_preface(preface) == PrefaceState::Match &&
          probe_preface(as_bytes("GET / HTTP/1.1\r\n")) == PrefaceState::NotHttp2,
          "HTTP/2 prior knowledge differs from HTTP/1.1");

    // Captures a legal PING followed by SETTINGS ACK. A caller advances by wire_size,
    // making frame and stream boundaries independent of socket read boundaries.
    constexpr std::array<std::uint8_t, 26> wire{
        0,0,8, 6,0, 0,0,0,0, 1,2,3,4,5,6,7,8,
        0,0,0, 4,1, 0,0,0,0
    };
    FrameView frame;
    for (std::size_t n = 0; n < 17; ++n) {
        check(read_frame(std::span(wire).first(n), DefaultMaxFramePayload, frame) == FrameState::Incomplete,
              "Partial HTTP/2 frame leaves the caller waiting for bytes");
    }
    check(read_frame(wire, 7, frame) == FrameState::TooLarge &&
          read_frame(wire, DefaultMaxFramePayload, frame) == FrameState::Ready &&
          frame.stream_id == 0 && frame.type == 6 && frame.flags == 0 && frame.payload.data() == wire.data() + 9 &&
          frame.payload.size() == 8,
          "HTTP/2 receive limit and zero-copy payload view");
    const auto rest = std::span(wire).subspan(frame.wire_size());
    check(read_frame(rest, DefaultMaxFramePayload, frame) == FrameState::Ready &&
          frame.type == 4 && frame.flags == 1 && frame.payload.empty() && frame.wire_size() == rest.size(),
          "HTTP/2 frame parsing leaves the next frame at its wire offset");

    std::array<std::uint8_t, FrameHeaderSize> hdr{};
    constexpr std::array<std::uint8_t, FrameHeaderSize> expected{0,0,0, 1,5, 1,2,3,4};
    check(write_frame_header(hdr, 0, 1, 5, 0x0102'0304) && hdr == expected,
          "HTTP/2 header fields are encoded in network order");
    hdr[5] |= 0x80u;
    check(read_frame(hdr, DefaultMaxFramePayload, frame) == FrameState::Ready && frame.stream_id == 0x0102'0304,
          "HTTP/2 receiver ignores reserved stream-ID bit");
    check(!write_frame_header(hdr, MaxFramePayload + 1, 0, 0, 1) &&
          !write_frame_header(hdr, 0, 0, 0, MaxStreamId + 1), "HTTP/2 sender enforces wire field widths");
}

void test_http2_hpack() {
    using namespace http2::hpack;
    using Status = DecodeStatus;
    std::vector<Header> fields;
    auto decode = [&](Decoder& decoder, std::string_view hex) {
        const auto bytes = from_hex(hex);
        check(bytes.has_value(), "HPACK test vector hex");
        return decoder.decode(*bytes, fields);
    };
    constexpr std::array<std::array<std::string_view, 3>, 2> requests{{
        {"828684410f7777772e6578616d706c652e636f6d",
         "828684be58086e6f2d6361636865",
         "828785bf400a637573746f6d2d6b65790c637573746f6d2d76616c7565"},
        {"828684418cf1e3c2e5f23a6ba0ab90f4ff",
         "828684be5886a8eb10649cbf",
         "828785bf408825a849e95ba97d7f8925a849e95bb8e8b4bf"},
    }};
    for (const auto& group : requests) {
        Decoder d;
        for (std::size_t i = 0; i < group.size(); ++i) {
            check(decode(d, group[i]) == Status::Ok && fields.size() == (i == 0 ? 4 : 5),
                  "RFC 7541 request header blocks");
            check(fields[0].name == ":method" && fields[0].value == "GET" &&
                  fields[1].name == ":scheme" && fields[1].value == (i == 2 ? "https" : "http") &&
                  fields[2].name == ":path" && fields[2].value == (i == 2 ? "/index.html" : "/") &&
                  fields[3].name == ":authority" && fields[3].value == "www.example.com",
                  "HPACK static and dynamic indexed fields");
            if (i == 1) check(fields[4].name == "cache-control" && fields[4].value == "no-cache", "HPACK indexed literal");
            if (i == 2) check(fields[4].name == "custom-key" && fields[4].value == "custom-value", "HPACK literal name and value");
        }
        check(decode(d, "1f0803616263") == Status::Ok && fields.size() == 1 &&
              fields[0].name == "authorization" && fields[0].value == "abc" && fields[0].never_index,
              "HPACK never-indexed header representation");
    }

    // Appendix C.6 exercises a constrained table and eviction across blocks.
    Decoder response;
    check(decode(response, "3fe101488264025885aec3771a4b6196d07abe941054d444a8200595040b8166e082a62d1bff6e919d29ad171863c78f0b97c8e9ae82ae43d3") == Status::Ok &&
          fields.size() == 4 && fields[0].value == "302" && fields[3].value == "https://www.example.com",
          "HPACK constrained response table");
    check(decode(response, "4883640effc1c0bf") == Status::Ok && fields.size() == 4 && fields[0].value == "307",
          "HPACK eviction retains the correct newer indices");
    check(decode(response, "88c16196d07abe941054d444a8200595040b8166e084a62d1bffc05a839bd9ab77ad94e7821dd7f2e6c7b335dfdfcd5b3960d5af27087f3672c1ab270fb5291f9587316065c003ed4ee5b1063d5007") == Status::Ok &&
          fields.size() == 6 && fields[2].value == "Mon, 21 Oct 2013 20:13:22 GMT" &&
          fields[4].value == "gzip" && fields[5].name == "set-cookie" &&
          fields[5].value == "foo=ASDJKHQKBZXOQWEOPIUAXQWEOIU; max-age=3600; version=1",
          "HPACK Huffman response after evictions");
    check(decode(response, "20") == Status::Ok && fields.empty() &&
          decode(response, "be") == Status::CompressionError && fields.empty(),
          "HPACK resize to zero drops dynamic references");

    for (std::string_view invalid : {"80", "ff", "ffffffffffffff", "8220", "3fe21f", "0181ff"}) {
        Decoder d;
        check(decode(d, invalid) == Status::CompressionError && fields.empty() &&
              decode(d, "82") == Status::Unusable, "HPACK invalid block is terminal");
    }
    Decoder limits;
    std::vector<std::uint8_t> many(MaxFields + 1, 0x82u);
    check(limits.decode(many, fields) == Status::LimitExceeded && fields.empty(),
          "HPACK field count is bounded");
}

void test_http2_connection_ingress() {
    using namespace http2;
    using Event = IngressEvent;
    HeaderBlockView header;
    constexpr std::array<std::uint8_t, 18> settings{
        0,5,0,0,0x80,0, 0,4,0,0,0xff,0xff, 0,1,0,0,0,0
    };
    constexpr FrameView empty_settings{{}, 0, 4, 0};
    constexpr FrameView settings_ack{{}, 0, 4, 1};
    constexpr std::array<std::uint8_t, 8> ping{0,1,2,3,4,5,6,7};
    Ingress ingress;
    check(ingress.accept({settings, 0, 4, 0}, header) == Event::PeerSettings &&
          ingress.peer_settings().max_frame_payload == 32768 &&
          ingress.peer_settings().header_table_size == 0 &&
          ingress.peer_settings().initial_window_size == 65535,
          "HTTP/2 initial SETTINGS are recorded in wire order");
    check(ingress.accept(settings_ack, header) == Event::SettingsAck &&
          ingress.accept({ping, 0, 6, 0}, header) == Event::Ping &&
          ingress.accept({ping, 0, 6, 1}, header) == Event::PingAck,
          "HTTP/2 settings and ping control events");

    const auto encoded = from_hex("828684418cf1e3c2e5f23a6ba0ab90f4ff");
    check(encoded.has_value(), "HPACK request bytes");
    const std::span compressed{*encoded};
    check(ingress.accept({compressed, 1, 1, 5}, header) == Event::HeaderBlock &&
          header.compressed.data() == compressed.data() && header.stream_id == 1 && header.end_stream,
          "Unfragmented HTTP/2 header block borrows frame bytes");
    hpack::Decoder decoder;
    std::vector<hpack::Header> fields;
    check(decoder.decode(header.compressed, fields) == hpack::DecodeStatus::Ok &&
          fields.size() == 4 && fields.back().value == "www.example.com", "HPACK consumes borrowed frame bytes");

    // Length byte, one legacy priority field, the actual prefix, then padding.
    std::vector<std::uint8_t> first{2, 0,0,0,1, 15};
    first.insert(first.end(), compressed.begin(), compressed.begin() + 4);
    first.insert(first.end(), {0u, 0u});
    check(ingress.accept({first, 3, 1, 0x29}, header) == Event::Pending &&
          ingress.accept({compressed.subspan(4, 5), 3, 9, 0}, header) == Event::Pending &&
          ingress.accept({compressed.subspan(9), 3, 9, 4}, header) == Event::HeaderBlock &&
          header.stream_id == 3 && header.end_stream && std::ranges::equal(header.compressed, compressed),
          "HTTP/2 fragment assembly strips metadata and retains original END_STREAM");
    check(decoder.decode(header.compressed, fields) == hpack::DecodeStatus::Ok && fields.size() == 4,
          "HPACK consumes a complete fragmented block");

    Ingress first_is_ack;
    check(first_is_ack.accept(settings_ack, header) == Event::ProtocolError, "Peer must begin with non-ACK SETTINGS");
    Ingress interrupted;
    check(interrupted.accept(empty_settings, header) == Event::PeerSettings &&
          interrupted.accept({compressed.first(4), 1, 1, 0}, header) == Event::Pending &&
          interrupted.accept({ping, 0, 6, 0}, header) == Event::ProtocolError &&
          interrupted.accept({compressed.subspan(4), 1, 9, 4}, header) == Event::Unusable,
          "No interleaving of a fragmented HTTP/2 header block");
    Ingress bounded;
    check(bounded.accept(empty_settings, header) == Event::PeerSettings &&
          bounded.accept({{}, 1, 1, 0}, header) == Event::Pending, "Start counting header fragments");
    for (std::size_t i = 1; i < MaxHeaderFragments; ++i) {
        check(bounded.accept({{}, 1, 9, 0}, header) == Event::Pending, "Count even empty CONTINUATION frames");
    }
    check(bounded.accept({{}, 1, 9, 4}, header) == Event::LimitExceeded, "Header fragment count is bounded");
}

void test_http2_request_and_response_fields() {
    using namespace http2::hpack;
    using Status = http::H2RequestStatus;
    std::vector<std::uint8_t> block;
    ResponseEncoder encoder(block);
    check(encoder.begin(200) && block.size() == 1 && block.front() == 0x88 &&
          encoder.append("Content-Type", "text/plain") &&
          encoder.append("X-Custom", "ok") && encoder.append("Set-Cookie", "test=value"),
          "HTTP/2 response encoder emits indexed status, indexed names and literal names");
    const auto old_size = block.size();
    check(!encoder.append("Connection", "close") && !encoder.append("Upgrade", "websocket") &&
          !encoder.append("Transfer-Encoding", "chunked") &&
          !encoder.append(":status", "200") && !encoder.append("Content Type", "text/plain") &&
          !encoder.append("x-field", " leading") && block.size() == old_size,
          "HTTP/2 encoder rejects forbidden response fields without changing output");
    Decoder decoder;
    std::vector<Header> decoded;
    check(decoder.decode(block, decoded) == DecodeStatus::Ok && decoded.size() == 4 &&
          decoded[0].name == ":status" && decoded[0].value == "200" &&
          decoded[1].name == "content-type" && decoded[1].value == "text/plain" &&
          decoded[2].name == "x-custom" && decoded[2].value == "ok" &&
          decoded[3].name == "set-cookie" && decoded[3].never_index,
          "HTTP/2 static and literal response fields round-trip");
    check(encoder.begin(418) && decoder.decode(block, decoded) == DecodeStatus::Ok &&
          decoded.size() == 1 && decoded[0].value == "418" &&
          !encoder.begin(101) && block.empty(), "HTTP/2 status literals and no protocol upgrade");

    std::string long_value(65, 'v');
    long_value[15] = '\t';
    long_value[32] = static_cast<char>(0xc2);
    long_value[33] = static_cast<char>(0xa0);
    check(encoder.begin(200) && encoder.append("x-value", long_value) &&
          decoder.decode(block, decoded) == DecodeStatus::Ok && decoded[1].value == long_value,
          "HPACK validates complete SIMD blocks and preserves tabs and high bytes");
    long_value[48] = '\x7f';
    const auto accepted_size = block.size();
    check(!encoder.append("x-value", long_value) && block.size() == accepted_size,
          "HPACK rejects DEL in a complete validation block");

    {
        constexpr std::string_view trace_name = "x-fsus-trace-id";
        constexpr std::string_view trace_id = "0123456789abcdef0123456789abcdef";
        constexpr std::string_view digits = "0123456789abcdef";
        std::vector<std::uint8_t> expected;
        ResponseEncoder generic(expected);
        const auto begin = [&] {
            require(encoder.begin(200) && generic.begin(200), "Begin trace ID encoder comparison");
        };
        const auto identical = [&] {
            return block == expected && encoder.header_list_bytes() == generic.header_list_bytes();
        };
        const auto append_trace = [&](std::string_view value) {
            return encoder.append_trace_id(value) && generic.append_known_lower(trace_name, value) && identical();
        };
        const auto reject_trace = [&](std::string_view value) {
            return !encoder.append_trace_id(value) && !generic.append_known_lower(trace_name, value) && identical();
        };

        std::array<char, 32> canonical{};
        for (std::size_t first = 0; first < 256; ++first) {
            for (std::size_t pair = 0; pair < canonical.size() / 2; ++pair) {
                const auto byte = (first + pair) % 256;
                canonical[2 * pair] = digits[byte / 16];
                canonical[2 * pair + 1] = digits[byte % 16];
            }
            begin();
            const std::string_view value(canonical.data(), canonical.size());
            require(append_trace(value) && decoder.decode(block, decoded) == DecodeStatus::Ok && decoded.size() == 2 &&
                    decoded[1].name == trace_name && decoded[1].value == value,
                    "Each lowercase hex pair is wire-identical and round-trips at every trace ID offset");
        }

        constexpr std::array<std::pair<char, std::size_t>, 2> length_extremes{{{'0', 20}, {'f', 24}}};
        for (const auto [digit, encoded_bytes] : length_extremes) {
            canonical.fill(digit);
            const std::string_view value(canonical.data(), canonical.size());
            begin();
            require(append_trace(value) && block.size() > encoded_bytes &&
                    block[block.size() - encoded_bytes - 1] == (0x80u | encoded_bytes) &&
                    decoder.decode(block, decoded) == DecodeStatus::Ok && decoded.size() == 2 &&
                    decoded[1].name == trace_name && decoded[1].value == value,
                    "The shortest and longest hex traces preserve the exact HPACK value length and bytes");
        }

        constexpr std::array<std::string_view, 7> fallback{
            "", trace_id.substr(1), "0123456789abcdef0123456789abcdef0",
            "0123456789ABCDEF0123456789ABCDEF", "0123456789abcdef0123456789abcdez", "trace\tvalue", "\xc2\xa0"
        };
        for (const auto value : fallback) {
            begin();
            check(append_trace(value), "Noncanonical valid trace IDs preserve generic HPACK bytes");
        }

        begin();
        for (std::size_t used = 1; used + 1 < MaxFields; ++used) {
            require(encoder.append_known_lower("x-fill", "") && generic.append_known_lower("x-fill", ""),
                    "Fill all but one response header field");
        }
        constexpr std::array<std::string_view, 4> invalid{
            " leading", "trailing\t", "0123456789abcdef0123456789abcde\x7f",
            std::string_view{"0123456789abcdef0123456789abcde\0", 32}
        };
        for (const auto value : invalid) {
            check(reject_trace(value), "Invalid trace values leave bytes and header-list size unchanged");
        }
        check(append_trace(trace_id) && reject_trace(trace_id),
              "Rejected trace values preserve the last field, which a valid trace ID consumes");

        constexpr std::size_t trace_cost = 32 + trace_name.size() + trace_id.size();
        const auto fill_budget = [&](std::size_t spare) {
            begin();
            constexpr std::string_view filler_name = "x-fill";
            const std::size_t filler_cost = 32 + filler_name.size();
            const std::string filler(MaxHeaderListBytes - encoder.header_list_bytes() - filler_cost - spare, 'x');
            require(encoder.append_known_lower(filler_name, filler) && generic.append_known_lower(filler_name, filler),
                    "Leave the selected header-list budget");
        };
        fill_budget(trace_cost);
        check(append_trace(trace_id) && encoder.header_list_bytes() == MaxHeaderListBytes,
              "Canonical trace ID fits at its exact header-list cost");
        fill_budget(trace_cost - 1);
        check(reject_trace(trace_id) && append_trace(trace_id.substr(1)) && encoder.header_list_bytes() == MaxHeaderListBytes,
              "A rejected canonical trace ID leaves room for a shorter generic trace ID");
    }

    {
        constexpr std::string_view name = "x-fsus-search-index-generation";
        constexpr std::string_view generation = "1770000000123456";
        std::vector<std::uint8_t> expected;
        ResponseEncoder generic(expected);
        const auto begin = [&] {
            require(encoder.begin(200) && generic.begin(200), "Begin search generation encoder comparison");
        };
        const auto identical = [&] {
            return block == expected && encoder.header_list_bytes() == generic.header_list_bytes();
        };
        const auto append_generation = [&](std::string_view value) {
            return encoder.append_search_index_generation(value) && generic.append_known_lower(name, value) && identical();
        };
        const auto reject_generation = [&](std::string_view value) {
            return !encoder.append_search_index_generation(value) && !generic.append_known_lower(name, value) && identical();
        };
        const std::string long_generation(128, '!'); // Raw HPACK value length needs a continuation byte.
        for (const auto value : std::array<std::string_view, 5>{generation, "7", "", "refresh\t\xc2\xa0", long_generation}) {
            begin();
            check(append_generation(value) && decoder.decode(block, decoded) == DecodeStatus::Ok && decoded.size() == 2 &&
                  decoded[1].name == name && decoded[1].value == value,
                  "Search generation encoder matches generic HPACK bytes and round-trips the value");
        }

        begin();
        for (std::size_t used = 1; used + 1 < MaxFields; ++used) {
            require(encoder.append_known_lower("x-fill", "") && generic.append_known_lower("x-fill", ""),
                    "Leave one HPACK field for search generation");
        }
        check(reject_generation(" leading") && reject_generation("generation\x7f") &&
              append_generation(generation) && reject_generation("7"),
              "Invalid search generation values preserve the final field available to a legal value");

        begin();
        constexpr std::string_view filler_name = "x-fill";
        constexpr std::size_t final_cost = 32 + name.size() + 1;
        const auto filler_length = MaxHeaderListBytes - encoder.header_list_bytes() - 32 - filler_name.size() - final_cost;
        const std::string padding(filler_length, 'x');
        require(encoder.append_known_lower(filler_name, padding) && generic.append_known_lower(filler_name, padding),
                "Leave exactly one digit's header-list budget for search generation");
        check(reject_generation(generation) && append_generation("7") && encoder.header_list_bytes() == MaxHeaderListBytes,
              "A longer search generation rejected by the byte cap leaves an exact-fit value writable");
    }

    {
        for (std::size_t n : {0, 1, 22, 23, 24, 4096, 65537}) {
            std::string source(n, '\0');
            for (std::size_t i = 0; i < n; ++i) source[i] = static_cast<char>(i * 149);
            const auto expected = source;
            const auto allocation = reinterpret_cast<const std::uint8_t*>(source.data());
            auto original = http::Response::text(std::move(source));
            auto copy = original;
            http::Response moved = std::move(original);
            original = http::Response::aeds_owned({1, 2});
            require(std::ranges::equal(moved.owned_body, as_bytes(expected)) &&
                    moved.owned_body == copy.owned_body && moved.content_type() == "text/plain; charset=utf-8",
                    "Moved string-backed responses own every byte including embedded NULs");
            if (n >= 4096) {
                require(moved.owned_body.data() == allocation && moved.owned_body.capacity() >= n &&
                        copy.owned_body.data() != allocation, "A long response moves its allocation, copies stay independent");
            }
            moved.owned_body.clear();
            check(moved.owned_body.empty() && std::ranges::equal(copy.owned_body, as_bytes(expected)),
                  "Clearing moved storage cannot invalidate an explicit copy");
        }
    }

    http::Request req;
    std::optional<std::size_t> length;
    auto ordinary = [] {
        return std::vector<Header>{{":method", "HEAD"}, {":scheme", "http"}, {":authority", "LOCALHOST"},
            {":path", "/a%72ticle/7?name=A+B"}, {"host", "localhost"},
            {"cookie", "a=one"}, {"cookie", "b=two"}, {"te", "trailers"}, {"content-length", "0"}};
    };
    auto fields = ordinary();
    check(http::prepare_h2c_request(fields, true, req, length) == Status::Ok &&
          req.method == http::Method::Head && req.path == "/article/7" && req.host == "LOCALHOST" &&
          !req.is_https && !req.peer_is_loopback && length == 0 &&
          req.query_bounded("name", 64) == "A B" && req.header_count("cookie") == 1 &&
          req.header("cookie") == "a=one; b=two" && req.cookie("b") == "two",
          "HTTP/2 request uses shared path/query/cookie semantics without trusting transport metadata");
    http::Router router;
    router.add(http::Method::Get, "/article/{id:int}", [](const http::Request& r) {
        return http::Response::text(r.route_i32("id") == 7 && r.cookie("a") == "one" ? "yes" : "no", 200);
    });
    http::HttpServer srv(router, {});
    auto response = srv.dispatch_through_pipeline(req);
    check(response.status == 200 && std::ranges::equal(response.owned_body, as_bytes("yes")),
          "HTTP/2 HEAD reaches the existing GET fallback route");

    for (const bool secure : {false, true}) {
        fields = ordinary();
        fields[1].value = secure ? "https" : "http";
        fields.push_back({"origin", "https://localhost"});
        fields.push_back({"origin", "https://localhost"});
        fields.push_back({"sec-fetch-site", "same-origin"});
        const auto status = secure ? http::prepare_h3_request(fields, true, req, length)
                                   : http::prepare_h2c_request(fields, true, req, length);
        check(status == Status::Ok && req.header_count("Origin") == 2 && req.header_count("Cookie") == 1 &&
              req.header_count("Sec-Fetch-Site") == 1,
              "Multiplexed requests preserve duplicate origin fields and count coalesced cookies once");
    }

    fields = ordinary();
    fields[0].value = "POST";
    fields.back().value = "12";
    check(http::prepare_h2c_request(fields, false, req, length) == Status::Ok &&
          req.method == http::Method::Post && length == 12 && req.body.empty(),
          "HTTP/2 open request carries declared length for the DATA layer");

    auto bad = [&](std::vector<Header> f, Status expected = Status::Malformed) {
        check(http::prepare_h2c_request(f, true, req, length) == expected &&
              req.headers.empty() && !length, "HTTP/2 rejected request has no dispatchable fields");
    };
    fields = ordinary(); fields[1].value = "https"; bad(fields, Status::Unsupported);
    fields = ordinary(); fields[4].value = "other.local"; bad(fields);
    fields = ordinary(); fields[3].value = "/x/%2e%2e/private"; bad(fields);
    fields = ordinary(); fields.emplace_back(Header{":path", "/"}); bad(fields);
    fields = ordinary(); fields.emplace_back(Header{"connection", "close"}); bad(fields);
    fields = ordinary(); fields.emplace_back(Header{"X-UPPER", "ok"}); bad(fields);
    fields = ordinary(); fields.back().value = "1"; bad(fields);
    fields = ordinary(); fields.back().value = "25165825"; bad(fields, Status::BodyTooLarge);
}

void test_http2_data_windows() {
    using namespace http2;
    Connection connection;
    struct Output { std::uint8_t type, flags; std::uint32_t id; std::size_t size; };
    std::vector<Output> sent;
    const Connection::Sink sink = [&](auto hdr, auto payload, const Connection::Owner&) {
        std::uint32_t id = 0;
        for (auto v : hdr.subspan(5, 4)) id = (id << 8) | v;
        sent.push_back({hdr[3], hdr[4], id, payload.size()});
        return true;
    };
    const Connection::Dispatch dispatch = [](std::uint32_t, http::Request& r) {
        if (r.method == http::Method::Head) return http::Response::text("hello");
        return http::Response::text(std::string(70'000, 'x'));
    };
    check(connection.begin(sink), "Emit server HTTP/2 SETTINGS");
    constexpr std::array<std::uint8_t, 6> small_window{0,4,0,0,0,4};
    check(connection.accept({small_window,0,4,0}, sink, dispatch), "Set peer HTTP/2 stream window to four");
    const auto request = from_hex("828684410f7777772e6578616d706c652e636f6d").value();
    check(connection.accept({request,1,1,5}, sink, dispatch) &&
          connection.accept({request,3,1,5}, sink, dispatch), "Two active HTTP/2 response streams");
    constexpr std::array<std::uint8_t, 6> zero_window{0,4,0,0,0,0};
    check(connection.accept({zero_window,0,4,0}, sink, dispatch) && connection.pump(sink) == 0 &&
          connection.accept({small_window,0,4,0}, sink, dispatch),
          "SETTINGS pauses and resumes already queued streams");
    check(connection.pump(sink) == 8 && connection.pump(sink) == 0 &&
          sent[sent.size()-2].id == 1 && sent.back().id == 3,
          "HTTP/2 fair sweep uses per-stream credit and stalls at zero");

    constexpr std::array<std::uint8_t, 4> more{0,2,0,0};
    check(connection.accept({more,1,8,0},sink,dispatch) &&
          connection.accept({more,3,8,0},sink,dispatch), "Stream WINDOW_UPDATE");
    std::size_t total = 8;
    for (;;) {
        const auto n = connection.pump(sink).value();
        if (!n) break;
        total += n;
    }
    check(total == 65'535, "HTTP/2 connection window independently stalls both streams");
    check(connection.accept({more,0,8,0},sink,dispatch), "Connection WINDOW_UPDATE");
    for (;;) {
        const auto n = connection.pump(sink).value();
        if (!n) break;
        total += n;
    }
    check(total == 140'000 &&
          std::ranges::count_if(sent,[](const Output& f){return f.type == 0 && (f.flags & 1);}) == 2,
          "HTTP/2 stream DATA ends after both full bodies");

    Connection dense;
    sent.clear();
    check(dense.begin(sink) && dense.accept({{},0,4,0}, sink, dispatch), "Begin dense HTTP/2 sweep");
    for (std::uint32_t id = 1; id <= 9; id += 2) {
        check(dense.accept({request,id,1,5}, sink, dispatch), "Queue response for dense sweep");
    }
    check(dense.pump(sink) == 65'535 && sent.back().id == 7 &&
          dense.pump(sink) == 0, "Connection window stops the sweep before the fifth stream");
    constexpr std::array<std::uint8_t, 4> frame_credit{0,0,0x40,0};
    check(dense.accept({frame_credit,0,8,0}, sink, dispatch) &&
          dense.pump(sink) == 16'384 && sent.back().id == 9,
          "Window refill resumes at the next stream, not the start of the array");

    Connection reuse;
    sent.clear();
    check(reuse.begin(sink) && reuse.accept({zero_window,0,4,0}, sink, dispatch),
          "Start HTTP/2 slot-reuse fixture with suspended DATA");
    const auto last_id = static_cast<std::uint32_t>(2 * Connection::StreamCap - 1);
    const auto reused_id = last_id + 2;
    for (std::uint32_t id = 1; id <= last_id; id += 2) {
        check(reuse.accept({request,id,1,5}, sink, dispatch), "Fill every HTTP/2 stream slot");
    }
    constexpr std::array<std::uint8_t, 4> cancel{0,0,0,8};
    check(reuse.accept({cancel,1,3,0}, sink, dispatch) &&
          reuse.accept({request,reused_id,1,5}, sink, dispatch), "A cancelled stream frees its slot");
    check(reuse.accept({frame_credit,last_id,8,0}, sink, dispatch) &&
          reuse.accept({frame_credit,reused_id,8,0}, sink, dispatch) &&
          reuse.pump(sink) == 32'768 && sent[sent.size()-2].id == reused_id && sent.back().id == last_id,
          "Lookup reaches the last slot and a new response reuses the first one");
}

void test_http2_protocol_hardening() {
    using namespace http2;
    struct Emitted { std::uint8_t type, flags; std::uint32_t id; std::vector<std::uint8_t> payload; };
    std::vector<Emitted> out;
    const Connection::Sink sink = [&](auto hdr, auto payload, const Connection::Owner&) {
        std::uint32_t id = 0;
        for (auto v : hdr.subspan(5, 4)) id = (id << 8) | v;
        out.push_back({hdr[3], hdr[4], id, {payload.begin(), payload.end()}});
        return true;
    };
    auto last_error_code = [&]() -> std::uint32_t {
        check(!out.empty() && out.back().payload.size() >= 4, "Expected control frame payload");
        const auto& p = out.back().payload;
        const std::size_t off = out.back().type == 7 ? 4 : 0;
        return (std::uint32_t{p[off]} << 24) | (std::uint32_t{p[off + 1]} << 16) |
               (std::uint32_t{p[off + 2]} << 8) | p[off + 3];
    };

    // 1. Pre-encoded static security headers parity + override + HSTS + trace ID
    {
        std::vector<std::uint8_t> block;
        hpack::ResponseEncoder enc(block);
        check(enc.begin(200) && enc.append_static_security_headers(), "Encode pre-encoded static security headers");
        hpack::Decoder dec;
        std::vector<hpack::Header> fields;
        check(dec.decode(block, fields) == hpack::DecodeStatus::Ok && fields.size() == 6 &&
              fields[1].name == "x-content-type-options" && fields[1].value == "nosniff" &&
              fields[2].name == "x-frame-options" && fields[2].value == "DENY" &&
              fields[3].name == "referrer-policy" && fields[3].value == "same-origin" &&
              fields[4].name == "permissions-policy" &&
              fields[5].name == "content-security-policy" && fields[5].value == http::kStaticCspHeader,
              "Pre-encoded HTTP/2 static security headers match HTTP/1.1 contract");

        Connection conn;
        out.clear();
        const auto get_hdr = from_hex("828684410f7777772e6578616d706c652e636f6d").value();
        constexpr std::string_view generation_name = "x-fsus-search-index-generation";
        constexpr std::string_view generation_value = "1770000000123456";
        const Connection::Dispatch disp = [generation_value](std::uint32_t id, http::Request& r) {
            r.trace_id = "0123456789abcdef0123456789abcdef";
            r.is_https = true;
            auto resp = http::Response::text("ok");
            resp.use_static_security_headers = true;
            resp.set_header("Referrer-Policy", "no-referrer");
            resp.set_header("Connection", "keep-alive"); // Hop-by-hop stripped cleanly.
            resp.set_header("X-Fsus-Search-Index-Generation", generation_value);
            if (id == 3) resp.set_header("X-Fsus-Trace-Id", "explicit-trace");
            return resp;
        };
        check(conn.begin(sink) && conn.accept({{}, 0, 4, 0}, sink, disp) &&
              conn.accept({get_hdr, 1, 1, 5}, sink, disp), "Respond with static security headers & override");
        const auto& hdr_frame = out.back();
        check(hdr_frame.type == 1 && hdr_frame.id == 1, "Emitted HEADERS frame");
        hpack::Decoder rdec;
        std::vector<hpack::Header> rfields;
        check(rdec.decode(hdr_frame.payload, rfields) == hpack::DecodeStatus::Ok, "Decode response HPACK");
        auto find_hdr = [&](std::string_view n) -> std::optional<std::string_view> {
            for (const auto& f : rfields) if (f.name == n) return f.value;
            return std::nullopt;
        };
        check(find_hdr("x-fsus-trace-id") == "0123456789abcdef0123456789abcdef" &&
              find_hdr("referrer-policy") == "no-referrer" &&
              find_hdr("x-frame-options") == "DENY" &&
              find_hdr("strict-transport-security") == http::kStaticHstsHeader &&
              !find_hdr("connection").has_value(),
              "HTTP/2 static security headers honor overrides, trace-id, HSTS, and strip hop-by-hop headers");
        check(find_hdr(generation_name) == generation_value && std::ranges::count_if(rfields, [&](const auto& h) {
            return h.name == generation_name;
        }) == 1, "HTTP/2 emits exactly one inline search generation header");
        require(conn.accept({get_hdr, 3, 1, 5}, sink, disp) && out.back().type == 1 && out.back().id == 3 &&
                rdec.decode(out.back().payload, rfields) == hpack::DecodeStatus::Ok,
                "Decode a response with an explicit trace ID on the same connection");
        check(find_hdr("x-fsus-trace-id") == "explicit-trace" && std::ranges::count_if(rfields, [](const auto& h) {
            return h.name == "x-fsus-trace-id";
        }) == 1, "An explicit response trace ID suppresses the generated header");
    }

    // A connection indexes only its fixed CSP, in emitted header-block order.
    {
        Connection conn;
        hpack::Decoder decoder;
        std::vector<hpack::Header> fields;
        const auto request = from_hex("82868441096c6f63616c686f7374").value();
        const Connection::Dispatch deferred = [](std::uint32_t, http::Request&) -> std::optional<http::Response> {
            return std::nullopt;
        };
        const auto settings = [&](std::span<const std::uint8_t> payload) {
            require(conn.accept({payload, 0, 4, 0}, sink, deferred), "Apply peer SETTINGS to the CSP fixture");
            check(out.back().type == 4 && out.back().flags == 1, "Peer SETTINGS are acknowledged");
        };
        const auto open = [&](std::uint32_t id) {
            require(conn.accept({request, id, 1, 5}, sink, deferred), "Open a pending CSP fixture request");
        };
        const auto complete = [&](std::uint32_t id, std::string_view override_csp = {}) {
            auto response = http::Response::text("");
            response.use_static_security_headers = true;
            if (!override_csp.empty()) response.set_header("Content-Security-Policy", override_csp);
            require(conn.complete(id, std::move(response), sink), "Complete a CSP fixture request");
        };
        const auto headers = [&](std::uint32_t id, std::string_view status, std::string_view csp) {
            require(out.back().type == 1 && out.back().id == id && (out.back().flags & 4) != 0,
                    "Capture one complete HEADERS block for the selected stream");
            auto block = out.back().payload;
            require(decoder.decode(block, fields) == hpack::DecodeStatus::Ok,
                    "Decode response blocks on one peer in emitted order");
            const auto matches = [&](std::string_view name, std::string_view value) {
                return std::ranges::count_if(fields, [name](const auto& h) { return h.name == name; }) == 1 &&
                    std::ranges::any_of(fields, [name, value](const auto& h) { return h.name == name && h.value == value; });
            };
            check(matches(":status", status) && matches("content-security-policy", csp),
                  "The intended status and one exact CSP survive HPACK");
            return block;
        };
        const auto has_prefix = [](std::span<const std::uint8_t> block, std::span<const std::uint8_t> prefix) {
            return block.size() >= prefix.size() && std::ranges::equal(block.first(prefix.size()), prefix);
        };
        constexpr auto default_csp = http::kStaticCspHeader;
        constexpr std::string_view custom_csp = "default-src 'none'";
        constexpr std::array<std::uint8_t, 3> capacity_294{0x3f, 0x87, 0x02};
        constexpr std::array<std::uint8_t, 4> clear_then_refill{0x20, 0x3f, 0x87, 0x02};
        constexpr std::array<std::uint8_t, 6> no_table{0, 1, 0, 0, 0, 0};
        constexpr std::array<std::uint8_t, 6> full_table{0, 1, 0, 0, 0x10, 0};
        constexpr std::array<std::uint8_t, 18> clear_refill_small_headers{
            0, 1, 0, 0, 0, 0, 0, 1, 0, 0, 0x10, 0, 0, 6, 0, 0, 0, 128
        };
        constexpr std::array<std::uint8_t, 6> full_headers{0, 6, 0, 0, 0x80, 0};

        out.clear();
        require(conn.begin(sink), "Begin fixed CSP indexing fixture");
        settings({});
        open(1);
        open(3);
        complete(3);
        const auto cold = headers(3, "200", default_csp);
        check(has_prefix(cold, capacity_294), "First HEADERS selects the 294-byte CSP table");
        complete(1);
        const auto warm = headers(1, "200", default_csp);

        std::vector<std::uint8_t> literal;
        hpack::ResponseEncoder stateless(literal);
        require(stateless.begin(200) && stateless.append_known_lower("content-security-policy", default_csp),
                "Build the ordinary literal CSP for the wire-size comparison");
        const auto literal_csp = std::span(literal).subspan(1);
        require(cold.size() >= capacity_294.size() + literal_csp.size(), "Cold header includes a full CSP literal");
        const auto cold_fields = std::span(cold).subspan(capacity_294.size());
        const auto cold_csp = cold_fields.last(literal_csp.size());
        check(cold_csp.front() == 0x40 && std::ranges::equal(cold_csp.subspan(1), literal_csp.subspan(1)),
              "The first default CSP is inserted with its ordinary literal bytes");
        const auto warm_prefix = cold_fields.first(cold_fields.size() - cold_csp.size());
        require(warm.size() == warm_prefix.size() + 1, "A warm repeat saves exactly the CSP literal minus one byte");
        check(std::ranges::equal(std::span(warm).first(warm_prefix.size()), warm_prefix) && warm.back() == 0xbe,
              "A warm repeat changes only the fixed CSP to dynamic index 62");

        open(5);
        complete(5, custom_csp);
        const auto custom = headers(5, "200", custom_csp);
        hpack::Decoder fresh;
        check(fresh.decode(custom, fields) == hpack::DecodeStatus::Ok &&
              fresh.decode(std::array<std::uint8_t, 1>{0xbe}, fields) == hpack::DecodeStatus::CompressionError,
              "A custom CSP is a literal without dynamic insertion");
        open(7);
        complete(7);
        check(headers(7, "200", default_csp) == warm, "A custom CSP leaves the fixed entry available");

        settings(no_table);
        open(9);
        complete(9);
        const auto disabled = headers(9, "200", default_csp);
        check(disabled.size() > literal_csp.size() && disabled.front() == 0x20 &&
              std::ranges::equal(std::span(disabled).last(literal_csp.size()), literal_csp),
              "A zero peer table limit evicts the CSP and uses a literal");
        settings(full_table);
        open(11);
        complete(11);
        check(headers(11, "200", default_csp) == cold, "Refilling after zero inserts the fixed CSP again");

        settings(clear_refill_small_headers);
        open(13);
        const auto before_rejection = out.size();
        complete(13);
        check(out.size() == before_rejection + 1 && out.back().type == 3 && out.back().id == 13,
              "A rejected header list emits only RST_STREAM");
        settings(full_headers);

        // POST with a Content-Length above the request-body limit.
        const auto oversized = from_hex("83868441096c6f63616c686f73740f0d083235313635383235").value();
        require(conn.accept({oversized, 15, 1, 5}, sink, deferred), "Accept a request that emits 413 HEADERS");
        const auto rejected = headers(15, "413", default_csp);
        check(has_prefix(rejected, clear_then_refill),
              "The next successful HEADERS carries the pending minimum then final table size");
        open(17);
        complete(17);
        check(std::ranges::equal(headers(17, "200", default_csp), cold_fields),
              "The 413 sends a literal without priming the fixed CSP entry");
        open(19);
        complete(19);
        check(headers(19, "200", default_csp) == warm, "The next default CSP can be indexed on the same connection");

        open(21);
        open(23);
        auto fragmented = http::Response::text("");
        fragmented.use_static_security_headers = true;
        // A never-indexed cookie stays literal and forces one CONTINUATION.
        fragmented.set_header("Set-Cookie", "fixture=" + std::string(DefaultMaxFramePayload, 'x'));
        unsigned rejected_continuations = 0;
        const Connection::Sink reject_continuation = [&](auto hdr, auto payload, const Connection::Owner& owner) {
            if (hdr[3] != 9) return sink(hdr, payload, owner);
            ++rejected_continuations;
            return false;
        };
        const auto before_fragment = out.size();
        require(!conn.complete(21, std::move(fragmented), reject_continuation), "Reject the response CONTINUATION");
        require(rejected_continuations == 1 && out.size() == before_fragment + 1 &&
                out.back().type == 1 && out.back().id == 21 && (out.back().flags & 4) == 0,
                "Only the first HEADERS fragment was accepted by the sink");
        complete(23);
        check(conn.is_stopped() && !conn.accept({request, 25, 1, 5}, sink, deferred) &&
              !conn.pump(sink) && !conn.goaway(sink) && out.size() == before_fragment + 1,
              "A rejected CONTINUATION prevents further frames on the stopped connection");

        conn.reset_for_reuse({});
        out.clear();
        require(conn.begin(sink), "Begin a new connection with the recycled wrapper");
        settings({});
        const auto synchronous = [](std::uint32_t, http::Request&) -> std::optional<http::Response> {
            auto response = http::Response::text("");
            response.use_static_security_headers = true;
            return response;
        };
        require(conn.accept({request, 1, 1, 5}, sink, synchronous),
                "Emit a synchronous response on the recycled connection");
        hpack::Decoder recycled_peer;
        check(out.back().type == 1 && out.back().id == 1 && (out.back().flags & 4) != 0 &&
              out.back().payload == cold &&
              recycled_peer.decode(out.back().payload, fields) == hpack::DecodeStatus::Ok &&
              std::ranges::any_of(fields, [](const auto& h) {
                  return h.name == "content-security-policy" && h.value == http::kStaticCspHeader;
              }), "The recycled connection selects 294 bytes and inserts the CSP for a fresh decoder");
    }

    // 2. Batched receive WINDOW_UPDATE (no per-frame amplification) + FLOW_CONTROL_ERROR enforcement
    {
        Connection conn;
        out.clear();
        std::vector<std::uint8_t> received_body;
        const Connection::Dispatch disp = [&](std::uint32_t, http::Request& r) {
            received_body.assign(r.body.begin(), r.body.end());
            return http::Response::text("ok");
        };
        check(conn.begin(sink) && conn.accept({{}, 0, 4, 0}, sink, disp), "Begin receive flow-control fixture");
        // POST / with no END_STREAM
        const auto post_hdr = from_hex("838684410f7777772e6578616d706c652e636f6d").value();
        check(conn.accept({post_hdr, 1, 1, 4}, sink, disp), "Open POST stream");
        const std::size_t before_data = out.size();
        std::array<std::uint8_t, 100> tiny{};
        tiny.fill(0x41);
        for (int i = 0; i < 32; ++i) {
            check(conn.accept({tiny, 1, 0, 0}, sink, disp), "Accept small DATA chunk");
        }
        check(out.size() == before_data, "Small DATA frames do not amplify into per-frame WINDOW_UPDATEs");

        std::vector<std::uint8_t> chunk(16'384, 0x42);
        for (int i = 0; i < 8; ++i) {
            check(conn.accept({chunk, 1, 0, 0}, sink, disp), "Cross half of LocalStreamRecvWindow");
        }
        const auto stream_wu = std::ranges::count_if(std::span(out).subspan(before_data), [](const Emitted& e) {
            return e.type == 8 && e.id == 1;
        });
        check(stream_wu == 1, "Crossing half-window emits exactly one batched stream WINDOW_UPDATE");

        // Now send valid trailers ending stream 1
        std::vector<std::uint8_t> trailer_block;
        // Literal without indexing: name "x-trailer", value "yes"
        trailer_block.push_back(0x00);
        trailer_block.push_back(9);
        for (char c : std::string_view("x-trailer")) trailer_block.push_back(static_cast<std::uint8_t>(c));
        trailer_block.push_back(3);
        for (char c : std::string_view("yes")) trailer_block.push_back(static_cast<std::uint8_t>(c));
        check(conn.accept({trailer_block, 1, 1, 5}, sink, disp) &&
              received_body.size() == 32 * 100 + 8 * 16'384,
              "Valid HTTP/2 request trailers finish open stream cleanly");

        // Invalid trailers with pseudo-header -> RST_STREAM(PROTOCOL_ERROR)
        check(conn.accept({post_hdr, 3, 1, 4}, sink, disp), "Open stream 3 for bad trailers");
        const auto bad_trailer = from_hex("82").value(); // :method GET pseudo-header
        check(conn.accept({bad_trailer, 3, 1, 5}, sink, disp) &&
              out.back().type == 3 && out.back().id == 3 && last_error_code() == 1,
              "Pseudo-header in HTTP/2 trailers triggers stream PROTOCOL_ERROR");

        // Receive flow-control violation on stream window (exceeding 256 KiB without respecting limit)
        // Use stream 5 on a fresh connection with chunk > remaining stream window
        Connection fc;
        out.clear();
        check(fc.begin(sink) && fc.accept({{}, 0, 4, 0}, sink, disp), "Begin flow-control violation fixture");
        // Verify PRIORITY validation (stream 0 and bad size)
        std::array<std::uint8_t, 5> prio{};
        check(fc.accept({prio, 1, 2, 0}, sink, disp), "Valid PRIORITY frame is ignored");
        std::array<std::uint8_t, 4> bad_prio{};
        check(!fc.accept({bad_prio, 1, 2, 0}, sink, disp) && out.back().type == 7 && last_error_code() == 6,
              "Malformed PRIORITY frame triggers connection FRAME_SIZE_ERROR");
    }

    {
        constexpr std::size_t large = 256 * 1024;
        http::OwnedBody binary(std::vector<std::uint8_t>(large, 0x51));
        const auto allocation = binary.data();
        binary.recycle_request();
        const std::vector<std::uint8_t> replacement(large, 0x27);
        binary.append_data(std::span(replacement).first(1), large);
        require(binary.capacity() <= 16384 && binary.data() != allocation,
                "An early byte does not capture a large spare allocation");
        binary.append_data(std::span(replacement).subspan(1), large);
        check(binary.data() == allocation && std::ranges::equal(binary, replacement),
              "Framed upload takes the cleared spare only when its reservation reaches the same size");
        std::string text(large, 'Z');
        const auto* original = text.data();
        http::OwnedBody owned;
        owned.adopt(std::move(text));
        owned.recycle_request();
        std::string prefix("prefix");
        http::OwnedBody::grow_input(prefix, large, large);
        check(prefix.data() == original && prefix == "prefix",
              "Reused HTTP/1 storage publishes only the current upload prefix");

        constexpr std::size_t window = 64 * 1024;
        std::string boundary(window, 'X');
        const auto* window_storage = boundary.data();
        owned.adopt(std::move(boundary));
        owned.recycle_request();
        std::string small("now");
        http::OwnedBody::grow_input(small, 4096, 16384);
        require(small.data() != window_storage && small == "now", "Small prefixes keep their allocation budget");
        http::OwnedBody::grow_input(small, window, window);
        check(small.data() == window_storage && small == "now", "Reuse a wiped 64 KiB HTTP/1 upload");

        constexpr std::size_t prefix_size = 256 * 1024, full_upload = 1024 * 1024;
        http::Http1UploadSlot slot;
        std::string first(prefix_size - 1, 'f'), second(prefix_size, 's');
        require(!slot.try_take(1, second, full_upload), "An empty upload slot does not preallocate");
        std::string warm(full_upload, 'x');
        const auto* warm_storage = warm.data();
        owned.adopt(std::move(warm));
        owned.recycle_request();
        require(!slot.try_take(1, first, full_upload) && !slot.try_take(1, second, full_upload / 2) &&
                !slot.try_take(1, second, full_upload * 2), "Require actual input and a matching final capacity");
        first.push_back('f');
        require(slot.try_take(1, first, full_upload) && first.data() == warm_storage && first == std::string(prefix_size, 'f'),
                "Move the prefix into existing storage without publishing stale bytes");
        owned.adopt(std::string(full_upload, 'y'));
        owned.recycle_request();
        slot.release(2);
        require(!slot.try_take(2, second, full_upload), "Another descriptor cannot release or duplicate an active slot");
        slot.release(1);
        require(slot.try_take(2, second, full_upload) && second == std::string(prefix_size, 's'),
                "Completion or close allows the next descriptor to use the slot");
        slot.release(2);

        constexpr auto cap = http::kMaxHttpBodyBytes;
        std::size_t previous = 0;
        unsigned changes = 0;
        for (std::size_t n = 1; n < cap; n += 257) {
            const auto target = http::body_reserve_target(n, cap);
            require(target >= n && target <= std::min(cap, std::max<std::size_t>(16384, 2 * n)),
                    "Body reservations track received bytes within a factor of two after the initial window");
            if (target != previous) ++changes;
            previous = target;
        }
        check(changes <= 12 && http::body_reserve_target(262145, cap) == 524288 &&
              http::body_reserve_target(20000, 21345) == 21345,
              "Body growth is logarithmic and respects declared and connection limits");

        Connection conn;
        out.clear();
        unsigned calls = 0;
        const auto dispatch = [&](std::uint32_t, http::Request& r) -> std::optional<http::Response> {
            ++calls;
            require(r.body.size() == 3 && r.body[0] == 1 && r.body[1] == 2 && r.body[2] == 3,
                    "A recycled stream has only its own body");
            return http::Response::text("", 204);
        };
        const auto post = from_hex("8386844101780f0d0133").value();
        const std::array<std::uint8_t, 3> data{1,2,3};
        require(conn.begin(sink) && conn.accept({{}, 0, 4, 0}, sink, dispatch) &&
                conn.accept({post, 1, 1, 4}, sink, dispatch) &&
                conn.accept({data, 1, 0, 0}, sink, dispatch), "Fill declared request length");
        check(conn.accept({data, 1, 0, 1}, sink, dispatch) && out.back().type == 3 && last_error_code() == 1 &&
              calls == 0 && conn.accept({post, 3, 1, 4}, sink, dispatch) &&
              conn.accept({data, 3, 0, 1}, sink, dispatch) && calls == 1,
              "Reject excess DATA before appending and restore stream accounting");
    }

    // 3. Oversized Content-Length -> HTTP 413 + RST_STREAM(NO_ERROR)
    {
        Connection conn;
        out.clear();
        const Connection::Dispatch disp = [](std::uint32_t, http::Request&) { return http::Response::text("no"); };
        check(conn.begin(sink) && conn.accept({{}, 0, 4, 0}, sink, disp), "Begin 413 fixture");
        // Build HEADERS: :method POST, :scheme http, :path /, :authority localhost, content-length: 25165825
        std::vector<std::uint8_t> blk = from_hex("83868441096c6f63616c686f7374").value();
        blk.push_back(0x0f); blk.push_back(0x0d); // static index 28 = content-length
        constexpr std::string_view big = "25165825";
        blk.push_back(static_cast<std::uint8_t>(big.size()));
        for (char c : big) blk.push_back(static_cast<std::uint8_t>(c));
        check(conn.accept({blk, 1, 1, 4}, sink, disp), "Accept oversized Content-Length request");
        check(out.size() >= 2 && out[out.size() - 2].type == 1 && (out[out.size() - 2].flags & 1) != 0 &&
              out.back().type == 3 && out.back().id == 1 && last_error_code() == 0,
              "Oversized HTTP/2 Content-Length emits 413 HEADERS(END_STREAM) + RST_STREAM(NO_ERROR)");
        hpack::Decoder d;
        std::vector<hpack::Header> f;
        check(d.decode(out[out.size() - 2].payload, f) == hpack::DecodeStatus::Ok &&
              !f.empty() && f[0].name == ":status" && f[0].value == "413",
              "Oversized HTTP/2 request receives status 413");
    }

    // 4. Large (> 8 MiB) owned response streams through OutputQueue without hitting multi-stream cap
    {
        Connection conn;
        OutputQueue queue;
        const Connection::Sink qsink = [&](auto h, auto p, const Connection::Owner& owner) {
            return queue.push(h, p, owner);
        };
        std::vector<std::uint8_t> large_body(9 * 1024 * 1024, 0x5Au);
        const Connection::Dispatch disp = [&](std::uint32_t, http::Request&) {
            return http::Response::bytes_owned(large_body, "application/zip", 200);
        };
        const auto get_req = from_hex("82868441096c6f63616c686f7374").value();
        constexpr std::array<std::uint8_t, 6> win_16m{0, 4, 0x01, 0, 0, 0};
        constexpr std::array<std::uint8_t, 4> conn_16m{0x01, 0, 0, 0};
        check(conn.begin(qsink) && conn.accept({win_16m, 0, 4, 0}, qsink, disp) &&
              conn.accept({conn_16m, 0, 8, 0}, qsink, disp) &&
              conn.accept({get_req, 1, 1, 5}, qsink, disp),
              "Accept 9 MiB owned HTTP/2 response");
        std::size_t drained_bytes = 0;
        const OutputQueue::Write devnull = [&](auto spans, bool&) -> std::ptrdiff_t {
            std::ptrdiff_t n = 0;
            for (const auto& s : spans) n += static_cast<std::ptrdiff_t>(s.size);
            drained_bytes += static_cast<std::size_t>(n);
            return n;
        };
        std::size_t pumped_total = 0;
        while (conn.active() || !queue.empty()) {
            const auto budget = queue.pump_frame_budget();
            if (budget > 0) {
                const auto n = conn.pump(qsink, 0, budget);
                check(n.has_value(), "Large owned response pumps cleanly");
                pumped_total += *n;
            }
            if (!queue.empty()) check(queue.flush(devnull) == WriteResult::Progress, "Large owned response flushes");
        }
        check(pumped_total == large_body.size() && drained_bytes > large_body.size(),
              "9 MiB owned response drains completely through bounded OutputQueue");
    }

    // 5. GOAWAY graceful shutdown
    {
        Connection conn;
        out.clear();
        const Connection::Dispatch async_disp = [](std::uint32_t, http::Request&) -> std::optional<http::Response> {
            return std::nullopt;
        };
        const auto get_req = from_hex("82868441096c6f63616c686f7374").value();
        check(conn.begin(sink) && conn.accept({{}, 0, 4, 0}, sink, async_disp) &&
              conn.accept({get_req, 1, 1, 5}, sink, async_disp), "Open stream 1 before GOAWAY");
        out.clear();
        check(conn.goaway(sink, 0) && out.size() == 1 && out.back().type == 7 && last_error_code() == 0,
              "Server emits graceful GOAWAY(NO_ERROR)");
        out.clear();
        check(conn.accept({get_req, 3, 1, 5}, sink, async_disp) &&
              out.back().type == 3 && out.back().id == 3 && last_error_code() == 7,
              "New streams after GOAWAY are rejected with REFUSED_STREAM");
        check(conn.complete(1, http::Response::text("finished"), sink) &&
              conn.pump(sink) == 8 && !conn.active(),
              "In-flight stream before GOAWAY completes cleanly");
    }

    // 6. Rapid Reset (CVE-2023-44487) and PING flood defense -> GOAWAY(ENHANCE_YOUR_CALM)
    {
        Connection rr;
        out.clear();
        const Connection::Dispatch async_disp = [](std::uint32_t, http::Request&) -> std::optional<http::Response> {
            return std::nullopt;
        };
        const auto get_req = from_hex("82868441096c6f63616c686f7374").value();
        constexpr std::array<std::uint8_t, 4> cancel{0, 0, 0, 8};
        check(rr.begin(sink) && rr.accept({{}, 0, 4, 0}, sink, async_disp), "Begin rapid-reset fixture");
        bool triggered = false;
        for (std::uint32_t id = 1; id < 400; id += 2) {
            if (!rr.accept({get_req, id, 1, 5}, sink, async_disp) ||
                !rr.accept({cancel, id, 3, 0}, sink, async_disp)) {
                triggered = true;
                break;
            }
        }
        check(triggered && out.back().type == 7 && last_error_code() == 11,
              "Rapid Reset burst terminates with GOAWAY(ENHANCE_YOUR_CALM)");

        Connection pf;
        out.clear();
        check(pf.begin(sink) && pf.accept({{}, 0, 4, 0}, sink, async_disp), "Begin PING flood fixture");
        constexpr std::array<std::uint8_t, 8> ping{1, 2, 3, 4, 5, 6, 7, 8};
        bool ping_blocked = false;
        for (int i = 0; i < 300; ++i) {
            if (!pf.accept({ping, 0, 6, 0}, sink, async_disp)) {
                ping_blocked = true;
                break;
            }
        }
        check(ping_blocked && out.back().type == 7 && last_error_code() == 11,
              "Control-frame PING flood terminates with GOAWAY(ENHANCE_YOUR_CALM)");
    }

    std::cout << "  [PASS] HTTP/2 Protocol Hardening (Static Sec HPACK, Batched Flow Control, Trailers, 413, 9MiB Stream, GOAWAY, Rapid-Reset)\n";
}

void test_http2_file_prefetch() {
    using namespace http2;
    struct Frame {
        std::uint8_t type, flags;
        std::uint32_t id;
        std::vector<std::uint8_t> payload;
    };
    std::vector<Frame> out;
    const Connection::Sink sink = [&](auto header, auto payload, const Connection::Owner&) {
        std::uint32_t id = 0;
        for (auto v : header.subspan(5, 4)) id = (id << 8) | v;
        out.push_back({header[3], header[4], id, {payload.begin(), payload.end()}});
        return true;
    };

    constexpr std::size_t offset = 31;
    constexpr std::uint32_t burst = 32 * 1024;
    constexpr std::size_t public_burst = 1024 * 1024;
    constexpr std::size_t file_window = 256 * 1024;
    constexpr std::size_t frame_bytes = 16 * 1024;
    constexpr std::size_t paced_window = 64 * 1024;
    constexpr std::size_t paced_tail = paced_window + 32 * 1024;
    constexpr std::array<std::size_t, 5> burst_windows{64 * 1024, file_window, file_window, file_window, 192 * 1024};
    std::vector<std::uint8_t> pattern(96 * 1024);
    for (std::size_t i = 0; i < pattern.size(); ++i) pattern[i] = static_cast<std::uint8_t>((i * 73 + 19) & 255);
    std::vector<std::uint8_t> public_pattern(public_burst + paced_tail);
    for (std::size_t i = 0; i < public_pattern.size(); ++i) {
        public_pattern[i] = static_cast<std::uint8_t>((i * 73 + (i / frame_bytes) * 19) & 255);
    }

    Connection conn;
    bool valid = true;
    const Connection::Dispatch disp = [&](std::uint32_t id, http::Request&) {
        if (id == 5) return http::Response::text("hot");
        const bool public_file = id == 13 || id == 15;
        const auto contents = public_file ? std::span<const std::uint8_t>(public_pattern)
                                          : std::span<const std::uint8_t>(pattern);
        auto f = sys::FileFd::create_unlinked_temp();
        if (id != 11) {
            f.write_all(std::array<std::uint8_t, offset>{});
            f.write_all(contents);
            f.write_all(std::array<std::uint8_t, 8>{});
        }
        http::Response r;
        r.status = id == 3 ? 206 : 200;
        r.set_content_type("application/octet-stream");
        r.sendfile_fd = std::move(f);
        r.sendfile_offset = offset;
        r.sendfile_length = contents.size();
        if (id == 3 || public_file) {
            r.sendfile_burst_bytes = public_file ? public_burst : burst;
            r.sendfile_pace_bytes_per_sec = 8 * 1024 * 1024;
        }
        if (id == 7 || id == 15) r.sendfile_still_valid = [&valid] { return valid; };
        return r;
    };

    struct PendingRead {
        std::uint32_t id;
        std::shared_ptr<const sys::FileFd> fd;
        std::uint64_t offset;
        std::shared_ptr<Connection::FileRead> result;
    };
    std::optional<PendingRead> pending;
    bool admit_read = true;
    unsigned submissions = 0;
    const Connection::FileReader read_file = [&](auto id, const auto& fd, auto read_offset, auto length)
        -> std::shared_ptr<Connection::FileRead> {
        ++submissions;
        if (!admit_read) return {};
        const auto cap = id == 13 || id == 15 ? Connection::MaxBurstFileReadWindow : Connection::MaxAdaptiveDataFrame;
        check(!pending && length > 0 && length <= cap, "At most one bounded file read");
        auto result = std::make_shared<Connection::FileRead>();
        result->length = length;
        pending.emplace(PendingRead{id, fd, read_offset, result});
        return result;
    };
    const auto finish_read = [&] {
        check(pending.has_value(), "File read was scheduled");
        auto [id, fd, read_offset, result] = std::move(*pending);
        pending.reset();
        result->bytes = std::make_unique_for_overwrite<std::uint8_t[]>(result->length);
        result->received = fd->pread_exact({result->bytes.get(), result->length}, read_offset);
        check(conn.complete_file_read(id, result), "Apply read completion to its stream");
    };

    constexpr std::array<std::uint8_t, 6> no_window{0, 4, 0, 0, 0, 0};
    constexpr std::array<std::uint8_t, 6> big_window{0, 4, 0, 0x08, 0, 0};
    constexpr std::array<std::uint8_t, 4> conn_increment{0, 0x08, 0, 0};
    const auto head_req = from_hex("020448454144868441096c6f63616c686f7374").value();
    const auto get_req = from_hex("82868441096c6f63616c686f7374").value();
    std::int64_t now_ns = 1'000'000'000LL;
    const auto pump = [&] { return conn.pump(sink, now_ns, Connection::StreamCap, read_file).value(); };

    out.clear();
    check(conn.begin(sink) && conn.accept({no_window, 0, 4, 0}, sink, disp) &&
          conn.accept({conn_increment, 0, 8, 0}, sink, disp), "Begin file streaming fixture");
    check(conn.accept({head_req, 1, 1, 5}, sink, disp) &&
          out.back().type == 1 && (out.back().flags & 1) != 0 && !conn.active() && pump() == 0 && submissions == 0,
          "File HEAD ends on the headers without scheduling a read");

    check(conn.accept({get_req, 3, 1, 5}, sink, disp) && pump() == 0 && submissions == 0,
          "File reads wait for stream flow credit");
    check(conn.accept({big_window, 0, 4, 0}, sink, disp), "Grant stream credit");
    admit_read = false;
    check(pump() == 0 && submissions == 1 && !conn.has_ready_data_now(now_ns) &&
          conn.next_send_wake_ns(now_ns) > now_ns && pump() == 0 && submissions == 1,
          "File-read saturation backs off until the admission retry");
    now_ns = conn.next_send_wake_ns(now_ns);
    admit_read = true;
    check(pump() == 0 && pending && pending->offset == offset && pending->result->length == burst &&
          !conn.has_ready_data_now(now_ns) && conn.next_send_wake_ns(now_ns) == 0,
          "Read starts at the requested offset, stops at the burst boundary, and waits for completion");
    check(conn.accept({get_req, 5, 1, 5}, sink, disp) && pump() == 3 &&
          out.back().type == 0 && out.back().id == 5,
          "Same-connection hot DATA is delivered while a file read is pending");

    finish_read();
    check(conn.accept({no_window, 0, 4, 0}, sink, disp) && pump() == 0,
          "Completed prefetch cannot send after peer withdraws stream credit");
    check(conn.accept({big_window, 0, 4, 0}, sink, disp), "Reopen stream credit");
    out.clear();
    check(pump() == 16'384 && pump() == 16'384 && pump() == 0 && pending &&
          pending->offset == offset + burst && pending->result->length == 64 * 1024,
          "Paced body prefetch coalesces reads without changing DATA framing");
    finish_read();
    check(pump() == 16'384 && conn.next_send_wake_ns(now_ns) > now_ns && pump() == 0,
          "Buffered bytes still wait for the next pacing tick");
    for (int i = 0; i < 3; ++i) {
        now_ns = conn.next_send_wake_ns(now_ns);
        check(pump() == 16'384, "Paced DATA advances at its deadline");
    }
    std::vector<std::uint8_t> received;
    for (const auto& e : out) {
        if (e.type == 0 && e.id == 3) received.insert(received.end(), e.payload.begin(), e.payload.end());
    }
    check(!conn.active() && received == pattern && (out.back().flags & 1) != 0,
          "File response delivers precisely the requested bytes in order");

    check(conn.accept({get_req, 7, 1, 5}, sink, disp) && pump() == 0, "Start revocable file read");
    finish_read();
    check(pump() == 16'384, "Deliver the first frame from a prefetched chunk");
    valid = false;
    out.clear();
    check(pump() == 0 && !out.empty() && out.back().type == 3 && out.back().id == 7 &&
          out.back().payload == std::vector<std::uint8_t>{0, 0, 0, 8} && !conn.active(),
          "Revocation cancels even when additional bytes are buffered");

    check(conn.accept({get_req, 9, 1, 5}, sink, disp) && pump() == 0 && pending.has_value(),
          "Start file read before peer reset");
    auto cancelled = std::exchange(pending, std::nullopt);
    constexpr std::array<std::uint8_t, 4> reset_cancel{0, 0, 0, 8};
    check(conn.accept({reset_cancel, 9, 3, 0}, sink, disp) && cancelled->result->cancel.stop_requested(),
          "Peer reset cancels the outstanding file read");
    check(conn.accept({get_req, 11, 1, 5}, sink, disp) &&
          !conn.complete_file_read(9, cancelled->result) && pump() == 0,
          "Late file completion cannot attach to a reused stream slot");
    finish_read();
    check(pump() == 0 && out.back().type == 3 && out.back().id == 11 &&
          out.back().payload == std::vector<std::uint8_t>{0, 0, 0, 2} && !conn.active(),
          "Truncated file still resets the stream with INTERNAL_ERROR");

    constexpr std::array<std::uint8_t, 6> public_stream_credit{0, 4, 0, 0x20, 0, 0};
    constexpr std::array<std::uint8_t, 4> public_conn_increment{0, 0x20, 0, 0};
    check(conn.accept({public_stream_credit, 0, 4, 0}, sink, disp) &&
          conn.accept({public_conn_increment, 0, 8, 0}, sink, disp) &&
          conn.accept({get_req, 13, 1, 5}, sink, disp), "Open the production-size media burst with sufficient flow credit");
    out.clear();
    const unsigned before_public = submissions;
    std::size_t burst_sent = 0;
    for (const auto length : burst_windows) {
        check(pump() == 0 && pending && pending->offset == offset + burst_sent &&
              pending->result->length == length, "Start with a 64 KiB read and group later burst bytes");
        finish_read();
        for (std::size_t emitted = 0; emitted < length; emitted += frame_bytes) {
            check(pump() == frame_bytes && out.back().type == 0 && out.back().id == 13 &&
                  out.back().payload.size() == frame_bytes && out.back().flags == 0,
                  "A burst window preserves the peer DATA frame size");
        }
        burst_sent += length;
    }
    check(burst_sent == public_burst && submissions == before_public + burst_windows.size(),
          "The first MiB uses five read submissions");
    for (std::size_t sent = 0; sent < paced_tail; sent += paced_window) {
        const auto length = std::min(paced_window, paced_tail - sent);
        check(pump() == 0 && pending && pending->offset == offset + public_burst + sent &&
              pending->result->length == length, "Split the paced tail into reads of at most 64 KiB");
        finish_read();
        for (std::size_t emitted = 0; emitted < length; emitted += frame_bytes) {
            if (sent + emitted > 0) {
                const auto wake = conn.next_send_wake_ns(now_ns);
                check(wake > now_ns && pump() == 0, "A buffered paced frame cannot send before its deadline");
                now_ns = wake;
            }
            check(pump() == frame_bytes, "Send the next paced frame at its deadline");
        }
    }
    check(submissions == before_public + burst_windows.size() + 2, "The 96 KiB paced tail uses two read submissions");
    received.clear();
    for (const auto& e : out) {
        if (e.type == 0 && e.id == 13) received.insert(received.end(), e.payload.begin(), e.payload.end());
    }
    check(!conn.active() && received == public_pattern && (out.back().flags & 1) != 0,
          "The windowed response preserves every file byte and the final END_STREAM");

    constexpr std::array<std::uint8_t, 6> limited_credit{0, 4, 0, 2, 0x80, 0};
    valid = true;
    check(conn.accept({limited_credit, 0, 4, 0}, sink, disp) &&
          conn.accept({get_req, 15, 1, 5}, sink, disp) && pump() == 0 && pending &&
          pending->result->length == burst_windows.front(), "A new stream starts with a 64 KiB read");
    finish_read();
    for (std::size_t emitted = 0; emitted < burst_windows.front(); emitted += frame_bytes) {
        check(pump() == frame_bytes, "Deliver the first read under the initial stream credit");
    }
    check(pump() == 0 && pending && pending->offset == offset + burst_windows.front() &&
          pending->result->length == 96 * 1024, "Remaining stream credit limits the second burst window");
    finish_read();
    check(conn.accept({no_window, 0, 4, 0}, sink, disp) && pump() == 0,
          "A buffered window respects withdrawn credit");
    check(conn.accept({public_stream_credit, 0, 4, 0}, sink, disp) && pump() == frame_bytes,
          "Restored credit opens the buffered window");
    valid = false;
    out.clear();
    check(pump() == 0 && out.size() == 1 && out.back().type == 3 && out.back().id == 15 &&
          out.back().payload == std::vector<std::uint8_t>{0, 0, 0, 8} && !conn.active(),
          "Revocation discards the rest of a large buffered burst window");

    valid = true;
    check(conn.accept({get_req, 17, 1, 5}, sink, disp) && pump() == 0 && pending &&
          pending->result->length > frame_bytes, "Prepare a multi-frame read before a concurrent file truncation");
    auto short_read = pending->result;
    finish_read();
    --short_read->received;
    out.clear();
    check(pump() == 0 && out.size() == 1 && out.back().type == 3 && out.back().id == 17 &&
          out.back().payload == std::vector<std::uint8_t>{0, 0, 0, 2} && !conn.active(),
          "A short read resets the stream without releasing a partial DATA window");
}

void test_http2_adaptive_transport() {
    using namespace http2;
    struct Emitted {
        std::uint8_t type = 0;
        std::uint8_t flags = 0;
        std::uint32_t id = 0;
        std::vector<std::uint8_t> payload;
    };
    std::vector<Emitted> out;
    const Connection::Sink sink = [&](std::span<const std::uint8_t> hdr, std::span<const std::uint8_t> pay,
                                      const Connection::Owner&) {
        if (hdr.size() != FrameHeaderSize) return false;
        const std::uint32_t id = ((std::uint32_t{hdr[5]} & 0x7Fu) << 24) | (std::uint32_t{hdr[6]} << 16) |
                                 (std::uint32_t{hdr[7]} << 8) | hdr[8];
        out.push_back({hdr[3], hdr[4], id, {pay.begin(), pay.end()}});
        return true;
    };
    auto last_error_code = [&]() -> std::uint32_t {
        if (out.empty()) return 0xFFFFFFFFu;
        const auto& p = out.back().payload;
        if (out.back().type == 3 && p.size() == 4) {
            return (std::uint32_t{p[0]} << 24) | (std::uint32_t{p[1]} << 16) | (std::uint32_t{p[2]} << 8) | p[3];
        }
        if (out.back().type == 7 && p.size() >= 8) {
            return (std::uint32_t{p[4]} << 24) | (std::uint32_t{p[5]} << 16) | (std::uint32_t{p[6]} << 8) | p[7];
        }
        return 0xFFFFFFFFu;
    };
    auto read_setting = [](std::span<const std::uint8_t> payload, std::uint16_t key) -> std::optional<std::uint32_t> {
        for (std::size_t off = 0; off + 6 <= payload.size(); off += 6) {
            const std::uint16_t k = static_cast<std::uint16_t>((std::uint16_t{payload[off]} << 8) | payload[off + 1]);
            if (k == key) {
                return (std::uint32_t{payload[off + 2]} << 24) | (std::uint32_t{payload[off + 3]} << 16) |
                       (std::uint32_t{payload[off + 4]} << 8) | payload[off + 5];
            }
        }
        return std::nullopt;
    };

    const auto get_hdr = from_hex("82868441096c6f63616c686f7374").value();
    const auto post_hdr = from_hex("838684410f7777772e6578616d706c652e636f6d").value();
    const Connection::Dispatch async_disp = [](std::uint32_t, http::Request&) -> std::optional<http::Response> {
        return std::nullopt;
    };

    // 1. Opportunistic PING-based BDP receive-window auto-tuning + EWMA RTT + kill-switch + flood guard
    {
        Connection conn(ConnectionConfig{64, true, http::ServerPressureLevel::Normal, {}});
        out.clear();
        check(conn.begin(sink) && conn.accept({{}, 0, 4, 0}, sink, async_disp, 1'000'000'000LL) &&
              conn.accept({{}, 0, 4, 1}, sink, async_disp, 1'000'000'000LL),
              "Initialize adaptive BDP connection");
        check(conn.target_stream_recv_window() == Connection::LocalStreamRecvWindow &&
              conn.target_conn_recv_window() == Connection::LocalConnRecvWindow,
              "Initial BDP windows start at conservative 256 KiB / 1 MiB baseline");

        // Open POST stream and push 128 KiB to trigger first half-window refill + BDP PING probe
        check(conn.accept({post_hdr, 1, 1, 4}, sink, async_disp, 1'000'000'000LL), "Open upload stream");
        out.clear();
        std::vector<std::uint8_t> chunk(16'384, 0x5Au);
        const std::int64_t t0 = 1'000'000'000LL;
        for (int i = 0; i < 8; ++i) {
            check(conn.accept({chunk, 1, 0, 0}, sink, async_disp, t0), "Feed initial 128 KiB DATA");
        }
        std::optional<std::array<std::uint8_t, 8>> probe_payload;
        for (const auto& f : out) {
            if (f.type == 6 && f.flags == 0 && f.id == 0 && f.payload.size() == 8 &&
                f.payload[0] == 'F' && f.payload[1] == 'S' && f.payload[2] == 'U' && f.payload[3] == 'S') {
                std::array<std::uint8_t, 8> p{};
                std::memcpy(p.data(), f.payload.data(), 8);
                probe_payload = p;
            }
        }
        check(probe_payload.has_value(), "Half-window refill launches opportunistic FSUS BDP PING probe");

        // Feed another 256 KiB during RTT (utilizing full initial stream window), then echo PING ACK at t0 + 20ms
        for (int i = 0; i < 16; ++i) {
            check(conn.accept({chunk, 1, 0, 0}, sink, async_disp, t0 + 10'000'000LL), "Feed sustained upload during probe RTT");
        }
        out.clear();
        const std::int64_t t1 = t0 + 20'000'000LL;
        check(conn.accept({*probe_payload, 0, 6, 1}, sink, async_disp, t1), "Accept matching BDP PING ACK");
        check(conn.srtt_ns() == 20'000'000LL &&
              conn.target_stream_recv_window() == 512 * 1024 &&
              conn.target_conn_recv_window() == 1024 * 1024 &&
              conn.take_bdp_window_grows() == 1,
              "First BDP RTT sample doubles stream window to 512 KiB cleanly");
        bool saw_win_setting = false;
        for (const auto& f : out) {
            if (f.type == 4 && f.flags == 0 && read_setting(f.payload, 4) == 512 * 1024) saw_win_setting = true;
        }
        check(saw_win_setting, "BDP growth emits SETTINGS(INITIAL_WINDOW_SIZE=512 KiB)");
        check(conn.accept({{}, 0, 4, 1}, sink, async_disp, t1), "Peer ACKs grown SETTINGS");

        // Second probe cycle after 300ms cooldown -> stream 512 KiB -> 1 MiB, conn 1 MiB -> 2 MiB
        out.clear();
        const std::int64_t t2 = t1 + 300'000'000LL;
        for (int i = 0; i < 16; ++i) {
            check(conn.accept({chunk, 1, 0, 0}, sink, async_disp, t2), "Cross half of 512 KiB window");
        }
        std::optional<std::array<std::uint8_t, 8>> probe2;
        for (const auto& f : out) {
            if (f.type == 6 && f.flags == 0 && f.id == 0 && f.payload.size() == 8 &&
                f.payload[0] == 'F' && f.payload[1] == 'S' && f.payload[2] == 'U' && f.payload[3] == 'S') {
                std::array<std::uint8_t, 8> p{};
                std::memcpy(p.data(), f.payload.data(), 8);
                probe2 = p;
            }
        }
        check(probe2.has_value() && *probe2 != *probe_payload, "Second BDP PING probe increments sequence");
        for (int i = 0; i < 32; ++i) {
            check(conn.accept({chunk, 1, 0, 0}, sink, async_disp, t2 + 5'000'000LL), "Feed 512 KiB during second RTT");
        }
        out.clear();
        const std::int64_t t3 = t2 + 12'000'000LL; // 12ms RTT
        check(conn.accept({*probe2, 0, 6, 1}, sink, async_disp, t3), "Accept second BDP PING ACK");
        // EWMA: (20ms * 7 + 12ms) / 8 = 19ms
        check(conn.srtt_ns() == 19'000'000LL &&
              conn.target_stream_recv_window() == 1024 * 1024 &&
              conn.target_conn_recv_window() == 2 * 1024 * 1024 &&
              conn.take_bdp_window_grows() == 1,
              "Second BDP RTT sample smooths EWMA RTT and scales stream/conn windows to 1 MiB / 2 MiB");
        bool saw_1m_setting = false, saw_conn_wu = false;
        for (const auto& f : out) {
            if (f.type == 4 && f.flags == 0 && read_setting(f.payload, 4) == 1024 * 1024) saw_1m_setting = true;
            if (f.type == 8 && f.id == 0 && f.payload.size() == 4) {
                const std::uint32_t inc = (std::uint32_t{f.payload[0]} << 24) | (std::uint32_t{f.payload[1]} << 16) |
                                          (std::uint32_t{f.payload[2]} << 8) | f.payload[3];
                if (inc == 1024 * 1024) saw_conn_wu = true;
            }
        }
        check(saw_1m_setting && saw_conn_wu, "Second BDP growth emits both SETTINGS(1 MiB) and conn WINDOW_UPDATE(+1 MiB)");

        // High-pressure clamp resets BDP targets back to 256 KiB / 1 MiB and lowers MAX_CONCURRENT_STREAMS -> 16
        out.clear();
        bool emitted = false;
        check(conn.apply_pressure(http::ServerPressureLevel::High, sink, t3 + 1'000'000LL, &emitted) && emitted,
              "High pressure emits dynamic SETTINGS clamping streams and receive windows");
        check(conn.target_stream_recv_window() == Connection::LocalStreamRecvWindow &&
              conn.target_conn_recv_window() == Connection::LocalConnRecvWindow &&
              conn.advertised_max_streams() == 16 &&
              conn.effective_max_streams() == 64,
              "High pressure clamps targets to 256 KiB / 1 MiB while ACK-fencing effective_max_streams at 64");

        // Unsolicited PING ACK flood still triggers GOAWAY(ENHANCE_YOUR_CALM)
        Connection flood_conn(ConnectionConfig{64, true, http::ServerPressureLevel::Normal, {}});
        out.clear();
        check(flood_conn.begin(sink) && flood_conn.accept({{}, 0, 4, 0}, sink, async_disp, t0), "Begin unsolicited PING ACK test");
        constexpr std::array<std::uint8_t, 8> spoof{'X', 'Y', 'Z', 'W', 0, 0, 0, 1};
        bool blocked = false;
        for (int i = 0; i < 200; ++i) {
            if (!flood_conn.accept({spoof, 0, 6, 1}, sink, async_disp, t0 + i)) {
                blocked = true;
                break;
            }
        }
        check(blocked && out.back().type == 7 && last_error_code() == 11,
              "Unsolicited PING ACK flood still terminates with GOAWAY(ENHANCE_YOUR_CALM)");

        // adaptive_bdp=false kill-switch emits zero FSUS PING probes
        Connection disabled_bdp(ConnectionConfig{64, false, http::ServerPressureLevel::Normal, {}});
        out.clear();
        check(disabled_bdp.begin(sink) && disabled_bdp.accept({{}, 0, 4, 0}, sink, async_disp, t0) &&
              disabled_bdp.accept({post_hdr, 1, 1, 4}, sink, async_disp, t0), "Begin adaptive_bdp=false fixture");
        out.clear();
        for (int i = 0; i < 16; ++i) check(disabled_bdp.accept({chunk, 1, 0, 0}, sink, async_disp, t0), "Feed 256 KiB with BDP off");
        const bool any_ping = std::ranges::any_of(out, [](const Emitted& f) { return f.type == 6 && f.flags == 0; });
        check(!any_ping && disabled_bdp.target_stream_recv_window() == Connection::LocalStreamRecvWindow,
              "adaptive_bdp=false disables BDP PING probes and window growth");
    }

    // 2. Dynamic SETTINGS_MAX_CONCURRENT_STREAMS + RFC 9113 SETTINGS-ACK FIFO Fencing + Recovery Cooldown
    {
        Connection conn(ConnectionConfig{64, true, http::ServerPressureLevel::Normal, {}});
        out.clear();
        const std::int64_t t0 = 5'000'000'000LL;
        check(conn.begin(sink) && conn.accept({{}, 0, 4, 0}, sink, async_disp, t0) &&
              conn.accept({{}, 0, 4, 1}, sink, async_disp, t0),
              "Initialize dynamic pressure SETTINGS connection");
        check(conn.advertised_max_streams() == 64 && conn.effective_max_streams() == 64, "Starts at 64 streams");

        // Escalate immediately to High -> advertises 16, but effective remains 64 until peer ACKs SETTINGS!
        out.clear();
        bool emitted = false;
        check(conn.apply_pressure(http::ServerPressureLevel::High, sink, t0, &emitted) && emitted &&
              out.size() == 1 && out[0].type == 4 && read_setting(out[0].payload, 3) == 16 &&
              conn.advertised_max_streams() == 16 && conn.effective_max_streams() == 64,
              "Escalating to High advertises MAX_CONCURRENT_STREAMS=16 while fencing effective limit at 64");

        // Peer opens 20 concurrent streams BEFORE sending SETTINGS ACK -> all 20 MUST be admitted!
        out.clear();
        for (std::uint32_t i = 0; i < 20; ++i) {
            check(conn.accept({get_hdr, 1 + i * 2, 1, 5}, sink, async_disp, t0 + 1'000'000LL),
                  "Admit in-flight stream opened prior to SETTINGS ACK");
        }
        check(conn.active_stream_count() == 20 && out.empty(),
              "Zero false REFUSED_STREAM before peer acknowledges tightened SETTINGS");

        // Peer sends SETTINGS ACK -> effective limit tightens to 16 immediately; stream 41 is REFUSED_STREAM!
        check(conn.accept({{}, 0, 4, 1}, sink, async_disp, t0 + 2'000'000LL) &&
              conn.effective_max_streams() == 16,
              "SETTINGS ACK enforces tightened effective_max_streams=16");
        check(conn.accept({get_hdr, 41, 1, 5}, sink, async_disp, t0 + 3'000'000LL) &&
              !out.empty() && out.back().type == 3 && out.back().id == 41 && last_error_code() == 7,
              "Stream exceeding ACKed dynamic limit is rejected with REFUSED_STREAM");

        // Recovery cooldown: returning to Normal after only 500ms must NOT chatter SETTINGS yet
        out.clear();
        emitted = false;
        check(conn.apply_pressure(http::ServerPressureLevel::Normal, sink, t0 + 500'000'000LL, &emitted) &&
              !emitted && out.empty() && conn.advertised_max_streams() == 16,
              "Cooldown prevents premature SETTINGS recovery oscillation");

        // After 2.5s cooldown: returning to Normal restores MAX_CONCURRENT_STREAMS=64 and admits stream 43 immediately
        check(conn.apply_pressure(http::ServerPressureLevel::Normal, sink, t0 + 2'500'000'000LL, &emitted) &&
              emitted && out.size() == 1 && out[0].type == 4 && read_setting(out[0].payload, 3) == 64 &&
              conn.advertised_max_streams() == 64 && conn.effective_max_streams() == 64,
              "Post-cooldown recovery restores MAX_CONCURRENT_STREAMS=64 immediately");
        out.clear();
        check(conn.accept({get_hdr, 43, 1, 5}, sink, async_disp, t0 + 2'600'000'000LL) &&
              conn.active_stream_count() == 21 && out.empty(),
              "Stream 43 admitted immediately after capacity recovery");
    }

    // 3. Adaptive Outbound DATA Frame Sizing (64 KiB solo when peer allows, 16/8/4 KiB under multiplexing)
    {
        Connection conn;
        out.clear();
        const Connection::Dispatch large_disp = [](std::uint32_t, http::Request&) {
            return http::Response::text(std::string(131'072, 'M'));
        };
        check(conn.begin(sink), "Begin adaptive frame-sizing connection");
        // Peer SETTINGS: INITIAL_WINDOW_SIZE=4 MiB (id=4), MAX_FRAME_SIZE=65536 (id=5)
        std::array<std::uint8_t, 12> peer_settings{
            0, 4, 0, 0x40, 0, 0,
            0, 5, 0, 0x01, 0, 0,
        };
        std::array<std::uint8_t, 4> conn_wu{0, 0x40, 0, 0}; // +4 MiB connection send window
        check(conn.accept({peer_settings, 0, 4, 0}, sink, large_disp) &&
              conn.accept({conn_wu, 0, 8, 0}, sink, large_disp),
              "Apply peer 64 KiB MAX_FRAME_SIZE and 4 MiB flow-control windows");

        // 1 active ready stream -> coalesces to 64 KiB DATA frames!
        out.clear();
        check(conn.accept({get_hdr, 1, 1, 5}, sink, large_disp), "Open single large download stream");
        check(conn.recommended_data_frame_cap() == 65'536, "Single active stream selects 64 KiB frame cap");
        out.clear();
        check(conn.pump(sink, 0, 1) == 65'536 && out.size() == 1 && out[0].type == 0 && out[0].payload.size() == 65'536,
              "Single active stream emits full 64 KiB DATA frame (4x fewer frames)");
        // Drain rest of stream 1
        check(conn.pump(sink, 0, 1) == 65'536 && !conn.active(), "Second 64 KiB frame completes 128 KiB response");

        // 10 concurrent ready streams -> drops to 8 KiB for low-latency interleaving
        for (std::uint32_t i = 0; i < 10; ++i) {
            check(conn.accept({get_hdr, 3 + i * 2, 1, 5}, sink, large_disp), "Open multiplexed stream (10-way)");
        }
        check(conn.recommended_data_frame_cap() == 8192, "10 concurrent ready streams select 8 KiB frame cap");
        out.clear();
        check(conn.pump(sink, 0, 1) == 8192 && out.size() == 1 && out[0].payload.size() == 8192,
              "10-way multiplexed pump emits 8 KiB fair-share DATA frame");

        // 28 concurrent ready streams -> drops to 4 KiB to eliminate HOL jitter
        for (std::uint32_t i = 10; i < 28; ++i) {
            check(conn.accept({get_hdr, 3 + i * 2, 1, 5}, sink, large_disp), "Open multiplexed stream (28-way)");
        }
        check(conn.recommended_data_frame_cap() == 4096, "28 concurrent ready streams select 4 KiB frame cap");
        out.clear();
        check(conn.pump(sink, 0, 1) == 4096 && out.size() == 1 && out[0].payload.size() == 4096,
              "28-way multiplexed pump emits 4 KiB fair-share DATA frame");

        // Peer with default 16 KiB MAX_FRAME_SIZE strictly caps solo stream at 16 KiB
        Connection default_peer;
        out.clear();
        check(default_peer.begin(sink) && default_peer.accept({{}, 0, 4, 0}, sink, large_disp) &&
              default_peer.accept({get_hdr, 1, 1, 5}, sink, large_disp),
              "Default peer 16 KiB fixture");
        check(default_peer.recommended_data_frame_cap() == DefaultMaxFramePayload,
              "Solo stream respects peer default 16 KiB MAX_FRAME_SIZE");
    }

    std::cout << "  [PASS] HTTP/2 Adaptive Transport (PING BDP Window Auto-Tuning, Pressure SETTINGS + ACK Fencing + Cooldown, 64/16/8/4 KiB Frame Sizing)\n";
}

void test_http2_late_completion() {
    using namespace http2;
    Connection connection;
    std::size_t frames = 0;
    const Connection::Sink sink = [&](auto, auto, const Connection::Owner&) {
        ++frames;
        return true;
    };
    std::vector<http::Request> jobs;
    const Connection::Dispatch deferred = [&](std::uint32_t, http::Request& request) -> std::optional<http::Response> {
        jobs.push_back(std::move(request));
        return std::nullopt;
    };
    check(connection.begin(sink) && connection.accept({{},0,4,0}, sink, deferred),
          "Start HTTP/2 asynchronous dispatch fixture");
    const auto headers = from_hex("828684410f7777772e6578616d706c652e636f6d").value();
    constexpr std::array<std::uint8_t, 4> cancellation{0,0,0,8};
    check(connection.accept({headers,1,1,5},sink,deferred) &&
          connection.accept({headers,3,1,5},sink,deferred) && jobs.size() == 2 &&
          connection.pump(sink) == 0, "HTTP/2 dispatch can await multiple results without sending DATA");
    check(connection.accept({cancellation,1,3,0},sink,deferred), "Client cancels one pending stream");
    const auto before = frames;
    check(connection.complete(1,http::Response::text("stale"),sink) && frames == before &&
          connection.complete(3,http::Response::text("fresh"),sink) && frames == before + 1 &&
          connection.pump(sink) == 5 && frames == before + 2,
          "Late HTTP/2 completion cannot emit data on a cancelled stream");
    http::Response stale_file;
    stale_file.sendfile_fd = sys::FileFd::create_unlinked_temp();
    const auto stale_fd = stale_file.sendfile_fd.native();
    stale_file.sendfile_fd.write_all(as_bytes("late"));
    stale_file.sendfile_length = 4;
    check(connection.complete(1, std::move(stale_file), sink), "Discard a late file response");
    std::array<std::uint8_t, 4> discarded{};
    check(!stale_file.sendfile_fd.valid() && sys::pread_fd(stale_fd, discarded, 0) < 0,
          "A cancelled stream releases its discarded response descriptor");
}

void test_http2_short_write_queue() {
    using namespace http2;
    OutputQueue queue;
    std::array<std::uint8_t, FrameHeaderSize> control{};
    check(write_frame_header(control, 1, 6, 1, 0), "Test control header");
    std::array<std::uint8_t, 1> control_body{0x71u};
    check(queue.push(control, control_body, {}), "Queue owned control frame");
    auto data = std::make_shared<http::Response>(http::Response::text("borrowed-payload"));
    std::weak_ptr<const http::Response> lifetime = data;
    std::array<std::uint8_t, FrameHeaderSize> header{};
    check(write_frame_header(header, static_cast<std::uint32_t>(data->owned_body.size()), 0, 1, 1) &&
          queue.push(header, data->owned_body, data), "Queue borrowed DATA frame");
    std::vector<std::uint8_t> expected(control.begin(), control.end());
    expected.push_back(control_body.front());
    expected.insert(expected.end(), header.begin(), header.end());
    expected.insert(expected.end(), data->owned_body.begin(), data->owned_body.end());
    control.fill(0);
    control_body.fill(0);
    header.fill(0);
    data.reset();
    check(!lifetime.expired(), "Queue keeps the response owner until DATA drains");

    std::vector<std::uint8_t> actual;
    std::size_t calls = 0, blocked_count = 0;
    const OutputQueue::Write writer = [&](auto spans, bool& blocked) -> std::ptrdiff_t {
        if ((++calls % 3) == 1) {
            blocked = true;
            return -1;
        }
        std::size_t room = calls % 2 == 0 ? 3 : 8;
        std::size_t used = 0;
        for (const auto& s : spans) {
            const auto n = std::min(room, s.size);
            actual.insert(actual.end(), s.data, s.data + n);
            used += n;
            room -= n;
        }
        return static_cast<std::ptrdiff_t>(used);
    };
    for (std::size_t i = 0; i < 40 && !queue.empty(); ++i) {
        const auto state = queue.flush(writer);
        check(state != WriteResult::Failed, "Short write is recoverable");
        if (state == WriteResult::Blocked) ++blocked_count;
    }
    check(queue.empty() && actual == expected && blocked_count != 0 && lifetime.expired(),
          "Queue preserves exact bytes and releases borrowed DATA after short writes and EAGAIN");
}

void test_http2_inline_control_frames() {
    using namespace http2;
    OutputQueue queue;
    std::array<std::uint8_t, FrameHeaderSize> header{};
    std::array<std::uint8_t, 8> payload{};
    std::vector<std::uint8_t> expected;
    for (unsigned i = 0; i < 16; ++i) {
        const auto length = i % 2 == 0 ? 8u : 4u;
        payload.fill(static_cast<std::uint8_t>(i + 1));
        const auto bytes = std::span(payload).first(length);
        check(write_frame_header(header, length, i % 2 == 0 ? 6 : 8, 0, 0) &&
              queue.push(header, bytes, {}), "Queue small HTTP/2 control frame");
        expected.insert(expected.end(), header.begin(), header.end());
        expected.insert(expected.end(), bytes.begin(), bytes.end());
    }
    payload.fill(0);
    const OutputQueue::Write writer = [&](auto spans, bool&) -> std::ptrdiff_t {
        check(spans.size() == 16, "Sixteen small control frames fit in one gather call");
        std::vector<std::uint8_t> actual;
        for (const auto& s : spans) actual.insert(actual.end(), s.data, s.data + s.size);
        check(actual == expected, "Inline control bytes stay ordered and independent of source buffers");
        return static_cast<std::ptrdiff_t>(actual.size());
    };
    check(queue.flush(writer) == WriteResult::Progress && queue.empty(), "Drain all small control frames");
}

void test_http2_output_gather_batch() {
    using namespace http2;
    OutputQueue queue;
    auto owner = std::make_shared<http::Response>(http::Response::text(std::string(32, 'x')));
    std::weak_ptr<const http::Response> lifetime = owner;
    std::vector<std::uint8_t> expected;
    for (std::uint32_t i = 0; i < 32; ++i) {
        std::array<std::uint8_t, FrameHeaderSize> header{};
        check(write_frame_header(header, 1, 0, i == 31 ? 1 : 0, 1), "Test batched DATA header");
        auto value = std::span(owner->owned_body).subspan(i, 1);
        check(queue.push(header, value, owner), "Queue DATA for one gather batch");
        expected.insert(expected.end(), header.begin(), header.end());
        expected.push_back(value.front());
    }
    check(owner.use_count() == 2, "32 queued DATA frames share one owner reference");
    owner.reset();
    std::size_t calls = 0;
    std::vector<std::uint8_t> actual;
    const OutputQueue::Write writer = [&](auto spans, bool&) -> std::ptrdiff_t {
        ++calls;
        check(spans.size() == 16, "A batch uses all 16 OS-supported span slots");
        std::size_t bytes = 0;
        for (const auto& s : spans) {
            actual.insert(actual.end(), s.data, s.data + s.size);
            bytes += s.size;
        }
        return static_cast<std::ptrdiff_t>(bytes);
    };
    for (int round = 0; round < 4; ++round) {
        check(queue.flush(writer) == WriteResult::Progress, "Multi-frame gather write succeeds");
        check(lifetime.expired() == (round == 3), "Shared DATA owner stays alive until the last frame");
    }
    check(queue.empty() && calls == 4 && actual == expected, "32 frames use four gather writes in order");
}

void test_http2_tls_gather_budget() {
    using namespace http2;
    OutputQueue queue;
    auto owner = std::make_shared<http::Response>(http::Response::text(std::string(257, 'a')));
    std::weak_ptr<const http::Response> life = owner;
    std::array<std::uint8_t, FrameHeaderSize> header{};
    std::vector<std::uint8_t> expected, actual;
    for (unsigned i = 0; i < 90; ++i) {
        const auto bytes = std::span(owner->owned_body).first(i + 1);
        check(write_frame_header(header, i + 1, 0, i == 89 ? 1 : 0, 1) &&
              queue.push(header, bytes, owner), "Stage borrowed DATA for TLS");
        expected.insert(expected.end(), header.begin(), header.end());
        expected.insert(expected.end(), bytes.begin(), bytes.end());
    }
    owner.reset();
    unsigned calls = 0;
    std::size_t limit = 0;
    bool full_batch = false;
    auto seal = [&](std::span<const OutputQueue::Plaintext> parts) {
        ++calls;
        check(!parts.empty() && parts.size() <= OutputQueue::TlsSpanCap, "Respect TLS gather capacity");
        full_batch |= parts.size() == OutputQueue::TlsSpanCap;
        const auto begin = actual.size();
        for (auto part : parts) actual.insert(actual.end(), part.begin(), part.end());
        check(begin < actual.size() && actual.size() - begin <= limit, "Respect TLS plaintext budget");
        return true;
    };
    check(queue.flush_tls(0, seal) == WriteResult::Blocked && calls == 0, "Zero budget never seals a record");
    check(queue.flush_tls(1, [](auto) { return false; }) == WriteResult::Failed && !life.expired(),
          "A rejected seal leaves the DATA owner with the queue");
    constexpr std::array<std::size_t, 6> limits{1, 8, 6, 65536, 333, 2};
    while (!queue.empty() && calls < 24) {
        limit = limits[calls % limits.size()];
        check(queue.flush_tls(limit, seal) == WriteResult::Progress, "Drain across headers and partial payloads");
        check(life.expired() == queue.empty(), "Pin borrowed data until the final seal");
    }
    check(queue.empty() && actual == expected && full_batch, "TLS byte and span limits preserve the wire image");

    owner = std::make_shared<http::Response>(http::Response::text("cancel"));
    life = owner;
    check(write_frame_header(header, 6, 0, 1, 3) && queue.push(header, owner->owned_body, owner),
          "Stage a response before cancelling its connection");
    owner.reset();
    limit = 11;
    check(queue.flush_tls(limit, seal) == WriteResult::Progress && !life.expired(), "A partial frame remains charged");
    queue.reset_for_reuse();
    check(life.expired() && queue.empty() && queue.flush_tls(limit, seal) == WriteResult::Empty,
          "Reusing the connection drops pending references");
}

void test_http2_interleaved_output_owners() {
    using namespace http2;
    OutputQueue queue;
    std::vector<Connection::Owner> owners;
    std::vector<std::weak_ptr<const http::Response>> lifetimes;
    std::array<std::uint8_t, FrameHeaderSize> header{};
    for (std::uint32_t i = 0; i < 40; ++i) {
        owners.push_back(std::make_shared<http::Response>(http::Response::text("x")));
        lifetimes.emplace_back(owners.back());
        check(write_frame_header(header, 1, 0, 0, 2 * i + 1) &&
              queue.push(header, owners.back()->owned_body, owners.back()), "Queue owner through map growth");
    }
    for (std::uint32_t i = 0; i < 40; ++i) {
        check(write_frame_header(header, 1, 0, 1, 2 * i + 1) &&
              queue.push(header, owners[i]->owned_body, owners[i]) &&
              owners[i].use_count() == 2, "Interleaved frames charge each owner once");
    }
    owners.clear();
    const OutputQueue::Write writer = [](auto spans, bool&) -> std::ptrdiff_t {
        std::ptrdiff_t bytes = 0;
        for (const auto& span : spans) bytes += static_cast<std::ptrdiff_t>(span.size);
        return bytes;
    };
    for (unsigned i = 0; i < 10; ++i) {
        check(queue.flush(writer) == WriteResult::Progress, "Drain interleaved borrowed DATA");
        for (unsigned j = 0; j < 40; ++j) {
            check(lifetimes[j].expired() == ((i + 1) * 8 > 40 + j),
                  "Each response owner lives until its final interleaved frame");
        }
    }
    check(queue.empty(), "All interleaved DATA drained");
}

void test_http2_output_ring_wraparound() {
    using namespace http2;
    OutputQueue queue;
    std::vector<std::uint8_t> expected;
    std::vector<std::uint8_t> actual;
    std::array<std::uint8_t, FrameHeaderSize> header{};
    auto push_ctrl = [&](std::uint32_t seq) -> bool {
        std::array<std::uint8_t, 4> payload{
            static_cast<std::uint8_t>(seq >> 24),
            static_cast<std::uint8_t>(seq >> 16),
            static_cast<std::uint8_t>(seq >> 8),
            static_cast<std::uint8_t>(seq),
        };
        if (!write_frame_header(header, payload.size(), 8, 0, seq | 1u)) return false;
        if (!queue.push(header, payload, {})) return false;
        expected.insert(expected.end(), header.begin(), header.end());
        expected.insert(expected.end(), payload.begin(), payload.end());
        return true;
    };
    const OutputQueue::Write collect = [&](auto spans, bool&) -> std::ptrdiff_t {
        std::ptrdiff_t total = 0;
        for (const auto& s : spans) {
            const auto* p = static_cast<const std::uint8_t*>(s.data);
            actual.insert(actual.end(), p, p + s.size);
            total += static_cast<std::ptrdiff_t>(s.size);
        }
        return total;
    };
    // Partially drain the inline ring before forcing two growth steps.
    for (std::uint32_t i = 0; i < 12; ++i) check(push_ctrl(i), "Push initial 12 frames into inline ring");
    const OutputQueue::Write take_ten = [&](auto spans, bool&) -> std::ptrdiff_t {
        std::ptrdiff_t budget = 10 * static_cast<std::ptrdiff_t>(FrameHeaderSize + 4);
        std::ptrdiff_t written = 0;
        for (const auto& s : spans) {
            std::ptrdiff_t take = std::min<std::ptrdiff_t>(budget - written, static_cast<std::ptrdiff_t>(s.size));
            if (take <= 0) break;
            const auto* p = static_cast<const std::uint8_t*>(s.data);
            actual.insert(actual.end(), p, p + take);
            written += take;
        }
        return written;
    };
    check(queue.flush(take_ten) == WriteResult::Progress, "Partial flush advances ring head");
    // Now 2 frames remain at indices 10..11; push 126 more to reach FrameCap=128 (exercises wrap + ring growth!)
    for (std::uint32_t i = 12; i < 138; ++i) check(push_ctrl(i), "Push 126 frames triggering wrap and ring growth to 128");
    check(!push_ctrl(999), "OutputQueue enforces FrameCap=128 without overflow");
    while (!queue.empty()) {
        check(queue.flush(collect) == WriteResult::Progress, "Flush grown ring in exact FIFO order");
    }
    check(actual == expected, "Flat ring buffer preserves exact wire order across wrap and growth");
}

void test_http2_phase12_slab_shared_pin_and_fast_headers() {
    using namespace http2;

    // 1. OutputQueue circular header copy slab wraparound and overflow fallback
    {
        OutputQueue queue;
        std::vector<std::uint8_t> expected;
        std::vector<std::uint8_t> actual;
        const OutputQueue::Write collect = [&](auto spans, bool&) -> std::ptrdiff_t {
            std::ptrdiff_t total = 0;
            for (const auto& s : spans) {
                actual.insert(actual.end(), s.data, s.data + s.size);
                total += static_cast<std::ptrdiff_t>(s.size);
            }
            return total;
        };
        auto push_hdr = [&](std::uint32_t sid, std::size_t plen, std::uint8_t fill) {
            std::array<std::uint8_t, FrameHeaderSize> hdr{};
            std::vector<std::uint8_t> pay(plen, fill);
            check(write_frame_header(hdr, static_cast<std::uint32_t>(plen), 1, 4, sid) &&
                  queue.push(hdr, pay, {}), "Push copied HEADERS frame into circular slab");
            expected.insert(expected.end(), hdr.begin(), hdr.end());
            expected.insert(expected.end(), pay.begin(), pay.end());
        };
        // Leave 16,321 B free at the tail of the 128 KiB slab. Free two whole
        // entries and one byte. The next entry wraps, charging the tail padding.
        constexpr std::size_t payload = 16384;
        for (std::uint32_t i = 0; i < 7; ++i) push_hdr(2 * i + 1, payload, static_cast<std::uint8_t>(i + 1));
        const auto cut = 2 * (payload + FrameHeaderSize) + 1;
        const auto seal = [&](std::span<const OutputQueue::Plaintext> parts) {
            check(parts.size() == 1 && parts.front().size() == cut, "Bound the contiguous TLS slab prefix");
            actual.insert(actual.end(), parts.front().begin(), parts.front().end());
            return true;
        };
        check(queue.flush_tls(cut, seal) == WriteResult::Progress, "Partially seal the first slab batch");
        push_hdr(15, payload, 0x71);
        push_hdr(17, payload, 0x72);
        push_hdr(19, payload, 0x73); // No slab space
        push_hdr(21, payload + 1, 0x74); // Larger than the slab entry cap
        while (!queue.empty()) check(queue.flush(collect) == WriteResult::Progress, "Drain slab + fallback frames");
        check(actual == expected, "Circular copy slab preserves exact bytes across wraparound and heap fallback");
    }

    // 2. Direct Frame::pin zero-map shared-body owner lifetime
    {
        OutputQueue queue;
        static constexpr std::array<std::uint8_t, 64> kSharedBytes{};
        auto guard = std::make_shared<int>(42);
        auto owner = std::make_shared<http::Response>(http::Response::aeds_shared(guard, kSharedBytes, 200));
        std::weak_ptr<const http::Response> w_owner = owner;
        std::array<std::uint8_t, FrameHeaderSize> hdr{};
        check(write_frame_header(hdr, 32, 0, 0, 1) && queue.push(hdr, std::span(kSharedBytes).first(32), owner), "Push shared frame 1");
        check(write_frame_header(hdr, 32, 0, 1, 1) && queue.push(hdr, std::span(kSharedBytes).last(32), owner), "Push shared frame 2");
        owner.reset();
        check(!w_owner.expired(), "Shared Response owner stays alive via Frame::pin while queued");
        const OutputQueue::Write sink = [](auto spans, bool&) -> std::ptrdiff_t {
            std::ptrdiff_t n = 0;
            for (const auto& s : spans) n += static_cast<std::ptrdiff_t>(s.size);
            return n;
        };
        check(queue.flush(sink) == WriteResult::Progress && queue.empty() && w_owner.expired(),
              "Shared Response owner releases cleanly once Frame::pin drains");
    }

    // 3. Response inline zero-alloc fast headers (set, overwrite, overflow >38B, >4 slots, remove)
    {
        http::Response r;
        r.set_header("X-Fsus-Search-Index-Generation", "42");
        r.set_header("Content-Encoding", "gzip");
        r.set_header("Vary", "Accept-Encoding");
        r.set_header("Cache-Control", "public, max-age=31536000, immutable");
        check(r.headers.empty() && r.fast_headers().size() == 4 && r.has_fast_content_encoding(),
              "4 hot public headers fit inline with zero std::vector allocation");
        check(r.header("x-fsus-search-index-generation") == "42" &&
              r.header("content-encoding") == "gzip" &&
              r.header("cache-control") == "public, max-age=31536000, immutable",
              "Case-insensitive Response::header lookup matches inline fast slots");
        // Overwrite in place
        r.set_header("cache-control", "no-store");
        check(r.headers.empty() && r.header("Cache-Control") == "no-store", "Inline overwrite updates in place");
        // Dedicated 104B inline ETag holds 66B SHA-256 and 98B SHA-384 quoted ETags with zero vector allocation;
        // >104B ETag evicts inline buffer and spills cleanly to vector.
        const std::string sha384_etag = "\"" + std::string(96, 'a') + "\"";
        r.set_header("ETag", sha384_etag);
        check(r.header("ETag") == sha384_etag && r.fast_etag() == sha384_etag && r.headers.empty() && r.fast_headers().size() == 4,
              "98B SHA-384 ETag stays inline with zero vector allocation and preserves all 4 FastHeaderSlots");
        const std::string oversized_etag(120, 'e');
        r.set_header("ETag", oversized_etag);
        check(r.header("ETag") == oversized_etag && r.fast_etag().empty() && r.headers.size() == 1,
              "Oversized >104B ETag evicts inline buffer and spills cleanly to vector");
        r.set_header("Cache-Control", std::string(45, 'c'));
        check(r.header("Cache-Control") == std::string(45, 'c') && r.fast_headers().size() == 3,
              "Overwriting inline slot with >38B value evicts inline slot cleanly");
        r.remove_header("Content-Encoding");
        check(!r.has_fast_content_encoding() && !r.header("Content-Encoding").has_value(),
              "remove_header clears inline Content-Encoding slot and mask bit");
    }

    // 4. HPACK fast known-header encoders parity & recycled Decoder vector across alternating header counts
    {
        std::vector<std::uint8_t> generic_wire, fast_wire;
        hpack::ResponseEncoder ge(generic_wire), fe(fast_wire);
        check(ge.begin(200) &&
              ge.append("content-type", "application/octet-stream") &&
              ge.append("content-length", "1024") &&
              ge.append("cache-control", "public, max-age=60") &&
              ge.append("x-fsus-trace-id", "0123456789abcdef0123456789abcdef") &&
              ge.append_static_security_headers() &&
              ge.append("strict-transport-security", "max-age=31536000; includeSubDomains"),
              "Generic HPACK encode succeeds");
        check(fe.begin(200) &&
              fe.append_static_name(31, "application/octet-stream") &&
              fe.append_static_name(28, "1024") &&
              fe.append_static_name(24, "public, max-age=60") &&
              fe.append_trace_id("0123456789abcdef0123456789abcdef") &&
              fe.append_static_security_headers() &&
              fe.append_static_hsts(),
              "Fast HPACK encode succeeds");
        check(generic_wire == fast_wire && ge.header_list_bytes() == fe.header_list_bytes(),
              "HPACK fast static/known/HSTS encoders are bit-exact with generic append()");

        hpack::Decoder dec;
        std::vector<hpack::Header> decoded;
        check(dec.decode(fast_wire, decoded) == hpack::DecodeStatus::Ok && decoded.size() == 11,
              "HPACK decode produces 11 headers");
        // Decode a shorter block into the same vector (recycling storage & shrinking cleanly)
        std::vector<std::uint8_t> short_wire;
        hpack::ResponseEncoder se(short_wire);
        check(se.begin(204) && se.append_static_name(28, "0"), "Short HPACK encode");
        check(dec.decode(short_wire, decoded) == hpack::DecodeStatus::Ok && decoded.size() == 2 &&
              decoded[0].name == ":status" && decoded[0].value == "204" &&
              decoded[1].name == "content-length" && decoded[1].value == "0",
              "Recycled HPACK Decoder shrinks cleanly on shorter subsequent block");
        // Decode the longer block again into the same vector
        check(dec.decode(fast_wire, decoded) == hpack::DecodeStatus::Ok && decoded.size() == 11 &&
              decoded.back().name == "strict-transport-security" &&
              decoded.back().value == "max-age=31536000; includeSubDomains",
              "Recycled HPACK Decoder grows cleanly back to 11 headers");
    }

    // 5. Wave 4 hardening: unmaterialized RcuBorrowPin in H2 Connection::respond,
    //    4095/4096/4097B inline_owned_body boundary, and 100-stream recycled Request::headers isolation.
    {
        struct SnapshotPayload {
            std::vector<std::uint8_t> body;
            std::atomic<bool>* alive = nullptr;
            ~SnapshotPayload() {
                if (alive) alive->store(false, std::memory_order_release);
            }
        };
        std::atomic<bool> snap1_alive{true};
        WaitFreeStripedRcu<SnapshotPayload> rcu;
        {
            auto s1 = std::make_shared<SnapshotPayload>();
            s1->body.assign(2048, 0x5Au);
            s1->alive = &snap1_alive;
            rcu.store(std::move(s1));
        }

        ConnectionConfig h2cfg{};
        h2cfg.max_concurrent_streams = 16;
        Connection conn(h2cfg);
        OutputQueue queue;
        const auto sink = [&](auto hdr, auto pay, const Connection::Owner& owner) {
            return queue.push(hdr, pay, owner);
        };
        check(conn.begin(sink), "H2 Wave 4 hardening begin");
        // Client preface must open with a client SETTINGS frame (RFC 9113 §3.4) before HEADERS,
        // plus a connection-level WINDOW_UPDATE (+1 MiB) so 60 x 4 KiB responses fit in flow control.
        check(conn.accept(FrameView{{}, 0, 4, 0}, sink,
                          [](std::uint32_t, http::Request&) -> std::optional<http::Response> { return std::nullopt; }),
              "H2 accept client SETTINGS");
        constexpr std::array<std::uint8_t, 4> kConnWu{0x00, 0x10, 0x00, 0x00}; // +1 MiB
        check(conn.accept(FrameView{kConnWu, 0, 8, 0}, sink,
                          [](std::uint32_t, http::Request&) -> std::optional<http::Response> { return std::nullopt; }),
              "H2 accept connection WINDOW_UPDATE");

        // Send a request on stream 1 and return an UNMATERIALIZED RcuBorrowPin response directly!
        std::vector<std::uint8_t> req_hdr_block = *from_hex("828684410f7777772e6578616d706c652e636f6d");
        std::array<std::uint8_t, FrameHeaderSize> fh{};
        check(write_frame_header(fh, static_cast<std::uint32_t>(req_hdr_block.size()), 1, 0x05, 1), "Write H2 HEADERS");
        FrameView fv{req_hdr_block, 1, 1, 0x05};
        check(conn.accept(fv, sink, [&](std::uint32_t, http::Request&) -> std::optional<http::Response> {
            auto guard = rcu.read_guard();
            const auto span = std::span<const std::uint8_t>(guard->body);
            return http::Response::aeds_shared_pinned(guard.detach_pin(), span, 200);
        }), "H2 accept unmaterialized RcuBorrowPin response");

        // Swap RCU 20 times and reclaim retired slots BEFORE pumping/flushing H2 DATA!
        // Before our fix, snap1 would already be destroyed here (UAF under ASan)!
        for (int g = 0; g < 20; ++g) {
            auto s_next = std::make_shared<SnapshotPayload>();
            s_next->body.assign(64, static_cast<std::uint8_t>(g));
            rcu.store(std::move(s_next));
        }
        rcu.try_reclaim_retired([](std::shared_ptr<const SnapshotPayload>) noexcept {});
        check(snap1_alive.load(std::memory_order_acquire),
              "H2 Connection::respond promoted RcuBorrowPin so snap1 stays alive after RCU swap & reclaim");

        const auto pumped = conn.pump(sink, 1000, 16);
        check(pumped.has_value() && *pumped == 2048, "H2 pumped all 2048 bytes of promoted RcuBorrowPin body");

        std::vector<std::uint8_t> wire_out;
        const OutputQueue::Write collect = [&](auto spans, bool&) -> std::ptrdiff_t {
            std::ptrdiff_t n = 0;
            for (const auto& s : spans) {
                wire_out.insert(wire_out.end(), s.data, s.data + s.size);
                n += static_cast<std::ptrdiff_t>(s.size);
            }
            return n;
        };
        while (!queue.empty()) check(queue.flush(collect) == WriteResult::Progress, "Flush promoted H2 frames");
        check(!snap1_alive.load(std::memory_order_acquire),
              "Promoted snap1 destroyed cleanly once H2 OutputQueue flushes final DATA frame");
        // Verify trailing 2048 bytes on the wire match 0x5A payload bit-for-bit
        check(wire_out.size() >= 2048 &&
              std::all_of(wire_out.end() - 2048, wire_out.end(), [](std::uint8_t b) { return b == 0x5Au; }),
              "H2 wire payload from promoted RcuBorrowPin matches exact bytes");

        // Test inline_owned_body exact 4095/4096/4097B boundaries + 64-stream recycled Request::headers isolation!
        // Build two client request HPACK blocks: rich (with Authorization + Cookie) and minimal (only pseudo-headers).
        std::vector<std::uint8_t> rich_blk = req_hdr_block;
        // Literal without indexing: authorization: secret-tok (static idx 23 = 0x10 0x0f 0x08 ... wait: use literal name!)
        auto append_lit = [](std::vector<std::uint8_t>& out, std::string_view k, std::string_view v) {
            out.push_back(0x00u);
            out.push_back(static_cast<std::uint8_t>(k.size()));
            out.insert(out.end(), k.begin(), k.end());
            out.push_back(static_cast<std::uint8_t>(v.size()));
            out.insert(out.end(), v.begin(), v.end());
        };
        append_lit(rich_blk, "authorization", "Bearer secret-token-value");
        append_lit(rich_blk, "cookie", "session=topsecret");
        append_lit(rich_blk, "x-custom-secret", "must-not-leak");

        const std::array<std::size_t, 3> body_sizes = {4095, 4096, 4097};
        bool reuse_ok = true;
        for (std::uint32_t i = 0; i < 60 && reuse_ok; ++i) {
            const std::uint32_t sid = 3 + i * 2;
            const bool rich = (i % 2 == 0);
            const auto& blk = rich ? rich_blk : req_hdr_block;
            const std::size_t bsz = body_sizes[i % body_sizes.size()];
            const std::uint8_t fill = static_cast<std::uint8_t>(0x30u + (i & 0x3Fu));
            FrameView rfv{blk, sid, 1, 0x05};
            if (!conn.accept(rfv, sink, [&](std::uint32_t, http::Request& req) -> std::optional<http::Response> {
                    if (rich) {
                        if (req.header("Authorization") != "Bearer secret-token-value" ||
                            req.cookie("session") != "topsecret" ||
                            req.header("x-custom-secret") != "must-not-leak") {
                            reuse_ok = false;
                        }
                    } else {
                        if (!req.headers.empty() || req.header("Authorization").has_value() ||
                            req.cookie("session").has_value() || req.header("x-custom-secret").has_value()) {
                            reuse_ok = false;
                        }
                    }
                    return http::Response::bytes_owned(std::vector<std::uint8_t>(bsz, fill), "application/octet-stream", 200);
                })) {
                reuse_ok = false;
                break;
            }
            const auto p = conn.pump(sink, 2000 + static_cast<std::int64_t>(i), 16);
            if (!p || *p != bsz) { reuse_ok = false; break; }
            wire_out.clear();
            while (!queue.empty()) {
                if (queue.flush(collect) != WriteResult::Progress) { reuse_ok = false; break; }
            }
            if (wire_out.size() < bsz ||
                !std::all_of(wire_out.end() - static_cast<std::ptrdiff_t>(bsz), wire_out.end(),
                             [fill](std::uint8_t b) { return b == fill; })) {
                reuse_ok = false;
            }
        }
        check(reuse_ok && !conn.active(),
              "H2 60-stream recycled Request::headers isolation & 4095/4096/4097B inline_owned_body exact delivery");
    }
}

void test_http2_phase35_inline_data_and_slab_coalesce() {
    using namespace http2;
    const auto req_hdr_block = *from_hex("828684410f7777772e6578616d706c652e636f6d");

    // 1. Inline single-frame DATA+END_STREAM with zero-atomic RcuBorrowPin copy_slab_ decoupling
    //    + 8 pipelined streams coalesced into ONE single IoSpan!
    {
        struct SnapBuf {
            std::vector<std::uint8_t> body;
            std::atomic<bool>* alive = nullptr;
            ~SnapBuf() {
                if (alive) alive->store(false, std::memory_order_release);
            }
        };
        std::atomic<bool> snap1_alive{true};
        WaitFreeStripedRcu<SnapBuf> rcu;
        {
            auto s1 = std::make_shared<SnapBuf>();
            s1->body.assign(1495, 0x6Bu);
            s1->alive = &snap1_alive;
            rcu.store(std::move(s1));
        }

        ConnectionConfig cfg{};
        cfg.max_concurrent_streams = 16;
        cfg.inline_single_frame_data = true;
        Connection conn(cfg);
        OutputQueue queue;
        const auto sink = [&](auto hdr, auto pay, const Connection::Owner& owner) {
            return queue.push(hdr, pay, owner);
        };
        check(conn.begin(sink), "Phase35 H2 begin");
        // Flush initial SETTINGS + WINDOW_UPDATE so copy_slab_ starts fresh at offset 0.
        const OutputQueue::Write drain_init = [](auto spans, bool&) -> std::ptrdiff_t {
            std::ptrdiff_t total = 0;
            for (const auto& s : spans) total += static_cast<std::ptrdiff_t>(s.size);
            return total;
        };
        while (!queue.empty()) check(queue.flush(drain_init) == WriteResult::Progress, "Flush initial H2 preface");
        check(conn.accept(FrameView{{}, 0, 4, 0}, sink,
                          [](std::uint32_t, http::Request&) -> std::optional<http::Response> { return std::nullopt; }),
              "Accept client SETTINGS");
        while (!queue.empty()) check(queue.flush(drain_init) == WriteResult::Progress, "Flush SETTINGS ACK");

        // Dispatch 8 concurrent streams synchronously; all 8 HEADERS + 8 DATA(END_STREAM) emit inline with ZERO pump()!
        for (std::uint32_t i = 0; i < 8; ++i) {
            const std::uint32_t sid = 1 + i * 2;
            check(conn.accept(FrameView{req_hdr_block, sid, 1, 0x05}, sink,
                              [&](std::uint32_t, http::Request&) -> std::optional<http::Response> {
                                  auto guard = rcu.read_guard();
                                  const auto span = std::span<const std::uint8_t>(guard->body);
                                  return http::Response::aeds_shared_pinned(guard.detach_pin(), span, 200);
                              }),
                  "Inline single-frame H2 accept succeeds");
        }
        check(!conn.active() && conn.pump(sink) == 0,
              "All 8 inline single-frame H2 streams complete without requiring pump()");

        // Swap RCU & reclaim BEFORE flushing OutputQueue: because copy_slab_ copied <=8 KiB payload synchronously
        // with empty Owner{}, snap1 is ALREADY reclaimable (0 shared_ptr refcount atomics on PublicSnapshot!).
        for (int g = 0; g < 20; ++g) {
            auto next = std::make_shared<SnapBuf>();
            next->body.assign(32, static_cast<std::uint8_t>(g));
            rcu.store(std::move(next));
        }
        rcu.try_reclaim_retired([](std::shared_ptr<const SnapBuf>) noexcept {});
        check(!snap1_alive.load(std::memory_order_acquire),
              "Zero-atomic RcuBorrowPin copy-slab fast path leaves zero snapshot refs in OutputQueue");

        std::size_t flush_span_count = 0;
        std::vector<std::uint8_t> wire_bytes;
        const OutputQueue::Write collect = [&](auto spans, bool&) -> std::ptrdiff_t {
            flush_span_count += spans.size();
            std::ptrdiff_t n = 0;
            for (const auto& s : spans) {
                wire_bytes.insert(wire_bytes.end(), s.data, s.data + s.size);
                n += static_cast<std::ptrdiff_t>(s.size);
            }
            return n;
        };
        check(queue.flush(collect) == WriteResult::Progress && queue.empty(),
              "Single OutputQueue::flush drains all 16 coalesced HEADERS+DATA frames");
        check(flush_span_count == 1,
              "Contiguous copy_slab_ header+payload packing coalesces 8 HEADERS + 8 DATA into ONE single IoSpan");

        // Parse every single wire frame back and verify all 8 streams received exact HEADERS + 1495B DATA(END_STREAM).
        std::size_t off = 0;
        std::size_t hdr_frames = 0, data_frames = 0;
        hpack::Decoder hdec;
        std::vector<hpack::Header> decoded;
        while (off < wire_bytes.size()) {
            FrameView fv;
            check(read_frame(std::span(wire_bytes).subspan(off), DefaultMaxFramePayload, fv) == FrameState::Ready,
                  "Parsed coalesced H2 frame");
            off += fv.wire_size();
            if (fv.type == 1) {
                ++hdr_frames;
                check(hdec.decode(fv.payload, decoded) == hpack::DecodeStatus::Ok, "Decode Phase35 HPACK block");
                bool saw_ct = false, saw_cl = false;
                for (const auto& h : decoded) {
                    if (h.name == "content-type" && h.value == "application/octet-stream") saw_ct = true;
                    if (h.name == "content-length" && h.value == "1495") saw_cl = true;
                }
                check(saw_ct && saw_cl, "HPACK append_content_type & append_content_length decode cleanly");
            } else if (fv.type == 0) {
                ++data_frames;
                check((fv.flags & 1u) != 0 && fv.payload.size() == 1495 &&
                      std::all_of(fv.payload.begin(), fv.payload.end(), [](std::uint8_t b) { return b == 0x6Bu; }),
                      "Inline DATA(END_STREAM) carries exact 1495B payload");
            }
        }
        check(hdr_frames == 8 && data_frames == 8, "Exactly 8 HEADERS + 8 DATA frames emitted");
    }

    // 2. Lossless sink-backpressure fallback on inline DATA (both <=8 KiB copy path and >8 KiB pinned path)
    for (const std::size_t body_sz : {std::size_t{2048}, std::size_t{12288}}) {
        ConnectionConfig cfg{};
        cfg.inline_single_frame_data = true;
        Connection conn(cfg);
        bool reject_data = false;
        std::vector<std::uint8_t> delivered_data;
        const Connection::Sink selective_sink = [&](auto hdr, auto pay, const Connection::Owner&) {
            if (hdr[3] == 0 && reject_data) return false;
            if (hdr[3] == 0) delivered_data.insert(delivered_data.end(), pay.begin(), pay.end());
            return true;
        };
        check(conn.begin(selective_sink) &&
              conn.accept(FrameView{{}, 0, 4, 0}, selective_sink,
                          [](std::uint32_t, http::Request&) -> std::optional<http::Response> { return std::nullopt; }),
              "Begin fallback fixture");
        reject_data = true;
        const std::vector<std::uint8_t> expected(body_sz, 0x3Cu);
        check(conn.accept(FrameView{req_hdr_block, 1, 1, 0x05}, selective_sink,
                          [&](std::uint32_t, http::Request&) -> std::optional<http::Response> {
                              return http::Response::bytes_owned(expected, "application/octet-stream", 200);
                          }),
              "Inline DATA rejection falls back cleanly without tearing down connection");
        check(conn.active() && delivered_data.empty(), "Stream remains queued for pump() after DATA sink backpressure");
        reject_data = false;
        const auto pumped = conn.pump(selective_sink);
        check(pumped.has_value() && *pumped == body_sz && !conn.active() && delivered_data == expected,
              "Subsequent pump() delivers exact fallback DATA payload");
    }

    // 3. HPACK append_static_security_headers_with_hsts & all 4 fixed content-type encodings
    {
        std::vector<std::uint8_t> blk;
        hpack::ResponseEncoder enc(blk);
        check(enc.begin(200) &&
              enc.append_content_type("text/html; charset=utf-8") &&
              enc.append_content_length(0) &&
              enc.append_static_security_headers_with_hsts(),
              "Encode combined static security + HSTS HPACK block");
        hpack::Decoder dec;
        std::vector<hpack::Header> out;
        check(dec.decode(blk, out) == hpack::DecodeStatus::Ok, "Decode combined static security + HSTS HPACK block");
        bool saw_hsts = false, saw_csp = false, saw_html = false, saw_cl0 = false;
        for (const auto& h : out) {
            if (h.name == "strict-transport-security") saw_hsts = true;
            if (h.name == "content-security-policy") saw_csp = true;
            if (h.name == "content-type" && h.value == "text/html; charset=utf-8") saw_html = true;
            if (h.name == "content-length" && h.value == "0") saw_cl0 = true;
        }
        check(saw_hsts && saw_csp && saw_html && saw_cl0,
              "Combined HPACK block preserves HTML content-type, content-length:0, CSP, and HSTS");
    }
    std::cout << "  [PASS] Phase 35 H2 Inline Single-Frame DATA, Zero-Atomic Copy-Slab Coalescing & Fallback\n";
}

void test_phase40_fast_headers_reuse_and_path_validation() {
    using namespace fsus::http2;
    using fsus::test::check;
    using fsus::test::require;

    // 1. Response::FastHeaderSlot: fixed X-Fsus-Public-Article-Media (27 B) stays inline + lean move/copy parity!
    {
        http::Response r;
        r.set_header("Cache-Control", "public, max-age=31536000, immutable"); // 35 B
        r.set_header("Vary", "Accept-Encoding");
        r.set_header("X-Fsus-Search-Index-Generation", "123456789");
        r.set_header("X-Fsus-Public-Article-Media", "1");
        require(r.headers.empty() && r.fast_headers().size() == 4,
                "Phase 40 all 4 hot article headers including X-Fsus-Public-Article-Media stay inline with zero heap alloc");
        check(r.header("X-Fsus-Public-Article-Media") == "1" &&
              r.header("Cache-Control") == "public, max-age=31536000, immutable" &&
              http::Response::fast_header_lower_name(http::Response::FastHeaderId::PublicArticleMediaPresent) == "x-fsus-public-article-media" &&
              http::Response::fast_header_h1_prefix(http::Response::FastHeaderId::PublicArticleMediaPresent) == "X-Fsus-Public-Article-Media: ",
              "Phase 40 PublicArticleMediaPresent wire header name and lookup exact match");

        // Verify copy & move preserve all 4 inline slots cleanly
        http::Response copied(r);
        check(copied.headers.empty() && copied.fast_headers().size() == 4 &&
              copied.header("X-Fsus-Public-Article-Media") == "1" && copied.header("Vary") == "Accept-Encoding",
              "Phase 40 Response copy preserves all 4 inline FastHeaderSlots");
        http::Response moved(std::move(copied));
        check(moved.headers.empty() && moved.fast_headers().size() == 4 &&
              moved.header("X-Fsus-Public-Article-Media") == "1" && moved.header("X-Fsus-Search-Index-Generation") == "123456789" &&
              copied.fast_headers().empty(),
              "Phase 40 Response move preserves all 4 inline FastHeaderSlots and resets source count");
    }

    // 2. HTTP/2 Connection + OutputQueue reset_for_reuse across 4 consecutive connection lifecycles
    {
        ConnectionConfig cfg{};
        cfg.inline_single_frame_data = true;
        Connection conn(cfg);
        OutputQueue q;
        const std::vector<std::uint8_t> req_hdr = {0x82, 0x86, 0x84, 0x41, 0x09, 'l', 'o', 'c', 'a', 'l', 'h', 'o', 's', 't'};
        for (int cycle = 0; cycle < 4; ++cycle) {
            if (cycle > 0) {
                conn.reset_for_reuse(cfg);
                q.reset_for_reuse();
            }
            const auto sink = [&](auto hdr, auto pay, const Connection::Owner& owner) {
                return q.push(hdr, pay, owner);
            };
            require(conn.begin(sink), "Phase 40 H2 reused connection begin()");
            require(conn.accept(FrameView{{}, 0, 4, 0}, sink,
                                [](std::uint32_t, http::Request&) -> std::optional<http::Response> { return std::nullopt; }),
                    "Phase 40 H2 reused connection SETTINGS");
            const std::vector<std::uint8_t> body(1200, static_cast<std::uint8_t>(0x30 + cycle));
            require(conn.accept(FrameView{req_hdr, 1, 1, 0x05}, sink,
                                [&](std::uint32_t, http::Request&) -> std::optional<http::Response> {
                                    return http::Response::bytes_owned(body, "application/octet-stream", 200);
                                }),
                    "Phase 40 H2 reused connection serves stream 1");
            std::vector<std::uint8_t> wire;
            while (!q.empty()) {
                const auto wr = q.flush([&](std::span<const fsus::sys::IoSpan> spans, bool& wb) -> std::ptrdiff_t {
                    wb = false;
                    std::ptrdiff_t n = 0;
                    for (const auto& sp : spans) {
                        wire.insert(wire.end(), sp.data, sp.data + sp.size);
                        n += static_cast<std::ptrdiff_t>(sp.size);
                    }
                    return n;
                });
                require(wr == WriteResult::Progress, "Phase 40 H2 reused OutputQueue flushes cleanly");
            }
            bool saw_data = false;
            std::size_t off = 0;
            while (off < wire.size()) {
                FrameView fv;
                require(read_frame(std::span(wire).subspan(off), DefaultMaxFramePayload, fv) == FrameState::Ready,
                        "Phase 40 H2 reused connection emits valid wire frames");
                off += fv.wire_size();
                if (fv.type == 0 && fv.stream_id == 1) {
                    check(fv.payload.size() == body.size() &&
                          std::equal(fv.payload.begin(), fv.payload.end(), body.begin()),
                          "Phase 40 H2 reused connection delivers exact payload");
                    saw_data = true;
                }
            }
            check(saw_data && !conn.active(), "Phase 40 H2 reused connection completes cleanly");
        }
    }

    // 3. Single-pass :path validation parity in prepare_h2c_request (OWS/space/tab/CTL/DEL/# fail-closed)
    {
        auto try_path = [](std::string method, std::string path) {
            std::vector<hpack::Header> hdrs = {
                {":method", std::move(method), false},
                {":scheme", "http", false},
                {":path", std::move(path), false},
                {":authority", "localhost", false},
            };
            http::Request req;
            std::optional<std::size_t> cl;
            return http::prepare_h2c_request(hdrs, true, req, cl);
        };
        check(try_path("GET", "/api/binary/article/1.aeds") == http::H2RequestStatus::Ok, "Valid :path accepted");
        check(try_path("GET", " /leading") == http::H2RequestStatus::Malformed, "Leading space :path rejected");
        check(try_path("GET", "/has space") == http::H2RequestStatus::Malformed, "Inner space :path rejected");
        check(try_path("GET", "/has\ttab") == http::H2RequestStatus::Malformed, "Tab :path rejected");
        check(try_path("GET", "/has#frag") == http::H2RequestStatus::Malformed, "Fragment :path rejected");
        check(try_path("GET", std::string("/has\x7f" "del")) == http::H2RequestStatus::Malformed, "DEL :path rejected");
        check(try_path("OPTIONS", "*") == http::H2RequestStatus::Unsupported, "OPTIONS * still returns Unsupported");
    }

    std::cout << "  [PASS] Phase 40 Compact FastHeaderSlot(4x38B+MediaFix), H2 Connection/OutputQueue Reuse & Single-Pass :path Validation\n";
}

const fsus::test::Registrar reg_h2_frames{"http2", "frame_codec", fsus::test::Tier::Fast, test_http2_frame_codec};
const fsus::test::Registrar reg_h2_hpack{"http2", "hpack", fsus::test::Tier::Fast, test_http2_hpack};
const fsus::test::Registrar reg_h2_ingress{"http2", "connection_ingress", fsus::test::Tier::Fast, test_http2_connection_ingress};
const fsus::test::Registrar reg_h2_fields{"http2", "request_response_fields", fsus::test::Tier::Fast, test_http2_request_and_response_fields};
const fsus::test::Registrar reg_h2_windows{"http2", "data_windows", fsus::test::Tier::Fast, test_http2_data_windows};
const fsus::test::Registrar reg_h2_hardening{"http2", "protocol_hardening", fsus::test::Tier::Fast, test_http2_protocol_hardening};
const fsus::test::Registrar reg_h2_file_prefetch{"http2", "file_prefetch", fsus::test::Tier::Fast, test_http2_file_prefetch};
const fsus::test::Registrar reg_h2_adaptive{"http2", "adaptive_transport", fsus::test::Tier::Fast, test_http2_adaptive_transport};
const fsus::test::Registrar reg_h2_late{"http2", "late_completion", fsus::test::Tier::Fast, test_http2_late_completion};
const fsus::test::Registrar reg_h2_short_write{"http2", "short_write_queue", fsus::test::Tier::Fast, test_http2_short_write_queue};
const fsus::test::Registrar reg_h2_inline_ctrl{"http2", "inline_control_frames", fsus::test::Tier::Fast, test_http2_inline_control_frames};
const fsus::test::Registrar reg_h2_tls_gather{"http2", "tls_gather_budget", fsus::test::Tier::Fast, test_http2_tls_gather_budget};
const fsus::test::Registrar reg_h2_gather{"http2", "output_gather_batch", fsus::test::Tier::Fast, test_http2_output_gather_batch};
const fsus::test::Registrar reg_h2_interleaved{"http2", "interleaved_output_owners", fsus::test::Tier::Fast, test_http2_interleaved_output_owners};
const fsus::test::Registrar reg_h2_ring{"http2", "output_ring_wraparound", fsus::test::Tier::Fast, test_http2_output_ring_wraparound};
const fsus::test::Registrar reg_h2_p12{"http2", "phase12_slab_shared_pin_and_fast_headers", fsus::test::Tier::Fast, test_http2_phase12_slab_shared_pin_and_fast_headers};
const fsus::test::Registrar reg_h2_p35{"http2", "phase35_inline_data_and_slab_coalesce", fsus::test::Tier::Fast, test_http2_phase35_inline_data_and_slab_coalesce};
const fsus::test::Registrar reg_h2_p40{"http2", "phase40_fast_headers_reuse_and_path_validation", fsus::test::Tier::Fast, test_phase40_fast_headers_reuse_and_path_validation};

} // namespace
