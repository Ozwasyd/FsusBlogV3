module;
#if defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif
module fsus.http.types;

import std;
import fsus.types;
import fsus.sys;
import fsus.secure_mem;
import fsus.aeds;
import fsus.http2.hpack;

namespace fsus::http {

namespace {

consteval std::array<std::uint8_t, 256> build_ascii_lower_lut() noexcept {
    std::array<std::uint8_t, 256> t{};
    for (std::size_t i = 0; i < 256; ++i) {
        t[i] = static_cast<std::uint8_t>((i >= 'A' && i <= 'Z') ? (i - 'A' + 'a') : i);
    }
    return t;
}

alignas(64) constexpr auto AsciiLowerLut = build_ascii_lower_lut();

[[nodiscard]] std::string format_http_date(std::int64_t unix_ms) {
    auto sec = std::chrono::floor<std::chrono::seconds>(std::chrono::milliseconds{unix_ms});
    std::chrono::sys_seconds tp{sec};
    return std::format("{:%a, %d %b %Y %H:%M:%S} GMT", tp);
}

void parse_query_string(std::string_view raw, std::vector<std::pair<std::string, std::string>>& out) {
    out.clear();
    std::size_t pos = 0;
    while (pos < raw.size() && out.size() < 64) {
        std::size_t amp = raw.find('&', pos);
        std::string_view pair = (amp == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, amp - pos);
        if (!pair.empty()) {
            std::size_t eq = pair.find('=');
            std::string_view k = (eq == std::string_view::npos) ? pair : pair.substr(0, eq);
            std::string_view v = (eq == std::string_view::npos) ? std::string_view{} : pair.substr(eq + 1);
            auto dk = url_decode(k, true);
            auto dv = url_decode(v, true);
            if (dk && dv) out.emplace_back(std::move(*dk), std::move(*dv));
        }
        if (amp == std::string_view::npos) break;
        pos = amp + 1;
    }
}

// Ordinary printable-ASCII paths (including single-dot extensions like .aeds/.js/.css)
// need neither URL decoding nor traversal checks when free of CTLs/SP/DEL and "..".
[[nodiscard]] inline bool plain_request_path(std::string_view target) noexcept {
    bool has_dot = false;
    const auto plain_word = [&](const char* p) noexcept {
        constexpr auto ones = 0x0101010101010101ULL;
        constexpr auto high = ones * 128;
        const auto has_zero = [](std::uint64_t word) noexcept {
            return ((word - ones) & ~word & high) != 0;
        };
        std::uint64_t word;
        std::memcpy(&word, p, sizeof word);
        // Reject non-ASCII (>=0x80), DEL (0x7F), and CTL/SP (<=0x20, incl. NUL/CR/LF/TAB) borrow-free:
        if (((word | (word + ones)) & high) != 0 ||
            (((word | high) - ones * 0x21) & high) != high ||
            has_zero(word ^ (ones * '?')) ||
            has_zero(word ^ (ones * '%'))) {
            return false;
        }
        if (has_zero(word ^ (ones * '.'))) has_dot = true;
        return true;
    };
    if (target.size() < 8) {
        for (char c : target) {
            const auto uc = static_cast<unsigned char>(c);
            if (uc <= 0x20u || uc >= 0x7Fu || c == '?' || c == '%') return false;
            if (c == '.') has_dot = true;
        }
    } else {
        const auto* p = target.data();
        const auto* last = p + target.size() - 8;
        for (; p < last; p += 8) {
            if (!plain_word(p)) return false;
        }
        if (!plain_word(last)) return false;
    }
    return !has_dot || target.find("..") == std::string_view::npos;
}

} // namespace

bool ascii_iequals(std::string_view a, std::string_view b) noexcept {
    const std::size_t n = a.size();
    if (n != b.size()) return false;
    const auto* pa = reinterpret_cast<const std::uint8_t*>(a.data());
    const auto* pb = reinterpret_cast<const std::uint8_t*>(b.data());
    std::size_t i = 0;
    // 8-byte SWAR exact-equal fast skip (most header names have identical casing!)
    while (i + 8 <= n) {
        std::uint64_t wa, wb;
        std::memcpy(&wa, pa + i, 8);
        std::memcpy(&wb, pb + i, 8);
        if (wa != wb) {
            if (((wa ^ wb) & ~0x2020202020202020ULL) != 0) return false;
            for (std::size_t k = 0; k < 8; ++k) {
                if (AsciiLowerLut[pa[i + k]] != AsciiLowerLut[pb[i + k]]) return false;
            }
        }
        i += 8;
    }
    for (; i < n; ++i) {
        if (AsciiLowerLut[pa[i]] != AsciiLowerLut[pb[i]]) return false;
    }
    return true;
}

std::string_view trim_ows(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t')) sv.remove_prefix(1);
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t')) sv.remove_suffix(1);
    return sv;
}

void parse_cookies(std::string_view raw, std::vector<std::pair<std::string, std::string>>& out) {
    std::size_t pos = 0;
    while (pos < raw.size() && out.size() < 64) {
        std::size_t semi = raw.find(';', pos);
        std::string_view pair = trim_ows((semi == std::string_view::npos) ? raw.substr(pos) : raw.substr(pos, semi - pos));
        if (auto eq = pair.find('='); eq != std::string_view::npos && eq > 0) {
            std::string_view k = trim_ows(pair.substr(0, eq));
            std::string_view v = trim_ows(pair.substr(eq + 1));
            if (v.size() >= 2 && v.front() == '"' && v.back() == '"') v = v.substr(1, v.size() - 2);
            out.emplace_back(std::string(k), std::string(v));
        }
        if (semi == std::string_view::npos) break;
        pos = semi + 1;
    }
}

void assign_request_method(std::string_view m_str, Request& out_req) {
    out_req.raw_method.assign(m_str);
    switch (m_str.size()) {
        case 3:
            if (m_str == "GET") out_req.method = Method::Get;
            else if (m_str == "PUT") out_req.method = Method::Put;
            else out_req.method = Method::Other;
            break;
        case 4:
            if (m_str == "POST") out_req.method = Method::Post;
            else if (m_str == "HEAD") out_req.method = Method::Head;
            else out_req.method = Method::Other;
            break;
        case 6:
            out_req.method = (m_str == "DELETE") ? Method::Delete : Method::Other;
            break;
        case 7:
            out_req.method = (m_str == "OPTIONS") ? Method::Options : Method::Other;
            break;
        default:
            out_req.method = Method::Other;
            break;
    }
}

bool assign_request_target(std::string_view target, Request& out_req) {
    if (plain_request_path(target)) [[likely]] {
        out_req.path.assign(target);
        return true;
    }
    for (unsigned char uc : target) {
        if (uc < 0x20u || uc == 0x7Fu) [[unlikely]] return false;
    }
    if (auto qpos = target.find('?'); qpos != std::string_view::npos) {
        std::string_view raw_p = target.substr(0, qpos);
        if (std::memchr(raw_p.data(), '%', raw_p.size()) == nullptr) [[likely]] {
            if (!is_valid_utf8_no_nul(raw_p)) [[unlikely]] return false;
            out_req.path.assign(raw_p.data(), raw_p.size());
        } else {
            auto dec_path = url_decode(raw_p, false);
            if (!dec_path) return false;
            out_req.path = std::move(*dec_path);
        }
        out_req.raw_query.assign(target.substr(qpos + 1));
        parse_query_string(out_req.raw_query, out_req.query_params);
    } else {
        if (std::memchr(target.data(), '%', target.size()) == nullptr) [[likely]] {
            if (!is_valid_utf8_no_nul(target)) [[unlikely]] return false;
            out_req.path.assign(target.data(), target.size());
        } else {
            auto dec_path = url_decode(target, false);
            if (!dec_path) return false;
            out_req.path = std::move(*dec_path);
        }
    }

    if (out_req.path.contains("/../") || out_req.path.ends_with("/..")) [[unlikely]] return false;
    return true;
}

std::optional<std::string> url_decode(std::string_view encoded, bool plus_as_space) {
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    std::string out;
    out.reserve(encoded.size());
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        char c = encoded[i];
        if (c == '%') {
            if (i + 2 >= encoded.size()) return std::nullopt;
            int hi = hex(encoded[i + 1]);
            int lo = hex(encoded[i + 2]);
            if (hi < 0 || lo < 0) return std::nullopt;
            char decoded = static_cast<char>((hi << 4) | lo);
            if (decoded == '\0') return std::nullopt;
            out.push_back(decoded);
            i += 2;
        } else if (plus_as_space && c == '+') {
            out.push_back(' ');
        } else {
            if (c == '\0') return std::nullopt;
            out.push_back(c);
        }
    }
    if (!is_valid_utf8(out)) return std::nullopt;
    return out;
}

std::string html_escape(std::string_view raw) {
    std::string out;
    out.reserve(raw.size() + 16);
    for (char c : raw) {
        switch (c) {
            case '&': out += "&amp;"; break;
            case '<': out += "&lt;"; break;
            case '>': out += "&gt;"; break;
            case '"': out += "&quot;"; break;
            case '\'': out += "&#39;"; break;
            default: out.push_back(c); break;
        }
    }
    return out;
}

namespace {

[[nodiscard]] inline int classify_fast_header(std::string_view name) noexcept {
    switch (name.size()) {
        case 4:
            if (ascii_iequals(name, "Host")) return 0;
            return -1;
        case 5:
            if (ascii_iequals(name, "Range")) return 1;
            return -1;
        case 6:
            if (ascii_iequals(name, "Cookie")) return 2;
            if (ascii_iequals(name, "Origin")) return 3;
            return -1;
        case 7:
            if (ascii_iequals(name, "Referer")) return 4;
            if (ascii_iequals(name, "Upgrade")) return 16;
            return -1;
        case 10:
            if (ascii_iequals(name, "User-Agent")) return 5;
            if (ascii_iequals(name, "Early-Data")) return 6;
            return -1;
        case 12:
            if (ascii_iequals(name, "Content-Type")) return 7;
            return -1;
        case 13:
            if (ascii_iequals(name, "If-None-Match")) return 8;
            if (ascii_iequals(name, "Authorization")) return 9;
            return -1;
        case 14:
            if (ascii_iequals(name, "Content-Length")) return 10;
            if (ascii_iequals(name, "Sec-Fetch-Site")) return 17;
            return -1;
        case 15:
            if (ascii_iequals(name, "Accept-Encoding")) return 11;
            if (ascii_iequals(name, "Accept-Language")) return 12;
            if (ascii_iequals(name, "X-Forwarded-For")) return 13;
            return -1;
        case 17:
            if (ascii_iequals(name, "X-Forwarded-Proto")) return 14;
            return -1;
        case 25:
            if (ascii_iequals(name, "X-Fsus-Client-Mutation-Id")) return 15;
            return -1;
        default:
            return -1;
    }
}

} // namespace

namespace {

// At most one wiped, idle allocation per receiving thread. A normal
// reservation can reuse it only at the matching geometric boundary.
thread_local std::variant<std::vector<std::uint8_t>, std::string> spare_upload;

template<class Storage>
void grow_upload(Storage& current, std::size_t need, std::size_t target) {
    if (target >= 64 * 1024) {
        auto* spare = std::get_if<Storage>(&spare_upload);
        // String capacities include implementation-specific allocation rounding.
        // Framed uploads must stay within the exact connection budget.
        constexpr std::size_t rounding = std::is_same_v<Storage, std::string> ? 63 : 0;
        if (spare && spare->capacity() >= need && spare->capacity() <= target + rounding) {
            spare->assign(current.begin(), current.end());
            current = std::move(*spare);
            return;
        }
    }
    current.reserve(target);
}

} // namespace

void OwnedBody::grow_data(Bytes& data, std::size_t need, std::size_t target) {
    grow_upload(data, need, target);
}

void OwnedBody::grow_input(std::string& input, std::size_t need, std::size_t target) {
    grow_upload(input, need, target);
}

bool Http1UploadSlot::try_take(int fd, std::string& input, std::size_t limit) {
    // Never reserve on the strength of a Content-Length. This path moves
    // only a wiped allocation of the same size, after receiving body bytes.
    if (fd_ >= 0 || fd < 0 || input.size() < 256 * 1024 || input.size() >= limit ||
        limit > 2 * 1024 * 1024) return false;
    auto* spare = std::get_if<std::string>(&spare_upload);
    if (!spare || spare->capacity() < limit || spare->capacity() > limit + 63) return false;
    spare->assign(input.data(), input.size());
    sec::secure_zero(input.data(), input.size());
    input = std::move(*spare);
    fd_ = fd;
    return true;
}

void OwnedBody::recycle_large() noexcept {
    if (size() >= 64 * 1024 && capacity() <= 2 * 1024 * 1024 + 64) {
        std::visit([](auto& data) {
            sec::secure_zero(data.data(), data.size());
            data.clear();
        }, storage_);
        spare_upload = std::move(storage_);
    }
    storage_.emplace<Bytes>();
}

void Request::index_header_slot(std::string_view name, std::size_t idx) noexcept {
    const int slot = classify_fast_header(name);
    if (slot >= 0) set_fast_header_slot(static_cast<std::size_t>(slot), idx);
}

void Request::add_header(std::string&& name, std::string&& value) {
    const std::size_t idx = headers.size();
    index_header_slot(name, idx);
    headers.emplace_back(std::move(name), std::move(value));
}

void Request::add_header_sv(std::string_view name, std::string_view value) {
    const std::size_t idx = headers.size();
    index_header_slot(name, idx);
    headers.emplace_back(std::string(name), std::string(value));
}

std::optional<std::string_view> Request::header(std::string_view name) const noexcept {
    if (fast_hdr_indexed_) [[likely]] {
        const int slot = classify_fast_header(name);
        if (slot >= 0) {
            const auto entry = fast_headers_[static_cast<std::size_t>(slot)];
            if (entry.count && entry.first < headers.size()) return headers[entry.first].value;
            return std::nullopt;
        }
    }
    for (const auto& h : headers) {
        if (ascii_iequals(h.name, name)) return h.value;
    }
    return std::nullopt;
}

bool Request::accepts_gzip() const noexcept {
    if (accepts_gzip_cached_ >= 0) [[likely]] {
        return accepts_gzip_cached_ != 0;
    }
    std::string_view sv;
    if (fast_hdr_indexed_) [[likely]] {
        const auto entry = fast_headers_[11];
        if (!entry.count || entry.first >= headers.size()) {
            accepts_gzip_cached_ = 0;
            return false;
        }
        sv = headers[entry.first].value;
    } else {
        auto ae = header("Accept-Encoding");
        if (!ae) {
            accepts_gzip_cached_ = 0;
            return false;
        }
        sv = *ae;
    }
    if (sv.empty()) {
        accepts_gzip_cached_ = 0;
        return false;
    }
    // Zero-loop fast path for standard browser/client Accept-Encoding strings
    if (sv == "gzip" || sv == "gzip, deflate" || sv == "gzip, deflate, br" ||
        sv == "gzip, deflate, br, zstd" || sv == "br, gzip" || sv == "zstd, br, gzip") [[likely]] {
        accepts_gzip_cached_ = 1;
        return true;
    }
    while (!sv.empty()) {
        auto comma = sv.find(',');
        std::string_view item = trim_ows(comma == std::string_view::npos ? sv : sv.substr(0, comma));
        std::string_view enc = item;
        bool rejected = false;
        if (auto semi = item.find(';'); semi != std::string_view::npos) {
            enc = trim_ows(item.substr(0, semi));
            const auto weight = trim_ows(item.substr(semi + 1));
            if (weight.size() >= 3 && ascii_iequals(weight.substr(0, 3), "q=0")) {
                const auto suffix = weight.substr(3);
                rejected = !suffix.starts_with('.') || suffix.find_first_not_of('0', 1) == std::string_view::npos;
            }
        }
        if (!rejected && (ascii_iequals(enc, "gzip") || ascii_iequals(enc, "x-gzip"))) {
            accepts_gzip_cached_ = 1;
            return true;
        }
        if (comma == std::string_view::npos) break;
        sv.remove_prefix(comma + 1);
    }
    accepts_gzip_cached_ = 0;
    return false;
}

Request::HeaderMatch Request::match_header(std::string_view name) const noexcept {
    if (fast_hdr_indexed_) [[likely]] {
        if (const int slot = classify_fast_header(name); slot >= 0) {
            const auto entry = fast_headers_[static_cast<std::size_t>(slot)];
            if (entry.count && entry.first < headers.size()) return {headers[entry.first].value, entry.count};
            return {};
        }
    }
    HeaderMatch match;
    for (const auto& h : headers) {
        if (ascii_iequals(h.name, name) && match.count++ == 0) match.first = h.value;
    }
    return match;
}

std::optional<std::string_view> Request::cookie(std::string_view name) const noexcept {
    for (const auto& [k, v] : cookies) {
        if (k == name) return v;
    }
    return std::nullopt;
}

std::optional<std::string_view> Request::route_param(std::string_view name) const noexcept {
    for (const auto& [k, v] : route_params) {
        if (k == name) return v;
    }
    return std::nullopt;
}

std::optional<std::int32_t> Request::route_i32(std::string_view name) const {
    auto sv = route_param(name);
    if (!sv || sv->empty()) return std::nullopt;
    std::int32_t val = 0;
    auto [ptr, ec] = std::from_chars(sv->data(), sv->data() + sv->size(), val);
    if (ec != std::errc{} || ptr != sv->data() + sv->size()) return std::nullopt;
    return val;
}

std::optional<std::string_view> Request::query_bounded(std::string_view name, std::size_t max_chars) const {
    std::optional<std::string_view> found;
    for (const auto& [k, v] : query_params) {
        if (k == name) {
            if (found.has_value()) throw BadHttpRequestError("Duplicate query parameter.");
            if (utf8_codepoints(v) > max_chars) throw BadHttpRequestError("Query parameter exceeds length limit.");
            found = v;
        }
    }
    return found;
}

std::optional<std::string_view> Request::read_list_cursor() const {
    auto c = query_bounded("cursor", wire::layouts::ArticleListCursorMaxBytes);
    if (!c || c->empty()) return std::nullopt;
    if (!is_base64url_chars(*c)) throw PublicListError::invalid_cursor();
    return c;
}

std::optional<std::string_view> Request::read_search_cursor() const {
    auto c = query_bounded("cursor", wire::limits::PublicSearchCursorMaxBytes);
    if (!c || c->empty()) return std::nullopt;
    if (!is_base64url_chars(*c)) throw PublicSearchError::invalid_cursor();
    return c;
}

std::span<const std::uint8_t> Request::require_aeds_body(std::size_t max_bytes) const {
    auto ct = header("Content-Type");
    if (!ct.has_value()) throw BadHttpRequestError("Expected Content-Type: application/octet-stream.", 415);
    std::string_view media = *ct;
    if (auto semi = media.find(';'); semi != std::string_view::npos) media = media.substr(0, semi);
    media = trim_ows(media);
    if (!ascii_iequals(media, wire::Aeds::ContentType)) {
        throw BadHttpRequestError("Expected Content-Type: application/octet-stream.", 415);
    }
    if (body.size() < wire::Aeds::HeaderSize) {
        throw BadHttpRequestError("Truncated AEDS request frame.", 400);
    }
    if (body.size() > max_bytes) {
        throw BadHttpRequestError("AEDS request frame exceeds endpoint byte budget.", 413);
    }
    return body;
}

namespace {

[[nodiscard]] inline int classify_fast_response_header(std::string_view name) noexcept {
    switch (name.size()) {
        case 4:
            if (ascii_iequals(name, "Vary")) return static_cast<int>(Response::FastHeaderId::Vary);
            if (ascii_iequals(name, "ETag")) return static_cast<int>(Response::FastHeaderId::ETag);
            return -1;
        case 6:
            if (ascii_iequals(name, "Pragma")) return static_cast<int>(Response::FastHeaderId::Pragma);
            return -1;
        case 11:
            if (ascii_iequals(name, "Retry-After")) return static_cast<int>(Response::FastHeaderId::RetryAfter);
            return -1;
        case 13:
            if (ascii_iequals(name, "Cache-Control")) return static_cast<int>(Response::FastHeaderId::CacheControl);
            return -1;
        case 16:
            if (ascii_iequals(name, "Content-Encoding")) return static_cast<int>(Response::FastHeaderId::ContentEncoding);
            return -1;
        case 19:
            if (ascii_iequals(name, wire::headers::SearchTotal)) return static_cast<int>(Response::FastHeaderId::SearchTotal);
            return -1;
        case 25:
            if (ascii_iequals(name, wire::headers::SearchIndexPages)) return static_cast<int>(Response::FastHeaderId::SearchIndexPages);
            return -1;
        case 27:
            static_assert(wire::headers::PublicArticleMediaPresent.size() == 27);
            if (ascii_iequals(name, wire::headers::PublicArticleMediaPresent)) return static_cast<int>(Response::FastHeaderId::PublicArticleMediaPresent);
            return -1;
        case 30:
            static_assert(wire::headers::SearchIndexGeneration.size() == 30);
            if (ascii_iequals(name, wire::headers::SearchIndexGeneration)) return static_cast<int>(Response::FastHeaderId::SearchIndexGeneration);
            return -1;
        default:
            return -1;
    }
}

} // namespace

std::optional<std::string_view> Response::header(std::string_view name) const noexcept {
    const int fast_id = classify_fast_response_header(name);
    if (fast_id >= 0) {
        const auto target = static_cast<FastHeaderId>(fast_id);
        if (target == FastHeaderId::ETag) {
            if (etag_inline_len_ != 0) return fast_etag();
        } else {
            const std::uint16_t bit = static_cast<std::uint16_t>(1u << static_cast<unsigned>(fast_id));
            if ((fast_header_mask_ & bit) != 0) {
                for (std::uint8_t i = 0; i < fast_header_count_; ++i) {
                    if (fast_headers_[i].id == target) return fast_headers_[i].value();
                }
            }
        }
    }
    for (const auto& h : headers) {
        if (ascii_iequals(h.name, name)) return h.value;
    }
    return std::nullopt;
}

void Response::set_header(std::string_view name, std::string_view value) {
    const int fast_id = classify_fast_response_header(name);
    if (fast_id >= 0) {
        const auto fid = static_cast<FastHeaderId>(fast_id);
        if (fid == FastHeaderId::ETag) {
            if (!value.empty() && value.size() <= kInlineEtagMaxVal) [[likely]] {
                if (etag_inline_len_ == 0 && !headers.empty()) {
                    std::erase_if(headers, [&](const HeaderPair& h) { return ascii_iequals(h.name, name); });
                }
                std::memcpy(etag_inline_, value.data(), value.size());
                etag_inline_len_ = static_cast<std::uint8_t>(value.size());
                return;
            }
            etag_inline_len_ = 0;
        } else {
            const std::uint16_t bit = static_cast<std::uint16_t>(1u << static_cast<unsigned>(fast_id));
            if (value.size() <= kInlineFastHeaderMaxVal) {
                if ((fast_header_mask_ & bit) != 0) {
                    for (std::uint8_t i = 0; i < fast_header_count_; ++i) {
                        if (fast_headers_[i].id == fid) {
                            if (!value.empty()) std::memcpy(fast_headers_[i].val, value.data(), value.size());
                            fast_headers_[i].len = static_cast<std::uint8_t>(value.size());
                            return;
                        }
                    }
                }
                if (fast_header_count_ < kInlineFastHeaders) {
                    if (!headers.empty()) {
                        std::erase_if(headers, [&](const HeaderPair& h) { return ascii_iequals(h.name, name); });
                    }
                    auto& dst = fast_headers_[fast_header_count_++];
                    dst.id = fid;
                    if (!value.empty()) std::memcpy(dst.val, value.data(), value.size());
                    dst.len = static_cast<std::uint8_t>(value.size());
                    fast_header_mask_ |= bit;
                    return;
                }
            }
            // Value exceeds inline capacity or inline slots full: evict any inline copy before storing in vector.
            if ((fast_header_mask_ & bit) != 0) {
                for (std::uint8_t i = 0; i < fast_header_count_; ++i) {
                    if (fast_headers_[i].id == fid) {
                        for (std::uint8_t j = i + 1; j < fast_header_count_; ++j) {
                            fast_headers_[j - 1] = fast_headers_[j];
                        }
                        --fast_header_count_;
                        fast_header_mask_ = static_cast<std::uint16_t>(fast_header_mask_ & ~bit);
                        break;
                    }
                }
            }
        }
    }
    for (auto& h : headers) {
        if (ascii_iequals(h.name, name)) {
            h.value.assign(value);
            return;
        }
    }
    headers.push_back(HeaderPair{std::string(name), std::string(value)});
}

void Response::remove_header(std::string_view name) {
    const int fast_id = classify_fast_response_header(name);
    if (fast_id >= 0) {
        const auto fid = static_cast<FastHeaderId>(fast_id);
        if (fid == FastHeaderId::ETag) {
            etag_inline_len_ = 0;
        } else {
            const std::uint16_t bit = static_cast<std::uint16_t>(1u << static_cast<unsigned>(fast_id));
            if ((fast_header_mask_ & bit) != 0) {
                for (std::uint8_t i = 0; i < fast_header_count_; ++i) {
                    if (fast_headers_[i].id == fid) {
                        for (std::uint8_t j = i + 1; j < fast_header_count_; ++j) {
                            fast_headers_[j - 1] = fast_headers_[j];
                        }
                        --fast_header_count_;
                        fast_header_mask_ = static_cast<std::uint16_t>(fast_header_mask_ & ~bit);
                        break;
                    }
                }
            }
        }
    }
    if (!headers.empty()) {
        std::erase_if(headers, [&](const HeaderPair& h) { return ascii_iequals(h.name, name); });
    }
}

void Response::add_set_cookie(std::string_view name, std::string_view value, const CookieOptions& opts) {
    std::string cookie_val = std::format("{}={}; Path={}", name, value, opts.path);
    if (opts.expires_unix_ms.has_value()) {
        cookie_val += "; Expires=" + format_http_date(*opts.expires_unix_ms);
    }
    if (opts.max_age_seconds.has_value()) {
        cookie_val += std::format("; Max-Age={}", *opts.max_age_seconds);
    }
    if (opts.http_only) cookie_val += "; HttpOnly";
    if (opts.secure) cookie_val += "; Secure";
    if (!opts.same_site.empty()) cookie_val += std::format("; SameSite={}", opts.same_site);
    headers.push_back(HeaderPair{"Set-Cookie", std::move(cookie_val)});
}

void Response::clear_cookie(std::string_view name, bool secure) {
    CookieOptions opts;
    opts.http_only = true;
    opts.secure = secure;
    opts.same_site = "Strict";
    opts.max_age_seconds = 0;
    opts.expires_unix_ms = 0;
    add_set_cookie(name, "", opts);
}

Response::Response(Response&& other) noexcept
    : status(other.status),
      content_type_kind_(other.content_type_kind_),
      custom_content_type_(std::move(other.custom_content_type_)),
      fast_header_count_(other.fast_header_count_),
      fast_header_mask_(other.fast_header_mask_),
      etag_inline_len_(other.etag_inline_len_),
      headers(std::move(other.headers)),
      lifetime_guard(std::move(other.lifetime_guard)),
      rcu_pin(std::move(other.rcu_pin)),
      shared_body(other.shared_body),
      precompressed_gzip_body(other.precompressed_gzip_body),
      owned_body(std::move(other.owned_body)),
      allow_dynamic_gzip(other.allow_dynamic_gzip),
      worker_lane(other.worker_lane),
      use_static_security_headers(other.use_static_security_headers),
      deferred_registration(std::move(other.deferred_registration)),
      deferred_work(std::move(other.deferred_work)),
      sendfile_fd(std::move(other.sendfile_fd)),
      sendfile_offset(other.sendfile_offset),
      sendfile_length(other.sendfile_length),
      sendfile_burst_bytes(other.sendfile_burst_bytes),
      sendfile_pace_bytes_per_sec(other.sendfile_pace_bytes_per_sec),
      sendfile_still_valid(std::move(other.sendfile_still_valid)) {
    for (std::uint8_t i = 0; i < fast_header_count_; ++i) {
        fast_headers_[i].id = other.fast_headers_[i].id;
        fast_headers_[i].len = other.fast_headers_[i].len;
        if (other.fast_headers_[i].len > 0) {
            std::memcpy(fast_headers_[i].val, other.fast_headers_[i].val, other.fast_headers_[i].len);
        }
    }
    if (etag_inline_len_ > 0) {
        std::memcpy(etag_inline_, other.etag_inline_, etag_inline_len_);
    }
    other.fast_header_count_ = 0;
    other.fast_header_mask_ = 0;
    other.etag_inline_len_ = 0;
}

Response& Response::operator=(Response&& other) noexcept {
    if (this != &other) {
        status = other.status;
        content_type_kind_ = other.content_type_kind_;
        custom_content_type_ = std::move(other.custom_content_type_);
        fast_header_count_ = other.fast_header_count_;
        fast_header_mask_ = other.fast_header_mask_;
        etag_inline_len_ = other.etag_inline_len_;
        for (std::uint8_t i = 0; i < fast_header_count_; ++i) {
            fast_headers_[i].id = other.fast_headers_[i].id;
            fast_headers_[i].len = other.fast_headers_[i].len;
            if (other.fast_headers_[i].len > 0) {
                std::memcpy(fast_headers_[i].val, other.fast_headers_[i].val, other.fast_headers_[i].len);
            }
        }
        if (etag_inline_len_ > 0) {
            std::memcpy(etag_inline_, other.etag_inline_, etag_inline_len_);
        }
        other.fast_header_count_ = 0;
        other.fast_header_mask_ = 0;
        other.etag_inline_len_ = 0;
        headers = std::move(other.headers);
        lifetime_guard = std::move(other.lifetime_guard);
        rcu_pin = std::move(other.rcu_pin);
        shared_body = other.shared_body;
        precompressed_gzip_body = other.precompressed_gzip_body;
        owned_body = std::move(other.owned_body);
        allow_dynamic_gzip = other.allow_dynamic_gzip;
        worker_lane = other.worker_lane;
        use_static_security_headers = other.use_static_security_headers;
        deferred_registration = std::move(other.deferred_registration);
        deferred_work = std::move(other.deferred_work);
        sendfile_fd = std::move(other.sendfile_fd);
        sendfile_offset = other.sendfile_offset;
        sendfile_length = other.sendfile_length;
        sendfile_burst_bytes = other.sendfile_burst_bytes;
        sendfile_pace_bytes_per_sec = other.sendfile_pace_bytes_per_sec;
        sendfile_still_valid = std::move(other.sendfile_still_valid);
    }
    return *this;
}

Response::Response(const Response& other)
    : status(other.status),
      content_type_kind_(other.content_type_kind_),
      custom_content_type_(other.custom_content_type_),
      fast_header_count_(other.fast_header_count_),
      fast_header_mask_(other.fast_header_mask_),
      etag_inline_len_(other.etag_inline_len_),
      headers(other.headers),
      lifetime_guard(other.lifetime_guard ? other.lifetime_guard : other.rcu_pin.clone_shared()),
      shared_body(other.shared_body),
      precompressed_gzip_body(other.precompressed_gzip_body),
      owned_body(other.owned_body),
      allow_dynamic_gzip(other.allow_dynamic_gzip),
      worker_lane(other.worker_lane),
      use_static_security_headers(other.use_static_security_headers),
      deferred_registration(other.deferred_registration),
      deferred_work(other.deferred_work),
      sendfile_fd(other.sendfile_fd.valid() ? other.sendfile_fd.duplicate() : sys::FileFd{}),
      sendfile_offset(other.sendfile_offset),
      sendfile_length(other.sendfile_length),
      sendfile_burst_bytes(other.sendfile_burst_bytes),
      sendfile_pace_bytes_per_sec(other.sendfile_pace_bytes_per_sec),
      sendfile_still_valid(other.sendfile_still_valid) {
    for (std::uint8_t i = 0; i < fast_header_count_; ++i) {
        fast_headers_[i].id = other.fast_headers_[i].id;
        fast_headers_[i].len = other.fast_headers_[i].len;
        if (other.fast_headers_[i].len > 0) {
            std::memcpy(fast_headers_[i].val, other.fast_headers_[i].val, other.fast_headers_[i].len);
        }
    }
    if (etag_inline_len_ > 0) {
        std::memcpy(etag_inline_, other.etag_inline_, etag_inline_len_);
    }
}

Response& Response::operator=(const Response& other) {
    if (this != &other) {
        Response tmp(other);
        *this = std::move(tmp);
    }
    return *this;
}

void Response::set_no_store() {
    set_header("Cache-Control", "no-store");
}

Response Response::aeds_owned(std::vector<std::uint8_t> frame, int status_code) {
    Response r;
    r.status = status_code;
    r.owned_body = std::move(frame);
    return r;
}

Response Response::aeds_shared(std::shared_ptr<const void> guard, std::span<const std::uint8_t> frame, int status_code) {
    Response r;
    r.status = status_code;
    r.lifetime_guard = std::move(guard);
    r.shared_body = frame;
    return r;
}

Response Response::aeds_shared_pinned(RcuBorrowPin pin, std::span<const std::uint8_t> frame, int status_code) {
    Response r;
    r.status = status_code;
    r.rcu_pin = std::move(pin);
    r.shared_body = frame;
    return r;
}

Response Response::aeds_shared_gz(
    std::shared_ptr<const void> guard,
    std::span<const std::uint8_t> frame,
    std::span<const std::uint8_t> gzip_frame,
    int status_code) {
    Response r;
    r.status = status_code;
    r.lifetime_guard = std::move(guard);
    r.shared_body = frame;
    r.precompressed_gzip_body = gzip_frame;
    return r;
}

Response Response::aeds_shared_gz_pinned(
    RcuBorrowPin pin,
    std::span<const std::uint8_t> frame,
    std::span<const std::uint8_t> gzip_frame,
    int status_code) {
    Response r;
    r.status = status_code;
    r.rcu_pin = std::move(pin);
    r.shared_body = frame;
    r.precompressed_gzip_body = gzip_frame;
    return r;
}

Response Response::aeds_empty_success() {
    return aeds_shared({}, wire::Aeds::empty_success_frame_view(), 200);
}

Response Response::aeds_error(int status_code, std::string_view message, std::string_view details, std::string_view trace_id) {
    auto r = aeds_owned(wire::Aeds::encode_error(status_code, message, details, trace_id), status_code);
    r.set_no_store();
    return r;
}

Response Response::text(std::string body_text, int status_code, std::string_view media_type) {
    Response r;
    r.status = status_code;
    r.set_content_type(media_type);
    r.owned_body.adopt(std::move(body_text));
    return r;
}

Response Response::html_shared(std::shared_ptr<const void> guard, std::span<const std::uint8_t> html_utf8, int status_code) {
    Response r;
    r.status = status_code;
    r.content_type_kind_ = ContentTypeKind::Html;
    r.lifetime_guard = std::move(guard);
    r.shared_body = html_utf8;
    return r;
}

Response Response::html_shared_pinned(RcuBorrowPin pin, std::span<const std::uint8_t> html_utf8, int status_code) {
    Response r;
    r.status = status_code;
    r.content_type_kind_ = ContentTypeKind::Html;
    r.rcu_pin = std::move(pin);
    r.shared_body = html_utf8;
    return r;
}

Response Response::html_shared_gz(
    std::shared_ptr<const void> guard,
    std::span<const std::uint8_t> html_utf8,
    std::span<const std::uint8_t> gzip_html,
    int status_code) {
    Response r;
    r.status = status_code;
    r.content_type_kind_ = ContentTypeKind::Html;
    r.lifetime_guard = std::move(guard);
    r.shared_body = html_utf8;
    r.precompressed_gzip_body = gzip_html;
    return r;
}

Response Response::html_shared_gz_pinned(
    RcuBorrowPin pin,
    std::span<const std::uint8_t> html_utf8,
    std::span<const std::uint8_t> gzip_html,
    int status_code) {
    Response r;
    r.status = status_code;
    r.content_type_kind_ = ContentTypeKind::Html;
    r.rcu_pin = std::move(pin);
    r.shared_body = html_utf8;
    r.precompressed_gzip_body = gzip_html;
    return r;
}

Response Response::bytes_owned(OwnedBody data, std::string_view media_type, int status_code) {
    Response r;
    r.status = status_code;
    r.set_content_type(media_type);
    r.owned_body = std::move(data);
    return r;
}

std::shared_ptr<const std::vector<std::uint8_t>> WebSocketConnection::encode_binary_frame(std::span<const std::uint8_t> payload) {
    auto frm = std::make_shared<std::vector<std::uint8_t>>();
    frm->reserve(10 + payload.size());
    frm->push_back(0x82u);
    if (payload.size() < 126) {
        frm->push_back(static_cast<std::uint8_t>(payload.size()));
    } else if (payload.size() <= 0xFFFFu) {
        frm->push_back(126);
        std::uint8_t len2[2];
        write_u16_be(len2, static_cast<std::uint16_t>(payload.size()));
        frm->insert(frm->end(), len2, len2 + 2);
    } else {
        frm->push_back(127);
        std::uint8_t len8[8];
        write_u64_be(len8, static_cast<std::uint64_t>(payload.size()));
        frm->insert(frm->end(), len8, len8 + 8);
    }
    if (!payload.empty()) {
        frm->insert(frm->end(), payload.begin(), payload.end());
    }
    return frm;
}

// =============================================================================
// Compiled O(1) Static-Hash + Segment Radix Trie Router (zero heap alloc per match)
// =============================================================================
namespace {

using TransparentStrHash = TransparentStringHash;

enum class RouteParamConstraint : std::uint8_t { Any = 0, Int32 = 1, Int64 = 2, Guid = 3 };

struct RouteSegSpec {
    bool is_param = false;
    std::string literal;
    std::string prefix;
    std::string param_name;
    std::string suffix;
    RouteParamConstraint constraint = RouteParamConstraint::Any;
    int specificity = 0;

    bool same_pattern(const RouteSegSpec& o) const noexcept {
        return is_param == o.is_param && literal == o.literal && prefix == o.prefix &&
               param_name == o.param_name && suffix == o.suffix && constraint == o.constraint;
    }
};

constexpr std::size_t kMaxRouteSegments = 16;

inline std::size_t split_path_segments_stack(std::string_view path, std::array<std::string_view, kMaxRouteSegments>& out) noexcept {
    const char* p = path.data();
    const char* const end = p + path.size();
    std::size_t count = 0;
    while (p < end) {
        while (p < end && *p == '/') ++p;
        if (p >= end) break;
        if (count >= kMaxRouteSegments) [[unlikely]] return kMaxRouteSegments + 1;
        const char* start = p;
        while (p < end && *p != '/') ++p;
        out[count++] = std::string_view(start, static_cast<std::size_t>(p - start));
    }
    return count;
}

RouteSegSpec parse_seg_spec(std::string_view raw) {
    RouteSegSpec spec;
    auto lb = raw.find('{');
    auto rb = raw.find('}', lb == std::string_view::npos ? 0 : lb);
    if (lb == std::string_view::npos || rb == std::string_view::npos) {
        spec.is_param = false;
        spec.literal = std::string(raw);
        spec.specificity = 10;
        return spec;
    }
    spec.is_param = true;
    spec.prefix = std::string(raw.substr(0, lb));
    spec.suffix = std::string(raw.substr(rb + 1));
    spec.specificity = (!spec.prefix.empty() || !spec.suffix.empty()) ? 3 : 1;
    std::string_view inside = raw.substr(lb + 1, rb - lb - 1);
    if (auto col = inside.find(':'); col != std::string_view::npos) {
        spec.param_name = std::string(inside.substr(0, col));
        std::string_view c = inside.substr(col + 1);
        if (c == "int") { spec.constraint = RouteParamConstraint::Int32; spec.specificity += 1; }
        else if (c == "long") { spec.constraint = RouteParamConstraint::Int64; spec.specificity += 1; }
        else if (c == "guid") { spec.constraint = RouteParamConstraint::Guid; spec.specificity += 1; }
    } else {
        spec.param_name = std::string(inside);
    }
    return spec;
}

[[nodiscard]] inline bool validate_int32_sv(std::string_view sv) noexcept {
    const std::size_t n = sv.size();
    if (n == 0) return false;
    if (n <= 9 && sv[0] != '-') [[likely]] {
        for (std::size_t i = 0; i < n; ++i) {
            if (static_cast<unsigned char>(sv[i] - '0') > 9u) return false;
        }
        return true;
    }
    std::int32_t v = 0;
    auto [p, ec] = std::from_chars(sv.data(), sv.data() + n, v);
    return ec == std::errc{} && p == sv.data() + n;
}

[[nodiscard]] inline bool validate_int64_sv(std::string_view sv) noexcept {
    const std::size_t n = sv.size();
    if (n == 0) return false;
    if (n <= 18 && sv[0] != '-') [[likely]] {
        for (std::size_t i = 0; i < n; ++i) {
            if (static_cast<unsigned char>(sv[i] - '0') > 9u) return false;
        }
        return true;
    }
    std::int64_t v = 0;
    auto [p, ec] = std::from_chars(sv.data(), sv.data() + n, v);
    return ec == std::errc{} && p == sv.data() + n;
}

[[nodiscard]] inline bool url_decode_noexcept_check_and_buf(
    std::string_view encoded,
    std::span<char> dst,
    std::size_t& out_len) noexcept {
    auto hex = [](char c) noexcept -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    out_len = 0;
    const bool fit = encoded.size() <= dst.size();
    // Streaming RFC 3629 UTF-8 state when input exceeds stack buffer
    std::uint8_t utf8_buf[4]{};
    std::size_t utf8_have = 0;
    std::size_t utf8_need = 0;

    for (std::size_t i = 0; i < encoded.size(); ++i) {
        char c = encoded[i];
        char decoded = c;
        if (c == '%') {
            if (i + 2 >= encoded.size()) return false;
            int hi = hex(encoded[i + 1]);
            int lo = hex(encoded[i + 2]);
            if (hi < 0 || lo < 0) return false;
            decoded = static_cast<char>((hi << 4) | lo);
            i += 2;
        }
        if (decoded == '\0') return false;
        if (fit) {
            dst[out_len++] = decoded;
        } else {
            ++out_len;
            const auto b = static_cast<std::uint8_t>(decoded);
            if (utf8_need == 0) {
                if (b < 0x80) continue;
                if (b >= 0xC2 && b <= 0xDF) { utf8_buf[0] = b; utf8_have = 1; utf8_need = 2; }
                else if (b >= 0xE0 && b <= 0xEF) { utf8_buf[0] = b; utf8_have = 1; utf8_need = 3; }
                else if (b >= 0xF0 && b <= 0xF4) { utf8_buf[0] = b; utf8_have = 1; utf8_need = 4; }
                else return false;
            } else {
                if ((b & 0xC0) != 0x80) return false;
                utf8_buf[utf8_have++] = b;
                if (utf8_have == utf8_need) {
                    if (!is_valid_utf8(std::span<const std::uint8_t>(utf8_buf, utf8_need))) return false;
                    utf8_have = 0;
                    utf8_need = 0;
                }
            }
        }
    }
    if (fit) {
        return out_len > 0 && is_valid_utf8(std::string_view(dst.data(), out_len));
    }
    return out_len > 0 && utf8_need == 0;
}

[[nodiscard]] inline bool eq_bytes_fast(const char* a, const char* b, std::size_t n) noexcept {
    if (n >= 16) {
        if (n <= 32) [[likely]] {
            std::uint64_t a0, b0, a1, b1, a2, b2, a3, b3;
            std::memcpy(&a0, a, 8);
            std::memcpy(&b0, b, 8);
            std::memcpy(&a1, a + 8, 8);
            std::memcpy(&b1, b + 8, 8);
            std::memcpy(&a2, a + n - 16, 8);
            std::memcpy(&b2, b + n - 16, 8);
            std::memcpy(&a3, a + n - 8, 8);
            std::memcpy(&b3, b + n - 8, 8);
            return ((a0 ^ b0) | (a1 ^ b1) | (a2 ^ b2) | (a3 ^ b3)) == 0;
        }
        return std::memcmp(a, b, n) == 0;
    }
    if (n >= 8) {
        std::uint64_t a0, b0, a1, b1;
        std::memcpy(&a0, a, 8);
        std::memcpy(&b0, b, 8);
        std::memcpy(&a1, a + n - 8, 8);
        std::memcpy(&b1, b + n - 8, 8);
        return ((a0 ^ b0) | (a1 ^ b1)) == 0;
    }
    if (n >= 4) {
        std::uint32_t a0, b0, a1, b1;
        std::memcpy(&a0, a, 4);
        std::memcpy(&b0, b, 4);
        std::memcpy(&a1, a + n - 4, 4);
        std::memcpy(&b1, b + n - 4, 4);
        return ((a0 ^ b0) | (a1 ^ b1)) == 0;
    }
    if (n >= 2) {
        std::uint16_t a0, b0;
        std::memcpy(&a0, a, 2);
        std::memcpy(&b0, b, 2);
        return a0 == b0 && a[n - 1] == b[n - 1];
    }
    return n == 0 || a[0] == b[0];
}

[[nodiscard]] inline const char* find_last_slash_fast(const char* p0, std::size_t len) noexcept {
    // Caller guarantees len >= 2, p0[0] == '/', p0[len - 1] != '/'.
    const char* cur = p0 + len - 1;
    if (len >= 9) [[likely]] {
        constexpr std::uint64_t kSlashMask = 0x2F2F2F2F2F2F2F2FULL;
        while (cur - p0 >= 8) {
            std::uint64_t w;
            std::memcpy(&w, cur - 8, 8);
            const std::uint64_t x = w ^ kSlashMask;
            const std::uint64_t hits = (x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL;
            if (hits != 0) [[likely]] {
                if constexpr (std::endian::native == std::endian::little) {
                    return (cur - 1) - (static_cast<std::size_t>(std::countl_zero(hits)) >> 3);
                } else {
                    return (cur - 1) - (static_cast<std::size_t>(std::countr_zero(hits)) >> 3);
                }
            }
            cur -= 8;
        }
    }
    while (cur > p0 && *cur != '/') --cur;
    return cur;
}

[[nodiscard]] inline bool has_percent_fast(const char* p, std::size_t n) noexcept {
    if (n > 32) [[unlikely]] return std::memchr(p, '%', n) != nullptr;
    for (std::size_t i = 0; i < n; ++i) {
        if (p[i] == '%') [[unlikely]] return true;
    }
    return false;
}

// Returns 1 on direct match (no % decoding needed), 0 on definite mismatch, -1 if % decoding is required.
[[nodiscard]] inline int match_segment_direct(
    const RouteSegSpec& spec,
    std::string_view actual,
    std::string_view& out_mid) noexcept {
    if (!spec.is_param) {
        return (actual.size() == spec.literal.size() &&
                eq_bytes_fast(actual.data(), spec.literal.data(), actual.size())) ? 1 : 0;
    }
    const std::size_t pre_len = spec.prefix.size();
    const std::size_t suf_len = spec.suffix.size();
    if (actual.size() <= pre_len + suf_len) return 0;
    if (pre_len > 0 && !eq_bytes_fast(actual.data(), spec.prefix.data(), pre_len)) return 0;
    if (suf_len > 0 && !eq_bytes_fast(actual.data() + actual.size() - suf_len, spec.suffix.data(), suf_len)) return 0;

    const std::string_view mid = actual.substr(pre_len, actual.size() - pre_len - suf_len);
    out_mid = mid;
    if (spec.constraint == RouteParamConstraint::Int32) {
        if (validate_int32_sv(mid)) [[likely]] return 1;
        return has_percent_fast(mid.data(), mid.size()) ? -1 : 0;
    }
    if (spec.constraint == RouteParamConstraint::Int64) {
        if (validate_int64_sv(mid)) [[likely]] return 1;
        return has_percent_fast(mid.data(), mid.size()) ? -1 : 0;
    }
    if (spec.constraint == RouteParamConstraint::Guid) {
        if (Uuid::parse(mid).has_value()) [[likely]] return 1;
        return has_percent_fast(mid.data(), mid.size()) ? -1 : 0;
    }
    return has_percent_fast(mid.data(), mid.size()) ? -1 : 1;
}

[[nodiscard]] inline bool match_segment_noexcept(
    const RouteSegSpec& spec,
    std::string_view actual) noexcept {
    std::string_view mid;
    const int d = match_segment_direct(spec, actual, mid);
    if (d >= 0) [[likely]] return d == 1;

    std::array<char, 1024> stack_buf;
    std::size_t dec_len = 0;
    if (!url_decode_noexcept_check_and_buf(mid, stack_buf, dec_len)) return false;
    if (mid.size() > stack_buf.size()) {
        return spec.constraint == RouteParamConstraint::Any;
    }
    const std::string_view val_sv(stack_buf.data(), dec_len);
    if (spec.constraint == RouteParamConstraint::Int32) return validate_int32_sv(val_sv);
    if (spec.constraint == RouteParamConstraint::Int64) return validate_int64_sv(val_sv);
    if (spec.constraint == RouteParamConstraint::Guid) return Uuid::parse(val_sv).has_value();
    return true;
}

[[nodiscard]] inline bool match_segment_decoded_slow(
    const RouteSegSpec& spec,
    std::string_view mid,
    std::string_view* out_view,
    std::string* decoded_out) {
    auto decoded = url_decode(mid, false);
    if (!decoded || decoded->empty()) return false;
    const std::string_view val_sv = *decoded;
    if (spec.constraint == RouteParamConstraint::Int32) {
        if (!validate_int32_sv(val_sv)) return false;
    } else if (spec.constraint == RouteParamConstraint::Int64) {
        if (!validate_int64_sv(val_sv)) return false;
    } else if (spec.constraint == RouteParamConstraint::Guid) {
        if (!Uuid::parse(val_sv).has_value()) return false;
    }
    if (decoded_out) {
        *decoded_out = std::move(*decoded);
        if (out_view) *out_view = *decoded_out;
    }
    return true;
}

void collect_allowed(const std::array<bool, 7>& present, Router::AllowedMethods& out) noexcept {
    for (std::size_t m = 0; m < 7; ++m) {
        if (present[m]) {
            const auto mm = static_cast<Method>(m);
            bool seen = false;
            for (std::size_t i = 0; i < out.size(); ++i) {
                if (out[i] == mm) { seen = true; break; }
            }
            if (!seen) out.push_back(mm);
        }
    }
}

} // namespace

struct Router::CompiledWsRoute {
    std::string exact_path;
    bool has_params = false;
    std::vector<RouteSegSpec> segs;
    WebSocketHandler handler;
    bool admin_only = false;
};

struct Router::Node {
    struct MethodEntry {
        bool present = false;
        RouteHandler handler;
        RouteMetadata meta{};
    };
    struct EndpointLeaf {
        std::array<MethodEntry, 7> methods{};
        bool any_method = false;
    };
    struct TrieNode {
        struct LitChild {
            std::string literal;
            std::uint16_t len = 0;
            char first_ch = 0;
            std::unique_ptr<TrieNode> child;
        };
        struct ParamChild {
            RouteSegSpec spec;
            std::unique_ptr<TrieNode> child;
        };
        std::vector<LitChild> literal_children;
        std::vector<ParamChild> param_children;
        std::unique_ptr<EndpointLeaf> leaf;

        EndpointLeaf& ensure_leaf() {
            if (!leaf) leaf = std::make_unique<EndpointLeaf>();
            return *leaf;
        }

        [[nodiscard]] inline TrieNode* find_literal(std::string_view seg) const noexcept {
            const std::size_t n = seg.size();
            if (n == 0) return nullptr;
            const char f = seg[0];
            for (const auto& lc : literal_children) {
                if (lc.len == n && lc.first_ch == f && eq_bytes_fast(lc.literal.data(), seg.data(), n)) {
                    return lc.child.get();
                }
            }
            return nullptr;
        }
    };

    struct ExactSlot {
        std::size_t hash = 0;
        std::string path;
        EndpointLeaf leaf;
        bool occupied = false;
    };
    std::vector<ExactSlot> exact_slots;
    std::size_t exact_mask = 0;
    std::size_t exact_count = 0;
    std::uint64_t exact_len_mask = 0;

    // O(1) direct jump table for canonical single-tail-param routes whose strict ancestors have no param children.
    // Stores direct spec + leaf pointers to eliminate 2-hop pc->child->leaf pointer chasing on every request.
    struct TailSlot {
        std::size_t hash = 0;
        std::string prefix;
        const RouteSegSpec* spec = nullptr;
        const EndpointLeaf* leaf = nullptr;
        bool occupied = false;
    };
    std::vector<TailSlot> tail_slots;
    std::size_t tail_mask = 0;
    std::size_t tail_count = 0;
    std::uint64_t tail_len_mask = 0;

    [[nodiscard]] inline const TailSlot* find_tail_slot(std::string_view prefix) const noexcept {
        const std::size_t bit = prefix.size() < 63 ? prefix.size() : 63;
        if (((tail_len_mask >> bit) & 1ULL) == 0ULL) return nullptr;
        const std::size_t h = TransparentStrHash{}(prefix);
        std::size_t idx = h & tail_mask;
        while (true) {
            const auto& sl = tail_slots[idx];
            if (!sl.occupied) return nullptr;
            if (sl.hash == h && sl.prefix.size() == prefix.size() &&
                eq_bytes_fast(sl.prefix.data(), prefix.data(), prefix.size())) {
                return &sl;
            }
            idx = (idx + 1) & tail_mask;
        }
    }

    void emplace_tail_prefix(std::string_view prefix, const RouteSegSpec* spec, const EndpointLeaf* leaf) {
        if (tail_slots.empty() || (tail_count + 1) * 2 >= tail_slots.size()) {
            const std::size_t new_cap = tail_slots.empty() ? 64 : (tail_slots.size() * 2);
            std::vector<TailSlot> next(new_cap);
            const std::size_t nmask = new_cap - 1;
            for (auto& sl : tail_slots) {
                if (!sl.occupied) continue;
                std::size_t ni = sl.hash & nmask;
                while (next[ni].occupied) ni = (ni + 1) & nmask;
                next[ni] = std::move(sl);
            }
            tail_slots = std::move(next);
            tail_mask = nmask;
        }
        const std::size_t h = TransparentStrHash{}(prefix);
        std::size_t idx = h & tail_mask;
        while (tail_slots[idx].occupied) {
            if (tail_slots[idx].hash == h && tail_slots[idx].prefix == prefix) {
                tail_slots[idx].spec = spec;
                tail_slots[idx].leaf = leaf;
                return;
            }
            idx = (idx + 1) & tail_mask;
        }
        auto& dst = tail_slots[idx];
        dst.hash = h;
        dst.prefix.assign(prefix.data(), prefix.size());
        dst.spec = spec;
        dst.leaf = leaf;
        dst.occupied = true;
        ++tail_count;
        tail_len_mask |= (1ULL << (prefix.size() < 63 ? prefix.size() : 63));
    }

    void rebuild_tail_index() {
        tail_slots.clear();
        tail_mask = 0;
        tail_count = 0;
        tail_len_mask = 0;
        std::string prefix;
        auto walk = [&](auto&& self, const TrieNode& node) -> void {
            if (!node.param_children.empty()) {
                if (node.literal_children.empty() && node.param_children.size() == 1) {
                    const auto& pc = node.param_children[0];
                    if (pc.child && pc.child->leaf && pc.child->leaf->any_method) {
                        emplace_tail_prefix(prefix, &pc.spec, pc.child->leaf.get());
                    }
                }
                // Stop descending once any ancestor has param_children (preserves backtracking semantics).
                return;
            }
            for (const auto& lc : node.literal_children) {
                const std::size_t saved = prefix.size();
                prefix.push_back('/');
                prefix.append(lc.literal);
                self(self, *lc.child);
                prefix.resize(saved);
            }
        };
        walk(walk, trie_root);
    }

    [[nodiscard]] inline const EndpointLeaf* find_exact(std::string_view path) const noexcept {
        const std::size_t bit = path.size() < 63 ? path.size() : 63;
        if (((exact_len_mask >> bit) & 1ULL) == 0ULL) return nullptr;
        const std::size_t h = TransparentStrHash{}(path);
        std::size_t idx = h & exact_mask;
        while (true) {
            const auto& sl = exact_slots[idx];
            if (!sl.occupied) return nullptr;
            if (sl.hash == h && sl.path.size() == path.size() &&
                eq_bytes_fast(sl.path.data(), path.data(), path.size())) {
                return &sl.leaf;
            }
            idx = (idx + 1) & exact_mask;
        }
    }

    EndpointLeaf& emplace_exact(std::string_view path) {
        if (exact_slots.empty() || (exact_count + 1) * 2 >= exact_slots.size()) {
            const std::size_t new_cap = exact_slots.empty() ? 64 : (exact_slots.size() * 2);
            std::vector<ExactSlot> next(new_cap);
            const std::size_t nmask = new_cap - 1;
            for (auto& sl : exact_slots) {
                if (!sl.occupied) continue;
                std::size_t ni = sl.hash & nmask;
                while (next[ni].occupied) ni = (ni + 1) & nmask;
                next[ni] = std::move(sl);
            }
            exact_slots = std::move(next);
            exact_mask = nmask;
        }
        const std::size_t h = TransparentStrHash{}(path);
        std::size_t idx = h & exact_mask;
        while (exact_slots[idx].occupied) {
            if (exact_slots[idx].hash == h && exact_slots[idx].path == path) {
                return exact_slots[idx].leaf;
            }
            idx = (idx + 1) & exact_mask;
        }
        auto& dst = exact_slots[idx];
        dst.hash = h;
        dst.path.assign(path.data(), path.size());
        dst.occupied = true;
        ++exact_count;
        exact_len_mask |= (1ULL << (path.size() < 63 ? path.size() : 63));
        return dst.leaf;
    }

    TrieNode trie_root;
};

Router::Router() : root_(std::make_unique<Node>()) {}
Router::~Router() = default;

void Router::add(Method method, std::string_view pattern, RouteHandler handler, RouteMetadata meta) {
    const std::size_t m_idx = static_cast<std::size_t>(method);
    if (m_idx >= 7) return;

    std::array<std::string_view, kMaxRouteSegments> segs{};
    std::size_t nseg = split_path_segments_stack(pattern, segs);
    if (nseg > kMaxRouteSegments) return;

    bool has_param = false;
    std::vector<RouteSegSpec> specs;
    specs.reserve(nseg);
    for (std::size_t i = 0; i < nseg; ++i) {
        auto sp = parse_seg_spec(segs[i]);
        if (sp.is_param) has_param = true;
        specs.push_back(std::move(sp));
    }

    Node::TrieNode* cur = &root_->trie_root;
    for (const auto& sp : specs) {
        if (!sp.is_param) {
            if (Node::TrieNode* found = cur->find_literal(sp.literal)) {
                cur = found;
            } else {
                auto nxt = std::make_unique<Node::TrieNode>();
                auto* ptr = nxt.get();
                cur->literal_children.push_back(Node::TrieNode::LitChild{
                    sp.literal,
                    static_cast<std::uint16_t>(sp.literal.size()),
                    sp.literal.empty() ? '\0' : sp.literal[0],
                    std::move(nxt),
                });
                cur = ptr;
            }
        } else {
            Node::TrieNode* found = nullptr;
            for (auto& pc : cur->param_children) {
                if (pc.spec.same_pattern(sp)) {
                    found = pc.child.get();
                    break;
                }
            }
            if (!found) {
                auto nxt = std::make_unique<Node::TrieNode>();
                found = nxt.get();
                cur->param_children.push_back(Node::TrieNode::ParamChild{sp, std::move(nxt)});
                std::stable_sort(cur->param_children.begin(), cur->param_children.end(),
                                 [](const auto& a, const auto& b) {
                                     return a.spec.specificity > b.spec.specificity;
                                 });
            }
            cur = found;
        }
    }

    if (!has_param) {
        std::string canonical = "/";
        for (std::size_t i = 0; i < nseg; ++i) {
            if (i > 0) canonical.push_back('/');
            canonical.append(segs[i]);
        }
        auto& exact_leaf = root_->emplace_exact(canonical);
        exact_leaf.any_method = true;
        exact_leaf.methods[m_idx] = Node::MethodEntry{true, handler, meta};
    }

    auto& cur_leaf = cur->ensure_leaf();
    cur_leaf.any_method = true;
    cur_leaf.methods[m_idx] = Node::MethodEntry{true, std::move(handler), meta};
    root_->rebuild_tail_index();
}

void Router::add_methods(std::span<const Method> methods, std::string_view pattern, RouteHandler handler, RouteMetadata meta) {
    for (Method m : methods) add(m, pattern, handler, meta);
}

void Router::add_websocket(std::string_view exact_path, WebSocketHandler ws_handler, bool admin_only_origin) {
    CompiledWsRoute r;
    r.exact_path = std::string(exact_path);
    r.handler = std::move(ws_handler);
    r.admin_only = admin_only_origin;
    std::array<std::string_view, kMaxRouteSegments> segs{};
    std::size_t n = split_path_segments_stack(exact_path, segs);
    if (n <= kMaxRouteSegments) {
        r.segs.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            auto sp = parse_seg_spec(segs[i]);
            if (sp.is_param) r.has_params = true;
            r.segs.push_back(std::move(sp));
        }
    }
    ws_routes_.push_back(std::move(r));
}

void Router::add_static_get(std::string_view exact_path, RouteHandler handler) {
    // Override only the GET/HEAD lookup and preserve fallback handling of other methods.
    auto& entry = root_->emplace_exact(exact_path).methods[static_cast<std::size_t>(Method::Get)];
    entry = Node::MethodEntry{true, std::move(handler), {RatePolicy::None, false, false, true}};
}

void Router::set_fallback(RouteHandler fallback_handler, RouteMetadata meta) {
    fallback_ = std::move(fallback_handler);
    fallback_meta_ = meta;
}

Router::MatchResult Router::match(
    Method method,
    std::string_view path,
    std::vector<std::pair<std::string, std::string>>& out_params) const {
    MatchResult res{};
    const std::size_t m_idx = static_cast<std::size_t>(method);

    if (const auto* leaf = root_->find_exact(path)) {
        if (!out_params.empty()) out_params.clear();
        if (m_idx < 7 && leaf->methods[m_idx].present) [[likely]] {
            res.handler = &leaf->methods[m_idx].handler;
            res.meta = leaf->methods[m_idx].meta;
            return res;
        }
        if (method == Method::Head && leaf->methods[static_cast<std::size_t>(Method::Get)].present) {
            res.handler = &leaf->methods[static_cast<std::size_t>(Method::Get)].handler;
            res.meta = leaf->methods[static_cast<std::size_t>(Method::Get)].meta;
            return res;
        }
    }

    // O(1) direct jump for canonical single-tail-param routes (e.g. /api/binary/article/{id:int}.aeds).
    if (root_->tail_len_mask != 0 && path.size() >= 2 && path.front() == '/' && path.back() != '/') [[likely]] {
        const char* const p0 = path.data();
        const char* const slash = find_last_slash_fast(p0, path.size());
        const std::string_view prefix(p0, static_cast<std::size_t>(slash - p0));
        if (const auto* sl = root_->find_tail_slot(prefix)) [[likely]] {
            const auto& leaf = *sl->leaf;
            if (m_idx < 7 && leaf.methods[m_idx].present) [[likely]] {
                const std::string_view last_seg(slash + 1, static_cast<std::size_t>((p0 + path.size()) - (slash + 1)));
                std::string_view val_sv;
                if (match_segment_direct(*sl->spec, last_seg, val_sv) == 1) [[likely]] {
                    if (out_params.size() == 1) [[likely]] {
                        out_params[0].first.assign(sl->spec->param_name);
                        out_params[0].second.assign(val_sv);
                    } else {
                        if (!out_params.empty()) out_params.clear();
                        out_params.emplace_back(
                            std::piecewise_construct,
                            std::forward_as_tuple(sl->spec->param_name),
                            std::forward_as_tuple(val_sv));
                    }
                    res.handler = &leaf.methods[m_idx].handler;
                    res.meta = leaf.methods[m_idx].meta;
                    return res;
                }
            }
        }
    }

    if (!out_params.empty()) out_params.clear();

    const char* p = path.data();
    const char* const end = p + path.size();
    while (p < end && *p == '/') ++p;

    const Node::TrieNode* start_node = &root_->trie_root;
    std::size_t start_depth = 0;

    // Inline segment-walking prefix fast path (zero array pre-split, zero backtracking setup)
    while (p < end && start_node->param_children.empty()) {
        if (start_depth >= kMaxRouteSegments) [[unlikely]] return res;
        const char* seg_start = p;
        while (p < end && *p != '/') ++p;
        const std::string_view seg(seg_start, static_cast<std::size_t>(p - seg_start));
        while (p < end && *p == '/') ++p;
        const Node::TrieNode* lit = start_node->find_literal(seg);
        if (!lit) {
            if (fallback_ && (method == Method::Get || method == Method::Head)) {
                std::size_t total_segs = start_depth + 1;
                const char* q = p;
                while (q < end) {
                    if (total_segs >= kMaxRouteSegments) return res;
                    ++total_segs;
                    while (q < end && *q != '/') ++q;
                    while (q < end && *q == '/') ++q;
                }
                res.handler = &fallback_;
                res.meta = fallback_meta_;
            }
            return res;
        }
        start_node = lit;
        ++start_depth;
    }

    // All segments consumed along literal-only prefix (e.g. non-canonical trailing/double slashes)
    if (p >= end) {
        if (start_node->leaf && start_node->leaf->any_method) {
            const auto& leaf = *start_node->leaf;
            if (m_idx < 7 && leaf.methods[m_idx].present) [[likely]] {
                res.handler = &leaf.methods[m_idx].handler;
                res.meta = leaf.methods[m_idx].meta;
                return res;
            }
            if (method == Method::Head && leaf.methods[static_cast<std::size_t>(Method::Get)].present) {
                res.handler = &leaf.methods[static_cast<std::size_t>(Method::Get)].handler;
                res.meta = leaf.methods[static_cast<std::size_t>(Method::Get)].meta;
                return res;
            }
            std::array<bool, 7> present{};
            for (std::size_t m = 0; m < 7; ++m) present[m] = leaf.methods[m].present;
            res.path_matched_other_method = true;
            collect_allowed(present, res.allowed_methods);
            return res;
        }
        if (fallback_ && (method == Method::Get || method == Method::Head)) {
            res.handler = &fallback_;
            res.meta = fallback_meta_;
        }
        return res;
    }

    // Single-parameter leaf fast path (e.g. /api/binary/article/{id:int}.aeds): zero segs[] fill, zero DFS
    if (start_node->literal_children.empty() && start_node->param_children.size() == 1) [[likely]] {
        const char* seg_start = p;
        const char* q = p;
        while (q < end && *q != '/') ++q;
        const std::string_view last_seg(seg_start, static_cast<std::size_t>(q - seg_start));
        while (q < end && *q == '/') ++q;
        if (q >= end && start_depth < kMaxRouteSegments) [[likely]] {
            const auto& pc = start_node->param_children[0];
            const Node::TrieNode& leaf_node = *pc.child;
            if (leaf_node.leaf && leaf_node.leaf->any_method && m_idx < 7 && leaf_node.leaf->methods[m_idx].present) [[likely]] {
                std::string_view val_sv;
                const int dm = match_segment_direct(pc.spec, last_seg, val_sv);
                if (dm == 1) [[likely]] {
                    out_params.emplace_back(
                        std::piecewise_construct,
                        std::forward_as_tuple(pc.spec.param_name),
                        std::forward_as_tuple(val_sv));
                    res.handler = &leaf_node.leaf->methods[m_idx].handler;
                    res.meta = leaf_node.leaf->methods[m_idx].meta;
                    return res;
                }
                if (dm < 0) [[unlikely]] {
                    std::string dec;
                    if (match_segment_decoded_slow(pc.spec, val_sv, &val_sv, &dec)) {
                        out_params.emplace_back(pc.spec.param_name, std::move(dec));
                        res.handler = &leaf_node.leaf->methods[m_idx].handler;
                        res.meta = leaf_node.leaf->methods[m_idx].meta;
                        return res;
                    }
                }
            }
        }
    }

    std::array<std::string_view, kMaxRouteSegments> segs;
    std::size_t rem_nseg = 0;
    const std::size_t max_rem = (start_depth < kMaxRouteSegments) ? (kMaxRouteSegments - start_depth) : 0;
    while (p < end) {
        if (rem_nseg >= max_rem) [[unlikely]] return res;
        const char* seg_start = p;
        while (p < end && *p != '/') ++p;
        segs[rem_nseg++] = std::string_view(seg_start, static_cast<std::size_t>(p - seg_start));
        while (p < end && *p == '/') ++p;
    }

    struct StackParam {
        std::string_view name;
        std::string_view val;
        int dec_idx;
    };

    std::vector<std::string> decoded_pool;
    StackParam cur_params[kMaxRouteSegments];
    std::size_t cur_n = 0;

    const Node::MethodEntry* best_entry = nullptr;
    const Node::MethodEntry* head_get = nullptr;
    StackParam head_params[kMaxRouteSegments];
    std::size_t head_n = 0;
    std::array<bool, 7> other_methods{};
    bool any_other = false;

    auto dfs = [&](auto&& self, const Node::TrieNode& node, std::size_t depth) -> bool {
        if (depth == rem_nseg) {
            if (!node.leaf || !node.leaf->any_method) return false;
            const auto& leaf = *node.leaf;
            if (m_idx < 7 && leaf.methods[m_idx].present) [[likely]] {
                best_entry = &leaf.methods[m_idx];
                return true;
            }
            if (method == Method::Head && !head_get &&
                leaf.methods[static_cast<std::size_t>(Method::Get)].present) {
                head_get = &leaf.methods[static_cast<std::size_t>(Method::Get)];
                head_n = cur_n;
                for (std::size_t k = 0; k < cur_n; ++k) head_params[k] = cur_params[k];
            }
            for (std::size_t m = 0; m < 7; ++m) {
                if (leaf.methods[m].present) {
                    other_methods[m] = true;
                    any_other = true;
                }
            }
            return false;
        }

        if (const Node::TrieNode* lit = node.find_literal(segs[depth])) {
            if (self(self, *lit, depth + 1)) return true;
        }

        for (const auto& pc : node.param_children) {
            std::string_view val_sv;
            int dec_idx = -1;
            const std::string_view seg = segs[depth];
            const int dm = match_segment_direct(pc.spec, seg, val_sv);
            if (dm == 0) continue;
            if (dm < 0) [[unlikely]] {
                std::string dec;
                if (!match_segment_decoded_slow(pc.spec, val_sv, &val_sv, &dec)) continue;
                dec_idx = static_cast<int>(decoded_pool.size());
                decoded_pool.push_back(std::move(dec));
                val_sv = decoded_pool.back();
            }
            cur_params[cur_n++] = StackParam{pc.spec.param_name, val_sv, dec_idx};
            if (self(self, *pc.child, depth + 1)) return true;
            --cur_n;
        }
        return false;
    };

    if (dfs(dfs, *start_node, 0) && best_entry) [[likely]] {
        for (std::size_t k = 0; k < cur_n; ++k) {
            const auto& sp = cur_params[k];
            if (sp.dec_idx >= 0) [[unlikely]] {
                out_params.emplace_back(std::string(sp.name), std::move(decoded_pool[static_cast<std::size_t>(sp.dec_idx)]));
            } else {
                out_params.emplace_back(
                    std::piecewise_construct,
                    std::forward_as_tuple(sp.name),
                    std::forward_as_tuple(sp.val));
            }
        }
        res.handler = &best_entry->handler;
        res.meta = best_entry->meta;
        return res;
    }
    if (head_get) {
        for (std::size_t k = 0; k < head_n; ++k) {
            const auto& sp = head_params[k];
            if (sp.dec_idx >= 0) [[unlikely]] {
                out_params.emplace_back(std::string(sp.name), std::move(decoded_pool[static_cast<std::size_t>(sp.dec_idx)]));
            } else {
                out_params.emplace_back(
                    std::piecewise_construct,
                    std::forward_as_tuple(sp.name),
                    std::forward_as_tuple(sp.val));
            }
        }
        res.handler = &head_get->handler;
        res.meta = head_get->meta;
        return res;
    }
    if (any_other) {
        res.path_matched_other_method = true;
        collect_allowed(other_methods, res.allowed_methods);
        return res;
    }
    if (fallback_ && (method == Method::Get || method == Method::Head)) {
        res.handler = &fallback_;
        res.meta = fallback_meta_;
    }
    return res;
}

bool Router::is_nonblocking_fast_path(Method method, std::string_view path) const noexcept {
    if (method != Method::Get && method != Method::Head) return false;
    const std::size_t m_idx = static_cast<std::size_t>(method);

    if (const auto* leaf = root_->find_exact(path)) {
        if (m_idx < 7 && leaf->methods[m_idx].present) return leaf->methods[m_idx].meta.nonblocking_fast_path;
        if (method == Method::Head && leaf->methods[static_cast<std::size_t>(Method::Get)].present) {
            return leaf->methods[static_cast<std::size_t>(Method::Get)].meta.nonblocking_fast_path;
        }
        return false;
    }

    if (root_->tail_len_mask != 0 && path.size() >= 2 && path.front() == '/' && path.back() != '/') [[likely]] {
        const char* const p0 = path.data();
        const char* const slash = find_last_slash_fast(p0, path.size());
        const std::string_view prefix(p0, static_cast<std::size_t>(slash - p0));
        if (const auto* sl = root_->find_tail_slot(prefix)) {
            const std::string_view last_seg(slash + 1, static_cast<std::size_t>((p0 + path.size()) - (slash + 1)));
            if (match_segment_noexcept(*sl->spec, last_seg)) {
                const auto& leaf = *sl->leaf;
                if (m_idx < 7 && leaf.methods[m_idx].present) return leaf.methods[m_idx].meta.nonblocking_fast_path;
                if (method == Method::Head && leaf.methods[static_cast<std::size_t>(Method::Get)].present) {
                    return leaf.methods[static_cast<std::size_t>(Method::Get)].meta.nonblocking_fast_path;
                }
                return false;
            }
        }
    }

    std::array<std::string_view, kMaxRouteSegments> segs{};
    const std::size_t nseg = split_path_segments_stack(path, segs);
    if (nseg > kMaxRouteSegments) return false;

    auto dfs = [&](auto&& self, const Node::TrieNode& node, std::size_t depth) noexcept -> int {
        if (depth == nseg) {
            if (!node.leaf || !node.leaf->any_method) return -1;
            const auto& leaf = *node.leaf;
            if (m_idx < 7 && leaf.methods[m_idx].present) {
                return leaf.methods[m_idx].meta.nonblocking_fast_path ? 1 : 0;
            }
            if (method == Method::Head && leaf.methods[static_cast<std::size_t>(Method::Get)].present) {
                return leaf.methods[static_cast<std::size_t>(Method::Get)].meta.nonblocking_fast_path ? 1 : 0;
            }
            return 0;
        }
        if (const Node::TrieNode* lit = node.find_literal(segs[depth])) {
            int r = self(self, *lit, depth + 1);
            if (r >= 0) return r;
        }
        for (const auto& pc : node.param_children) {
            if (!match_segment_noexcept(pc.spec, segs[depth])) continue;
            int r = self(self, *pc.child, depth + 1);
            if (r >= 0) return r;
        }
        return -1;
    };

    const int r = dfs(dfs, root_->trie_root, 0);
    return (r == 1) || (r < 0 && fallback_ && fallback_meta_.nonblocking_fast_path);
}

const WebSocketHandler* Router::match_websocket(std::string_view path, bool& out_admin_only) const noexcept {
    std::array<std::string_view, kMaxRouteSegments> actual_segs{};
    const std::size_t nseg = split_path_segments_stack(path, actual_segs);
    for (const auto& r : ws_routes_) {
        if (!r.has_params) {
            if (r.exact_path == path) {
                out_admin_only = r.admin_only;
                return &r.handler;
            }
            continue;
        }
        if (r.segs.size() == nseg) {
            bool ok = true;
            for (std::size_t i = 0; i < nseg; ++i) {
                if (!match_segment_noexcept(r.segs[i], actual_segs[i])) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                out_admin_only = r.admin_only;
                return &r.handler;
            }
        }
    }
    return nullptr;
}

namespace {

consteval std::array<bool, 256> build_token_lut(bool allow_upper) noexcept {
    std::array<bool, 256> t{};
    for (int c = 'a'; c <= 'z'; ++c) t[static_cast<std::size_t>(c)] = true;
    for (int c = '0'; c <= '9'; ++c) t[static_cast<std::size_t>(c)] = true;
    if (allow_upper) {
        for (int c = 'A'; c <= 'Z'; ++c) t[static_cast<std::size_t>(c)] = true;
    }
    for (char c : std::string_view("!#$%&'*+-.^`_|~")) {
        t[static_cast<unsigned char>(c)] = true;
    }
    return t;
}

consteval std::array<bool, 256> build_authority_lut() noexcept {
    std::array<bool, 256> t{};
    for (int c = 0x21; c <= 0x7e; ++c) t[static_cast<std::size_t>(c)] = true;
    for (char c : std::string_view("/?#@\\,")) {
        t[static_cast<unsigned char>(c)] = false;
    }
    return t;
}

alignas(64) constexpr auto kLowerTokenLut = build_token_lut(false);
alignas(64) constexpr auto kAnyTokenLut = build_token_lut(true);
alignas(64) constexpr auto kAuthorityLut = build_authority_lut();

[[nodiscard]] inline bool is_valid_framed_header_value(std::string_view value) noexcept {
    const auto* p = reinterpret_cast<const std::uint8_t*>(value.data());
    const std::size_t n = value.size();
    std::size_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const uint8x16_t v20 = vdupq_n_u8(0x20u);
    const uint8x16_t vtab = vdupq_n_u8('\t');
    const uint8x16_t v7f = vdupq_n_u8(0x7fu);
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t v = vld1q_u8(p + i);
        const uint8x16_t bad = vorrq_u8(
            vandq_u8(vcltq_u8(v, v20), vmvnq_u8(vceqq_u8(v, vtab))),
            vceqq_u8(v, v7f));
        if (vmaxvq_u8(bad) != 0) [[unlikely]] return false;
    }
#elif defined(__SSE2__)
    const __m128i v80 = _mm_set1_epi8(static_cast<char>(0x80u));
    const __m128i v20_bias = _mm_set1_epi8(static_cast<char>(0x20u ^ 0x80u));
    const __m128i vtab = _mm_set1_epi8('\t');
    const __m128i v7f = _mm_set1_epi8(0x7f);
    for (; i + 16 <= n; i += 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
        const __m128i lt20 = _mm_cmplt_epi8(_mm_xor_si128(v, v80), v20_bias);
        const __m128i bad = _mm_or_si128(
            _mm_andnot_si128(_mm_cmpeq_epi8(v, vtab), lt20),
            _mm_cmpeq_epi8(v, v7f));
        if (_mm_movemask_epi8(bad) != 0) [[unlikely]] return false;
    }
#endif
    for (; i < n; ++i) {
        const std::uint8_t c = p[i];
        if ((c < 0x20u && c != '\t') || c == 0x7fu) [[unlikely]] return false;
    }
    return true;
}

[[nodiscard]] inline bool is_valid_framed_path(std::string_view value) noexcept {
    const auto* p = reinterpret_cast<const std::uint8_t*>(value.data());
    const std::size_t n = value.size();
    std::size_t i = 0;
#if defined(__aarch64__) || defined(__ARM_NEON)
    const uint8x16_t v20 = vdupq_n_u8(0x20u);
    const uint8x16_t v7f = vdupq_n_u8(0x7fu);
    const uint8x16_t vhash = vdupq_n_u8('#');
    for (; i + 16 <= n; i += 16) {
        const uint8x16_t v = vld1q_u8(p + i);
        const uint8x16_t bad = vorrq_u8(vorrq_u8(vcleq_u8(v, v20), vceqq_u8(v, v7f)), vceqq_u8(v, vhash));
        if (vmaxvq_u8(bad) != 0) [[unlikely]] return false;
    }
#elif defined(__SSE2__)
    const __m128i v80 = _mm_set1_epi8(static_cast<char>(0x80u));
    const __m128i v21_bias = _mm_set1_epi8(static_cast<char>(0x21u ^ 0x80u));
    const __m128i v7f = _mm_set1_epi8(0x7f);
    const __m128i vhash = _mm_set1_epi8('#');
    for (; i + 16 <= n; i += 16) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + i));
        const __m128i bad = _mm_or_si128(
            _mm_or_si128(_mm_cmplt_epi8(_mm_xor_si128(v, v80), v21_bias), _mm_cmpeq_epi8(v, v7f)),
            _mm_cmpeq_epi8(v, vhash));
        if (_mm_movemask_epi8(bad) != 0) [[unlikely]] return false;
    }
#endif
    for (; i < n; ++i) {
        const std::uint8_t c = p[i];
        if (c <= 0x20u || c == 0x7fu || c == '#') [[unlikely]] return false;
    }
    return true;
}

[[nodiscard]] inline bool is_valid_token_lower(std::string_view value) noexcept {
    if (value.empty()) return false;
    for (unsigned char c : value) {
        if (!kLowerTokenLut[c]) return false;
    }
    return true;
}

[[nodiscard]] inline bool is_valid_token_any(std::string_view value) noexcept {
    if (value.empty()) return false;
    for (unsigned char c : value) {
        if (!kAnyTokenLut[c]) return false;
    }
    return true;
}

[[nodiscard]] inline bool is_valid_authority_sv(std::string_view value) noexcept {
    if (value.empty()) return false;
    for (unsigned char c : value) {
        if (!kAuthorityLut[c]) return false;
    }
    return true;
}

H2RequestStatus prepare_framed_request(
    std::span<http2::hpack::Header> fields, bool end_stream,
    std::string_view expected_scheme, bool is_https,
    Request& request, std::optional<std::size_t>& content_length) {
    request.reset_non_headers_for_reuse();
    const std::size_t prev_hdr_cnt = request.headers.size();
    content_length.reset();

    std::optional<std::string_view> method, scheme, target, authority, host;
    std::optional<std::size_t> declared;
    std::size_t regular = 0;

    for (const auto& f : fields) {
        const std::string_view name = f.name, value = f.value;
        if (name.empty()) [[unlikely]] {
            request.headers.clear();
            return H2RequestStatus::Malformed;
        }
        if (name.front() == ':') {
            if (regular != 0) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
            std::optional<std::string_view>* slot = nullptr;
            bool is_path = false;
            switch (name.size()) {
                case 5:
                    if (name == ":path") { slot = &target; is_path = true; }
                    break;
                case 7:
                    if (name == ":method") slot = &method;
                    else if (name == ":scheme") slot = &scheme;
                    break;
                case 10:
                    if (name == ":authority") slot = &authority;
                    break;
                default:
                    break;
            }
            if (!slot || slot->has_value()) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
            if (is_path) {
                // Single-pass SIMD strict :path validation: rejects CTLs, SP/TAB (hence OWS), DEL, and '#'.
                if (!is_valid_framed_path(value)) [[unlikely]] {
                    request.headers.clear();
                    return H2RequestStatus::Malformed;
                }
            } else {
                if (trim_ows(value) != value || !is_valid_framed_header_value(value)) [[unlikely]] {
                    request.headers.clear();
                    return H2RequestStatus::Malformed;
                }
            }
            *slot = value;
            continue;
        }
        if (trim_ows(value) != value || !is_valid_framed_header_value(value)) [[unlikely]] {
            request.headers.clear();
            return H2RequestStatus::Malformed;
        }
        ++regular;
        if (!is_valid_token_lower(name)) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
        switch (name.size()) {
            case 2:
                if (name == "te" && !ascii_iequals(value, "trailers")) [[unlikely]] {
                    request.headers.clear();
                    return H2RequestStatus::Malformed;
                }
                break;
            case 4:
                if (name == "host") {
                    if (host) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
                    host = value;
                }
                break;
            case 7:
                if (name == "upgrade") [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
                break;
            case 10:
                if (name == "connection" || name == "keep-alive") [[unlikely]] {
                    request.headers.clear();
                    return H2RequestStatus::Malformed;
                }
                break;
            case 14:
                if (name == "content-length") {
                    if (declared || value.empty()) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
                    std::size_t length = 0;
                    const auto [end, ec] = std::from_chars(value.data(), value.data() + value.size(), length);
                    if (ec != std::errc{} || end != value.data() + value.size()) [[unlikely]] {
                        request.headers.clear();
                        return H2RequestStatus::Malformed;
                    }
                    if (length > kMaxHttpBodyBytes) [[unlikely]] {
                        request.headers.clear();
                        return H2RequestStatus::BodyTooLarge;
                    }
                    declared = length;
                }
                break;
            case 16:
                if (name == "proxy-connection") [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
                break;
            case 17:
                if (name == "transfer-encoding") [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
                break;
            default:
                break;
        }
    }
    if (!method || !is_valid_token_any(*method)) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
    if (*method == "CONNECT" || (target && *target == "*")) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Unsupported; }
    if (!scheme || !target || target->empty() || target->front() != '/' || (!authority && !host)) [[unlikely]] {
        request.headers.clear();
        return H2RequestStatus::Malformed;
    }
    if (*scheme != expected_scheme) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Unsupported; }
    const auto canonical_host = authority ? *authority : *host;
    if (!is_valid_authority_sv(canonical_host) ||
        (host && (!is_valid_authority_sv(*host) || !ascii_iequals(canonical_host, *host)))) [[unlikely]] {
        request.headers.clear();
        return H2RequestStatus::Malformed;
    }
    if (end_stream && declared.value_or(0) != 0) [[unlikely]] { request.headers.clear(); return H2RequestStatus::Malformed; }
    if (!assign_request_target(*target, request)) [[unlikely]] {
        request.reset_for_reuse();
        return H2RequestStatus::Malformed;
    }

    if (*method == "GET") [[likely]] {
        request.method = Method::Get;
        request.raw_method.assign("GET", 3);
    } else {
        assign_request_method(*method, request);
    }
    request.scheme.assign(expected_scheme);
    request.is_https = is_https;
    request.host.assign(canonical_host);
    if (request.headers.capacity() < regular) request.headers.reserve(regular);
    std::size_t hdr_idx = 0;
    std::size_t cookie_idx = std::numeric_limits<std::size_t>::max();
    for (auto& f : fields) {
        if (f.name.front() == ':') continue;
        if (f.name.size() == 6 && f.name == "cookie") {
            if (cookie_idx != std::numeric_limits<std::size_t>::max()) {
                request.headers[cookie_idx].value += "; ";
                request.headers[cookie_idx].value += f.value;
                continue;
            }
            cookie_idx = hdr_idx;
        }
        if (hdr_idx < prev_hdr_cnt) {
            auto& slot = request.headers[hdr_idx];
            slot.name.swap(f.name);
            slot.value.swap(f.value);
            request.index_header_slot(slot.name, hdr_idx);
        } else {
            request.add_header(std::move(f.name), std::move(f.value));
        }
        ++hdr_idx;
    }
    if (hdr_idx < prev_hdr_cnt) request.headers.resize(hdr_idx);
    request.mark_headers_indexed();
    if (cookie_idx != std::numeric_limits<std::size_t>::max()) {
        parse_cookies(request.headers[cookie_idx].value, request.cookies);
    }
    content_length = declared;
    return H2RequestStatus::Ok;
}

} // namespace

H2RequestStatus prepare_h2c_request(
    std::span<http2::hpack::Header> fields, bool end_stream,
    Request& request, std::optional<std::size_t>& content_length) {
    // Cleartext origin: the trusted proxy pipeline, not a request pseudo-field,
    // is responsible for upgrading transport security.
    return prepare_framed_request(fields, end_stream, "http", false, request, content_length);
}

H2RequestStatus prepare_h3_request(
    std::span<http2::hpack::Header> fields, bool end_stream,
    Request& request, std::optional<std::size_t>& content_length) {
    // Native HTTP/3 always runs over QUIC v1 + TLS 1.3.
    return prepare_framed_request(fields, end_stream, "https", true, request, content_length);
}

} // namespace fsus::http
