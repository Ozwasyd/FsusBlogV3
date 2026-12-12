export module fsus.http.types;

import std;
import fsus.types;
import fsus.sys;
import fsus.crypto;
import fsus.aeds;
import fsus.http2.hpack;

export namespace fsus::http {

inline constexpr std::size_t kMaxHttpHeaderBytes = 32 * 1024;
inline constexpr std::size_t kMaxHttpBodyBytes = 24 * 1024 * 1024;
inline constexpr std::size_t BulkExportSendBudgetBytes = 256 * 1024 * 1024;

// Called only after the protocol has checked needed <= limit <= kMaxHttpBodyBytes.
// Grow at power-of-two boundaries, independent of fragmentation. A declaration
// can cap a reservation, but cannot request the whole body before data arrives.
[[nodiscard]] constexpr std::size_t body_reserve_target(std::size_t needed, std::size_t limit) noexcept {
    return std::min(limit, std::bit_ceil(std::max<std::size_t>(needed, 16 * 1024)));
}

inline constexpr std::string_view kStaticCspHeader = http2::hpack::StaticCspValue;
inline constexpr std::string_view kStaticHstsHeader = "max-age=31536000; includeSubDomains";

enum class Method : std::uint8_t {
    Get = 0,
    Head = 1,
    Post = 2,
    Put = 3,
    Delete = 4,
    Options = 5,
    Other = 6,
};

struct HeaderPair {
    std::string name;
    std::string value;
};

struct CookieOptions {
    bool http_only = true;
    bool secure = false;
    std::string_view same_site = "Strict";
    std::string_view path = "/";
    std::optional<std::int64_t> expires_unix_ms;
    std::optional<int> max_age_seconds;
};

[[nodiscard]] inline bool bulk_export_send_fits(std::size_t used, std::size_t bytes) noexcept {
    return used == 0 || (used < BulkExportSendBudgetBytes && bytes <= BulkExportSendBudgetBytes - used);
}

[[nodiscard]] inline bool dynamic_gzip_size_eligible(std::size_t bytes) noexcept {
    return bytes >= 1024 && bytes <= 4 * 1024 * 1024;
}

// Tracks encoded bytes retained by the static distribution cache, not in-flight responses.
class StaticDistCacheBudget {
public:
    explicit StaticDistCacheBudget(std::size_t limit) noexcept : limit_(limit) {}

    [[nodiscard]] std::size_t used() const noexcept {
        return used_.load(std::memory_order_relaxed);
    }

    // The caller holds the entry's shard lock. On rejection the old entry is
    // still charged; the caller can remove it explicitly.
    [[nodiscard]] bool try_replace(std::size_t previous, std::size_t next) noexcept {
        if (previous == next) return true;
        auto used = used_.load(std::memory_order_relaxed);
        for (;;) {
            if (previous > used) return false;
            const auto base = used - previous;
            if (next > limit_ - base) return false;
            if (used_.compare_exchange_weak(used, base + next, std::memory_order_relaxed)) return true;
        }
    }

    void release(std::size_t bytes) noexcept {
        if (bytes != 0) used_.fetch_sub(bytes, std::memory_order_relaxed);
    }

private:
    const std::size_t limit_;
    std::atomic<std::size_t> used_{0};
};

// Keep the producer's allocation. Byte encoders build vectors, while rendered
// text and the HTTP/1 input buffer are strings. Compute views on demand so a
// move of an inline string never leaves a pointer into its previous owner.
class OwnedBody {
    using Bytes = std::vector<std::uint8_t>;
    std::variant<Bytes, std::string> storage_;
    static void grow_data(Bytes& data, std::size_t need, std::size_t target);
    void recycle_large() noexcept;

public:
    OwnedBody() noexcept = default;
    OwnedBody(Bytes data) noexcept : storage_(std::move(data)) {}
    void adopt(std::string&& data) noexcept { storage_.emplace<std::string>(std::move(data)); }
    template<class It>
    void assign(It first, It last) {
        if (auto* v = std::get_if<Bytes>(&storage_)) v->assign(first, last);
        else storage_ = Bytes(first, last);
    }
    // Framed transports only append to a fresh or cleared binary body.
    void append_data(std::span<const std::uint8_t> part, std::size_t limit) {
        auto& v = std::get<Bytes>(storage_);
        const auto need = v.size() + part.size();
        if (need > v.capacity()) grow_data(v, need, body_reserve_target(need, limit));
        v.insert(v.end(), part.begin(), part.end());
    }
    static void grow_input(std::string& input, std::size_t need, std::size_t target);
    void recycle_request() noexcept {
        if (capacity() > 64 * 1024) recycle_large();
        else clear();
    }
    void clear() noexcept {
        if (auto* v = std::get_if<Bytes>(&storage_)) v->clear();
        else storage_.emplace<Bytes>();
    }
    [[nodiscard]] std::size_t capacity() const noexcept {
        if (auto* v = std::get_if<Bytes>(&storage_)) return v->capacity();
        return std::get<std::string>(storage_).capacity() + 1; // Include the terminator in byte budgets.
    }
    [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept {
        if (auto* v = std::get_if<Bytes>(&storage_)) return *v;
        return as_bytes(std::get<std::string>(storage_));
    }
    [[nodiscard]] const std::uint8_t* data() const noexcept { return bytes().data(); }
    [[nodiscard]] std::size_t size() const noexcept { return bytes().size(); }
    [[nodiscard]] bool empty() const noexcept { return bytes().empty(); }
    [[nodiscard]] auto begin() const noexcept { return bytes().begin(); }
    [[nodiscard]] auto end() const noexcept { return bytes().end(); }
    [[nodiscard]] std::uint8_t operator[](std::size_t i) const noexcept { return bytes()[i]; }
    [[nodiscard]] bool operator==(const OwnedBody& other) const noexcept {
        return std::ranges::equal(bytes(), other.bytes());
    }
};

// One per reactor. A partial HTTP/1 body may borrow an already allocated
// string ahead of normal growth. Only one such body may be parked at a time.
class Http1UploadSlot {
    int fd_ = -1;
public:
    [[nodiscard]] bool try_take(int fd, std::string& input, std::size_t limit);
    void release(int fd) noexcept { if (fd_ == fd) fd_ = -1; }
};

class Request {
public:
    Method method = Method::Get;
    std::string raw_method;
    std::string scheme = "http";
    std::string host;
    std::string path;
    std::string raw_query;
    std::string remote_ip;
    bool peer_is_loopback = false;
    bool is_https = false;
    bool on_reactor_thread = false;
    std::stop_token bulk_export_stop;
    // Borrowed from the server only for the synchronous export handler.
    const std::atomic<std::size_t>* bulk_export_send_used = nullptr;
    bool allow_deferred_response = false; // Set only for a live worker dispatch.
    std::string trace_id;

    std::vector<HeaderPair> headers;
    std::vector<std::pair<std::string, std::string>> query_params;
    std::vector<std::pair<std::string, std::string>> cookies;
    std::vector<std::pair<std::string, std::string>> route_params;
    OwnedBody body;

    // All three transports cap field counts at 96. Two bytes per slot
    // retain both first-value semantics and exact multiplicity.
    static constexpr std::size_t kFastHdrSlots = 18;
    struct HeaderSlot {
        std::uint8_t first = 0;
        std::uint8_t count = 0;
    };
    std::array<HeaderSlot, kFastHdrSlots> fast_headers_{};
    bool fast_hdr_indexed_ = false;
    mutable std::int8_t accepts_gzip_cached_ = -1; // -1 = unknown, 0 = no, 1 = yes

    void index_header_slot(std::string_view name, std::size_t idx) noexcept;
    void set_fast_header_slot(std::size_t slot, std::size_t idx) noexcept {
        if (idx >= 255) { fast_hdr_indexed_ = false; return; }
        if (slot >= kFastHdrSlots) return;
        auto& entry = fast_headers_[slot];
        if (entry.count++ == 0) {
            entry.first = static_cast<std::uint8_t>(idx);
            if (slot == 11) accepts_gzip_cached_ = -1;
        }
    }
    void set_accepts_gzip_cached(bool v) noexcept { accepts_gzip_cached_ = v ? 1 : 0; }
    void add_header(std::string&& name, std::string&& value);
    void add_header_sv(std::string_view name, std::string_view value);
    void mark_headers_indexed() noexcept { fast_hdr_indexed_ = headers.size() <= 255; }

    [[nodiscard]] std::optional<std::string_view> header(std::string_view name) const noexcept;
    [[nodiscard]] bool accepts_gzip() const noexcept;
    struct HeaderMatch {
        std::string_view first;
        std::size_t count = 0;
    };
    [[nodiscard]] HeaderMatch match_header(std::string_view name) const noexcept;
    [[nodiscard]] std::size_t header_count(std::string_view name) const noexcept { return match_header(name).count; }
    [[nodiscard]] std::optional<std::string_view> cookie(std::string_view name) const noexcept;
    [[nodiscard]] std::optional<std::string_view> route_param(std::string_view name) const noexcept;
    [[nodiscard]] std::optional<std::int32_t> route_i32(std::string_view name) const;

    [[nodiscard]] std::optional<std::string_view> query_bounded(std::string_view name, std::size_t max_chars) const;
    [[nodiscard]] std::optional<std::string_view> read_list_cursor() const;
    [[nodiscard]] std::optional<std::string_view> read_search_cursor() const;
    [[nodiscard]] std::span<const std::uint8_t> require_aeds_body(std::size_t max_bytes) const;

    void reset_for_reuse() noexcept {
        reset_non_headers_for_reuse(false);
        headers.clear();
    }

    void reset_non_headers_for_reuse(bool preserve_route_params = false) noexcept {
        method = Method::Get;
        raw_method.clear();
        scheme.assign("http");
        host.clear();
        path.clear();
        raw_query.clear();
        remote_ip.clear();
        peer_is_loopback = false;
        is_https = false;
        on_reactor_thread = false;
        bulk_export_stop = {};
        bulk_export_send_used = nullptr;
        allow_deferred_response = false;
        trace_id.clear();
        query_params.clear();
        cookies.clear();
        if (!preserve_route_params) route_params.clear();
        body.recycle_request();
        fast_headers_.fill({});
        fast_hdr_indexed_ = false;
        accepts_gzip_cached_ = -1;
    }
};

enum class H2RequestStatus : std::uint8_t { Ok, Malformed, Unsupported, BodyTooLarge };

// Converts decoded HTTP/2 fields for a cleartext origin. Moves regular fields
// on success. The caller sets peer metadata and verifies the body length before
// dispatching an open stream; this function does not dispatch or trust a scheme.
[[nodiscard]] H2RequestStatus prepare_h2c_request(
    std::span<http2::hpack::Header> fields, bool end_stream, Request& request,
    std::optional<std::size_t>& content_length);

// Converts decoded HTTP/3 QPACK fields for a native TLS 1.3 QUIC origin.
// Enforces :scheme == "https" fail-closed and sets request.is_https = true.
[[nodiscard]] H2RequestStatus prepare_h3_request(
    std::span<http2::hpack::Header> fields, bool end_stream, Request& request,
    std::optional<std::size_t>& content_length);

enum class WorkerLane : std::uint8_t { None, General, ColdArticle, BulkExport };

// One bounded pread window. Only the owning reactor may consume bytes, after
// the worker publishes completion. A cancelled read can finish without a socket.
struct FileRead {
    // The reactor only signals cancellation. No callbacks or separate stop state
    // are needed since the worker already pins the read until completion.
    struct Cancellation {
        void request_stop() noexcept { stopped.store(true, std::memory_order_relaxed); }
        [[nodiscard]] bool stop_requested() const noexcept { return stopped.load(std::memory_order_relaxed); }
    private:
        std::atomic<bool> stopped{false};
    } cancel;
    std::unique_ptr<std::uint8_t[]> bytes;
    std::size_t length = 0;
    std::size_t received = 0;
};

class Response {
public:
    Response() noexcept = default;
    ~Response() noexcept = default;
    Response(Response&& other) noexcept;
    Response& operator=(Response&& other) noexcept;
    Response(const Response& other);
    Response& operator=(const Response& other);

    int status = 200;

private:
    enum class ContentTypeKind : std::uint8_t { Aeds, Html, JavaScript, Css, Plain, Json, Custom };
    static constexpr std::array<std::string_view, static_cast<std::size_t>(ContentTypeKind::Custom)> kFixedContentTypes = {
        wire::Aeds::ContentType,
        "text/html; charset=utf-8",
        "text/javascript; charset=utf-8",
        "text/css; charset=utf-8",
        "text/plain; charset=utf-8",
        "application/json; charset=utf-8",
    };

    ContentTypeKind content_type_kind_ = ContentTypeKind::Aeds;
    std::string custom_content_type_;

public:
    [[nodiscard]] std::string_view content_type() const noexcept {
        if (content_type_kind_ == ContentTypeKind::Custom) return custom_content_type_;
        return kFixedContentTypes[static_cast<std::size_t>(content_type_kind_)];
    }

    void set_content_type(std::string_view type) {
        const auto fixed = std::ranges::find(kFixedContentTypes, type);
        if (fixed == kFixedContentTypes.end()) {
            // Own caller-supplied values, including an explicit empty media type.
            custom_content_type_.assign(type);
        } else {
            custom_content_type_.clear();
        }
        content_type_kind_ = static_cast<ContentTypeKind>(fixed - kFixedContentTypes.begin());
    }

    enum class FastHeaderId : std::uint8_t {
        CacheControl = 0,
        ContentEncoding = 1,
        Vary = 2,
        ETag = 3,
        SearchIndexGeneration = 4,
        PublicArticleMediaPresent = 5,
        SearchTotal = 6,
        SearchIndexPages = 7,
        RetryAfter = 8,
        Pragma = 9,
        Count = 10,
    };

    static constexpr std::size_t kInlineFastHeaders = 4;
    static constexpr std::size_t kInlineFastHeaderMaxVal = 38;
    static constexpr std::size_t kInlineEtagMaxVal = 104;

    struct FastHeaderSlot {
        FastHeaderId id;
        std::uint8_t len;
        char val[kInlineFastHeaderMaxVal];
        [[nodiscard]] std::string_view value() const noexcept { return {val, len}; }
    };

    [[nodiscard]] static constexpr std::string_view fast_header_name(FastHeaderId id) noexcept {
        switch (id) {
            case FastHeaderId::CacheControl: return "Cache-Control";
            case FastHeaderId::ContentEncoding: return "Content-Encoding";
            case FastHeaderId::Vary: return "Vary";
            case FastHeaderId::ETag: return "ETag";
            case FastHeaderId::SearchIndexGeneration: return wire::headers::SearchIndexGeneration;
            case FastHeaderId::PublicArticleMediaPresent: return wire::headers::PublicArticleMediaPresent;
            case FastHeaderId::SearchTotal: return wire::headers::SearchTotal;
            case FastHeaderId::SearchIndexPages: return wire::headers::SearchIndexPages;
            case FastHeaderId::RetryAfter: return "Retry-After";
            case FastHeaderId::Pragma: return "Pragma";
            default: return {};
        }
    }

    [[nodiscard]] static constexpr std::string_view fast_header_lower_name(FastHeaderId id) noexcept {
        switch (id) {
            case FastHeaderId::CacheControl: return "cache-control";
            case FastHeaderId::ContentEncoding: return "content-encoding";
            case FastHeaderId::Vary: return "vary";
            case FastHeaderId::ETag: return "etag";
            case FastHeaderId::SearchIndexGeneration: return "x-fsus-search-index-generation";
            case FastHeaderId::PublicArticleMediaPresent: return "x-fsus-public-article-media";
            case FastHeaderId::SearchTotal: return "x-fsus-search-total";
            case FastHeaderId::SearchIndexPages: return "x-fsus-search-index-pages";
            case FastHeaderId::RetryAfter: return "retry-after";
            case FastHeaderId::Pragma: return "pragma";
            default: return {};
        }
    }

    [[nodiscard]] static constexpr std::string_view fast_header_h1_prefix(FastHeaderId id) noexcept {
        switch (id) {
            case FastHeaderId::CacheControl: return "Cache-Control: ";
            case FastHeaderId::ContentEncoding: return "Content-Encoding: ";
            case FastHeaderId::Vary: return "Vary: ";
            case FastHeaderId::ETag: return "ETag: ";
            case FastHeaderId::SearchIndexGeneration: return "X-Fsus-Search-Index-Generation: ";
            case FastHeaderId::PublicArticleMediaPresent: return "X-Fsus-Public-Article-Media: ";
            case FastHeaderId::SearchTotal: return "X-Fsus-Search-Total: ";
            case FastHeaderId::SearchIndexPages: return "X-Fsus-Search-Index-Pages: ";
            case FastHeaderId::RetryAfter: return "Retry-After: ";
            case FastHeaderId::Pragma: return "Pragma: ";
            default: return {};
        }
    }

    // Leave fast_headers_ and etag_inline_ uninitialized on construction: only populated lengths are read.
    // etag_inline_ holds up to 104 B (covering 66 B quoted SHA-256 and 98 B quoted SHA-384 ETags)
    // without spilling into Response::headers or consuming any of the 4 FastHeaderSlots.
    std::array<FastHeaderSlot, kInlineFastHeaders> fast_headers_;
    std::uint8_t fast_header_count_ = 0;
    std::uint16_t fast_header_mask_ = 0;
    char etag_inline_[kInlineEtagMaxVal];
    std::uint8_t etag_inline_len_ = 0;

    [[nodiscard]] std::span<const FastHeaderSlot> fast_headers() const noexcept {
        return {fast_headers_.data(), fast_header_count_};
    }
    [[nodiscard]] std::string_view fast_etag() const noexcept {
        return {etag_inline_, etag_inline_len_};
    }
    [[nodiscard]] bool has_fast_content_encoding() const noexcept {
        return (fast_header_mask_ & (1u << static_cast<unsigned>(FastHeaderId::ContentEncoding))) != 0;
    }
    [[nodiscard]] std::optional<std::string_view> header(std::string_view name) const noexcept;

    std::vector<HeaderPair> headers;

    std::shared_ptr<const void> lifetime_guard;
    RcuBorrowPin rcu_pin;
    std::span<const std::uint8_t> shared_body{};
    std::span<const std::uint8_t> precompressed_gzip_body{};
    OwnedBody owned_body;
    bool allow_dynamic_gzip = false;
    WorkerLane worker_lane = WorkerLane::None;
    bool use_static_security_headers = false;

    void materialize_lifetime_guard() noexcept {
        if (rcu_pin) {
            if (!lifetime_guard) {
                lifetime_guard = rcu_pin.upgrade_and_release();
            } else {
                rcu_pin.release();
            }
        }
    }

    using DeferredReply = std::function<void(Response, std::exception_ptr)>;
    using DeferredRegistration = std::function<void(DeferredReply)>;
    std::shared_ptr<const DeferredRegistration> deferred_registration;

    // The registration parks without a worker; resume posts the ready
    // continuation to the original server's general executor.
    using DeferredWork = std::function<Response()>;
    using DeferredResume = std::function<void(DeferredWork)>;
    using DeferredPost = std::function<bool(std::function<void()>)>;
    using DeferredWorkRegistration = std::function<void(const Request&, std::stop_token, DeferredResume, DeferredPost)>;
    std::shared_ptr<const DeferredWorkRegistration> deferred_work;
    [[nodiscard]] bool is_deferred() const noexcept { return deferred_registration || deferred_work; }

    // A queued response owns its descriptor. Moving transfers ownership and
    // copying duplicates a live descriptor without reopening a pathname.
    sys::FileFd sendfile_fd;
    std::uint64_t sendfile_offset = 0;
    std::size_t sendfile_length = 0;
    std::size_t sendfile_burst_bytes = 0;
    std::size_t sendfile_pace_bytes_per_sec = 0;
    std::function<bool()> sendfile_still_valid;

    void set_header(std::string_view name, std::string_view value);
    void remove_header(std::string_view name);
    void add_set_cookie(std::string_view name, std::string_view value, const CookieOptions& opts);
    void clear_cookie(std::string_view name, bool secure);
    void set_no_store();

    static Response defer_to_work_pool(WorkerLane lane = WorkerLane::General) noexcept {
        Response r;
        r.worker_lane = lane;
        return r;
    }

    static Response aeds_owned(std::vector<std::uint8_t> frame, int status_code = 200);
    static Response aeds_shared(std::shared_ptr<const void> guard, std::span<const std::uint8_t> frame, int status_code = 200);
    static Response aeds_shared_pinned(RcuBorrowPin pin, std::span<const std::uint8_t> frame, int status_code = 200);
    static Response aeds_shared_gz(std::shared_ptr<const void> guard, std::span<const std::uint8_t> frame, std::span<const std::uint8_t> gzip_frame, int status_code = 200);
    static Response aeds_shared_gz_pinned(RcuBorrowPin pin, std::span<const std::uint8_t> frame, std::span<const std::uint8_t> gzip_frame, int status_code = 200);
    static Response aeds_empty_success();
    static Response aeds_error(int status_code, std::string_view message, std::string_view details, std::string_view trace_id);
    static Response text(std::string body_text, int status_code = 200, std::string_view media_type = "text/plain; charset=utf-8");
    static Response html_shared(std::shared_ptr<const void> guard, std::span<const std::uint8_t> html_utf8, int status_code = 200);
    static Response html_shared_pinned(RcuBorrowPin pin, std::span<const std::uint8_t> html_utf8, int status_code = 200);
    static Response html_shared_gz(std::shared_ptr<const void> guard, std::span<const std::uint8_t> html_utf8, std::span<const std::uint8_t> gzip_html, int status_code = 200);
    static Response html_shared_gz_pinned(RcuBorrowPin pin, std::span<const std::uint8_t> html_utf8, std::span<const std::uint8_t> gzip_html, int status_code = 200);
    static Response bytes_owned(OwnedBody data, std::string_view media_type, int status_code = 200);
};

class WebSocketConnection {
public:
    virtual ~WebSocketConnection() = default;
    virtual bool send_binary(std::span<const std::uint8_t> payload) = 0;
    virtual bool send_text(std::string_view payload) = 0;
    // Zero-copy shared pre-framed RFC 6455 fanout (fuses V1 SharedNotificationStreamFrame)
    virtual bool send_preframed(std::shared_ptr<const std::vector<std::uint8_t>> shared_frame) = 0;
    virtual void close(std::uint16_t code = 1000, std::string_view reason = {}) = 0;
    [[nodiscard]] virtual bool is_open() const noexcept = 0;

    [[nodiscard]] static std::shared_ptr<const std::vector<std::uint8_t>> encode_binary_frame(std::span<const std::uint8_t> payload);
};

struct WebSocketHandler {
    std::function<bool(const Request&, Response& reject_resp)> authorize;
    std::function<void(std::shared_ptr<WebSocketConnection>, const Request&)> on_open;
    std::function<void(std::shared_ptr<WebSocketConnection>, std::span<const std::uint8_t>, bool is_binary)> on_message;
    std::function<void(std::shared_ptr<WebSocketConnection>)> on_close;
};

class ImmediateConcurrencyLimiter {
public:
    explicit ImmediateConcurrencyLimiter(int permits) noexcept : limit_(permits) {}

    class Permit {
    public:
        Permit() noexcept = default;
        explicit Permit(ImmediateConcurrencyLimiter* owner) noexcept : owner_(owner) {}
        ~Permit() {
            if (owner_) owner_->active_.fetch_sub(1, std::memory_order_release);
        }
        Permit(const Permit&) = delete;
        Permit& operator=(const Permit&) = delete;
        Permit(Permit&& other) noexcept : owner_(std::exchange(other.owner_, nullptr)) {}
        [[nodiscard]] explicit operator bool() const noexcept { return owner_ != nullptr; }
    private:
        ImmediateConcurrencyLimiter* owner_ = nullptr;
    };

    [[nodiscard]] Permit try_acquire() noexcept {
        int cur = active_.load(std::memory_order_relaxed);
        while (cur < limit_) {
            if (active_.compare_exchange_weak(cur, cur + 1, std::memory_order_acquire, std::memory_order_relaxed)) {
                return Permit(this);
            }
        }
        return Permit{};
    }

    [[nodiscard]] int limit() const noexcept { return limit_; }
    [[nodiscard]] int active_approx() const noexcept { return active_.load(std::memory_order_relaxed); }

private:
    int limit_;
    alignas(kCacheLine) std::atomic<int> active_{0};
};

enum class RatePolicy : std::uint8_t {
    None = 0,
    Query = 1,
    Command = 2,
    PdfExport = 3,
    PublicMedia = 4,
};

struct RouteMetadata {
    RatePolicy rate_policy = RatePolicy::None;
    bool admin_only_origin = false;
    bool private_media_hide_errors = false;
    // Pure in-memory zero-DB snapshot routes execute inline on the kqueue/epoll reactor (zero thread-hop);
    // all DB/disk/mutation/export routes execute on the dedicated bounded Work Thread Pool.
    bool nonblocking_fast_path = false;
    bool cancellable_deferred = false;
    // Verified non-throwing reactor fast path: returns HTTP/AEDS errors directly instead of throwing exceptions,
    // allowing invoke_and_finish() to bypass try/catch landing pads and eliminate unwind-mutex DoS vectors.
    bool noexcept_fast_path = false;
};

using RouteHandler = std::function<Response(const Request&)>;

class Router {
public:
    Router();
    ~Router();

    void add(Method method, std::string_view pattern, RouteHandler handler, RouteMetadata meta = {});
    void add_methods(std::span<const Method> methods, std::string_view pattern, RouteHandler handler, RouteMetadata meta = {});
    void add_websocket(std::string_view exact_path, WebSocketHandler ws_handler, bool admin_only_origin = false);
    void add_static_get(std::string_view exact_path, RouteHandler handler);
    void set_fallback(RouteHandler fallback_handler, RouteMetadata meta = {});

    struct AllowedMethods {
        std::array<Method, 7> data_{};
        std::uint8_t count_ = 0;

        [[nodiscard]] constexpr std::size_t size() const noexcept { return count_; }
        [[nodiscard]] constexpr bool empty() const noexcept { return count_ == 0; }
        [[nodiscard]] constexpr Method operator[](std::size_t i) const noexcept { return data_[i]; }
        constexpr void push_back(Method m) noexcept {
            if (count_ < data_.size()) data_[count_++] = m;
        }
        [[nodiscard]] constexpr const Method* begin() const noexcept { return data_.data(); }
        [[nodiscard]] constexpr const Method* end() const noexcept { return data_.data() + count_; }
    };

    struct MatchResult {
        const RouteHandler* handler = nullptr;
        RouteMetadata meta{};
        bool path_matched_other_method = false;
        AllowedMethods allowed_methods{};
    };
    static_assert(std::is_trivially_copyable_v<MatchResult>);

    [[nodiscard]] MatchResult match(Method method, std::string_view path, std::vector<std::pair<std::string, std::string>>& out_params) const;
    [[nodiscard]] bool is_nonblocking_fast_path(Method method, std::string_view path) const noexcept;
    [[nodiscard]] const WebSocketHandler* match_websocket(std::string_view path, bool& out_admin_only) const noexcept;

private:
    struct Node;
    struct CompiledWsRoute;
    std::unique_ptr<Node> root_;
    std::vector<CompiledWsRoute> ws_routes_;
    RouteHandler fallback_;
    RouteMetadata fallback_meta_{};
};

enum class ServerPressureLevel : std::uint8_t {
    Normal = 0,
    Elevated = 1,
    High = 2,
};

struct HttpServerStats {
    std::uint64_t requests_total = 0;
    std::uint64_t fast_path_inline_total = 0;
    std::uint64_t fast_path_deferred_total = 0;
    std::uint64_t worker_pool_total = 0;
    std::uint64_t gzip_responses_total = 0;
    std::uint64_t rate_limited_total = 0;
    std::uint64_t slow_clients_evicted_total = 0;
    std::uint64_t h2_connections_total = 0;
    std::uint64_t h2_streams_total = 0;
    std::uint64_t h2_bdp_window_grows_total = 0;
    std::uint64_t h2_settings_adjustments_total = 0;
    std::uint64_t h3_connections_total = 0;
    std::uint64_t h3_streams_total = 0;
    std::uint64_t h3_packets_in_total = 0;
    std::uint64_t h3_packets_out_total = 0;
    std::uint64_t h3_bdp_window_grows_total = 0;
    ServerPressureLevel pressure_level = ServerPressureLevel::Normal;
};

struct RequestPipelineConfig {
    std::function<bool()> lease_is_current;
    // Optional fast-path pointer to InstanceLease::valid_until_ns_ (avoids std::function + extra monotonic_ns() per request).
    const std::atomic<std::int64_t>* lease_valid_until_ns = nullptr;
    bool trust_loopback_proxy = false;
    bool public_media_enabled = false;
    bool has_publication_proofs = false;
    std::optional<std::string> public_origin_scheme;
    std::optional<std::string> public_origin_authority;
    bool admin_enabled = true;
    bool enable_http2 = true;
    bool enable_http3 = false;
    bool enable_tcp_tls = false;
    bool tls_pq_only = false;
    std::uint16_t http3_port = 0;
    std::shared_ptr<const crypto::TlsIdentity> tls_identity;
    bool advertise_alt_svc = true;
    bool adaptive_transport = true;
    std::uint32_t h2_max_concurrent_streams = 64;
    std::string web_dist_dir;
    int query_permits = 256;
    int command_permits = 64;
    int pdf_permits = 2;
    int query_rate_per_sec = 400;
    std::size_t work_threads = 0;
    int header_read_timeout_ms = 10'000;
    int idle_keepalive_timeout_ms = 30'000;
    int write_stall_timeout_ms = 30'000;
    std::function<void(const Request&, int status)> observe_traffic;
    // Optional zero-overhead noexcept function pointer for traffic observation (avoids std::function + try/catch).
    void* observe_traffic_ctx = nullptr;
    void (*observe_traffic_fn)(void*, const Request&, int status) noexcept = nullptr;
    std::function<std::optional<Response>(const Request&)> pre_route_shield;
    // Optional zero-overhead direct function pointer for WAF pre-route shield (avoids std::function + Response ctor on allow path).
    bool (*pre_route_shield_into)(const Request&, std::optional<Response>&) = nullptr;
};

[[nodiscard]] std::optional<std::string> url_decode(std::string_view encoded, bool plus_as_space = false);
[[nodiscard]] std::string html_escape(std::string_view raw);

// Shared HTTP parsing helpers used by both HTTP/1.1 and HTTP/2 transports.
[[nodiscard]] bool ascii_iequals(std::string_view a, std::string_view b) noexcept;
[[nodiscard]] std::string_view trim_ows(std::string_view sv) noexcept;
void parse_cookies(std::string_view raw, std::vector<std::pair<std::string, std::string>>& out);
void assign_request_method(std::string_view m_str, Request& out_req);
[[nodiscard]] bool assign_request_target(std::string_view target, Request& out_req);

} // namespace fsus::http
