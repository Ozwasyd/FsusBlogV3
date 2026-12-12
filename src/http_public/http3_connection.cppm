export module fsus.http3.connection;

import std;
import fsus.types;
import fsus.http.types;
import fsus.http3.qpack;
import fsus.quic.wire;
import fsus.quic.connection;
import fsus.sys;

export namespace fsus::http3 {

// RFC 9114 §8.1 & RFC 9204 §6 HTTP/3 & QPACK Application Error Codes
namespace h3_error {
inline constexpr std::uint64_t NoError = 0x0100;
inline constexpr std::uint64_t GeneralProtocolError = 0x0101;
inline constexpr std::uint64_t InternalError = 0x0102;
inline constexpr std::uint64_t StreamCreationError = 0x0103;
inline constexpr std::uint64_t ClosedCriticalStream = 0x0104;
inline constexpr std::uint64_t FrameUnexpected = 0x0105;
inline constexpr std::uint64_t FrameError = 0x0106;
inline constexpr std::uint64_t ExcessiveLoad = 0x0107;
inline constexpr std::uint64_t IdError = 0x0108;
inline constexpr std::uint64_t SettingsError = 0x0109;
inline constexpr std::uint64_t MissingSettings = 0x010A;
inline constexpr std::uint64_t RequestRejected = 0x010B;
inline constexpr std::uint64_t RequestCancelled = 0x010C;
inline constexpr std::uint64_t RequestIncomplete = 0x010D;
inline constexpr std::uint64_t MessageError = 0x010E;
inline constexpr std::uint64_t ConnectError = 0x010F;
inline constexpr std::uint64_t VersionFallback = 0x0110;
inline constexpr std::uint64_t QpackDecompressionFailed = 0x0200;
inline constexpr std::uint64_t QpackEncoderStreamError = 0x0201;
inline constexpr std::uint64_t QpackDecoderStreamError = 0x0202;
} // namespace h3_error

// RFC 9114 §7.2 Frame Types
namespace frame_type {
inline constexpr std::uint64_t Data = 0x00;
inline constexpr std::uint64_t Headers = 0x01;
inline constexpr std::uint64_t CancelPush = 0x03;
inline constexpr std::uint64_t Settings = 0x04;
inline constexpr std::uint64_t PushPromise = 0x05;
inline constexpr std::uint64_t Goaway = 0x07;
inline constexpr std::uint64_t MaxPushId = 0x0D;
} // namespace frame_type

// RFC 9114 §6.2 & RFC 9204 §4.2 Unidirectional Stream Types
namespace uni_stream_type {
inline constexpr std::uint64_t Control = 0x00;
inline constexpr std::uint64_t Push = 0x01;
inline constexpr std::uint64_t QpackEncoder = 0x02;
inline constexpr std::uint64_t QpackDecoder = 0x03;
} // namespace uni_stream_type

// RFC 9114 §7.2.4.1 & RFC 9204 §5 Settings Identifiers
namespace setting_id {
inline constexpr std::uint64_t QpackMaxTableCapacity = 0x01;
inline constexpr std::uint64_t MaxFieldSectionSize = 0x06;
inline constexpr std::uint64_t QpackBlockedStreams = 0x07;
inline constexpr std::uint64_t EnableConnectProtocol = 0x08;
inline constexpr std::uint64_t H3Datagram = 0x33;
} // namespace setting_id

struct ResponseMeta {
    std::string_view trace_id{};
    std::string_view alt_svc{};
};

// RFC 9114 Native HTTP/3 Server Connection over QuicConnection.
// Supports zero-HOL-blocking QPACK (dynamic capacity 0), concurrent bidirectional
// request multiplexing, progressive bounded body buffering, trailers, HTTP 413 early
// rejection, paced/revocable sendfile_fd streaming, async WorkPool offload, and GOAWAY.
class ServerConnection {
public:
    using Dispatch = std::function<std::optional<http::Response>(std::uint64_t, http::Request&)>;
    using DispatchRef = FunctionRef<std::optional<http::Response>(std::uint64_t, http::Request&)>;
    using OnStreamReset = std::function<void(std::uint64_t)>;
    using OnStreamResetRef = FunctionRef<void(std::uint64_t)>;
    using FileRead = http::FileRead;
    using FileReader = std::function<std::shared_ptr<FileRead>(
        std::uint64_t, const std::shared_ptr<const sys::FileFd>&, std::uint64_t, std::size_t)>;
    using FileReaderRef = FunctionRef<std::shared_ptr<FileRead>(
        std::uint64_t, const std::shared_ptr<const sys::FileFd>&, std::uint64_t, std::size_t)>;

    static constexpr std::size_t MaxBufferedRequestBytes = http::kMaxHttpBodyBytes;
    static constexpr std::size_t MaxBufferedResponseBytes = 8 * 1024 * 1024;
    static constexpr std::size_t StreamSendHighWater = 256 * 1024;
    static constexpr std::size_t OutboundDataFrameChunk = 64 * 1024;

    ServerConnection(const quic::QuicConnectionConfig& cfg,
                     quic::ConnectionId local_scid,
                     quic::ConnectionId original_dcid,
                     quic::ConnectionId peer_scid,
                     std::int64_t now_ns);

    ~ServerConnection();
    ServerConnection(const ServerConnection&) = delete;
    ServerConnection& operator=(const ServerConnection&) = delete;

    // Feed an incoming UDP datagram belonging to this QUIC connection.
    [[nodiscard]] bool on_datagram(std::span<const std::uint8_t> datagram,
                                   std::int64_t now_ns,
                                   DispatchRef dispatch,
                                   OnStreamResetRef on_reset = {},
                                   FileReaderRef read_file = {});

    // Zero-copy variant operating in place on the caller's mutable UDP RX buffer.
    [[nodiscard]] bool on_datagram_inplace(std::span<std::uint8_t> datagram,
                                           std::int64_t now_ns,
                                           DispatchRef dispatch,
                                           OnStreamResetRef on_reset = {},
                                           FileReaderRef read_file = {});

    // Complete an asynchronously dispatched HTTP/3 request stream.
    [[nodiscard]] bool complete(std::uint64_t stream_id, http::Response response, ResponseMeta meta = {});

    // Signal completion of an asynchronous file chunk read off the UDP reactor thread.
    [[nodiscard]] bool complete_file_read(std::uint64_t stream_id, const std::shared_ptr<FileRead>& read) noexcept;

    // Pump ready outbound response DATA frames (in-memory & async/paced sendfile_fd) into QUIC streams.
    std::size_t pump(std::int64_t now_ns, FileReaderRef read_file = {});

    // Pump response DATA frames and emit QUIC UDP datagrams via sink.
    std::size_t poll_transmit(std::int64_t now_ns,
                              quic::QuicConnection::DatagramSinkRef sink,
                              std::size_t max_datagrams = 64,
                              FileReaderRef read_file = {});
    // Zero-copy direct-into-caller-slot transmit variant (seals straight into UDP tx_storage).
    std::size_t poll_transmit_direct(std::int64_t now_ns,
                                     quic::QuicConnection::DirectSlotAcquireRef acquire_slot,
                                     quic::QuicConnection::DirectSlotCommitRef commit_slot,
                                     std::size_t max_datagrams = 64,
                                     FileReaderRef read_file = {});

    void on_timeout(std::int64_t now_ns, FileReaderRef read_file = {});
    [[nodiscard]] std::int64_t next_deadline_ns() const noexcept;
    [[nodiscard]] bool wants_file_window_poll() const noexcept { return file_window_retry_ns_ > 0; }
    [[nodiscard]] bool has_responding_streams() const noexcept { return !respond_rr_order_.empty(); }

    // Initiate RFC 9114 §5.2 graceful shutdown via HTTP/3 GOAWAY on the Control stream.
    void goaway();
    void set_alt_svc(std::string alt_svc) { alt_svc_header_ = std::move(alt_svc); }
    void apply_pressure(http::ServerPressureLevel level) noexcept { quic_.apply_pressure(level); }

    [[nodiscard]] bool is_established() const noexcept { return quic_.is_established(); }
    [[nodiscard]] bool is_draining() const noexcept { return quic_.is_draining(); }
    [[nodiscard]] bool is_closed() const noexcept { return quic_.is_closed(); }
    [[nodiscard]] bool is_going_away() const noexcept { return local_goaway_sent_; }
    [[nodiscard]] std::size_t active_stream_count() const noexcept { return req_slots_.active(); }
    [[nodiscard]] std::size_t allocated_req_slots() const noexcept { return req_slots_.size(); }
    [[nodiscard]] quic::QuicConnection& quic() noexcept { return quic_; }
    [[nodiscard]] const quic::QuicConnection& quic() const noexcept { return quic_; }
    [[nodiscard]] std::uint64_t take_streams_completed_delta() noexcept { return std::exchange(streams_completed_delta_, 0); }
    [[nodiscard]] std::uint64_t take_bdp_window_grows() noexcept { return quic_.take_bdp_window_grows(); }

private:
    enum class PeerUniKind : std::uint8_t { Unknown = 0, Control, QpackEncoder, QpackDecoder };
    enum class FramePhase : std::uint8_t { Header = 0, Payload, SkipUnknown };
    enum class ReqPhase : std::uint8_t { ExpectHeaders = 0, ExpectDataOrTrailers, ExpectFin, Dispatched, Responding };

    struct UniStreamState {
        PeerUniKind kind = PeerUniKind::Unknown;
        std::vector<std::uint8_t> rx_buf;
        std::size_t rx_off = 0;
        FramePhase frame_phase = FramePhase::Header;
        std::uint64_t frame_type = 0;
        std::uint64_t frame_remaining = 0;
        bool settings_received = false;
    };

    struct FileStream {
        ~FileStream() {
            if (read) read->cancel.request_stop();
        }
        std::shared_ptr<const sys::FileFd> fd;
        std::uint64_t offset = 0;
        std::size_t length = 0;
        std::size_t burst_bytes = 0;
        std::size_t pace_bytes_per_sec = 0;
        std::int64_t next_pace_ns = 0;
        std::function<bool()> still_valid;
        std::shared_ptr<FileRead> read;
        std::size_t read_sent = 0;
        bool read_ready = false;
    };

    struct RequestStream {
        std::uint64_t id = 0;
        ReqPhase phase = ReqPhase::ExpectHeaders;
        FramePhase frame_phase = FramePhase::Header;
        std::uint64_t frame_type = 0;
        std::uint64_t frame_remaining = 0;
        std::vector<std::uint8_t> partial_headers;

        http::Request request;
        std::size_t request_cost = 0;
        std::optional<std::size_t> declared_length;
        http::Method method = http::Method::Get;

        // Outbound response state
        http::Response response;
        std::size_t owned_cost = 0;
        std::size_t body_sent = 0;
        std::unique_ptr<FileStream> file;
        bool response_complete = false;
        std::size_t slot_idx = 0;
        std::size_t respond_rr_pos = std::numeric_limits<std::size_t>::max();
        bool counted_paced_file = false;

        void reset_for_reuse() noexcept {
            id = 0;
            phase = ReqPhase::ExpectHeaders;
            frame_phase = FramePhase::Header;
            frame_type = 0;
            frame_remaining = 0;
            partial_headers.clear();
            if (partial_headers.capacity() > 4096) std::vector<std::uint8_t>{}.swap(partial_headers);
            request.reset_non_headers_for_reuse();
            request_cost = 0;
            if (request.headers.size() > 32) request.headers.resize(16);
            declared_length.reset();
            method = http::Method::Get;
            response = http::Response{};
            owned_cost = 0;
            body_sent = 0;
            file.reset();
            response_complete = false;
            respond_rr_pos = std::numeric_limits<std::size_t>::max();
            counted_paced_file = false;
        }
    };

    static constexpr std::size_t kNoReqSlot = std::numeric_limits<std::size_t>::max();

    quic::QuicConnection quic_;
    bool local_uni_opened_ = false;
    std::optional<std::uint64_t> local_control_id_;
    std::optional<std::uint64_t> local_qpack_enc_id_;
    std::optional<std::uint64_t> local_qpack_dec_id_;

    bool peer_control_seen_ = false;
    bool peer_qpack_enc_seen_ = false;
    bool peer_qpack_dec_seen_ = false;
    std::uint64_t peer_max_field_section_size_ = std::numeric_limits<std::uint64_t>::max();
    std::optional<std::uint64_t> peer_goaway_id_;

    bool local_goaway_sent_ = false;
    std::uint64_t local_goaway_limit_ = 0;
    std::uint64_t highest_accepted_bidi_id_ = 0;
    bool any_bidi_accepted_ = false;

    std::unordered_map<std::uint64_t, UniStreamState> peer_uni_streams_;
    quic::StreamSlots<RequestStream> req_slots_;
    std::size_t paced_file_streams_ = 0;
    std::vector<quic::QuicStreamEvent> events_scratch_;
    std::vector<std::size_t> respond_rr_order_;
    std::size_t respond_rr_cursor_ = 0;
    std::size_t buffered_request_bytes_ = 0;
    std::size_t owned_response_bytes_ = 0;
    std::uint64_t streams_completed_delta_ = 0;
    static constexpr std::size_t FileReadAheadBurst = 1024 * 1024;
    std::int64_t file_retry_ns_ = 0;
    std::int64_t file_window_retry_ns_ = 0;

    std::vector<qpack::Header> decoded_headers_;
    std::vector<std::uint8_t> encoded_headers_;
    std::vector<std::uint8_t> file_scratch_;
    std::string alt_svc_header_;

    [[nodiscard]] std::size_t find_req_slot(std::uint64_t sid) const noexcept;
    [[nodiscard]] RequestStream& open_req_slot(std::uint64_t sid);
    void ensure_local_uni_streams();
    void close_h3_error(std::uint64_t error_code, std::string_view reason);
    bool process_peer_uni_stream(const quic::QuicStreamEvent& event);
    bool process_control_stream(UniStreamState& us, bool fin);
    bool process_peer_bidi_stream(std::uint64_t sid, DispatchRef dispatch);
    bool finish_datagram(std::int64_t now_ns, DispatchRef dispatch,
                         OnStreamResetRef on_reset, FileReaderRef read_file);
    bool emit_413_and_reject(std::uint64_t sid);
    bool respond_on_stream(RequestStream& st, http::Response response, ResponseMeta meta);
    bool append_request_data(RequestStream& st, std::span<const std::uint8_t> part);
    void release_request_stream(std::uint64_t sid);
};

// Lightweight RFC 9114 Native HTTP/3 Client Connection (for self-tests & loopback E2E verification).
class ClientConnection {
public:
    struct ResponseView {
        int status = 0;
        std::vector<qpack::Header> headers;
        std::vector<std::uint8_t> body;
        bool headers_received = false;
        bool complete = false;
        bool reset = false;
        std::uint64_t reset_error_code = 0;
    };

    ClientConnection(const quic::QuicConnectionConfig& cfg,
                     quic::ConnectionId local_scid,
                     quic::ConnectionId initial_dcid,
                     std::int64_t now_ns);

    [[nodiscard]] bool on_datagram(std::span<const std::uint8_t> datagram, std::int64_t now_ns);
    // The caller owns the receive slot. QUIC may unprotect the packet in place.
    [[nodiscard]] bool on_datagram_inplace(std::span<std::uint8_t> datagram, std::int64_t now_ns);
    std::size_t poll_transmit(std::int64_t now_ns,
                              quic::QuicConnection::DatagramSinkRef sink,
                              std::size_t max_datagrams = 64);
    void on_timeout(std::int64_t now_ns) { quic_.on_timeout(now_ns); }
    [[nodiscard]] std::int64_t next_deadline_ns() const noexcept { return quic_.next_deadline_ns(); }

    // Requires established 1-RTT keys and peer flow limits. Queues HEADERS, optional DATA and trailers.
    [[nodiscard]] std::optional<std::uint64_t> send_request(
        std::string_view method,
        std::string_view authority,
        std::string_view path,
        std::span<const std::pair<std::string_view, std::string_view>> extra_headers = {},
        std::span<const std::uint8_t> body = {},
        std::span<const std::pair<std::string_view, std::string_view>> trailers = {},
        bool inject_grease_frame = false);

    // Send a GREASE unidirectional stream to verify server RFC 9114 §6.2 tolerance.
    [[nodiscard]] bool send_grease_uni_stream();

    // A view remains valid until its terminal response is explicitly released.
    [[nodiscard]] const ResponseView* response(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] bool release_response(std::uint64_t stream_id) noexcept;
    [[nodiscard]] std::optional<std::uint64_t> peer_goaway_id() const noexcept { return peer_goaway_id_; }
    [[nodiscard]] bool peer_settings_received() const noexcept { return peer_settings_received_; }
    [[nodiscard]] bool is_established() const noexcept { return quic_.is_established(); }
    [[nodiscard]] bool is_draining() const noexcept { return quic_.is_draining(); }
    [[nodiscard]] bool is_closed() const noexcept { return quic_.is_closed(); }
    [[nodiscard]] quic::QuicConnection& quic() noexcept { return quic_; }
    [[nodiscard]] const quic::QuicConnection& quic() const noexcept { return quic_; }

private:
    struct ClientStream {
        ResponseView view;
        std::vector<std::uint8_t> partial_headers;
        std::uint64_t frame_type = 0;
        std::uint64_t frame_remaining = 0;
    };

    struct PeerUni {
        std::uint8_t kind = 0; // 0=unknown, 1=control, 2=enc, 3=dec, 4=ignored
        std::vector<std::uint8_t> rx_buf;
        std::size_t rx_off = 0;
        std::uint8_t frame_phase = 0;
        std::uint64_t frame_type = 0;
        std::uint64_t frame_remaining = 0;
    };

    quic::QuicConnection quic_;
    bool local_uni_opened_ = false;
    bool peer_settings_received_ = false;
    std::optional<std::uint64_t> peer_goaway_id_;
    std::unordered_map<std::uint64_t, PeerUni> peer_uni_;
    std::unordered_map<std::uint64_t, ClientStream> streams_;
    std::vector<qpack::Header> decoded_headers_;
    std::vector<quic::QuicStreamEvent> events_scratch_;

    void ensure_local_uni_streams();
    [[nodiscard]] bool finish_datagram();
    void process_events();
};

} // namespace fsus::http3
