export module fsus.quic.connection;

import std;
import fsus.types;
import fsus.crypto;
import fsus.tls;
import fsus.http.types;
import fsus.quic.wire;
import fsus.quic.crypto;
import fsus.quic.tls;

export namespace fsus::quic {

// Both QUIC and HTTP/3 retain stable stream objects. Scan just their IDs for
// small connections. Above that threshold keep bucket heads and links in one
// array indexed by bucket and slot respectively. No per-stream hash nodes.
template<class State>
class StreamSlots {
public:
    static constexpr auto empty = std::numeric_limits<std::uint64_t>::max();
    static constexpr auto missing = std::numeric_limits<std::size_t>::max();

    [[nodiscard]] std::size_t size() const noexcept { return ids_.size(); }
    [[nodiscard]] std::size_t active() const noexcept { return size() - free_.size(); }
    [[nodiscard]] std::uint64_t id(std::size_t i) const noexcept { return ids_[i]; }
    [[nodiscard]] State& operator[](std::size_t i) noexcept { return slots_[i]; }
    [[nodiscard]] const State& operator[](std::size_t i) const noexcept { return slots_[i]; }

    [[nodiscard]] std::size_t find(std::uint64_t id) const noexcept {
        if (id == empty) return missing;
        if (links_.empty()) {
            for (std::size_t i = 0; i < ids_.size(); ++i) {
                if (ids_[i] == id) return i;
            }
        } else {
            for (auto i = links_[bucket(id)].head; i != missing; i = links_[i].next) {
                if (ids_[i] == id) return i;
            }
        }
        return missing;
    }

    // The caller has already checked uniqueness and the stream limit.
    [[nodiscard]] State& open(std::uint64_t id) {
        std::size_t i;
        if (free_.empty()) {
            i = ids_.size();
            if (i >= 16 && i >= links_.size()) {
                links_.assign(std::bit_ceil(i + 1), Link{});
                // Every existing slot is live when the free list is empty.
                for (std::size_t j = 0; j < i; ++j) link(j);
            }
            if (i == slots_.size()) slots_.emplace_back();
            ids_.push_back(id);
        } else {
            i = free_.back();
            free_.pop_back();
            ids_[i] = id;
        }
        if (!links_.empty()) link(i);
        auto& slot = slots_[i];
        slot.id = id;
        slot.slot_idx = i;
        return slot;
    }

    void release(std::size_t i) {
        if (i >= ids_.size() || ids_[i] == empty) return;
        free_.push_back(i);
        if (!links_.empty()) {
            auto* cursor = &links_[bucket(ids_[i])].head;
            while (*cursor != missing && *cursor != i) cursor = &links_[*cursor].next;
            if (*cursor == i) *cursor = links_[i].next;
        }
        ids_[i] = empty;
        slots_[i].reset_for_reuse();
    }

private:
    struct Link {
        std::size_t head = missing;
        std::size_t next = missing;
    };
    [[nodiscard]] std::size_t bucket(std::uint64_t id) const noexcept {
        // Consecutive IDs of one QUIC stream type differ by four.
        const auto seq = id >> 2;
        return ((seq ^ (seq >> 16)) + (id & 3) * 0x9e3779b9u) & (links_.size() - 1);
    }
    void link(std::size_t i) noexcept {
        auto& head = links_[bucket(ids_[i])].head;
        links_[i].next = std::exchange(head, i);
    }

    std::deque<State> slots_;
    std::vector<std::uint64_t> ids_;
    std::vector<std::size_t> free_;
    std::vector<Link> links_;
};

enum class QuicRole : std::uint8_t { Server = 0, Client = 1 };

enum class QuicState : std::uint8_t {
    Handshaking = 0,
    Established = 1,
    Draining = 2,
    Closed = 3,
};

struct QuicConnectionConfig {
    QuicRole role = QuicRole::Server;
    std::shared_ptr<const crypto::TlsIdentity> tls_identity; // Server only
    std::string alpn = "h3";
    std::string client_sni = "localhost"; // Client only
    CipherSuite client_preferred_cipher = CipherSuite::Aes256GcmSha384;
    std::uint16_t client_key_share_group = tls::kGroupX25519MlKem768;
    bool tls_pq_only = false;
    std::uint64_t max_idle_timeout_ms = 30'000;
    std::uint64_t max_concurrent_bidi_streams = 64;
    std::uint64_t max_concurrent_uni_streams = 16;
    bool adaptive_transport = true;
    std::optional<tls::Tls13SessionTicket> resumption_ticket; // Client-only optional stateless psk_dhe_ke ticket
};

struct QuicStreamEvent {
    std::uint64_t stream_id = 0;
    bool readable = false;
    bool fin = false;
    bool reset_by_peer = false;
    bool stop_sending_by_peer = false;
    std::uint64_t peer_error_code = 0;
};

struct QuicConnectionStats {
    std::uint64_t packets_in = 0;
    std::uint64_t packets_out = 0;
    std::uint64_t packets_lost = 0;
    std::uint64_t bytes_in = 0;
    std::uint64_t bytes_out = 0;
    std::uint64_t bdp_window_grows = 0;
    std::int64_t smoothed_rtt_ns = 0;
    std::int64_t min_rtt_ns = 0;
    std::size_t cwnd_bytes = 0;
    std::size_t bytes_in_flight = 0;
    std::size_t recovery_packets = 0;
    std::size_t recovery_slots = 0;
    std::uint64_t key_updates = 0;
    std::uint64_t failed_auth = 0;
};

// Complete RFC 9000 / 9001 / 9002 QUIC v1 Connection State Machine with:
// - 3 Packet Number Spaces (Initial / Handshake / Application 1-RTT)
// - Coalesced UDP datagram RX/TX & 3x anti-amplification defense
// - RFC 9002 RTT estimation, loss detection, PTO recovery, and NewReno congestion control + pacing
// - Adaptive BDP receive-window auto-tuning & ServerPressureLevel throttling
// - Multiplexed bidirectional & unidirectional streams with bounded memory
class QuicConnection {
public:
    static constexpr std::uint64_t InitialConnRecvWindow = 1024 * 1024;
    static constexpr std::uint64_t MaxConnRecvWindow = 8 * 1024 * 1024;
    static constexpr std::uint64_t InitialStreamRecvWindow = 256 * 1024;
    static constexpr std::uint64_t MaxStreamRecvWindow = 4 * 1024 * 1024;
    static constexpr std::size_t MaxStreamSendBuffer = 8 * 1024 * 1024;

    using DatagramSink = std::function<bool(std::span<const std::uint8_t>)>;
    using DatagramSinkRef = FunctionRef<bool(std::span<const std::uint8_t>)>;
    using DirectSlotAcquireRef = FunctionRef<std::span<std::uint8_t>()>;
    using DirectSlotCommitRef = FunctionRef<bool(std::size_t)>;

    enum class InlineH3WriteResult : std::uint8_t {
        Failed = 0,
        HeadersOnly = 1,
        Complete = 2,
    };

    // Construct a server connection from the client's first Initial packet CIDs.
    QuicConnection(QuicConnectionConfig cfg, ConnectionId local_scid, ConnectionId client_initial_dcid, ConnectionId client_scid, std::int64_t now_ns);

    // Construct a client connection ready to emit its Initial ClientHello flight.
    QuicConnection(QuicConnectionConfig cfg, ConnectionId local_scid, ConnectionId server_initial_dcid, std::int64_t now_ns);

    // Feed a raw UDP datagram (may contain multiple coalesced QUIC packets).
    // Returns false if the connection entered Closed state due to a fatal error.
    [[nodiscard]] bool on_datagram(std::span<const std::uint8_t> datagram, std::int64_t now_ns);

    // Zero-copy variant: unprotects headers in place on the caller's mutable RX buffer.
    [[nodiscard]] bool on_datagram_inplace(std::span<std::uint8_t> datagram, std::int64_t now_ns);

    // A live connection can ignore an unauthenticated or duplicate datagram.
    [[nodiscard]] bool accepted_datagram() const noexcept { return accepted_datagram_; }

    using PathToken = std::array<std::uint8_t, 8>;
    struct PathPacket {
        std::uint64_t number = 0;
        bool non_probing = false;
        bool confirmed = false;
        std::optional<PathToken> challenge;
    };
    // Only failed-authentication accounting can change while inspecting a new endpoint.
    [[nodiscard]] std::optional<PathPacket> inspect_path(
        std::span<const std::uint8_t> datagram, const PathToken* expected);
    [[nodiscard]] std::size_t build_path_probe(std::span<std::uint8_t> dst, std::int64_t now_ns,
        const PathToken* challenge, const PathToken* response, std::size_t received);
    [[nodiscard]] bool newer_path_packet(std::uint64_t pn) const noexcept {
        const auto& largest = spaces_[SpaceApp].largest_rx_pn;
        return !largest || pn > *largest;
    }

    // Generate & emit ready QUIC datagrams (coalescing Initial/Handshake/1-RTT when appropriate)
    // subject to anti-amplification, congestion window, and pacing. Returns number of datagrams emitted.
    std::size_t poll_transmit(std::int64_t now_ns, DatagramSinkRef sink, std::size_t max_datagrams = 16);
    // Zero-copy direct-into-caller-slot variant (seals straight into tx_storage with zero intermediate dgram copy).
    std::size_t poll_transmit_direct(
        std::int64_t now_ns,
        DirectSlotAcquireRef acquire_slot,
        DirectSlotCommitRef commit_slot,
        std::size_t max_datagrams = 16);

    // Start a confirmed 1-RTT key phase without resetting the packet number space.
    [[nodiscard]] bool initiate_key_update(std::int64_t now_ns) noexcept;

    // Advance loss detection, PTO, ACK delay, and idle timeouts.
    void on_timeout(std::int64_t now_ns);

    // Earliest monotonic_ns deadline when on_timeout() or poll_transmit() (pacing) must run (0 = none).
    [[nodiscard]] std::int64_t next_deadline_ns() const noexcept;

    // Apply live server pressure (throttles BDP window ceiling, stream concurrency headroom, and idle timeout).
    void apply_pressure(http::ServerPressureLevel level) noexcept;

    // Stream Operations
    [[nodiscard]] std::optional<std::uint64_t> open_local_bidi_stream();
    [[nodiscard]] std::optional<std::uint64_t> open_local_uni_stream();
    [[nodiscard]] std::size_t write_stream(std::uint64_t stream_id, std::span<const std::uint8_t> data, bool fin = false);
    // reserve_tail is an allocation hint for the next writes. It cannot
    // queue bytes, consume flow credit or change the accepted prefix.
    [[nodiscard]] std::size_t write_stream_pair(
        std::uint64_t stream_id,
        std::span<const std::uint8_t> head,
        std::span<const std::uint8_t> body,
        bool fin = false,
        std::size_t reserve_tail = 0);
    // Fused single-lookup HTTP/3 HEADERS + optional inline DATA+FIN emitter (replaces 4 find_stream calls with 1).
    [[nodiscard]] InlineH3WriteResult write_h3_response_inline(
        std::uint64_t stream_id,
        std::span<const std::uint8_t> hdr_prefix,
        std::span<const std::uint8_t> hdr_block,
        bool end_with_headers,
        std::span<const std::uint8_t> data_prefix,
        std::span<const std::uint8_t> data_body,
        std::size_t send_high_water);
    // Unsent data and space for new writes differ while packets await ACK.
    struct StreamSendWindow { std::size_t buffered; std::size_t room; };
    [[nodiscard]] StreamSendWindow stream_send_window(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] std::size_t stream_send_buffered(std::uint64_t stream_id) const noexcept {
        return stream_send_window(stream_id).buffered;
    }
    [[nodiscard]] std::size_t stream_send_room(std::uint64_t stream_id) const noexcept {
        return stream_send_window(stream_id).room;
    }
    [[nodiscard]] bool stream_can_send_more(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] std::size_t allocated_stream_slots() const noexcept { return stream_slots_.size(); }
    [[nodiscard]] std::size_t read_stream(std::uint64_t stream_id, std::vector<std::uint8_t>& out, std::size_t max_bytes, bool& out_fin);
    // Borrow the contiguous prefix until the next mutation of this connection.
    // fin means that the prefix ends at the final offset, not that it was read.
    struct StreamView { std::span<const std::uint8_t> bytes; bool fin; };
    [[nodiscard]] StreamView peek_stream(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] bool consume_stream(std::uint64_t stream_id, std::size_t bytes);
    [[nodiscard]] std::size_t stream_readable_bytes(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] bool stream_is_fin(std::uint64_t stream_id) const noexcept;
    void reset_stream(std::uint64_t stream_id, std::uint64_t app_error_code);
    void stop_sending(std::uint64_t stream_id, std::uint64_t app_error_code);
    void close_stream_state_if_done(std::uint64_t stream_id);

    // Drain pending stream events (readable data, FIN, peer RESET_STREAM, peer STOP_SENDING).
    [[nodiscard]] std::vector<QuicStreamEvent> take_stream_events();
    void drain_stream_events_into(std::vector<QuicStreamEvent>& out);

    // Initiate graceful or error CONNECTION_CLOSE.
    void close(bool is_application, std::uint64_t error_code, std::string_view reason = {});

    // Accessors
    [[nodiscard]] QuicRole role() const noexcept { return cfg_.role; }
    [[nodiscard]] QuicState state() const noexcept { return state_; }
    [[nodiscard]] bool is_established() const noexcept { return state_ == QuicState::Established; }
    [[nodiscard]] bool is_closed() const noexcept { return state_ == QuicState::Closed; }
    [[nodiscard]] bool is_draining() const noexcept { return state_ == QuicState::Draining; }
    [[nodiscard]] const ConnectionId& local_cid() const noexcept { return local_scid_; }
    // The owning UDP router reserves this ID before it can go on the wire.
    [[nodiscard]] bool offer_registered_cid(const ConnectionId& cid);
    [[nodiscard]] const ConnectionId& spare_cid() const noexcept { return spare_scid_; }
    [[nodiscard]] bool rotate_peer_cid() noexcept;
    [[nodiscard]] const ConnectionId& peer_cid() const noexcept { return peer_cid_; }
    [[nodiscard]] const ConnectionId& original_dcid() const noexcept { return original_dcid_; }
    [[nodiscard]] const std::string& peer_sni() const noexcept;
    [[nodiscard]] const std::string& negotiated_alpn() const noexcept;
    [[nodiscard]] bool resumed_psk() const noexcept;
    [[nodiscard]] std::optional<tls::Tls13SessionTicket> take_received_ticket() noexcept;
    [[nodiscard]] QuicConnectionStats stats() const noexcept;
    [[nodiscard]] std::uint64_t target_stream_recv_window() const noexcept { return target_stream_recv_window_; }
    [[nodiscard]] std::uint64_t target_conn_recv_window() const noexcept { return target_conn_recv_window_; }
    [[nodiscard]] std::uint64_t take_bdp_window_grows() noexcept { return std::exchange(bdp_window_grows_delta_, 0); }

private:
    enum PnSpace : std::size_t { SpaceInitial = 0, SpaceHandshake = 1, SpaceApp = 2, NumSpaces = 3 };

    struct ByteRange {
        std::uint64_t offset = 0;
        std::size_t length = 0;
    };

    enum class StreamFrame : std::uint8_t { Data, Credit, Stop, Reset };

    struct SentStreamChunk {
        std::uint64_t stream_id = 0;
        std::uint64_t offset = 0;
        std::uint32_t slot = 0;
        std::uint16_t length = 0;
        bool fin = false;
        // Credit and Stop carry a limit or error code in offset. They do
        // not pin the stream slot or participate in STREAM byte accounting.
        StreamFrame kind = StreamFrame::Data;
    };

    template <typename T, std::size_t InlineCap>
    struct SmallList {
        std::array<T, InlineCap> inline_buf{};
        std::uint8_t inline_n = 0;
        std::vector<T> overflow;

        void push_back(const T& v) {
            if (inline_n < InlineCap) {
                inline_buf[inline_n++] = v;
            } else {
                overflow.push_back(v);
            }
        }

        template <typename Fn>
        void for_each(Fn&& fn) const {
            for (std::uint8_t i = 0; i < inline_n; ++i) fn(inline_buf[i]);
            for (const auto& v : overflow) fn(v);
        }
    };

    static constexpr std::size_t RetainedSendBytes = 32 * 1024;
    static constexpr std::size_t MaxSendReserveHint = 256 * 1024;

    struct ByteQueue {
        std::vector<std::uint8_t> buf;
        std::size_t head = 0;

        [[nodiscard]] std::size_t size() const noexcept { return buf.size() - head; }
        [[nodiscard]] bool empty() const noexcept { return head == buf.size(); }
        void clear() noexcept { buf.clear(); head = 0; }

        void compact_if_needed() noexcept {
            if (head >= 8192 && head * 2 >= buf.size()) {
                const auto rem = size();
                std::memmove(buf.data(), buf.data() + head, rem);
                buf.resize(rem);
                head = 0;
            }
        }

        void append(std::span<const std::uint8_t> data) {
            if (data.empty()) return;
            compact_if_needed();
            const std::size_t off = buf.size();
            if (data.size() >= 64 * 1024 && data.size() <= buf.capacity() - off) {
                buf.insert(buf.end(), data.data(), data.data() + data.size());
                return;
            }
            buf.resize(off + data.size());
            std::memcpy(buf.data() + off, data.data(), data.size());
        }

        // Each part has already been bounded against the remaining send
        // budget. Only use the tail hint when growth is already necessary.
        void append_parts(std::span<const std::uint8_t> a, std::span<const std::uint8_t> b,
                          std::span<const std::uint8_t> c = {}, std::span<const std::uint8_t> d = {},
                          std::size_t reserve_tail = 0) {
            compact_if_needed();
            const auto total = a.size() + b.size() + c.size() + d.size();
            if (total > buf.capacity() - buf.size()) {
                auto growth = buf.capacity() * 2;
                if (buf.empty()) growth = std::min(growth, RetainedSendBytes);
                buf.reserve(std::max(growth, buf.size() + total + reserve_tail));
            }
            const auto add = [this](std::span<const std::uint8_t> part) {
                if (!part.empty()) buf.insert(buf.end(), part.data(), part.data() + part.size());
            };
            add(a);
            add(b);
            add(c);
            add(d);
        }

        // ACKs only advance the offset. A finished stream never needs to
        // move its unacknowledged suffix just to discard it on the next ACK.
        void discard_prefix(std::size_t n) noexcept {
            if (n >= size()) clear();
            else head += n;
        }

        void consume_prefix(std::size_t n) noexcept {
            discard_prefix(n);
            compact_if_needed();
        }

        [[nodiscard]] std::span<const std::uint8_t> slice(std::size_t off, std::size_t len) const noexcept {
            return std::span<const std::uint8_t>(buf.data() + head + off, len);
        }

        void read_into(std::vector<std::uint8_t>& out, std::size_t take) {
            if (take == 0) return;
            const std::size_t dst_off = out.size();
            out.resize(dst_off + take);
            std::memcpy(out.data() + dst_off, buf.data() + head, take);
            consume_prefix(take);
        }
    };

    struct SentPacket {
        std::uint64_t pn = 0;
        std::int64_t sent_ns = 0;
        std::size_t bytes = 0;
        bool ack_eliciting = false;
        bool has_handshake_done = false;
        bool has_new_cid = false;
        bool has_max_data = false;
        bool has_max_streams_bidi = false;
        bool has_max_streams_uni = false;
        SmallList<ByteRange, 2> crypto_ranges;
        SmallList<SentStreamChunk, 2> stream_chunks;

        template <typename Fn>
        void for_each_tx_chunk(Fn&& fn) const {
            stream_chunks.for_each([&](const SentStreamChunk& sc) {
                if (sc.kind == StreamFrame::Data || sc.kind == StreamFrame::Reset) fn(sc);
            });
        }
    };

    // Index by insertion order, not packet number. A run of ACK-only packets
    // creates no holes and needs no retransmission or congestion-control state.
    struct SentPacketRing {
        static constexpr std::size_t MaxLive = 16 * 1024;
        std::vector<SentPacket> slots;
        std::size_t head = 0;
        std::size_t span = 0;
        std::size_t live_count = 0;

        [[nodiscard]] bool empty() const noexcept { return live_count == 0; }
        [[nodiscard]] bool full() const noexcept { return live_count == MaxLive; }

        [[nodiscard]] SentPacket& at(std::size_t index) noexcept {
            return slots[(head + index) & (slots.size() - 1)];
        }

        [[nodiscard]] const SentPacket* first_ack_eliciting() noexcept {
            for (std::size_t i = 0; i < span; ++i) {
                const auto& pkt = at(i);
                if (pkt.bytes && pkt.ack_eliciting) return &pkt;
            }
            return nullptr;
        }

        void make_room() {
            const auto cap = std::max<std::size_t>(8, std::bit_ceil(2 * live_count));
            std::vector<SentPacket> next(cap);
            std::size_t n = 0;
            for (std::size_t i = 0; i < span; ++i) {
                auto& pkt = at(i);
                if (pkt.bytes) next[n++] = std::move(pkt);
            }
            slots = std::move(next);
            head = 0;
            span = live_count;
        }

        void reuse_stream_storage(SentPacket& pkt) {
            // at(span) is the next insertion slot. Its previous packet has
            // retired, even if other packet numbers are still outstanding.
            if (span == slots.size()) return;
            auto& spare = at(span).stream_chunks.overflow;
            spare.clear();
            pkt.stream_chunks.overflow.swap(spare);
        }

        void push_back(SentPacket&& pkt) {
            if (span == slots.size()) make_room();
            at(span++) = std::move(pkt);
            ++live_count;
        }

        // Packet numbers remain sorted even in retired slots. Contiguous ranges
        // use a direct index. Search gaps without iterating over absent numbers.
        template <typename Retire>
        void retire_range(std::uint64_t lo, std::uint64_t hi, Retire&& retire) {
            if (!span || at(0).pn > hi || at(span - 1).pn < lo) return;
            std::size_t i = 0;
            if (lo > at(0).pn) {
                const auto distance = lo - at(0).pn;
                if (distance < span && at(distance).pn == lo) {
                    i = distance;
                } else {
                    auto end = std::min<std::size_t>(span, distance);
                    while (i < end) {
                        const auto mid = (i + end) / 2;
                        if (at(mid).pn < lo) i = mid + 1;
                        else end = mid;
                    }
                }
            }
            for (; i < span; ++i) {
                auto& pkt = at(i);
                if (pkt.pn > hi) break;
                if (pkt.bytes && retire(pkt)) {
                    pkt.bytes = 0;
                    --live_count;
                }
            }
            if (empty()) {
                span = 0;
                head = 0;
            } else {
                while (!slots[head].bytes) {
                    head = (head + 1) & (slots.size() - 1);
                    --span;
                }
            }
        }
    };

    struct SpaceState {
        std::uint64_t next_tx_pn = 0;
        std::optional<std::uint64_t> largest_rx_pn;
        std::int64_t largest_rx_time_ns = 0;
        std::optional<std::uint64_t> largest_acked;
        std::vector<AckRange> rx_ranges; // Descending by largest PN
        std::uint64_t rx_floor = 0; // Never accept numbers forgotten by the bounded ACK set.
        bool ack_needed = false;
        std::uint32_t ack_eliciting_rx = 0;
        std::int64_t ack_deadline_ns = 0;

        SentPacketRing sent_packets;
        std::uint64_t last_ack_only_pn = 0;
        std::int64_t last_ack_only_sent_ns = 0;
        std::size_t ack_eliciting_in_flight = 0;
        std::int64_t last_ack_eliciting_sent_ns = 0;
        std::int64_t loss_time_ns = 0;

        // CRYPTO stream state
        std::vector<std::uint8_t> tx_crypto;
        std::size_t tx_crypto_next = 0;
        std::deque<ByteRange> tx_crypto_retransmit;
        std::map<std::uint64_t, std::vector<std::uint8_t>> rx_crypto_reasm;
        std::uint64_t rx_crypto_next = 0;
        std::size_t rx_crypto_buffered = 0;

        PacketKeys tx_keys{};
        PacketKeys rx_keys{};
        bool discarded = false;
    };

    struct StreamState {
        std::uint64_t id = 0;
        std::size_t event_pos = 0;
        // Receive side
        // rx_store starts at rx_consumed. Only the prefix ending at rx_next_off
        // may be read. Sorted, disjoint [start,end) ranges cover data above gaps.
        struct RxRange { std::uint64_t start, end; };
        std::vector<RxRange> rx_ranges;
        ByteQueue rx_store;
        std::uint64_t rx_next_off = 0;
        std::uint64_t rx_highest_off = 0;
        std::uint64_t rx_consumed = 0;
        std::uint64_t rx_max_data = InitialStreamRecvWindow;
        std::optional<std::uint64_t> rx_fin_offset;
        bool rx_fin_seen = false;
        bool rx_reset = false;
        bool rx_stopped = false;
        bool rx_max_data_dirty = false;
        bool stop_sending_queued = false;
        std::uint64_t stop_sending_error = 0;

        [[nodiscard]] std::size_t readable() const noexcept {
            return static_cast<std::size_t>(rx_next_off - rx_consumed);
        }

        // Send side
        ByteQueue tx_buf; // Holds unacknowledged bytes from tx_ack_base_off onward
        std::uint64_t tx_ack_base_off = 0;
        std::uint64_t tx_next_off = 0;    // Next fresh stream offset to transmit
        std::vector<std::pair<std::uint64_t, std::uint64_t>> tx_acked_gaps; // Sorted disjoint [start, end) acked above tx_ack_base_off
        std::deque<ByteRange> tx_retransmit;
        std::uint64_t tx_max_data = 0;    // Peer's advertised stream send credit
        bool tx_fin_queued = false;
        bool tx_fin_sent = false;
        bool tx_fin_retransmit = false;
        bool tx_reset_queued = false;
        bool tx_reset_sent = false;
        bool tx_terminal_acked = false;
        std::uint64_t tx_reset_error = 0;
        std::uint32_t in_flight_chunks = 0;
        bool peer_stopped_sending = false;
        std::size_t slot_idx = 0;
        std::size_t rr_pos = std::numeric_limits<std::size_t>::max();
        std::size_t tx_ready_pos = std::numeric_limits<std::size_t>::max();

        [[nodiscard]] bool accepts_writes() const noexcept {
            return !tx_fin_queued && !tx_reset_queued && !tx_reset_sent && !peer_stopped_sending;
        }

        [[nodiscard]] std::size_t send_room() const noexcept {
            return tx_buf.size() < MaxStreamSendBuffer ? MaxStreamSendBuffer - tx_buf.size() : 0;
        }

        void trim_sent_prefix() noexcept {
            if (in_flight_chunks == 0 && tx_retransmit.empty() && tx_next_off > tx_ack_base_off) {
                tx_buf.discard_prefix(static_cast<std::size_t>(tx_next_off - tx_ack_base_off));
                tx_ack_base_off = tx_next_off;
                tx_acked_gaps.clear();
            }
        }

        void discard_rx_storage() noexcept {
            if (rx_ranges.capacity() > 128) std::vector<RxRange>{}.swap(rx_ranges);
            rx_ranges.clear();
            if (rx_store.buf.capacity() > 32 * 1024) std::vector<std::uint8_t>{}.swap(rx_store.buf);
            rx_store.clear();
        }

        void reset_for_reuse() noexcept {
            id = 0;
            discard_rx_storage();
            rx_next_off = 0;
            rx_highest_off = 0;
            rx_consumed = 0;
            rx_max_data = InitialStreamRecvWindow;
            rx_fin_offset.reset();
            rx_fin_seen = false;
            rx_reset = false;
            rx_stopped = false;
            rx_max_data_dirty = false;
            stop_sending_queued = false;
            stop_sending_error = 0;
            if (tx_buf.buf.capacity() > RetainedSendBytes) std::vector<std::uint8_t>{}.swap(tx_buf.buf);
            tx_buf.clear();
            tx_ack_base_off = 0;
            tx_next_off = 0;
            tx_acked_gaps.clear();
            tx_retransmit.clear();
            tx_max_data = 0;
            tx_fin_queued = false;
            tx_fin_sent = false;
            tx_fin_retransmit = false;
            tx_reset_queued = false;
            tx_reset_sent = false;
            tx_terminal_acked = false;
            tx_reset_error = 0;
            in_flight_chunks = 0;
            peer_stopped_sending = false;
            rr_pos = std::numeric_limits<std::size_t>::max();
            tx_ready_pos = std::numeric_limits<std::size_t>::max();
        }
    };

    static constexpr std::size_t kNoStreamSlot = std::numeric_limits<std::size_t>::max();

    // O(1) zero-allocation sliding-window closed peer stream tracker (RFC 9000 §3.2):
    // prevents late/duplicate/malicious STREAM or RESET_STREAM frames from re-opening closed streams.
    struct PeerClosedStreams {
        std::uint64_t base = 0;
        std::array<std::uint64_t, 4> bits{};
        std::vector<std::uint64_t> overflow;

        [[nodiscard]] bool contains(std::uint64_t seq) const noexcept {
            if (seq < base) return true;
            const std::uint64_t d = seq - base;
            if (d < 256ULL) {
                return (bits[static_cast<std::size_t>(d >> 6)] & (1ULL << (d & 63ULL))) != 0ULL;
            }
            return !overflow.empty() && std::ranges::binary_search(overflow, seq);
        }

        void mark_closed(std::uint64_t seq) {
            if (seq < base) return;
            const std::uint64_t d = seq - base;
            if (d < 256ULL) {
                bits[static_cast<std::size_t>(d >> 6)] |= (1ULL << (d & 63ULL));
            } else {
                auto it = std::ranges::lower_bound(overflow, seq);
                if (it == overflow.end() || *it != seq) overflow.insert(it, seq);
                return;
            }
            while ((bits[0] & 1ULL) != 0ULL) {
                const unsigned shift = static_cast<unsigned>(std::countr_one(bits[0]));
                base += shift;
                if (shift == 64u) {
                    bits[0] = bits[1];
                    bits[1] = bits[2];
                    bits[2] = bits[3];
                    bits[3] = 0ULL;
                } else {
                    const unsigned inv = 64u - shift;
                    bits[0] = (bits[0] >> shift) | (bits[1] << inv);
                    bits[1] = (bits[1] >> shift) | (bits[2] << inv);
                    bits[2] = (bits[2] >> shift) | (bits[3] << inv);
                    bits[3] >>= shift;
                }
                if (!overflow.empty()) {
                    std::size_t promoted = 0;
                    while (promoted < overflow.size() && overflow[promoted] - base < 256ULL) {
                        const std::uint64_t od = overflow[promoted] - base;
                        bits[static_cast<std::size_t>(od >> 6)] |= (1ULL << (od & 63ULL));
                        ++promoted;
                    }
                    if (promoted > 0) {
                        overflow.erase(overflow.begin(), overflow.begin() + static_cast<std::ptrdiff_t>(promoted));
                    }
                }
            }
        }
    };

    QuicConnectionConfig cfg_;
    QuicState state_ = QuicState::Handshaking;
    ConnectionId local_scid_{};
    ConnectionId peer_cid_{};
    ConnectionId original_dcid_{};
    ConnectionId spare_scid_{};
    ConnectionId spare_peer_cid_{};
    std::array<std::uint8_t, 16> spare_reset_token_{};
    std::array<std::uint8_t, 16> stateless_reset_token_{};

    std::unique_ptr<Tls13QuicServer> tls_server_;
    std::unique_ptr<Tls13QuicClient> tls_client_;
    TransportParameters local_tp_{};
    TransportParameters peer_tp_{};
    bool peer_tp_ready_ = false;
    bool handshake_confirmed_ = false;
    bool send_handshake_done_ = false;
    bool send_new_cid_ = false;
    bool spare_cid_issued_ = false;
    bool spare_cid_retired_ = false;
    bool initial_cid_retired_ = false;
    bool peer_cid_rotated_ = false;
    bool peer_address_validated_ = false;
    bool accepted_datagram_ = false;
    bool tx_key_phase_ = false;
    bool rx_key_phase_ = false;
    bool key_probe_pending_ = false;
    std::uint64_t tx_key_first_pn_ = 0;
    std::uint64_t rx_key_min_pn_ = 0;
    std::uint64_t rx_key_floor_ = 0;
    std::int64_t tx_update_after_ns_ = 0;
    std::int64_t prev_rx_until_ns_ = 0;
    std::uint64_t key_updates_ = 0;
    std::uint64_t failed_auth_ = 0;
    PacketKeys next_rx_app_keys_{};
    PacketKeys prev_rx_app_keys_{};

    std::array<SpaceState, NumSpaces> spaces_{};
    StreamSlots<StreamState> stream_slots_;
    std::vector<std::size_t> stream_rr_slots_;
    std::vector<std::size_t> tx_ready_slots_;
    std::size_t stream_rr_cursor_ = 0;
    std::vector<QuicStreamEvent> pending_events_;
    bool prune_read_events_ = false;

    // Connection-level flow control & stream limits
    std::uint64_t conn_rx_highest_ = 0;
    std::uint64_t conn_rx_consumed_ = 0;
    std::uint64_t conn_rx_max_data_ = InitialConnRecvWindow;
    bool conn_max_data_dirty_ = false;
    std::uint64_t conn_tx_sent_ = 0;
    std::uint64_t conn_tx_max_data_ = 0;
    std::uint64_t max_peer_bidi_streams_ = 64;
    std::uint64_t max_peer_uni_streams_ = 16;
    std::uint64_t completed_peer_bidi_streams_ = 0;
    std::uint64_t completed_peer_uni_streams_ = 0;
    PeerClosedStreams closed_peer_bidi_{};
    PeerClosedStreams closed_peer_uni_{};
    bool max_streams_bidi_dirty_ = false;
    bool max_streams_uni_dirty_ = false;
    std::uint64_t peer_max_bidi_streams_ = 0;
    std::uint64_t peer_max_uni_streams_ = 0;
    std::uint64_t next_local_bidi_id_ = 0;
    std::uint64_t next_local_uni_id_ = 0;

    // Adaptive BDP & ServerPressureLevel state
    http::ServerPressureLevel pressure_ = http::ServerPressureLevel::Normal;
    std::uint64_t target_stream_recv_window_ = InitialStreamRecvWindow;
    std::uint64_t target_conn_recv_window_ = InitialConnRecvWindow;
    bool bdp_eval_started_ = false;
    std::int64_t last_bdp_eval_ns_ = 0;
    std::int64_t last_bdp_grow_ns_ = 0;
    std::uint64_t bdp_bytes_mark_ = 0;
    std::uint64_t bdp_window_grows_total_ = 0;
    std::uint64_t bdp_window_grows_delta_ = 0;

    // Anti-amplification (server only until validated)
    std::uint64_t pre_val_bytes_rx_ = 0;
    std::uint64_t pre_val_bytes_tx_ = 0;

    // RFC 9002 RTT, Loss Detection, PTO & Congestion Control + Pacing
    std::int64_t created_ns_ = 0;
    std::int64_t last_activity_ns_ = 0;
    std::int64_t min_rtt_ns_ = 0;
    std::int64_t smoothed_rtt_ns_ = 333'000'000LL; // 333ms RFC 9002 initial RTT
    std::int64_t rttvar_ns_ = 166'500'000LL;
    std::int64_t latest_rtt_ns_ = 0;
    bool has_rtt_sample_ = false;
    std::uint32_t pto_count_ = 0;
    std::int64_t pto_deadline_ns_ = 0;
    PnSpace pto_space_ = SpaceInitial;
    std::array<std::uint8_t, NumSpaces> probe_packets_{};

    std::size_t max_datagram_size_ = 1200;
    std::size_t cwnd_ = 14'720;
    std::size_t ssthresh_ = std::numeric_limits<std::size_t>::max();
    std::size_t bytes_in_flight_ = 0;
    std::int64_t congestion_recovery_start_ns_ = 0;
    std::int64_t next_pace_ns_ = 0;
    std::size_t pace_burst_budget_ = 4 * 1200;

    // Pending PATH_RESPONSE & CONNECTION_CLOSE
    std::optional<std::array<std::uint8_t, 8>> pending_path_response_;
    std::uint8_t close_spaces_ = 0;
    bool close_is_app_ = false;
    std::uint64_t close_error_code_ = 0;
    std::uint64_t close_frame_type_ = 0;
    std::string close_reason_;
    std::int64_t drain_until_ns_ = 0;

    // Telemetry
    std::uint64_t stat_packets_in_ = 0;
    std::uint64_t stat_packets_out_ = 0;
    std::uint64_t stat_packets_lost_ = 0;
    std::uint64_t stat_bytes_in_ = 0;
    std::uint64_t stat_bytes_out_ = 0;

    void init_common(std::int64_t now_ns);
    void apply_peer_transport_params(const TransportParameters& tp);
    void record_rx_pn(PnSpace space, std::uint64_t pn, bool ack_eliciting, std::int64_t now_ns);
    [[nodiscard]] bool process_decrypted_payload(PnSpace space, const ConnectionId& dcid, std::span<const std::uint8_t> payload, std::int64_t now_ns, bool& out_ack_eliciting);
    [[nodiscard]] bool on_crypto_frame(PnSpace space, std::uint64_t offset, std::span<const std::uint8_t> data, std::int64_t now_ns);
    [[nodiscard]] bool on_stream_frame(const ParsedFrame& f, std::int64_t now_ns);
    void on_ack_frame(PnSpace space, const ParsedFrame& f, std::int64_t now_ns);
    void update_rtt(std::int64_t latest_rtt, std::uint64_t ack_delay_raw) noexcept;
    void detect_lost_packets(PnSpace space, std::int64_t now_ns);
    void on_packet_lost(PnSpace space, const SentPacket& pkt);
    void on_congestion_event(std::int64_t sent_time_ns) noexcept;
    void rotate_tx_keys() noexcept;
    void expire_previous_keys(std::int64_t now_ns) noexcept;
    void account_auth_failure() noexcept;
    [[nodiscard]] bool prepare_tx_keys(PnSpace space, std::int64_t now_ns);
    [[nodiscard]] std::int64_t base_pto_ns(PnSpace space) const noexcept;
    void arm_loss_and_pto_timers() noexcept;
    void maybe_grow_bdp_windows(std::int64_t now_ns) noexcept;
    void maybe_replenish_peer_streams() noexcept;
    void discard_space(PnSpace space) noexcept;
    [[nodiscard]] bool accepts_app_cid(const ConnectionId& id) const noexcept {
        if (id == local_scid_) return !initial_cid_retired_;
        return spare_cid_issued_ && !spare_cid_retired_ && id == spare_scid_;
    }
    [[nodiscard]] std::size_t seal_packet(PnSpace space, std::span<std::uint8_t> dst, std::size_t pn_len,
                                          std::span<const std::uint8_t> payload, SentPacket&& rec);
    [[nodiscard]] std::size_t build_space_packet(PnSpace space, std::span<std::uint8_t> dst, std::size_t max_bytes,
                                                 std::int64_t now_ns, std::size_t min_packet_bytes, bool& out_ack_eliciting);
    [[nodiscard]] std::size_t find_stream_slot(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] StreamState* find_stream(std::uint64_t stream_id) noexcept;
    [[nodiscard]] const StreamState* find_stream(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] StreamState* find_stream(const SentStreamChunk& chunk) noexcept {
        // ACKs normally point to pinned slots. Credit and STOP_SENDING
        // references may outlive a stream, so always verify the full ID.
        if (chunk.slot < stream_slots_.size() && stream_slots_.id(chunk.slot) == chunk.stream_id)
            return &stream_slots_[chunk.slot];
        return find_stream(chunk.stream_id);
    }
    [[nodiscard]] StreamState& open_stream_slot(std::uint64_t stream_id);
    [[nodiscard]] StreamState* get_or_open_peer_stream(std::uint64_t stream_id);
    [[nodiscard]] bool account_receive_extent(StreamState& st, std::uint64_t end, std::uint64_t frame_type);
    void consume_connection_credit(std::uint64_t bytes) noexcept;
    void retire_unread(StreamState& st) noexcept;
    bool finish_stream_read(StreamState& st, std::size_t bytes);
    [[nodiscard]] bool insert_stream_fragment(StreamState& st, std::uint64_t off, std::span<const std::uint8_t> data);
    void mark_stream_tx_ready(StreamState& st) noexcept;
    void unmark_stream_tx_ready(StreamState& st) noexcept;
    void record_stream_tx_ack(StreamState& st, std::uint64_t offset, std::size_t length) noexcept;
    [[nodiscard]] bool is_peer_stream_closed(std::uint64_t stream_id) const noexcept {
        const std::uint64_t seq = stream_id >> 2;
        return is_bidi_stream(stream_id) ? closed_peer_bidi_.contains(seq) : closed_peer_uni_.contains(seq);
    }
    [[nodiscard]] bool is_local_stream(std::uint64_t stream_id) const noexcept;
    [[nodiscard]] bool is_bidi_stream(std::uint64_t stream_id) const noexcept { return (stream_id & 2ULL) == 0; }
    [[nodiscard]] std::int64_t effective_idle_timeout_ns() const noexcept;
    [[nodiscard]] bool can_send_more_bytes(std::size_t bytes) const noexcept;
    void mark_stream_event(StreamState& st, bool readable, bool fin, bool reset = false, bool stop_sending = false, std::uint64_t err = 0);
    void set_transport_error(std::uint64_t code, std::uint64_t frame_type = 0, std::string_view reason = {});
};

} // namespace fsus::quic
