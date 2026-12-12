export module fsus.sys;

import std;
import fsus.types;

export namespace fsus::sys {

struct StatInfo {
    bool exists = false;
    bool is_regular = false;
    bool is_directory = false;
    bool is_symlink = false;
    std::uint32_t mode = 0;
    std::uint64_t size = 0;
    std::int64_t mtime_unix_ms = 0;
    std::uint64_t inode = 0;
};

// OS CSPRNG entropy (arc4random_buf / getentropy)
void fill_entropy(std::span<std::uint8_t> buf);

// Environment & Process helpers
[[nodiscard]] std::optional<std::string> getenv_opt(std::string_view name);
[[nodiscard]] std::vector<std::pair<std::string, std::string>> environ_list();
[[nodiscard]] std::int32_t current_pid() noexcept;
void install_termination_handlers(std::atomic<bool>* stop_flag) noexcept;
void set_thread_io_priority() noexcept;
void set_thread_worker_priority() noexcept;

inline constexpr std::size_t kMaxBatchWorkers = 16;

namespace detail {
void run_cpu_batch_pooled(
    std::size_t count,
    std::size_t worker_count,
    void (*thunk)(void*, std::size_t),
    void* ctx);
} // namespace detail

// Each index must be independent. Workers claim chunks without sharing result
// state; the caller may inspect results or publish them only after this returns.
// Backed by a lazily-initialized persistent worker pool (zero pthread_create/join churn).
template <typename Fn>
void run_bounded_cpu_batch(std::size_t count, std::size_t requested_workers, Fn&& fn) {
    const auto budget = requested_workers == 0
        ? std::clamp<std::size_t>(std::thread::hardware_concurrency() / 2, 1, kMaxBatchWorkers)
        : std::min(requested_workers, kMaxBatchWorkers);
    const auto worker_count = std::min(budget, std::max<std::size_t>(1, count / 16));
    if (worker_count == 1) {
        for (std::size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    using FnType = std::remove_reference_t<Fn>;
    auto thunk = [](void* raw, std::size_t idx) {
        (*static_cast<FnType*>(raw))(idx);
    };
    detail::run_cpu_batch_pooled(count, worker_count, thunk, const_cast<void*>(static_cast<const void*>(std::addressof(fn))));
}

// Heavy-item variant (e.g., SLH-DSA FORS trees / XMSS subtrees where each item takes milliseconds):
// uses up to min(hardware_concurrency, count) persistent pool workers with chunk=1 work stealing.
template <typename Fn>
void run_heavy_cpu_batch(std::size_t count, std::size_t requested_workers, Fn&& fn) {
    if (count == 0) return;
    const auto hc = static_cast<std::size_t>(std::thread::hardware_concurrency());
    const auto budget = requested_workers == 0
        ? std::clamp<std::size_t>(hc > 0 ? hc : 1, 1, kMaxBatchWorkers)
        : std::min(requested_workers, kMaxBatchWorkers);
    const auto worker_count = std::min(budget, count);
    if (worker_count <= 1) {
        for (std::size_t i = 0; i < count; ++i) fn(i);
        return;
    }
    using FnType = std::remove_reference_t<Fn>;
    auto thunk = [](void* raw, std::size_t idx) {
        (*static_cast<FnType*>(raw))(idx);
    };
    detail::run_cpu_batch_pooled(count, worker_count, thunk, const_cast<void*>(static_cast<const void*>(std::addressof(fn))));
}


// Capability-safe POSIX File Descriptor & Directory Descriptor wrappers (openat / unlinkat / renameat / fsync)
class FileFd {
public:
    FileFd() noexcept = default;
    explicit FileFd(int fd) noexcept : fd_(fd) {}
    ~FileFd() { if (valid()) close(); }
    FileFd(const FileFd&) = delete;
    FileFd& operator=(const FileFd&) = delete;
    FileFd(FileFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    FileFd& operator=(FileFd&& other) noexcept {
        if (this != &other) {
            if (valid()) close();
            fd_ = other.release();
        }
        return *this;
    }
    [[nodiscard]] FileFd duplicate() const;

    [[nodiscard]] int native() const noexcept { return fd_; }
    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
    int release() noexcept { return std::exchange(fd_, -1); }
    void close() noexcept;

    [[nodiscard]] std::vector<std::uint8_t> read_all(std::size_t max_bytes = 64 * 1024 * 1024) const;
    [[nodiscard]] std::size_t pread_exact(std::span<std::uint8_t> dst, std::uint64_t offset) const;
    void write_all(std::span<const std::uint8_t> src) const;
    void pwrite_all(std::span<const std::uint8_t> src, std::uint64_t offset) const;
    void fsync_data() const;
    [[nodiscard]] StatInfo fstat_info() const;
    void fchmod_mode(std::uint32_t mode) const;
    void preallocate(std::uint64_t size) const;

    // Creates an unlinked 0600 temporary file (auto-reclaimed by OS on close/crash) for disk-spooled search shards
    [[nodiscard]] static FileFd create_unlinked_temp(std::string_view dir_hint = {});

private:
    int fd_ = -1;
};

struct RegularFile {
    FileFd file;
    std::size_t size = 0;
    std::uint64_t dev = 0;
    std::uint64_t ino = 0;
    std::int64_t mtime_ns = 0;
};

// Re-resolve the configured root per request. The returned size describes the owned descriptor.
[[nodiscard]] std::optional<RegularFile> try_open_static_file(std::string_view root, std::string_view relative);

struct StaticFileStat {
    std::size_t size = 0;
    std::uint64_t dev = 0;
    std::uint64_t ino = 0;
    std::int64_t mtime_ns = 0;
};

// Single-syscall non-symlink stat relative to an anchored directory fd (no heap allocation).
[[nodiscard]] std::optional<StaticFileStat> try_stat_static_file_at(int dir_fd, std::string_view basename) noexcept;

// Cross-platform nonblocking directory change watcher (Linux inotify / macOS kqueue EVFILT_VNODE).
// Rename(2) queues the kernel event synchronously before returning, enabling zero-stale-window cache validation.
class DirWatcher {
public:
    DirWatcher() noexcept;
    ~DirWatcher() noexcept;
    DirWatcher(const DirWatcher&) = delete;
    DirWatcher& operator=(const DirWatcher&) = delete;

    [[nodiscard]] bool valid() const noexcept { return watch_fd_ >= 0; }
    // Registers a directory path to watch (idempotent for already-watched directories).
    bool watch_dir(std::string_view dir_path) noexcept;
    // Non-destructive lock-free readiness check: true if any directory change event is queued (or watcher invalid).
    [[nodiscard]] bool has_pending_nonblocking() const noexcept;
    // Nonblocking drain: returns true if any watched directory was modified/renamed/deleted since last poll.
    [[nodiscard]] bool poll_dirty() noexcept;

private:
    int watch_fd_ = -1;
    std::vector<int> dir_fds_; // macOS kqueue tracked vnode fds
    std::vector<std::string> watched_paths_;
};

// Zero-copy read-only mmap view (covers V1 MemoryMappedFile lexicon/shard mapping)
class MmapView {
public:
    MmapView() noexcept = default;
    ~MmapView();
    MmapView(const MmapView&) = delete;
    MmapView& operator=(const MmapView&) = delete;
    MmapView(MmapView&& other) noexcept
        : data_(std::exchange(other.data_, nullptr)), size_(std::exchange(other.size_, 0)) {}
    MmapView& operator=(MmapView&& other) noexcept;

    [[nodiscard]] static MmapView map_readonly(const FileFd& file, std::size_t max_bytes = 256 * 1024 * 1024);
    [[nodiscard]] std::span<const std::uint8_t> bytes() const noexcept { return {data_, size_}; }
    [[nodiscard]] bool valid() const noexcept { return data_ != nullptr; }
    void unmap() noexcept;

private:
    const std::uint8_t* data_ = nullptr;
    std::size_t size_ = 0;
};

// Queries cgroup v2/v1 memory limit or host physical memory for adaptive cache residency budgets
[[nodiscard]] std::uint64_t available_memory_bytes() noexcept;

class DirFd {
public:
    DirFd() noexcept = default;
    explicit DirFd(int fd) noexcept : fd_(fd) {}
    ~DirFd();
    DirFd(const DirFd&) = delete;
    DirFd& operator=(const DirFd&) = delete;
    DirFd(DirFd&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    DirFd& operator=(DirFd&& other) noexcept;

    [[nodiscard]] static DirFd open_dir(std::string_view abs_path, bool create_0700 = false, bool require_0700 = false);
    [[nodiscard]] static std::optional<DirFd> try_open_dir(std::string_view abs_path, bool require_0700 = false) noexcept;

    [[nodiscard]] int native() const noexcept { return fd_; }
    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
    void close() noexcept;

    [[nodiscard]] FileFd open_readonly_no_follow(std::string_view rel_name) const;
    [[nodiscard]] std::optional<FileFd> try_open_readonly_no_follow(
        std::string_view rel_name, std::size_t* out_size = nullptr) const noexcept;
    [[nodiscard]] FileFd create_exclusive_0600(std::string_view rel_name) const;
    [[nodiscard]] FileFd open_readwrite_no_follow(std::string_view rel_name, bool create_0600 = false) const;
    [[nodiscard]] DirFd open_subdir_no_follow(std::string_view rel_name, bool create_0700 = false) const;
    [[nodiscard]] StatInfo stat_no_follow(std::string_view rel_name) const;
    void atomic_write_file(std::string_view rel_name, std::span<const std::uint8_t> content) const;
    void rename_within(std::string_view from_rel, std::string_view to_rel) const;
    bool unlink_file(std::string_view rel_name) const;
    void fsync_dir() const;
    [[nodiscard]] std::vector<std::string> list_entries() const;

private:
    int fd_ = -1;
};

[[nodiscard]] StatInfo stat_path(std::string_view path, bool follow_symlinks = false);
[[nodiscard]] std::vector<std::uint8_t> read_file_secure_0600(std::string_view abs_path, std::size_t max_bytes = 65536);

// Blocking / Timeout Socket (used by PostgreSQL v3 Wire Protocol client)
class BlockingSocket {
public:
    BlockingSocket() noexcept = default;
    explicit BlockingSocket(int fd) noexcept : fd_(fd) {}
    ~BlockingSocket();
    BlockingSocket(const BlockingSocket&) = delete;
    BlockingSocket& operator=(const BlockingSocket&) = delete;
    BlockingSocket(BlockingSocket&& other) noexcept : fd_(std::exchange(other.fd_, -1)) {}
    BlockingSocket& operator=(BlockingSocket&& other) noexcept;

    [[nodiscard]] static BlockingSocket connect_tcp(std::string_view host, std::uint16_t port, int timeout_ms = 5000);
    [[nodiscard]] static BlockingSocket connect_unix(std::string_view socket_path, int timeout_ms = 5000);

    [[nodiscard]] bool valid() const noexcept { return fd_ >= 0; }
    [[nodiscard]] int native() const noexcept { return fd_; }
    void close() noexcept;

    void set_timeout_ms(int timeout_ms);
    void write_all(std::span<const std::uint8_t> data);
    void writev_all(std::span<const std::span<const std::uint8_t>> buffers);
    void read_exact(std::span<std::uint8_t> dst);
    [[nodiscard]] std::size_t read_some(std::span<std::uint8_t> dst);
    // Per-call nonblocking I/O without changing the socket descriptor mode.
    [[nodiscard]] std::ptrdiff_t try_read(std::span<std::uint8_t> dst, bool& blocked) noexcept;
    [[nodiscard]] std::ptrdiff_t try_write(std::span<const std::uint8_t> src, bool& blocked) noexcept;
    // Full-duplex exchanges can drain reads while the peer is still
    // consuming the remaining output. Does not alter the descriptor mode.
    [[nodiscard]] std::size_t read_with_pending_write(std::span<std::uint8_t> dst,
        std::span<const std::uint8_t>& pending, int timeout_ms);
    [[nodiscard]] bool poll_readable(int timeout_ms) const;

private:
    int fd_ = -1;
};

// Non-blocking Socket + Scatter-Gather writev + sendfile + kqueue/epoll Event Multiplexer (used by HTTP/WS Engine)
struct IoSpan {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
};

struct AcceptedClient {
    int fd = -1;
    std::string remote_ip;
    std::uint16_t remote_port = 0;
    bool is_loopback = false;
};

class EventPoller {
public:
    struct Event {
        int fd = -1;
        std::uint64_t user_data = 0;
        bool readable = false;
        bool writable = false;
        bool hangup_or_error = false;
    };

    enum class WakeMode { Always, RecheckQueues };
    explicit EventPoller(WakeMode mode = WakeMode::Always);
    ~EventPoller();
    EventPoller(const EventPoller&) = delete;
    EventPoller& operator=(const EventPoller&) = delete;

    void add_or_modify(int fd, std::uint64_t user_data, bool want_read, bool want_write);
    void remove(int fd) noexcept;
    // Reactor-thread-only batched interest updates (submitted atomically inside wait() on kqueue!)
    void queue_modify(int fd, std::uint64_t user_data, bool want_read, bool want_write);
    void queue_remove(int fd) noexcept;
    // On macOS kqueue, ::close(fd) automatically deletes all attached kevents in-kernel;
    // forget_closed_fd strips pending changelist entries and clears tracked state with zero syscalls.
    void forget_closed_fd(int fd) noexcept;
    // In RecheckQueues mode arm before the last readiness check. A producer
    // either published before this exchange (acquire) or consumes the arm
    // and signals the kernel. Only the owning reactor arms and cancels.
    void enter_wait_check() noexcept { armed_.exchange(true, std::memory_order_acquire); }
    void cancel_wait() noexcept { armed_.exchange(false, std::memory_order_acquire); }
    void wake() noexcept;
    [[nodiscard]] std::size_t wait(std::span<Event> out_events, int timeout_ms);
    [[nodiscard]] std::size_t wait_ns(std::span<Event> out_events, std::int64_t timeout_ns);

private:
    static constexpr std::size_t kTrackedPageBits = 12; // 4096 FDs per page
    static constexpr std::size_t kTrackedPageSize = 1u << kTrackedPageBits;
    static constexpr std::size_t kTrackedMaxPages = 256; // Up to 1,048,576 FDs in O(1)

    struct TrackedFd {
        std::uint64_t user_data = 0;
        std::uint64_t desired_user_data = 0;
        std::uint8_t mask = 0;         // kernel-installed mask (bit 0: read, bit 1: write)
        std::uint8_t desired_mask = 0; // pending mask for Linux queue_modify coalescing
        bool registered = false;
        bool dirty = false;
    };

    [[nodiscard]] TrackedFd* tracked_slot(int fd, bool create);

    int poll_fd_ = -1;
    int wake_read_fd_ = -1;
    int wake_write_fd_ = -1;
    const WakeMode mode_;
    alignas(kCacheLine) std::atomic<bool> armed_;
    std::vector<std::uint8_t> scratch_events_;
    std::vector<std::uint8_t> pending_changes_;
    std::vector<int> pending_linux_dirty_;
    std::vector<std::unique_ptr<std::array<TrackedFd, kTrackedPageSize>>> tracked_pages_;
};

[[nodiscard]] int create_nonblocking_listener(std::string_view bind_host, std::uint16_t port, int backlog = 1024);
[[nodiscard]] std::uint16_t socket_local_port(int fd);
[[nodiscard]] std::optional<AcceptedClient> accept_nonblocking(int listener_fd);
[[nodiscard]] std::ptrdiff_t recv_nonblocking(int fd, std::span<std::uint8_t> buf, bool& would_block) noexcept;
[[nodiscard]] std::ptrdiff_t send_nonblocking(int fd, std::span<const std::uint8_t> buf, bool& would_block,
                                               bool more = false) noexcept;
[[nodiscard]] std::ptrdiff_t writev_nonblocking(int fd, std::span<const IoSpan> spans, bool& would_block) noexcept;
[[nodiscard]] std::ptrdiff_t sendfile_nonblocking(int sock_fd, int file_fd, std::uint64_t offset, std::size_t count, bool& would_block) noexcept;
// Coalesces HTTP headers + sendfile body in one syscall on macOS (sf_hdtr) or MSG_MORE + sendfile on Linux.
// Returns total bytes sent across headers (first) then file body, or -1 on fatal socket/file error.
[[nodiscard]] std::ptrdiff_t sendfile_with_headers_nonblocking(
    int sock_fd,
    std::span<const std::uint8_t> headers,
    int file_fd,
    std::uint64_t offset,
    std::size_t count,
    bool& would_block) noexcept;
[[nodiscard]] std::ptrdiff_t pread_fd(int file_fd, std::span<std::uint8_t> dst, std::uint64_t offset) noexcept;
void close_fd(int fd) noexcept;

// Non-blocking UDP Socket Primitives (used by Native QUIC v1 / HTTP/3 Engine)
struct UdpEndpoint {
    std::array<std::uint8_t, 16> addr_bytes{}; // IPv4 in [0..3], IPv6 in [0..15]
    std::uint16_t port = 0;
    bool is_ipv6 = false;
    bool is_loopback = false;

    [[nodiscard]] bool operator==(const UdpEndpoint&) const noexcept = default;
    [[nodiscard]] std::string to_ip_string() const;
};

struct UdpPacketMeta {
    UdpEndpoint peer{};
    bool truncated = false; // A truncated packet always reports size zero.
    std::size_t size = 0;
    std::uint8_t* data = nullptr; // Mutable until the next receive, null on truncation.
};

namespace detail { struct UdpReceiveState; }

// Single-reader batch. The caller's packet buffers must stay in place until
// destruction. Only completed entries in the returned prefix are readable.
class UdpReceiveBatch {
public:
    UdpReceiveBatch(std::span<std::uint8_t* const> bufs, std::size_t buf_cap);
    ~UdpReceiveBatch();

    // Optional Linux UDP_GRO for a dedicated socket. On success the socket
    // must stay open and exclusive to this reader until its destruction.
    // Read from UdpPacketMeta::data, which may point into a coalesced buffer.
    // Drain buffered datagrams before waiting for more network activity.
    static constexpr std::size_t CoalescedSlots = 8;
    [[nodiscard]] bool enable_coalescing(int fd) noexcept;
    [[nodiscard]] bool buffered() const noexcept;
    [[nodiscard]] std::size_t receive(int fd, std::span<UdpPacketMeta> meta, bool& would_block) noexcept;

private:
    std::unique_ptr<detail::UdpReceiveState> state_;
};

[[nodiscard]] int create_nonblocking_udp_listener(std::string_view bind_host, std::uint16_t port, bool reuse_port = true);
[[nodiscard]] int create_nonblocking_udp_client(bool ipv6 = false);
[[nodiscard]] std::optional<UdpEndpoint> udp_endpoint_from_ip(std::string_view ip, std::uint16_t port) noexcept;
[[nodiscard]] std::ptrdiff_t udp_recvfrom_nonblocking(
    int fd,
    std::span<std::uint8_t> buf,
    UdpEndpoint& out_peer,
    bool& would_block) noexcept;
[[nodiscard]] std::ptrdiff_t udp_sendto_nonblocking(
    int fd,
    std::span<const std::uint8_t> buf,
    const UdpEndpoint& peer,
    bool& would_block) noexcept;
[[nodiscard]] std::size_t udp_recv_batch(
    int fd,
    std::span<std::uint8_t*> bufs,
    std::size_t buf_cap,
    std::span<UdpPacketMeta> out_meta,
    bool& would_block) noexcept;

struct UdpTxDatagram {
    const std::uint8_t* data = nullptr;
    std::size_t size = 0;
    UdpEndpoint peer{};
};

[[nodiscard]] std::size_t udp_send_batch(
    int fd,
    std::span<const UdpTxDatagram> datagrams,
    bool& would_block) noexcept;

#if defined(__linux__)
// Segment ordered equal-size runs at the socket layer and report original datagrams accepted.
[[nodiscard]] std::size_t udp_send_segmented_batch(
    int fd,
    std::span<const UdpTxDatagram> datagrams,
    bool& would_block) noexcept;
#endif

// A batch holds the ciphertext between commit and socket submission. The caller
// supplies a contiguous arena with room for 64 maximum-size packets and must
// keep it stable. Previously accepted packets are never submitted twice.
class UdpSendBatch {
public:
    static constexpr std::size_t Capacity = 64;
    explicit UdpSendBatch(std::span<std::uint8_t> storage) noexcept
        : storage_(storage), packet_limit_(storage.size() / Capacity) {}
    UdpSendBatch(const UdpSendBatch&) = delete;
    UdpSendBatch& operator=(const UdpSendBatch&) = delete;

    [[nodiscard]] bool full() const noexcept { return end_ == Capacity; }
    [[nodiscard]] bool blocked() const noexcept { return blocked_; }
    [[nodiscard]] std::size_t pending() const noexcept { return end_ - first_; }

    [[nodiscard]] std::span<std::uint8_t> acquire() noexcept {
        if (full() || blocked_) return {};
        return storage_.subspan(used_, packet_limit_);
    }
    [[nodiscard]] bool commit(std::size_t n, const UdpEndpoint& peer) noexcept {
        if (full() || blocked_ || !packet_limit_ || n > packet_limit_) return false;
        packets_[end_++] = {storage_.data() + used_, n, peer};
        used_ += n;
        return true;
    }
    void clear() noexcept {
        first_ = end_ = used_ = 0;
        blocked_ = false;
    }

    // Submit returns the length of the accepted prefix. It may also set
    // would_block to suspend the batch at the first unaccepted datagram.
    // sendmmsg can report a short prefix without reporting the error on the
    // next entry. Retry just the suffix. Skip a failed destination on a hard
    // error so it cannot discard unrelated peers. Bound each pass to 64 calls.
    template<class Submit>
    [[nodiscard]] std::size_t drain(Submit&& submit) noexcept {
        std::size_t accepted = 0;
        while (first_ < end_) {
            bool would_block = false;
            const auto queue = std::span<const UdpTxDatagram>(packets_).subspan(first_, pending());
            const std::size_t sent = submit(queue, would_block);
            if (sent > queue.size()) break;
            accepted += sent;
            first_ += sent;
            if (first_ < end_ && would_block) {
                blocked_ = true;
                return accepted;
            }
            if (!sent) ++first_;
        }
        clear();
        return accepted;
    }
    [[nodiscard]] std::size_t send(int fd) noexcept;

private:
    std::array<UdpTxDatagram, Capacity> packets_;
    std::span<std::uint8_t> storage_;
    std::size_t packet_limit_;
    std::size_t first_ = 0, end_ = 0, used_ = 0;
    bool blocked_ = false;
};

// Subprocess execution with stdin/stdout capture and hard wall-clock timeout (for PDF toolchain & PluginWorker)
struct SubprocessResult {
    int exit_code = -1;
    bool timed_out = false;
    std::vector<std::uint8_t> stdout_bytes;
    std::vector<std::uint8_t> stderr_bytes;
};

[[nodiscard]] SubprocessResult run_subprocess(
    std::string_view executable,
    std::span<const std::string> args,
    std::span<const std::pair<std::string, std::string>> env,
    std::span<const std::uint8_t> stdin_bytes,
    int timeout_ms,
    std::size_t max_output_bytes = 32 * 1024 * 1024);

// OS-level isolated subprocess execution (macOS sandbox-exec Seatbelt / Linux rlimit + PR_SET_NO_NEW_PRIVS + seccomp/systemd-run)
struct SandboxPolicy {
    bool deny_network = true;
    bool deny_host_files = true;
    std::uint64_t cpu_seconds = 8;
    std::uint64_t memory_bytes = 512ULL * 1024 * 1024;
    std::uint64_t fsize_bytes = 32ULL * 1024 * 1024;
    std::uint64_t nofile_limit = 64;
    std::vector<std::string> allow_read_paths{};
    std::vector<std::string> allow_write_paths{};
    std::string work_dir{};
    std::vector<std::pair<std::string, std::string>> linux_read_only_mounts{};
};

[[nodiscard]] SubprocessResult run_sandboxed_subprocess(
    std::string_view executable,
    std::span<const std::string> args,
    std::span<const std::pair<std::string, std::string>> env,
    std::span<const std::uint8_t> stdin_bytes,
    int timeout_ms,
    const SandboxPolicy& policy,
    std::size_t max_output_bytes = 32 * 1024 * 1024);

// Resolve the running binary's canonical path (macOS _NSGetExecutablePath / Linux /proc/self/exe)
// and locate sibling executables (e.g. fsusblog-plugin-worker) independently of working directory.
[[nodiscard]] std::string current_executable_path();
[[nodiscard]] std::string resolve_sibling_executable(std::string_view name);

} // namespace fsus::sys
