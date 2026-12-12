module;

#include <arpa/inet.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <crt_externs.h>
#include <mach-o/dyld.h>
#include <pthread.h>
#include <sys/event.h>
#include <sys/qos.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <netinet/udp.h>
#if __has_include(<linux/openat2.h>)
#include <linux/openat2.h>
#include <sys/syscall.h>
#endif
#include <sys/epoll.h>
#include <sys/eventfd.h>
#include <sys/inotify.h>
#include <sys/prctl.h>
#include <sys/random.h>
#include <sys/sendfile.h>
#include <sys/sysinfo.h>
#endif
#if !defined(__APPLE__)
extern "C" {
extern char** environ;
}
#endif

module fsus.sys;

import std;
import fsus.types;

namespace fsus::sys {

namespace {

std::atomic<bool>* g_stop_flag = nullptr;

extern "C" void handle_term_signal(int) {
    if (g_stop_flag) {
        g_stop_flag->store(true, std::memory_order_release);
    }
}

[[nodiscard]] bool is_valid_rel_name(std::string_view rel) noexcept {
    if (rel.empty() || rel.size() > 255 || rel == "." || rel == "..") return false;
    for (char c : rel) {
        if (c == '/' || c == '\\' || c == '\0' || static_cast<unsigned char>(c) < 0x20) return false;
    }
    return true;
}

void validate_rel_name(std::string_view rel) {
    if (!is_valid_rel_name(rel)) {
        throw BusinessError(Rejection::Invalid, "Invalid relative path segment.");
    }
}

StatInfo stat_from_struct(const struct stat& st) noexcept {
    StatInfo info{};
    info.exists = true;
    info.is_regular = S_ISREG(st.st_mode);
    info.is_directory = S_ISDIR(st.st_mode);
    info.is_symlink = S_ISLNK(st.st_mode);
    info.mode = static_cast<std::uint32_t>(st.st_mode & 07777);
    info.size = static_cast<std::uint64_t>(st.st_size);
#if defined(__APPLE__)
    info.mtime_unix_ms = static_cast<std::int64_t>(st.st_mtimespec.tv_sec) * 1000LL +
                         static_cast<std::int64_t>(st.st_mtimespec.tv_nsec) / 1'000'000LL;
#else
    info.mtime_unix_ms = static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1000LL +
                         static_cast<std::int64_t>(st.st_mtim.tv_nsec) / 1'000'000LL;
#endif
    info.inode = static_cast<std::uint64_t>(st.st_ino);
    return info;
}

void set_cloexec_nonblock(int fd, bool nonblock) {
    int flags = ::fcntl(fd, F_GETFD, 0);
    if (flags >= 0) ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC);
    if (nonblock) {
        int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
    }
}

void configure_socket_common(int fd) noexcept {
#if defined(SO_NOSIGPIPE)
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    int nodelay = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nodelay, sizeof(nodelay));
#if defined(__linux__) && defined(TCP_QUICKACK)
    int quickack = 1;
    ::setsockopt(fd, IPPROTO_TCP, TCP_QUICKACK, &quickack, sizeof(quickack));
#endif
}

} // namespace

void fill_entropy(std::span<std::uint8_t> buf) {
#if defined(__APPLE__)
    ::arc4random_buf(buf.data(), buf.size());
#else
    std::size_t off = 0;
    while (off < buf.size()) {
        ssize_t n = ::getrandom(buf.data() + off, buf.size() - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("OS CSPRNG getrandom failed");
        }
        off += static_cast<std::size_t>(n);
    }
#endif
}

std::optional<std::string> getenv_opt(std::string_view name) {
    std::string key(name);
    const char* val = ::getenv(key.c_str());
    if (!val) return std::nullopt;
    return std::string(val);
}

std::vector<std::pair<std::string, std::string>> environ_list() {
    std::vector<std::pair<std::string, std::string>> out;
#if defined(__APPLE__)
    char** envp = *_NSGetEnviron();
#else
    char** envp = ::environ;
#endif
    if (!envp) return out;
    for (char** p = envp; *p != nullptr; ++p) {
        std::string_view entry(*p);
        auto eq = entry.find('=');
        if (eq != std::string_view::npos) {
            out.emplace_back(std::string(entry.substr(0, eq)), std::string(entry.substr(eq + 1)));
        }
    }
    return out;
}

std::int32_t current_pid() noexcept {
    return static_cast<std::int32_t>(::getpid());
}

void install_termination_handlers(std::atomic<bool>* stop_flag) noexcept {
    g_stop_flag = stop_flag;
    ::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_handler = handle_term_signal;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0;
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
}

void set_thread_io_priority() noexcept {
#if defined(__APPLE__)
    (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#elif defined(__linux__)
    (void)::setpriority(PRIO_PROCESS, 0, -2);
#endif
}

void set_thread_worker_priority() noexcept {
#if defined(__APPLE__)
    (void)::pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
#elif defined(__linux__)
    (void)::setpriority(PRIO_PROCESS, 0, 5);
#endif
}

namespace detail {
namespace {

thread_local bool g_in_cpu_batch_worker = false;

class PersistentCpuBatchPool {
public:
    PersistentCpuBatchPool() noexcept = default;
    ~PersistentCpuBatchPool() noexcept {
        {
            std::lock_guard lk(mu_);
            stop_ = true;
        }
        cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
    }

    void run(std::size_t count, std::size_t worker_count, void (*thunk)(void*, std::size_t), void* ctx) {
        if (worker_count <= 1 || g_in_cpu_batch_worker) {
            for (std::size_t i = 0; i < count; ++i) thunk(ctx, i);
            return;
        }
        std::unique_lock caller_lk(caller_mu_, std::try_to_lock);
        if (!caller_lk.owns_lock()) {
            // Another thread currently owns the shared helper pool; finish inline without blocking.
            for (std::size_t i = 0; i < count; ++i) thunk(ctx, i);
            return;
        }

        const std::size_t want_helpers = std::min(worker_count, kMaxBatchWorkers) - 1;
        while (workers_.size() < want_helpers) {
            const std::size_t wid = workers_.size() + 1;
            try {
                workers_.emplace_back([this, wid]() { worker_loop(wid); });
            } catch (const std::system_error&) {
                break;
            }
        }
        const std::size_t active_helpers = std::min(want_helpers, workers_.size());
        if (active_helpers == 0) {
            for (std::size_t i = 0; i < count; ++i) thunk(ctx, i);
            return;
        }

        {
            std::lock_guard lk(mu_);
            active_thunk_ = thunk;
            active_ctx_ = ctx;
            active_count_ = count;
            active_helpers_ = active_helpers;
            // Use chunk=1 for heavy/medium batches (<= 512 items, e.g. SLH-DSA 16-leaf subtrees & FORS)
            // so slower Efficiency cores on heterogeneous CPUs never stall the tail with multi-item chunks.
            active_chunk_ = (count <= 512)
                ? 1
                : std::clamp<std::size_t>(count / ((active_helpers + 1) * 16), 1, 16);
            next_idx_.store(0, std::memory_order_relaxed);
            remaining_helpers_.store(active_helpers, std::memory_order_relaxed);
            errors_.fill(nullptr);
            ++gen_;
        }
        cv_.notify_all();

        drain_work(0, thunk, ctx, count, active_chunk_);

        {
            std::unique_lock lk(mu_);
            done_cv_.wait(lk, [this]() {
                return remaining_helpers_.load(std::memory_order_acquire) == 0;
            });
        }

        for (std::size_t i = 0; i <= active_helpers; ++i) {
            if (errors_[i]) std::rethrow_exception(errors_[i]);
        }
    }

private:
    void drain_work(std::size_t wid, void (*thunk)(void*, std::size_t), void* ctx, std::size_t count, std::size_t chunk) noexcept {
        try {
            const std::size_t step = std::max<std::size_t>(1, chunk);
            for (;;) {
                const auto first = next_idx_.fetch_add(step, std::memory_order_relaxed);
                if (first >= count) break;
                const auto end = std::min(count, first + step);
                for (std::size_t i = first; i < end; ++i) thunk(ctx, i);
            }
        } catch (...) {
            errors_[wid] = std::current_exception();
        }
    }

    void worker_loop(std::size_t wid) noexcept {
        g_in_cpu_batch_worker = true;
#if defined(__APPLE__)
        // Synchronous CPU batch helpers must run on Performance cores alongside the caller,
        // not QOS_CLASS_UTILITY (which pins helper threads onto slower Efficiency cores).
        (void)::pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        std::uint64_t my_gen = 0;
        for (;;) {
            void (*thunk)(void*, std::size_t) = nullptr;
            void* ctx = nullptr;
            std::size_t count = 0;
            std::size_t chunk = 4;
            {
                std::unique_lock lk(mu_);
                cv_.wait(lk, [&]() { return stop_ || gen_ != my_gen; });
                if (stop_) return;
                my_gen = gen_;
                if (wid > active_helpers_) continue;
                thunk = active_thunk_;
                ctx = active_ctx_;
                count = active_count_;
                chunk = active_chunk_;
            }
            drain_work(wid, thunk, ctx, count, chunk);
            if (remaining_helpers_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard lk(mu_);
                done_cv_.notify_one();
            }
        }
    }

    std::mutex caller_mu_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable done_cv_;
    std::vector<std::thread> workers_;
    bool stop_ = false;
    std::uint64_t gen_ = 0;
    void (*active_thunk_)(void*, std::size_t) = nullptr;
    void* active_ctx_ = nullptr;
    std::size_t active_count_ = 0;
    std::size_t active_helpers_ = 0;
    std::size_t active_chunk_ = 4;
    std::atomic<std::size_t> next_idx_{0};
    std::atomic<std::size_t> remaining_helpers_{0};
    std::array<std::exception_ptr, kMaxBatchWorkers> errors_{};
};

} // namespace

void run_cpu_batch_pooled(
    std::size_t count,
    std::size_t worker_count,
    void (*thunk)(void*, std::size_t),
    void* ctx) {
    static PersistentCpuBatchPool pool;
    pool.run(count, worker_count, thunk, ctx);
}
} // namespace detail

FileFd FileFd::duplicate() const {
    if (!valid()) return {};
    int fd;
    do {
        fd = ::fcntl(fd_, F_DUPFD_CLOEXEC, 0);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) throw std::runtime_error("Cannot duplicate file descriptor");
    return FileFd(fd);
}

void FileFd::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

std::vector<std::uint8_t> FileFd::read_all(std::size_t max_bytes) const {
    if (fd_ < 0) throw std::runtime_error("Invalid FileFd");
    auto st = fstat_info();
    if (!st.is_regular) throw BusinessError(Rejection::Invalid, "Expected a regular file.");
    if (st.size > max_bytes) throw BusinessError(Rejection::Invalid, "File exceeds byte budget.");
    std::vector<std::uint8_t> out(static_cast<std::size_t>(st.size));
    std::size_t off = 0;
    while (off < out.size()) {
        ssize_t n = ::pread(fd_, out.data() + off, out.size() - off, static_cast<off_t>(off));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("pread failed");
        }
        if (n == 0) break;
        off += static_cast<std::size_t>(n);
    }
    out.resize(off);
    return out;
}

std::size_t FileFd::pread_exact(std::span<std::uint8_t> dst, std::uint64_t offset) const {
    std::size_t total = 0;
    while (total < dst.size()) {
        ssize_t n = ::pread(fd_, dst.data() + total, dst.size() - total, static_cast<off_t>(offset + total));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("pread failed");
        }
        if (n == 0) break;
        total += static_cast<std::size_t>(n);
    }
    return total;
}

void FileFd::write_all(std::span<const std::uint8_t> src) const {
    std::size_t off = 0;
    while (off < src.size()) {
        ssize_t n = ::write(fd_, src.data() + off, src.size() - off);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("write failed");
        }
        off += static_cast<std::size_t>(n);
    }
}

void FileFd::pwrite_all(std::span<const std::uint8_t> src, std::uint64_t offset) const {
    std::size_t off = 0;
    while (off < src.size()) {
        ssize_t n = ::pwrite(fd_, src.data() + off, src.size() - off, static_cast<off_t>(offset + off));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("pwrite failed");
        }
        off += static_cast<std::size_t>(n);
    }
}

void FileFd::fsync_data() const {
    if (fd_ >= 0) {
#if defined(__APPLE__)
        if (::fcntl(fd_, F_FULLFSYNC) < 0) ::fsync(fd_);
#else
        ::fdatasync(fd_);
#endif
    }
}

StatInfo FileFd::fstat_info() const {
    struct stat st{};
    if (fd_ < 0 || ::fstat(fd_, &st) != 0) return StatInfo{};
    return stat_from_struct(st);
}

void FileFd::fchmod_mode(std::uint32_t mode) const {
    if (fd_ < 0 || ::fchmod(fd_, static_cast<mode_t>(mode)) != 0) {
        throw std::runtime_error("fchmod failed");
    }
}

void FileFd::preallocate(std::uint64_t size) const {
    if (fd_ < 0) throw std::runtime_error("Invalid FileFd for preallocate");
#if defined(__APPLE__)
    fstore_t fs{};
    fs.fst_flags = F_ALLOCATECONTIG;
    fs.fst_posmode = F_PEOFPOSMODE;
    fs.fst_offset = 0;
    fs.fst_length = static_cast<off_t>(size);
    if (::fcntl(fd_, F_PREALLOCATE, &fs) < 0) {
        fs.fst_flags = F_ALLOCATEALL;
        (void)::fcntl(fd_, F_PREALLOCATE, &fs);
    }
    if (::ftruncate(fd_, static_cast<off_t>(size)) != 0) {
        throw std::runtime_error("ftruncate failed");
    }
#elif defined(__linux__)
    if (::posix_fallocate(fd_, 0, static_cast<off_t>(size)) != 0) {
        if (::ftruncate(fd_, static_cast<off_t>(size)) != 0) {
            throw std::runtime_error("ftruncate failed");
        }
    }
#else
    if (::ftruncate(fd_, static_cast<off_t>(size)) != 0) {
        throw std::runtime_error("ftruncate failed");
    }
#endif
}

FileFd FileFd::create_unlinked_temp(std::string_view dir_hint) {
    std::string dir(dir_hint);
    if (dir.empty()) {
        if (auto t = getenv_opt("TMPDIR"); t && !t->empty()) dir = *t;
        else dir = "/tmp";
    }
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    for (int attempt = 0; attempt < 32; ++attempt) {
        std::array<std::uint8_t, 12> rnd{};
        fill_entropy(rnd);
        std::string path = std::format("{}/.fsus_spool_{}", dir, to_lower_hex(rnd));
        int fd = ::open(path.c_str(), O_RDWR | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        if (fd >= 0) {
            (void)::unlink(path.c_str());
            return FileFd(fd);
        }
        if (errno != EEXIST) {
            throw std::runtime_error("Failed to create unlinked temp file in " + dir);
        }
    }
    throw std::runtime_error("Exhausted attempts creating unlinked temp file");
}

MmapView::~MmapView() { unmap(); }

MmapView& MmapView::operator=(MmapView&& other) noexcept {
    if (this != &other) {
        unmap();
        data_ = std::exchange(other.data_, nullptr);
        size_ = std::exchange(other.size_, 0);
    }
    return *this;
}

void MmapView::unmap() noexcept {
    if (data_ != nullptr && size_ > 0) {
        ::munmap(const_cast<std::uint8_t*>(data_), size_);
    }
    data_ = nullptr;
    size_ = 0;
}

MmapView MmapView::map_readonly(const FileFd& file, std::size_t max_bytes) {
    auto st = file.fstat_info();
    if (!st.is_regular || st.size == 0) return MmapView{};
    if (st.size > max_bytes) throw BusinessError(Rejection::Invalid, "Mapped file exceeds byte budget.");
    void* ptr = ::mmap(nullptr, static_cast<std::size_t>(st.size), PROT_READ, MAP_PRIVATE, file.native(), 0);
    if (ptr == MAP_FAILED) throw std::runtime_error("mmap failed");
    MmapView view;
    view.data_ = static_cast<const std::uint8_t*>(ptr);
    view.size_ = static_cast<std::size_t>(st.size);
    return view;
}

std::uint64_t available_memory_bytes() noexcept {
    std::uint64_t host_mem = 0;
#if defined(__APPLE__)
    std::size_t sz = sizeof(host_mem);
    int mib[2] = {CTL_HW, HW_MEMSIZE};
    if (::sysctl(mib, 2, &host_mem, &sz, nullptr, 0) != 0) host_mem = 0;
#elif defined(__linux__)
    // Check cgroup v2 memory.max first for container-aware cache residency scaling (V1 parity)
    auto read_cg = [](const char* p) noexcept -> std::uint64_t {
        int fd = ::open(p, O_RDONLY | O_CLOEXEC);
        if (fd < 0) return 0;
        char buf[64]{};
        ssize_t n = ::read(fd, buf, sizeof(buf) - 1);
        ::close(fd);
        if (n <= 0) return 0;
        std::string_view sv(buf, static_cast<std::size_t>(n));
        while (!sv.empty() && (sv.back() == '\n' || sv.back() == '\r' || sv.back() == ' ')) sv.remove_suffix(1);
        if (sv == "max") return 0;
        std::uint64_t v = 0;
        auto [ep, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), v);
        if (ec == std::errc{} && ep == sv.data() + sv.size() && v > 0 && v < (1ULL << 50)) return v;
        return 0;
    };
    struct sysinfo si{};
    if (::sysinfo(&si) == 0) host_mem = static_cast<std::uint64_t>(si.totalram) * static_cast<std::uint64_t>(si.mem_unit);
    std::uint64_t cg = read_cg("/sys/fs/cgroup/memory.max");
    if (cg == 0) cg = read_cg("/sys/fs/cgroup/memory/memory.limit_in_bytes");
    if (cg > 0 && (host_mem == 0 || cg < host_mem)) host_mem = cg;
#endif
    return host_mem > 0 ? host_mem : (2ULL * 1024ULL * 1024ULL * 1024ULL);
}

DirFd::~DirFd() { close(); }

DirFd& DirFd::operator=(DirFd&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

void DirFd::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

DirFd DirFd::open_dir(std::string_view abs_path, bool create_0700, bool require_0700) {
    if (abs_path.empty() || abs_path.front() != '/') {
        throw std::runtime_error("Directory path must be absolute: " + std::string(abs_path));
    }
    std::string p(abs_path);
    if (create_0700) {
        std::filesystem::path fsp(p);
        if (fsp.has_parent_path()) {
            std::error_code ec;
            std::filesystem::create_directories(fsp.parent_path(), ec);
        }
        if (::mkdir(p.c_str(), 0700) != 0 && errno != EEXIST) {
            throw std::runtime_error("Failed to create directory: " + p);
        }
    }
    int flags = O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW;
    int fd = ::open(p.c_str(), flags);
    if (fd < 0) {
        throw std::runtime_error("Failed to open directory without symlinks: " + p);
    }
    DirFd dir(fd);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) {
        throw std::runtime_error("Target is not a directory: " + p);
    }
    if (create_0700 && (st.st_mode & 0777) != 0700) {
        ::fchmod(fd, 0700);
        ::fstat(fd, &st);
    }
    if (require_0700 && (st.st_mode & 0077) != 0) {
        throw std::runtime_error("Directory permissions must disallow group/other access (0700): " + p);
    }
    return dir;
}

std::optional<DirFd> DirFd::try_open_dir(std::string_view abs_path, bool require_0700) noexcept {
    if (abs_path.empty() || abs_path.front() != '/' || abs_path.size() >= 4096 ||
        std::memchr(abs_path.data(), '\0', abs_path.size()) != nullptr) {
        return std::nullopt;
    }
    char path_buf[4096];
    std::memcpy(path_buf, abs_path.data(), abs_path.size());
    path_buf[abs_path.size()] = '\0';
    int fd = ::open(path_buf, O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return std::nullopt;
    DirFd dir(fd);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISDIR(st.st_mode)) return std::nullopt;
    if (require_0700 && (st.st_mode & 0077) != 0) return std::nullopt;
    return dir;
}

std::optional<RegularFile> try_open_static_file(std::string_view root, std::string_view relative) {
    if (root.empty() || root.front() != '/' || root.contains('\0') ||
        relative.empty() || relative.front() == '/' || relative.back() == '/' ||
        relative.contains("..") || std::ranges::any_of(relative, [](unsigned char c) { return c < 0x20 || c == '\\'; })) {
        return std::nullopt;
    }
    while (root.size() > 1 && root.back() == '/') root.remove_suffix(1);
    if (root.size() + 1 + relative.size() >= 4096) return std::nullopt;
    char path_buf[4096];
    std::memcpy(path_buf, root.data(), root.size());
    path_buf[root.size()] = '/';
    std::memcpy(path_buf + root.size() + 1, relative.data(), relative.size());
    path_buf[root.size() + 1 + relative.size()] = '\0';
    constexpr int flags = O_RDONLY | O_CLOEXEC | O_NONBLOCK;
    FileFd file;
#if defined(__APPLE__) && defined(O_NOFOLLOW_ANY)
    file = FileFd(::open(path_buf, flags | O_NOFOLLOW_ANY));
    if (!file.valid() && errno != ELOOP && errno != EINVAL) return std::nullopt;
#elif defined(__linux__) && defined(SYS_openat2) && defined(RESOLVE_NO_SYMLINKS)
    const struct open_how how{.flags = flags, .mode = 0, .resolve = RESOLVE_NO_SYMLINKS};
    file = FileFd(static_cast<int>(::syscall(SYS_openat2, AT_FDCWD, path_buf, &how, sizeof(how))));
    if (!file.valid() && errno != ELOOP && errno != ENOSYS && errno != EPERM) return std::nullopt;
#endif
    if (!file.valid()) {
        // Older kernels and trusted symlink ancestors of the configured root use an anchored walk.
        // This name-based check rejects misses cheaply; only fstat below authorizes the response.
        struct stat hint{};
        if (::lstat(path_buf, &hint) != 0 || !S_ISREG(hint.st_mode)) return std::nullopt;
        constexpr int directory_flags = O_RDONLY | O_CLOEXEC | O_DIRECTORY | O_NOFOLLOW;
        char root_buf[4096];
        std::memcpy(root_buf, root.data(), root.size());
        root_buf[root.size()] = '\0';
        DirFd dir(::open(root_buf, directory_flags));
        if (!dir.valid()) return std::nullopt;
        char comp_buf[512];
        for (auto slash = relative.find('/'); slash != std::string_view::npos; slash = relative.find('/')) {
            const auto component = relative.substr(0, slash);
            relative.remove_prefix(slash + 1);
            if (component.empty() || component == ".") continue;
            if (component.size() >= sizeof(comp_buf)) return std::nullopt;
            std::memcpy(comp_buf, component.data(), component.size());
            comp_buf[component.size()] = '\0';
            dir = DirFd(::openat(dir.native(), comp_buf, directory_flags));
            if (!dir.valid()) return std::nullopt;
        }
        if (relative.size() >= sizeof(comp_buf)) return std::nullopt;
        std::memcpy(comp_buf, relative.data(), relative.size());
        comp_buf[relative.size()] = '\0';
        file = FileFd(::openat(dir.native(), comp_buf, flags | O_NOFOLLOW));
    }
    struct stat st{};
    if (!file.valid() || ::fstat(file.native(), &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return std::nullopt;
    }
#if defined(__APPLE__)
    const std::int64_t mtime_ns = static_cast<std::int64_t>(st.st_mtimespec.tv_sec) * 1'000'000'000LL +
                                  static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
    const std::int64_t mtime_ns = static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1'000'000'000LL +
                                  static_cast<std::int64_t>(st.st_mtim.tv_nsec);
#endif
    return RegularFile{
        std::move(file),
        static_cast<std::size_t>(st.st_size),
        static_cast<std::uint64_t>(st.st_dev),
        static_cast<std::uint64_t>(st.st_ino),
        mtime_ns,
    };
}

std::optional<StaticFileStat> try_stat_static_file_at(int dir_fd, std::string_view basename) noexcept {
    if (dir_fd < 0 || basename.empty() || basename.size() >= 256 ||
        basename.contains('/') || basename.contains('\0') || basename == "." || basename == "..") {
        return std::nullopt;
    }
    char name_buf[256];
    std::memcpy(name_buf, basename.data(), basename.size());
    name_buf[basename.size()] = '\0';
    struct stat st{};
    if (::fstatat(dir_fd, name_buf, &st, AT_SYMLINK_NOFOLLOW) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
        return std::nullopt;
    }
#if defined(__APPLE__)
    const std::int64_t mtime_ns = static_cast<std::int64_t>(st.st_mtimespec.tv_sec) * 1'000'000'000LL +
                                  static_cast<std::int64_t>(st.st_mtimespec.tv_nsec);
#else
    const std::int64_t mtime_ns = static_cast<std::int64_t>(st.st_mtim.tv_sec) * 1'000'000'000LL +
                                  static_cast<std::int64_t>(st.st_mtim.tv_nsec);
#endif
    return StaticFileStat{
        static_cast<std::size_t>(st.st_size),
        static_cast<std::uint64_t>(st.st_dev),
        static_cast<std::uint64_t>(st.st_ino),
        mtime_ns,
    };
}

DirWatcher::DirWatcher() noexcept {
#if defined(__linux__)
    watch_fd_ = ::inotify_init1(IN_NONBLOCK | IN_CLOEXEC);
#elif defined(__APPLE__)
    watch_fd_ = ::kqueue();
    if (watch_fd_ >= 0) set_cloexec_nonblock(watch_fd_, false);
#endif
}

DirWatcher::~DirWatcher() noexcept {
    for (int fd : dir_fds_) {
        if (fd >= 0) ::close(fd);
    }
    dir_fds_.clear();
    if (watch_fd_ >= 0) {
        ::close(watch_fd_);
        watch_fd_ = -1;
    }
}

bool DirWatcher::watch_dir(std::string_view dir_path) noexcept {
    if (watch_fd_ < 0 || dir_path.empty() || dir_path.size() >= 4096 || dir_path.contains('\0')) return false;
    for (const auto& existing : watched_paths_) {
        if (existing == dir_path) return true;
    }
    if (watched_paths_.size() >= 64) return false; // Bound kernel watch descriptors
    char path_buf[4096];
    std::memcpy(path_buf, dir_path.data(), dir_path.size());
    path_buf[dir_path.size()] = '\0';
#if defined(__linux__)
    constexpr std::uint32_t kMask =
        IN_MOVED_TO | IN_MOVED_FROM | IN_CREATE | IN_DELETE | IN_CLOSE_WRITE | IN_MODIFY | IN_ATTRIB | IN_MOVE_SELF | IN_DELETE_SELF;
    const int wd = ::inotify_add_watch(watch_fd_, path_buf, kMask);
    if (wd < 0) return false;
    watched_paths_.emplace_back(dir_path);
    return true;
#elif defined(__APPLE__)
    const int dfd = ::open(path_buf, O_EVTONLY | O_CLOEXEC | O_DIRECTORY);
    if (dfd < 0) return false;
    struct kevent kev{};
    constexpr unsigned int kNotes = NOTE_WRITE | NOTE_RENAME | NOTE_DELETE | NOTE_ATTRIB | NOTE_EXTEND | NOTE_REVOKE;
    EV_SET(&kev, static_cast<std::uintptr_t>(dfd), EVFILT_VNODE, EV_ADD | EV_CLEAR, kNotes, 0, nullptr);
    if (::kevent(watch_fd_, &kev, 1, nullptr, 0, nullptr) != 0) {
        ::close(dfd);
        return false;
    }
    dir_fds_.push_back(dfd);
    watched_paths_.emplace_back(dir_path);
    return true;
#else
    return false;
#endif
}

bool DirWatcher::has_pending_nonblocking() const noexcept {
    if (watch_fd_ < 0) return true;
    struct pollfd pfd{};
    pfd.fd = watch_fd_;
    pfd.events = POLLIN;
    int rc = 0;
    do {
        rc = ::poll(&pfd, 1, 0);
    } while (rc < 0 && errno == EINTR);
    if (rc < 0) return true; // Fail-closed on poll error
    return rc > 0 && (pfd.revents & (POLLIN | POLLERR | POLLHUP | POLLNVAL)) != 0;
}

bool DirWatcher::poll_dirty() noexcept {
    if (watch_fd_ < 0) return true;
#if defined(__linux__)
    alignas(8) char buf[4096];
    bool dirty = false;
    while (true) {
        const ssize_t n = ::read(watch_fd_, buf, sizeof(buf));
        if (n > 0) {
            dirty = true;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    return dirty;
#elif defined(__APPLE__)
    struct kevent evs[16];
    struct timespec zero_ts{0, 0};
    bool dirty = false;
    while (true) {
        const int n = ::kevent(watch_fd_, nullptr, 0, evs, 16, &zero_ts);
        if (n > 0) {
            dirty = true;
            if (n < 16) break;
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    return dirty;
#else
    return true;
#endif
}

FileFd DirFd::open_readonly_no_follow(std::string_view rel_name) const {
    validate_rel_name(rel_name);
    char name_buf[256];
    std::memcpy(name_buf, rel_name.data(), rel_name.size());
    name_buf[rel_name.size()] = '\0';
    int fd = ::openat(fd_, name_buf, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) {
        if (errno == ENOENT) throw BusinessError(Rejection::NotFound, "Object not found.");
        throw std::runtime_error("openat readonly failed");
    }
    FileFd out(fd);
    if (!out.fstat_info().is_regular) {
        throw BusinessError(Rejection::Invalid, "Target is not a regular file.");
    }
    return out;
}

std::optional<FileFd> DirFd::try_open_readonly_no_follow(
    std::string_view rel_name, std::size_t* out_size) const noexcept {
    if (fd_ < 0 || !is_valid_rel_name(rel_name)) return std::nullopt;
    char name_buf[256];
    std::memcpy(name_buf, rel_name.data(), rel_name.size());
    name_buf[rel_name.size()] = '\0';
    int fd = ::openat(fd_, name_buf, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) return std::nullopt;
    FileFd out(fd);
    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) return std::nullopt;
    if (out_size) *out_size = static_cast<std::size_t>(st.st_size);
    return out;
}

FileFd DirFd::create_exclusive_0600(std::string_view rel_name) const {
    validate_rel_name(rel_name);
    std::string name(rel_name);
    int fd = ::openat(fd_, name.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC | O_NOFOLLOW, 0600);
    if (fd < 0) {
        if (errno == EEXIST) throw BusinessError(Rejection::Conflict, "File already exists.");
        throw std::runtime_error("openat exclusive create failed");
    }
    return FileFd(fd);
}

FileFd DirFd::open_readwrite_no_follow(std::string_view rel_name, bool create_0600) const {
    validate_rel_name(rel_name);
    std::string name(rel_name);
    int flags = O_RDWR | O_CLOEXEC | O_NOFOLLOW | (create_0600 ? O_CREAT : 0);
    int fd = ::openat(fd_, name.c_str(), flags, 0600);
    if (fd < 0) {
        if (errno == ENOENT) throw BusinessError(Rejection::NotFound, "Object not found.");
        throw std::runtime_error("openat readwrite failed");
    }
    return FileFd(fd);
}

DirFd DirFd::open_subdir_no_follow(std::string_view rel_name, bool create_0700) const {
    validate_rel_name(rel_name);
    std::string name(rel_name);
    if (create_0700) {
        if (::mkdirat(fd_, name.c_str(), 0700) != 0 && errno != EEXIST) {
            throw std::runtime_error("mkdirat failed");
        }
    }
    int sub = ::openat(fd_, name.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC | O_NOFOLLOW);
    if (sub < 0) throw std::runtime_error("openat subdir failed");
    return DirFd(sub);
}

StatInfo DirFd::stat_no_follow(std::string_view rel_name) const {
    validate_rel_name(rel_name);
    std::string name(rel_name);
    struct stat st{};
    if (::fstatat(fd_, name.c_str(), &st, AT_SYMLINK_NOFOLLOW) != 0) {
        return StatInfo{};
    }
    return stat_from_struct(st);
}

void DirFd::atomic_write_file(std::string_view rel_name, std::span<const std::uint8_t> content) const {
    validate_rel_name(rel_name);
    std::array<std::uint8_t, 8> rnd{};
    fill_entropy(rnd);
    std::string tmp_name = std::format(".tmp.{}.{}", rel_name, to_lower_hex(rnd));
    try {
        {
            auto f = create_exclusive_0600(tmp_name);
            f.write_all(content);
            f.fsync_data();
        }
        rename_within(tmp_name, rel_name);
        fsync_dir();
    } catch (...) {
        unlink_file(tmp_name);
        throw;
    }
}

void DirFd::rename_within(std::string_view from_rel, std::string_view to_rel) const {
    validate_rel_name(from_rel);
    validate_rel_name(to_rel);
    std::string f(from_rel), t(to_rel);
    if (::renameat(fd_, f.c_str(), fd_, t.c_str()) != 0) {
        throw std::runtime_error("renameat failed");
    }
}

bool DirFd::unlink_file(std::string_view rel_name) const {
    validate_rel_name(rel_name);
    std::string name(rel_name);
    if (::unlinkat(fd_, name.c_str(), 0) == 0) return true;
    if (errno == ENOENT) return false;
    throw std::runtime_error("unlinkat failed");
}

void DirFd::fsync_dir() const {
    if (fd_ >= 0) ::fsync(fd_);
}

std::vector<std::string> DirFd::list_entries() const {
    int dup_fd = ::dup(fd_);
    if (dup_fd < 0) throw std::runtime_error("dup dirfd failed");
    DIR* dirp = ::fdopendir(dup_fd);
    if (!dirp) {
        ::close(dup_fd);
        throw std::runtime_error("fdopendir failed");
    }
    std::vector<std::string> names;
    while (struct dirent* ent = ::readdir(dirp)) {
        std::string_view n(ent->d_name);
        if (n == "." || n == "..") continue;
        names.emplace_back(n);
    }
    ::closedir(dirp);
    std::ranges::sort(names);
    return names;
}

StatInfo stat_path(std::string_view path, bool follow_symlinks) {
    std::string p(path);
    struct stat st{};
    int rc = follow_symlinks ? ::stat(p.c_str(), &st) : ::lstat(p.c_str(), &st);
    if (rc != 0) return StatInfo{};
    return stat_from_struct(st);
}

std::vector<std::uint8_t> read_file_secure_0600(std::string_view abs_path, std::size_t max_bytes) {
    if (abs_path.empty() || abs_path.front() != '/') {
        throw std::runtime_error("Key file path must be absolute");
    }
    std::string p(abs_path);
    int fd = ::open(p.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0) throw std::runtime_error("Failed to open secure key file: " + p);
    FileFd f(fd);
    auto st = f.fstat_info();
    if (!st.is_regular || (st.mode & 0077) != 0) {
        throw std::runtime_error("Secure key file must be a regular file with 0600/0400 permissions: " + p);
    }
    return f.read_all(max_bytes);
}

BlockingSocket::~BlockingSocket() { close(); }

BlockingSocket& BlockingSocket::operator=(BlockingSocket&& other) noexcept {
    if (this != &other) {
        close();
        fd_ = std::exchange(other.fd_, -1);
    }
    return *this;
}

void BlockingSocket::close() noexcept {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
}

BlockingSocket BlockingSocket::connect_tcp(std::string_view host, std::uint16_t port, int timeout_ms) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;

    std::string h(host);
    std::string port_str = std::to_string(port);
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(h.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        throw std::runtime_error("Failed to resolve TCP host: " + h);
    }

    int sock = -1;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        set_cloexec_nonblock(fd, true);
        configure_socket_common(fd);

        int rc = ::connect(fd, rp->ai_addr, rp->ai_addrlen);
        if (rc == 0) {
            sock = fd;
            break;
        }
        if (errno == EINPROGRESS) {
            struct pollfd pfd{fd, POLLOUT, 0};
            int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr > 0) {
                int err = 0;
                socklen_t elen = sizeof(err);
                if (::getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) == 0 && err == 0) {
                    sock = fd;
                    break;
                }
            }
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);

    if (sock < 0) {
        throw std::runtime_error(std::format("Failed to connect to {}:{}", host, port));
    }
    int fl = ::fcntl(sock, F_GETFL, 0);
    if (fl >= 0) ::fcntl(sock, F_SETFL, fl & ~O_NONBLOCK);
    BlockingSocket out(sock);
    out.set_timeout_ms(timeout_ms);
    return out;
}

BlockingSocket BlockingSocket::connect_unix(std::string_view socket_path, int timeout_ms) {
    struct sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(addr.sun_path)) {
        throw std::runtime_error("Unix domain socket path too long");
    }
    std::memcpy(addr.sun_path, socket_path.data(), socket_path.size());
    int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) throw std::runtime_error("socket(AF_UNIX) failed");
    set_cloexec_nonblock(fd, false);
#if defined(SO_NOSIGPIPE)
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
    // Raise AF_UNIX stream buffers from macOS 8 KiB default to 256 KiB so bulk PG scans & pipelines fill 64 KiB RX batches without context-switch stalls
    int sockbuf = 262144;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sockbuf, sizeof(sockbuf));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sockbuf, sizeof(sockbuf));
    if (::connect(fd, reinterpret_cast<const struct sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        throw std::runtime_error("Unix socket connect failed: " + std::string(socket_path));
    }
    BlockingSocket out(fd);
    out.set_timeout_ms(timeout_ms);
    return out;
}

void BlockingSocket::set_timeout_ms(int timeout_ms) {
    if (fd_ < 0) return;
    struct timeval tv{};
    if (timeout_ms > 0) {
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = (timeout_ms % 1000) * 1000;
    }
    ::setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
}

void BlockingSocket::write_all(std::span<const std::uint8_t> data) {
    std::size_t off = 0;
    while (off < data.size()) {
#if defined(MSG_NOSIGNAL)
        ssize_t n = ::send(fd_, data.data() + off, data.size() - off, MSG_NOSIGNAL);
#else
        ssize_t n = ::send(fd_, data.data() + off, data.size() - off, 0);
#endif
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Socket send failed");
        }
        off += static_cast<std::size_t>(n);
    }
}

void BlockingSocket::writev_all(std::span<const std::span<const std::uint8_t>> buffers) {
    if (buffers.empty()) return;
    std::size_t idx = 0;
    std::size_t cur_off = 0;
    while (idx < buffers.size()) {
        std::array<struct iovec, 64> iov;
        std::size_t cnt = 0;
        for (std::size_t j = idx; j < buffers.size() && cnt < iov.size(); ++j) {
            std::size_t start = (j == idx) ? cur_off : 0;
            if (start >= buffers[j].size()) continue;
            iov[cnt].iov_base = const_cast<std::uint8_t*>(buffers[j].data() + start);
            iov[cnt].iov_len = buffers[j].size() - start;
            ++cnt;
        }
        if (cnt == 0) break;
        ssize_t n = ::writev(fd_, iov.data(), static_cast<int>(cnt));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Socket writev failed");
        }
        std::size_t rem = static_cast<std::size_t>(n);
        while (idx < buffers.size() && rem > 0) {
            std::size_t avail = buffers[idx].size() - cur_off;
            if (rem < avail) {
                cur_off += rem;
                rem = 0;
            } else {
                rem -= avail;
                ++idx;
                cur_off = 0;
            }
        }
    }
}

void BlockingSocket::read_exact(std::span<std::uint8_t> dst) {
    std::size_t off = 0;
    while (off < dst.size()) {
        ssize_t n = ::recv(fd_, dst.data() + off, dst.size() - off, 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("Socket recv failed or timed out");
        }
        if (n == 0) {
            throw std::runtime_error("Peer closed socket unexpectedly");
        }
        off += static_cast<std::size_t>(n);
    }
}

std::size_t BlockingSocket::read_some(std::span<std::uint8_t> dst) {
    if (dst.empty()) return 0;
    while (true) {
        ssize_t n = ::recv(fd_, dst.data(), dst.size(), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == ETIMEDOUT) {
                throw std::runtime_error("Socket recv timed out");
            }
            throw std::runtime_error("Socket recv failed");
        }
        return static_cast<std::size_t>(n);
    }
}

std::ptrdiff_t BlockingSocket::try_read(std::span<std::uint8_t> dst, bool& blocked) noexcept {
    for (;;) {
        const auto n = ::recv(fd_, dst.data(), dst.size(), MSG_DONTWAIT);
        if (n < 0 && errno == EINTR) continue;
        blocked = n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
        return blocked ? 0 : n;
    }
}

std::ptrdiff_t BlockingSocket::try_write(std::span<const std::uint8_t> src, bool& blocked) noexcept {
    constexpr int flags = MSG_DONTWAIT
#if !defined(__APPLE__)
        | MSG_NOSIGNAL
#endif
        ;
    for (;;) {
        const auto n = ::send(fd_, src.data(), src.size(), flags);
        if (n < 0 && errno == EINTR) continue;
        blocked = n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK);
        return blocked ? 0 : n;
    }
}

std::size_t BlockingSocket::read_with_pending_write(
    std::span<std::uint8_t> dst, std::span<const std::uint8_t>& pending, int timeout_ms) {
    if (dst.empty()) return 0;
    if (pending.empty()) return read_some(dst);
    constexpr int kSendFlags = MSG_DONTWAIT
#if !defined(__APPLE__)
        | MSG_NOSIGNAL
#endif
        ;
    // Optimistic non-blocking drain avoids ::poll() completely whenever the pipeline write fits in SO_SNDBUF.
    while (!pending.empty()) {
        const auto slice = pending.first(std::min<std::size_t>(pending.size(), 64 * 1024));
        const auto n = ::send(fd_, slice.data(), slice.size(), kSendFlags);
        if (n > 0) {
            pending = pending.subspan(static_cast<std::size_t>(n));
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
        throw std::runtime_error("Socket duplex send failed");
    }
    if (pending.empty()) return read_some(dst);

    using Clock = std::chrono::steady_clock;
    const auto deadline = Clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        const auto left = std::chrono::ceil<std::chrono::milliseconds>(deadline - Clock::now()).count();
        if (timeout_ms > 0 && left <= 0) throw std::runtime_error("Socket duplex I/O timed out");
        struct pollfd event{fd_, static_cast<short>(POLLIN | (pending.empty() ? 0 : POLLOUT)), 0};
        const auto ready = ::poll(&event, 1, timeout_ms > 0 ? static_cast<int>(left) : -1);
        if (ready < 0 && errno == EINTR) continue;
        if (ready <= 0 || (event.revents & POLLNVAL)) throw std::runtime_error("Socket duplex poll failed or timed out");

        if (event.revents & POLLOUT && !pending.empty()) {
            const auto slice = pending.first(std::min<std::size_t>(pending.size(), 64 * 1024));
            const auto n = ::send(fd_, slice.data(), slice.size(), kSendFlags);
            if (n > 0) pending = pending.subspan(static_cast<std::size_t>(n));
            else if (n == 0 || (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR)) {
                throw std::runtime_error("Socket duplex send failed");
            }
        }
        if (event.revents & (POLLIN | POLLHUP | POLLERR)) {
            const auto n = ::recv(fd_, dst.data(), dst.size(), MSG_DONTWAIT);
            if (n >= 0) return static_cast<std::size_t>(n);
            if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
                throw std::runtime_error("Socket duplex recv failed");
            }
            if ((event.revents & (POLLHUP | POLLERR)) && errno != EINTR) {
                throw std::runtime_error("Socket duplex peer closed");
            }
        }
    }
}

bool BlockingSocket::poll_readable(int timeout_ms) const {
    struct pollfd pfd{fd_, POLLIN, 0};
    int r = ::poll(&pfd, 1, timeout_ms);
    return r > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR)) != 0;
}

EventPoller::EventPoller(WakeMode mode) : mode_(mode), armed_(mode == WakeMode::Always) {
#if defined(__APPLE__)
    wake_read_fd_ = -1;
    wake_write_fd_ = -1;

    poll_fd_ = ::kqueue();
    if (poll_fd_ < 0) {
        throw std::runtime_error("kqueue failed");
    }
    set_cloexec_nonblock(poll_fd_, false);
    // Use native kernel EVFILT_USER wakeup (zero pipe FDs, zero read()-drain syscalls on wakeup).
    struct kevent kev{};
    EV_SET(&kev, static_cast<std::uintptr_t>(1), EVFILT_USER, EV_ADD | EV_CLEAR, 0, 0, nullptr);
    if (::kevent(poll_fd_, &kev, 1, nullptr, 0, nullptr) != 0) {
        ::close(poll_fd_);
        poll_fd_ = -1;
        throw std::runtime_error("kqueue EVFILT_USER setup failed");
    }
#elif defined(__linux__)
    wake_read_fd_ = ::eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (wake_read_fd_ < 0) throw std::runtime_error("eventfd failed");
    wake_write_fd_ = -1;

    poll_fd_ = ::epoll_create1(EPOLL_CLOEXEC);
    if (poll_fd_ < 0) {
        ::close(wake_read_fd_);
        wake_read_fd_ = -1;
        throw std::runtime_error("epoll_create1 failed");
    }
    struct epoll_event ev{};
    ev.events = EPOLLIN;
    ev.data.u64 = std::numeric_limits<std::uint64_t>::max();
    if (::epoll_ctl(poll_fd_, EPOLL_CTL_ADD, wake_read_fd_, &ev) != 0) {
        ::close(wake_read_fd_);
        ::close(poll_fd_);
        throw std::runtime_error("epoll wake registration failed");
    }
#endif
}

EventPoller::~EventPoller() {
    pending_changes_.clear();
    if (poll_fd_ >= 0) ::close(poll_fd_);
    if (wake_read_fd_ >= 0) ::close(wake_read_fd_);
    if (wake_write_fd_ >= 0) ::close(wake_write_fd_);
}

EventPoller::TrackedFd* EventPoller::tracked_slot(int fd, bool create) {
    if (fd < 0) return nullptr;
    const std::size_t ufd = static_cast<std::size_t>(fd);
    const std::size_t page_idx = ufd >> kTrackedPageBits;
    if (page_idx >= kTrackedMaxPages) return nullptr;
    if (page_idx >= tracked_pages_.size()) {
        if (!create) return nullptr;
        tracked_pages_.resize(page_idx + 1);
    }
    auto& page = tracked_pages_[page_idx];
    if (!page) {
        if (!create) return nullptr;
        page = std::make_unique<std::array<TrackedFd, kTrackedPageSize>>();
    }
    return &(*page)[ufd & (kTrackedPageSize - 1)];
}

void EventPoller::add_or_modify(int fd, std::uint64_t user_data, bool want_read, bool want_write) {
    if (fd < 0) return;
    const std::uint8_t new_mask =
        static_cast<std::uint8_t>((want_read ? 1u : 0u) | (want_write ? 2u : 0u));
    TrackedFd* tr = tracked_slot(fd, true);
    if (tr && tr->registered && tr->user_data == user_data && tr->mask == new_mask) {
        return;
    }
#if defined(__APPLE__)
    struct kevent changes[2]{};
    int cnt = 0;
    const bool prev_reg = tr && tr->registered;
    const bool same_udata = prev_reg && tr->user_data == user_data;
    if (!same_udata || ((tr->mask & 1u) != 0) != want_read) {
        EV_SET(&changes[cnt++], fd, EVFILT_READ,
               want_read ? (EV_ADD | EV_ENABLE) : (EV_ADD | EV_DISABLE),
               0, 0, reinterpret_cast<void*>(user_data));
    }
    if (!same_udata || ((tr->mask & 2u) != 0) != want_write) {
        EV_SET(&changes[cnt++], fd, EVFILT_WRITE,
               want_write ? (EV_ADD | EV_ENABLE) : (EV_ADD | EV_DISABLE),
               0, 0, reinterpret_cast<void*>(user_data));
    }
    if (cnt > 0) {
        ::kevent(poll_fd_, changes, cnt, nullptr, 0, nullptr);
    }
#elif defined(__linux__)
    struct epoll_event ev{};
    ev.events = (want_read ? EPOLLIN : 0) | (want_write ? EPOLLOUT : 0);
    ev.data.u64 = user_data;
    if (tr && tr->registered) {
        if (::epoll_ctl(poll_fd_, EPOLL_CTL_MOD, fd, &ev) != 0 && errno == ENOENT) {
            ::epoll_ctl(poll_fd_, EPOLL_CTL_ADD, fd, &ev);
        }
    } else {
        if (::epoll_ctl(poll_fd_, EPOLL_CTL_ADD, fd, &ev) != 0 && errno == EEXIST) {
            ::epoll_ctl(poll_fd_, EPOLL_CTL_MOD, fd, &ev);
        }
    }
#endif
    if (tr) {
        tr->user_data = user_data;
        tr->desired_user_data = user_data;
        tr->mask = new_mask;
        tr->desired_mask = new_mask;
        tr->registered = true;
        tr->dirty = false;
    }
}

void EventPoller::remove(int fd) noexcept {
    if (fd < 0) return;
    bool was_registered = true;
    if (TrackedFd* tr = tracked_slot(fd, false)) {
        was_registered = tr->registered;
        *tr = TrackedFd{};
    } else if (static_cast<std::size_t>(fd) < (kTrackedMaxPages << kTrackedPageBits)) {
        was_registered = false;
    }
    if (!was_registered) return;
#if defined(__APPLE__)
    struct kevent changes[2]{};
    EV_SET(&changes[0], fd, EVFILT_READ, EV_DELETE, 0, 0, nullptr);
    EV_SET(&changes[1], fd, EVFILT_WRITE, EV_DELETE, 0, 0, nullptr);
    ::kevent(poll_fd_, changes, 2, nullptr, 0, nullptr);
#elif defined(__linux__)
    ::epoll_ctl(poll_fd_, EPOLL_CTL_DEL, fd, nullptr);
#endif
}

void EventPoller::queue_modify(int fd, std::uint64_t user_data, bool want_read, bool want_write) {
    if (fd < 0) return;
#if defined(__APPLE__)
    const std::uint8_t new_mask =
        static_cast<std::uint8_t>((want_read ? 1u : 0u) | (want_write ? 2u : 0u));
    TrackedFd* tr = tracked_slot(fd, true);
    if (tr && tr->registered && tr->user_data == user_data && tr->mask == new_mask) {
        return;
    }
    const bool prev_reg = tr && tr->registered;
    const bool same_udata = prev_reg && tr->user_data == user_data;
    const bool emit_r = !same_udata || (((tr->mask & 1u) != 0) != want_read);
    const bool emit_w = !same_udata || (((tr->mask & 2u) != 0) != want_write);
    const std::size_t add_cnt = static_cast<std::size_t>(emit_r) + static_cast<std::size_t>(emit_w);
    if (add_cnt > 0) {
        const std::size_t off = pending_changes_.size();
        pending_changes_.resize(off + add_cnt * sizeof(struct kevent));
        auto* ch = reinterpret_cast<struct kevent*>(pending_changes_.data() + off);
        std::size_t idx = 0;
        if (emit_r) {
            EV_SET(&ch[idx++], fd, EVFILT_READ,
                   want_read ? (EV_ADD | EV_ENABLE) : (EV_ADD | EV_DISABLE),
                   0, 0, reinterpret_cast<void*>(user_data));
        }
        if (emit_w) {
            EV_SET(&ch[idx++], fd, EVFILT_WRITE,
                   want_write ? (EV_ADD | EV_ENABLE) : (EV_ADD | EV_DISABLE),
                   0, 0, reinterpret_cast<void*>(user_data));
        }
    }
    if (tr) {
        tr->user_data = user_data;
        tr->mask = new_mask;
        tr->registered = true;
    }
#elif defined(__linux__)
    const std::uint8_t new_mask =
        static_cast<std::uint8_t>((want_read ? 1u : 0u) | (want_write ? 2u : 0u));
    TrackedFd* tr = tracked_slot(fd, true);
    if (!tr) {
        add_or_modify(fd, user_data, want_read, want_write);
        return;
    }
    tr->desired_user_data = user_data;
    tr->desired_mask = new_mask;
    if (!tr->dirty) {
        if (tr->registered && tr->user_data == user_data && tr->mask == new_mask) {
            return;
        }
        tr->dirty = true;
        pending_linux_dirty_.push_back(fd);
    }
#else
    add_or_modify(fd, user_data, want_read, want_write);
#endif
}

void EventPoller::queue_remove(int fd) noexcept {
    if (fd < 0) return;
#if defined(__APPLE__)
    // Strip any stale queued changelist entries for this fd without forcing a flush of other fds.
    if (!pending_changes_.empty()) {
        auto* ch = reinterpret_cast<struct kevent*>(pending_changes_.data());
        const std::size_t cnt = pending_changes_.size() / sizeof(struct kevent);
        std::size_t keep = 0;
        for (std::size_t i = 0; i < cnt; ++i) {
            if (static_cast<int>(ch[i].ident) != fd) {
                if (keep != i) ch[keep] = ch[i];
                ++keep;
            }
        }
        pending_changes_.resize(keep * sizeof(struct kevent));
    }
    remove(fd);
#else
    remove(fd);
#endif
}

void EventPoller::forget_closed_fd(int fd) noexcept {
    if (fd < 0) return;
#if defined(__APPLE__)
    if (TrackedFd* tr = tracked_slot(fd, false)) {
        *tr = TrackedFd{};
    }
    if (!pending_changes_.empty()) {
        auto* ch = reinterpret_cast<struct kevent*>(pending_changes_.data());
        const std::size_t cnt = pending_changes_.size() / sizeof(struct kevent);
        std::size_t keep = 0;
        for (std::size_t i = 0; i < cnt; ++i) {
            if (static_cast<int>(ch[i].ident) != fd) {
                if (keep != i) ch[keep] = ch[i];
                ++keep;
            }
        }
        pending_changes_.resize(keep * sizeof(struct kevent));
    }
#elif defined(__linux__)
    // Linux kernel automatically removes the file description from epoll when the final
    // fd is closed; avoid an unnecessary epoll_ctl(EPOLL_CTL_DEL) syscall right before close().
    if (TrackedFd* tr = tracked_slot(fd, false)) {
        *tr = TrackedFd{};
    }
#else
    remove(fd);
#endif
}

void EventPoller::wake() noexcept {
    // All operations on armed_ are RMWs. The next acquire exchange sees
    // the release sequence of every producer, even when wakes coalesce.
    if (!armed_.exchange(false, std::memory_order_release)) return;
#if defined(__APPLE__)
    struct kevent kev{};
    EV_SET(&kev, static_cast<std::uintptr_t>(1), EVFILT_USER, 0, NOTE_TRIGGER, 0, nullptr);
    while (::kevent(poll_fd_, &kev, 1, nullptr, 0, nullptr) < 0 && errno == EINTR) {}
#elif defined(__linux__)
    const std::uint64_t token = 1;
    while (::write(wake_read_fd_, &token, sizeof(token)) < 0 && errno == EINTR) {}
#else
    const std::uint8_t token = 1;
    while (::write(wake_write_fd_, &token, sizeof(token)) < 0 && errno == EINTR) {}
#endif
}

std::size_t EventPoller::wait(std::span<Event> out_events, int timeout_ms) {
    const std::int64_t timeout_ns = (timeout_ms < 0) ? -1LL : (static_cast<std::int64_t>(timeout_ms) * 1'000'000LL);
    return wait_ns(out_events, timeout_ns);
}

std::size_t EventPoller::wait_ns(std::span<Event> out_events, std::int64_t timeout_ns) {
    if (out_events.empty()) return 0;
#if defined(__APPLE__)
    const std::size_t need_bytes = out_events.size() * sizeof(struct kevent);
    if (scratch_events_.size() < need_bytes) scratch_events_.resize(need_bytes);
    auto* kevs = reinterpret_cast<struct kevent*>(scratch_events_.data());
    struct timespec ts{};
    struct timespec* tsp = nullptr;
    if (timeout_ns >= 0) {
        ts.tv_sec = static_cast<time_t>(timeout_ns / 1'000'000'000LL);
        ts.tv_nsec = static_cast<long>(timeout_ns % 1'000'000'000LL);
        tsp = &ts;
    }
    const struct kevent* ch_ptr = pending_changes_.empty()
        ? nullptr
        : reinterpret_cast<const struct kevent*>(pending_changes_.data());
    const int ch_cnt = static_cast<int>(pending_changes_.size() / sizeof(struct kevent));
    int n = ::kevent(poll_fd_, ch_ptr, ch_cnt, kevs, static_cast<int>(out_events.size()), tsp);
    if (mode_ == WakeMode::RecheckQueues) cancel_wait();
    pending_changes_.clear();
    if (n <= 0) return 0;
    std::size_t count = 0;
    for (int i = 0; i < n; ++i) {
        if (kevs[i].filter == EVFILT_USER) {
            // EV_CLEAR has already consumed the kernel trigger.
            if (mode_ == WakeMode::Always) enter_wait_check();
            continue;
        }
        if ((kevs[i].flags & EV_ERROR) != 0 && kevs[i].data != 0) {
            // Changelist receipt error (e.g., EV_ADD on already-closing fd) — skip cleanly
            continue;
        }
        int fd = static_cast<int>(kevs[i].ident);
        Event ev{};
        ev.fd = fd;
        ev.user_data = reinterpret_cast<std::uint64_t>(kevs[i].udata);
        ev.readable = (kevs[i].filter == EVFILT_READ);
        ev.writable = (kevs[i].filter == EVFILT_WRITE);
        ev.hangup_or_error = (kevs[i].flags & (EV_EOF | EV_ERROR)) != 0;
        out_events[count++] = ev;
    }
    return count;
#elif defined(__linux__)
    // Flush coalesced per-turn epoll_ctl diffs (cancels transient off->on toggles with zero syscalls!).
    if (!pending_linux_dirty_.empty()) {
        for (int dfd : pending_linux_dirty_) {
            TrackedFd* tr = tracked_slot(dfd, false);
            if (!tr || !tr->dirty) continue;
            tr->dirty = false;
            if (tr->registered && tr->user_data == tr->desired_user_data && tr->mask == tr->desired_mask) {
                continue;
            }
            struct epoll_event ev{};
            ev.events = ((tr->desired_mask & 1u) ? EPOLLIN : 0) | ((tr->desired_mask & 2u) ? EPOLLOUT : 0);
            ev.data.u64 = tr->desired_user_data;
            if (tr->registered) {
                if (::epoll_ctl(poll_fd_, EPOLL_CTL_MOD, dfd, &ev) != 0 && errno == ENOENT) {
                    ::epoll_ctl(poll_fd_, EPOLL_CTL_ADD, dfd, &ev);
                }
            } else {
                if (::epoll_ctl(poll_fd_, EPOLL_CTL_ADD, dfd, &ev) != 0 && errno == EEXIST) {
                    ::epoll_ctl(poll_fd_, EPOLL_CTL_MOD, dfd, &ev);
                }
            }
            tr->user_data = tr->desired_user_data;
            tr->mask = tr->desired_mask;
            tr->registered = true;
        }
        pending_linux_dirty_.clear();
    }
    const std::size_t need_bytes = out_events.size() * sizeof(struct epoll_event);
    if (scratch_events_.size() < need_bytes) scratch_events_.resize(need_bytes);
    auto* evs = reinterpret_cast<struct epoll_event*>(scratch_events_.data());
    int n = -1;
#if defined(SYS_epoll_pwait2)
    static std::atomic<bool> has_pwait2{true};
    if (timeout_ns >= 0 && timeout_ns < 50'000'000LL && has_pwait2.load(std::memory_order_relaxed)) {
        struct timespec ts{};
        ts.tv_sec = static_cast<time_t>(timeout_ns / 1'000'000'000LL);
        ts.tv_nsec = static_cast<long>(timeout_ns % 1'000'000'000LL);
        n = static_cast<int>(::syscall(SYS_epoll_pwait2, poll_fd_, evs, static_cast<int>(out_events.size()), &ts, nullptr, 0));
        if (n < 0 && errno == ENOSYS) {
            has_pwait2.store(false, std::memory_order_relaxed);
            const int fallback_ms = static_cast<int>((timeout_ns + 999'999LL) / 1'000'000LL);
            n = ::epoll_wait(poll_fd_, evs, static_cast<int>(out_events.size()), fallback_ms);
        }
    } else
#endif
    {
        const int timeout_ms = (timeout_ns < 0)
            ? -1
            : static_cast<int>(std::min<std::int64_t>((timeout_ns + 999'999LL) / 1'000'000LL, 2'000'000'000LL));
        n = ::epoll_wait(poll_fd_, evs, static_cast<int>(out_events.size()), timeout_ms);
    }
    if (mode_ == WakeMode::RecheckQueues) cancel_wait();
    if (n <= 0) return 0;
    std::size_t count = 0;
    for (int i = 0; i < n; ++i) {
        if (evs[i].data.u64 == std::numeric_limits<std::uint64_t>::max()) {
            // Drain the entire counter before rearming unconditional wakes.
            std::uint64_t drain = 0;
            while (::read(wake_read_fd_, &drain, sizeof(drain)) < 0 && errno == EINTR) {}
            if (mode_ == WakeMode::Always) enter_wait_check();
            continue;
        }
        Event ev{};
        ev.user_data = evs[i].data.u64;
        ev.fd = static_cast<int>(ev.user_data & 0xFFFFFFFFULL);
        ev.readable = (evs[i].events & EPOLLIN) != 0;
        ev.writable = (evs[i].events & EPOLLOUT) != 0;
        ev.hangup_or_error = (evs[i].events & (EPOLLHUP | EPOLLERR)) != 0;
        out_events[count++] = ev;
    }
    return count;
#endif
}

int create_nonblocking_listener(std::string_view bind_host, std::uint16_t port, int backlog) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;

    std::string h(bind_host.empty() ? "127.0.0.1" : bind_host);
    std::string p = std::to_string(port);
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(h.c_str(), p.c_str(), &hints, &res) != 0 || !res) {
        throw std::runtime_error("getaddrinfo failed for listener: " + h);
    }

    int listen_fd = -1;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        set_cloexec_nonblock(fd, true);
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#if defined(SO_REUSEPORT)
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#endif
        if (rp->ai_family == AF_INET6) {
            int v6only = (h == "::" || h == "[::]") ? 0 : 1;
            ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
        }
        if (::bind(fd, rp->ai_addr, rp->ai_addrlen) == 0 && ::listen(fd, backlog) == 0) {
            listen_fd = fd;
            break;
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);
    if (listen_fd < 0) {
        throw std::runtime_error(std::format("Failed to bind/listen on {}:{}", h, port));
    }
    return listen_fd;
}

std::uint16_t socket_local_port(int fd) {
    struct sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr*>(&ss), &slen) != 0) return 0;
    if (ss.ss_family == AF_INET) {
        return ntohs(reinterpret_cast<const struct sockaddr_in*>(&ss)->sin_port);
    }
    if (ss.ss_family == AF_INET6) {
        return ntohs(reinterpret_cast<const struct sockaddr_in6*>(&ss)->sin6_port);
    }
    return 0;
}

std::optional<AcceptedClient> accept_nonblocking(int listener_fd) {
    struct sockaddr_storage ss{};
    socklen_t slen = sizeof(ss);
#if defined(__linux__)
    int cfd = ::accept4(listener_fd, reinterpret_cast<struct sockaddr*>(&ss), &slen,
                        SOCK_NONBLOCK | SOCK_CLOEXEC);
    if (cfd < 0) return std::nullopt;
#else
    int cfd = ::accept(listener_fd, reinterpret_cast<struct sockaddr*>(&ss), &slen);
    if (cfd < 0) return std::nullopt;
    set_cloexec_nonblock(cfd, true);
#endif
    configure_socket_common(cfd);

    AcceptedClient client{};
    client.fd = cfd;
    char ipbuf[INET6_ADDRSTRLEN]{};
    if (ss.ss_family == AF_INET) {
        const auto* a4 = reinterpret_cast<const struct sockaddr_in*>(&ss);
        ::inet_ntop(AF_INET, &a4->sin_addr, ipbuf, sizeof(ipbuf));
        client.remote_ip = ipbuf;
        client.remote_port = ntohs(a4->sin_port);
        std::uint32_t host_ip = ntohl(a4->sin_addr.s_addr);
        client.is_loopback = ((host_ip & 0xFF000000u) == 0x7F000000u);
    } else if (ss.ss_family == AF_INET6) {
        const auto* a6 = reinterpret_cast<const struct sockaddr_in6*>(&ss);
        ::inet_ntop(AF_INET6, &a6->sin6_addr, ipbuf, sizeof(ipbuf));
        client.remote_ip = ipbuf;
        client.remote_port = ntohs(a6->sin6_port);
        if (IN6_IS_ADDR_LOOPBACK(&a6->sin6_addr)) {
            client.is_loopback = true;
        } else if (IN6_IS_ADDR_V4MAPPED(&a6->sin6_addr)) {
            std::uint32_t v4;
            std::memcpy(&v4, &a6->sin6_addr.s6_addr[12], 4);
            client.is_loopback = ((ntohl(v4) & 0xFF000000u) == 0x7F000000u);
        }
    }
    return client;
}

std::ptrdiff_t recv_nonblocking(int fd, std::span<std::uint8_t> buf, bool& would_block) noexcept {
    would_block = false;
    while (true) {
        ssize_t n = ::recv(fd, buf.data(), buf.size(), 0);
        if (n >= 0) return static_cast<std::ptrdiff_t>(n);
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return 0;
        }
        return -1;
    }
}

std::ptrdiff_t send_nonblocking(int fd, std::span<const std::uint8_t> buf, bool& would_block,
                                               bool more) noexcept {
    would_block = false;
    if (buf.empty()) return 0;
    int flags = 0;
#if defined(MSG_NOSIGNAL)
    flags |= MSG_NOSIGNAL;
#endif
#if defined(__linux__) && defined(MSG_MORE)
    if (more) flags |= MSG_MORE;
#else
    (void)more;
#endif
    while (true) {
        ssize_t n = ::send(fd, buf.data(), buf.size(), flags);
        if (n >= 0) return static_cast<std::ptrdiff_t>(n);
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return 0;
        }
        return -1;
    }
}

std::ptrdiff_t writev_nonblocking(int fd, std::span<const IoSpan> spans, bool& would_block) noexcept {
    would_block = false;
    if (spans.empty()) return 0;
    if (spans.size() == 1) {
        return send_nonblocking(fd, std::span<const std::uint8_t>(spans[0].data, spans[0].size), would_block);
    }
    std::array<struct iovec, 64> iov; // Only the populated prefix reaches writev.
    const std::size_t count = std::min<std::size_t>(spans.size(), iov.size());
    for (std::size_t i = 0; i < count; ++i) {
        iov[i].iov_base = const_cast<std::uint8_t*>(spans[i].data);
        iov[i].iov_len = spans[i].size;
    }
    while (true) {
        ssize_t n = ::writev(fd, iov.data(), static_cast<int>(count));
        if (n >= 0) return static_cast<std::ptrdiff_t>(n);
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return 0;
        }
        return -1;
    }
}

std::ptrdiff_t sendfile_nonblocking(int sock_fd, int file_fd, std::uint64_t offset, std::size_t count, bool& would_block) noexcept {
    would_block = false;
    if (count == 0) return 0;
#if defined(__APPLE__)
    off_t len = static_cast<off_t>(count);
    while (true) {
        int rc = ::sendfile(file_fd, sock_fd, static_cast<off_t>(offset), &len, nullptr, 0);
        if (rc == 0) return static_cast<std::ptrdiff_t>(len);
        if (errno == EINTR) {
            if (len > 0) return static_cast<std::ptrdiff_t>(len);
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return static_cast<std::ptrdiff_t>(len);
        }
        return -1;
    }
#elif defined(__linux__)
    off_t off = static_cast<off_t>(offset);
    while (true) {
        ssize_t sent = ::sendfile(sock_fd, file_fd, &off, count);
        if (sent >= 0) return static_cast<std::ptrdiff_t>(sent);
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return 0;
        }
        return -1;
    }
#endif
}

std::ptrdiff_t sendfile_with_headers_nonblocking(
    int sock_fd,
    std::span<const std::uint8_t> headers,
    int file_fd,
    std::uint64_t offset,
    std::size_t count,
    bool& would_block) noexcept {
    would_block = false;
    if (headers.empty()) {
        return sendfile_nonblocking(sock_fd, file_fd, offset, count, would_block);
    }
#if defined(__APPLE__)
    struct iovec hdr_iov{};
    hdr_iov.iov_base = const_cast<std::uint8_t*>(headers.data());
    hdr_iov.iov_len = headers.size();
    struct sf_hdtr hdtr{};
    hdtr.headers = &hdr_iov;
    hdtr.hdr_cnt = 1;
    hdtr.trailers = nullptr;
    hdtr.trl_cnt = 0;
    // Per macOS sendfile(2): when headers are supplied, len specifies total bytes across header + file.
    off_t len = static_cast<off_t>(headers.size() + count);
    while (true) {
        int rc = ::sendfile(file_fd, sock_fd, static_cast<off_t>(offset), &len, &hdtr, 0);
        if (rc == 0) return static_cast<std::ptrdiff_t>(len);
        if (errno == EINTR) {
            if (len > 0) return static_cast<std::ptrdiff_t>(len);
            continue;
        }
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return static_cast<std::ptrdiff_t>(len);
        }
        return -1;
    }
#elif defined(__linux__)
    int flags = MSG_DONTWAIT | MSG_NOSIGNAL;
#if defined(MSG_MORE)
    if (count > 0) flags |= MSG_MORE;
#endif
    std::size_t hdr_sent = 0;
    while (hdr_sent < headers.size()) {
        ssize_t n = ::send(sock_fd, headers.data() + hdr_sent, headers.size() - hdr_sent, flags);
        if (n > 0) {
            hdr_sent += static_cast<std::size_t>(n);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
            would_block = true;
            return static_cast<std::ptrdiff_t>(hdr_sent);
        }
        return -1;
    }
    if (count == 0) return static_cast<std::ptrdiff_t>(hdr_sent);
    bool sf_wb = false;
    const auto sf_n = sendfile_nonblocking(sock_fd, file_fd, offset, count, sf_wb);
    if (sf_n < 0) return -1;
    would_block = sf_wb;
    return static_cast<std::ptrdiff_t>(hdr_sent) + sf_n;
#endif
}

std::ptrdiff_t pread_fd(int file_fd, std::span<std::uint8_t> dst, std::uint64_t offset) noexcept {
    if (file_fd < 0 || dst.empty()) return 0;
    while (true) {
        const ssize_t n = ::pread(file_fd, dst.data(), dst.size(), static_cast<off_t>(offset));
        if (n >= 0) return static_cast<std::ptrdiff_t>(n);
        if (errno == EINTR) continue;
        return -1;
    }
}

void close_fd(int fd) noexcept {
    if (fd >= 0) ::close(fd);
}

namespace {

void configure_udp_socket(int fd, int family) noexcept {
    // Best-effort enlarge kernel UDP buffers (4 MiB -> 2 MiB -> 1 MiB) for QUIC burst absorption.
    for (int sz : {4 * 1024 * 1024, 2 * 1024 * 1024, 1024 * 1024}) {
        if (::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sz, sizeof(sz)) == 0) break;
    }
    for (int sz : {4 * 1024 * 1024, 2 * 1024 * 1024, 1024 * 1024}) {
        if (::setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sz, sizeof(sz)) == 0) break;
    }
    if (family == AF_INET) {
#if defined(IP_DONTFRAG)
        int one = 1;
        ::setsockopt(fd, IPPROTO_IP, IP_DONTFRAG, &one, sizeof(one));
#elif defined(IP_MTU_DISCOVER) && defined(IP_PMTUDISC_DO)
        int val = IP_PMTUDISC_DO;
        ::setsockopt(fd, IPPROTO_IP, IP_MTU_DISCOVER, &val, sizeof(val));
#endif
    } else if (family == AF_INET6) {
#if defined(IPV6_DONTFRAG)
        int one = 1;
        ::setsockopt(fd, IPPROTO_IPV6, IPV6_DONTFRAG, &one, sizeof(one));
#elif defined(IPV6_MTU_DISCOVER) && defined(IPV6_PMTUDISC_DO)
        int val = IPV6_PMTUDISC_DO;
        ::setsockopt(fd, IPPROTO_IPV6, IPV6_MTU_DISCOVER, &val, sizeof(val));
#endif
    }
}

void sockaddr_to_udp_endpoint(const struct sockaddr_storage& ss, UdpEndpoint& out) noexcept {
    out = UdpEndpoint{};
    if (ss.ss_family == AF_INET) {
        const auto* a4 = reinterpret_cast<const struct sockaddr_in*>(&ss);
        std::memcpy(out.addr_bytes.data(), &a4->sin_addr.s_addr, 4);
        out.port = ntohs(a4->sin_port);
        out.is_ipv6 = false;
        out.is_loopback = ((ntohl(a4->sin_addr.s_addr) & 0xFF000000u) == 0x7F000000u);
    } else if (ss.ss_family == AF_INET6) {
        const auto* a6 = reinterpret_cast<const struct sockaddr_in6*>(&ss);
        std::memcpy(out.addr_bytes.data(), &a6->sin6_addr.s6_addr, 16);
        out.port = ntohs(a6->sin6_port);
        out.is_ipv6 = true;
        if (IN6_IS_ADDR_LOOPBACK(&a6->sin6_addr)) {
            out.is_loopback = true;
        } else if (IN6_IS_ADDR_V4MAPPED(&a6->sin6_addr)) {
            std::uint32_t v4 = 0;
            std::memcpy(&v4, &a6->sin6_addr.s6_addr[12], 4);
            out.is_loopback = ((ntohl(v4) & 0xFF000000u) == 0x7F000000u);
        }
    }
}

socklen_t udp_endpoint_to_sockaddr(const UdpEndpoint& ep, struct sockaddr_storage& ss) noexcept {
    if (!ep.is_ipv6) {
        auto* a4 = reinterpret_cast<struct sockaddr_in*>(&ss);
        std::memset(a4, 0, sizeof(struct sockaddr_in));
        a4->sin_family = AF_INET;
        a4->sin_port = htons(ep.port);
        std::memcpy(&a4->sin_addr.s_addr, ep.addr_bytes.data(), 4);
        return static_cast<socklen_t>(sizeof(struct sockaddr_in));
    }
    auto* a6 = reinterpret_cast<struct sockaddr_in6*>(&ss);
    std::memset(a6, 0, sizeof(struct sockaddr_in6));
    a6->sin6_family = AF_INET6;
    a6->sin6_port = htons(ep.port);
    std::memcpy(&a6->sin6_addr.s6_addr, ep.addr_bytes.data(), 16);
    return static_cast<socklen_t>(sizeof(struct sockaddr_in6));
}

} // namespace

std::string UdpEndpoint::to_ip_string() const {
    char buf[INET6_ADDRSTRLEN]{};
    if (!is_ipv6) {
        struct in_addr a4{};
        std::memcpy(&a4.s_addr, addr_bytes.data(), 4);
        if (::inet_ntop(AF_INET, &a4, buf, sizeof(buf))) return std::string(buf);
    } else {
        struct in6_addr a6{};
        std::memcpy(&a6.s6_addr, addr_bytes.data(), 16);
        if (::inet_ntop(AF_INET6, &a6, buf, sizeof(buf))) return std::string(buf);
    }
    return {};
}

std::optional<UdpEndpoint> udp_endpoint_from_ip(std::string_view ip, std::uint16_t port) noexcept {
    if (ip.empty() || ip.size() >= INET6_ADDRSTRLEN) return std::nullopt;
    char zbuf[INET6_ADDRSTRLEN]{};
    std::memcpy(zbuf, ip.data(), ip.size());
    struct in_addr a4{};
    if (::inet_pton(AF_INET, zbuf, &a4) == 1) {
        UdpEndpoint ep{};
        std::memcpy(ep.addr_bytes.data(), &a4.s_addr, 4);
        ep.port = port;
        ep.is_ipv6 = false;
        ep.is_loopback = ((ntohl(a4.s_addr) & 0xFF000000u) == 0x7F000000u);
        return ep;
    }
    struct in6_addr a6{};
    if (::inet_pton(AF_INET6, zbuf, &a6) == 1) {
        UdpEndpoint ep{};
        std::memcpy(ep.addr_bytes.data(), &a6.s6_addr, 16);
        ep.port = port;
        ep.is_ipv6 = true;
        if (IN6_IS_ADDR_LOOPBACK(&a6)) {
            ep.is_loopback = true;
        } else if (IN6_IS_ADDR_V4MAPPED(&a6)) {
            std::uint32_t v4 = 0;
            std::memcpy(&v4, &a6.s6_addr[12], 4);
            ep.is_loopback = ((ntohl(v4) & 0xFF000000u) == 0x7F000000u);
        }
        return ep;
    }
    return std::nullopt;
}

int create_nonblocking_udp_listener(std::string_view bind_host, std::uint16_t port, bool reuse_port) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_DGRAM;
    hints.ai_protocol = IPPROTO_UDP;
    hints.ai_flags = AI_PASSIVE;

    std::string h(bind_host.empty() ? "127.0.0.1" : bind_host);
    std::string p = std::to_string(port);
    struct addrinfo* res = nullptr;
    if (::getaddrinfo(h.c_str(), p.c_str(), &hints, &res) != 0 || !res) {
        throw std::runtime_error("getaddrinfo failed for UDP listener: " + h);
    }

    int udp_fd = -1;
    for (struct addrinfo* rp = res; rp != nullptr; rp = rp->ai_next) {
        int fd = ::socket(rp->ai_family, rp->ai_socktype, rp->ai_protocol);
        if (fd < 0) continue;
        set_cloexec_nonblock(fd, true);
        int one = 1;
        ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
#if defined(SO_REUSEPORT)
        if (reuse_port) ::setsockopt(fd, SOL_SOCKET, SO_REUSEPORT, &one, sizeof(one));
#else
        (void)reuse_port;
#endif
        if (rp->ai_family == AF_INET6) {
            int v6only = (h == "::" || h == "[::]") ? 0 : 1;
            ::setsockopt(fd, IPPROTO_IPV6, IPV6_V6ONLY, &v6only, sizeof(v6only));
        }
        configure_udp_socket(fd, rp->ai_family);
        if (::bind(fd, rp->ai_addr, rp->ai_addrlen) == 0) {
            udp_fd = fd;
            break;
        }
        ::close(fd);
    }
    ::freeaddrinfo(res);
    if (udp_fd < 0) {
        throw std::runtime_error(std::format("Failed to bind UDP listener on {}:{}", h, port));
    }
    return udp_fd;
}

int create_nonblocking_udp_client(bool ipv6) {
    const int family = ipv6 ? AF_INET6 : AF_INET;
    int fd = ::socket(family, SOCK_DGRAM, IPPROTO_UDP);
    if (fd < 0) throw std::runtime_error("Failed to create UDP client socket");
    set_cloexec_nonblock(fd, true);
    configure_udp_socket(fd, family);
    return fd;
}

std::ptrdiff_t udp_recvfrom_nonblocking(
    int fd,
    std::span<std::uint8_t> buf,
    UdpEndpoint& out_peer,
    bool& would_block) noexcept {
    would_block = false;
    struct sockaddr_storage ss;
    socklen_t slen = sizeof(ss);
    while (true) {
        ssize_t n = ::recvfrom(fd, buf.data(), buf.size(), 0,
                               reinterpret_cast<struct sockaddr*>(&ss), &slen);
        if (n >= 0) {
            sockaddr_to_udp_endpoint(ss, out_peer);
            return static_cast<std::ptrdiff_t>(n);
        }
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return 0;
        }
        return -1;
    }
}

std::ptrdiff_t udp_sendto_nonblocking(
    int fd,
    std::span<const std::uint8_t> buf,
    const UdpEndpoint& peer,
    bool& would_block) noexcept {
    would_block = false;
    struct sockaddr_storage ss;
    const socklen_t slen = udp_endpoint_to_sockaddr(peer, ss);
    while (true) {
        ssize_t n = ::sendto(fd, buf.data(), buf.size(), 0,
                             reinterpret_cast<const struct sockaddr*>(&ss), slen);
        if (n >= 0) return static_cast<std::ptrdiff_t>(n);
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return 0;
        }
        return -1;
    }
}

struct detail::UdpReceiveState {
    static constexpr std::size_t MaxBatch = 64;
    std::size_t count;
    iovec iovs[MaxBatch];
#if defined(__linux__) && defined(MSG_WAITFORONE)
    mmsghdr msgs[MaxBatch];
    sockaddr_storage addrs[MaxBatch];
#endif

#if defined(__linux__) && defined(MSG_WAITFORONE) && defined(UDP_GRO) && defined(SOL_UDP)
    // A single recvmmsg entry may contain many datagrams. Keep its bytes in
    // place until all of the original datagrams have been handed to the reader.
    struct Coalesced {
        static constexpr std::size_t Slots = UdpReceiveBatch::CoalescedSlots;
        static constexpr std::size_t Payload = 65536;
        // Stagger adjacent payload starts instead of mapping all headers to
        // the same L1 cache set on machines with 64-byte lines.
        static constexpr std::size_t Stride = Payload + 64;
        struct Control {
            alignas(cmsghdr) unsigned char storage[CMSG_SPACE(sizeof(int))];
        };
        Control control[Slots];
        std::unique_ptr<std::uint8_t[]> storage;
        int fd = -1;
        std::size_t capacity = 0;
        std::size_t next = 0, end = 0, offset = 0;
        std::size_t segment = 0;
        UdpEndpoint peer;

        // Linux supplies one int for UDP_GRO. No ancillary data means
        // an ordinary datagram, including a legitimate empty datagram.
        static std::optional<std::size_t> segment_size(msghdr& header, std::size_t length) noexcept {
            if (header.msg_flags & (MSG_TRUNC | MSG_CTRUNC)) return std::nullopt;
            if (header.msg_controllen == 0) return length;
            const auto* control = CMSG_FIRSTHDR(&header);
            if (!control || control->cmsg_level != SOL_UDP || control->cmsg_type != UDP_GRO ||
                control->cmsg_len != CMSG_LEN(sizeof(int)) || control->cmsg_len > header.msg_controllen) {
                return std::nullopt;
            }
            int size = 0;
            std::memcpy(&size, CMSG_DATA(control), sizeof(size));
            if (size <= 0 || static_cast<std::size_t>(size) > length) return std::nullopt;
            return static_cast<std::size_t>(size);
        }

        std::size_t drain(mmsghdr* msgs, std::span<UdpPacketMeta> output) noexcept {
            std::size_t written = 0;
            while (written < output.size() && next < end) {
                auto& msg = msgs[next];
                auto& header = msg.msg_hdr;
                const std::size_t length = msg.msg_len;
                auto& packet = output[written++];
                if (!offset) {
                    sockaddr_to_udp_endpoint(*static_cast<sockaddr_storage*>(header.msg_name), packet.peer);
                    const auto size = segment_size(header, length);
                    header.msg_namelen = sizeof(sockaddr_storage);
                    header.msg_flags = 0;
                    header.msg_controllen = sizeof(control[0].storage);
                    if (!size) {
                        packet.truncated = true;
                        packet.size = 0;
                        packet.data = nullptr;
                        ++next;
                        continue;
                    }
                    segment = *size;
                    if (segment < length) peer = packet.peer;
                } else {
                    packet.peer = peer;
                }
                const auto n = std::min(segment, length - offset);
                packet.truncated = n > capacity;
                packet.size = packet.truncated ? 0 : n;
                packet.data = packet.truncated ? nullptr : static_cast<std::uint8_t*>(header.msg_iov->iov_base) + offset;
                offset += n;
                if (offset == length) {
                    offset = 0;
                    ++next;
                }
            }
            return written;
        }
    };
    std::unique_ptr<Coalesced> gro;
#endif

    bool enable_coalescing(int fd) noexcept {
#if defined(__linux__) && defined(MSG_WAITFORONE) && defined(UDP_GRO) && defined(SOL_UDP)
        if (gro) return fd == gro->fd;
        if (fd < 0 || !count) return false;
        std::unique_ptr<Coalesced> next(new (std::nothrow) Coalesced);
        if (!next) return false;
        const auto slots = std::min(count, Coalesced::Slots);
        next->capacity = iovs[0].iov_len;
        next->fd = fd;
        next->storage.reset(new (std::nothrow) std::uint8_t[Coalesced::Stride * slots]);
        if (!next->storage) return false;
        const int on = 1;
        if (::setsockopt(fd, SOL_UDP, UDP_GRO, &on, sizeof(on)) != 0) return false;
        for (std::size_t i = 0; i < slots; ++i) {
            iovs[i] = {next->storage.get() + i * Coalesced::Stride, Coalesced::Payload};
            msgs[i].msg_hdr.msg_control = next->control[i].storage;
            msgs[i].msg_hdr.msg_controllen = sizeof(next->control[i].storage);
        }
        gro = std::move(next);
        return true;
#else
        (void)fd;
        return false;
#endif
    }

    [[nodiscard]] bool buffered() const noexcept {
#if defined(__linux__) && defined(MSG_WAITFORONE) && defined(UDP_GRO) && defined(SOL_UDP)
        return gro && gro->next < gro->end;
#else
        return false;
#endif
    }


    UdpReceiveState(std::span<std::uint8_t* const> bufs, std::size_t capacity) noexcept
        : count(capacity ? std::min(bufs.size(), MaxBatch) : 0) {
        for (std::size_t i = 0; i < count; ++i) {
            iovs[i] = {bufs[i], capacity};
#if defined(__linux__) && defined(MSG_WAITFORONE)
            auto& header = msgs[i].msg_hdr;
            header.msg_name = &addrs[i];
            header.msg_namelen = sizeof(sockaddr_storage);
            header.msg_iov = &iovs[i];
            header.msg_iovlen = 1;
            header.msg_control = nullptr;
            header.msg_controllen = 0;
            header.msg_flags = 0;
            msgs[i].msg_len = 0;
#endif
        }
    }

    std::size_t receive(int fd, std::span<UdpPacketMeta> meta, bool& would_block) noexcept {
        would_block = false;
        auto limit = std::min(count, meta.size());
        if (!limit) return 0;
#if defined(__linux__) && defined(MSG_WAITFORONE)
#if defined(UDP_GRO) && defined(SOL_UDP)
        if (gro) {
            if (fd != gro->fd) return 0;
            meta = meta.first(limit);
            if (buffered()) return gro->drain(msgs, meta);
            limit = std::min(limit, Coalesced::Slots);
        }
#endif
        int rc;
        do {
            rc = ::recvmmsg(fd, msgs, static_cast<unsigned int>(limit), MSG_DONTWAIT, nullptr);
        } while (rc < 0 && errno == EINTR);
        if (rc < 0) {
            would_block = errno == EAGAIN || errno == EWOULDBLOCK;
            return 0;
        }
#if defined(UDP_GRO) && defined(SOL_UDP)
        if (gro) {
            gro->next = 0;
            gro->end = static_cast<std::size_t>(rc);
            return gro->drain(msgs, meta);
        }
#endif
        for (std::size_t i = 0; i < static_cast<std::size_t>(rc); ++i) {
            auto& header = msgs[i].msg_hdr;
            sockaddr_to_udp_endpoint(addrs[i], meta[i].peer);
            meta[i].truncated = (header.msg_flags & MSG_TRUNC) != 0;
            meta[i].size = meta[i].truncated ? 0 : msgs[i].msg_len;
            meta[i].data = meta[i].truncated ? nullptr : static_cast<std::uint8_t*>(iovs[i].iov_base);
            // The kernel writes the actual source address length. Restore
            // full capacity even when the previous datagram was IPv4.
            header.msg_namelen = sizeof(sockaddr_storage);
            header.msg_flags = 0;
        }
        return static_cast<std::size_t>(rc);
#else
        std::size_t received = 0;
        for (; received < limit; ++received) {
            sockaddr_storage addr;
            msghdr msg{};
            msg.msg_name = &addr;
            msg.msg_namelen = sizeof(addr);
            msg.msg_iov = &iovs[received];
            msg.msg_iovlen = 1;
            ssize_t size;
            do {
                size = ::recvmsg(fd, &msg, MSG_DONTWAIT);
            } while (size < 0 && errno == EINTR);
            if (size < 0) {
                would_block = !received && (errno == EAGAIN || errno == EWOULDBLOCK);
                break;
            }
            auto& packet = meta[received];
            sockaddr_to_udp_endpoint(addr, packet.peer);
            packet.truncated = (msg.msg_flags & MSG_TRUNC) != 0;
            packet.size = packet.truncated ? 0 : static_cast<std::size_t>(size);
            packet.data = packet.truncated ? nullptr : static_cast<std::uint8_t*>(iovs[received].iov_base);
        }
        return received;
#endif
    }
};

UdpReceiveBatch::UdpReceiveBatch(std::span<std::uint8_t* const> bufs, std::size_t buf_cap)
    : state_(std::make_unique<detail::UdpReceiveState>(bufs, buf_cap)) {}

UdpReceiveBatch::~UdpReceiveBatch() {
#if defined(__linux__) && defined(MSG_WAITFORONE) && defined(UDP_GRO) && defined(SOL_UDP)
    if (state_->gro) {
        const int off = 0;
        (void)::setsockopt(state_->gro->fd, SOL_UDP, UDP_GRO, &off, sizeof(off));
    }
#endif
}

bool UdpReceiveBatch::enable_coalescing(int fd) noexcept {
    return state_->enable_coalescing(fd);
}

bool UdpReceiveBatch::buffered() const noexcept {
    return state_->buffered();
}

std::size_t UdpReceiveBatch::receive(int fd, std::span<UdpPacketMeta> meta, bool& would_block) noexcept {
    return state_->receive(fd, meta, would_block);
}

std::size_t udp_recv_batch(
    int fd,
    std::span<std::uint8_t*> bufs,
    std::size_t buf_cap,
    std::span<UdpPacketMeta> out_meta,
    bool& would_block) noexcept {
    return detail::UdpReceiveState(bufs.first(std::min(bufs.size(), out_meta.size())), buf_cap)
        .receive(fd, out_meta, would_block);
}

std::size_t udp_send_batch(
    int fd,
    std::span<const UdpTxDatagram> datagrams,
    bool& would_block) noexcept {
    would_block = false;
    const std::size_t max_n = std::min<std::size_t>(datagrams.size(), 64);
    if (max_n == 0) return 0;
#if defined(__linux__) && defined(MSG_WAITFORONE)
    struct mmsghdr msgs[64];
    struct iovec iovs[64];
    struct sockaddr_storage addrs[64];
    for (std::size_t i = 0; i < max_n; ++i) {
        iovs[i].iov_base = const_cast<std::uint8_t*>(datagrams[i].data);
        iovs[i].iov_len = datagrams[i].size;
        const socklen_t slen = udp_endpoint_to_sockaddr(datagrams[i].peer, addrs[i]);
        msgs[i].msg_hdr.msg_name = &addrs[i];
        msgs[i].msg_hdr.msg_namelen = slen;
        msgs[i].msg_hdr.msg_iov = &iovs[i];
        msgs[i].msg_hdr.msg_iovlen = 1;
        msgs[i].msg_hdr.msg_control = nullptr;
        msgs[i].msg_hdr.msg_controllen = 0;
        msgs[i].msg_hdr.msg_flags = 0;
        msgs[i].msg_len = 0;
    }
    while (true) {
        int rc = ::sendmmsg(fd, msgs, static_cast<unsigned int>(max_n), MSG_DONTWAIT);
        if (rc >= 0) return static_cast<std::size_t>(rc);
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) {
            would_block = true;
            return 0;
        }
        return 0;
    }
#else
    std::size_t sent_cnt = 0;
    for (std::size_t i = 0; i < max_n; ++i) {
        bool wb = false;
        const auto n = udp_sendto_nonblocking(
            fd, std::span<const std::uint8_t>(datagrams[i].data, datagrams[i].size), datagrams[i].peer, wb);
        if (n < 0) break;
        if (wb) {
            would_block = (sent_cnt == 0);
            break;
        }
        ++sent_cnt;
    }
    return sent_cnt;
#endif
}

#if defined(__linux__)
// Only UdpSendBatch can guarantee that all the datagrams are consecutive
// subranges of the same allocation.
template<bool Packed>
static std::size_t udp_send_segmented_impl(
    int fd,
    std::span<const UdpTxDatagram> datagrams,
    bool& would_block) noexcept {
#if defined(MSG_WAITFORONE) && defined(UDP_SEGMENT) && defined(SOL_UDP)
    constexpr std::size_t MaxBatch = 64;
    // Use the smaller ordinary IP payload budget across IPv4 and IPv6. The
    // kernel still checks route MTU and checksum support for every group.
    constexpr std::size_t MaxSegmentedPayload = 65'535 - 40 - 8;
    datagrams = datagrams.first(std::min(datagrams.size(), MaxBatch));

    if (datagrams.size() > 1) {
        std::array<std::size_t, MaxBatch> original_ends;
        std::size_t group_count = 0;
        for (std::size_t first = 0; first < datagrams.size();) {
            const auto& packet = datagrams[first];
            const std::size_t limit = packet.size == 0 ? 1 : MaxSegmentedPayload / packet.size;
            std::size_t end = first + 1;
            while (end < datagrams.size() && end - first < limit &&
                   datagrams[end].peer == packet.peer) {
                if (datagrams[end].size == packet.size) {
                    ++end;
                } else if (datagrams[end].size > 0 && datagrams[end].size < packet.size) {
                    // Linux UDP_SEGMENT allows the final segment in a GSO burst to be smaller.
                    ++end;
                    break;
                } else {
                    break;
                }
            }
            original_ends[group_count++] = end;
            first = end;
        }

        if (group_count < datagrams.size()) {
            struct SegmentControl {
                alignas(cmsghdr) unsigned char storage[CMSG_SPACE(sizeof(std::uint16_t))];
            };
            std::array<SegmentControl, MaxBatch> controls;
            std::array<mmsghdr, MaxBatch> msgs;
            std::array<iovec, MaxBatch> iovs;
            std::array<sockaddr_storage, MaxBatch> addrs;
            if constexpr (!Packed) {
                for (std::size_t i = 0; i < datagrams.size(); ++i) {
                    iovs[i] = {const_cast<std::uint8_t*>(datagrams[i].data), datagrams[i].size};
                }
            }
            for (std::size_t i = 0, first = 0; i < group_count; ++i) {
                const auto& packet = datagrams[first];
                auto& msg = msgs[i];
                msg = {};
                auto& header = msg.msg_hdr;
                header.msg_name = &addrs[i];
                header.msg_namelen = udp_endpoint_to_sockaddr(packet.peer, addrs[i]);
                const auto count = original_ends[i] - first;
                if constexpr (Packed) {
                    const auto bytes = (count - 1) * packet.size + datagrams[original_ends[i] - 1].size;
                    iovs[i] = {const_cast<std::uint8_t*>(packet.data), bytes};
                    header.msg_iov = &iovs[i];
                    header.msg_iovlen = 1;
                } else {
                    header.msg_iov = iovs.data() + first;
                    header.msg_iovlen = count;
                }
                if (count > 1) {
                    auto& storage = controls[i].storage;
                    std::memset(storage, 0, sizeof(storage));
                    header.msg_control = storage;
                    header.msg_controllen = sizeof(storage);
                    auto* control = CMSG_FIRSTHDR(&header);
                    control->cmsg_level = SOL_UDP;
                    control->cmsg_type = UDP_SEGMENT;
                    control->cmsg_len = CMSG_LEN(sizeof(std::uint16_t));
                    const auto segment_size = static_cast<std::uint16_t>(packet.size);
                    std::memcpy(CMSG_DATA(control), &segment_size, sizeof(segment_size));
                }
                first = original_ends[i];
            }

            int sent;
            do {
                sent = ::sendmmsg(fd, msgs.data(), static_cast<unsigned int>(group_count), MSG_DONTWAIT);
            } while (sent < 0 && errno == EINTR);

            would_block = false;
            if (sent < 0) {
                const int error = errno;
                const bool blocked = error == EAGAIN || error == EWOULDBLOCK;
                // Only retry errors that can reject the whole first group before acceptance.
                if (original_ends[0] > 1 &&
                    (blocked || error == EINVAL || error == EMSGSIZE || error == ENOMEM ||
                     error == ENOPROTOOPT || error == EOPNOTSUPP || error == EIO)) {
                    return udp_send_batch(fd, datagrams, would_block);
                }
                would_block = blocked;
                return 0;
            }

            const auto sent_groups = static_cast<std::size_t>(sent);
            const std::size_t accepted = sent_groups == 0 ? 0 : original_ends[sent_groups - 1];
            if (sent_groups == group_count || original_ends[sent_groups] == accepted + 1) {
                return accepted;
            }

            // A short sendmmsg hides the error on the first unaccepted message.
            // Only split and retry that suffix when the failed entry was grouped.
            const auto tail = udp_send_batch(fd, datagrams.subspan(accepted), would_block);
            if (accepted != 0) would_block = false;
            return accepted + tail;
        }
    }
#endif
    return udp_send_batch(fd, datagrams, would_block);
}

std::size_t udp_send_segmented_batch(
    int fd,
    std::span<const UdpTxDatagram> datagrams,
    bool& would_block) noexcept {
    return udp_send_segmented_impl<false>(fd, datagrams, would_block);
}
#endif

std::size_t UdpSendBatch::send(int fd) noexcept {
    return drain([fd](std::span<const UdpTxDatagram> packets, bool& would_block) noexcept -> std::size_t {
#if defined(__linux__)
        return udp_send_segmented_impl<true>(fd, packets, would_block);
#else
        return udp_send_batch(fd, packets, would_block);
#endif
    });
}

SubprocessResult run_subprocess(
    std::string_view executable,
    std::span<const std::string> args,
    std::span<const std::pair<std::string, std::string>> env,
    std::span<const std::uint8_t> stdin_bytes,
    int timeout_ms,
    std::size_t max_output_bytes) {
    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
        if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
        if (err_pipe[0] >= 0) { ::close(err_pipe[0]); ::close(err_pipe[1]); }
        throw std::runtime_error("pipe creation failed for subprocess");
    }

    std::string exe(executable);
    std::vector<std::string> argv_store;
    argv_store.push_back(exe);
    for (const auto& a : args) argv_store.push_back(a);
    std::vector<char*> argv_ptrs;
    for (auto& s : argv_store) argv_ptrs.push_back(s.data());
    argv_ptrs.push_back(nullptr);

    std::vector<std::string> env_store;
    for (const auto& [k, v] : env) env_store.push_back(k + "=" + v);
    std::vector<char*> env_ptrs;
    for (auto& s : env_store) env_ptrs.push_back(s.data());
    env_ptrs.push_back(nullptr);

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        throw std::runtime_error("fork failed");
    }
    if (pid == 0) {
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        ::execve(exe.c_str(), argv_ptrs.data(), env_ptrs.data());
        _exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    set_cloexec_nonblock(in_pipe[1], true);
    set_cloexec_nonblock(out_pipe[0], true);
    set_cloexec_nonblock(err_pipe[0], true);

    SubprocessResult result{};
    std::size_t in_off = 0;
    if (stdin_bytes.empty()) {
        ::close(in_pipe[1]);
        in_pipe[1] = -1;
    }

    const std::int64_t deadline_ns = monotonic_ns() + static_cast<std::int64_t>(timeout_ms) * 1'000'000LL;
    std::uint8_t buf[8192];

    while (in_pipe[1] >= 0 || out_pipe[0] >= 0 || err_pipe[0] >= 0) {
        std::int64_t rem_ns = deadline_ns - monotonic_ns();
        if (rem_ns <= 0) {
            result.timed_out = true;
            ::kill(pid, SIGKILL);
            break;
        }
        int wait_ms = static_cast<int>(std::min<std::int64_t>(50, (rem_ns + 999'999LL) / 1'000'000LL));
        struct pollfd pfds[3]{};
        int nfds = 0;
        int in_idx = -1, out_idx = -1, err_idx = -1;
        if (in_pipe[1] >= 0) { in_idx = nfds; pfds[nfds++] = {in_pipe[1], POLLOUT, 0}; }
        if (out_pipe[0] >= 0) { out_idx = nfds; pfds[nfds++] = {out_pipe[0], POLLIN, 0}; }
        if (err_pipe[0] >= 0) { err_idx = nfds; pfds[nfds++] = {err_pipe[0], POLLIN, 0}; }

        int pr = ::poll(pfds, static_cast<nfds_t>(nfds), wait_ms);
        if (pr <= 0) continue;

        if (in_idx >= 0 && (pfds[in_idx].revents & (POLLOUT | POLLERR | POLLHUP))) {
            ssize_t w = ::write(in_pipe[1], stdin_bytes.data() + in_off, stdin_bytes.size() - in_off);
            if (w > 0) {
                in_off += static_cast<std::size_t>(w);
                if (in_off >= stdin_bytes.size()) {
                    ::close(in_pipe[1]);
                    in_pipe[1] = -1;
                }
            } else if (w < 0 && errno != EAGAIN && errno != EINTR) {
                ::close(in_pipe[1]);
                in_pipe[1] = -1;
            }
        }
        if (out_idx >= 0 && (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(out_pipe[0], buf, sizeof(buf));
            if (r > 0) {
                if (result.stdout_bytes.size() + static_cast<std::size_t>(r) > max_output_bytes) {
                    ::kill(pid, SIGKILL);
                    result.exit_code = -2;
                    break;
                }
                result.stdout_bytes.insert(result.stdout_bytes.end(), buf, buf + r);
            } else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR)) {
                ::close(out_pipe[0]);
                out_pipe[0] = -1;
            }
        }
        if (err_idx >= 0 && (pfds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(err_pipe[0], buf, sizeof(buf));
            if (r > 0) {
                if (result.stderr_bytes.size() + static_cast<std::size_t>(r) <= max_output_bytes) {
                    result.stderr_bytes.insert(result.stderr_bytes.end(), buf, buf + r);
                }
            } else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR)) {
                ::close(err_pipe[0]);
                err_pipe[0] = -1;
            }
        }
    }

    if (in_pipe[1] >= 0) ::close(in_pipe[1]);
    if (out_pipe[0] >= 0) ::close(out_pipe[0]);
    if (err_pipe[0] >= 0) ::close(err_pipe[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!result.timed_out && result.exit_code != -2) {
        result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    }
    return result;
}

namespace {

#if defined(__APPLE__)
[[nodiscard]] std::string escape_seatbelt_string(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 4);
    for (char c : s) {
        if (c == '\\' || c == '"') out.push_back('\\');
        if (static_cast<unsigned char>(c) >= 0x20) out.push_back(c);
    }
    return out;
}

[[nodiscard]] std::string build_macos_seatbelt_profile(
    std::string_view executable,
    const SandboxPolicy& policy) {
    std::string p;
    p.reserve(1024);
    p += "(version 1)\n";
    p += "(allow default)\n";
    if (policy.deny_network) {
        p += "(deny network*)\n";
    }
    if (policy.deny_host_files) {
        p += "(deny file-read* (literal \"/private/etc/hosts\") (literal \"/etc/hosts\") (literal \"/etc/shadow\") (literal \"/etc/master.passwd\"))\n";
        p += "(deny file-write*)\n";
        p += "(allow file-write* (literal \"/dev/null\"))\n";
        for (const auto& w : policy.allow_write_paths) {
            if (!w.empty()) {
                p += std::format("(allow file-write* (subpath \"{}\"))\n", escape_seatbelt_string(w));
            }
        }
        if (!policy.work_dir.empty()) {
            p += std::format("(allow file-write* (subpath \"{}\"))\n", escape_seatbelt_string(policy.work_dir));
        }
    }
    (void)executable;
    return p;
}
#endif

void apply_child_rlimits(const SandboxPolicy& policy) noexcept {
    auto set_lim = [](int resource, std::uint64_t limit) noexcept {
        if (limit == 0) return;
        struct rlimit rl{};
        rl.rlim_cur = static_cast<rlim_t>(limit);
        rl.rlim_max = static_cast<rlim_t>(limit);
        (void)::setrlimit(resource, &rl);
    };
    set_lim(RLIMIT_CPU, policy.cpu_seconds);
    set_lim(RLIMIT_FSIZE, policy.fsize_bytes);
    set_lim(RLIMIT_NOFILE, policy.nofile_limit);
#if defined(__linux__)
    set_lim(RLIMIT_AS, policy.memory_bytes);
    (void)::prctl(PR_SET_NO_NEW_PRIVS, 1, 0, 0, 0);
#endif
}

} // namespace

SubprocessResult run_sandboxed_subprocess(
    std::string_view executable,
    std::span<const std::string> args,
    std::span<const std::pair<std::string, std::string>> env,
    std::span<const std::uint8_t> stdin_bytes,
    int timeout_ms,
    const SandboxPolicy& policy,
    std::size_t max_output_bytes) {
    std::string launch_exe(executable);
    std::vector<std::string> launch_args;
    launch_args.reserve(args.size() + 6);

#if defined(__APPLE__)
    if (::access("/usr/bin/sandbox-exec", X_OK) == 0) {
        launch_exe = "/usr/bin/sandbox-exec";
        launch_args.push_back("-p");
        launch_args.push_back(build_macos_seatbelt_profile(executable, policy));
        launch_args.push_back(std::string(executable));
        for (const auto& a : args) launch_args.push_back(a);
    } else {
        for (const auto& a : args) launch_args.push_back(a);
    }
#elif defined(__linux__)
    if (policy.deny_network && ::access("/usr/bin/bwrap", X_OK) == 0) {
        launch_exe = "/usr/bin/bwrap";
        launch_args.push_back("--unshare-net");
        launch_args.push_back("--die-with-parent");
        launch_args.push_back("--new-session");
        if (!policy.linux_read_only_mounts.empty()) {
            launch_args.push_back("--unshare-pid");
            launch_args.push_back("--cap-drop");
            launch_args.push_back("ALL");
        }
        launch_args.push_back("--ro-bind");
        launch_args.push_back("/usr");
        launch_args.push_back("/usr");
        launch_args.push_back("--ro-bind");
        launch_args.push_back("/lib");
        launch_args.push_back("/lib");
        if (::access("/lib64", F_OK) == 0) {
            launch_args.push_back("--ro-bind");
            launch_args.push_back("/lib64");
            launch_args.push_back("/lib64");
        }
        launch_args.push_back("--dev");
        launch_args.push_back("/dev");
        launch_args.push_back("--proc");
        launch_args.push_back("/proc");
        for (const auto& r : policy.allow_read_paths) {
            if (!r.empty()) {
                launch_args.push_back("--ro-bind");
                launch_args.push_back(r);
                launch_args.push_back(r);
            }
        }
        for (const auto& w : policy.allow_write_paths) {
            if (!w.empty()) {
                launch_args.push_back("--bind");
                launch_args.push_back(w);
                launch_args.push_back(w);
            }
        }
        for (const auto& [source, target] : policy.linux_read_only_mounts) {
            launch_args.push_back("--ro-bind");
            launch_args.push_back(source);
            launch_args.push_back(target);
        }
        if (!policy.linux_read_only_mounts.empty() && !policy.work_dir.empty()) {
            launch_args.push_back("--chdir");
            launch_args.push_back(policy.work_dir);
        }
        launch_args.push_back("--");
        launch_args.push_back(std::string(executable));
        for (const auto& a : args) launch_args.push_back(a);
    } else {
        for (const auto& a : args) launch_args.push_back(a);
    }
#else
    for (const auto& a : args) launch_args.push_back(a);
#endif

    int in_pipe[2]{-1, -1};
    int out_pipe[2]{-1, -1};
    int err_pipe[2]{-1, -1};
    if (::pipe(in_pipe) != 0 || ::pipe(out_pipe) != 0 || ::pipe(err_pipe) != 0) {
        if (in_pipe[0] >= 0) { ::close(in_pipe[0]); ::close(in_pipe[1]); }
        if (out_pipe[0] >= 0) { ::close(out_pipe[0]); ::close(out_pipe[1]); }
        if (err_pipe[0] >= 0) { ::close(err_pipe[0]); ::close(err_pipe[1]); }
        throw std::runtime_error("pipe creation failed for sandboxed subprocess");
    }

    std::vector<std::string> argv_store;
    argv_store.push_back(launch_exe);
    for (const auto& a : launch_args) argv_store.push_back(a);
    std::vector<char*> argv_ptrs;
    for (auto& s : argv_store) argv_ptrs.push_back(s.data());
    argv_ptrs.push_back(nullptr);

    std::vector<std::string> env_store;
    for (const auto& [k, v] : env) env_store.push_back(k + "=" + v);
    std::vector<char*> env_ptrs;
    for (auto& s : env_store) env_ptrs.push_back(s.data());
    env_ptrs.push_back(nullptr);

    pid_t pid = ::fork();
    if (pid < 0) {
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        throw std::runtime_error("fork failed");
    }
    if (pid == 0) {
        if (!policy.work_dir.empty()) (void)::chdir(policy.work_dir.c_str());
        ::dup2(in_pipe[0], STDIN_FILENO);
        ::dup2(out_pipe[1], STDOUT_FILENO);
        ::dup2(err_pipe[1], STDERR_FILENO);
        ::close(in_pipe[0]); ::close(in_pipe[1]);
        ::close(out_pipe[0]); ::close(out_pipe[1]);
        ::close(err_pipe[0]); ::close(err_pipe[1]);
        apply_child_rlimits(policy);
        ::execve(launch_exe.c_str(), argv_ptrs.data(), env_ptrs.data());
        _exit(127);
    }

    ::close(in_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[1]);
    set_cloexec_nonblock(in_pipe[1], true);
    set_cloexec_nonblock(out_pipe[0], true);
    set_cloexec_nonblock(err_pipe[0], true);

    SubprocessResult result{};
    std::size_t in_off = 0;
    if (stdin_bytes.empty()) {
        ::close(in_pipe[1]);
        in_pipe[1] = -1;
    }

    const std::int64_t deadline_ns = monotonic_ns() + static_cast<std::int64_t>(timeout_ms) * 1'000'000LL;
    std::uint8_t buf[8192];

    while (in_pipe[1] >= 0 || out_pipe[0] >= 0 || err_pipe[0] >= 0) {
        std::int64_t rem_ns = deadline_ns - monotonic_ns();
        if (rem_ns <= 0) {
            result.timed_out = true;
            ::kill(pid, SIGKILL);
            break;
        }
        int wait_ms = static_cast<int>(std::min<std::int64_t>(50, (rem_ns + 999'999LL) / 1'000'000LL));
        struct pollfd pfds[3]{};
        int nfds = 0;
        int in_idx = -1, out_idx = -1, err_idx = -1;
        if (in_pipe[1] >= 0) { in_idx = nfds; pfds[nfds++] = {in_pipe[1], POLLOUT, 0}; }
        if (out_pipe[0] >= 0) { out_idx = nfds; pfds[nfds++] = {out_pipe[0], POLLIN, 0}; }
        if (err_pipe[0] >= 0) { err_idx = nfds; pfds[nfds++] = {err_pipe[0], POLLIN, 0}; }

        int pr = ::poll(pfds, static_cast<nfds_t>(nfds), wait_ms);
        if (pr <= 0) continue;

        if (in_idx >= 0 && (pfds[in_idx].revents & (POLLOUT | POLLERR | POLLHUP))) {
            ssize_t w = ::write(in_pipe[1], stdin_bytes.data() + in_off, stdin_bytes.size() - in_off);
            if (w > 0) {
                in_off += static_cast<std::size_t>(w);
                if (in_off >= stdin_bytes.size()) {
                    ::close(in_pipe[1]);
                    in_pipe[1] = -1;
                }
            } else if (w < 0 && errno != EAGAIN && errno != EINTR) {
                ::close(in_pipe[1]);
                in_pipe[1] = -1;
            }
        }
        if (out_idx >= 0 && (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(out_pipe[0], buf, sizeof(buf));
            if (r > 0) {
                if (result.stdout_bytes.size() + static_cast<std::size_t>(r) > max_output_bytes) {
                    ::kill(pid, SIGKILL);
                    result.exit_code = -2;
                    break;
                }
                result.stdout_bytes.insert(result.stdout_bytes.end(), buf, buf + r);
            } else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR)) {
                ::close(out_pipe[0]);
                out_pipe[0] = -1;
            }
        }
        if (err_idx >= 0 && (pfds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
            ssize_t r = ::read(err_pipe[0], buf, sizeof(buf));
            if (r > 0) {
                if (result.stderr_bytes.size() + static_cast<std::size_t>(r) <= max_output_bytes) {
                    result.stderr_bytes.insert(result.stderr_bytes.end(), buf, buf + r);
                }
            } else if (r == 0 || (r < 0 && errno != EAGAIN && errno != EINTR)) {
                ::close(err_pipe[0]);
                err_pipe[0] = -1;
            }
        }
    }

    if (in_pipe[1] >= 0) ::close(in_pipe[1]);
    if (out_pipe[0] >= 0) ::close(out_pipe[0]);
    if (err_pipe[0] >= 0) ::close(err_pipe[0]);

    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {}
    if (!result.timed_out && result.exit_code != -2) {
        result.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : 128 + WTERMSIG(status);
    }
    return result;
}

std::string current_executable_path() {
#if defined(__APPLE__)
    std::uint32_t sz = 0;
    (void)_NSGetExecutablePath(nullptr, &sz);
    if (sz == 0) return {};
    std::string buf(sz, '\0');
    if (_NSGetExecutablePath(buf.data(), &sz) != 0) return {};
    buf.resize(std::strlen(buf.c_str()));
    char real_buf[PATH_MAX];
    if (::realpath(buf.c_str(), real_buf) != nullptr) {
        return std::string(real_buf);
    }
    return buf;
#elif defined(__linux__)
    std::string buf(4096, '\0');
    for (;;) {
        const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size());
        if (n < 0) return {};
        if (static_cast<std::size_t>(n) < buf.size()) {
            buf.resize(static_cast<std::size_t>(n));
            return buf;
        }
        buf.resize(buf.size() * 2);
    }
#else
    return {};
#endif
}

std::string resolve_sibling_executable(std::string_view name) {
    if (name.empty()) return {};
    if (const std::string exe = current_executable_path(); !exe.empty()) {
        if (const std::size_t slash = exe.find_last_of('/'); slash != std::string::npos) {
            std::string candidate;
            candidate.reserve(slash + 1 + name.size());
            candidate.append(exe.data(), slash + 1);
            candidate.append(name);
            if (stat_path(candidate).is_regular) return candidate;
        }
    }
    std::string fallback("build/bin/");
    fallback.append(name);
    if (stat_path(fallback).is_regular) return fallback;
    return {};
}

} // namespace fsus::sys
