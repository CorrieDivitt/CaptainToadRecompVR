// Captain Toad VR s11k: render-thread trace (diagnostic, off unless CT_VR_TRACE_RENDER=<file> is set).
// Header only. Off: ctrace::on() is one pointer compare. On: events go into a preallocated ring (no malloc, no
// console logger); a flusher thread writes the ring to the file every ~2 s, and at exit.
// Clock: std::chrono::steady_clock, milliseconds since its epoch, exactly like WWHD_TRACE_FLIPS (gx2_core.cpp
// trace_flip), so the two files join on the time.
// Line: "<t_start_ms> <t_end_ms> <thread> <category> <detail>[ n=<N>][ m=<M>]"   (3 decimals; instants have start == end)
// Lines starting with '#' are comments.
#pragma once
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

namespace ctrace {
struct Rec {
    double t0, t1;
    const char* cat;     // nullptr: derive from the detail (scope names of ct_vr_watch.h)
    const char* detail;  // a string literal (kept by pointer)
    const char* thread;  // thread label (literal) or nullptr
    long long n, m;      // -1: not printed
    int tid;
    std::atomic<unsigned> ready;
};
constexpr unsigned long long kRing = 1ull << 17;
struct State {
    FILE* f = nullptr;
    Rec* ring = nullptr;
    std::atomic<unsigned long long> head{0}, flushed{0}, dropped{0};
    unsigned long long tail = 0;
    std::mutex flushMutex;
};

inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline double to_ms(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(t.time_since_epoch()).count();
}

inline const char* classify(const char* d) {
    if (!d) return "scope";
    if (std::strstr(d, "queue lock wait")) return "lockwait";
    if (std::strstr(d, "xr mutex wait")) return "xrmutex_wait";
    if (std::strstr(d, "ct_xr_record")) return "xr_record";
    if (std::strstr(d, "ct_xr_submitted")) return "xr_submitted";
    if (std::strstr(d, "vkQueueSubmit")) return "submit";
    if (std::strstr(d, "vkAcquireNextImageKHR")) return "acquire";
    if (std::strstr(d, "vkQueuePresentKHR")) return "present";
    if (std::strstr(d, "vkWaitForFences")) return "fence_wait";
    if (std::strstr(d, "WaitIdle")) return "wait_idle";
    if (std::strstr(d, "present: submit of the frame")) return "present_submit";
    return "scope";
}

inline void drain(State* s) {
    std::lock_guard<std::mutex> lk(s->flushMutex);
    for (;;) {
        Rec& r = s->ring[s->tail % kRing];
        if (!r.ready.load(std::memory_order_acquire)) break;
        char tb[24];
        const char* th = r.thread;
        if (!th) { std::snprintf(tb, sizeof tb, "t%d", r.tid); th = tb; }
        std::fprintf(s->f, "%.3f %.3f %s %s %s", r.t0, r.t1, th, r.cat ? r.cat : classify(r.detail), r.detail ? r.detail : "-");
        if (r.n >= 0) std::fprintf(s->f, " n=%lld", r.n);
        if (r.m >= 0) std::fprintf(s->f, " m=%lld", r.m);
        std::fputc('\n', s->f);
        r.ready.store(0, std::memory_order_relaxed);
        ++s->tail;
        s->flushed.store(s->tail, std::memory_order_release);
    }
    const unsigned long long d = s->dropped.exchange(0);
    if (d) std::fprintf(s->f, "# dropped %llu events (ring full)\n", d);
    std::fflush(s->f);
}

inline State* g_state_ptr();
inline State* make_state() {
    const char* path = std::getenv("CT_VR_TRACE_RENDER");
    if (!path || !*path) return nullptr;
    FILE* f = std::fopen(path, "w");
    if (!f) return nullptr;
    State* s = new State();  // never freed (used until the process ends)
    s->f = f;
    s->ring = new Rec[kRing];
    for (unsigned long long i = 0; i < kRing; ++i) s->ring[i].ready.store(0, std::memory_order_relaxed);
    static char buf[1 << 16];
    std::setvbuf(f, buf, _IOFBF, sizeof buf);
    std::fprintf(f, "# ct render trace s11k. clock: steady_clock ms since epoch (same as WWHD_TRACE_FLIPS). "
                    "line: t_start t_end thread category detail [n= m=]\n");
    std::fflush(f);
    std::atexit([] { if (State* st = g_state_ptr()) drain(st); });
    std::thread([s] {
        for (;;) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            drain(s);
        }
    }).detach();
    return s;
}
inline State* const g_state = make_state();
inline State* g_state_ptr() { return g_state; }

inline bool on() { return g_state != nullptr; }

inline int& tl_tid() { static thread_local int v = 0; return v; }
inline const char*& tl_name() { static thread_local const char* v = nullptr; return v; }
inline void name_thread(const char* name) { if (on()) tl_name() = name; }
inline void name_thread_once(const char* name) { if (on() && !tl_name()) tl_name() = name; }

inline void rec(double t0, double t1, const char* cat, const char* detail, long long n = -1, long long m = -1) {
    State* s = g_state;
    if (!s) return;
    unsigned long long h = s->head.load(std::memory_order_relaxed);
    for (;;) {
        if (h - s->flushed.load(std::memory_order_acquire) >= kRing) { s->dropped.fetch_add(1, std::memory_order_relaxed); return; }
        if (s->head.compare_exchange_weak(h, h + 1, std::memory_order_acq_rel)) break;
    }
    static std::atomic<int> nextTid{1};
    int& tid = tl_tid();
    if (!tid) tid = nextTid.fetch_add(1);
    Rec& r = s->ring[h % kRing];
    r.t0 = t0; r.t1 = t1; r.cat = cat; r.detail = detail; r.thread = tl_name(); r.n = n; r.m = m; r.tid = tid;
    r.ready.store(1, std::memory_order_release);
}
inline void instant(const char* cat, const char* detail, long long n = -1, long long m = -1) {
    if (!on()) return;
    const double t = now_ms();
    rec(t, t, cat, detail, n, m);
}

// a timed region; records only if it lasted at least minMs
struct Span {
    double t0 = 0;
    const char* cat; const char* detail; double minMs; long long n = -1, m = -1;
    bool active;
    Span(const char* c, const char* d, double min_ms = 0.0) : cat(c), detail(d), minMs(min_ms), active(on()) { if (active) t0 = now_ms(); }
    ~Span() {
        if (!active) return;
        const double t1 = now_ms();
        if (t1 - t0 >= minMs) rec(t0, t1, cat, detail, n, m);
    }
    Span(const Span&) = delete;
    Span& operator=(const Span&) = delete;
};

// the watchdog scopes (ct_vr_watch.h) call these: a per-thread stack of (name, start)
struct Frame { const char* name; double t0; };
inline Frame* tl_stack() { static thread_local Frame s[16]; return s; }
inline int& tl_depth() { static thread_local int d = 0; return d; }
inline void scope_push(const char* name) {
    int& d = tl_depth();
    if (d < 16) tl_stack()[d] = {name, now_ms()};
    ++d;
}
inline void scope_pop() {
    int& d = tl_depth();
    if (d <= 0) return;
    --d;
    if (d < 16) { const Frame& f = tl_stack()[d]; rec(f.t0, now_ms(), nullptr, f.name); }
}

inline std::atomic<unsigned>& game_frames() { static std::atomic<unsigned> n{0}; return n; }
}  // namespace ctrace
