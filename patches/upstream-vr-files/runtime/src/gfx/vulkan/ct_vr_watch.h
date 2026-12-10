// Captain Toad VR s11b: watchdog hooks (diagnostic, logging only). The real functions are in runtime/ct_xr_host.cpp;
// they are weak here, so a build without VR links and these scopes do nothing.
#pragma once
#include <mutex>
#include <chrono>
#include "ct_vr_trace.h"  // s11k: CT_VR_TRACE_RENDER
#ifndef CT_WD_WEAK
#define CT_WD_WEAK __attribute__((weak))
#endif
CT_WD_WEAK bool ct_vr_wd_enter(const char* call);   // a call starts on this thread; true: it was recorded
CT_WD_WEAK void ct_vr_wd_leave(bool recorded);      // that call ends
CT_WD_WEAK void ct_vr_wd_thread(const char* name);  // name this thread in the watchdog's lines
CT_WD_WEAK void ct_vr_lock_stat(const char* site, const char* hold, long long waitNs, long long holdNs);  // s11f: per-site queue lock statistics
CT_WD_WEAK void ct_vr_xr_queue_lock(bool lock);  // s11g2: lock/unlock the XR queue mutex (CT_VR_XR_QUEUE=1 only; else nothing)
namespace gfxvk { std::mutex& graphics_queue_mutex(); }
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Waddress"
#endif
inline bool ct_wd_enter(const char* call) {
    if (ctrace::on()) ctrace::scope_push(call);  // s11k: every scope is a trace record (start/end/name)
    return ::ct_vr_wd_enter ? ::ct_vr_wd_enter(call) : false;
}
inline void ct_wd_leave(bool recorded) {
    if (ctrace::on()) ctrace::scope_pop();
    if (recorded && ::ct_vr_wd_leave) ::ct_vr_wd_leave(recorded);
}
inline void ct_wd_xr_queue_lock(bool lock) { if (::ct_vr_xr_queue_lock) ::ct_vr_xr_queue_lock(lock); }
inline void ct_wd_lock_stat(const char* site, const char* hold, long long w, long long h) { if (::ct_vr_lock_stat) ::ct_vr_lock_stat(site, hold, w, h); }
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
// the time a call is inside, for the watchdog
struct CtWdScope {
    bool recorded;
    explicit CtWdScope(const char* call) : recorded(ct_wd_enter(call)) {}
    ~CtWdScope() { ct_wd_leave(recorded); }
    CtWdScope(const CtWdScope&) = delete;
    CtWdScope& operator=(const CtWdScope&) = delete;
};
// s11g2: the XR queue mutex for a queue-wide call (vkDeviceWaitIdle); take it BEFORE CtWdQueueLock. Released in the destructor.
struct CtWdXrQueueGuard {
    CtWdXrQueueGuard() { CtWdScope s("xr mutex wait: vkDeviceWaitIdle"); ct_wd_xr_queue_lock(true); }
    ~CtWdXrQueueGuard() { ct_wd_xr_queue_lock(false); }
    CtWdXrQueueGuard(const CtWdXrQueueGuard&) = delete;
    CtWdXrQueueGuard& operator=(const CtWdXrQueueGuard&) = delete;
};
// std::lock_guard on the renderer's queue lock, with the wait and the hold timed for the watchdog
struct CtWdQueueLock {
    std::unique_lock<std::mutex> lk;
    const char* waitName;
    const char* holdName;
    bool recorded = false;
    std::chrono::steady_clock::time_point t0{}, t1{};
    CtWdQueueLock(const char* wait, const char* hold)
        : lk(gfxvk::graphics_queue_mutex(), std::defer_lock), waitName(wait), holdName(hold) { lock(); }
    void lock() { t0 = std::chrono::steady_clock::now(); { CtWdScope s(waitName); lk.lock(); } t1 = std::chrono::steady_clock::now(); recorded = ct_wd_enter(holdName); }
    void unlock() {
        const auto t2 = std::chrono::steady_clock::now();
        ct_wd_leave(recorded); recorded = false; lk.unlock();
        ct_wd_lock_stat(waitName, holdName,
            (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
            (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
    }
    ~CtWdQueueLock() { if (lk.owns_lock()) unlock(); }
    CtWdQueueLock(const CtWdQueueLock&) = delete;
    CtWdQueueLock& operator=(const CtWdQueueLock&) = delete;
};
