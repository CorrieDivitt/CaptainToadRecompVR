// OSFastMutex ABI/behavior follows Cemu coreinit_Thread.h and coreinit_Synchronization.cpp (MPL-2.0).
// Host wait objects are separate from the 0x2C-byte big-endian guest structure.
#include "runtime.h"
#include <condition_variable>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <memory>
#include <mutex>
#include <unordered_map>

namespace {
struct FastMutex {
    std::mutex guard;
    std::condition_variable changed;
    uint32_t owner=0, count=0;
    // s16b diagnostics (guarded by guard; used only with CT_DIAG_LOCKWAIT)
    std::deque<uint32_t> waiters;
    uint32_t owner_lr=0, waiter_lr=0;
    std::chrono::steady_clock::time_point since{}, report{};
    double held_ms=0, free_ms=0;
    unsigned unlocks=0, wakes=0, lost=0, won=0;
};
const bool diag=getenv("CT_DIAG_LOCKWAIT")!=nullptr;
// s16b: called with guard held just before the lock changes hands or is freed
void diag_change(uint32_t address,FastMutex& m,bool was_held) {
    if (!diag) return;
    const auto now=std::chrono::steady_clock::now();
    if (m.waiters.empty() && !m.won) { m.since=m.report=now; m.held_ms=m.free_ms=0; m.unlocks=m.wakes=m.lost=0; return; }
    (was_held?m.held_ms:m.free_ms)+=std::chrono::duration<double,std::milli>(now-m.since).count();
    m.since=now;
    if (was_held) ++m.unlocks;
    if (now-m.report<std::chrono::seconds(1)) return;
    LOG("[ct diag lock] %08X %.0f ms: held %.1f ms, free %.2f ms, unlocks %u; last owner %08X (lr %08X); waiting %zu, first %08X (lr %08X): woken free %u, lost it again %u, got it %u",
        address,std::chrono::duration<double,std::milli>(now-m.report).count(),m.held_ms,m.free_ms,m.unlocks,m.owner,m.owner_lr,
        m.waiters.size(),m.waiters.empty()?0u:m.waiters.front(),m.waiter_lr,m.wakes,m.lost,m.won);
    m.report=now; m.held_ms=m.free_ms=0; m.unlocks=m.wakes=m.lost=m.won=0;
}
// s16c: guest threads inside OSFastMutex_Lock that had to wait, over all fast mutexes (read by GX2WaitForVsync)
std::atomic<int> waiting_threads{0};
struct WaitingCount {  // counted from the first wait until the lock function is left, however it is left
    bool counted=false;
    void begin() { if (!counted) { counted=true; waiting_threads.fetch_add(1,std::memory_order_relaxed); } }
    ~WaitingCount() { if (counted) waiting_threads.fetch_sub(1,std::memory_order_relaxed); }
};
std::mutex table_guard;
std::unordered_map<uint32_t,std::unique_ptr<FastMutex>> table;
FastMutex& lookup(uint32_t address) {
    if (address<0x10000 || uint64_t(address)+0x2C>0x100000000ull || (address&3))
        fatal("[ct-stop] invalid fast mutex address %08X",address);
    std::lock_guard<std::mutex> lock(table_guard);
    auto& item=table[address];
    if (!item) item=std::make_unique<FastMutex>();
    return *item;
}
uint32_t self() {
    auto id=threads::current_thread();
    if (!id) fatal("[ct-stop] fast mutex called outside a guest thread");
    return id;
}
void publish(uint32_t address,const FastMutex& mutex) {
    st32(address+0x1C,mutex.owner);
    st32(address+0x20,mutex.count);
}
}
int ct_fast_mutex_waiters() { return waiting_threads.load(std::memory_order_relaxed); }  // s16c

HLE(coreinit, OSFastMutex_Init) {
    auto address=arg(c,0);
    auto& mutex=lookup(address);
    std::lock_guard<std::mutex> lock(mutex.guard);
    if (mutex.count) fatal("[ct-stop] reinitializing a locked fast mutex %08X",address);
    mutex.owner=0; mutex.count=0;
    memset(mem::ptr(address),0,0x2C);
    st32(address,0x664D7458); // fMtX
    st32(address+4,arg(c,1));
}
HLE(coreinit, OSFastMutex_Lock) {
    auto address=arg(c,0), id=self();
    auto& mutex=lookup(address);
    std::unique_lock<std::mutex> lock(mutex.guard);
    WaitingCount waitingCount;  // s16c
    const bool contended=diag && mutex.owner && mutex.owner!=id;  // s16b
    if (contended) { diag_change(address,mutex,mutex.owner!=0); mutex.waiters.push_back(id); mutex.waiter_lr=c->lr; }
    bool woken=false;
    while (mutex.owner && mutex.owner!=id) {
        waitingCount.begin();
        if (woken) ++mutex.lost;
        // Never reacquire the guest core while holding the host mutex: its owner may need that core.
        lock.unlock();
        threads::block_begin();
        lock.lock();
        mutex.changed.wait(lock,[&]{return !mutex.owner || mutex.owner==id;});
        woken=true; ++mutex.wakes;
        lock.unlock();
        threads::block_end();
        lock.lock();
    }
    if (mutex.count==UINT32_MAX) fatal("[ct-stop] fast mutex recursion overflow");
    if (contended) {
        ++mutex.won;
        auto it=std::find(mutex.waiters.begin(),mutex.waiters.end(),id);
        if (it!=mutex.waiters.end()) mutex.waiters.erase(it);
    }
    if (diag && !mutex.count) { diag_change(address,mutex,false); mutex.owner_lr=c->lr; }
    mutex.owner=id; ++mutex.count;
    publish(address,mutex);
}
HLE(coreinit, OSFastMutex_TryLock) {
    auto address=arg(c,0), id=self();
    auto& mutex=lookup(address);
    std::lock_guard<std::mutex> lock(mutex.guard);
    if (mutex.owner && mutex.owner!=id) { ret(c,0); return; }
    if (mutex.count==UINT32_MAX) fatal("[ct-stop] fast mutex recursion overflow");
    mutex.owner=id; ++mutex.count;
    publish(address,mutex);
    ret(c,1);
}
HLE(coreinit, OSFastMutex_Unlock) {
    auto address=arg(c,0), id=self();
    auto& mutex=lookup(address);
    bool wake=false;
    {
        std::lock_guard<std::mutex> lock(mutex.guard);
        // Cemu records titles relying on a non-owner unlock being ignored.
        if (mutex.owner!=id) return;
        if (!mutex.count) fatal("[ct-stop] inconsistent fast mutex count");
        if (--mutex.count==0) {
            diag_change(address,mutex,true);  // s16b
            mutex.owner=0; wake=true;
        }
        publish(address,mutex);
    }
    if (wake) mutex.changed.notify_one();
}
