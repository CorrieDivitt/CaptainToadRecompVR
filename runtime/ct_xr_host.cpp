// Captain Toad VR: the Windows OpenXR host (phase 4, P4.5a bring-up).
//
// On only with CT_VR=1. The reference renderer creates its Vulkan instance and device through the VR
// runtime (XR_KHR_vulkan_enable2), so the runtime can add what it needs and both use the GPU the headset
// is attached to; then this file opens a session and runs the headset's frame loop on its own thread.
// It logs what the runtime reports (runtime, headset, refresh rate, per-eye image size, field of view,
// eye distance). P4.5b: each eye's finished picture (the TV scan = eye 0, stereoRight's scan = eye 1, in
// Full SBS stereo, switched on with VR) is blitted into that eye's swapchain image inside the renderer's
// TV present, and the headset shows it as a stereo screen 4 m wide, 3 m ahead (one quad layer per eye;
// CT_VR_SCREEN_DISTANCE moves it).
//
// P4.5c, head tracking: the frame loop reads both eyes' predicted poses every headset frame; at each game
// frame boundary (ct_xr_frame_begin, render thread) the newest ones go to ct_stereo.cpp, which re-targets
// the course camera's matrices to each eye (pose relative to the recentre point, which stands for the
// middle of a table: the point the game camera looks at sits there (CT_VR_TABLE), the game world's up is
// the room's up (CT_VR_LEVEL=0: not), and Page Up / Page Down set the model's size). The game's flat layout
// draws (HUD, menus over a course) go on a panel fixed in the room (CT_VR_HUD). A frame drawn that way is
// shown as a projection layer with the poses and frustum it was drawn for, so the runtime reprojects the
// game's 60 fps to the headset's rate; a frame with no course camera (menus, loading) stays on the screen.
// Both eyes draw the same frustum, the union of the two eyes' (CT_VR_SHARED_FOV=0: each its own): flat
// draws that are the same in both pictures (the HUD, until it has its own layer) then land in one place
// for both eyes instead of doubling. F8 recentres; CT_VR_HEAD=0 keeps the stereo screen for everything.
//
// Called through weak declarations from gfx/vulkan/backend.cpp (tools/runtime_patches/graphics.py); the
// OpenXR loader is linked statically on Windows (tools/runtime_patches/core.py, CMakeLists), which
// defines CT_OPENXR. Without it, or without CT_VR=1, the renderer creates its Vulkan objects as before.
#include "runtime.h"
#include "ct_vr.h"
#include "screenshot.h"

#ifdef CT_OPENXR
#include "gfx/vulkan/backend.h"
#include "gfx/vulkan/deferred_dispatch.h"
#include "gfx/vulkan/stereo.h"
#include "input_map.h"
#include "gfx/stereo.h"
#define XR_USE_GRAPHICS_API_VULKAN
#include <vulkan/vulkan.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdarg>
#include <ctime>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>
#include <algorithm>
#include <array>
#include <map>
#include <string>
#define CT_WD_WEAK  // s11b: the watchdog hooks are defined in this file
#include "gfx/vulkan/ct_vr_watch.h"

// s11c: every "[ct vr ...]" line starts with the local wall-clock time (to match SteamVR's logs) and a short thread number:
// "12:34:56.789 t3 [ct vr] ...". The other log lines (game, [ct follow], [ct height]) are untouched.
static void vr_logf(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
static void vr_logf(const char* fmt, ...) {
    static std::atomic<int> nextThread{0};
    thread_local const int tid = ++nextThread;
    char body[2048];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(body, sizeof body, fmt, ap);
    va_end(ap);
    const auto now = std::chrono::system_clock::now();
    const std::time_t t = std::chrono::system_clock::to_time_t(now);
    const int ms = int(std::chrono::duration_cast<std::chrono::milliseconds>(now.time_since_epoch()).count() % 1000);
    std::tm tmv{};
#ifdef _WIN32
    localtime_s(&tmv, &t);
#else
    localtime_r(&t, &tmv);
#endif
    log_msg("%02d:%02d:%02d.%03d t%d %s", tmv.tm_hour, tmv.tm_min, tmv.tm_sec, ms, tid, body);
}

// ---- s11b: watchdog. Each thread keeps a small stack of "call, start time" entries (CtWdScope, CtWdQueueLock around
// the XR calls and the queue lock here, and around vkQueueSubmit/vkQueuePresentKHR/wait-idle/fence waits in the
// renderer). A watchdog thread logs any call that has been inside for 500 ms or more (then every 2 s), and what every
// other tracked thread is doing. Logging only. On with CT_VR=1 once the session is made; CT_VR_WATCHDOG=0: off.
namespace ctwd {
using clk = std::chrono::steady_clock;
constexpr int kSlots = 24, kDepth = 8;
struct Entry { std::atomic<const char*> name{nullptr}; std::atomic<long long> startNs{0}; };
struct Slot {
    std::atomic<const char*> name{nullptr};
    char fallback[64]{};
    std::atomic<int> depth{0};
    Entry e[kDepth];
};
Slot slots[kSlots];
std::atomic<int> count{0};
std::atomic<bool> on{false}, quit{false};
std::thread th;
thread_local Slot* mine = nullptr;
thread_local bool full = false;
long long now_ns() { return std::chrono::duration_cast<std::chrono::nanoseconds>(clk::now().time_since_epoch()).count(); }
Slot* me(const char* first) {
    if (mine) return mine;
    if (full) return nullptr;
    const int i = count.fetch_add(1);
    if (i >= kSlots) { full = true; count.store(kSlots); return nullptr; }
    Slot& s = slots[i];
    std::snprintf(s.fallback, sizeof s.fallback, "thread-%d@%s", i, first ? first : "?");
    s.name.store(s.fallback);
    mine = &s;
    return mine;
}
// "idle" or "in <innermost call> for N ms (stack: outer N ms > inner N ms)"
void describe(Slot& s, long long now, char* out, size_t cap) {
    const int d = s.depth.load(std::memory_order_acquire);
    if (d <= 0 || d > kDepth) { std::snprintf(out, cap, "idle"); return; }
    size_t n = 0;
    out[0] = 0;
    const long long inner = (now - s.e[d - 1].startNs.load()) / 1000000;
    n += size_t(std::snprintf(out, cap, "in %s for %lld ms (stack: ", s.e[d - 1].name.load() ? s.e[d - 1].name.load() : "?", inner));
    for (int i = 0; i < d && n < cap; ++i) {
        const char* nm = s.e[i].name.load();
        n += size_t(std::snprintf(out + n, cap - n, "%s%s %lld ms", i ? " > " : "", nm ? nm : "?", (now - s.e[i].startNs.load()) / 1000000));
    }
    if (n < cap) std::snprintf(out + n, cap - n, ")");
}
void run() {
    struct Rep { long long start = 0, last = 0; const char* name = nullptr; } rep[kSlots];
    while (!quit.load()) {
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
        const long long now = now_ns();
        const int n = std::min<int>(count.load(), kSlots);
        for (int i = 0; i < n; ++i) {
            Slot& s = slots[i];
            const int d = s.depth.load(std::memory_order_acquire);
            if (d <= 0 || d > kDepth) { rep[i] = Rep{}; continue; }
            int pick = -1;
            for (int e = d - 1; e >= 0; --e)
                if (now - s.e[e].startNs.load() >= 500000000LL) { pick = e; break; }
            if (pick < 0) { rep[i] = Rep{}; continue; }
            const char* call = s.e[pick].name.load();
            const long long start = s.e[pick].startNs.load();
            if (rep[i].name == call && rep[i].start == start && now - rep[i].last < 2000000000LL) continue;
            rep[i] = Rep{start, now, call};
            char buf[640];
            vr_logf("[ct vr watchdog] %s stuck in %s for %lld ms", s.name.load() ? s.name.load() : "?", call ? call : "?", (now - start) / 1000000);
            for (int j = 0; j < n; ++j) {
                describe(slots[j], now, buf, sizeof buf);
                vr_logf("[ct vr watchdog]   %s%s: %s", j == i ? "(stuck) " : "", slots[j].name.load() ? slots[j].name.load() : "?", buf);
            }
        }
    }
}
void start() {
    const char* e = std::getenv("CT_VR_WATCHDOG");
    if ((e && e[0] == '0') || on.load()) return;
    quit = false;
    on = true;
    th = std::thread(run);
    vr_logf("[ct vr watchdog] on: logs any call stuck 500 ms or more, with what every thread is doing (CT_VR_WATCHDOG=0: off)");
}
void stop() {
    quit = true;
    on = false;
    if (th.joinable()) th.join();
}
}  // namespace ctwd
namespace xrt { thread_local bool tlRender = false; }  // s11f: this thread is the render thread
bool ct_vr_wd_enter(const char* call) {
    if (!ctwd::on.load(std::memory_order_relaxed)) return false;
    ctwd::Slot* s = ctwd::me(call);
    if (!s) return false;
    const int d = s->depth.load(std::memory_order_relaxed);
    if (d >= ctwd::kDepth) return false;
    s->e[d].name.store(call, std::memory_order_relaxed);
    s->e[d].startNs.store(ctwd::now_ns(), std::memory_order_relaxed);
    s->depth.store(d + 1, std::memory_order_release);
    return true;
}
void ct_vr_wd_leave(bool recorded) {
    if (!recorded || !ctwd::mine) return;
    const int d = ctwd::mine->depth.load(std::memory_order_relaxed);
    if (d > 0) ctwd::mine->depth.store(d - 1, std::memory_order_release);
}
void ct_vr_wd_thread(const char* name) {
    ctrace::name_thread(name);  // s11k: thread label in the CT_VR_TRACE_RENDER file (names are literals)
    if (name && std::strcmp(name, "render") == 0) xrt::tlRender = true;  // s11f
    if (!ctwd::on.load(std::memory_order_relaxed)) return;
    if (ctwd::Slot* s = ctwd::me(name)) s->name.store(name);
}  // the renderer's queue lock (pod_commands.cpp)
// session 8a: headset timing, logging only. Every 3 s one "[ct vr timing]" line: how regularly the frame
// loop ran (8.3 ms at 120 Hz; over 12 ms = a headset frame missed), how long it waited for the renderer's
// queue lock, and on the render thread how long handing pictures to the headset took.
namespace xrt {
using clk = std::chrono::steady_clock;
inline double ms(clk::duration d) { return std::chrono::duration<double, std::milli>(d).count(); }
struct Stat {
    double sum = 0, max = 0;
    unsigned n = 0, over = 0;
    void add(double v, double limit) { sum += v; if (v > max) max = v; ++n; if (v > limit) ++over; }
    double avg() const { return n ? sum / n : 0.0; }
};
std::mutex m;
Stat loop, waitFrame, beginLock, endLock, endFrame, recordLock, imageWait, submittedLock;
unsigned noRender = 0, fresh = 0;
// s11f: queue lock statistics per site (key = the wait-name literal), own mutex; renderWaitNs = waits on the render thread
struct LockSite { const char* key = nullptr; const char* hold = nullptr; unsigned n = 0; double waitSum = 0, waitMax = 0, holdSum = 0, holdMax = 0; };
constexpr int kSites = 32;
std::mutex sm;
LockSite sites[kSites];
double renderWaitMs = 0;
// s11e: the runtime is SteamVR (set once at instance creation); first layered frame seen; timing windows since then; last class
bool steamvr = false;
bool layeredSeen = false;
int windowsAfterLayer = 0;
int lastClass = -1;  // 0 NORMAL, 1 INTERMEDIATE, 2 DEGRADED
}
// s11f: called from CtWdQueueLock when a queue lock is released
void ct_vr_lock_stat(const char* site, const char* hold, long long waitNs, long long holdNs) {
    const double w = double(waitNs) * 1e-6, h = double(holdNs) * 1e-6;
    std::lock_guard<std::mutex> l(xrt::sm);
    xrt::LockSite* e = nullptr;
    for (auto& x : xrt::sites) { if (x.key == site) { e = &x; break; } if (!x.key) { x.key = site; x.hold = hold; e = &x; break; } }
    if (!e) return;
    ++e->n; e->waitSum += w; e->holdSum += h;
    if (w > e->waitMax) e->waitMax = w;
    if (h > e->holdMax) e->holdMax = h;
    if (xrt::tlRender) xrt::renderWaitMs += w;
}
// s11f: the per-site text for the timing line, then reset
static std::string take_lock_sites(unsigned pictures) {
    std::string out;
    std::lock_guard<std::mutex> l(xrt::sm);
    for (auto& x : xrt::sites) {
        if (!x.key || !x.n) continue;
        const char* nm = x.key;
        if (std::strncmp(nm, "queue lock wait: ", 17) == 0) nm += 17;
        char b[320];
        std::snprintf(b, sizeof b, "%s%s n=%u wait avg %.2f max %.2f hold avg %.2f max %.2f", out.empty() ? "" : "; ", nm, x.n,
            x.waitSum / x.n, x.waitMax, x.holdSum / x.n, x.holdMax);
        out += b;
        x.n = 0; x.waitSum = x.waitMax = x.holdSum = x.holdMax = 0;
    }
    char t[160];
    std::snprintf(t, sizeof t, "%ssum of render-thread lock waits %.1f ms = %.2f ms per picture (%u pictures)", out.empty() ? "" : "; ",
        xrt::renderWaitMs, pictures ? xrt::renderWaitMs / pictures : 0.0, pictures);
    out += t;
    xrt::renderWaitMs = 0;
    return out;
}
// s11g CT_VR_XR_QUEUE=1: OpenXR on its own queue (same family, one more queue) with its own mutex.
namespace xrq {
std::mutex mtx;                 // guards the XR queue and every call that may use it (OpenXR external synchronisation)
bool deviceExtra = false;       // the device was created with the extra queue
bool on = false;                // the session is bound to the extra queue; set once in ct_xr_vk_ready, before any lock is taken
uint32_t family = 0, index = 0, familyCount = 0;
VkQueue queue = VK_NULL_HANDLE; // the XR queue
VkSemaphore sem = VK_NULL_HANDLE;  // signalled by an empty batch on the game queue, waited for by an empty batch on the XR queue
VkFence fence = VK_NULL_HANDLE;    // signalled by that XR batch
bool pending = false;           // the XR batch was submitted and the fence not yet waited for / reset
bool broken = false;            // an ordering submit failed: no more ordering (logged once)
}
// The lock(s) a site takes. Switch 0 (xrq::on false): exactly the game's queue lock (CtWdQueueLock, same names as before).
// Switch 1: XrOnly = the XR mutex; Both = the XR mutex, then the game lock. Released in the reverse order.
struct CtXrSite {
    enum Kind { XrOnly, Both };
    bool useXr, useGame;
    std::unique_lock<std::mutex> xr{xrq::mtx, std::defer_lock};
    const char *gw, *gh, *xw, *xh;
    bool xrec = false;
    std::chrono::steady_clock::time_point t0{}, t1{};
    std::optional<CtWdQueueLock> game;
    CtXrSite(Kind k, const char* gameWait, const char* gameHold, const char* xrWait, const char* xrHold)
        : useXr(xrq::on), useGame(!xrq::on || k == Both), gw(gameWait), gh(gameHold), xw(xrWait), xh(xrHold) { lock(); }
    void lock() {
        if (useXr) {
            t0 = std::chrono::steady_clock::now();
            { CtWdScope s(xw); xr.lock(); }
            t1 = std::chrono::steady_clock::now();
            xrec = ct_wd_enter(xh);
        }
        if (useGame) game.emplace(gw, gh);
    }
    void unlock() {
        game.reset();  // the game lock first
        if (useXr && xr.owns_lock()) {
            const auto t2 = std::chrono::steady_clock::now();
            ct_wd_leave(xrec); xrec = false; xr.unlock();
            ct_wd_lock_stat(xw, xh,
                (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count(),
                (long long)std::chrono::duration_cast<std::chrono::nanoseconds>(t2 - t1).count());
        }
    }
    ~CtXrSite() { unlock(); }
    CtXrSite(const CtXrSite&) = delete;
    CtXrSite& operator=(const CtXrSite&) = delete;
};
// s11g2: vkDeviceWaitIdle (gfx/vulkan/backend.cpp device_wait_idle) needs every queue externally synchronised, the XR queue included.
// Called with lock=true BEFORE the game's queue lock and lock=false after the wait. Does nothing unless CT_VR_XR_QUEUE=1 is active.
void ct_vr_xr_queue_lock(bool lock) {
    if (!xrq::on) return;  // xrq::on is set once in ct_xr_vk_ready, before any lock is taken
    if (lock) xrq::mtx.lock(); else xrq::mtx.unlock();
}
#ifdef _WIN32
extern "C" __declspec(dllimport) short __stdcall GetAsyncKeyState(int);  // user32: the recentre key
#endif

namespace {
// Both eyes as the runtime reports them (poses in the seated space) and the frustum each is drawn with.
struct EyeView {
    XrPosef pose{{0, 0, 0, 1}, {0, 0, 0}};
    XrFovf fov{};
};
struct ViewSet {
    bool valid = false;
    EyeView eye[2];
};
struct Host {
    XrInstance instance = XR_NULL_HANDLE;
    XrSystemId system = XR_NULL_SYSTEM_ID;
    XrSession session = XR_NULL_HANDLE;
    XrSpace local = XR_NULL_HANDLE;
    PFN_xrGetVulkanGraphicsRequirements2KHR requirements = nullptr;
    PFN_xrCreateVulkanInstanceKHR createInstance = nullptr;
    PFN_xrGetVulkanGraphicsDevice2KHR graphicsDevice = nullptr;
    PFN_xrCreateVulkanDeviceKHR createDevice = nullptr;
    VkInstance vkInstance = VK_NULL_HANDLE;   // created through the runtime
    VkPhysicalDevice vkPhysical = VK_NULL_HANDLE;
    bool vkDevice = false;                    // the device was created through the runtime
    std::thread thread;
    std::atomic<bool> stop{false};
    std::atomic<bool> running{false};      // the session is between begin and end
    // P4.5b: one swapchain per eye, filled on the render thread, shown by the frame loop
    XrSwapchain swapchain[2]{XR_NULL_HANDLE, XR_NULL_HANDLE};
    std::vector<XrSwapchainImageVulkan2KHR> images[2];
    uint32_t width = 1920, height = 1080;
    uint32_t pictureWidth = 0, pictureHeight = 0;  // the game picture's size the eye images were made for
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool swapchainsFailed = false;
    bool acquired[2]{false, false};        // render thread: an image waits for its release
    // s11b CT_VR_SWAP_TIMEOUT_SKIP: an image kept acquired after a timed-out wait; ready: acquired and waited for
    bool ready[2]{false, false};
    uint32_t keptIndex[2]{0, 0};
    bool frameSkipped = false;             // this game frame's picture was not blitted (timed-out wait): nothing to hand back
    std::atomic<bool> hasPicture{false};   // a released picture can be shown
    // s11d CT_VR_FIRST_LAYER_DELAY_MS: steady-clock ns when the eye swapchains were made (0: none yet); 'ended': delay-over logged
    std::atomic<long long> swapMadeNs{0};
    std::atomic<bool> delayEnded{false};
    std::atomic<unsigned> delayFrames{0};
    // P4.5c head tracking
    std::mutex poseMutex;                  // latest, recentre, the reference
    ViewSet latest;                        // frame loop: the eyes predicted for the coming headset frame
    bool recentre = true;                  // take the next tracked head pose as the reference
    double refSin = 0, refCos = 1, refPos[3]{};  // the reference: a turn about the vertical and a position
    ViewSet drawing;                       // render thread: the eyes the frame being drawn uses
    bool eyesSet = false;                  // render thread: ct_stereo has eyes
    ViewSet recorded;                      // render thread: the eyes of the picture in the acquired images
    bool recordedTracked = false;
    ViewSet shown;                         // queue lock: the eyes of the released picture
    bool shownTracked = false;
    ~Host() {
        // process exit: end the frame loop; the runtime cleans up after the process
        stop = true;
        if (thread.joinable()) thread.join();
        ctwd::stop();
    }
};
Host g;
bool g_tried = false;

bool wanted() {
    static const bool on = [] {
        const char* e = std::getenv("CT_VR");
        return e && e[0] == '1';
    }();
    return on;
}

bool env_off(const char* name) {
    const char* e = std::getenv(name);
    return e && e[0] == '0';
}
const bool g_headTracking = !env_off("CT_VR_HEAD");
const bool g_sharedFov = !env_off("CT_VR_SHARED_FOV");
const bool g_level = !env_off("CT_VR_LEVEL");  // the game world's up is the room's up (ct_vr.h)
// What the player sets while playing, kept in save/ct_vr_scale.txt (three numbers):
//   units    game units to one metre: the size of the course model (smaller number, larger model)
//   reach    how far away the model sits, as a factor on CT_VR_TABLE (1: as set there)
//   screen   the size of the stereo screen menus are shown on (1: 4 m wide at 3 m)
// In the headset the right stick's up/down no longer tilts the game camera (ct_xr_pad): up/down sets
// the model's size, or the menu screen's size while a menu is shown; with the left stick pressed in (L3), right stick up/down
// moves the model away from or towards the player. Page Up / Page Down do what stick up / down do;
// Home puts the three start values back. CT_VR_UNITS_PER_METRE sets the start size and wins over the file.
const char* const kScaleFile = "save/ct_vr_scale.txt";
struct Saved { double units = 3000.0, reach = 1.0, screen = 1.0, height = 0.0; };  // s10d: height, metres (4th number, optional)
Saved start_values() {
    Saved v;
    if (FILE* f = std::fopen(kScaleFile, "r")) {
        Saved r;
        const int n = std::fscanf(f, "%lf %lf %lf %lf", &r.units, &r.reach, &r.screen, &r.height);
        std::fclose(f);
        if (n >= 1 && r.units >= 100.0 && r.units <= 100000.0) v.units = r.units;
        if (n >= 2 && r.reach >= 0.15 && r.reach <= 5.0) v.reach = r.reach;
        if (n >= 3 && r.screen >= 0.25 && r.screen <= 4.0) v.screen = r.screen;
        if (n >= 4 && r.height >= -1.5 && r.height <= 1.5) v.height = r.height;
    }
    const char* e = std::getenv("CT_VR_UNITS_PER_METRE");
    const double env = e && *e ? std::atof(e) : 0.0;
    if (env >= 100.0 && env <= 100000.0) v.units = env;
    return v;
}
const Saved g_start = start_values();
std::atomic<double> g_unitsPerMetre{g_start.units}, g_reach{g_start.reach}, g_screenScale{g_start.screen};
// the game's controller, as last read (ct_xr_pad): right stick up/down and whether it is pressed in
std::atomic<float> g_stickY{0.0f};
std::atomic<bool> g_stickPressed{false};
// s10d: the course follows Captain Toad (L3 toggles), L1/R1 lower/raise the course
const bool g_followAllowed = !env_off("CT_VR_TOAD_FOLLOW");  // 0: no follow, L3 not used
const bool g_padHeight = !env_off("CT_VR_PAD_HEIGHT");       // 0: L1/R1 go to the game, no height offset
std::atomic<bool> g_followOn{g_followAllowed};
std::atomic<double> g_heightOffset{g_start.height};  // metres, added to the table height (-1.5 .. 1.5)
double height_offset() { return g_padHeight ? g_heightOffset.load(std::memory_order_relaxed) : 0.0; }
// session 8i: the size every course starts at (the player's own size applies after that); Home goes back to it
const double g_defaultUnits = [] {
    const char* e = std::getenv("CT_VR_UNITS_PER_METRE");
    const double v = e && *e ? std::atof(e) : 0.0;
    return v >= 100.0 && v <= 100000.0 ? v : 1200.0;  // session 8j: 1200 (was 3000)
}();
const double g_followDead = [] {
    const char* e = std::getenv("CT_VR_FOLLOW_DEAD");
    const double v = e && *e ? std::atof(e) : 30.0;
    return v >= 0.0 && v <= 5000.0 ? v : 30.0;
}();
const double g_followTau = [] {
    const char* e = std::getenv("CT_VR_FOLLOW_TAU");
    const double v = e && *e ? std::atof(e) : 1.0;
    return v >= 0.05 && v <= 60.0 ? v : 1.0;
}();
// s12b: follow mode also follows Captain Toad's height (the anchor's y). g_followHeight can be set at run time (VR options menu).
std::atomic<bool> g_followHeight{!env_off("CT_VR_FOLLOW_HEIGHT")};
const double g_followHeightDead = [] {
    const char* e = std::getenv("CT_VR_FOLLOW_HEIGHT_DEAD");
    const double v = e && *e ? std::atof(e) : 40.0;
    return v >= 0.0 && v <= 5000.0 ? v : 40.0;
}();
const double g_followHeightTau = [] {
    const char* e = std::getenv("CT_VR_FOLLOW_HEIGHT_TAU");
    const double v = e && *e ? std::atof(e) : 1.0;
    return v >= 0.05 && v <= 60.0 ? v : 1.0;
}();
std::atomic<bool> g_showingCourse{false};  // frame loop: the head-tracked view is up (not the menu screen)

// s11n: first person (L2 toggles, only while a course is shown). CT_VR_FP=0: L2 goes to the game as before.
// The course is drawn life-size around the player: units per metre = Toad's eye height (CT_VR_FP_EYE game units
// above his feet) / the player's standing eye height above the floor (from a STAGE / LOCAL_FLOOR space when the
// runtime has one, else CT_VR_FP_PLAYER_EYE metres); CT_VR_FP_UNITS overrides the result. Toad's feet are held on
// the floor point under the player's head at toggle time, every frame (CT_VR_FP_SMOOTH: weight of the old value
// per 60 Hz frame, 0 = off), and CT_VR_FP_FORWARD moves the eye ahead of Toad along the game camera's horizontal view.
const bool g_fpAllowed = !env_off("CT_VR_FP");
double fp_env(const char* name, double def, double lo, double hi) {
    const char* e = std::getenv(name);
    if (!e || !*e) return def;
    const double v = std::atof(e);
    return v >= lo && v <= hi ? v : def;
}
// s11q: Toad's eye height in game units above his feet: default 95; L1/R1 change it live in first person (30..200, ~40 units/s) and the
// value is kept in save/ct_vr_fp.txt; CT_VR_FP_EYE overrides what the file says at start.
const char* const kFpFile = "save/ct_vr_fp.txt";
double fp_eye_start() {
    double v = 95.0;
    if (FILE* f = std::fopen(kFpFile, "r")) {
        double r = 0.0;
        const int n = std::fscanf(f, "%lf", &r);
        std::fclose(f);
        if (n == 1 && r >= 30.0 && r <= 200.0) v = r;
    }
    return fp_env("CT_VR_FP_EYE", v, 10.0, 400.0);
}
std::atomic<double> g_fpEye{fp_eye_start()};
const double g_fpPlayerEye = fp_env("CT_VR_FP_PLAYER_EYE", 1.6, 0.5, 2.5);
const double g_fpUnitsEnv = fp_env("CT_VR_FP_UNITS", 0.0, 5.0, 100000.0);
const double g_fpSmooth = fp_env("CT_VR_FP_SMOOTH", 0.2, 0.0, 0.95);
const double g_fpForward = fp_env("CT_VR_FP_FORWARD", 0.0, -500.0, 500.0);
// s11r: the eye (held point) sits CT_VR_FP_FACE_FORWARD game units ahead of Toad's feet along Toad's own horizontal facing (needs a known
// pose keeper type, see ct_toad_front in ct_frame.cpp); the facing is smoothed as an angle, CT_VR_FP_FACE_SMOOTH = weight of the old
// angle per 60 Hz frame. The view itself never turns with Toad.
const double g_fpFaceForward = fp_env("CT_VR_FP_FACE_FORWARD", 35.0, -100.0, 200.0);
const double g_fpFaceSmooth = fp_env("CT_VR_FP_FACE_SMOOTH", 0.7, 0.0, 0.95);
// s11p: near plane while first person is on, metres (CT_VR_FP_NEAR; 0 = the game's own near). At ~37 units/m the game's near of
// 100 units is 2.7 m and cut away everything close; 0.1 m is about 3.75 units.
const double g_fpNear = fp_env("CT_VR_FP_NEAR", 0.1, 0.0, 5.0);
// s12i: CT_VR_FP_ALIGN (default 1; 0 = old behaviour). At first-person entry the world yaw of the room's forward is fixed so that
// the direction the player's head points in now becomes Toad's facing in the game world; it stays for the whole first-person
// session (head turning stays free). g_fpYawWorld = world heading of the room's forward, atan2(x, z), increasing to the left.
const bool g_fpAlign = !env_off("CT_VR_FP_ALIGN");
std::atomic<double> g_fpYawWorld{0.0};
std::atomic<bool> g_fpYawLocked{false};
std::atomic<bool> g_fpYawNeed{false};  // set at entry; the camera hook does the lock on the game thread
// s12o: CT_VR_FP_TURN: toad (default; unset/1/toad) = the right stick turns the game camera, the locked world yaw follows the game camera's
// yaw change while the stick is held (|rx| > 0.2), and Toad's own facing (the PlayerProperty front vector) turns too (CT_VR_FP_TURN_SPEED deg/s,
// default 90); cam = view only, Toad's facing is not touched; 0 = the old behaviour (the view stays locked). Game thread only, except g_fpTurnStick (pad) which is the same thread too.
const int g_fpTurnMode = [] {
    const char* e = std::getenv("CT_VR_FP_TURN");
    if (e && e[0] == '0') return 0;
    if (e && !std::strcmp(e, "cam")) return 1;
    return 2;
}();
const double g_fpTurnSpeed = fp_env("CT_VR_FP_TURN_SPEED", 90.0, 1.0, 720.0);
std::atomic<float> g_fpTurnStick{0.0f};     // the right stick's X as the game gets it in first person (raw), 0 when it does not
std::atomic<bool> g_fpCamHave{false};       // g_fpCamPrev is valid
std::atomic<double> g_fpCamPrev{0.0};       // the game camera's yaw at the last game frame while first person is locked
unsigned long long g_fpCamFrame = ~0ull;
std::atomic<bool> g_turnLogPending{false};  // 'toad' mode: a yaw was written, log it with the read-back after the game update
std::atomic<double> g_turnWrote{0.0};
struct FpState {
    double units = 0.0, playerEye = 0.0, table[3] = {0, 0, 0}, feet[3] = {0, 0, 0};
    bool feetSet = false;
    unsigned long long feetFrame = 0;
    double faceAng = 0.0;  // s11r: smoothed facing as atan2(x, z)
    bool faceSet = false;
    unsigned long long faceFrame = 0;
    int missing = 0;
};
FpState g_fp;
std::mutex g_fpMutex;
std::atomic<bool> g_fpOn{false};
// s12j: mine-cart camera. CT_VR_CART_CAM: unset/1/path = the game camera's own path (default), 0 = off ("chase" is not written: = path).
// CT_VR_CART_YAW_TAU seconds (default 0.6), CT_VR_CART_STICK_SPEED deg/s (default 90, right stick left/right, dead zone 0.2),
// CT_VR_CART_CUT units (default 800: a game camera jump of more than that in one frame snaps the yaw instead of smoothing it).
const int g_cartMode = [] {
    const char* e = std::getenv("CT_VR_CART_CAM");
    return e && e[0] == '0' && !e[1] ? 0 : 1;
}();
const bool g_cartChaseAsked = [] { const char* e = std::getenv("CT_VR_CART_CAM"); return e && !std::strcmp(e, "chase"); }();
const double g_cartYawTau = fp_env("CT_VR_CART_YAW_TAU", 0.6, 0.0, 10.0);
const double g_cartStickSpeed = fp_env("CT_VR_CART_STICK_SPEED", 90.0, 0.0, 720.0);
const double g_cartCut = fp_env("CT_VR_CART_CUT", 800.0, 10.0, 1.0e6);
std::atomic<bool> g_cartOn{false};
std::atomic<float> g_cartStick{0.0f};  // the right stick's X after the dead zone, -1..1 (right positive); ct_xr_pad
FpState g_cartFp;                       // g_fpMutex: units (per metre), playerEye, table as first person has them
std::atomic<double> g_headFloorY{-1.0};  // frame loop: the eyes' height above the floor space's floor, -1 = unknown
XrSpace g_floorSpace = XR_NULL_HANDLE;
void fp_leave(const char* why);

// s11o: touch cursor (Xbox-style pad). Hold ZR: the right stick moves a cursor over the GamePad picture, the pad's "A" held is a touch.
// CT_VR_TOUCH_CURSOR=0: off. CT_VR_TOUCH_SPEED: picture widths per second at full stick (default 1/1.2). CT_VR_TOUCH_DEPTH: metres in front
// of the head at which the cursor is drawn (default 1.5). CT_VR_TOUCH_BUTTON=<hex VPAD bit>: the touch button (default: the one the
// controls mapping gives the pad's bottom button, by default VPAD B 0x4000).
const bool g_touchCursor = !env_off("CT_VR_TOUCH_CURSOR");
const double g_touchSpeed = fp_env("CT_VR_TOUCH_SPEED", 1.0 / 1.2, 0.05, 10.0);
const double g_touchDepth = fp_env("CT_VR_TOUCH_DEPTH", 1.5, 0.3, 10.0);
// s11q: CT_VR_TOUCH_RECENTRE=0: the cursor stays where it was between uses (default: back to the middle at each ZR press).
// CT_VR_TOUCH_HEADFOLLOW 0..1 (default 0.5): how much of a head turn the cursor goes with (1 = fixed in the picture as before, 0 = fixed in the world).
const bool g_touchRecentre = !env_off("CT_VR_TOUCH_RECENTRE");
const double g_touchFollow = fp_env("CT_VR_TOUCH_HEADFOLLOW", 0.5, 0.0, 1.0);
std::atomic<bool> g_curOn{false};    // ct_xr_pad (game thread): cursor mode is on
std::atomic<bool> g_curDown{false};  // the touch button is held in cursor mode
std::atomic<float> g_curU{0.5f}, g_curV{0.5f};  // the cursor on the GamePad picture, 0..1 from the top left
uint32_t touch_button_bit() {
    if (const char* e = std::getenv("CT_VR_TOUCH_BUTTON")) {
        const unsigned long v = std::strtoul(e, nullptr, 16);
        if (v) return uint32_t(v);
    }
    for (int a = input_map::kA; a <= input_map::kY; ++a)
        if (input_map::face_input(a) == input_map::kPadA) {
            const uint32_t bit = input_map::action_bit(a);
            if (bit) return bit;
        }
    return 0x4000u;
}

// up to three numbers, comma-separated, from an environment variable
void env_numbers(const char* name, double* out, int count) {
    const char* e = std::getenv(name);
    for (int i = 0; e && *e && i < count; ++i) {
        char* end = nullptr;
        const double v = std::strtod(e, &end);
        if (end == e) break;
        out[i] = v;
        e = *end == ',' ? end + 1 : end;
    }
}
// CT_VR_TABLE=ahead,down (metres from the recentre point, default 0.8,0.4): where the course model's
// middle (the point the game camera looks at) sits.
// CT_VR_HUD=distance,width,height (metres, default 2,1.8,0: straight ahead at eye height); CT_VR_HUD=0: off
// (the HUD is then drawn over the whole view, as before).
struct Layout {
    double table[2] = {0.8, 0.4};
    double hud[3] = {2.0, 1.8, 0.0};
    bool hudOn = true;
    Layout() {
        env_numbers("CT_VR_TABLE", table, 2);
        env_numbers("CT_VR_HUD", hud, 3);
        hudOn = !env_off("CT_VR_HUD") || std::strchr(std::getenv("CT_VR_HUD"), ',') != nullptr;
        if (!(hud[0] > 0.2)) hud[0] = 2.0;
        if (!(hud[1] > 0.1)) hud[1] = 1.8;
    }
};
const Layout g_layout;

// Driving the game's camera (ct_vr.h): the frames the game thread made Views for, newest last, so the
// render thread can find the eyes a View belongs to (ct_stereo.cpp asks through camera_lookup).
struct Driven {
    unsigned serial = 0;
    int eye = -1;  // s12t: -1 the head's entry, 0/1 a plan B eye's entry (the eye whose picture is drawn with it)
    float view[12]{};
    ViewSet views;
    CtVrFrame frame{};
};
std::mutex g_drivenMutex;
Driven g_drivenRing[32];
unsigned g_drivenSerial = 0;
bool g_gameFrameSet = false;  // g_drivenMutex: the eyes latched for the game frame being computed
ViewSet g_gameViews;
CtVrFrame g_gameFrame{};
const bool g_drive = !env_off("CT_VR_DRIVE");  // 0: the game keeps its own camera

// The course fixed on the table (session 4, the owner's choice): one point of the game's world, the
// anchor, sits at the table point and stays there. The game camera's own travel (following Captain Toad,
// zooming, a course's opening fly-over) no longer moves the course; only the camera's heading still
// turns it about the anchor, so the right stick turns the model as before.
// Session 4b (headset test 22): the anchor is the middle of the course, so that turning shows its far
// side too. The middle comes from the objects the game draws (ct_stereo_frame_box): their boxes are
// joined over frames into the course's box, and the anchor takes that box's middle across and in depth.
// Its height stays the one the view started with (the camera's target when believable, else the point of
// its axis nearest the world's origin: the owner found that start "in the right place"). The first
// version moved the anchor to the camera's target when that first became believable; the log of test 22
// showed that target to be a passing one of the opening (-2078, -359, 27), far from the course, while in
// play it is (Toad's x, -350, 0): it follows Captain Toad and is no middle.
// When the game camera cuts (or pauses for half a second), the objects of the next 45 game frames are
// joined into a second box. A box unlike the course's is a new course: the anchor glides to its middle
// over a second. A like one is the same course seen again: nothing moves. F8 puts the anchor on the
// middle of everything seen so far, at once.
// CT_VR_FOLLOW=1: as before session 4, the camera's target is held at the table every frame.
struct CourseBox {
    bool set = false;
    double lo[3]{}, hi[3]{};
    unsigned frames = 0;
    void add(const double* l, const double* h) {
        for (int k = 0; k < 3; ++k) {
            lo[k] = set ? std::fmin(lo[k], l[k]) : l[k];
            hi[k] = set ? std::fmax(hi[k], h[k]) : h[k];
        }
        set = true;
        ++frames;
    }
};
struct Anchor {
    bool set = false, gliding = false, probing = false, probeForced = false;
    double p[3]{}, from[3]{}, to[3]{};  // the anchor in the game's world; a glide's ends
    double probeWant[3]{};              // where the view that started the probe would have put it
    CourseBox course, probe;
    unsigned boxSeq = 0;
    unsigned long long glideStart = 0, probeStart = 0;
    struct Seen {                       // each game camera at its last update
        unsigned id = 0;
        double cam[3]{}, ahead[3]{};
        unsigned long long frame = 0;
    } seen[4];
};
Anchor g_anchor;                      // g_drivenMutex
unsigned long long g_gameFrames = 0;  // g_drivenMutex: game frames counted by ct_xr_game_frame
std::atomic<bool> g_anchorReset{false};
// F6, the comparison capture (session 4d): for 120 game frames the head pose is frozen and the picture is
// drawn three ways in turn, four frames each: as usual (the game's camera at the middle of the head, each
// eye moved to its side afterwards), then with the game's own camera at the left eye, then at the right
// eye. In the last two the game itself draws that eye's picture, so everything in it is right by
// construction (both halves of the saved picture are then the same). Comparing them with the usual
// picture's halves shows every effect the per-eye step gets wrong, without anyone having to describe it.
// Saved through the F7 path (screenshots and trace). Keep Captain Toad and your head still while it runs.
std::atomic<int> g_truth{0};
const bool g_fixedCourse = [] {
    const char* e = std::getenv("CT_VR_FOLLOW");
    return !(e && e[0] == '1');
}();

// The driven frame the render thread found last (camera_lookup), kept apart from the ring: by the time
// its picture is handed to the headset the game thread is a frame or more ahead, and the game works its
// camera out many times a frame, so the ring's entry could be gone. The picture then went out with newer
// eye poses than it was drawn for and the runtime shifted it to match: the whole scene jumped for a frame
// and near things showed double (headset tests 14 and 15).
unsigned g_foundSerial = 0;
ViewSet g_foundViews;
// counts for the log, every 3 seconds (frame loop): how often the game worked its camera out, how many
// different Views that made, pictures handed over with the eyes they were drawn for, and without
// F7: save the next 120 frames the game draws as screenshots, one per frame (two seconds), to see what a
// flicker too fast for single screenshots really is. The reference's own screenshot path does the work
// off the render thread; the frame numbers are in the log.
std::atomic<int> g_burst{0};
std::atomic<unsigned> g_countUpdates{0}, g_countViews{0}, g_countPictures{0}, g_countLost{0}, g_countFlat{0};

// Plan B (session 5): the Views of the two eyes for the newest driven View (g_drivenMutex).
struct EyeViews {
    bool valid = false;
    float head[12]{}, eye[2][12]{};
} g_eyeViews;
float g_lastHeadView[12]{};
bool g_lastHeadSet = false;

bool camera_lookup(const float* view12, CtVrFrame* out) {
    std::lock_guard<std::mutex> lock(g_drivenMutex);
    for (const Driven& d : g_drivenRing)
        if (d.serial && !std::memcmp(d.view, view12, sizeof d.view)) {
            *out = d.frame;
            g_foundSerial = d.serial;
            g_foundViews = d.views;
            return true;
        }
    // nearly the same (plan B writes a View into the game's camera; the game may hand on a copy that
    // went through its own arithmetic): directions to 2e-5, places to 0.02 units. Two eyes are tens of
    // units apart, so no other entry of the frame can be meant.
    const Driven* near_ = nullptr;
    for (const Driven& d : g_drivenRing) {
        if (!d.serial) continue;
        bool close = true;
        for (int i = 0; i < 12 && close; ++i)
            close = std::fabs(d.view[i] - view12[i]) <= (i % 4 == 3 ? 0.02f + 1e-5f * std::fabs(d.view[i]) : 2e-5f);
        if (close && (!near_ || d.serial > near_->serial)) near_ = &d;
    }
    if (!near_) return false;
    static bool told = false;
    if (!told) {
        told = true;
        vr_logf("[ct vr] a View the game uploads is not bit for bit the driven one (it is within 0.02 units): taken as that one");
    }
    *out = near_->frame;
    g_foundSerial = near_->serial;
    g_foundViews = near_->views;
    return true;
}

// x_space = R * x_eye, row-major
void rotation(const XrQuaternionf& q, double* r) {
    const double x = q.x, y = q.y, z = q.z, w = q.w;
    r[0] = 1 - 2 * (y * y + z * z); r[1] = 2 * (x * y - z * w);     r[2] = 2 * (x * z + y * w);
    r[3] = 2 * (x * y + z * w);     r[4] = 1 - 2 * (x * x + z * z); r[5] = 2 * (y * z - x * w);
    r[6] = 2 * (x * z - y * w);     r[7] = 2 * (y * z + x * w);     r[8] = 1 - 2 * (x * x + y * y);
}

// The reference (poseMutex held): where the head is now, turned to where it looks, kept level.
void set_reference(const ViewSet& v) {
    double r[9];
    rotation(v.eye[0].pose.orientation, r);
    const double fx = -r[2], fz = -r[8], h = std::sqrt(fx * fx + fz * fz);  // ahead, on the floor plane
    g.refSin = h > 1e-3 ? -fx / h : 0.0;
    g.refCos = h > 1e-3 ? -fz / h : 1.0;
    const auto& a = v.eye[0].pose.position;
    const auto& b = v.eye[1].pose.position;
    g.refPos[0] = (a.x + b.x) * 0.5;
    g.refPos[1] = (a.y + b.y) * 0.5;
    g.refPos[2] = (a.z + b.z) * 0.5;
}

bool key_down(int key) {
#ifdef _WIN32
    return (GetAsyncKeyState(key) & 0x8000) != 0;
#else
    (void)key;
    return false;
#endif
}
bool recentre_key() {
    static bool was = false;
    const bool down = key_down(0x77 /* VK_F8 */);
    const bool pressed = down && !was;
    was = down;
    return pressed;
}
// s10d: write the scale file (the frame loop and the game thread both call it)
void save_scale() {
    static std::mutex m;
    std::lock_guard<std::mutex> lock(m);
    if (FILE* f = std::fopen(kScaleFile, "w")) {
        std::fprintf(f, "%.1f %.3f %.3f %.3f\n", g_unitsPerMetre.load(), g_reach.load(), g_screenScale.load(), g_heightOffset.load());
        std::fclose(f);
    }
}
// Frame loop: the player's size controls (see Saved above). About 1.8x a second at full push.
void size_controls(double seconds) {
    static bool changing = false;
    const bool reset = key_down(0x24 /* VK_HOME */);
    double push = double(g_stickY.load());
    push = std::fabs(push) < 0.25 ? 0.0 : (push - (push > 0 ? 0.25 : -0.25)) / 0.75;
    if (key_down(0x21 /* VK_PRIOR */)) push = 1.0;
    if (key_down(0x22 /* VK_NEXT */)) push = -1.0;
    if (g_fpOn.load()) push = 0.0;  // s11n: the size is fixed in first person
    if (g_cartOn.load()) push = 0.0;  // s12j: and in the cart camera
    const double step = std::exp(0.6 * push * std::fmin(seconds, 0.05));
    if (reset) {
        g_unitsPerMetre = g_defaultUnits;  // s10d: the same as each course starts at (was 3000)
        g_reach = 1.0;
        g_screenScale = 1.0;
        g_heightOffset = 0.0;
    } else if (push != 0) {
        if (!g_showingCourse) g_screenScale = std::fmin(std::fmax(g_screenScale.load() * step, 0.25), 4.0);
        else if (g_stickPressed) g_reach = std::fmin(std::fmax(g_reach.load() * step, 0.15), 5.0);  // up: away
        else g_unitsPerMetre = std::fmin(std::fmax(g_unitsPerMetre.load() / step, 100.0), 100000.0);  // up: larger
    }
    if (reset || push != 0) changing = true;
    else if (changing) {
        changing = false;
        vr_logf("[ct vr] course size %.0f game units to a metre, distance x%.2f, menu screen x%.2f", g_unitsPerMetre.load(),
            g_reach.load(), g_screenScale.load());
        save_scale();
    }
}

// s11n, frame loop: the eyes' height above the floor, from a floor-anchored reference space (LOCAL_FLOOR, else
// STAGE; tried once). `li` is the locate info of this frame's views (copied, its space replaced).
void fp_measure_floor(XrViewLocateInfo li) {
    static bool tried = false;
    if (!tried) {
        tried = true;
        const XrReferenceSpaceType kinds[2] = {XR_REFERENCE_SPACE_TYPE_LOCAL_FLOOR, XR_REFERENCE_SPACE_TYPE_STAGE};
        const char* names[2] = {"LOCAL_FLOOR", "STAGE"};
        for (int i = 0; i < 2 && g_floorSpace == XR_NULL_HANDLE; ++i) {
            XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
            rs.referenceSpaceType = kinds[i];
            rs.poseInReferenceSpace.orientation.w = 1;
            const XrResult r = xrCreateReferenceSpace(g.session, &rs, &g_floorSpace);
            if (XR_SUCCEEDED(r)) {
                vr_logf("[ct fp] floor reference space: %s", names[i]);
            } else {
                g_floorSpace = XR_NULL_HANDLE;
                vr_logf("[ct fp] no %s reference space (XrResult %d)", names[i], int(r));
            }
        }
        if (g_floorSpace == XR_NULL_HANDLE)
            vr_logf("[ct fp] no floor space: the player's eye height will be CT_VR_FP_PLAYER_EYE = %.2f m", g_fpPlayerEye);
    }
    if (g_floorSpace == XR_NULL_HANDLE) {
        g_headFloorY = -1.0;
        return;
    }
    li.space = g_floorSpace;
    XrViewState vs{XR_TYPE_VIEW_STATE};
    XrView v2[2]{{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
    uint32_t n = 0;
    const XrViewStateFlags tracked = XR_VIEW_STATE_POSITION_VALID_BIT | XR_VIEW_STATE_ORIENTATION_VALID_BIT;
    if (XR_SUCCEEDED(xrLocateViews(g.session, &li, &vs, 2, &n, v2)) && n == 2 && (vs.viewStateFlags & tracked) == tracked)
        g_headFloorY = 0.5 * (double(v2[0].pose.position.y) + double(v2[1].pose.position.y));
    else
        g_headFloorY = -1.0;
}

const char* result_text(XrResult r) {
    static thread_local char text[XR_MAX_RESULT_STRING_SIZE];
    if (g.instance && XR_SUCCEEDED(xrResultToString(g.instance, r, text))) return text;
    std::snprintf(text, sizeof text, "XrResult %d", int(r));
    return text;
}
// s11b: every result that is not exactly XR_SUCCESS (success codes too: XR_TIMEOUT_EXPIRED, XR_FRAME_DISCARDED,
// XR_SESSION_NOT_FOCUSED ...) is logged with the call name: the first 20 per call in full, after that counted
// and shown in the 3 s "[ct vr timing]" line.
std::mutex g_resMutex;
std::map<std::string, unsigned> g_resLogged;   // per call name
std::map<std::string, unsigned> g_resPending;  // "call CODE" -> count since the last timing line
void note_result(XrResult r, const char* call) {
    if (r == XR_SUCCESS) return;
    const char* text = result_text(r);
    std::lock_guard<std::mutex> lock(g_resMutex);
    unsigned& n = g_resLogged[call];
    if (n < 20) {
        ++n;
        vr_logf("[ct vr xrresult] %s returned %s (%d), #%u%s", call, text, int(r), n, n == 20 ? " (the last one in full; counts follow in the [ct vr timing] line)" : "");
    } else {
        ++g_resPending[std::string(call) + " " + text];
    }
}
std::string take_results() {
    std::lock_guard<std::mutex> lock(g_resMutex);
    std::string s;
    for (const auto& kv : g_resPending) s += (s.empty() ? "" : "; ") + kv.first + " x" + std::to_string(kv.second);
    g_resPending.clear();
    return s.empty() ? std::string("none") : s;
}
// call: the OpenXR function's name for the log (default: the description)
bool ok(XrResult r, const char* what, const char* call = nullptr) {
    if (r != XR_SUCCESS) note_result(r, call ? call : what);
    if (XR_SUCCEEDED(r)) return true;
    vr_logf("[ct vr] %s failed: %s", what, result_text(r));
    return false;
}
template <class F> bool proc(const char* name, F& out) {
    return ok(xrGetInstanceProcAddr(g.instance, name, reinterpret_cast<PFN_xrVoidFunction*>(&out)), name) && out;
}

// The OpenXR instance and the headset (once, at the renderer's first Vulkan call). False: run flat.
bool start_instance() {
    if (g_tried) return g.instance != XR_NULL_HANDLE;
    g_tried = true;
    uint32_t count = 0;
    if (!ok(xrEnumerateInstanceExtensionProperties(nullptr, 0, &count, nullptr),
            "listing the VR runtime's extensions (is a VR runtime installed and active?)"))
        return false;
    std::vector<XrExtensionProperties> extensions(count, {XR_TYPE_EXTENSION_PROPERTIES});
    xrEnumerateInstanceExtensionProperties(nullptr, count, &count, extensions.data());
    bool vulkan2 = false;
    for (const auto& e : extensions) vulkan2 |= !std::strcmp(e.extensionName, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
    if (!vulkan2) {
        vr_logf("[ct vr] the active VR runtime has no %s; running flat", XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
        return false;
    }
    const char* enabled[] = {XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME};
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    std::strncpy(ci.applicationInfo.applicationName, "Captain Toad Treasure Tracker VR", XR_MAX_APPLICATION_NAME_SIZE - 1);
    ci.applicationInfo.applicationVersion = 1;
    std::strncpy(ci.applicationInfo.engineName, "CaptainToadRecompVR", XR_MAX_ENGINE_NAME_SIZE - 1);
    ci.applicationInfo.engineVersion = 1;
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;  // every current PC runtime accepts 1.0
    ci.enabledExtensionCount = 1;
    ci.enabledExtensionNames = enabled;
    if (!ok(xrCreateInstance(&ci, &g.instance), "creating the OpenXR instance")) return false;
    XrInstanceProperties ip{XR_TYPE_INSTANCE_PROPERTIES};
    if (XR_SUCCEEDED(xrGetInstanceProperties(g.instance, &ip))) {
        {   // s11e: case-insensitive "SteamVR" in the runtime name
            std::string rn = ip.runtimeName;
            for (auto& c : rn) c = char(std::tolower((unsigned char)c));
            xrt::steamvr = rn.find("steamvr") != std::string::npos;
        }
        vr_logf("[ct vr] runtime: %s %u.%u.%u", ip.runtimeName, XR_VERSION_MAJOR(ip.runtimeVersion),
            XR_VERSION_MINOR(ip.runtimeVersion), XR_VERSION_PATCH(ip.runtimeVersion));
    }
    XrSystemGetInfo si{XR_TYPE_SYSTEM_GET_INFO};
    si.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    if (!ok(xrGetSystem(g.instance, &si, &g.system), "finding the headset (is it connected and awake?)")) {
        xrDestroyInstance(g.instance);
        g.instance = XR_NULL_HANDLE;
        return false;
    }
    XrSystemProperties sp{XR_TYPE_SYSTEM_PROPERTIES};
    if (XR_SUCCEEDED(xrGetSystemProperties(g.instance, g.system, &sp)))
        vr_logf("[ct vr] headset: %s (vendor %u), largest image %ux%u, position tracking %s", sp.systemName, sp.vendorId,
            sp.graphicsProperties.maxSwapchainImageWidth, sp.graphicsProperties.maxSwapchainImageHeight,
            sp.trackingProperties.positionTracking ? "yes" : "no");
    uint32_t views = 0;
    xrEnumerateViewConfigurationViews(g.instance, g.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &views, nullptr);
    std::vector<XrViewConfigurationView> vc(views, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
    if (views && XR_SUCCEEDED(xrEnumerateViewConfigurationViews(g.instance, g.system,
            XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, views, &views, vc.data())))
        for (uint32_t i = 0; i < views; ++i)
            vr_logf("[ct vr] eye %u: recommended image %ux%u (largest %ux%u), %u samples", i, vc[i].recommendedImageRectWidth,
                vc[i].recommendedImageRectHeight, vc[i].maxImageRectWidth, vc[i].maxImageRectHeight,
                vc[i].recommendedSwapchainSampleCount);
    if (!proc("xrGetVulkanGraphicsRequirements2KHR", g.requirements) ||
        !proc("xrCreateVulkanInstanceKHR", g.createInstance) ||
        !proc("xrGetVulkanGraphicsDevice2KHR", g.graphicsDevice) ||
        !proc("xrCreateVulkanDeviceKHR", g.createDevice)) {
        xrDestroyInstance(g.instance);
        g.instance = XR_NULL_HANDLE;
        return false;
    }
    // must precede the Vulkan calls and the session
    XrGraphicsRequirementsVulkan2KHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
    if (ok(g.requirements(g.instance, g.system, &req), "reading the runtime's Vulkan requirements"))
        vr_logf("[ct vr] the runtime accepts Vulkan %u.%u to %u.%u", XR_VERSION_MAJOR(req.minApiVersionSupported),
            XR_VERSION_MINOR(req.minApiVersionSupported), XR_VERSION_MAJOR(req.maxApiVersionSupported),
            XR_VERSION_MINOR(req.maxApiVersionSupported));
    return true;
}

double degrees(float radians) { return double(radians) * 57.29577951308232; }

// The headset's frame loop (P4.5a: empty frames) and the session's life, on its own thread.
void frame_loop() {
    ct_vr_wd_thread("frame-loop");
    bool running = false, loggedViews = false, loggedRate = false;
    int shownAs = -1, layerLogs = 0;  // 1: around the player, 0: on the screen
    int failures = 0;  // in a row: the loop gives up after 20
    while (!g.stop) {
        XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
        while (xrPollEvent(g.instance, &event) == XR_SUCCESS) {
            if (event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                const auto& changed = *reinterpret_cast<XrEventDataSessionStateChanged*>(&event);
                vr_logf("[ct vr] session state %d", int(changed.state));
                if (changed.state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    XrResult rbs;
                    {
                        std::optional<CtXrSite> both;  // s11g: switch 1 only
                        if (xrq::on) both.emplace(CtXrSite::Both, "queue lock wait: xrBeginSession", "queue lock held: xrBeginSession",
                                                  "xr mutex wait: xrBeginSession", "xr mutex held: xrBeginSession");
                        CtWdScope wd("xrBeginSession"); rbs = xrBeginSession(g.session, &bi);
                    }
                    running = ok(rbs, "starting the VR session", "xrBeginSession");
                    g.running = running;
                    if (running) {
                        stereo::set_mode(stereo::FullSBS);  // both eyes' pictures (ct_stereo.cpp)
                        if (stereo::requestedDepth.load() < 0.05f) stereo::set_depth(1.0f);  // 0 would leave both eyes alike
                        vr_logf("[ct vr] VR session running; 3D output set to Full SBS for the headset");
                    }
                } else if (changed.state == XR_SESSION_STATE_STOPPING) {
                    running = false;
                    g.running = false;
                    {
                        std::optional<CtXrSite> both;  // s11g: switch 1 only
                        if (xrq::on) both.emplace(CtXrSite::Both, "queue lock wait: xrEndSession", "queue lock held: xrEndSession",
                                                  "xr mutex wait: xrEndSession", "xr mutex held: xrEndSession");
                        CtWdScope wd("xrEndSession"); ok(xrEndSession(g.session), "ending the VR session", "xrEndSession");
                    }
                } else if (changed.state == XR_SESSION_STATE_EXITING || changed.state == XR_SESSION_STATE_LOSS_PENDING) {
                    vr_logf("[ct vr] the runtime closed the session; the game continues flat");
                    return;
                }
            } else if (event.type == XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING) {
                // the headset's own recentre moved the seated space: start again from the head
                std::lock_guard<std::mutex> lock(g.poseMutex);
                g.recentre = true;
            } else if (event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
                vr_logf("[ct vr] the VR runtime is going away; the game continues flat");
                return;
            }
            event = {XR_TYPE_EVENT_DATA_BUFFER};
        }
        if (!running) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        XrFrameState fs{XR_TYPE_FRAME_STATE};
        const auto t8wait = xrt::clk::now();
        XrResult r8;
        { CtWdScope wd("xrWaitFrame"); r8 = xrWaitFrame(g.session, nullptr, &fs); }
        const bool waited8 = XR_SUCCEEDED(r8);
        if (waited8) note_result(r8, "xrWaitFrame");
        {
            static xrt::clk::time_point last8{};
            const auto now8 = xrt::clk::now();
            std::lock_guard<std::mutex> l8(xrt::m);
            xrt::waitFrame.add(xrt::ms(now8 - t8wait), 12.0);
            if (last8 != xrt::clk::time_point{}) xrt::loop.add(xrt::ms(now8 - last8), 12.0);
            last8 = now8;
            if (waited8 && !fs.shouldRender) ++xrt::noRender;
            static auto report8 = now8;
            static int lines8 = 0;
            if (now8 - report8 > std::chrono::seconds(3) && lines8 < 400) {
                report8 = now8;
                ++lines8;
                const std::string results8 = take_results();
                vr_logf("[ct vr timing] 3 s: %u headset frames (%u not to be drawn); loop interval avg %.2f max %.2f ms, %u over 12 ms; "
                    "xrWaitFrame avg %.2f max %.2f; queue lock wait at begin avg %.2f max %.2f (%u over 4 ms), at end avg %.2f max %.2f "
                    "(%u over 4 ms); xrEndFrame avg %.2f max %.2f; pictures handed to the headset %u; render thread: queue lock wait in "
                    "record avg %.2f max %.2f, eye image wait avg %.2f max %.2f, queue lock wait in hand-back avg %.2f max %.2f; "
                    "xr results other than SUCCESS beyond the first 20 per call: %s; queue lock by site (ms): %s",
                    xrt::loop.n + 1, xrt::noRender, xrt::loop.avg(), xrt::loop.max, xrt::loop.over, xrt::waitFrame.avg(),
                    xrt::waitFrame.max, xrt::beginLock.avg(), xrt::beginLock.max, xrt::beginLock.over, xrt::endLock.avg(),
                    xrt::endLock.max, xrt::endLock.over, xrt::endFrame.avg(), xrt::endFrame.max, xrt::fresh, xrt::recordLock.avg(),
                    xrt::recordLock.max, xrt::imageWait.avg(), xrt::imageWait.max, xrt::submittedLock.avg(), xrt::submittedLock.max, results8.c_str(), take_lock_sites(xrt::fresh).c_str());
                // s11e: start classification from the second window after the first layered frame; later changes only
                if (xrt::layeredSeen) {
                    ++xrt::windowsAfterLayer;
                    if (xrt::windowsAfterLayer >= 2) {
                        const double ea = xrt::endFrame.avg();
                        const int cls = ea >= 7.0 ? 2 : (ea >= 2.0 ? 1 : 0);
                        static const char* const names[3] = {"NORMAL", "INTERMEDIATE", "DEGRADED"};
                        if (xrt::lastClass < 0)
                            vr_logf("[ct vr] start: %s (xrWaitFrame avg %.2f, xrEndFrame avg %.2f, pictures %u per 3 s)",
                                names[cls], xrt::waitFrame.avg(), ea, xrt::fresh);
                        else if (cls != xrt::lastClass)
                            vr_logf("[ct vr] state now %s (xrWaitFrame avg %.2f, xrEndFrame avg %.2f, pictures %u per 3 s)",
                                names[cls], xrt::waitFrame.avg(), ea, xrt::fresh);
                        xrt::lastClass = cls;
                    }
                }
                xrt::loop = xrt::waitFrame = xrt::beginLock = xrt::endLock = xrt::endFrame = xrt::Stat{};
                xrt::recordLock = xrt::imageWait = xrt::submittedLock = xrt::Stat{};
                xrt::noRender = xrt::fresh = 0;
            }
        }
        if (!waited8) {
            ok(r8, "waiting for the headset's frame", "xrWaitFrame");
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        if (!loggedRate && fs.predictedDisplayPeriod > 0) {
            loggedRate = true;
            vr_logf("[ct vr] headset refresh %.1f Hz", 1e9 / double(fs.predictedDisplayPeriod));
        }
        {
            const auto t8 = xrt::clk::now();
            CtXrSite queue(CtXrSite::XrOnly, "queue lock wait: frame loop, before xrBeginFrame", "queue lock held: frame loop, xrBeginFrame",
                           "xr mutex wait: frame loop, before xrBeginFrame", "xr mutex held: frame loop, xrBeginFrame");
            { std::lock_guard<std::mutex> l8(xrt::m); xrt::beginLock.add(xrt::ms(xrt::clk::now() - t8), 4.0); }
            XrResult rbf;
            { CtWdScope wd("xrBeginFrame"); rbf = xrBeginFrame(g.session, nullptr); }
            if (!ok(rbf, "beginning a headset frame", "xrBeginFrame") && ++failures > 20) {
                vr_logf("[ct vr] the VR runtime keeps failing; VR stopped, the game continues flat");
                return;
            }
        }
        {
            // both eyes for this headset frame: the game's next frame takes the newest (ct_xr_frame_begin)
            XrViewLocateInfo li{XR_TYPE_VIEW_LOCATE_INFO};
            li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
            li.displayTime = fs.predictedDisplayTime;
            li.space = g.local;
            XrViewState vs{XR_TYPE_VIEW_STATE};
            XrView v[2]{{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
            uint32_t n = 0;
            const bool key = recentre_key();
            {
                static bool was = false;
                const bool down = key_down(0x76 /* VK_F7 */);
                if (down && !was && g_burst.load() <= 0) {
                    g_burst = 120;
                    vr_logf("[ct vr] F7: saving the next 120 frames as screenshots, with a trace of their matrices");
                }
                was = down;
            }
            {
                static bool was = false;
                const bool down = key_down(0x75 /* VK_F6 */);
                if (down && !was && g_burst.load() <= 0 && g_truth.load() <= 0) {
                    g_truth = 120;
                    g_burst = 120;
                    vr_logf("[ct vr] F6: comparison capture, 120 frames with the head pose frozen: 4 frames as usual, 4 from the left eye, 4 from the right eye, in turn");
                }
                was = down;
            }
            size_controls(fs.predictedDisplayPeriod > 0 ? double(fs.predictedDisplayPeriod) * 1e-9 : 1.0 / 90.0);
            const XrViewStateFlags tracked = XR_VIEW_STATE_POSITION_VALID_BIT | XR_VIEW_STATE_ORIENTATION_VALID_BIT;
            XrResult rlv;
            { CtWdScope wd("xrLocateViews"); rlv = xrLocateViews(g.session, &li, &vs, 2, &n, v); }
            note_result(rlv, "xrLocateViews");
            if (XR_SUCCEEDED(rlv) && n == 2 &&
                (vs.viewStateFlags & tracked) == tracked) {
                if (!loggedViews) {
                    loggedViews = true;
                    const auto& a = v[0].pose.position;
                    const auto& b = v[1].pose.position;
                    const double ipd = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
                    for (int i = 0; i < 2; ++i)
                        vr_logf("[ct vr] eye %d field of view: left %.1f, right %.1f, up %.1f, down %.1f degrees", i,
                            degrees(v[i].fov.angleLeft), degrees(v[i].fov.angleRight), degrees(v[i].fov.angleUp),
                            degrees(v[i].fov.angleDown));
                    vr_logf("[ct vr] eye distance %.1f mm; head %.2f m above the start point", ipd * 1000.0, (a.y + b.y) * 0.5);
                    vr_logf("[ct vr] head tracking %s; %.0f game units to a metre (right stick up/down; with L3 held: nearer/farther; Home resets); "
                        "course model %.2f m ahead, %.2f m below the eyes, %s; HUD panel %s (%.1f m away, %.1f m wide); "
                        "%s; F8 recentres",
                        g_headTracking ? "on" : "off (CT_VR_HEAD=0)", g_unitsPerMetre.load(), g_layout.table[0],
                        g_layout.table[1], g_level ? "level" : "along the game camera's axis",
                        g_layout.hudOn ? "on" : "off", g_layout.hud[0], g_layout.hud[1],
                        g_sharedFov ? "both eyes draw one shared frustum" : "each eye draws its own frustum");
                }
                if (g_fpAllowed && g_showingCourse.load()) fp_measure_floor(li);  // s11n
                std::lock_guard<std::mutex> lock(g.poseMutex);
                g.latest.valid = true;
                for (int i = 0; i < 2; ++i) {
                    g.latest.eye[i].pose = v[i].pose;
                    g.latest.eye[i].fov = v[i].fov;
                }
                if (g.recentre || key) {
                    g.recentre = false;
                    g_anchorReset.store(true, std::memory_order_relaxed);  // and the course back onto the camera's target
                    set_reference(g.latest);
                    fp_leave("the view was recentred");  // s11n: the player's floor point is in the old reference
                    vr_logf("[ct vr] recentred: head at (%.2f, %.2f, %.2f) m, turned %.0f degrees", g.refPos[0], g.refPos[1],
                        g.refPos[2], degrees(float(std::atan2(g.refSin, g.refCos))));
                }
            }
        }
        XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
        ei.displayTime = fs.predictedDisplayTime;
        ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        // the stereo screen: one quad per eye at the same place, each seen by its own eye
        XrCompositionLayerQuad quad[2]{{XR_TYPE_COMPOSITION_LAYER_QUAD}, {XR_TYPE_COMPOSITION_LAYER_QUAD}};
        // head-tracked frames: one projection layer, each eye's picture with the pose and frustum it was drawn for
        XrCompositionLayerProjection projection{XR_TYPE_COMPOSITION_LAYER_PROJECTION};
        XrCompositionLayerProjectionView eyes[2]{{XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW},
                                                 {XR_TYPE_COMPOSITION_LAYER_PROJECTION_VIEW}};
        const XrCompositionLayerBaseHeader* layers[2]{};
        // from here to xrEndFrame under the queue lock: the picture and its eyes change together (ct_xr_submitted)
        const auto t8end = xrt::clk::now();
        CtXrSite queue(CtXrSite::XrOnly, "queue lock wait: frame loop, before xrEndFrame", "queue lock held: frame loop, building and sending the frame",
                       "xr mutex wait: frame loop, before xrEndFrame", "xr mutex held: frame loop, building and sending the frame");
        { std::lock_guard<std::mutex> l8(xrt::m); xrt::endLock.add(xrt::ms(xrt::clk::now() - t8end), 4.0); }
        // s11c CT_VR_FLAT_AS_PROJECTION=1 (default off): the flat / stereo-screen picture goes out as ONE projection layer
        // (the two eye images as they are, with the latest located eye poses and FOVs), never as quad layers.
        static const bool flatProj = [] { const char* e = std::getenv("CT_VR_FLAT_AS_PROJECTION"); return e && e[0] == '1'; }();
        if (flatProj) {
            static bool told = false;
            if (!told) {
                told = true;
                vr_logf("[ct vr] CT_VR_FLAT_AS_PROJECTION=1: the flat picture is sent as a projection layer, no quad layers (diagnostic; it will look wrong)");
            }
        }
        // s11d/s11e CT_VR_FIRST_LAYER_DELAY_MS: no layers while less than N ms have passed since the eye swapchains were made.
        // Default 1000 on SteamVR, 0 elsewhere; an explicit value (including 0) always wins. Workaround for a SteamVR
        // first-use stall (session 11): turns most launch hangs into normal or slow starts; not a fix.
        static const long long delayMs = [] {
            const char* e = std::getenv("CT_VR_FIRST_LAYER_DELAY_MS");
            const bool fromEnv = e && *e;
            const long long v = fromEnv ? std::atoll(e) : (xrt::steamvr ? 1000LL : 0LL);
            if (v > 0) vr_logf("[ct vr] CT_VR_FIRST_LAYER_DELAY_MS=%lld (%s): no layers for %lld ms after the eye swapchains are made",
                v, fromEnv ? "from the environment" : "SteamVR default", v);
            return v > 0 ? v : 0LL;
        }();
        bool holdLayers = false;
        if (delayMs > 0) {
            const long long madeNs = g.swapMadeNs.load();
            if (madeNs) {
                const long long sinceNs = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now().time_since_epoch()).count() - madeNs;
                if (sinceNs < delayMs * 1000000LL) {
                    holdLayers = true;
                    g.delayFrames.fetch_add(1);
                } else if (!g.delayEnded.exchange(true)) {
                    vr_logf("[ct vr] first-layer delay over after %lld ms (%u frames with 0 layers)", delayMs, g.delayFrames.load());
                }
            }
        }
        const bool showPicture = g.hasPicture && !holdLayers;
        const bool flatAsProj = flatProj && fs.shouldRender && showPicture && !g.shownTracked;
        ViewSet flatViews;  // the latest located eyes, for flatAsProj
        if (flatAsProj) {
            { std::lock_guard<std::mutex> lock(g.poseMutex); flatViews = g.latest; }
            if (!flatViews.valid) {  // no located views yet: straight ahead, about 80 degrees across
                for (int eye = 0; eye < 2; ++eye) {
                    flatViews.eye[eye].pose.orientation = {0, 0, 0, 1};
                    flatViews.eye[eye].pose.position = {0, 0, 0};
                    flatViews.eye[eye].fov = {-0.7f, 0.7f, 0.7f, -0.7f};
                }
            }
        }
        if (fs.shouldRender && showPicture && (g.shownTracked || flatAsProj)) {
            const ViewSet& shownViews = flatAsProj ? flatViews : g.shown;
            for (int eye = 0; eye < 2; ++eye) {
                eyes[eye].pose = shownViews.eye[eye].pose;
                eyes[eye].fov = shownViews.eye[eye].fov;
                eyes[eye].subImage.swapchain = g.swapchain[eye];
                eyes[eye].subImage.imageRect = {{0, 0}, {int32_t(g.width), int32_t(g.height)}};
            }
            projection.space = g.local;
            projection.viewCount = 2;
            projection.views = eyes;
            layers[0] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&projection);
            ei.layerCount = 1;
            ei.layers = layers;
        } else if (fs.shouldRender && showPicture) {
            for (int eye = 0; eye < 2; ++eye) {
                auto& q = quad[eye];
                q.space = g.local;
                q.eyeVisibility = eye ? XR_EYE_VISIBILITY_RIGHT : XR_EYE_VISIBILITY_LEFT;
                q.subImage.swapchain = g.swapchain[eye];
                q.subImage.imageRect = {{0, 0}, {int32_t(g.width), int32_t(g.height)}};
                // session 8j: turned and placed like the course: straight ahead is the direction faced at the last recentre
                {
                    const double yaw = std::atan2(g.refSin, g.refCos);
                    q.pose.orientation.x = 0;
                    q.pose.orientation.y = float(std::sin(0.5 * yaw));
                    q.pose.orientation.z = 0;
                    q.pose.orientation.w = float(std::cos(0.5 * yaw));
                }
                // CT_VR_SCREEN_DISTANCE (metres, default 3); the width keeps the same angle of view
                static const float distance = [] {
                    const char* e = std::getenv("CT_VR_SCREEN_DISTANCE");
                    const float d = e && *e ? float(std::atof(e)) : 3.0f;
                    return d >= 0.5f && d <= 50.0f ? d : 3.0f;
                }();
                const float width = distance * (4.0f / 3.0f) * float(g_screenScale.load());
                q.pose.position = {float(g.refPos[0] - g.refSin * distance), float(g.refPos[1]),
                                   float(g.refPos[2] - g.refCos * distance)};  // session 8j
                q.size = {width, width * 9.0f / 16.0f};  // the game's picture, whatever shape the eye images have
                layers[eye] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&q);
            }
            ei.layerCount = 2;
            ei.layers = layers;
        }
        g_showingCourse = g.hasPicture && g.shownTracked;
        {
            static auto last = std::chrono::steady_clock::now();
            static int lines = 0;
            const auto now = std::chrono::steady_clock::now();
            if (now - last > std::chrono::seconds(3) && lines < 30 && g_countUpdates.load()) {
                last = now;
                ++lines;
                vr_logf("[ct vr] 3 s: camera worked out %u times, %u different Views; pictures with their own eyes %u, with newer eyes %u, "
                    "not from a driven camera %u", g_countUpdates.exchange(0), g_countViews.exchange(0), g_countPictures.exchange(0),
                    g_countLost.exchange(0), g_countFlat.exchange(0));
            }
        }
        if (showPicture && int(g.shownTracked) != shownAs && layerLogs < 12) {
            shownAs = int(g.shownTracked);
            ++layerLogs;
            vr_logf("[ct vr] showing the game %s", shownAs ? "around you, head-tracked" : "on the stereo screen (no course camera)");
        }
        // s11b CT_VR_ENDFRAME_NOLOCK=1: DIAGNOSTIC ONLY, NOT TO SHIP. The renderer's queue lock is let go just before
        // xrEndFrame and taken again after it. OpenXR requires external synchronisation of the queue the session
        // uses, so this breaks the spec (the runtime may touch the queue inside xrEndFrame while the renderer submits).
        // It only tells whether a freeze is the frame loop waiting inside xrEndFrame while holding the lock.
        static const bool endNoLock = [] { const char* e = std::getenv("CT_VR_ENDFRAME_NOLOCK"); return e && e[0] == '1'; }();
        if (endNoLock) {
            static bool told = false;
            if (!told) {
                told = true;
                vr_logf("[ct vr] CT_VR_ENDFRAME_NOLOCK=1: xrEndFrame runs WITHOUT the queue lock (diagnostic only, breaks the OpenXR threading rule)");
            }
            queue.unlock();
        }
        // s11c: the first xrEndFrame that carries layers: what goes in, and how long the call takes
        static bool firstLayered = true;
        const bool logFirst = firstLayered && ei.layerCount > 0;
        if (logFirst) {
            firstLayered = false;
            { std::lock_guard<std::mutex> lk(xrt::m); xrt::layeredSeen = true; }
            unsigned quads = 0, projs = 0;
            for (uint32_t i = 0; i < ei.layerCount; ++i) {
                if (ei.layers[i]->type == XR_TYPE_COMPOSITION_LAYER_QUAD) ++quads;
                else if (ei.layers[i]->type == XR_TYPE_COMPOSITION_LAYER_PROJECTION) ++projs;
            }
            vr_logf("[ct vr] first layered frame: %u quad layers, %u projection layers, swapchain image indices left %u right %u "
                "(last acquired and released), picture %s, eye images %ux%u", quads, projs, g.keptIndex[0], g.keptIndex[1],
                g.shownTracked ? "head-tracked" : "flat", g.width, g.height);
        }
        const auto t8ef = xrt::clk::now();
        XrResult ref8;
        { CtWdScope wd("xrEndFrame"); ref8 = xrEndFrame(g.session, &ei); }
        if (logFirst) vr_logf("[ct vr] first layered xrEndFrame returned after %.0f ms (%s)", xrt::ms(xrt::clk::now() - t8ef), result_text(ref8));
        if (endNoLock) queue.lock();
        const bool ended8 = ok(ref8, "submitting a headset frame", "xrEndFrame");
        { std::lock_guard<std::mutex> l8(xrt::m); xrt::endFrame.add(xrt::ms(xrt::clk::now() - t8ef), 4.0); }
        if (ended8) failures = 0;
        else if (++failures > 20) {
            vr_logf("[ct vr] the VR runtime keeps failing; VR stopped, the game continues flat");
            return;
        }
    }
}
}  // namespace

// backend.cpp, in place of vkCreateInstance. False: not handled here (VR off or unavailable); the
// renderer creates the instance itself and the game runs flat.
bool ct_xr_create_vk_instance(const VkInstanceCreateInfo* createInfo, PFN_vkGetInstanceProcAddr getProc,
                              VkInstance* out, VkResult* result) {
    if (!wanted() || !getProc || !start_instance()) return false;
    XrVulkanInstanceCreateInfoKHR ci{XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR};
    ci.systemId = g.system;
    ci.pfnGetInstanceProcAddr = getProc;
    ci.vulkanCreateInfo = createInfo;
    VkResult vk = VK_SUCCESS;
    if (!ok(g.createInstance(g.instance, &ci, out, &vk), "creating the Vulkan instance through the VR runtime"))
        return false;
    *result = vk;
    if (vk == VK_SUCCESS) g.vkInstance = *out;
    else vr_logf("[ct vr] Vulkan refused the instance the VR runtime asked for (VkResult %d)", int(vk));
    return true;
}

// backend.cpp, after its own choice: the GPU the headset is attached to (null: no preference).
VkPhysicalDevice ct_xr_vk_physical_device(VkInstance instance) {
    if (!g.instance || instance != g.vkInstance) return VK_NULL_HANDLE;
    XrVulkanGraphicsDeviceGetInfoKHR gi{XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR};
    gi.systemId = g.system;
    gi.vulkanInstance = instance;
    VkPhysicalDevice device = VK_NULL_HANDLE;
    if (!ok(g.graphicsDevice(g.instance, &gi, &device), "asking the VR runtime for its GPU")) return VK_NULL_HANDLE;
    g.vkPhysical = device;
    return device;
}

// backend.cpp, in place of vkCreateDevice. False: not handled here.
bool ct_xr_create_vk_device(VkPhysicalDevice physical, const VkDeviceCreateInfo* createInfo,
                            PFN_vkGetInstanceProcAddr getProc, VkDevice* out, VkResult* result) {
    if (!g.instance || !g.vkPhysical) return false;
    if (physical != g.vkPhysical) {
        vr_logf("[ct vr] the game chose another GPU than the headset's (setting or WWHD_VK_DEVICE); running flat");
        return false;
    }
    XrVulkanDeviceCreateInfoKHR ci{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
    ci.systemId = g.system;
    ci.pfnGetInstanceProcAddr = getProc;
    ci.vulkanPhysicalDevice = physical;
    ci.vulkanCreateInfo = createInfo;
    VkResult vk = VK_SUCCESS;
    // s11h CT_VR_XR_QUEUE (default 1; only "0" switches it off): the graphics family's queue request grows by one; that queue is for OpenXR.
    // Verified session 11 (runs s11g: no device loss; the game no longer waits on SteamVR's xrEndFrame).
    // "0" = the old single-queue path exactly. Fallbacks (no spare queue, device refused) still end in 0.
    static const bool wantQ = [] {
        const char* e = std::getenv("CT_VR_XR_QUEUE");
        const bool on = !(e && std::strcmp(e, "0") == 0);
        if (on) vr_logf("[ct vr] CT_VR_XR_QUEUE=1 (%s): OpenXR gets its own queue if the device has a spare one", e ? "from the environment" : "default");
        else vr_logf("[ct vr] CT_VR_XR_QUEUE=0: old single-queue path (from the environment)");
        return on;
    }();
    std::vector<VkDeviceQueueCreateInfo> qci;
    std::vector<float> prio;
    VkDeviceCreateInfo copy{};
    if (wantQ) {
        uint32_t nf = 0;
        gfxvk::vkGetPhysicalDeviceQueueFamilyProperties(physical, &nf, nullptr);
        std::vector<VkQueueFamilyProperties> fp(nf);
        gfxvk::vkGetPhysicalDeviceQueueFamilyProperties(physical, &nf, fp.data());
        const uint32_t fam = gfxvk::R.queueFamily;
        qci.assign(createInfo->pQueueCreateInfos, createInfo->pQueueCreateInfos + createInfo->queueCreateInfoCount);
        int gi = -1;
        for (size_t i = 0; i < qci.size(); ++i)
            if (qci[i].queueFamilyIndex == fam) gi = int(i);
        if (gi < 0 || fam >= nf) {
            vr_logf("[ct vr] CT_VR_XR_QUEUE=1: the graphics family %u is not in the device's queue request; falling back to 0 (shared queue)", fam);
        } else if (qci[gi].flags != 0) {
            vr_logf("[ct vr] CT_VR_XR_QUEUE=1: the graphics family's queue request has flags 0x%x; falling back to 0 (shared queue)", unsigned(qci[gi].flags));
        } else if (qci[gi].queueCount + 1 > fp[fam].queueCount) {
            vr_logf("[ct vr] CT_VR_XR_QUEUE=1: no spare queue (family %u has %u queues, the game already asks for %u); falling back to 0 (shared queue)",
                fam, fp[fam].queueCount, qci[gi].queueCount);
        } else {
            const uint32_t c = qci[gi].queueCount;
            prio.assign(qci[gi].pQueuePriorities, qci[gi].pQueuePriorities + c);
            prio.push_back(1.0f);
            qci[gi].queueCount = c + 1;
            qci[gi].pQueuePriorities = prio.data();
            copy = *createInfo;
            copy.queueCreateInfoCount = uint32_t(qci.size());
            copy.pQueueCreateInfos = qci.data();
            ci.vulkanCreateInfo = &copy;
            xrq::family = fam;
            xrq::index = c;  // the next free index in that family (the game's own queues are 0..c-1)
            xrq::familyCount = fp[fam].queueCount;
            xrq::deviceExtra = true;
        }
    }
    XrResult rdev = g.createDevice(g.instance, &ci, out, &vk);
    if (xrq::deviceExtra && (XR_FAILED(rdev) || vk != VK_SUCCESS)) {
        vr_logf("[ct vr] CT_VR_XR_QUEUE=1: the device with one more queue was refused (XrResult %d, VkResult %d); retrying without it (shared queue)",
            int(rdev), int(vk));
        xrq::deviceExtra = false;
        ci.vulkanCreateInfo = createInfo;
        vk = VK_SUCCESS;
        rdev = g.createDevice(g.instance, &ci, out, &vk);
    }
    if (!ok(rdev, "creating the Vulkan device through the VR runtime"))
        return false;
    *result = vk;
    g.vkDevice = vk == VK_SUCCESS;
    return true;
}

// backend.cpp, once the device and its queue exist: open the session and start the frame loop.
void ct_xr_vk_ready(VkInstance instance, VkPhysicalDevice physical, VkDevice device, uint32_t queueFamily,
                    uint32_t queueIndex) {
    if (!g.instance || !g.vkDevice || g.session) return;
    XrGraphicsBindingVulkan2KHR binding{XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR};
    binding.instance = instance;
    binding.physicalDevice = physical;
    binding.device = device;
    binding.queueFamilyIndex = queueFamily;
    binding.queueIndex = queueIndex;
    if (xrq::deviceExtra && xrq::family == queueFamily) {  // s11g CT_VR_XR_QUEUE=1
        using namespace gfxvk;
        VkQueue q0 = VK_NULL_HANDLE;
        vkGetDeviceQueue(device, queueFamily, queueIndex, &q0);
        vkGetDeviceQueue(device, queueFamily, xrq::index, &xrq::queue);
        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        if (xrq::queue && xrq::queue != q0 && vkCreateSemaphore(device, &sci, nullptr, &xrq::sem) == VK_SUCCESS &&
            vkCreateFence(device, &fci, nullptr, &xrq::fence) == VK_SUCCESS) {
            xrq::on = true;
            binding.queueIndex = xrq::index;
            vr_logf("[ct vr] CT_VR_XR_QUEUE=1: OpenXR on its own queue (family %u, index %u), XR mutex separate from the game's queue lock; "
                "ordering by semaphore (an empty batch on the game queue signals it, an empty batch on the XR queue waits for it and signals a fence, "
                "then xrReleaseSwapchainImage)", xrq::family, xrq::index);
            vr_logf("[ct vr] CT_VR_XR_QUEUE=1: family %u has %u queues; game queue %p (index %u), XR queue %p (index %u); the session is bound to index %u",
                xrq::family, xrq::familyCount, (void*)q0, queueIndex, (void*)xrq::queue, xrq::index, uint32_t(binding.queueIndex));
        } else {
            vr_logf("[ct vr] CT_VR_XR_QUEUE=1: could not get a distinct queue or make the ordering objects (queue %p, game queue %p); the session uses the game queue as with 0",
                (void*)xrq::queue, (void*)q0);
            if (xrq::sem) vkDestroySemaphore(device, xrq::sem, nullptr);
            xrq::sem = VK_NULL_HANDLE;
            xrq::queue = VK_NULL_HANDLE;
        }
    }
    XrSessionCreateInfo si{XR_TYPE_SESSION_CREATE_INFO};
    si.next = &binding;
    si.systemId = g.system;
    ctwd::start();  // s11b: the watchdog lives from here until ct_xr_shutdown
    ct_vr_wd_thread("init");
    XrResult rcs;
    { CtWdScope wd("xrCreateSession"); rcs = xrCreateSession(g.instance, &si, &g.session); }
    if (!ok(rcs, "opening the VR session", "xrCreateSession")) return;
    XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    rs.poseInReferenceSpace.orientation.w = 1;
    if (!ok(xrCreateReferenceSpace(g.session, &rs, &g.local), "creating the seated reference space")) return;
    ct_stereo_set_lookup(camera_lookup);
    vr_logf("[ct vr] VR session opened; waiting for the headset");
    g.thread = std::thread(frame_loop);
}
namespace {
bool srgb(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB || f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}
// The eyes' swapchains, made at the first picture: an sRGB format when the game's picture is sRGB (a blit
// then keeps its colours), otherwise an 8-bit UNORM one.
bool make_swapchains(VkFormat source, bool linearValues, VkExtent3D picture) {
    if (g.swapchain[0]) return true;
    CtWdScope wdMake("make_swapchains (xrCreateSwapchain, xrEnumerateSwapchainImages)");
    if (g.swapchainsFailed) return false;
    // the eye images take the game picture's own size (its internal resolution), so nothing is rescaled
    // on the way; a head-tracked picture spreads these pixels over the headset's whole view
    g.pictureWidth = g.width = picture.width;
    g.pictureHeight = g.height = picture.height;
    if (g.width > 4096) {
        g.height = uint32_t(uint64_t(g.height) * 4096 / g.width);
        g.width = 4096;
    }
    g.swapchainsFailed = true;  // until this succeeds
    uint32_t n = 0;
    xrEnumerateSwapchainFormats(g.session, 0, &n, nullptr);
    std::vector<int64_t> formats(n);
    if (!n || !ok(xrEnumerateSwapchainFormats(g.session, n, &n, formats.data()), "listing the headset's image formats"))
        return false;
    // linear values (an sRGB game buffer; the renderer's scanSrgb) go into an sRGB image: the blit encodes
    // them and the runtime decodes them again. Display-encoded values stay as they are in a UNORM image.
    const bool encode = linearValues || srgb(source);
    const VkFormat wanted[] = {encode ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM,
                               encode ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_B8G8R8A8_UNORM};
    for (VkFormat w : wanted)
        for (int64_t f : formats)
            if (g.format == VK_FORMAT_UNDEFINED && f == int64_t(w)) g.format = w;
    if (g.format == VK_FORMAT_UNDEFINED) {
        vr_logf("[ct vr] the headset offers no 8-bit RGBA image format; no picture");
        return false;
    }
    for (int eye = 0; eye < 2; ++eye) {
        XrSwapchainCreateInfo ci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        ci.usageFlags = XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT |
                        XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
        ci.format = int64_t(g.format);
        ci.sampleCount = 1;
        ci.width = g.width;
        ci.height = g.height;
        ci.faceCount = 1;
        ci.arraySize = 1;
        ci.mipCount = 1;
        if (!ok(xrCreateSwapchain(g.session, &ci, &g.swapchain[eye]), "making an eye's image chain")) return false;
        uint32_t count = 0;
        xrEnumerateSwapchainImages(g.swapchain[eye], 0, &count, nullptr);
        g.images[eye].assign(count, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR});
        if (!ok(xrEnumerateSwapchainImages(g.swapchain[eye], count, &count,
                    reinterpret_cast<XrSwapchainImageBaseHeader*>(g.images[eye].data())), "reading an eye's images"))
            return false;
    }
    g.swapchainsFailed = false;
    g.delayFrames = 0;  // s11d: the delay counts from now
    g.delayEnded = false;
    g.swapMadeNs = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    vr_logf("[ct vr] eye images %ux%u, Vulkan format %d (game picture format %d, %s values)", g.width, g.height,
        int(g.format), int(source), linearValues ? "linear" : "display-encoded");
    return true;
}
}  // namespace

// s12r (render thread): screen wipes. The game thread records the wipe's quad in layout space (ct_frame.cpp hook_024CC1EC); here
// everything in each eye outside that quad is filled with the wipe's colour, so only the wipe's hole shows. The quad's corners go
// through the same matrix a layout draw gets: layout (x, y) -> (x/640, y/360, 0, 1) -> the HUD matrix of the eye (row-major, clip
// out) -> ndc = xy/w -> pixel ((ndc.x + 1)/2 W, (1 - ndc.y)/2 H) of the eye image (the picture the game drew is blitted whole
// onto it). A quad partly behind the eye is cut at w = 1 (mm units, 1000 to a metre) first. The game's own draw covers the quad.
// CT_VR_WIPE_FILL=0 off; CT_VR_WIPE_MIN_ALPHA (default 250; copies cannot blend); CT_VR_WIPE_MARGIN pixels the fill goes into the
// quad's edge (default 12 since s12t, was 4: covers the pose lag left over); CT_VR_WIPE_FLIPY=1 if the picture is upside down.
// s12s: CT_VR_WIPE_BAND rows per band (default 8, at most 64); an sRGB eye image gets the colour sRGB-encoded (the buffer copy writes raw bytes).
bool ct_wipe_get(char* name, float* cr, int* alpha, int* col, unsigned long long* frame);  // ct_frame.cpp
namespace {
const bool g_wipeFill = !env_off("CT_VR_WIPE_FILL");
constexpr int kWipeBlockW = 4096, kWipeBlockH = 64;  // the staging block of one colour
constexpr VkDeviceSize kWipeBlock = VkDeviceSize(kWipeBlockW) * kWipeBlockH * 4;
// s12t: ef: the driven frame that drew each eye's picture (null: use the camera snapshot's matrix for both eyes); CT_VR_WIPE_PEREYE=0 ignores ef.
bool wipe_plan(std::vector<VkBufferImageCopy>* regs, uint8_t* rgb, const CtVrFrame* ef) {
    static const bool perEye = !env_off("CT_VR_WIPE_PEREYE");
    static int minAlpha = [] { const char* e = std::getenv("CT_VR_WIPE_MIN_ALPHA"); return e && *e ? std::atoi(e) : 250; }();
    static int margin = [] { const char* e = std::getenv("CT_VR_WIPE_MARGIN"); return e && *e ? std::max(0, std::atoi(e)) : 12; }();  // s12t: 4 -> 12
    static bool flipY = [] { const char* e = std::getenv("CT_VR_WIPE_FLIPY"); return e && e[0] == '1'; }();
    static int band = [] { const char* e = std::getenv("CT_VR_WIPE_BAND"); return e && *e ? std::min(kWipeBlockH, std::max(1, std::atoi(e))) : 8; }();  // s12s
    static bool wasOn = false;
    static char lastName[24] = {};
    char name[24];
    float cr[8];
    int alpha = 0, col[3] = {0, 0, 0};
    unsigned long long frame = 0;
    double hm[2][16];
    if (!ct_wipe_get(name, cr, &alpha, col, &frame) || alpha < minAlpha || !ct_stereo_hud_matrices(hm)) {
        wasOn = false;
        return false;
    }
    bool ownM = false;
    if (perEye && ef) {
        double t[2][16];
        if (ct_stereo_hud_matrix_for(ef[0], 0, t[0]) && ct_stereo_hud_matrix_for(ef[1], 1, t[1])) {
            std::memcpy(hm, t, sizeof hm);
            ownM = true;
        }
    }
    const double W = double(g.width), H = double(g.height);
    const int iW = int(g.width), iH = int(g.height);
    rgb[0] = uint8_t(col[0]); rgb[1] = uint8_t(col[1]); rgb[2] = uint8_t(col[2]);
    double bbox[2][4] = {{0, 0, 0, 0}, {0, 0, 0, 0}};  // x0 y0 x1 y1, for the log
    bool behind[2] = {false, false};
    for (int e = 0; e < 2; ++e) {
        regs[e].clear();
        auto rect = [&](int x0, int y0, int x1, int y1) {
            x0 = std::max(x0, 0); y0 = std::max(y0, 0); x1 = std::min(x1, iW); y1 = std::min(y1, iH);
            for (int y = y0; y < y1; y += kWipeBlockH)
                for (int x = x0; x < x1; x += kWipeBlockW) {
                    VkBufferImageCopy c{};
                    c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    c.imageOffset = {x, y, 0};
                    c.imageExtent = {uint32_t(std::min(kWipeBlockW, x1 - x)), uint32_t(std::min(kWipeBlockH, y1 - y)), 1};
                    regs[e].push_back(c);
                }
        };
        const double* m = hm[e];
        struct P3 { double x, y, w; };
        P3 in[4];
        for (int k = 0; k < 4; ++k) {
            const double X = cr[2 * k] / 640.0, Y = cr[2 * k + 1] / 360.0;
            in[k] = {m[0] * X + m[1] * Y + m[3], m[4] * X + m[5] * Y + m[7], m[12] * X + m[13] * Y + m[15]};
        }
        std::vector<P3> cut;  // cut at w >= 1
        for (int k = 0; k < 4; ++k) {
            const P3 a = in[k], b = in[(k + 1) & 3];
            const double da = a.w - 1.0, db = b.w - 1.0;
            if (da >= 0) cut.push_back(a);
            if ((da >= 0) != (db >= 0)) {
                const double t = da / (da - db);
                cut.push_back({a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.w + t * (b.w - a.w)});
            }
        }
        if (cut.empty()) {  // all behind the eye: everything is outside
            behind[e] = true;
            rect(0, 0, iW, iH);
            continue;
        }
        std::vector<std::array<double, 2>> p;
        double pyMin = 1e300, pyMax = -1e300, pxMin = 1e300, pxMax = -1e300;
        for (const P3& q : cut) {
            double nx = q.x / q.w, ny = q.y / q.w;
            double px = (nx * 0.5 + 0.5) * W, py = (flipY ? (ny * 0.5 + 0.5) : (0.5 - ny * 0.5)) * H;
            px = std::min(1e7, std::max(-1e7, px)); py = std::min(1e7, std::max(-1e7, py));
            p.push_back({px, py});
            pxMin = std::min(pxMin, px); pxMax = std::max(pxMax, px);
            pyMin = std::min(pyMin, py); pyMax = std::max(pyMax, py);
        }
        bbox[e][0] = pxMin; bbox[e][1] = pyMin; bbox[e][2] = pxMax; bbox[e][3] = pyMax;
        if (pyMax < 0 || pyMin > H || pxMax < 0 || pxMin > W) {  // the quad is off the picture
            rect(0, 0, iW, iH);
            continue;
        }
        const int mg = (pyMax - pyMin > 8.0 * margin && pxMax - pxMin > 8.0 * margin) ? margin : 0;
        const int top = int(std::floor(pyMin)) + mg, bot = int(std::ceil(pyMax)) - mg;
        if (top > 0) rect(0, 0, iW, top);
        if (bot < iH) rect(0, bot, iW, iH);
        // s12s: bands of `band` rows from the first to the last filled row; each band fills outside the polygon's INNER edge
        // (left: up to the larger of left(y0), left(y1); right: from the smaller of right(y0), right(y1)); exact for a convex polygon.
        auto extent = [&](double y, double* lo, double* hi) {
            y = std::min(std::max(y, pyMin), pyMax);
            double mn = 1e300, mx = -1e300;
            const size_t n = p.size();
            for (size_t k = 0; k < n; ++k) {
                const auto& a = p[k];
                const auto& b = p[(k + 1) % n];
                if (a[1] == y) { mn = std::min(mn, a[0]); mx = std::max(mx, a[0]); }
                if ((a[1] - y) * (b[1] - y) < 0) {
                    const double x = a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]);
                    mn = std::min(mn, x); mx = std::max(mx, x);
                }
            }
            *lo = mn; *hi = mx;
            return mn <= mx;
        };
        const int rowA = std::max(top, 0), rowB = std::min(bot, iH);
        for (int r0 = rowA; r0 < rowB; r0 += band) {
            const int r1 = std::min(r0 + band, rowB);
            double l0, h0, l1, h1;
            if (!extent(double(r0), &l0, &h0) || !extent(double(r1), &l1, &h1)) { rect(0, r0, iW, r1); continue; }
            const int xl = int(std::floor(std::max(l0, l1))) + mg, xr = int(std::ceil(std::min(h0, h1))) - mg;
            if (xl > 0) rect(0, r0, xl, r1);
            if (xr < iW) rect(xr, r0, iW, r1);
        }
    }
    if (!wasOn || std::strncmp(lastName, name, 24) != 0) {
        std::memcpy(lastName, name, 24);
        vr_logf("[ct wipe] %s corners (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f) (%.0f,%.0f) alpha %d colour #%02x%02x%02x game frame %llu; fill on (eye px rect L: %.0f,%.0f..%.0f,%.0f%s, R: %.0f,%.0f..%.0f,%.0f%s) of %dx%d, "
                "margin %d%s, matrices %s", name, cr[0], cr[1], cr[2], cr[3], cr[4], cr[5], cr[6], cr[7], alpha, col[0], col[1], col[2], frame,
                bbox[0][0], bbox[0][1], bbox[0][2], bbox[0][3], behind[0] ? " (behind: whole eye)" : "",
                bbox[1][0], bbox[1][1], bbox[1][2], bbox[1][3], behind[1] ? " (behind: whole eye)" : "", iW, iH, margin, flipY ? ", flipped Y" : "", ownM ? "per eye (its own frame)" : "camera snapshot");
    }
    wasOn = true;
    return true;
}
}  // namespace

namespace {
// s11o, render thread: where the cursor goes in each eye image (pixels). The GamePad picture is view 0: the head's place with the
// left eye's turn and the game lens (the frustum both eye images were drawn with, recorded.eye[e].fov); the touch picks what is at
// (u,v) of it. The point is placed g_touchDepth metres from the head along that direction and each eye sees it from where it is
// (so both eyes see it at one depth). A flat picture: the same pixel in both eyes.
void cursor_pixels(bool flat, bool* ok, long* px, long* py) {
    const double u = g_curU.load(), v = g_curV.load(), W = double(g.width), H = double(g.height);
    ok[0] = ok[1] = false;
    const ViewSet& rec = g.recorded;
    if (!flat && rec.valid) {
        double tl[2], tr[2], tu[2], td[2], m[2][9], p[2][3];
        bool good = true;
        for (int e = 0; e < 2; ++e) {
            tl[e] = std::tan(rec.eye[e].fov.angleLeft);
            tr[e] = std::tan(rec.eye[e].fov.angleRight);
            tu[e] = std::tan(rec.eye[e].fov.angleUp);
            td[e] = std::tan(rec.eye[e].fov.angleDown);
            good = good && tr[e] - tl[e] > 0.1 && tu[e] - td[e] > 0.1;
            rotation(rec.eye[e].pose.orientation, m[e]);
            p[e][0] = rec.eye[e].pose.position.x;
            p[e][1] = rec.eye[e].pose.position.y;
            p[e][2] = rec.eye[e].pose.position.z;
        }
        if (good) {
            double d[3] = {tl[0] + u * (tr[0] - tl[0]), tu[0] - v * (tu[0] - td[0]), -1.0};
            const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            for (double& c : d) c /= n;
            double pt[3];
            for (int k = 0; k < 3; ++k)
                pt[k] = 0.5 * (p[0][k] + p[1][k]) + g_touchDepth * (m[0][3 * k] * d[0] + m[0][3 * k + 1] * d[1] + m[0][3 * k + 2] * d[2]);
            bool both = true;
            long qx[2] = {0, 0}, qy[2] = {0, 0};
            for (int e = 0; e < 2; ++e) {
                double w[3], ve[3];
                for (int k = 0; k < 3; ++k) w[k] = pt[k] - p[e][k];
                for (int i = 0; i < 3; ++i) ve[i] = m[e][i] * w[0] + m[e][3 + i] * w[1] + m[e][6 + i] * w[2];  // M^T w
                if (!(ve[2] < -0.05)) { both = false; break; }
                const double tx = ve[0] / -ve[2], ty = ve[1] / -ve[2];
                qx[e] = std::lround((tx - tl[e]) / (tr[e] - tl[e]) * W);
                qy[e] = std::lround((tu[e] - ty) / (tu[e] - td[e]) * H);
            }
            if (both) {
                for (int e = 0; e < 2; ++e) { ok[e] = true; px[e] = qx[e]; py[e] = qy[e]; }
                return;
            }
        }
    }
    for (int e = 0; e < 2; ++e) {
        ok[e] = true;
        px[e] = std::lround(u * W);
        py[e] = std::lround(v * H);
    }
}
}  // namespace

// backend.cpp present(), TV screen, after its composition is recorded (render thread): blit each eye's
// finished picture into that eye's swapchain image, in the renderer's command buffer.
void ct_xr_record() {
    using namespace gfxvk;
    ct_vr_wd_thread("render");
    g.frameSkipped = false;
    static const bool swapSkip = [] { const char* e = std::getenv("CT_VR_SWAP_TIMEOUT_SKIP"); return e && e[0] == '1'; }();
    const unsigned trackedDraws = ct_stereo_take_tracked();  // every frame: the count is per frame
    const unsigned drivenSerial = ct_stereo_take_driven();
    if (!g.running || !R.tv.scan || !stereoRight.scan) return;
    Surface* source[2] = {R.tv.scan.get(), stereoRight.scan.get()};
    VkExtent3D extent[2] = {scan_display_extent(R.tv), scan_display_extent(stereoRight)};  // session 7g: not const
    if (!extent[0].width || !extent[1].width) return;
    uint32_t index[2]{};
    {
        // the runtime may use the queue in any of these calls, making the swapchains included (made
        // outside the lock, the first headset picture lost the device once, 2026-12-05)
        const auto t8 = xrt::clk::now();
        // s11g: with the XR queue, the game lock is added only when swapchains are made or destroyed (queue-wide calls)
        const bool changing = !g.swapchain[0] || extent[0].width != g.pictureWidth || extent[0].height != g.pictureHeight;
        CtXrSite queue(changing ? CtXrSite::Both : CtXrSite::XrOnly,
                       "queue lock wait: render thread, recording the eye images", "queue lock held: render thread, acquiring and waiting for the eye images",
                       changing ? "xr mutex wait: render thread, recording the eye images (swapchain change, both locks)" : "xr mutex wait: render thread, recording the eye images",
                       changing ? "xr mutex held: render thread, acquiring and waiting for the eye images (swapchain change, both locks)" : "xr mutex held: render thread, acquiring and waiting for the eye images");
        { std::lock_guard<std::mutex> l8(xrt::m); xrt::recordLock.add(xrt::ms(xrt::clk::now() - t8), 4.0); }
        if (g.swapchain[0] && (extent[0].width != g.pictureWidth || extent[0].height != g.pictureHeight)) {
            // the game picture changed size (resolution setting, or the eye-shaped targets coming on):
            // new eye images. Nothing is acquired here, and the frame loop reads them under this lock.
            for (auto& sc : g.swapchain) {
                if (sc) { CtWdScope wd("xrDestroySwapchain"); xrDestroySwapchain(sc); }
                sc = XR_NULL_HANDLE;
            }
            g.acquired[0] = g.acquired[1] = g.ready[0] = g.ready[1] = false;  // s11b: nothing stays acquired on destroyed chains
            g.hasPicture = false;
            g.format = VK_FORMAT_UNDEFINED;
        }
        if (!make_swapchains(source[0]->fmt.pixel, R.tv.scanSrgb, extent[0])) return;
        for (int eye = 0; eye < 2; ++eye) {
            if (swapSkip && g.acquired[eye]) {
                index[eye] = g.keptIndex[eye];  // s11b: the image kept from a frame whose wait timed out
            } else {
                XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
                XrResult rac;
                { CtWdScope wd("xrAcquireSwapchainImage"); rac = xrAcquireSwapchainImage(g.swapchain[eye], &ai, &index[eye]); }
                if (!ok(rac, "taking an eye image", "xrAcquireSwapchainImage")) return;
                g.acquired[eye] = true;
                g.keptIndex[eye] = index[eye];
                g.ready[eye] = false;
            }
            if (swapSkip && g.ready[eye]) continue;  // acquired and waited for in an earlier frame
            XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
            wi.timeout = 100000000;  // 100 ms
            const auto t8w = xrt::clk::now();
            XrResult rwa;
            { CtWdScope wd("xrWaitSwapchainImage"); rwa = xrWaitSwapchainImage(g.swapchain[eye], &wi); }
            const bool got8 = ok(rwa, "waiting for an eye image", "xrWaitSwapchainImage");
            { std::lock_guard<std::mutex> l8(xrt::m); xrt::imageWait.add(xrt::ms(xrt::clk::now() - t8w), 4.0); }
            if (!got8) return;
            if (swapSkip && rwa == XR_TIMEOUT_EXPIRED) {
                // s11b CT_VR_SWAP_TIMEOUT_SKIP=1: the spec says a timed-out wait is repeated before the image is used or
                // released. No blit, no release; the image stays acquired and the wait is repeated in the next game frame.
                // This game frame's picture is not handed to the headset (ct_xr_submitted releases nothing); the headset
                // keeps showing the last picture it was given. The other eye (if acquired and waited for) is kept as is.
                static std::atomic<unsigned> timeouts{0};
                const unsigned n = ++timeouts;
                if (n <= 200 || n % 100 == 0)
                    vr_logf("[ct vr] CT_VR_SWAP_TIMEOUT_SKIP: xrWaitSwapchainImage timed out for eye %d (#%u): no blit, image kept acquired, "
                        "wait repeated next frame, this frame's picture not handed over", eye, n);
                g.frameSkipped = true;
                return;
            }
            g.ready[eye] = true;
        }
    }
    // this picture was drawn for these eyes; with no course camera in it, it is a flat picture
    g.recorded = g.drawing;
    g.recordedTracked = g.drawing.valid && trackedDraws > 0;
    if (!drivenSerial) ++g_countFlat;
    CtVrFrame wipeFrames[2]{};  // s12t: the frame each eye's picture was drawn with
    bool haveWipeFrames = false;
    if (drivenSerial) {
        // the game drew this frame from the head: these are the eyes it used
        std::lock_guard<std::mutex> lock(g_drivenMutex);
        bool found = g_foundSerial == drivenSerial;
        if (found) g.recorded = g_foundViews;
        for (const Driven& d : g_drivenRing)
            if (!found && d.serial == drivenSerial) {
                g.recorded = d.views;
                found = true;
            }
        if (found) g.recordedTracked = trackedDraws > 0;
        // s12t: plan B eye entries of one game frame are serials head+1 (left, eye 0) and head+2 (right, eye 1); drivenSerial is one of them
        {
            const Driven* hit = nullptr;
            for (const Driven& d : g_drivenRing) if (d.serial == drivenSerial) hit = &d;
            if (hit && hit->eye >= 0) {
                const unsigned ls = hit->eye == 0 ? drivenSerial : drivenSerial - 1;
                const Driven* L = nullptr; const Driven* Rr = nullptr;
                for (const Driven& d : g_drivenRing) {
                    if (d.serial == ls && d.eye == 0) L = &d;
                    if (d.serial == ls + 1 && d.eye == 1) Rr = &d;
                }
                if (L && Rr) {
                    wipeFrames[0] = L->frame;
                    wipeFrames[1] = Rr->frame;
                    haveWipeFrames = true;
                }
            }
        }
        ++(found ? g_countPictures : g_countLost);
        if (!found) {
            static int reported = 0;
            if (reported < 10) {
                ++reported;
                vr_logf("[ct vr] the eyes of driven frame %u are gone (newest %u): its picture goes out with newer ones", drivenSerial,
                    g_drivenSerial);
            }
        }
    }
    VkCommandBuffer cmd = command_buffer();
    // session 7g: a picture for the stereo screen (menus, pause, loading, transitions) is flat: both eyes get
    // the right eye's image, which holds the game's finished TV picture in every kind of frame (leaving a
    // course, the left one kept the old course: local-reports\s7f)
    const bool flatPicture = !g.recordedTracked;
    {
        static int told = 0;
        static int last = -1;
        if (int(flatPicture) != last && told < 12) {
            ++told;
            last = int(flatPicture);
            vr_logf("[ct vr] eye images: %s", flatPicture ? "flat picture, both eyes from the right eye's image" : "each eye its own image");
        }
    }
    if (flatPicture) {
        source[0] = source[1];
        extent[0] = extent[1];
    }
    // s11o: the touch cursor, drawn into the eye images after the blit (staging buffer: a block of black and a block of yellow pixels)
    bool curOk[2]{false, false};
    long curX[2]{0, 0}, curY[2]{0, 0};
    static gfxvk::Buffer cursorBuf;
    static VkFormat cursorBufFormat = VK_FORMAT_UNDEFINED;
    constexpr VkDeviceSize kCursorBlock = 128 * 128 * 4;
    if (g_touchCursor && g_curOn.load()) {
        cursor_pixels(flatPicture, curOk, curX, curY);
        if (!cursorBuf.buffer)
            cursorBuf = gfxvk::create_buffer(2 * kCursorBlock, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (cursorBuf.mapped && cursorBufFormat != g.format) {
            cursorBufFormat = g.format;
            const bool bgra = g.format == VK_FORMAT_B8G8R8A8_SRGB || g.format == VK_FORMAT_B8G8R8A8_UNORM;
            const uint8_t yellow[4] = {uint8_t(bgra ? 0 : 255), 225, uint8_t(bgra ? 255 : 0), 255};
            const uint8_t black[4] = {0, 0, 0, 255};
            uint8_t* mem = static_cast<uint8_t*>(cursorBuf.mapped);
            for (VkDeviceSize i = 0; i < kCursorBlock; i += 4) {
                std::memcpy(mem + i, black, 4);
                std::memcpy(mem + kCursorBlock + i, yellow, 4);
            }
        }
        if (!cursorBuf.mapped) curOk[0] = curOk[1] = false;
    }
    // s12r: a screen wipe's colour around its hole (staging block of one colour; regions per eye)
    std::vector<VkBufferImageCopy> wipeRegs[2];
    static gfxvk::Buffer wipeBuf;
    static uint32_t wipeKey = 0xFFFFFFFFu;
    if (g_wipeFill && !flatPicture) {
        uint8_t rgb[3];
        if (wipe_plan(wipeRegs, rgb, haveWipeFrames ? wipeFrames : nullptr)) {
            if (!wipeBuf.buffer)
                wipeBuf = gfxvk::create_buffer(kWipeBlock, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                               VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            if (!wipeBuf.mapped) {
                wipeRegs[0].clear();
                wipeRegs[1].clear();
            } else {
                const bool bgra = g.format == VK_FORMAT_B8G8R8A8_SRGB || g.format == VK_FORMAT_B8G8R8A8_UNORM;
                const bool enc = srgb(g.format);  // s12s
                const uint32_t key = uint32_t(rgb[0]) << 16 | uint32_t(rgb[1]) << 8 | rgb[2] | (bgra ? 0x1000000u : 0u) | (enc ? 0x2000000u : 0u);
                if (key != wipeKey) {
                    wipeKey = key;
                    uint8_t c8[3];
                    for (int k = 0; k < 3; ++k) {
                        const double l = rgb[k] / 255.0;
                        const double v = enc ? (l <= 0.0031308 ? 12.92 * l : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055) : l;
                        c8[k] = uint8_t(std::lround(255.0 * std::min(1.0, std::max(0.0, v))));
                    }
                    const uint8_t px[4] = {bgra ? c8[2] : c8[0], c8[1], bgra ? c8[0] : c8[2], 255};
                    uint8_t* mem = static_cast<uint8_t*>(wipeBuf.mapped);
                    for (VkDeviceSize i = 0; i < kWipeBlock; i += 4) std::memcpy(mem + i, px, 4);
                }
            }
        } else {
            wipeRegs[0].clear();
            wipeRegs[1].clear();
        }
    }
    for (int eye = 0; eye < 2; ++eye) {
        transition_image(source[eye], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;  // as the runtime hands it over
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = g.images[eye][index[eye]].image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(extent[eye].width), int32_t(extent[eye].height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {int32_t(g.width), int32_t(g.height), 1};
        record::vkCmdBlitImage(cmd, source[eye]->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        if (!wipeRegs[eye].empty()) {  // s12r: the wipe's colour outside its quad
            VkImageMemoryBarrier w = b;
            w.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            w.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            w.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            w.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &w);
            record::vkCmdCopyBufferToImage(cmd, wipeBuf.buffer, b.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(wipeRegs[eye].size()), wipeRegs[eye].data());
        }
        if (curOk[eye]) {
            // s11o: black outline first, then the yellow reticle on it (a barrier between each write to the same pixels)
            const int W = int(g.width), Hh = int(g.height);
            const int S = std::min(50, std::max(14, W / 90)), half = S / 2, th = std::max(2, S / 8), ol = std::max(1, th / 2);  // s11q: half the size
            const int cx = int(curX[eye]), cy = int(curY[eye]);
            auto rect = [&](std::vector<VkBufferImageCopy>& v, VkDeviceSize off, int x0, int y0, int x1, int y1) {
                x0 = std::max(x0, 0); y0 = std::max(y0, 0); x1 = std::min(x1, W); y1 = std::min(y1, Hh);
                if (x1 <= x0 || y1 <= y0) return;
                VkBufferImageCopy c{};
                c.bufferOffset = off;
                c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                c.imageOffset = {x0, y0, 0};
                c.imageExtent = {uint32_t(x1 - x0), uint32_t(y1 - y0), 1};
                v.push_back(c);
            };
            auto frame = [&](std::vector<VkBufferImageCopy>& v, VkDeviceSize off, int h, int t) {
                rect(v, off, cx - h, cy - h, cx + h, cy - h + t);
                rect(v, off, cx - h, cy + h - t, cx + h, cy + h);
                rect(v, off, cx - h, cy - h + t, cx - h + t, cy + h - t);
                rect(v, off, cx + h - t, cy - h + t, cx + h, cy + h - t);
            };
            VkImageMemoryBarrier w = b;
            w.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            w.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            w.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            w.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            std::vector<VkBufferImageCopy> dark, bright;
            frame(dark, 0, half + ol, th + 2 * ol);
            rect(dark, 0, cx - 2, cy - 2, cx + 3, cy + 3);
            frame(bright, kCursorBlock, half, th);
            rect(bright, kCursorBlock, cx - 1, cy - 1, cx + 2, cy + 2);
            record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &w);
            if (!dark.empty())
                record::vkCmdCopyBufferToImage(cmd, cursorBuf.buffer, b.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(dark.size()), dark.data());
            record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &w);
            if (!bright.empty())
                record::vkCmdCopyBufferToImage(cmd, cursorBuf.buffer, b.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(bright.size()), bright.data());
            static int told = 0;
            static long lastX = -1, lastY = -1;
            if (eye == 0 && told < 12 && (std::labs(curX[0] - lastX) > 150 || std::labs(curY[0] - lastY) > 150)) {
                ++told;
                lastX = curX[0];
                lastY = curY[0];
                vr_logf("[ct touch] cursor drawn at eye pixels left (%ld, %ld) right (%ld, %ld) of %ux%u (%s)", curX[0], curY[0], curX[1], curY[1],
                    g.width, g.height, flatPicture ? "flat picture: same pixel" : "head-tracked: one depth for both eyes");
            }
        }
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;  // as the runtime takes it back
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = 0;
        record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &b);
    }
}

// backend.cpp present(), TV screen, after its commands were submitted: hand the eye images back.
void ct_xr_submitted() {
    if (!g.acquired[0] && !g.acquired[1]) return;
    if (g.frameSkipped) { g.frameSkipped = false; return; }  // s11b CT_VR_SWAP_TIMEOUT_SKIP: keep the images acquired
    const auto t8 = xrt::clk::now();
    CtXrSite queue(CtXrSite::XrOnly, "queue lock wait: render thread, handing the eye images back", "queue lock held: render thread, handing the eye images back",
                   "xr mutex wait: render thread, handing the eye images back", "xr mutex held: render thread, handing the eye images back");
    { std::lock_guard<std::mutex> l8(xrt::m); xrt::submittedLock.add(xrt::ms(xrt::clk::now() - t8), 4.0); }
    // The eye images go back to the runtime only once the GPU has finished drawing into them. Handed back
    // right after the commands were queued, the runtime could show an image before this frame was in
    // it, i.e. with what that image held a few frames earlier: with a still scene nothing shows, with
    // Captain Toad or the camera moving, things appear a second time where they were before (headset
    // tests 14-17; the frames the game drew are clean in the 21 screenshots of test 17). CT_VR_SYNC=0:
    // hand back at once, as before.
    // (Headset test 18: the wait changed nothing, so it is off unless CT_VR_SYNC=1.)
    static const bool wait = [] { const char* e = std::getenv("CT_VR_SYNC"); return e && e[0] == '1'; }();
    if (wait) {
        using namespace gfxvk;
        static bool told = false;
        if (!told) {
            told = true;
            vr_logf("[ct vr] CT_VR_SYNC=1: vkQueueWaitIdle before every xrReleaseSwapchainImage (first picture included)");
        }
        VkResult idle;
        {
            std::optional<CtWdQueueLock> gameLock;  // s11g: with the XR queue the game queue needs the game lock (XR mutex is held already)
            if (xrq::on) gameLock.emplace("queue lock wait: CT_VR_SYNC wait idle", "queue lock held: CT_VR_SYNC wait idle");
            CtWdScope wd("CT_VR_SYNC queue wait idle before release"); idle = vkQueueWaitIdle(R.queue);
        }
        static bool reported = false;
        if (idle != VK_SUCCESS && !reported) {
            reported = true;
            vr_logf("[ct vr] waiting for the GPU before handing the eye images back failed (VkResult %d)", int(idle));
        }
    }
    if (xrq::on && !xrq::broken) {
        // s11g: the blit was submitted on the game queue (present's submit has returned: the batch is queued, see backend.cpp
        // submit(): present's semaphores force the ordered tail out first). An empty batch behind it on the game queue signals our
        // semaphore (a semaphore signal covers everything submitted earlier on that queue); an empty batch on the XR queue waits for
        // it, so the release below, which is ordered on the XR queue, comes after the blit.
        using namespace gfxvk;
        if (xrq::pending) {  // the previous picture's XR batch: normally long done
            CtWdScope wd("xr ordering: waiting for the previous XR batch");
            vkWaitForFences(R.device, 1, &xrq::fence, VK_TRUE, UINT64_MAX);
            vkResetFences(R.device, 1, &xrq::fence);
            xrq::pending = false;
        }
        VkResult r1 = VK_SUCCESS, r2 = VK_SUCCESS;
        {
            CtWdQueueLock gameLock("queue lock wait: render thread, ordering signal on the game queue", "queue lock held: render thread, ordering signal on the game queue");
            VkSubmitInfo sg{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sg.signalSemaphoreCount = 1;
            sg.pSignalSemaphores = &xrq::sem;
            CtWdScope wd("xr ordering: vkQueueSubmit on the game queue (signal)");
            r1 = vkQueueSubmit(R.queue, 1, &sg, VK_NULL_HANDLE);
        }
        if (r1 == VK_SUCCESS) {
            const VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            VkSubmitInfo sx{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            sx.waitSemaphoreCount = 1;
            sx.pWaitSemaphores = &xrq::sem;
            sx.pWaitDstStageMask = &stage;
            CtWdScope wd("xr ordering: vkQueueSubmit on the XR queue (wait)");
            r2 = vkQueueSubmit(xrq::queue, 1, &sx, xrq::fence);
            if (r2 == VK_SUCCESS) xrq::pending = true;
        }
        if (r1 != VK_SUCCESS || r2 != VK_SUCCESS) {
            xrq::broken = true;
            vr_logf("[ct vr] CT_VR_XR_QUEUE=1: the ordering submits failed (game queue VkResult %d, XR queue VkResult %d); no more ordering, images are handed back unordered",
                int(r1), int(r2));
        }
    }
    bool both = true;
    for (int eye = 0; eye < 2; ++eye) {
        if (!g.acquired[eye]) { both = false; continue; }
        XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        XrResult rrel;
        { CtWdScope wd("xrReleaseSwapchainImage"); rrel = xrReleaseSwapchainImage(g.swapchain[eye], &ri); }
        both &= ok(rrel, "handing an eye image back", "xrReleaseSwapchainImage");
        g.acquired[eye] = false;
        g.ready[eye] = false;
    }
    if (both) {
        { std::lock_guard<std::mutex> l8(xrt::m); ++xrt::fresh; }
        g.shown = g.recorded;
        g.shownTracked = g.recordedTracked;
    }
    if (both && !g.hasPicture.exchange(true)) vr_logf("[ct vr] first picture sent to the headset");
}

// vulkan/stereo.cpp stereo_latch, the frame boundary (render thread): the newest eye poses become the eyes
// of the frame about to be drawn. ct_stereo.cpp turns them into each eye's camera matrices.
namespace {
// The newest eyes as a frame for ct_stereo.cpp: poses relative to the recentre point, the frustum both
// eyes share, and the player's table, size and HUD settings. False: no head tracking now.
bool current_frame(ViewSet& v, CtVrFrame& frame) {
    double sn, cs, ref[3];
    {
        std::lock_guard<std::mutex> lock(g.poseMutex);
        v = g.latest;
        sn = g.refSin;
        cs = g.refCos;
        for (int i = 0; i < 3; ++i) ref[i] = g.refPos[i];
    }
    if (!g.running || !g_headTracking || !v.valid) return false;
    if (g_sharedFov) {
        XrFovf u = v.eye[0].fov;
        u.angleLeft = std::fmin(u.angleLeft, v.eye[1].fov.angleLeft);
        u.angleRight = std::fmax(u.angleRight, v.eye[1].fov.angleRight);
        u.angleUp = std::fmax(u.angleUp, v.eye[1].fov.angleUp);
        u.angleDown = std::fmin(u.angleDown, v.eye[1].fov.angleDown);
        // ... and the same to either side and up and down: the game's full-screen passes describe their
        // lens by half angles alone (ct_stereo.cpp, the view-ray pass)
        u.angleRight = std::fmax(u.angleRight, -u.angleLeft);
        u.angleLeft = -u.angleRight;
        u.angleUp = std::fmax(u.angleUp, -u.angleDown);
        u.angleDown = -u.angleUp;
        v.eye[0].fov = v.eye[1].fov = u;
    }
    frame = CtVrFrame{};
    CtVrEye* eyes = frame.eye;
    for (int e = 0; e < 2; ++e) {
        double r[9];
        rotation(v.eye[e].pose.orientation, r);
        // into the reference's frame: the inverse of its turn about the vertical
        for (int c = 0; c < 3; ++c) {
            eyes[e].rot[c] = cs * r[c] - sn * r[6 + c];
            eyes[e].rot[3 + c] = r[3 + c];
            eyes[e].rot[6 + c] = sn * r[c] + cs * r[6 + c];
        }
        const auto& p = v.eye[e].pose.position;
        const double d[3] = {p.x - ref[0], p.y - ref[1], p.z - ref[2]};
        eyes[e].pos[0] = cs * d[0] - sn * d[2];
        eyes[e].pos[1] = d[1];
        eyes[e].pos[2] = sn * d[0] + cs * d[2];
        eyes[e].tanLeft = std::tan(v.eye[e].fov.angleLeft);
        eyes[e].tanRight = std::tan(v.eye[e].fov.angleRight);
        eyes[e].tanUp = std::tan(v.eye[e].fov.angleUp);
        eyes[e].tanDown = std::tan(v.eye[e].fov.angleDown);
    }
    frame.unitsPerMetre = g_unitsPerMetre.load();
    frame.nearUnits = 0.0;  // s11p: only first person sets it
    frame.level = g_level;
    frame.table[0] = 0;
    frame.table[1] = -g_layout.table[1] * g_reach.load() + height_offset();  // s10d: + the L1/R1 offset
    frame.table[2] = -g_layout.table[0] * g_reach.load();
    if (g_fpOn.load(std::memory_order_relaxed)) {  // s11n: first person: life-size, the player's floor point
        std::lock_guard<std::mutex> fl(g_fpMutex);
        if (g_fp.units > 0.0) {
            frame.unitsPerMetre = g_fp.units;
            for (int k = 0; k < 3; ++k) frame.table[k] = g_fp.table[k];
            if (g_fpNear > 0.0) frame.nearUnits = g_fpNear * g_fp.units;  // s11p
        }
    } else if (g_cartOn.load(std::memory_order_relaxed)) {  // s12j: the cart camera is life-size too
        std::lock_guard<std::mutex> fl(g_fpMutex);
        if (g_cartFp.units > 0.0) {
            frame.unitsPerMetre = g_cartFp.units;
            for (int k = 0; k < 3; ++k) frame.table[k] = g_cartFp.table[k];
            if (g_fpNear > 0.0) frame.nearUnits = g_fpNear * g_cartFp.units;
        }
    }
    frame.hud = g_layout.hudOn;
    frame.hudCentre[0] = 0;
    frame.hudCentre[1] = g_layout.hud[2];
    frame.hudCentre[2] = -g_layout.hud[0];
    frame.hudHalfWidth = g_layout.hud[1] * 0.5;
    return true;
}

}  // namespace

// ct_frame.cpp, the game thread at the start of each game frame: one set of eyes for everything this
// frame's camera updates do.
std::atomic<bool> g_noCulling{false};
// ct_frame.cpp, the game's "is this sphere in the camera's view" test (0x0235D76C), asked thousands of
// times a frame: true says "yes, draw it" without testing. In the headset the player looks at the course
// from anywhere, with a far wider view than the game's lens; the test works from the lens' own numbers
// (plane directions kept beside each copy of the View), which the driven camera does not change, so
// with the head as camera the ground itself went missing (headset test 7). CT_VR_CULL=1 keeps the test.
bool ct_xr_no_culling() { return g_noCulling.load(std::memory_order_relaxed); }

void ct_xr_game_frame() {
    // With the game's own lens set to the headset's (CT_VR_DRIVE=2, headset test 13 on) the game's test
    // is right by itself again, and it also hides things the game never means to show, so it is kept.
    // CT_VR_CULL=0 switches it off anyway, CT_VR_CULL=1 keeps it in every mode.
    static const int culling = [] {
        const char* e = std::getenv("CT_VR_CULL");
        if (e && (e[0] == '0' || e[0] == '1')) return e[0] - '0';
        const char* d = std::getenv("CT_VR_DRIVE");
        return d && (d[0] == '0' || d[0] == '1') ? 0 : 1;
    }();
    if (!g.instance) return;
    g_noCulling.store(g.running && g_headTracking && !culling, std::memory_order_relaxed);
    if (!g_drive) return;
    ViewSet v;
    CtVrFrame frame;
    bool on = current_frame(v, frame);
    {
        static ViewSet heldViews;
        static CtVrFrame heldFrame;
        static bool held = false;
        const int left = g_truth.load(std::memory_order_relaxed);
        if (left > 0 && (on || held)) {
            if (!held) {
                heldViews = v;
                heldFrame = frame;
                held = true;
            }
            v = heldViews;
            frame = heldFrame;
            on = true;
            const int way = ((120 - left) / 4) % 3;  // 0 as usual, 1 the left eye's own picture, 2 the right eye's
            if (way) frame.eye[0] = frame.eye[1] = heldFrame.eye[way - 1];
            g_truth.store(left - 1, std::memory_order_relaxed);
        } else {
            held = false;
        }
    }
    std::lock_guard<std::mutex> lock(g_drivenMutex);
    ++g_gameFrames;
    g_gameFrameSet = on;
    if (on) {
        g_gameViews = v;
        g_gameFrame = frame;
    }
}

// ct_frame.cpp, the game thread, right after the game worked out a layer camera's View (3x4, row-major)
// from its position and target, `pivot` units apart: replace it with a View from the player's place.
// The course is placed in the room exactly as before (the game camera's target at the table, levelled,
// the camera's heading kept), and seen from the middle between the eyes:
//   x_new = R^T * (L * (x_view - held point) + units * (table - head position))
// The held point is a fixed point of the course (g_anchor above), or with CT_VR_FOLLOW=1 the camera's target.
// CT_VR_DRIVE=2 (default): R is the head's own turn, so the game's View is the head's, and the game's
// lens is opened to the headset's (lens: in, the game's own 1/tan pair; out, the tangents of the half
// angles the game's lens should get, across and up).
// CT_VR_DRIVE=1: R looks from the head's place at the table and the lens stays the game's; the eyes'
// turn away from that direction is still applied to the picture afterwards (ct_stereo.cpp).
// CT_VR_DRIVE=0: off. Returns 0: nothing; 1: `view` replaced; 3: `view` and `lens` replaced.
// session 8h: Captain Toad's position (ct_frame.cpp, game thread, like this function); the course starts
// centred on him. CT_VR_START=middle: the middle of the course's objects, as before.
int ct_toad_positions(float (*out)[3], int max);
bool ct_toad_scene_active();  // s10d (ct_frame.cpp)
bool ct_iris_now(double* point);  // session 8l (ct_frame.cpp)
bool ct_toad_front(float* fx, float* fz);  // s11r (ct_frame.cpp)
bool ct_toad_turn(double dLeftDeg, double* yawAfter);  // s12n/s12o (ct_frame.cpp); yawAfter in degrees
bool ct_toad_turn_report(char* buf, size_t cap);  // s12o (ct_frame.cpp)
bool ct_truck_active();  // s12j (ct_frame.cpp)
unsigned long long ct_iris_serial();  // session 8n (ct_frame.cpp)
namespace {
const bool g_startOnToad = [] { const char* e = std::getenv("CT_VR_START"); return !(e && !std::strcmp(e, "middle")); }();
const double g_toadHeight = [] {
    const char* e = std::getenv("CT_VR_TOAD_HEIGHT");
    const double v = e && *e ? std::atof(e) : 60.0;
    return v >= -200.0 && v <= 400.0 ? v : 60.0;
}();
// session 8j: CT_VR_OPENING_ZOOM=<factor> scales the opening close-up's size (1: as the flat game frames it)
const double g_openingZoom = [] {
    const char* e = std::getenv("CT_VR_OPENING_ZOOM");
    const double v = e && *e ? std::atof(e) : 1.0;
    return v >= 0.1 && v <= 10.0 ? v : 1.0;
}();
void default_size(const char* why) {
    if (g_unitsPerMetre.load() == g_defaultUnits && g_reach.load() == 1.0) return;
    vr_logf("[ct vr] course size back to the default %.0f game units to a metre, distance x1 (%s; was %.0f, x%.2f)", g_defaultUnits, why,
        g_unitsPerMetre.load(), g_reach.load());
    g_unitsPerMetre = g_defaultUnits;
    g_reach = 1.0;
}
// the point to centre on: player 0, `g_toadHeight` above his feet. False: no player (not in a course).
bool toad_point(double* at) {
    if (!g_startOnToad) return false;
    float pos[4][3];
    if (ct_toad_positions(pos, 4) < 1) return false;
    at[0] = pos[0][0];
    at[1] = pos[0][1] + g_toadHeight;
    at[2] = pos[0][2];
    return std::isfinite(at[0]) && std::isfinite(at[1]) && std::isfinite(at[2]);
}
// ---- s11n: first person ----
// Captain Toad's feet (player 0), game world units.
bool fp_toad_feet(double* out) {
    float pos[4][3];
    if (ct_toad_positions(pos, 4) < 1) return false;
    for (int k = 0; k < 3; ++k) out[k] = pos[0][k];
    return std::isfinite(out[0]) && std::isfinite(out[1]) && std::isfinite(out[2]);
}
// the middle between the eyes in the reference frame (what current_frame calls head), metres
bool fp_head_now(double* head) {
    std::lock_guard<std::mutex> lock(g.poseMutex);
    if (!g.latest.valid) return false;
    const auto& a = g.latest.eye[0].pose.position;
    const auto& b = g.latest.eye[1].pose.position;
    const double d[3] = {0.5 * (a.x + b.x) - g.refPos[0], 0.5 * (a.y + b.y) - g.refPos[1], 0.5 * (a.z + b.z) - g.refPos[2]};
    head[0] = g.refCos * d[0] - g.refSin * d[2];
    head[1] = d[1];
    head[2] = g.refSin * d[0] + g.refCos * d[2];
    return true;
}
// s11q, game thread: the head as view 0 has it (the newest located left eye, the pose view 0 is driven by): where it looks, as yaw (to the
// left positive) and pitch (up positive) in radians, and the tangent widths of view 0's frustum (what the cursor's u,v run over).
bool head_view0(double* yaw, double* pitch, double* tanW, double* tanH) {
    std::lock_guard<std::mutex> lock(g.poseMutex);
    if (!g.latest.valid) return false;
    double m[9];
    rotation(g.latest.eye[0].pose.orientation, m);
    const double fx = -m[2], fy = -m[5], fz = -m[8];  // the viewing direction (-z of the eye)
    *yaw = std::atan2(-fx, -fz);
    *pitch = std::asin(std::fmin(1.0, std::fmax(-1.0, fy)));
    const XrFovf& f = g.latest.eye[0].fov;
    *tanW = std::tan(f.angleRight) - std::tan(f.angleLeft);
    *tanH = std::tan(f.angleUp) - std::tan(f.angleDown);
    return *tanW > 0.1 && *tanH > 0.1;
}
// s11q: L1/R1 in first person (dir +1 = eye up): Toad's eye height in game units; units per metre follow, the floor stays where it is
void fp_eye_change(double delta) {
    const double e = std::fmin(200.0, std::fmax(30.0, g_fpEye.load() + delta));
    g_fpEye = e;
    if (g_fpUnitsEnv > 0.0) return;
    std::lock_guard<std::mutex> l(g_fpMutex);
    if (g_fp.units > 0.0 && g_fp.playerEye > 0.0) g_fp.units = e / g_fp.playerEye;
}
void fp_eye_save() {
    if (FILE* f = std::fopen(kFpFile, "w")) {
        std::fprintf(f, "%.1f\n", g_fpEye.load());
        std::fclose(f);
    }
}
void fp_leave(const char* why) {
    if (!g_fpOn.exchange(false)) return;
    g_fpYawLocked = false;  // s12i: the course view is back to the game camera's heading
    g_fpYawNeed = false;
    g_fpCamHave = false;  // s12n
    g_fpTurnStick = 0.0f;
    vr_logf("[ct fp] first person OFF: %s; the course view is back as before (height offset %+.2f m kept)", why, g_heightOffset.load());
}
void fp_enter() {
    double feet[3], head[3];
    if (!fp_toad_feet(feet)) {
        vr_logf("[ct fp] first person not started: Captain Toad's position is not available");
        return;
    }
    if (!fp_head_now(head)) {
        vr_logf("[ct fp] first person not started: no head pose yet");
        return;
    }
    double eye = g_headFloorY.load();
    const char* src = "the floor space";
    if (!(eye > 0.3 && eye < 2.6)) {
        eye = g_fpPlayerEye;
        src = "CT_VR_FP_PLAYER_EYE (no floor space)";
    }
    const double units = g_fpUnitsEnv > 0.0 ? g_fpUnitsEnv : g_fpEye.load() / eye;
    {
        std::lock_guard<std::mutex> l(g_fpMutex);
        g_fp.units = units;
        g_fp.playerEye = eye;  // s11q: for the live eye-height change
        g_fp.table[0] = head[0];
        g_fp.table[1] = head[1] - eye;  // the floor under the head
        g_fp.table[2] = head[2];
        for (int k = 0; k < 3; ++k) g_fp.feet[k] = feet[k];
        g_fp.feetSet = true;
        g_fp.feetFrame = 0;
        g_fp.faceSet = false;
        g_fp.faceFrame = 0;
        g_fp.missing = 0;
    }
    g_fpYawLocked = false;  // s12i: locked by the camera hook on its first view
    g_fpYawNeed = g_fpAlign;
    g_fpCamHave = false;  // s12n
    g_fpOn = true;
    vr_logf("[ct turn] CT_VR_FP_TURN %s (%s; default toad, cam = view only, 0 = off)", g_fpTurnMode == 0 ? "0" : g_fpTurnMode == 1 ? "cam" : "toad",
        g_fpTurnMode == 0 ? "the right stick turns the game camera only, the view stays locked"
        : g_fpTurnMode == 1 ? "the view turns with the game camera while the right stick is held, Toad's facing untouched"
        : "the view turns with the game camera and Toad's front vector turns too");
    if (g_fpTurnMode == 2) vr_logf("[ct turn] Toad turns %.0f deg/s (CT_VR_FP_TURN_SPEED)", g_fpTurnSpeed);
    vr_logf("[ct fp] first person ON: %.1f game units to a metre (%s; player's eye %.2f m from %s; Toad's eye %.0f units), "
        "Toad's feet (%.0f, %.0f, %.0f) on the floor point (%.2f, %.2f, %.2f) m, smoothing %.2f, forward %.0f units; "
        "L1/R1 height ignored until it is off",
        units, g_fpUnitsEnv > 0.0 ? "CT_VR_FP_UNITS" : "eye units / player's eye", eye, src, g_fpEye.load(), feet[0], feet[1], feet[2],
        head[0], head[1] - eye, head[2], g_fpSmooth, g_fpForward);
    {
        float fx, fz;
        const bool ok = ct_toad_front(&fx, &fz);
        vr_logf("[ct fp] eye forward along Toad's facing: %.0f units (CT_VR_FP_FACE_FORWARD), facing smoothing %.2f (CT_VR_FP_FACE_SMOOTH); "
            "Toad's facing now %s (%.1f deg)", g_fpFaceForward, g_fpFaceSmooth, ok ? "known" : "NOT known, no shift",
            ok ? std::atan2(double(fx), double(fz)) * 180.0 / 3.14159265358979323846 : 0.0);
    }
}
// ct_xr_pad every VPADRead: leave when the course is off screen or Toad's position stays unavailable (30 reads of grace)
void fp_tick() {
    if (!g_fpOn.load()) return;
    double feet[3];
    const bool showing = g_showingCourse.load();
    const bool toad = showing && fp_toad_feet(feet);
    bool leave = false;
    {
        std::lock_guard<std::mutex> l(g_fpMutex);
        if (toad) g_fp.missing = 0;
        else leave = ++g_fp.missing > 30;
    }
    if (leave) fp_leave(showing ? "Captain Toad's position is gone" : "the course is not on screen");
}
// the camera hook (game thread, g_drivenMutex held): Toad's feet, smoothed once per game frame; false: not in first person
bool fp_feet_smoothed(unsigned long long frame, double* out) {
    std::lock_guard<std::mutex> l(g_fpMutex);
    if (!g_fp.feetSet) return false;
    if (g_fp.feetFrame != frame) {
        double raw[3];
        if (fp_toad_feet(raw)) {
            const unsigned long long n = g_fp.feetFrame && frame > g_fp.feetFrame ? std::min<unsigned long long>(frame - g_fp.feetFrame, 6) : 6;
            double jump = 0;
            for (int k = 0; k < 3; ++k) jump += (raw[k] - g_fp.feet[k]) * (raw[k] - g_fp.feet[k]);
            const double w = g_fpSmooth > 0.0 && std::sqrt(jump) < 1500.0 ? std::pow(g_fpSmooth, double(n)) : 0.0;
            for (int k = 0; k < 3; ++k) g_fp.feet[k] = w * g_fp.feet[k] + (1.0 - w) * raw[k];
        }
        g_fp.feetFrame = frame;
    }
    for (int k = 0; k < 3; ++k) out[k] = g_fp.feet[k];
    return true;
}
// s11r, camera hook (game thread): Toad's facing, smoothed as an angle once per game frame; false: not known (no shift)
bool fp_face_smoothed(unsigned long long frame, double* fx, double* fz) {
    std::lock_guard<std::mutex> l(g_fpMutex);
    if (g_fp.faceFrame != frame) {
        float rx, rz;
        if (ct_toad_front(&rx, &rz)) {
            const double raw = std::atan2(double(rx), double(rz));
            if (!g_fp.faceSet) {
                g_fp.faceAng = raw;
                g_fp.faceSet = true;
            } else {
                const double pi = 3.14159265358979323846;
                const unsigned long long n = g_fp.faceFrame && frame > g_fp.faceFrame ? std::min<unsigned long long>(frame - g_fp.faceFrame, 6) : 6;
                double d = raw - g_fp.faceAng;
                while (d > pi) d -= 2.0 * pi;
                while (d < -pi) d += 2.0 * pi;
                const double w = std::pow(g_fpFaceSmooth, double(n));
                g_fp.faceAng += (1.0 - w) * d;
            }
        } else {
            g_fp.faceSet = false;  // lost: the next valid reading starts fresh
        }
        g_fp.faceFrame = frame;
    }
    if (!g_fp.faceSet) return false;
    *fx = std::sin(g_fp.faceAng);
    *fz = std::cos(g_fp.faceAng);
    return true;
}
}  // namespace
// s12f: the head's forward direction in game world space (centre of the eyes, from the driven View's row 2:
// a View maps world -> view with the camera looking down -z, so forward = -(m[8], m[9], m[10])), first person only.
// Written in ct_xr_drive_camera (game thread) for the frame's first driven camera; read from the game thread.
static double g_fpHeadFwd[3];                          // g_drivenMutex
static unsigned long long g_fpHeadFwdFrame = ~0ull;    // g_drivenMutex: g_gameFrames of the last write
bool ct_vr_fp_on() { return g_fpOn.load(std::memory_order_relaxed); }
bool ct_vr_cart_cam_on() { return g_cartOn.load(std::memory_order_relaxed); }  // s12m
bool ct_vr_fp_head_forward(double* fwd) {
    if (!fwd || !g_fpOn.load(std::memory_order_relaxed)) return false;
    std::lock_guard<std::mutex> lock(g_drivenMutex);
    if (g_fpHeadFwdFrame == ~0ull || g_gameFrames - g_fpHeadFwdFrame > 3) return false;
    for (int k = 0; k < 3; ++k) fwd[k] = g_fpHeadFwd[k];
    return true;
}
// s11p: the near plane wanted now, game units (0: none; the game's own). Game thread (ct_frame.cpp ct_write_lens).
double ct_xr_fp_near_units(double* metres) {
    const bool fp = g_fpOn.load(std::memory_order_relaxed);
    if (!(g_fpNear > 0.0) || !(fp || g_cartOn.load(std::memory_order_relaxed))) return 0.0;
    std::lock_guard<std::mutex> fl(g_fpMutex);
    const double units = fp ? g_fp.units : g_cartFp.units;  // s12j: the cart camera has its own
    if (metres) *metres = g_fpNear;
    return units > 0.0 ? g_fpNear * units : 0.0;
}
// s12i: the head's yaw in the room frame (left positive, radians) from the eye's rotation (row-major, as CtVrEye::rot): the horizontal
// part of -z of the eye; looking nearly straight up or down, the eye's up vector stands in. False: not usable.
static bool ct_head_yaw_room(const double* rot, double* yaw) {
    double fx = -rot[2], fz = -rot[8];
    if (std::sqrt(fx * fx + fz * fz) < 0.3) {
        const double s = rot[5] > 0.0 ? 1.0 : -1.0;  // the viewing direction's y is -rot[5]: looking down (rot[5] > 0), the up vector leans forward
        fx = s * rot[1];
        fz = s * rot[7];
    }
    if (!(std::sqrt(fx * fx + fz * fz) > 1e-3)) return false;
    *yaw = std::atan2(-fx, -fz);
    return std::isfinite(*yaw);
}
static double ct_wrap_pi(double a) {
    const double pi = 3.14159265358979323846;
    while (a > pi) a -= 2.0 * pi;
    while (a < -pi) a += 2.0 * pi;
    return a;
}
int ct_xr_drive_camera(float* view, float pivot, float* lens, unsigned camera) {
    static const int mode = [] {
        const char* e = std::getenv("CT_VR_DRIVE");
        return e && (e[0] == '0' || e[0] == '1') ? e[0] - '0' : 2;
    }();
    if (!g.instance || !mode || !(pivot > 1.0f)) return 0;
    // The camera's own target is the point the model is held by, when it is believable: in play it is
    // the spot around Captain Toad the camera circles (3,500 units away in the probe of headset test 6),
    // but a course's opening fly-over aims at a point only 540 units ahead of a camera 6,000 units out,
    // which put the whole course far beyond the table (headset test 7). Then the point of the camera's
    // axis nearest the world's origin stands in, as before the camera was driven.
    const float targetAway = pivot;
    bool believable = true;
    const double far_ = std::sqrt(double(view[3]) * view[3] + double(view[7]) * view[7] + double(view[11]) * view[11]);
    double middle = -double(view[11]);
    if (!(middle > 0.2 * far_ && middle < 5.0 * far_)) middle = far_;
    if (middle > 1.0 && !(pivot > 0.5 * middle && pivot < 2.0 * middle)) {
        pivot = float(middle);
        believable = false;
    }
    std::lock_guard<std::mutex> lock(g_drivenMutex);
    if (!g_gameFrameSet) return 0;
    const CtVrFrame& f = g_gameFrame;
    // the point held at the table, in the game camera's own space: `pivot` ahead, or the fixed anchor
    double held[3] = {0.0, 0.0, -double(pivot)};
    if (g_fixedCourse) {
        Anchor& an = g_anchor;
        double cam[3], ahead[3], want[3];
        for (int k = 0; k < 3; ++k) {
            cam[k] = -(double(view[k]) * view[3] + double(view[4 + k]) * view[7] + double(view[8 + k]) * view[11]);
            ahead[k] = -double(view[8 + k]);
            want[k] = cam[k] + double(pivot) * ahead[k];
        }
        // this camera against its own last update: a cut, or a pause in its updates
        const char* why = nullptr;
        {
            Anchor::Seen* slot = nullptr;
            for (Anchor::Seen& q : an.seen)
                if (q.id == camera) slot = &q;
            if (!slot) {
                slot = &an.seen[0];
                for (Anchor::Seen& q : an.seen)
                    if (q.frame < slot->frame) slot = &q;
                slot->id = camera;
                if (an.set) why = "first view by another game camera";
            } else {
                double moved = 0, turned = 0;
                for (int k = 0; k < 3; ++k) {
                    moved += (cam[k] - slot->cam[k]) * (cam[k] - slot->cam[k]);
                    turned += ahead[k] * slot->ahead[k];
                }
                if (g_gameFrames - slot->frame > 30) why = "after a pause";
                else if (std::sqrt(moved) > std::fmax(400.0, 0.15 * far_) || turned < 0.9) why = "the game's camera cut";
            }
            std::memcpy(slot->cam, cam, sizeof cam);
            std::memcpy(slot->ahead, ahead, sizeof ahead);
            slot->frame = g_gameFrames;
        }
        {
            double lo[3], hi[3];
            unsigned seq = 0;
            if (ct_stereo_frame_box(lo, hi, &seq) && seq != an.boxSeq) {
                an.boxSeq = seq;
                (an.probing ? an.probe : an.course).add(lo, hi);
            }
        }
        static int logs = 0;
        const auto say = [&](const char* what, const CourseBox* box) {
            if (logs >= 80) return;
            ++logs;
            if (box && box->set)
                vr_logf("[ct vr] course %s: anchor (%.0f, %.0f, %.0f); objects seen from (%.0f, %.0f, %.0f) to (%.0f, %.0f, %.0f) in %u frames; "
                    "game camera %08X at (%.0f, %.0f, %.0f), target %.0f units ahead%s",
                    what, an.gliding ? an.to[0] : an.p[0], an.gliding ? an.to[1] : an.p[1], an.gliding ? an.to[2] : an.p[2], box->lo[0], box->lo[1],
                    box->lo[2], box->hi[0], box->hi[1], box->hi[2], box->frames, camera, cam[0], cam[1], cam[2], double(targetAway),
                    believable ? "" : " (not believable)");
            else
                vr_logf("[ct vr] course %s: anchor (%.0f, %.0f, %.0f); no objects seen; game camera %08X at (%.0f, %.0f, %.0f), target %.0f units ahead%s",
                    what, an.p[0], an.p[1], an.p[2], camera, cam[0], cam[1], cam[2], double(targetAway), believable ? "" : " (not believable)");
        };
        const auto glideTo = [&](double x, double y, double z) {
            std::memcpy(an.from, an.p, sizeof an.p);
            an.to[0] = x;
            an.to[1] = y;
            an.to[2] = z;
            an.gliding = true;
            an.glideStart = g_gameFrames;
        };
        bool snappedNow = false;  // s10d
        if (g_anchorReset.exchange(false, std::memory_order_relaxed) && an.set) {
            snappedNow = true;
            // F8: the middle of everything seen so far, at once
            if (an.probing && an.probe.set) an.course.add(an.probe.lo, an.probe.hi);
            an.probing = an.gliding = false;
            double toad[3];
            if (toad_point(toad)) {  // session 8h: onto Captain Toad
                std::memcpy(an.p, toad, sizeof toad);
            } else if (an.course.set) {
                an.p[0] = 0.5 * (an.course.lo[0] + an.course.hi[0]);
                an.p[2] = 0.5 * (an.course.lo[2] + an.course.hi[2]);
                if (believable) an.p[1] = want[1];
            } else {
                std::memcpy(an.p, want, sizeof want);
            }
            say("put back (F8)", &an.course);
        } else if (!an.set || (why && !an.probing)) {
            if (!an.set) {
                std::memcpy(an.p, want, sizeof want);
                an.set = true;
                why = "first view";
            }
            an.probing = true;
            an.probeForced = !an.course.set || why[0] == 'a' || why[0] == 'f';  // a pause or a first view: not the course seen before
            an.probe = CourseBox{};
            an.probeStart = g_gameFrames;
            std::memcpy(an.probeWant, want, sizeof want);
            say(why, nullptr);
        }
        if (an.probing && g_gameFrames - an.probeStart >= 45) {
            an.probing = false;
            if (an.probe.set && an.probe.frames >= 10) {
                bool other = an.probeForced;
                if (!other) {
                    // the same course seen again lies inside the course's box (a tenth of its size to spare)
                    for (int k = 0; k < 3; k += 2) {
                        const double spare = 0.1 * (an.course.hi[k] - an.course.lo[k]) + 50.0;
                        if (an.probe.lo[k] < an.course.lo[k] - spare || an.probe.hi[k] > an.course.hi[k] + spare) other = true;
                    }
                }
                if (other) {
                    an.course = an.probe;
                    double toad[3];
                    if (toad_point(toad)) {  // session 8h: the course starts centred on Captain Toad
                        default_size("a new course");  // session 8i
                        glideTo(toad[0], toad[1], toad[2]);
                        say("found, moving onto Captain Toad over one second", &an.course);
                    } else {
                        glideTo(0.5 * (an.course.lo[0] + an.course.hi[0]), an.probeWant[1], 0.5 * (an.course.lo[2] + an.course.hi[2]));
                        say("found, moving to its middle over one second", &an.course);
                    }
                } else {
                    an.course.add(an.probe.lo, an.probe.hi);
                    say("is the one seen before, staying", &an.course);
                }
            } else if (an.probeForced) {
                // a view without a course in it (a menu): where its camera looks
                an.course = CourseBox{};
                an.gliding = false;
                std::memcpy(an.p, an.probeWant, sizeof an.p);
                say("not found in this view, held by the camera's own point", nullptr);
            }
        }
        bool openingNow = false;  // s10d
        {
            // session 8i: the course's opening close-up (the game camera looking at Toad's head from close by)
            static bool opening = false;
            static double lift = 0.0;  // 1: the table point at eye height, straight ahead
            static unsigned long long liftFrom = 0;
            static double openSize = 0.0;  // session 8j: the size the close-up ended with
            float tp[4][3];
            bool now = false;
            double headPt[3] = {0, 0, 0};
            static unsigned long long irisSeen = 0, irisDone = 0;  // session 8n
            static double irisCam[3] = {0, 0, 0};
            if (g_startOnToad && ct_iris_now(headPt) && ct_iris_serial() != irisDone) {
                // session 8n: the game set the hole once; the opening lasts while its camera stays where it was then
                const unsigned long long id = ct_iris_serial();
                if (id != irisSeen) {
                    irisSeen = id;
                    std::memcpy(irisCam, cam, sizeof irisCam);
                }
                double moved = 0;
                for (int k = 0; k < 3; ++k) moved += (cam[k] - irisCam[k]) * (cam[k] - irisCam[k]);
                if (std::sqrt(moved) < 50.0) now = true;
                else irisDone = id;
            } else if (g_startOnToad && ct_toad_positions(tp, 4) >= 1) {  // session 8n: the 8i close-up test, back on (1-1)
                headPt[0] = tp[0][0];
                headPt[1] = tp[0][1] + 120.0;
                headPt[2] = tp[0][2];
                double dt = 0, dc = 0;
                for (int k = 0; k < 3; ++k) {
                    const double tg = cam[k] + double(targetAway) * ahead[k];
                    dt += (tg - headPt[k]) * (tg - headPt[k]);
                    dc += (cam[k] - headPt[k]) * (cam[k] - headPt[k]);
                }
                now = std::sqrt(dt) < 150.0 && std::sqrt(dc) < 1200.0 && std::isfinite(dt + dc);
            }
            if (now && !opening) {
                default_size("the course's opening");
                vr_logf("[ct vr] the course's opening iris: the game's point on Captain Toad (%.0f, %.0f, %.0f) held straight ahead at eye height",
                    headPt[0], headPt[1], headPt[2]);
            }
            if (!now && opening) {
                double toad[3];
                if (toad_point(toad)) glideTo(toad[0], toad[1], toad[2]);
                liftFrom = g_gameFrames;
                vr_logf("[ct vr] the opening close-up is over: Captain Toad's middle to the table point over one second");
            }
            opening = now;
            openingNow = opening;
            if (opening) {
                std::memcpy(an.p, headPt, sizeof headPt);
                an.gliding = false;
                lift = 1.0;
                // session 8j: framed as the flat game frames it. The game's view is 35 degrees tall at 16:9 (about
                // 59 degrees across) and Toad's head is `camDist` from it; here the 2D layers (the iris) are on the
                // HUD panel, and his head is the table distance away.
                double camDist = 0;
                for (int k = 0; k < 3; ++k) camDist += (cam[k] - headPt[k]) * (cam[k] - headPt[k]);
                camDist = std::sqrt(camDist);
                camDist = std::fmin(camDist, 540.0);  // session 8o: every opening framed like 1-1's close-up
                const double gameAcross = 2.0 * std::tan(17.5 * 3.14159265358979 / 180.0) * 16.0 / 9.0;
                const double panelAngle = 2.0 * std::atan(0.5 * g_layout.hud[1] / g_layout.hud[0]);
                // session 8k: his head at the panel's distance (+5 cm), so it lines up with the iris from any head place
                const double size = g_openingZoom * camDist * gameAcross / ((g_layout.hud[0] + 0.05) * panelAngle);
                if (std::isfinite(size) && size >= 100.0 && size <= 100000.0) {
                    if (openSize == 0.0)
                        vr_logf("[ct vr] the opening close-up framed as in the flat game: %.0f game units to a metre (game camera %.0f units from his head)",
                            size, camDist);
                    openSize = size;
                    g_unitsPerMetre = size;
                }
            } else if (lift > 0.0) {
                const double u = double(g_gameFrames - liftFrom) / 60.0;
                const double w = u >= 1.0 ? 1.0 : u * u * (3.0 - 2.0 * u);
                lift = 1.0 - w;
                if (openSize > 0.0) g_unitsPerMetre = openSize + w * (g_defaultUnits - openSize);  // session 8j: to the default size
                if (u >= 1.0) openSize = 0.0;
            }
            g_gameFrame.table[1] = (-g_layout.table[1] * g_reach.load() + height_offset()) * (1.0 - lift);  // s10d
            // session 8k: and at the HUD panel's distance during the close-up
            g_gameFrame.table[2] = -(g_layout.table[0] * g_reach.load() * (1.0 - lift) + (g_layout.hud[0] + 0.05) * lift);
        }
        if (an.gliding) {
            const double u = double(g_gameFrames - an.glideStart) / 60.0;
            const double w = u >= 1.0 ? 1.0 : u * u * (3.0 - 2.0 * u);
            for (int k = 0; k < 3; ++k) an.p[k] = an.from[k] + w * (an.to[k] - an.from[k]);
            if (u >= 1.0) an.gliding = false;
        }
        // s10d: follow Captain Toad. The anchor drifts sideways (game x and z only) towards him, an exponential
        // approach (time constant g_followTau game seconds, 60 game frames a second) past a dead zone, counted once
        // per game frame (g_gameFrames) however often this camera hook runs. Only while the course scene is drawn,
        // no glide, no opening close-up and no F8 snap; otherwise nothing, and the camera-cut logic above is free
        // to re-anchor (follow just continues from the new anchor).
        {
            static unsigned long long followFrame = 0;
            if (g_followOn.load(std::memory_order_relaxed) && an.set && !an.gliding && !openingNow && !snappedNow &&
                !g_anchorReset.load(std::memory_order_relaxed) && ct_toad_scene_active()) {
                if (g_gameFrames != followFrame) {
                    const unsigned long long n = followFrame && g_gameFrames > followFrame ? std::min<unsigned long long>(g_gameFrames - followFrame, 6) : 1;
                    followFrame = g_gameFrames;
                    double toad[3];
                    if (toad_point(toad)) {
                        const double dx = toad[0] - an.p[0], dz = toad[2] - an.p[2];
                        const double dist = std::sqrt(dx * dx + dz * dz);
                        if (dist > g_followDead && std::isfinite(dist)) {
                            const double alpha = 1.0 - std::exp(-double(n) / 60.0 / g_followTau);
                            const double k = alpha * (dist - g_followDead) / dist;
                            an.p[0] += dx * k;
                            an.p[2] += dz * k;
                        }
                        if (g_followHeight.load(std::memory_order_relaxed)) {  // s12b: the same, for height (its own dead zone and time constant)
                            const double dy = toad[1] - an.p[1];
                            const double ady = std::fabs(dy);
                            if (ady > g_followHeightDead && std::isfinite(ady)) {
                                const double alpha = 1.0 - std::exp(-double(n) / 60.0 / g_followHeightTau);
                                an.p[1] += dy * alpha * (ady - g_followHeightDead) / ady;
                            }
                        }
                    }
                }
            } else {
                followFrame = 0;
            }
        }
        for (int r = 0; r < 3; ++r)
            held[r] = double(view[4 * r]) * an.p[0] + double(view[4 * r + 1]) * an.p[1] + double(view[4 * r + 2]) * an.p[2] + double(view[4 * r + 3]);
    }
    // s12i: the world yaw of the room's forward, when it is not the game camera's heading (first person, locked at entry)
    bool yawOn = false;
    double yawWorld = 0.0;
    if (g_fpOn.load(std::memory_order_relaxed)) {
        if (g_fpYawNeed.exchange(false)) {
            float tx, tz;
            double psi;
            const double deg = 180.0 / 3.14159265358979323846;
            const double camYaw = std::atan2(-double(view[8]), -double(view[10]));
            if (ct_toad_front(&tx, &tz) && ct_head_yaw_room(f.eye[0].rot, &psi)) {
                const double toadYaw = std::atan2(double(tx), double(tz));
                g_fpYawWorld = ct_wrap_pi(toadYaw - psi);
                g_fpYawLocked = true;
                if (std::isfinite(camYaw) && view[8] * view[8] + view[10] * view[10] > 0.0025f) {  // s12n: reference for the turn
                    g_fpCamPrev = camYaw;
                    g_fpCamHave = true;
                    g_fpCamFrame = g_gameFrames;
                }
                vr_logf("[ct fp] align: head yaw %.1f deg (left positive), Toad facing %.1f deg, game camera yaw %.1f deg, world yaw set to %.1f deg "
                    "(the room's forward; the head's direction now = Toad's facing; locked until first person is off)",
                    psi * deg, toadYaw * deg, camYaw * deg, g_fpYawWorld.load() * deg);
            } else {
                vr_logf("[ct fp] align: Toad's facing or the head's yaw is not known at entry, the old behaviour stays (the game camera's heading)");
            }
        }
        if (g_fpYawLocked.load()) {
            if (g_fpTurnMode > 0 && g_fpCamFrame != g_gameFrames) {  // s12n: once per game frame (the hook may run twice a frame)
                g_fpCamFrame = g_gameFrames;
                if (view[8] * view[8] + view[10] * view[10] > 0.0025f) {
                    const double camYaw = std::atan2(-double(view[8]), -double(view[10]));
                    if (g_fpCamHave.load() && std::isfinite(camYaw)) {
                        // the stick is held: the view follows the game camera's turn; idle: only the reference moves (the game's own automatic camera does not spin the view)
                        if (std::fabs(g_fpTurnStick.load()) > 0.2f) g_fpYawWorld = ct_wrap_pi(g_fpYawWorld.load() + ct_wrap_pi(camYaw - g_fpCamPrev.load()));
                    }
                    g_fpCamPrev = camYaw;
                    g_fpCamHave = std::isfinite(camYaw);
                }
                if (g_turnLogPending.exchange(false)) {  // 'toad' mode, 1/s: after the game update, what the facing reads back as
                    char line[320];
                    if (ct_toad_turn_report(line, sizeof line)) vr_logf("[ct turn] %s (wrote yaw %.1f deg)", line, g_turnWrote.load());
                    else vr_logf("[ct turn] front vector not readable");
                }
            }
            yawOn = true;
            yawWorld = g_fpYawWorld.load();
        }
    }
    // s12j: the mine-cart camera (CT_VR_CART_CAM), game thread, state once per game frame (g_drivenMutex is held). The first camera of
    // a frame supplies the game camera's place and heading (cam, alpha); later cameras of the frame use the stored values.
    struct CartState {
        bool on = false;
        unsigned long long frame = ~0ull;
        double psi0 = 0.0, off = 0.0, alphaS = 0.0, cam[3] = {0, 0, 0}, eye = 1.6, units = 0.0, table[3] = {0, 0, 0};
    };
    static CartState cart;
    if (g_cartMode && cart.frame != g_gameFrames) {
        const unsigned long long prev = cart.frame;
        cart.frame = g_gameFrames;
        if (cart.on && !g_cartOn.load()) cart.on = false;  // switched off from outside (VR stopped)
        const bool fp = g_fpOn.load(), showing = g_showingCourse.load(), truck = ct_truck_active();
        double cam[3];
        for (int k = 0; k < 3; ++k)
            cam[k] = -(double(view[k]) * view[3] + double(view[4 + k]) * view[7] + double(view[8 + k]) * view[11]);
        const bool camOk = std::isfinite(cam[0] + cam[1] + cam[2]) && view[8] * view[8] + view[10] * view[10] > 0.0025f;
        const double alpha = camOk ? std::atan2(-double(view[8]), -double(view[10])) : 0.0;
        if (cart.on && !(truck && !fp && showing)) {
            cart.on = false;
            g_cartOn = false;
            g_cartStick = 0.0f;
            vr_logf("[ct cart] camera off: %s", fp ? "first person is on" : !showing ? "the course is not on screen" : "the ride is over (the truck stopped)");
        }
        if (!cart.on && truck && !fp && showing && camOk) {
            double eye = g_headFloorY.load();
            if (!(eye > 0.3 && eye < 2.6)) eye = g_fpPlayerEye;
            double psi;
            if (ct_head_yaw_room(f.eye[0].rot, &psi)) {
                cart.on = true;
                cart.eye = eye;
                cart.psi0 = psi;
                cart.off = 0.0;
                cart.alphaS = alpha;
                std::memcpy(cart.cam, cam, sizeof cam);
                for (int k = 0; k < 3; ++k) cart.table[k] = 0.5 * (f.eye[0].pos[k] + f.eye[1].pos[k]);
                cart.table[1] -= eye;  // the floor under the head, as first person has it
                cart.units = g_fpUnitsEnv > 0.0 ? g_fpUnitsEnv : g_fpEye.load() / eye;
                g_cartOn = true;
                const double deg = 180.0 / 3.14159265358979323846;
                vr_logf("[ct cart] camera on (path): the player's eye at the game camera (%.0f, %.0f, %.0f), %.1f units/m (player's eye %.2f m, Toad's eye %.0f units), "
                    "game camera heading %.1f deg, head yaw %.1f deg, yaw smoothing %.2f s, stick %.0f deg/s, cut %.0f units%s",
                    cam[0], cam[1], cam[2], cart.units, eye, g_fpEye.load(), alpha * deg, psi * deg, g_cartYawTau, g_cartStickSpeed, g_cartCut,
                    g_cartChaseAsked ? "; 'chase' is not written, this is path" : "");
            }
        } else if (cart.on && camOk) {
            const bool gap = prev == ~0ull || g_gameFrames <= prev || g_gameFrames - prev > 30;
            const unsigned long long n = gap ? 1 : std::min<unsigned long long>(g_gameFrames - prev, 6);
            double moved = 0.0;
            for (int k = 0; k < 3; ++k) moved += (cam[k] - cart.cam[k]) * (cam[k] - cart.cam[k]);
            if (gap || std::sqrt(moved) > g_cartCut || !(g_cartYawTau > 0.0)) {
                cart.alphaS = alpha;
            } else {
                const double w = 1.0 - std::exp(-double(n) / 60.0 / g_cartYawTau);
                cart.alphaS = ct_wrap_pi(cart.alphaS + w * ct_wrap_pi(alpha - cart.alphaS));
            }
            // stick right turns the view right = the room's forward heading goes down (headings increase to the left)
            cart.off = ct_wrap_pi(cart.off - double(g_cartStick.load()) * g_cartStickSpeed * 3.14159265358979323846 / 180.0 * double(n) / 60.0);
            std::memcpy(cart.cam, cam, sizeof cam);
        }
        if (cart.on) {
            cart.units = g_fpUnitsEnv > 0.0 ? g_fpUnitsEnv : g_fpEye.load() / cart.eye;  // L1/R1 live
            std::lock_guard<std::mutex> fl(g_fpMutex);
            g_cartFp.units = cart.units;
            g_cartFp.playerEye = cart.eye;
            for (int k = 0; k < 3; ++k) g_cartFp.table[k] = cart.table[k];
        }
    }
    if (cart.on) {
        yawOn = true;
        yawWorld = cart.alphaS - cart.psi0 + cart.off;  // the head's direction at the start maps onto the camera's heading
    }
    // levelling, as ct_stereo.cpp does it
    double level[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (f.level) {
        const double up[3] = {view[1], view[5], view[9]};
        double ahead[3] = {up[2] * up[0], up[2] * up[1], up[2] * up[2] - 1.0};
        const double h = std::sqrt(ahead[0] * ahead[0] + ahead[1] * ahead[1] + ahead[2] * ahead[2]);
        if (yawOn) {  // s12i: the room's forward is a fixed world heading (D = (sin y, 0, cos y)), in the game View's axes
            const double dx = std::sin(yawWorld), dz = std::cos(yawWorld);
            for (int r = 0; r < 3; ++r) ahead[r] = double(view[4 * r]) * dx + double(view[4 * r + 2]) * dz;
        }
        if (yawOn || h > 0.05) {
            if (!yawOn)
                for (double& a : ahead) a /= h;
            const double right[3] = {ahead[1] * up[2] - ahead[2] * up[1], ahead[2] * up[0] - ahead[0] * up[2],
                                     ahead[0] * up[1] - ahead[1] * up[0]};
            for (int k = 0; k < 3; ++k) {
                level[k] = right[k];
                level[3 + k] = up[k];
                level[6 + k] = -ahead[k];
            }
        }
    }
    if (g_fpOn.load(std::memory_order_relaxed)) {
        // s11n first person: Toad's (smoothed) feet are the held point, at the floor point under the player's head
        // (g_gameFrame carries the life-size units and that table point, see current_frame); the eye may sit
        // CT_VR_FP_FORWARD units ahead of him along the game camera's horizontal view. R (the head's turn) is untouched.
        double feet[3];
        if (fp_feet_smoothed(g_gameFrames, feet)) {
            {  // s11r: ahead of Toad along his own facing (world horizontal), when the facing is known
                double fx, fz;
                if (g_fpFaceForward != 0.0 && fp_face_smoothed(g_gameFrames, &fx, &fz)) {
                    feet[0] += fx * g_fpFaceForward;
                    feet[2] += fz * g_fpFaceForward;
                }
            }
            {
                std::lock_guard<std::mutex> fl(g_fpMutex);
                g_gameFrame.unitsPerMetre = g_fp.units;
                for (int k = 0; k < 3; ++k) g_gameFrame.table[k] = g_fp.table[k];
            }
            for (int r = 0; r < 3; ++r)
                held[r] = double(view[4 * r]) * feet[0] + double(view[4 * r + 1]) * feet[1] + double(view[4 * r + 2]) * feet[2] +
                          double(view[4 * r + 3]) - g_fpForward * level[6 + r];
        }
    }
    if (cart.on) {  // s12j: the held point is the game camera's place less the player's eye height (in game units): the eye lands on the camera
        g_gameFrame.unitsPerMetre = cart.units;
        for (int k = 0; k < 3; ++k) g_gameFrame.table[k] = cart.table[k];
        const double pt[3] = {cart.cam[0], cart.cam[1] - cart.units * cart.eye, cart.cam[2]};
        for (int r = 0; r < 3; ++r)
            held[r] = double(view[4 * r]) * pt[0] + double(view[4 * r + 1]) * pt[1] + double(view[4 * r + 2]) * pt[2] + double(view[4 * r + 3]);
    }
    const double head[3] = {0.5 * (f.eye[0].pos[0] + f.eye[1].pos[0]), 0.5 * (f.eye[0].pos[1] + f.eye[1].pos[1]),
                            0.5 * (f.eye[0].pos[2] + f.eye[1].pos[2])};
    double rot[9];
    std::memcpy(rot, f.eye[0].rot, sizeof rot);
    if (mode == 1) {
        // from the head's place, looking at the table, upright
        double back[3] = {head[0] - f.table[0], head[1] - f.table[1], head[2] - f.table[2]};
        const double bl = std::sqrt(back[0] * back[0] + back[1] * back[1] + back[2] * back[2]);
        const double rl = std::sqrt(back[0] * back[0] + back[2] * back[2]);
        if (bl > 0.05 && rl > 0.02 * bl) {
            for (double& b : back) b /= bl;
            const double right[3] = {back[2] * bl / rl, 0.0, -back[0] * bl / rl};  // up x back, unit length
            const double up[3] = {back[1] * right[2] - back[2] * right[1], back[2] * right[0] - back[0] * right[2],
                                  back[0] * right[1] - back[1] * right[0]};
            for (int i = 0; i < 3; ++i) {
                rot[3 * i] = right[i];
                rot[3 * i + 1] = up[i];
                rot[3 * i + 2] = back[i];
            }
        }
    }
    double a[9], t[3];  // the game's view space -> the new one: rotation and offset
    for (int r = 0; r < 3; ++r) {
        t[r] = 0;
        for (int k = 0; k < 3; ++k) {
            a[3 * r + k] = 0;
            for (int i = 0; i < 3; ++i) a[3 * r + k] += rot[3 * i + r] * level[3 * i + k];
            const double atTable = -(level[3 * k] * held[0] + level[3 * k + 1] * held[1] + level[3 * k + 2] * held[2]);
            t[r] += rot[3 * k + r] * (atTable + f.unitsPerMetre * (f.table[k] - head[k]));
        }
    }
    float out[12];
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 4; ++c) {
            double v = c == 3 ? t[r] : 0.0;
            for (int i = 0; i < 3; ++i) v += a[3 * r + i] * double(view[4 * i + c]);
            out[4 * r + c] = float(v);
        }
    }
    for (float o : out)
        if (!std::isfinite(o)) return 0;
    if (g_fpOn.load(std::memory_order_relaxed) && g_fpHeadFwdFrame != g_gameFrames) {  // s12f (g_drivenMutex is held)
        const double fx = -double(out[8]), fy = -double(out[9]), fz = -double(out[10]);
        const double n = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (n > 1e-6) {
            g_fpHeadFwd[0] = fx / n;
            g_fpHeadFwd[1] = fy / n;
            g_fpHeadFwd[2] = fz / n;
            g_fpHeadFwdFrame = g_gameFrames;
        }
    }
    // Plan B: the same View from each eye's own place and turn (the rule above with the eye for the head)
    float eyeOut[2][12];
    double eyeT[2][3];
    bool eyesOk = mode == 2;
    for (int e = 0; e < 2 && eyesOk; ++e) {
        const double* er = f.eye[e].rot;
        const double* ep = f.eye[e].pos;
        double ea[9];
        for (int r = 0; r < 3; ++r) {
            eyeT[e][r] = 0;
            for (int k = 0; k < 3; ++k) {
                ea[3 * r + k] = 0;
                for (int i = 0; i < 3; ++i) ea[3 * r + k] += er[3 * i + r] * level[3 * i + k];
                const double atTable = -(level[3 * k] * held[0] + level[3 * k + 1] * held[1] + level[3 * k + 2] * held[2]);
                eyeT[e][r] += er[3 * k + r] * (atTable + f.unitsPerMetre * (f.table[k] - ep[k]));
            }
        }
        for (int r = 0; r < 3; ++r)
            for (int c = 0; c < 4; ++c) {
                double v = c == 3 ? eyeT[e][r] : 0.0;
                for (int i = 0; i < 3; ++i) v += ea[3 * r + i] * double(view[4 * i + c]);
                eyeOut[e][4 * r + c] = float(v);
                if (!std::isfinite(eyeOut[e][4 * r + c])) eyesOk = false;
            }
    }
    {
        // Two Views in one frame (headset tests 25-26: the block draws of a frame carried a View 3 to 12
        // units off the rest's whenever things moved, and matched it exactly when all was still). The game
        // works out more than one camera a frame; here the first one's game View and driven View are kept
        // and a later, different one is logged with what differs. CT_VR_ONE_VIEW=1 gives every camera of a
        // frame the first one's driven View, as long as its own game View is close to the first's.
        struct First { unsigned long long frame = ~0ull; unsigned camera = 0; float game[12]{}, driven[12]{}; };
        static First first;
        static const bool oneView = [] { const char* e = std::getenv("CT_VR_ONE_VIEW"); return e && e[0] == '1'; }();
        static int logs = 0;
        if (first.frame != g_gameFrames) {
            first.frame = g_gameFrames;
            first.camera = camera;
            std::memcpy(first.game, view, sizeof first.game);
            std::memcpy(first.driven, out, sizeof first.driven);
        } else if (std::memcmp(first.driven, out, sizeof out)) {
            double turn = 0, move = 0, drivenOff = 0;
            for (int k = 0; k < 3; ++k) turn += double(view[8 + k]) * first.game[8 + k];
            for (int r = 0; r < 3; ++r) {
                move = std::fmax(move, std::fabs(double(view[4 * r + 3]) - first.game[4 * r + 3]));
                drivenOff = std::fmax(drivenOff, std::fabs(double(out[4 * r + 3]) - first.driven[4 * r + 3]));
            }
            const double degrees_ = std::acos(std::fmin(1.0, std::fmax(-1.0, turn))) * 57.29578;
            if (drivenOff > 0.5 && logs < 60) {
                ++logs;
                vr_logf("[ct vr] two Views in game frame %llu: camera %08X against the frame's first %08X: game Views %.3f degrees and %.1f units apart, "
                    "driven Views %.1f units apart%s", g_gameFrames, camera, first.camera, degrees_, move, drivenOff,
                    oneView && degrees_ < 3.0 ? "; given the first one's" : "");
            }
            if (oneView && degrees_ < 3.0) std::memcpy(out, first.driven, sizeof out);
        }
    }
    ++g_countUpdates;
    // the game works the same camera out many times a frame: the same View is one entry
    if (g_lastHeadSet) {
        if (!std::memcmp(g_lastHeadView, out, sizeof out)) {
            std::memcpy(view, out, sizeof out);
            if (mode == 2 && lens && f.eye[0].tanRight > 0) {
                lens[0] = float(1.1 * std::fmax(f.eye[0].tanRight, -f.eye[0].tanLeft));
                lens[1] = float(1.1 * std::fmax(f.eye[0].tanUp, -f.eye[0].tanDown));
                return 3;
            }
            return 1;
        }
    }
    ++g_countViews;
    Driven& d = g_drivenRing[g_drivenSerial % 32];
    d.serial = ++g_drivenSerial;
    d.eye = -1;
    std::memcpy(d.view, out, sizeof out);
    d.views = g_gameViews;
    d.frame = f;
    d.frame.serial = d.serial;
    std::memcpy(d.frame.headRot, rot, sizeof rot);
    std::memcpy(d.frame.headPos, head, sizeof head);
    for (int r = 0; r < 3; ++r) d.frame.gameCamera[r] = t[r];
    d.frame.gameLens[0] = lens ? double(lens[0]) : 0.0;
    d.frame.gameLens[1] = lens ? double(lens[1]) : 0.0;
    {
        double away = 0;
        for (int k = 0; k < 3; ++k) away += (f.table[k] - head[k]) * (f.table[k] - head[k]);
        d.frame.focus = std::sqrt(away) * f.unitsPerMetre;
    }
    std::memcpy(g_lastHeadView, out, sizeof out);
    g_lastHeadSet = true;
    g_eyeViews.valid = false;
    if (eyesOk) {
        // plan B: each eye's View is in the list as a frame whose two eyes are both that eye, so the
        // render thread treats a picture the game draws with it as the F6 capture's own-eye pictures
        for (int e = 0; e < 2; ++e) {
            Driven& de = g_drivenRing[g_drivenSerial % 32];
            de.serial = ++g_drivenSerial;
            de.eye = e;  // s12t
            std::memcpy(de.view, eyeOut[e], sizeof de.view);
            de.views = g_gameViews;
            // Both eyes of this frame are this eye (as in the F6 own-eye pictures): whatever eye a draw is
            // taken for, nothing is moved. Build 2d kept the two real eyes here, so that a draw of the other
            // eye still carrying this View (the block and brick draws lag one scene draw) would be moved
            // across. Its F7 pictures (planb2d) show what that did: the right eye's lamp light blown up into a
            // yellow glow over the tower, the left eye clean. Light data of the right eye's own picture was
            // moved as well, in the stretch before the renderer had seen the right eye's View. Reverted; the
            // lagging draws need a fix that touches only them.
            de.frame = f;
            de.frame.eye[0] = de.frame.eye[1] = f.eye[e];
            // The picture's lens is the game's own (lens: 1 / tan of its half angles, as the camera holds it):
            // both eyes of this frame get exactly that frustum and the headset is told the same, so nothing
            // of the scene has to be re-targeted at all. Until now the eye's (narrower) lens was put on every
            // draw afterwards; draws that step missed kept the game's lens, and the game narrows the left
            // eye's scene buffers to 1128 pixels at times, which that step does not take for the screen: the
            // left eye then had its geometry with one lens and its lights, shadows and coins with the other
            // (headset runs of 2026-12-05, planb2c/planb2d logs: yellow spot, doubles, the left eye jumping).
            if (lens && lens[0] > 0.05f && lens[1] > 0.05f) {
                const double across = 1.0 / double(lens[0]), up = 1.0 / double(lens[1]);
                for (CtVrEye& y : de.frame.eye) {
                    y.tanLeft = -across;
                    y.tanRight = across;
                    y.tanUp = up;
                    y.tanDown = -up;
                }
                for (EyeView& v : de.views.eye) {
                    v.fov.angleLeft = -float(std::atan(across));
                    v.fov.angleRight = float(std::atan(across));
                    v.fov.angleUp = float(std::atan(up));
                    v.fov.angleDown = -float(std::atan(up));
                }
            }
            de.frame.serial = de.serial;
            std::memcpy(de.frame.headRot, f.eye[e].rot, sizeof de.frame.headRot);
            std::memcpy(de.frame.headPos, f.eye[e].pos, sizeof de.frame.headPos);
            double away = 0;
            for (int k = 0; k < 3; ++k) {
                de.frame.gameCamera[k] = eyeT[e][k];
                away += (f.table[k] - f.eye[e].pos[k]) * (f.table[k] - f.eye[e].pos[k]);
            }
            de.frame.gameLens[0] = lens ? double(lens[0]) : 0.0;
            de.frame.gameLens[1] = lens ? double(lens[1]) : 0.0;
            de.frame.focus = std::sqrt(away) * f.unitsPerMetre;
            std::memcpy(g_eyeViews.eye[e], eyeOut[e], sizeof g_eyeViews.eye[e]);
        }
        std::memcpy(g_eyeViews.head, out, sizeof out);
        g_eyeViews.valid = true;
    }
    std::memcpy(view, out, sizeof out);
    int result = 1;
    if (mode == 2 && lens) {
        // the headset's frustum and a tenth more: the game culls with its lens, and each eye stands a
        // little to the side of the head's middle
        const double across = 1.1 * std::fmax(f.eye[0].tanRight, -f.eye[0].tanLeft);
        const double up = 1.1 * std::fmax(f.eye[0].tanUp, -f.eye[0].tanDown);
        if (across > 0.1 && up > 0.1) {
            lens[0] = float(across);  // tangents of the half angles the game should use
            lens[1] = float(up);
            result = 3;
        }
    }
    static bool logged = false;
    if (!logged) {
        logged = true;
        vr_logf("[ct vr] driving the game's camera from the headset (%s; the course %s)",
            mode == 2 ? "the head's own view and lens" : "the head's place, looking at the table",
            g_fixedCourse ? "stays fixed on the table" : "follows the game camera's target (CT_VR_FOLLOW=1)");
    }
    return result;
}

// ct_frame.cpp, the game thread, plan B: the two eyes' Views for the camera whose driven View is head12.
bool ct_xr_eye_views(const float* head12, float* left12, float* right12) {
    std::lock_guard<std::mutex> lock(g_drivenMutex);
    if (!g.running || !g_eyeViews.valid || std::memcmp(g_eyeViews.head, head12, sizeof g_eyeViews.head)) return false;
    std::memcpy(left12, g_eyeViews.eye[0], sizeof g_eyeViews.eye[0]);
    std::memcpy(right12, g_eyeViews.eye[1], sizeof g_eyeViews.eye[1]);
    return true;
}

void ct_xr_frame_begin() {
    if (!g.instance) return;
    if (const int left = g_burst.load(); left > 0) {
        --g_burst;
        const char* dir = std::getenv("WWHD_SCREENSHOT_DIR");
        ct_stereo_trace(121 - left, dir);  // what every matrix of this frame is taken for (trace.txt)
        screenshot::request();  // the frame about to be drawn
    } else if (left == 0) {
        g_burst = -1;
        ct_stereo_trace(0, nullptr);
    }
    ViewSet v;
    CtVrFrame frame;
    if (!current_frame(v, frame)) {
        if (g.eyesSet) ct_stereo_set_eyes(nullptr);
        g.eyesSet = false;
        g.drawing.valid = false;
        return;
    }
    ct_stereo_set_eyes(&frame);
    g.eyesSet = true;
    g.drawing = v;
}

// backend.cpp quit_game, before the process ends: stop the frame loop and close the session while the
// renderer's Vulkan device still exists.
void ct_xr_shutdown() {
    if (!g.instance) return;
    g.stop = true;
    if (g.thread.joinable()) g.thread.join();
    CtXrSite queue(CtXrSite::Both, "queue lock wait: shutdown", "queue lock held: shutdown",
                   "xr mutex wait: shutdown", "xr mutex held: shutdown");
    for (auto& sc : g.swapchain)
        if (sc) xrDestroySwapchain(sc);
    if (xrq::on) {  // s11g: the ordering objects (the session still exists; the XR batch, if any, only waits for the already signalled semaphore)
        using namespace gfxvk;
        if (xrq::pending) vkWaitForFences(R.device, 1, &xrq::fence, VK_TRUE, 2000000000ull);
        xrq::pending = false;
        if (xrq::fence) vkDestroyFence(R.device, xrq::fence, nullptr);
        if (xrq::sem) vkDestroySemaphore(R.device, xrq::sem, nullptr);
        xrq::fence = VK_NULL_HANDLE;
        xrq::sem = VK_NULL_HANDLE;
    }
    if (g_floorSpace) {
        xrDestroySpace(g_floorSpace);
        g_floorSpace = XR_NULL_HANDLE;
    }
    if (g.local) xrDestroySpace(g.local);
    if (g.session) xrDestroySession(g.session);
    xrDestroyInstance(g.instance);
    g.local = XR_NULL_HANDLE;
    g.session = XR_NULL_HANDLE;
    g.instance = XR_NULL_HANDLE;
    vr_logf("[ct vr] VR session closed");
    ctwd::stop();
}

// vulkan/surfaces.cpp latch_aspect (render thread, frame boundary): the shape of the game's screen-sized
// render targets. With head tracking each eye's picture covers the eye's frustum, about as tall as it is
// wide; in the game's 16:9 targets its pixels were 1.8 times taller than wide, so everything the game
// does in pixels (bloom, glare, blur) came out stretched upwards and the picture was coarse up and down
// (headset test 5). The game still believes in 16:9: only the images change shape. 0: no opinion.
namespace gfxvk {
float ct_xr_frame_aspect() {
    if (!g.instance || !g.running || !g.drawing.valid || env_off("CT_VR_EYE_SHAPE")) return 0.0f;
    const XrFovf& f = g.drawing.eye[0].fov;
    const float across = std::tan(f.angleRight) - std::tan(f.angleLeft), up = std::tan(f.angleUp) - std::tan(f.angleDown);
    const float shape = up > 0 ? across / up : 0.0f;
    return shape > 0.5f && shape < 1.7f ? shape : 0.0f;
}
}  // namespace gfxvk

// hle/system_stubs.cpp VPADRead (game thread), the GamePad as the game is about to see it. In the headset
// the right stick's up/down belongs to the player's size controls, not to the game camera's tilt (which
// swings the model's ground under a seated player); pressed in, the whole stick does. Left/right still
// turns the game camera, and with it the model.
void ct_xr_pad(uint32_t* buttons, float* rx, float* ry) {
    if (!g.running) {
        g_stickY = 0.0f;
        g_stickPressed = false;
        g_curOn = false;  // s11o
        g_curDown = false;
        if (g_fpOn.load()) fp_leave("VR is not running");
        if (g_cartOn.exchange(false)) LOG("[ct cart] camera off: VR is not running");
        return;
    }
    const bool pressed = (*buttons & 0x00040000u) != 0;  // input.h kStickL: the left stick pressed in
    static bool told = false;
    if (!told) {
        told = true;
        LOG("[ct follow] CT_VR_TOAD_FOLLOW %s (follow starts %s; L3 tap toggles; dead zone %.0f units, time constant %.2f s); "
            "[ct height] CT_VR_PAD_HEIGHT %s (R1 raise view / course down, L1 lower view / course up, 0.3 m/s; offset %+.2f m)",
            g_followAllowed ? "on" : "off", g_followOn.load() ? "on" : "off", g_followDead, g_followTau, g_padHeight ? "on" : "off",
            g_heightOffset.load());
        LOG("[ct follow] height follow %s (CT_VR_FOLLOW_HEIGHT; time constant %.2f s, dead zone %.0f units)",
            g_followHeight.load() ? "on" : "off", g_followHeightTau, g_followHeightDead);
        LOG("[ct fp] CT_VR_FP %s (L2 toggles first person in a course; L1/R1 there = eye down/up (30..200, kept in save/ct_vr_fp.txt); Toad's eye %.0f units, player's eye %.2f m if no floor space, "
            "units override %.1f, smoothing %.2f, forward %.0f units)",
            g_fpAllowed ? "on" : "off", g_fpEye.load(), g_fpPlayerEye, g_fpUnitsEnv, g_fpSmooth, g_fpForward);
        LOG("[ct cart] CT_VR_CART_CAM %s%s (the mine-cart ride: the eye at the game camera, world yaw follows its heading, tau %.2f s; right stick left/right turns "
            "%.0f deg/s, up/down size off; L1/R1 = eye height; FP (L2) overrides)", g_cartMode ? "path" : "off", g_cartChaseAsked ? " ('chase' asked: not written)" : "",
            g_cartYawTau, g_cartStickSpeed);
        LOG("[ct touch] CT_VR_TOUCH_CURSOR %s (hold ZR: right stick moves the cursor, the pad's bottom button or L1 = touch; speed %.2f picture widths/s, "
            "cursor drawn %.1f m in front of the head; recentre at each ZR press %s; head follow %.2f)", g_touchCursor ? "on" : "off", g_touchSpeed,
            g_touchDepth, g_touchRecentre ? "on" : "off", g_touchFollow);
    }
    {  // s11o: hold ZR (kZR 0x40) = cursor mode: the right stick moves the cursor, the touch button (A) held = touch. The game sees none of the three.
        static bool wasOn = false, wasDown = false;
        static uint32_t abit = 0x4000u;
        static int lines = 0;
        static bool havePrev = false;  // s11q: head baseline for the damping
        static double prevYaw = 0.0, prevPitch = 0.0;
        static auto last = std::chrono::steady_clock::now();
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::fmin(std::chrono::duration<double>(now - last).count(), 0.05);
        last = now;
        if (g_touchCursor && (*buttons & 0x40u) != 0) {
            if (!wasOn) {
                abit = touch_button_bit();
                havePrev = false;
                if (g_touchRecentre) {
                    g_curU = 0.5f;
                    g_curV = 0.5f;
                }
                if (lines < 200) {
                    ++lines;
                    LOG("[ct touch] cursor mode ON (cursor at %.2f, %.2f; touch button VPAD bit 0x%04X)", g_curU.load(), g_curV.load(), abit);
                }
            }
            const bool a = (*buttons & (abit | 0x20u)) != 0;  // s11q: the bottom button or L1
            {   // s11q: the cursor goes with only part (CT_VR_TOUCH_HEADFOLLOW) of a head turn: shift it back by the rest, in view 0's picture units
                double yaw, pitch, tw, th;
                if (head_view0(&yaw, &pitch, &tw, &th)) {
                    if (havePrev) {
                        double dy = yaw - prevYaw;
                        if (dy > 3.14159265358979) dy -= 6.28318530717959;
                        if (dy < -3.14159265358979) dy += 6.28318530717959;
                        const double dp = pitch - prevPitch;
                        if (std::fabs(dy) < 1.0 && std::fabs(dp) < 1.0) {
                            const double k = 1.0 - g_touchFollow;
                            g_curU = float(std::fmin(1.0, std::fmax(0.0, double(g_curU.load()) + k * std::tan(dy) / tw)));
                            g_curV = float(std::fmin(1.0, std::fmax(0.0, double(g_curV.load()) + k * std::tan(dp) / th)));
                        }
                    }
                    prevYaw = yaw;
                    prevPitch = pitch;
                    havePrev = true;
                } else {
                    havePrev = false;
                }
            }
            auto dead = [](float x) {
                const float m = std::fabs(x);
                return m < 0.15f ? 0.0f : std::copysign((m - 0.15f) / 0.85f, x);
            };
            g_curU = float(std::fmin(1.0, std::fmax(0.0, double(g_curU.load()) + dead(*rx) * g_touchSpeed * dt)));
            g_curV = float(std::fmin(1.0, std::fmax(0.0, double(g_curV.load()) - dead(*ry) * g_touchSpeed * dt)));
            *buttons &= ~(0x40u | 0x20u | abit);  // s11q: L1 too: it is the touch now, not the eye/height button
            *rx = 0.0f;
            *ry = 0.0f;
            g_curOn = true;
            g_curDown = a;
            if (a != wasDown && lines < 200) {
                ++lines;
                LOG("[ct touch] touch %s at %.3f, %.3f", a ? "DOWN" : "UP", g_curU.load(), g_curV.load());
            }
            wasDown = a;
            wasOn = true;
        } else {
            if (wasOn && lines < 200) {
                ++lines;
                if (wasDown) LOG("[ct touch] touch UP at %.3f, %.3f (cursor mode ended)", g_curU.load(), g_curV.load());
                LOG("[ct touch] cursor mode OFF");
            }
            wasOn = wasDown = false;
            havePrev = false;
            g_curOn = false;
            g_curDown = false;
        }
    }
    {  // s10d: L3 pressed and released without the right stick moving toggles the follow; with the stick it adjusts the reach as before
        static bool was = false, moved = false;
        if (pressed && !was) moved = false;
        if (pressed && (std::fabs(*rx) > 0.25f || std::fabs(*ry) > 0.25f)) moved = true;
        if (!pressed && was && g_followAllowed && !moved) {
            const bool on = !g_followOn.load();
            g_followOn = on;
            LOG("[ct follow] %s", on ? "on" : "off");
        }
        was = pressed;
    }
    {  // s11n: L2 (kZL 0x80) toggles first person (rising edge); the game does not see it while a course is shown
        static bool was = false;
        if (g_fpAllowed && g_showingCourse.load()) {
            const bool zl = (*buttons & 0x80u) != 0;
            if (zl && !was) {
                if (g_fpOn.load()) fp_leave("L2 pressed");
                else fp_enter();
            }
            was = zl;
            *buttons &= ~0x80u;
        } else {
            was = false;
        }
        fp_tick();
    }
    {  // s10d/s11n: R1 (kR 0x10) raises the viewpoint (the course goes down), L1 (kL 0x20) lowers it (the course goes up) while held; the game does not see them (only while the course is shown). The saved offset is the course's.
        static auto last = std::chrono::steady_clock::now();
        static bool changing = false, eyeChanging = false;
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::fmin(std::chrono::duration<double>(now - last).count(), 0.05);
        last = now;
        int dir = 0, eyeDir = 0;
        if (g_padHeight && g_showingCourse) {
            dir = ((*buttons & 0x20u) ? 1 : 0) - ((*buttons & 0x10u) ? 1 : 0);
            *buttons &= ~0x30u;
            if (g_fpOn.load() || g_cartOn.load()) {  // s12j: and in the cart camera; s11q: in first person L1/R1 set Toad's eye height instead (R1 up, L1 down); the course height is left alone
                eyeDir = -dir;
                dir = 0;
            }
        }
        if (eyeDir) {
            fp_eye_change(eyeDir * 40.0 * dt);
            eyeChanging = true;
        } else if (eyeChanging) {
            eyeChanging = false;
            LOG("[ct fp] Toad's eye height %.1f units", g_fpEye.load());
            fp_eye_save();
        }
        if (dir) {
            g_heightOffset = std::fmin(std::fmax(g_heightOffset.load() + dir * 0.3 * dt, -1.5), 1.5);
            changing = true;
        } else if (changing) {
            changing = false;
            LOG("[ct height] %+.2f m", g_heightOffset.load());
            save_scale();
        }
    }
    g_stickY = *ry;
    g_stickPressed = pressed;
    if (g_cartOn.load(std::memory_order_relaxed)) {  // s12j: the cart camera takes the right stick's X (the game does not see it) and the size control is off
        const float m = std::fabs(*rx);
        g_cartStick = m < 0.2f ? 0.0f : std::copysign(std::fmin(1.0f, (m - 0.2f) / 0.8f), *rx);
        *rx = 0.0f;
        g_stickY = 0.0f;
        g_stickPressed = false;
    } else {
        g_cartStick = 0.0f;
    }
    // s12p: first person in the mine cart: the game camera does not follow the stick there, so the stick turns the view directly (below)
    const bool cartFp = g_fpOn.load() && !g_cartOn.load(std::memory_order_relaxed) && ct_truck_active();
    float cartFpStick = 0.0f;
    if (cartFp) {
        const float m = std::fabs(*rx);
        cartFpStick = m < 0.2f ? 0.0f : std::copysign(std::fmin(1.0f, (m - 0.2f) / 0.8f), *rx);
        *rx = 0.0f;
    }
    *ry = 0;
    if (pressed) *rx = 0;
    {  // s12n: first person: the right stick's X reaches the game camera (above); the camera hook turns the view with it, 'toad' also turns Toad
        static auto last = std::chrono::steady_clock::now();
        static auto lastLog = last;
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::fmin(std::chrono::duration<double>(now - last).count(), 0.05);
        last = now;
        const bool active = g_fpTurnMode > 0 && g_fpOn.load() && !g_cartOn.load(std::memory_order_relaxed) && !cartFp;
        static bool cartLogged = false;
        if (!cartFp) {
            cartLogged = false;
        } else {
            if (!cartLogged) {
                cartLogged = true;
                LOG("[ct turn] cart first person: right stick turns the view directly");
            }
            // same sign as the cart camera's stick offset: stick right = the yaw (left positive) goes down; Toad is not turned, the camera-delta add is skipped (g_fpTurnStick = 0)
            if (g_fpTurnMode > 0 && cartFpStick != 0.0f)
                g_fpYawWorld = ct_wrap_pi(g_fpYawWorld.load() - double(cartFpStick) * g_fpTurnSpeed * 3.14159265358979323846 / 180.0 * dt);
        }
        const float s = active ? *rx : 0.0f;
        g_fpTurnStick = s;
        if (active && g_fpTurnMode == 2 && std::fabs(s) > 0.2f) {
            const double m = std::fmin(1.0, (std::fabs(double(s)) - 0.2) / 0.8);
            // stick right = turn right = the facing yaw (atan2(x, z), left positive) goes down; ct_toad_turn rotates the front vector about up by +dLeft
            const double dLeft = -std::copysign(m, double(s)) * g_fpTurnSpeed * dt;
            double yawAfter;
            if (ct_toad_turn(dLeft, &yawAfter) && std::chrono::duration<double>(now - lastLog).count() >= 1.0) {
                lastLog = now;
                g_turnWrote = yawAfter;
                g_turnLogPending = true;
            }
        }
    }
}

// hle/system_stubs.cpp VPADRead (game thread; every read, repeated ones too), after ct_xr_pad. s11o: in cursor mode the touch is the cursor's
// (down while the touch button is held), in the same 0..1 top-left GamePad-picture space the mouse uses; otherwise the mouse's is left alone.
void ct_xr_touch(bool* touch, float* tx, float* ty) {
    if (!g.running || !g_touchCursor || !g_curOn.load()) return;
    *touch = g_curDown.load();
    *tx = g_curU.load();
    *ty = g_curV.load();
}
#endif  // CT_OPENXR
