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
#include "gfx/vulkan/pass.h"      // s13a: the VR menu
#include "gfx/vulkan/present.h"   // s13a: overlay_draw
#include "overlay/overlay.h"        // s13a
#include "overlay/hostui.h"        // s13b
#include "overlay/extensions.h"    // s13c
#include "overlay/widgets.h"       // s13c
#include <functional>
#include <string>
__attribute__((weak)) void ct_frame_set_shake(bool);  // s13c: ct_frame.cpp
__attribute__((weak)) void ct_frame_set_fp_hide(bool);  // s13d: ct_frame.cpp
__attribute__((weak)) void ct_frame_set_tips(bool);  // s13e: ct_frame.cpp
__attribute__((weak)) void ct_frame_set_wipe(bool);
__attribute__((weak)) void ct_frame_set_hud(float, float);
__attribute__((weak)) void ct_frame_set_wide(float);
#include "input.h"                  // s13b: host_controller_values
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
#include "ct_glb.h"                 // s13i: the controller models' GLB reader
// s13j: stb_image for the controller textures (PNG / JPEG; its functions static to this file)
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#endif
#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_NO_STDIO
#define STBI_NO_LINEAR
#define STBI_NO_HDR
#define STBI_MAX_DIMENSIONS 4096
#include "ct_stb_image.h"
#if defined(__clang__) || defined(__GNUC__)
#pragma GCC diagnostic pop
#endif
namespace gfxvk::vk { std::vector<uint32_t> compile_glsl(const std::string& source, bool vertex, std::string* error); }  // s13i: shaders.h itself pulls in the Cemu headers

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
    // s13a the VR menu: its own swapchain (1280x720 sRGB), made with the eye chains; menuShown: a drawn image can be shown as a quad
    XrSwapchain menuChain = XR_NULL_HANDLE;
    std::vector<XrSwapchainImageVulkan2KHR> menuImages;
    std::vector<VkImageView> menuViews;
    VkFormat menuFormat = VK_FORMAT_UNDEFINED;
    bool menuFailed = false;
    std::atomic<bool> menuShown{false};
    std::atomic<unsigned long long> menuFrames{0}, xrFrames{0};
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
const bool g_vrMenu = !env_off("CT_VR_MENU");            // s13a: 0: no Minus tap, no pause, no panel (all as before)
const bool g_menuPanel = !env_off("CT_VR_MENU_PANEL");   // s13a: 0: Minus tap pauses and unpauses, but no panel is drawn or shown
constexpr uint32_t kMenuW = 1280, kMenuH = 720;          // s13a
// s13b: the menu panel's distance in metres (game thread writes, XR frame thread reads), 0.5..4.0
const bool g_menuStick = !env_off("CT_VR_MENU_STICK");   // s13b: 0: the right stick does not move the panel
std::atomic<float> g_menuDist{1.5f};
void menu_dist_load() {  // s13b: once; CT_VR_MENU_DIST, else settings.ini ct_vr_menu_dist, else 1.5
    static std::atomic<bool> done{false};
    if (done.exchange(true)) return;
    float d = 1.5f;
    const char* src = "default";
    std::string v;
    if (const char* e = std::getenv("CT_VR_MENU_DIST"); e && *e) {
        d = float(std::atof(e));
        src = "CT_VR_MENU_DIST";
    } else if (hostui::get("ct_vr_menu_dist", v) && !v.empty()) {
        d = float(std::atof(v.c_str()));
        src = "settings.ini";
    }
    if (!(d >= 0.5f && d <= 4.0f)) { d = 1.5f; src = "default (value out of range)"; }
    g_menuDist.store(d);
    vr_logf("[ct menu] distance %.2f m at start (%s; right stick %s)", d, src, g_menuStick ? "moves it" : "off, CT_VR_MENU_STICK=0");
}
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
std::atomic<double> g_panX{0.0}, g_panZ{0.0};   // s13l: the grab's sideways / forward offset of the table point (reference space, metres; not saved)
double height_offset() { return g_padHeight ? g_heightOffset.load(std::memory_order_relaxed) : 0.0; }
// session 8i: the size every course starts at (the player's own size applies after that); Home goes back to it
std::atomic<double> g_defaultUnits{[] {
    const char* e = std::getenv("CT_VR_UNITS_PER_METRE");
    const double v = e && *e ? std::atof(e) : 0.0;
    return v >= 100.0 && v <= 100000.0 ? v : 1200.0;  // session 8j: 1200 (was 3000)
}()};  // s13c: atomic, the VR menu sets it
std::atomic<double> g_followDead{[] {
    const char* e = std::getenv("CT_VR_FOLLOW_DEAD");
    const double v = e && *e ? std::atof(e) : 30.0;
    return v >= 0.0 && v <= 5000.0 ? v : 30.0;
}()};  // s13c
std::atomic<double> g_followTau{[] {
    const char* e = std::getenv("CT_VR_FOLLOW_TAU");
    const double v = e && *e ? std::atof(e) : 1.0;
    return v >= 0.05 && v <= 60.0 ? v : 1.0;
}()};  // s13c
// s12b: follow mode also follows Captain Toad's height (the anchor's y). g_followHeight can be set at run time (VR options menu).
std::atomic<bool> g_followHeight{!env_off("CT_VR_FOLLOW_HEIGHT")};
std::atomic<double> g_followHeightDead{[] {
    const char* e = std::getenv("CT_VR_FOLLOW_HEIGHT_DEAD");
    const double v = e && *e ? std::atof(e) : 40.0;
    return v >= 0.0 && v <= 5000.0 ? v : 40.0;
}()};  // s13c
std::atomic<double> g_followHeightTau{[] {
    const char* e = std::getenv("CT_VR_FOLLOW_HEIGHT_TAU");
    const double v = e && *e ? std::atof(e) : 1.0;
    return v >= 0.05 && v <= 60.0 ? v : 1.0;
}()};  // s13c
// s13c: 1: a recentre (F8 / headset) glides the course onto Toad instead of jumping; CT_VR_RECENTRE_GLIDE, the VR menu
std::atomic<int> g_recentreGlide{[] { const char* e = std::getenv("CT_VR_RECENTRE_GLIDE"); return e && e[0] == '1' ? 1 : 0; }()};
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
std::atomic<int> g_fpTurnMode{[] {  // s13d: atomic, the VR menu sets it
    const char* e = std::getenv("CT_VR_FP_TURN");
    if (e && e[0] == '0') return 0;
    if (e && !std::strcmp(e, "cam")) return 1;
    return 2;
}()};
std::atomic<double> g_fpTurnSpeed{fp_env("CT_VR_FP_TURN_SPEED", 90.0, 1.0, 720.0)};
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
// s13n: CT_VR_CART_AIM = game (0) | gaze (1, default) | pointer (2); env first, then the ini / VR menu (live). CT_VR_CART_AIM_DIST: the pointer's target distance, game units (default 1500).
std::atomic<int> g_cartAimMode{[] {
    const char* e = std::getenv("CT_VR_CART_AIM");
    if (!e || !*e) return 1;
    if (!std::strcmp(e, "game") || e[0] == '0') return 0;
    if (!std::strcmp(e, "pointer") || e[0] == '2') return 2;
    return 1;
}()};
std::atomic<bool> g_cartPtrRide{false};   // s13n: game thread (ct_xr_pad): the ride is on, in FP or the cart camera, and the mode is pointer
std::atomic<float> g_frameRt{0.0f};       // s13n: the Frame's right trigger before the laser takes it (XR thread)
std::atomic<float> g_cartStick{0.0f};  // the right stick's X after the dead zone, -1..1 (right positive); ct_xr_pad
FpState g_cartFp;                       // g_fpMutex: units (per metre), playerEye, table as first person has them
std::atomic<double> g_headFloorY{-1.0};  // frame loop: the eyes' height above the floor space's floor, -1 = unknown
XrSpace g_floorSpace = XR_NULL_HANDLE;
void fp_leave(const char* why);

// s11o: touch cursor (Xbox-style pad). Hold ZR: the right stick moves a cursor over the GamePad picture, the pad's "A" held is a touch.
// CT_VR_TOUCH_CURSOR=0: off. CT_VR_TOUCH_SPEED: picture widths per second at full stick (default 1/1.2). CT_VR_TOUCH_DEPTH: metres in front
// of the head at which the cursor is drawn (default 1.5). CT_VR_TOUCH_BUTTON=<hex VPAD bit>: the touch button (default: the one the
// controls mapping gives the pad's bottom button, by default VPAD B 0x4000).
std::atomic<bool> g_touchCursor{!env_off("CT_VR_TOUCH_CURSOR")};  // s13e: atomic, the VR menu sets it
std::atomic<double> g_touchSpeed{fp_env("CT_VR_TOUCH_SPEED", 1.0 / 1.2, 0.05, 10.0)};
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
        g_unitsPerMetre = g_defaultUnits.load();  // s10d: the same as each course starts at (was 3000)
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

// ---- s13f: the Steam Frame controllers as a pad (OpenXR actions -> one virtual device in input_sdl.cpp update(), ct_xr_virtual_pad)
bool g_xrpadOn = false;         // CT_VR_XRPAD (default 1)
bool g_xrpadLog = true;         // CT_VR_XRPAD_LOG (default 1)
bool g_xrpadCursor = false;      // s13k: CT_VR_XRPAD_CURSOR (default 0): 1 = the Frame trigger may start the R2 cursor
std::atomic<float> g_sdlRt{0.0f};  // s13k: the SDL pads' RT (input_sdl.cpp, present thread)
bool g_xrpadExt = false;        // XR_VALVE_frame_controller_interaction was offered and enabled
std::atomic<bool> g_xrFocused{false};
struct XrPadAct { const char* id; XrActionType type; int pad; XrAction h; };  // pad: input_map index, -1: log only
enum { kLS = 100, kRS = 101 };  // vec2 actions (pad = -1, handled apart)
XrPadAct g_pa[] = {
    {"a", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadA, XR_NULL_HANDLE},
    {"b", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadB, XR_NULL_HANDLE},
    {"x", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadX, XR_NULL_HANDLE},
    {"y", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadY, XR_NULL_HANDLE},
    {"lb", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadLB, XR_NULL_HANDLE},
    {"rb", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadRB, XR_NULL_HANDLE},
    {"l3", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadL3, XR_NULL_HANDLE},
    {"r3", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadR3, XR_NULL_HANDLE},
    {"menu", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadMenu, XR_NULL_HANDLE},
    {"view", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadOptions, XR_NULL_HANDLE},
    {"dup", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadDUp, XR_NULL_HANDLE},
    {"ddown", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadDDown, XR_NULL_HANDLE},
    {"dleft", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadDLeft, XR_NULL_HANDLE},
    {"dright", XR_ACTION_TYPE_BOOLEAN_INPUT, input_map::kPadDRight, XR_NULL_HANDLE},
    {"lt", XR_ACTION_TYPE_FLOAT_INPUT, input_map::kPadLT, XR_NULL_HANDLE},
    {"rt", XR_ACTION_TYPE_FLOAT_INPUT, input_map::kPadRT, XR_NULL_HANDLE},
    {"lgrip", XR_ACTION_TYPE_FLOAT_INPUT, -1, XR_NULL_HANDLE},
    {"rgrip", XR_ACTION_TYPE_FLOAT_INPUT, -1, XR_NULL_HANDLE},
    {"lstick", XR_ACTION_TYPE_VECTOR2F_INPUT, kLS, XR_NULL_HANDLE},
    {"rstick", XR_ACTION_TYPE_VECTOR2F_INPUT, kRS, XR_NULL_HANDLE},
};
constexpr int kPadActs = int(sizeof(g_pa) / sizeof(g_pa[0]));
XrActionSet g_padSet = XR_NULL_HANDLE;
bool g_padReady = false;
XrPath g_handPath[2]{XR_NULL_PATH, XR_NULL_PATH};
// the snapshot the XR thread writes and input::update (present loop thread) reads
struct PadShared {
    std::mutex m;
    float cur[input_map::kPadCount] = {};
    bool pend[input_map::kPadCount] = {};   // pressed (>0.5) at some sync since the last read: a tap shorter than one read is not lost
    std::chrono::steady_clock::time_point stamp{};
    bool live = false;
} g_padShared;
float g_padGrip[2] = {0, 0};   // XR thread only (log)
bool g_padDown[input_map::kPadCount + 2] = {};  // XR thread only (log): the last logged state per pad index, +2 for the grips

// ---- s13g: the laser pointer (right grip shows it, right trigger touches). CT_VR_LASER (default 1; 0: no aim action).
std::atomic<bool> g_laserOn{true};   // s13h: live (VR tab); CT_VR_LASER=0 also keeps the aim actions away
std::atomic<bool> g_laserBeam{[] { const char* e = std::getenv("CT_VR_LASER_BEAM"); return !(e && e[0] == '0'); }()};   // s13h
std::atomic<int> g_laserHand{1};      // s13h: 1 right, 0 left
XrAction g_aimAct = XR_NULL_HANDLE, g_aimActL = XR_NULL_HANDLE;
XrSpace g_aimSpace = XR_NULL_HANDLE, g_aimSpaceL = XR_NULL_HANDLE;
struct LaserPose { bool valid = false; XrPosef pose{{0, 0, 0, 1}, {0, 0, 0}}; } g_laserPose;   // under g.poseMutex (XR thread writes)
struct LaserOut { bool vis = false; double X[3]{}; bool beam = false; double S[3]{}, buv[4]{}; } g_laserOut;   // s13h: beam start S, its view-0 picture ends buv
//                             // under g.poseMutex: the dot point X, g.local metres
std::atomic<bool> g_lasVis{false};    // pointer shows and X projects into view 0's picture (render + game thread read)
std::atomic<bool> g_lasDown{false};   // the trigger touches (inside the picture)
std::atomic<float> g_lasU{0.5f}, g_lasV{0.5f};
bool g_lasShow = false, g_lasRtHold = false, g_lasTrig = false, g_lasArmed = false;   // XR thread only
int g_lasPoseState = -1;
bool laser_compute(const XrPosef& aim, double* X, double* uv, double* dist, bool* hitPlane, double* S, bool* beamOk, double* buv, double fixedS = -1.0);   // defined after current_frame; s13n: fixedS > 0 = the dot at that distance (no plane)
struct CartAimPose { bool valid = false; XrPosef pose{{0, 0, 0, 1}, {0, 0, 0}}; std::chrono::steady_clock::time_point stamp{}; } g_cartAimPose;   // s13n: under g.poseMutex (XR thread writes), the right aim pose in g.local

// ---- s13l: "hold the level": both grips grab the course. CT_VR_GRAB (default 1; 0: grips as in s13k).
// Maths: a course point d game units from the anchor shows at  table + M d / upm  (reference space, M the view rotation). The point under the start
// midpoint m0 (table0, upm0) must stay under the current midpoint m1:  m1 = table1 + (upm0/upm1) (m0 - table0)  =>  table1 = m1 - s (m0 - table0),
// s = upm0/upm1 = curDist/startDist (upm1 = upm0 startDist/curDist). table = (pan x, -reach*layout.y + height, -reach*layout.x + pan z).
// Twist: the left->right hand vector's turn about the vertical (counter-clockwise from above positive) -> right stick X.
const bool g_grabAllowed = !env_off("CT_VR_GRAB");
double grab_env(const char* n, double d) { const char* e = std::getenv(n); return e && *e ? std::atof(e) : d; }
struct GrabS {
    bool on = false, refused = false, logged = false;
    double hand0[2][3]{}, mid0[3]{}, d0 = 0, upm0 = 0, hgt0 = 0, panx0 = 0, panz0 = 0, psi0 = 0, ref0[4]{};
    std::chrono::steady_clock::time_point t0{}, lastLog{};
} g_gr;
void grab_end(const char* why) {   // XR thread
    if (!g_gr.on) return;
    g_gr.on = false;
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - g_gr.t0).count();
    vr_logf("[ct grab] end (%s): upm %.0f, height %+.2f m, pan %+.2f, %+.2f m, %.1f s", why, g_unitsPerMetre.load(), g_heightOffset.load(), g_panX.load(), g_panZ.load(), secs);
    save_scale();
}
// returns true while grabbing (the caller hides the pointer); v: the virtual pad (right stick X is added)
bool grab_step(const float* grip, float* v, XrTime t) {
    if (!g_grabAllowed) return false;
    const bool both = g_gr.on ? (grip[0] > 0.4f && grip[1] > 0.4f) : (grip[0] > 0.5f && grip[1] > 0.5f);
    if (!both) { grab_end("grip released"); g_gr.refused = false; return false; }
    const bool fp = g_fpOn.load() || g_cartOn.load(), menu = overlay::is_open();
    if (fp || menu || !g_padHeight || !g_aimSpace || !g_aimSpaceL) {
        if (g_gr.on) { grab_end(fp ? "first person / cart" : menu ? "VR menu opened" : "unavailable"); g_gr.refused = true; }
        else if (!g_gr.refused) { g_gr.refused = true; vr_logf("[ct grab] refused: %s", fp ? "not in first person / the mine cart" : menu ? "the VR menu is open" : !g_padHeight ? "CT_VR_PAD_HEIGHT=0" : "no aim spaces (CT_VR_LASER=0)"); }
        return false;
    }
    if (g_gr.refused && !g_gr.on) g_gr.refused = false;
    double sn, cs, rp[3];
    { std::lock_guard<std::mutex> l(g.poseMutex); sn = g.refSin; cs = g.refCos; for (int i = 0; i < 3; ++i) rp[i] = g.refPos[i]; }
    double h[2][3];
    for (int i = 0; i < 2; ++i) {
        XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
        const XrResult r = xrLocateSpace(i ? g_aimSpace : g_aimSpaceL, g.local, t, &loc);
        const XrSpaceLocationFlags need = XR_SPACE_LOCATION_POSITION_VALID_BIT;
        if (XR_FAILED(r) || (loc.locationFlags & need) != need) { grab_end("hand pose lost"); return g_gr.on; }
        const double d[3] = {loc.pose.position.x - rp[0], loc.pose.position.y - rp[1], loc.pose.position.z - rp[2]};
        h[i][0] = cs * d[0] - sn * d[2]; h[i][1] = d[1]; h[i][2] = sn * d[0] + cs * d[2];
    }
    const double mid[3] = {0.5 * (h[0][0] + h[1][0]), 0.5 * (h[0][1] + h[1][1]), 0.5 * (h[0][2] + h[1][2])};
    const double w[3] = {h[1][0] - h[0][0], h[1][1] - h[0][1], h[1][2] - h[0][2]};
    const double dist = std::sqrt(w[0] * w[0] + w[1] * w[1] + w[2] * w[2]);
    const double psi = std::atan2(-w[2], w[0]);
    const auto now = std::chrono::steady_clock::now();
    if (!g_gr.on) {
        g_gr.on = true; g_gr.t0 = g_gr.lastLog = now;
        for (int i = 0; i < 2; ++i) for (int k = 0; k < 3; ++k) g_gr.hand0[i][k] = h[i][k];
        for (int k = 0; k < 3; ++k) g_gr.mid0[k] = mid[k];
        g_gr.d0 = dist; g_gr.upm0 = g_unitsPerMetre.load(); g_gr.hgt0 = g_heightOffset.load();
        g_gr.panx0 = g_panX.load(); g_gr.panz0 = g_panZ.load(); g_gr.psi0 = psi;
        g_gr.ref0[0] = sn; g_gr.ref0[1] = cs; g_gr.ref0[2] = rp[0]; g_gr.ref0[3] = rp[2];
        vr_logf("[ct grab] start: left (%.2f %.2f %.2f) right (%.2f %.2f %.2f) m, distance %.3f m, upm %.0f, height %+.2f m, pan %+.2f, %+.2f m",
            h[0][0], h[0][1], h[0][2], h[1][0], h[1][1], h[1][2], dist, g_gr.upm0, g_gr.hgt0, g_gr.panx0, g_gr.panz0);
        return true;
    }
    if (std::fabs(sn - g_gr.ref0[0]) > 1e-9 || std::fabs(cs - g_gr.ref0[1]) > 1e-9 || std::fabs(rp[0] - g_gr.ref0[2]) > 1e-9 || std::fabs(rp[2] - g_gr.ref0[3]) > 1e-9) {
        grab_end("view recentred"); g_gr.refused = true; return false;
    }
    // resize about the midpoint, 2 cm dead zone (the distance change counts from the edge of it: no jump)
    double deff = dist;
    const double dd = dist - g_gr.d0;
    if (std::fabs(dd) < 0.02) deff = g_gr.d0; else deff = g_gr.d0 + (dd > 0 ? dd - 0.02 : dd + 0.02);
    double upm1 = g_gr.upm0;
    if (g_gr.d0 > 0.05 && deff > 0.02) upm1 = g_gr.upm0 * g_gr.d0 / deff;
    upm1 = std::fmin(std::fmax(upm1, 100.0), 100000.0);
    const double s = g_gr.upm0 / upm1;
    const double reach = g_reach.load();
    const double by = -g_layout.table[1] * reach, bz = -g_layout.table[0] * reach;
    const double hgt = std::fmin(std::fmax(mid[1] - s * (g_gr.mid0[1] - by - g_gr.hgt0) - by, -1.5), 1.5);
    const double px = std::fmin(std::fmax(mid[0] - s * (g_gr.mid0[0] - g_gr.panx0), -3.0), 3.0);
    const double pz = std::fmin(std::fmax(mid[2] - s * (g_gr.mid0[2] - bz - g_gr.panz0) - bz, -3.0), 3.0);
    g_unitsPerMetre = upm1; g_heightOffset = hgt; g_panX = px; g_panZ = pz;
    // twist -> right stick X
    double dpsi = std::atan2(std::sin(psi - g_gr.psi0), std::cos(psi - g_gr.psi0));
    const double deg = dpsi * 180.0 / 3.14159265358979;
    static const double dead = grab_env("CT_VR_GRAB_TWIST_DEAD", 10.0), full = std::fmax(grab_env("CT_VR_GRAB_TWIST_FULL", 30.0), 1.0);
    static const double sgn = grab_env("CT_VR_GRAB_TWIST_SIGN", -1.0) < 0 ? -1.0 : 1.0;   // s13m: default -1
    const double defl = std::fmin(std::fmax((std::fabs(deg) - dead) / full, 0.0), 1.0);
    const double sx = deg > 0 ? -defl * sgn : defl * sgn;   // hands turn counter-clockwise (from above) -> stick left (assumed: the course turns with the hands)
    if (sx > 0.0) v[input_map::kPadRSRight] = std::fmax(v[input_map::kPadRSRight], float(sx));
    else if (sx < 0.0) v[input_map::kPadRSLeft] = std::fmax(v[input_map::kPadRSLeft], float(-sx));
    if (!g_gr.logged) { g_gr.logged = true; vr_logf("[ct grab] twist: hands counter-clockwise from above = right stick %s (CT_VR_GRAB_TWIST_SIGN=%.0f; -1 flips), dead %.0f deg, full %.0f deg", sgn > 0 ? "LEFT" : "RIGHT", sgn, dead, full); }
    if (now - g_gr.lastLog >= std::chrono::milliseconds(500)) {
        g_gr.lastLog = now;
        vr_logf("[ct grab] holding: distance ratio %.3f, upm %.0f, height %+.2f m, pan %+.2f, %+.2f m, twist %+.1f deg, stick X %+.2f", dist / std::fmax(g_gr.d0, 1e-3), upm1, hgt, px, pz, deg, sx);
    }
    return true;
}

void laser_clear(const char* why) {   // XR thread
    if (g_lasDown.load()) vr_logf("[ct laser] trigger touch up (%s)", why);
    if (g_lasShow) vr_logf("[ct laser] grip hide (%s)", why);
    g_lasShow = g_lasRtHold = g_lasTrig = g_lasArmed = false;
    g_lasDown = false;
    g_lasVis = false;
    std::lock_guard<std::mutex> l(g.poseMutex);
    g_laserPose.valid = false;
    g_laserOut.vis = false;
}

void xrpad_clear() {
    std::lock_guard<std::mutex> l(g_padShared.m);
    std::fill(std::begin(g_padShared.cur), std::end(g_padShared.cur), 0.0f);
    std::fill(std::begin(g_padShared.pend), std::end(g_padShared.pend), false);
    g_padShared.live = false;
    laser_clear("input lost");  // s13g
    grab_end("input lost");  // s13l
}
const char* xrpad_pad_name(int p) {
    for (const auto& a : g_pa) if (a.pad == p) return a.id;
    switch (p) {
        case input_map::kPadLSUp: return "lstick up"; case input_map::kPadLSDown: return "lstick down";
        case input_map::kPadLSLeft: return "lstick left"; case input_map::kPadLSRight: return "lstick right";
        case input_map::kPadRSUp: return "rstick up"; case input_map::kPadRSDown: return "rstick down";
        case input_map::kPadRSLeft: return "rstick left"; case input_map::kPadRSRight: return "rstick right";
    }
    return "?";
}
std::vector<std::pair<std::string, std::string>> xrpad_bindings(int kind) {  // 0 Frame, 1 Touch, 2 Index: (action id, path)
    std::vector<std::pair<std::string, std::string>> v;
    const std::string L = "/user/hand/left/input/", R = "/user/hand/right/input/";
    auto add = [&](const char* id, const std::string& p) { v.emplace_back(id, p); };
    add("lstick", L + "thumbstick"); add("rstick", R + "thumbstick");
    add("l3", L + "thumbstick/click"); add("r3", R + "thumbstick/click");
    add("lt", L + "trigger/value"); add("rt", R + "trigger/value");
    add("lgrip", L + "squeeze/value"); add("rgrip", R + "squeeze/value");
    if (kind == 0) {  // Frame: the Xbox layout split in two (NOT bumper/value, NOT left x/click: SteamVR rejected them)
        add("a", R + "a/click"); add("b", R + "b/click"); add("x", R + "x/click"); add("y", R + "y/click");
        add("menu", R + "menu/click"); add("view", L + "view/click");
        add("lb", L + "bumper/click"); add("rb", R + "bumper/click");
        add("dup", L + "dpad_up/click"); add("ddown", L + "dpad_down/click");
        add("dleft", L + "dpad_left/click"); add("dright", L + "dpad_right/click");
    } else if (kind == 1) {  // Touch (degraded: no bumpers, no d-pad): right a/b = A/B, left x/y = X/Y, left menu = Start
        add("a", R + "a/click"); add("b", R + "b/click"); add("x", L + "x/click"); add("y", L + "y/click");
        add("menu", L + "menu/click");
    } else {  // Index (degraded): right a/b = A/B, left a/b = X/Y
        add("a", R + "a/click"); add("b", R + "b/click"); add("x", L + "a/click"); add("y", L + "b/click");
    }
    return v;
}
XrResult xrpad_suggest1(const char* profile, int kind, bool withAim) {   // s13g: withAim adds right aim/pose
    XrPath pp = XR_NULL_PATH;
    XrResult r = xrStringToPath(g.instance, profile, &pp);
    if (XR_FAILED(r)) return r;
    const auto list = xrpad_bindings(kind);
    std::vector<XrActionSuggestedBinding> sb;
    for (const auto& b : list) {
        XrAction act = XR_NULL_HANDLE;
        for (const auto& a : g_pa) if (b.first == a.id) act = a.h;
        XrPath path = XR_NULL_PATH;
        if (!act || XR_FAILED(xrStringToPath(g.instance, b.second.c_str(), &path))) continue;
        sb.push_back({act, path});
    }
    if (withAim && g_aimAct) {
        XrPath ap = XR_NULL_PATH;
        if (XR_SUCCEEDED(xrStringToPath(g.instance, "/user/hand/right/input/aim/pose", &ap))) sb.push_back({g_aimAct, ap});
    }
    if (withAim && g_aimActL) {  // s13h
        XrPath ap = XR_NULL_PATH;
        if (XR_SUCCEEDED(xrStringToPath(g.instance, "/user/hand/left/input/aim/pose", &ap))) sb.push_back({g_aimActL, ap});
    }
    XrInteractionProfileSuggestedBinding s{XR_TYPE_INTERACTION_PROFILE_SUGGESTED_BINDING};
    s.interactionProfile = pp;
    s.countSuggestedBindings = uint32_t(sb.size());
    s.suggestedBindings = sb.data();
    return xrSuggestInteractionProfileBindings(g.instance, &s);
}
XrResult xrpad_suggest(const char* profile, int kind) {   // s13g
    XrResult r = xrpad_suggest1(profile, kind, g_aimAct != XR_NULL_HANDLE);
    if (XR_FAILED(r) && g_aimAct) {
        vr_logf("[ct laser] %s rejected with the aim pose (%s): retrying without it (no laser on this profile)", profile, result_text(r));
        r = xrpad_suggest1(profile, kind, false);
    }
    return r;
}
// ct_xr_vk_ready, after the session and the reference space, before the frame thread starts. Any failure: logged, no controller input.
void xrpad_setup() {
    if (!g_xrpadOn) return;
    if (XR_FAILED(xrStringToPath(g.instance, "/user/hand/left", &g_handPath[0])) || XR_FAILED(xrStringToPath(g.instance, "/user/hand/right", &g_handPath[1]))) return;
    XrActionSetCreateInfo si{XR_TYPE_ACTION_SET_CREATE_INFO};
    std::strncpy(si.actionSetName, "pad", XR_MAX_ACTION_SET_NAME_SIZE - 1);
    std::strncpy(si.localizedActionSetName, "Gamepad", XR_MAX_LOCALIZED_ACTION_SET_NAME_SIZE - 1);
    XrResult r = xrCreateActionSet(g.instance, &si, &g_padSet);
    if (XR_FAILED(r)) { vr_logf("[ct xrpad] xrCreateActionSet failed: %s", result_text(r)); return; }
    for (auto& a : g_pa) {
        XrActionCreateInfo ai{XR_TYPE_ACTION_CREATE_INFO};
        ai.actionType = a.type;
        std::strncpy(ai.actionName, a.id, XR_MAX_ACTION_NAME_SIZE - 1);
        std::strncpy(ai.localizedActionName, a.id, XR_MAX_LOCALIZED_ACTION_NAME_SIZE - 1);
        r = xrCreateAction(g_padSet, &ai, &a.h);
        if (XR_FAILED(r)) { vr_logf("[ct xrpad] xrCreateAction(%s) failed: %s", a.id, result_text(r)); return; }
    }
    if (env_off("CT_VR_LASER")) g_laserOn = false;   // s13g/s13h
    if (!env_off("CT_VR_LASER")) {
        XrActionCreateInfo ai{XR_TYPE_ACTION_CREATE_INFO};
        ai.actionType = XR_ACTION_TYPE_POSE_INPUT;
        std::strncpy(ai.actionName, "aim", XR_MAX_ACTION_NAME_SIZE - 1);
        std::strncpy(ai.localizedActionName, "Aim", XR_MAX_LOCALIZED_ACTION_NAME_SIZE - 1);
        r = xrCreateAction(g_padSet, &ai, &g_aimAct);
        if (XR_FAILED(r)) { vr_logf("[ct laser] xrCreateAction(aim) failed: %s (no laser)", result_text(r)); g_aimAct = XR_NULL_HANDLE; }
        std::strncpy(ai.actionName, "aim_l", XR_MAX_ACTION_NAME_SIZE - 1);   // s13h: the left hand
        std::strncpy(ai.localizedActionName, "Aim left", XR_MAX_LOCALIZED_ACTION_NAME_SIZE - 1);
        r = xrCreateAction(g_padSet, &ai, &g_aimActL);
        if (XR_FAILED(r)) { vr_logf("[ct laser] xrCreateAction(aim_l) failed: %s (no left-hand laser)", result_text(r)); g_aimActL = XR_NULL_HANDLE; }
    }
    vr_logf("[ct laser] CT_VR_LASER=%d: right grip shows the pointer, right trigger touches (and is not RT then)%s", g_laserOn ? 1 : 0, g_laserOn && !g_aimAct ? " [aim action not created]" : "");
    int accepted = 0;
    if (g_xrpadExt) {
        for (const char* name : {"/interaction_profiles/valve/frame_controller_valve", "/interaction_profiles/valve/frame_controller"}) {
            r = xrpad_suggest(name, 0);
            vr_logf("[ct xrpad] suggest bindings %s: %s", name, r == XR_SUCCESS ? "ok" : result_text(r));
            if (XR_SUCCEEDED(r)) { ++accepted; break; }
        }
    }
    for (int k = 1; k <= 2; ++k) {
        const char* name = k == 1 ? "/interaction_profiles/oculus/touch_controller" : "/interaction_profiles/valve/index_controller";
        r = xrpad_suggest(name, k);
        vr_logf("[ct xrpad] suggest bindings %s (degraded fallback): %s", name, r == XR_SUCCESS ? "ok" : result_text(r));
        if (XR_SUCCEEDED(r)) ++accepted;
    }
    XrSessionActionSetsAttachInfo ai{XR_TYPE_SESSION_ACTION_SETS_ATTACH_INFO};
    ai.countActionSets = 1;
    ai.actionSets = &g_padSet;
    r = xrAttachSessionActionSets(g.session, &ai);
    if (XR_FAILED(r)) { vr_logf("[ct xrpad] xrAttachSessionActionSets failed: %s", result_text(r)); return; }
    g_padReady = true;
    if (g_aimAct) {   // s13g: the action space, after attach
        XrActionSpaceCreateInfo sci{XR_TYPE_ACTION_SPACE_CREATE_INFO};
        sci.action = g_aimAct;
        sci.subactionPath = XR_NULL_PATH;
        sci.poseInActionSpace = XrPosef{{0, 0, 0, 1}, {0, 0, 0}};
        r = xrCreateActionSpace(g.session, &sci, &g_aimSpace);
        if (XR_FAILED(r)) { vr_logf("[ct laser] xrCreateActionSpace(aim) failed: %s (no laser)", result_text(r)); g_aimSpace = XR_NULL_HANDLE; }
        else vr_logf("[ct laser] aim action space created");
    }
    if (g_aimActL) {  // s13h
        XrActionSpaceCreateInfo sci{XR_TYPE_ACTION_SPACE_CREATE_INFO};
        sci.action = g_aimActL;
        sci.subactionPath = XR_NULL_PATH;
        sci.poseInActionSpace = XrPosef{{0, 0, 0, 1}, {0, 0, 0}};
        r = xrCreateActionSpace(g.session, &sci, &g_aimSpaceL);
        if (XR_FAILED(r)) { vr_logf("[ct laser] xrCreateActionSpace(aim_l) failed: %s (no left-hand laser)", result_text(r)); g_aimSpaceL = XR_NULL_HANDLE; }
        else vr_logf("[ct laser] left aim action space created");
    }
    vr_logf("[ct xrpad] action set \"pad\" attached (%d profile(s) accepted); input only while the session is FOCUSED", accepted);
}
void xrpad_state(XrSessionState st) {   // frame loop, every session state change
    const bool f = st == XR_SESSION_STATE_FOCUSED;
    if (g_xrFocused.exchange(f) != f && g_xrpadOn) vr_logf("[ct xrpad] session %s: Frame input %s", f ? "FOCUSED" : "not focused", f ? "on" : "off (cleared)");
    if (!f) { xrpad_clear(); std::fill(std::begin(g_padDown), std::end(g_padDown), false); }
}
void xrpad_profile_event() {   // XR_TYPE_EVENT_DATA_INTERACTION_PROFILE_CHANGED
    if (!g_xrpadOn || !g_padReady) return;
    for (int h = 0; h < 2; ++h) {
        XrInteractionProfileState ps{XR_TYPE_INTERACTION_PROFILE_STATE};
        XrResult r = xrGetCurrentInteractionProfile(g.session, g_handPath[h], &ps);
        char buf[XR_MAX_PATH_LENGTH] = "none";
        uint32_t n = 0;
        if (XR_SUCCEEDED(r) && ps.interactionProfile != XR_NULL_PATH) xrPathToString(g.instance, ps.interactionProfile, sizeof buf, &n, buf);
        vr_logf("[ct xrpad] %s hand profile: %s%s%s", h ? "right" : "left", XR_SUCCEEDED(r) ? buf : "error ", XR_SUCCEEDED(r) ? "" : result_text(r), "");
    }
}
// s13n, XR thread: the mine-cart ride in pointer mode. The aim pose is located every frame (no grip needed) and published for the game thread;
// the beam / dot show along the ray at 3 m; the laser's touch stays quiet (no touch, RT is left alone: ct_xr_pad turns it into A).
void cart_ptr_step(XrTime t) {
    if (g_lasShow || g_lasRtHold || g_lasDown.load()) laser_clear("mine cart ride (pointer aim)");
    g_lasTrig = g_lasArmed = false;
    g_lasDown = false;
    XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
    bool ok = false;
    if (g_aimSpace) {
        const XrResult r = xrLocateSpace(g_aimSpace, g.local, t, &loc);
        const XrSpaceLocationFlags need = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        ok = XR_SUCCEEDED(r) && (loc.locationFlags & need) == need;
    }
    double X[3]{}, uv[2]{0.5, 0.5}, dist = 0.0;
    bool hit = false;
    double bS[3]{}, buv[4]{};
    bool bok = false;
    const bool have = ok && laser_compute(loc.pose, X, uv, &dist, &hit, bS, &bok, buv, 3.0);
    {
        std::lock_guard<std::mutex> l(g.poseMutex);
        g_cartAimPose.valid = ok;
        if (ok) { g_cartAimPose.pose = loc.pose; g_cartAimPose.stamp = std::chrono::steady_clock::now(); }
        g_laserPose.valid = ok;
        if (ok) g_laserPose.pose = loc.pose;
        g_laserOut.vis = have;
        for (int k = 0; k < 3; ++k) g_laserOut.X[k] = X[k];
        g_laserOut.beam = have && bok;
        for (int k = 0; k < 3; ++k) g_laserOut.S[k] = bS[k];
        for (int k = 0; k < 4; ++k) g_laserOut.buv[k] = buv[k];
    }
    g_lasVis = have;
}
void cart_ptr_end() {   // the ride (or the pointer mode) ended: the normal laser takes over again
    g_lasVis = false;
    std::lock_guard<std::mutex> l(g.poseMutex);
    g_cartAimPose.valid = false;
    g_laserPose.valid = false;
    g_laserOut.vis = false;
}
// s13g, XR thread, in xrpad_sync after the inputs are read and before they are published: v is the virtual pad (RT is zeroed while the pointer shows)
void laser_step(const float* grips, float* v, XrTime t) {   // s13h: grips[0] left, [1] right; the pointer hand picks grip, trigger and aim pose
    const int hand = g_laserHand.load();
    static int lastHand = -1;
    if (lastHand != hand) { if (lastHand >= 0) laser_clear("pointer hand changed"); lastHand = hand; }
    {   // s13n
        static bool wasRide = false;
        if (g_cartPtrRide.load(std::memory_order_relaxed)) { wasRide = true; cart_ptr_step(t); return; }
        if (wasRide) { wasRide = false; cart_ptr_end(); }
    }
    XrSpace space = hand ? g_aimSpace : g_aimSpaceL;
    if (!g_laserOn || !space) {
        if (g_lasShow || g_lasRtHold || g_lasVis.load() || g_lasDown.load()) laser_clear("laser off");
        return;
    }
    const float grip = grips[hand];
    const int trigPad = hand ? input_map::kPadRT : input_map::kPadLT;
    const float rt = v[trigPad];
    const bool menu = overlay::is_open();
    bool show = g_lasShow;
    if (menu) show = false;
    else if (!show && grip > 0.5f) show = true;
    else if (show && grip < 0.4f) show = false;
    if (show != g_lasShow) {
        g_lasShow = show;
        vr_logf("[ct laser] grip %s%s", show ? "show" : "hide", menu ? " (VR menu open)" : "");
    }
    if (show) g_lasRtHold = true;
    if (g_lasRtHold) {
        if (!show && rt < 0.3f) g_lasRtHold = false;
        else v[trigPad] = 0.0f;   // the trigger belongs to the pointer: no RT/ZR for the game, no R2 cursor
    }
    if (!show) {
        if (g_lasDown.load()) vr_logf("[ct laser] trigger touch up (pointer hidden)");
        g_lasDown = false; g_lasVis = false; g_lasTrig = false; g_lasArmed = false;
        std::lock_guard<std::mutex> l(g.poseMutex);
        g_laserPose.valid = false;
        g_laserOut.vis = false;
        return;
    }
    if (rt < 0.4f) g_lasArmed = true;   // a trigger already held when the grip came down does not touch
    XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
    const XrResult r = xrLocateSpace(space, g.local, t, &loc);
    const XrSpaceLocationFlags need = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
    const bool ok = XR_SUCCEEDED(r) && (loc.locationFlags & need) == need;
    if (int(ok) != g_lasPoseState) {
        g_lasPoseState = int(ok);
        if (ok) vr_logf("[ct laser] aim pose valid");
        else vr_logf("[ct laser] aim pose not valid (%s, flags 0x%x)", XR_FAILED(r) ? result_text(r) : "xrLocateSpace ok", unsigned(loc.locationFlags));
    }
    double X[3]{}, uv[2]{0.5, 0.5}, dist = 0.0;
    bool hit = false;
    double bS[3]{}, buv[4]{};   // s13h
    bool bok = false;
    const bool have = ok && laser_compute(loc.pose, X, uv, &dist, &hit, bS, &bok, buv);
    {
        std::lock_guard<std::mutex> l(g.poseMutex);
        g_laserPose.valid = ok;
        if (ok) g_laserPose.pose = loc.pose;
        g_laserOut.vis = have;
        for (int k = 0; k < 3; ++k) g_laserOut.X[k] = X[k];
        g_laserOut.beam = have && bok;  // s13h
        for (int k = 0; k < 3; ++k) g_laserOut.S[k] = bS[k];
        for (int k = 0; k < 4; ++k) g_laserOut.buv[k] = buv[k];
    }
    g_lasVis = have;
    if (have) { g_lasU = float(uv[0]); g_lasV = float(uv[1]); }
    const bool inside = have && uv[0] >= 0.0 && uv[0] <= 1.0 && uv[1] >= 0.0 && uv[1] <= 1.0;
    bool trig = g_lasTrig;
    if (!trig && rt > 0.5f && g_lasArmed) trig = true;
    else if (trig && rt < 0.4f) trig = false;
    g_lasTrig = trig;
    const bool down = trig && inside;
    if (down != g_lasDown.load())
        vr_logf("[ct laser] trigger touch %s at u,v %.3f, %.3f (X %.2f m from the hand, %s)", down ? "down" : "up", uv[0], uv[1], dist,
                hit ? "course plane" : "fallback depth");
    g_lasDown = down;
    static auto lastLog = std::chrono::steady_clock::now() - std::chrono::seconds(2);
    const auto now = std::chrono::steady_clock::now();
    if (now - lastLog >= std::chrono::seconds(1)) {
        lastLog = now;
        vr_logf("[ct laser] showing: %s u,v %.3f, %.3f%s trigger %.2f", have ? "pointing at" : "no view for", uv[0], uv[1], inside ? "" : " (outside the picture)", double(rt));
    }
}
// frame loop, right after xrLocateViews, only while FOCUSED (t: the predicted display time of this frame, s13g)
void xrpad_sync(XrTime t) {
    if (!g_xrpadOn || !g_padReady || !g_xrFocused.load()) return;
    static int errs = 0;
    XrActiveActionSet active{g_padSet, XR_NULL_PATH};
    XrActionsSyncInfo sync{XR_TYPE_ACTIONS_SYNC_INFO};
    sync.countActiveActionSets = 1;
    sync.activeActionSets = &active;
    const XrResult r = xrSyncActions(g.session, &sync);
    if (r == XR_SESSION_NOT_FOCUSED) { xrpad_clear(); return; }
    if (XR_FAILED(r)) {
        if (errs++ < 5) vr_logf("[ct xrpad] xrSyncActions failed: %s", result_text(r));
        xrpad_clear();
        return;
    }
    float v[input_map::kPadCount] = {};
    float grip[2] = {0, 0};
    for (const auto& a : g_pa) {
        if (a.type == XR_ACTION_TYPE_VECTOR2F_INPUT) {
            XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
            gi.action = a.h;
            XrActionStateVector2f s{XR_TYPE_ACTION_STATE_VECTOR2F};
            if (XR_FAILED(xrGetActionStateVector2f(g.session, &gi, &s)) || !s.isActive) continue;
            const float x = s.currentState.x, y = s.currentState.y;
            using namespace input_map;
            if (a.pad == kLS) { v[kPadLSRight] = std::fmax(x, 0.f); v[kPadLSLeft] = std::fmax(-x, 0.f); v[kPadLSUp] = std::fmax(y, 0.f); v[kPadLSDown] = std::fmax(-y, 0.f); }
            else { v[kPadRSRight] = std::fmax(x, 0.f); v[kPadRSLeft] = std::fmax(-x, 0.f); v[kPadRSUp] = std::fmax(y, 0.f); v[kPadRSDown] = std::fmax(-y, 0.f); }
            continue;
        }
        float val = 0.f;
        XrActionStateGetInfo gi{XR_TYPE_ACTION_STATE_GET_INFO};
        gi.action = a.h;
        if (a.type == XR_ACTION_TYPE_BOOLEAN_INPUT) {
            XrActionStateBoolean s{XR_TYPE_ACTION_STATE_BOOLEAN};
            if (XR_SUCCEEDED(xrGetActionStateBoolean(g.session, &gi, &s)) && s.isActive && s.currentState) val = 1.f;
        } else {
            XrActionStateFloat s{XR_TYPE_ACTION_STATE_FLOAT};
            if (XR_SUCCEEDED(xrGetActionStateFloat(g.session, &gi, &s)) && s.isActive) val = std::fmin(std::fmax(s.currentState, 0.f), 1.f);
        }
        if (a.pad >= 0) v[a.pad] = std::fmax(v[a.pad], val);
        else grip[a.id[0] == 'r' ? 1 : 0] = val;   // grips: bound, mapped to nothing yet (chunk 2: right grip = laser touch)
    }
    float lg[2] = {grip[0], grip[1]};
    if (grab_step(grip, v, t)) lg[0] = lg[1] = 0.0f;  // s13l: both grips = grabbing: no pointer, no touch
    g_frameRt.store(v[input_map::kPadRT], std::memory_order_relaxed);  // s13n: before the laser may zero it
    laser_step(lg, v, t);  // s13g: the pointer (may zero the virtual pad's RT)
    bool btn[input_map::kPadCount] = {};
    for (const auto& a : g_pa) if (a.type == XR_ACTION_TYPE_BOOLEAN_INPUT) btn[a.pad] = true;
    {
        std::lock_guard<std::mutex> l(g_padShared.m);
        for (int p = 0; p < input_map::kPadCount; ++p) {
            g_padShared.cur[p] = v[p];
            if (v[p] > 0.5f && btn[p]) g_padShared.pend[p] = true;  // buttons only: an analog value must not turn into a full press
        }
        g_padShared.stamp = std::chrono::steady_clock::now();
        g_padShared.live = true;
    }
    if (g_xrpadLog) {
        for (int p = 1; p < input_map::kPadCount; ++p) {
            const bool d = v[p] > 0.5f;
            if (d != g_padDown[p]) { g_padDown[p] = d; vr_logf("[ct xrpad] %s %s (%.2f)", xrpad_pad_name(p), d ? "down" : "up", double(v[p])); }
        }
        for (int h = 0; h < 2; ++h) {
            const bool d = grip[h] > 0.5f;
            if (d != g_padDown[input_map::kPadCount + h]) { g_padDown[input_map::kPadCount + h] = d; vr_logf("[ct xrpad] %s grip %s (%.2f)", h ? "right" : "left", d ? "down" : "up", double(grip[h])); }
        }
    }
}

// ---- s13i/s13j: the controller models (chunks 1 and 2 of tools\s13\controller_model_plan.md) ----
// XR_EXT_render_model + XR_EXT_interaction_render_model (+ XR_EXT_uuid): the runtime names the models of the controllers in use, we fetch
// their GLB, draw it Lambert-lit at the model's own space. CT_VR_HANDS=0: nothing at all.
// s13j: base colour textures (decoded here with stb_image, box-filter mips, at most 1024 px; CT_VR_HANDS_TEX=0: grey as s13i) and the button / stick
// animation: xrGetRenderModelStateEXT gives the pose (relative to its parent) and visibility of the animatable nodes, fetched with the poses in
// hands_step and handed to the render thread in g_handPose (CT_VR_HANDS_ANIM=0: static).
bool g_handsWanted = false;   // CT_VR_HANDS (default 1)
bool g_handsOn = false;       // the three extensions were offered, enabled, and their functions found
bool g_handsTex = true;       // s13j: CT_VR_HANDS_TEX (default 1)
bool g_handsAnim = true;      // s13j: CT_VR_HANDS_ANIM (default 1)
constexpr uint32_t kMaxAnim = 64;
PFN_xrGetRenderModelAssetPropertiesEXT g_xrAssetProps = nullptr;
PFN_xrGetRenderModelStateEXT g_xrGetState = nullptr;
PFN_xrEnumerateInteractionRenderModelIdsEXT g_xrEnumIds = nullptr;
PFN_xrEnumerateRenderModelSubactionPathsEXT g_xrEnumSub = nullptr;
PFN_xrGetRenderModelPoseTopLevelUserPathEXT g_xrTopPath = nullptr;
PFN_xrCreateRenderModelEXT g_xrCreateModel = nullptr;
PFN_xrDestroyRenderModelEXT g_xrDestroyModel = nullptr;
PFN_xrGetRenderModelPropertiesEXT g_xrGetProps = nullptr;
PFN_xrCreateRenderModelSpaceEXT g_xrCreateSpace = nullptr;
PFN_xrCreateRenderModelAssetEXT g_xrCreateAsset = nullptr;
PFN_xrDestroyRenderModelAssetEXT g_xrDestroyAsset = nullptr;
PFN_xrGetRenderModelAssetDataEXT g_xrGetAssetData = nullptr;
struct HandModel {   // frame thread only
    XrRenderModelIdEXT id = 0;
    XrRenderModelEXT model = XR_NULL_HANDLE;
    XrRenderModelAssetEXT asset = XR_NULL_HANDLE;
    XrSpace space = XR_NULL_HANDLE;
    bool propsDone = false, loaded = false, failed = false;
    XrUuidEXT cache{};
    std::chrono::steady_clock::time_point nextTry{};
    unsigned attempts = 0;
    int poseState = -1;
    uint32_t animCount = 0;                           // s13j: animatable nodes the runtime reports
    bool animOn = false, stateLogged = false;
    unsigned stateErrs = 0;
    std::vector<XrRenderModelNodeStateEXT> animBuf;   // reused every frame
};
HandModel g_hm[2];   // 0 left, 1 right
std::atomic<bool> g_handsDirty{true};   // enumerate (first time, and on XrEventDataInteractionRenderModelsChangedEXT)
struct HandMesh { ctglb::Scene sc; bool fresh = false, clear = false; };
std::mutex g_handMeshMu;
HandMesh g_handMesh[2];                 // frame thread -> render thread
std::atomic<bool> g_handMeshChanged{false};
struct HandPoseS {
    bool valid = false;
    XrPosef pose{{0, 0, 0, 1}, {0, 0, 0}};
    uint32_t nAnim = 0;                                // s13j: animatable node states of this frame (0: draw the rest pose)
    XrRenderModelNodeStateEXT st[kMaxAnim]{};
};
HandPoseS g_handPose[2];                // under g.poseMutex (frame thread writes, render thread reads)
std::atomic<unsigned> g_handsDrawn[2];  // render thread counts, frame thread logs

template <class F> bool hproc(const char* n, F& f) {
    return XR_SUCCEEDED(xrGetInstanceProcAddr(g.instance, n, reinterpret_cast<PFN_xrVoidFunction*>(&f))) && f;
}
void hands_load_procs() {   // start_instance, right after xrCreateInstance
    if (!g_handsOn) return;
    const bool all = hproc("xrEnumerateInteractionRenderModelIdsEXT", g_xrEnumIds) && hproc("xrEnumerateRenderModelSubactionPathsEXT", g_xrEnumSub) &&
                     hproc("xrGetRenderModelPoseTopLevelUserPathEXT", g_xrTopPath) && hproc("xrCreateRenderModelEXT", g_xrCreateModel) &&
                     hproc("xrDestroyRenderModelEXT", g_xrDestroyModel) && hproc("xrGetRenderModelPropertiesEXT", g_xrGetProps) &&
                     hproc("xrCreateRenderModelSpaceEXT", g_xrCreateSpace) && hproc("xrCreateRenderModelAssetEXT", g_xrCreateAsset) &&
                     hproc("xrDestroyRenderModelAssetEXT", g_xrDestroyAsset) && hproc("xrGetRenderModelAssetDataEXT", g_xrGetAssetData);
    {   // s13j
        const char* t = std::getenv("CT_VR_HANDS_TEX");
        const char* a = std::getenv("CT_VR_HANDS_ANIM");
        g_handsTex = !(t && t[0] == '0');
        g_handsAnim = !(a && a[0] == '0');
        const bool pa = hproc("xrGetRenderModelAssetPropertiesEXT", g_xrAssetProps), ps = hproc("xrGetRenderModelStateEXT", g_xrGetState);
        if (!pa || !ps) g_handsAnim = false;
        vr_logf("[ct hands] CT_VR_HANDS_TEX=%d (base colour textures), CT_VR_HANDS_ANIM=%d (button/stick animation)%s", int(g_handsTex), int(g_handsAnim),
                (!pa || !ps) ? "; the runtime lacks xrGetRenderModelAssetPropertiesEXT/xrGetRenderModelStateEXT: static" : "");
    }
    if (!all) { vr_logf("[ct hands] the runtime enabled the render model extensions but not all their functions were found: hands off"); g_handsOn = false; }
    else vr_logf("[ct hands] render model functions found");
}
std::string hands_path_text(XrPath p) {
    if (p == XR_NULL_PATH) return "none";
    char b[XR_MAX_PATH_LENGTH];
    uint32_t n = 0;
    if (XR_SUCCEEDED(xrPathToString(g.instance, p, sizeof b, &n, b))) return b;
    return "?";
}
void hands_free(int h) {
    HandModel& m = g_hm[h];
    if (m.space) xrDestroySpace(m.space);
    if (m.asset) g_xrDestroyAsset(m.asset);
    if (m.model) g_xrDestroyModel(m.model);
    m = HandModel();
    {
        std::lock_guard<std::mutex> l(g_handMeshMu);
        g_handMesh[h].sc = ctglb::Scene();
        g_handMesh[h].fresh = false;
        g_handMesh[h].clear = true;
    }
    g_handMeshChanged = true;
    std::lock_guard<std::mutex> l(g.poseMutex);
    g_handPose[h].valid = false;
    g_handPose[h].nAnim = 0;
}
// which hand a model belongs to: the top level user path its pose comes from, else its subaction paths; -1 if the runtime does not say (yet)
int hands_which(XrRenderModelEXT model, XrPath left, XrPath right, const char** how) {
    XrPath cand[2] = {left, right};
    XrInteractionRenderModelTopLevelUserPathGetInfoEXT ti{XR_TYPE_INTERACTION_RENDER_MODEL_TOP_LEVEL_USER_PATH_GET_INFO_EXT};
    ti.topLevelUserPathCount = 2;
    ti.topLevelUserPaths = cand;
    XrPath top = XR_NULL_PATH;
    const XrResult r = g_xrTopPath(model, &ti, &top);
    static unsigned logs = 0;
    if (logs < 12) { ++logs; vr_logf("[ct hands] xrGetRenderModelPoseTopLevelUserPathEXT: %s, path %s", result_text(r), hands_path_text(top).c_str()); }
    *how = "pose top level user path";
    if (XR_SUCCEEDED(r) && top == left) return 0;
    if (XR_SUCCEEDED(r) && top == right) return 1;
    XrInteractionRenderModelSubactionPathInfoEXT si{XR_TYPE_INTERACTION_RENDER_MODEL_SUBACTION_PATH_INFO_EXT};
    uint32_t n = 0;
    XrResult r2 = g_xrEnumSub(model, &si, 0, &n, nullptr);
    std::vector<XrPath> paths(n);
    if (XR_SUCCEEDED(r2) && n) r2 = g_xrEnumSub(model, &si, n, &n, paths.data());
    if (logs < 12) {
        std::string s;
        for (uint32_t i = 0; i < n && i < paths.size(); ++i) s += (s.empty() ? "" : ", ") + hands_path_text(paths[i]);
        vr_logf("[ct hands] xrEnumerateRenderModelSubactionPathsEXT: %s, %u path(s): %s", result_text(r2), n, s.c_str());
    }
    *how = "subaction path";
    bool l = false, rr = false;
    if (XR_SUCCEEDED(r2)) for (uint32_t i = 0; i < n && i < paths.size(); ++i) { l |= paths[i] == left; rr |= paths[i] == right; }
    if (l && !rr) return 0;
    if (rr && !l) return 1;
    return -1;
}
void hands_enumerate() {
    static unsigned calls = 0, errLogs = 0, unresolved = 0;
    static std::vector<XrRenderModelIdEXT> lastIds;
    static bool lastValid = false;
    ++calls;
    XrInteractionRenderModelIdsEnumerateInfoEXT info{XR_TYPE_INTERACTION_RENDER_MODEL_IDS_ENUMERATE_INFO_EXT};
    uint32_t n = 0;
    XrResult r = g_xrEnumIds(g.session, &info, 0, &n, nullptr);
    std::vector<XrRenderModelIdEXT> ids(n);
    if (XR_SUCCEEDED(r) && n) { r = g_xrEnumIds(g.session, &info, n, &n, ids.data()); ids.resize(n); }
    if (XR_FAILED(r)) {
        if (errLogs++ < 6) vr_logf("[ct hands] xrEnumerateInteractionRenderModelIdsEXT failed: %s (call %u; tried again later)", result_text(r), calls);
        return;
    }
    if (!lastValid || ids != lastIds) {
        lastValid = true;
        lastIds = ids;
        std::string s;
        for (auto id : ids) s += (s.empty() ? "" : ", ") + std::to_string((unsigned long long)id);
        vr_logf("[ct hands] interaction render model ids (call %u): %u: %s", calls, unsigned(ids.size()), s.c_str());
    }
    for (int h = 0; h < 2; ++h)
        if (g_hm[h].id && std::find(ids.begin(), ids.end(), g_hm[h].id) == ids.end()) {
            vr_logf("[ct hands] %s model id %llu is gone: removed", h ? "right" : "left", (unsigned long long)g_hm[h].id);
            hands_free(h);
        }
    XrPath left = XR_NULL_PATH, right = XR_NULL_PATH;
    xrStringToPath(g.instance, "/user/hand/left", &left);
    xrStringToPath(g.instance, "/user/hand/right", &right);
    for (auto id : ids) {
        if (id == XR_NULL_RENDER_MODEL_ID_EXT || g_hm[0].id == id || g_hm[1].id == id) continue;
        XrRenderModelCreateInfoEXT ci{XR_TYPE_RENDER_MODEL_CREATE_INFO_EXT};
        ci.renderModelId = id;
        XrRenderModelEXT model = XR_NULL_HANDLE;
        r = g_xrCreateModel(g.session, &ci, &model);
        if (XR_FAILED(r)) { vr_logf("[ct hands] xrCreateRenderModelEXT(id %llu) failed: %s", (unsigned long long)id, result_text(r)); continue; }
        const char* how = "";
        int h = hands_which(model, left, right, &how);
        if (h < 0) {
            if (++unresolved < 8) {   // not told yet (the pose may need xrSyncActions): drop it, ask again at the next enumeration
                g_xrDestroyModel(model);
                if (unresolved == 1) vr_logf("[ct hands] model id %llu: the runtime does not say which hand it belongs to yet; asking again", (unsigned long long)id);
                continue;
            }
            h = g_hm[0].id == 0 ? 0 : 1;
            how = "order (the runtime never said)";
        }
        if (g_hm[h].id != 0) { vr_logf("[ct hands] model id %llu would be the %s hand's, which has a model already: ignored", (unsigned long long)id, h ? "right" : "left"); g_xrDestroyModel(model); continue; }
        g_hm[h].id = id;
        g_hm[h].model = model;
        vr_logf("[ct hands] model id %llu = %s hand (by %s)", (unsigned long long)id, h ? "right" : "left", how);
    }
}
// s13j: decode the base colour images the materials use (PNG/JPEG, stb_image) into RGBA8 + mips, at most 1024 px on a side
void hands_decode_textures(ctglb::Loader& L, const char* side) {
    L.tex.assign(L.images.size(), ctglb::Tex());
    if (!g_handsTex) { vr_logf("[ct hands] %s: CT_VR_HANDS_TEX=0: no textures (grey)", side); return; }
    std::vector<char> used(L.images.size(), 0);
    for (const auto& mt : L.mats) if (mt.image >= 0 && size_t(mt.image) < used.size()) used[size_t(mt.image)] = 1;
    size_t total = 0;
    unsigned n = 0;
    for (size_t i = 0; i < L.images.size(); ++i) {
        if (!used[i]) continue;
        const ctglb::ImageRef& im = L.images[i];
        if (!im.data || im.size == 0 || im.size > 0x7fffffffu) { vr_logf("[ct hands] %s: image %zu has no embedded data (bufferView): untextured", side, i); continue; }
        const auto t0 = std::chrono::steady_clock::now();
        int w = 0, h = 0, c = 0;
        stbi_uc* px = stbi_load_from_memory(im.data, int(im.size), &w, &h, &c, 4);
        if (!px || w <= 0 || h <= 0) {
            vr_logf("[ct hands] %s: image %zu (%s, %zu bytes) cannot be decoded (%s): untextured", side, i, im.mime.c_str(), im.size, stbi_failure_reason());
            if (px) stbi_image_free(px);
            continue;
        }
        ctglb::build_mips(px, uint32_t(w), uint32_t(h), 1024, L.tex[i]);
        stbi_image_free(px);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        total += L.tex[i].bytes();
        ++n;
        vr_logf("[ct hands] %s: image %zu (%s, %zu bytes): decoded %dx%d -> %ux%u, %u mip level(s), %.2f MB (RGBA8 with mips), %.0f ms", side, i, im.mime.c_str(), im.size,
                w, h, L.tex[i].w, L.tex[i].h, L.tex[i].levels, double(L.tex[i].bytes()) / 1048576.0, ms);
    }
    unsigned bl = 0, mk = 0;
    for (const auto& mt : L.mats) { bl += !std::strcmp(mt.alphaMode, "BLEND"); mk += !std::strcmp(mt.alphaMode, "MASK"); }
    vr_logf("[ct hands] %s: %u texture(s) decoded, %.2f MB, %zu material(s) (alpha: %u blend, %u mask; drawn opaque)", side, n, double(total) / 1048576.0, L.mats.size(), bl, mk);
}
// s13j: the animatable nodes (xrGetRenderModelAssetPropertiesEXT: their names, in the order of the state array) matched to the glTF nodes by name
void hands_animation_nodes(HandModel& m, ctglb::Loader& L, const char* side) {
    L.animNode.clear();
    if (!g_handsAnim) { vr_logf("[ct hands] %s: animation off (CT_VR_HANDS_ANIM=0 or the runtime lacks the functions): static", side); return; }
    if (m.animCount == 0) { vr_logf("[ct hands] %s: the runtime reports no animatable nodes: static", side); return; }
    uint32_t cnt = m.animCount;
    if (cnt > kMaxAnim) { vr_logf("[ct hands] %s: %u animatable nodes, only the first %u are used", side, cnt, kMaxAnim); cnt = kMaxAnim; }
    std::vector<XrRenderModelAssetNodePropertiesEXT> np(m.animCount);
    XrRenderModelAssetPropertiesGetInfoEXT gi{XR_TYPE_RENDER_MODEL_ASSET_PROPERTIES_GET_INFO_EXT};
    XrRenderModelAssetPropertiesEXT ap{XR_TYPE_RENDER_MODEL_ASSET_PROPERTIES_EXT};
    ap.nodePropertyCount = m.animCount;
    ap.nodeProperties = np.data();
    const XrResult r = g_xrAssetProps(m.asset, &gi, &ap);
    if (XR_FAILED(r)) { vr_logf("[ct hands] %s: xrGetRenderModelAssetPropertiesEXT failed: %s: static", side, result_text(r)); return; }
    std::string names;
    unsigned matched = 0;
    L.animNode.assign(cnt, -1);
    for (uint32_t k = 0; k < cnt && k < ap.nodePropertyCount; ++k) {
        np[k].uniqueName[XR_MAX_RENDER_MODEL_ASSET_NODE_NAME_SIZE_EXT - 1] = 0;
        const std::string nm = np[k].uniqueName;
        for (size_t i = 0; i < L.nodes.size(); ++i)
            if (L.nodes[i].name == nm) { L.animNode[k] = int(i); ++matched; break; }
        names += (names.empty() ? "" : ", ") + nm + (L.animNode[k] < 0 ? "(no glTF node)" : "");
    }
    vr_logf("[ct hands] %s: %u animatable node(s), %u matched to glTF nodes: %s", side, cnt, matched, names.c_str());
    if (matched == 0) { L.animNode.clear(); vr_logf("[ct hands] %s: no animatable node name matches a glTF node: static", side); return; }
    m.animBuf.assign(cnt, XrRenderModelNodeStateEXT{});
    m.animOn = true;
}
// one step of getting a hand's mesh: properties -> asset -> GLB -> parsed -> space. Retried by hands_step once a second on failure.
void hands_advance(int h) {
    HandModel& m = g_hm[h];
    const char* side = h ? "right" : "left";
    ++m.attempts;
    XrResult r;
    if (!m.propsDone) {
        XrRenderModelPropertiesGetInfoEXT gi{XR_TYPE_RENDER_MODEL_PROPERTIES_GET_INFO_EXT};
        XrRenderModelPropertiesEXT pr{XR_TYPE_RENDER_MODEL_PROPERTIES_EXT};
        r = g_xrGetProps(m.model, &gi, &pr);
        if (XR_FAILED(r)) { if (m.attempts <= 5) vr_logf("[ct hands] %s: xrGetRenderModelPropertiesEXT failed: %s", side, result_text(r)); return; }
        m.cache = pr.cacheId;
        m.propsDone = true;
        m.animCount = pr.animatableNodeCount;
        vr_logf("[ct hands] %s: model properties ok (%u animatable node(s), result %s)", side, pr.animatableNodeCount, result_text(r));
    }
    if (!m.asset) {
        XrRenderModelAssetCreateInfoEXT ci{XR_TYPE_RENDER_MODEL_ASSET_CREATE_INFO_EXT};
        ci.cacheId = m.cache;
        r = g_xrCreateAsset(g.session, &ci, &m.asset);
        if (XR_FAILED(r)) { m.asset = XR_NULL_HANDLE; if (m.attempts <= 5) vr_logf("[ct hands] %s: xrCreateRenderModelAssetEXT failed: %s", side, result_text(r)); return; }
    }
    XrRenderModelAssetDataGetInfoEXT di{XR_TYPE_RENDER_MODEL_ASSET_DATA_GET_INFO_EXT};
    XrRenderModelAssetDataEXT dd{XR_TYPE_RENDER_MODEL_ASSET_DATA_EXT};
    r = g_xrGetAssetData(m.asset, &di, &dd);
    if (XR_FAILED(r)) { if (m.attempts <= 5) vr_logf("[ct hands] %s: xrGetRenderModelAssetDataEXT (size) failed: %s", side, result_text(r)); return; }
    std::vector<uint8_t> buf(dd.bufferCountOutput);
    dd.bufferCapacityInput = uint32_t(buf.size());
    dd.buffer = buf.data();
    r = g_xrGetAssetData(m.asset, &di, &dd);
    if (XR_FAILED(r) || dd.bufferCountOutput == 0) { if (m.attempts <= 5) vr_logf("[ct hands] %s: xrGetRenderModelAssetDataEXT failed: %s (%u bytes)", side, result_text(r), dd.bufferCountOutput); return; }
    buf.resize(dd.bufferCountOutput);
    if (const char* dump = std::getenv("CT_VR_HANDS_DUMP"); dump && dump[0] == '1') {   // debugging: keep the runtime's GLB
        char name[64];
        std::snprintf(name, sizeof name, "ct_hand_%s.glb", side);
        if (FILE* f = std::fopen(name, "wb")) { std::fwrite(buf.data(), 1, buf.size(), f); std::fclose(f); vr_logf("[ct hands] %s: GLB written to %s (CT_VR_HANDS_DUMP=1)", side, name); }
    }
    ctglb::Loader L;
    if (!L.load(buf.data(), buf.size())) {
        m.failed = true;
        vr_logf("[ct hands] %s: the GLB (%zu bytes) cannot be used: %s; no model for this hand", side, buf.size(), L.err.c_str());
        return;
    }
    vr_logf("[ct hands] %s: GLB %zu bytes -> %zu vertices, %zu indices (%zu triangles), %u primitive(s); bounds x %.3f..%.3f y %.3f..%.3f z %.3f..%.3f m",
            side, buf.size(), L.verts.size(), L.idx.size(), L.idx.size() / 3, L.primitives, double(L.bmin[0]), double(L.bmax[0]), double(L.bmin[1]),
            double(L.bmax[1]), double(L.bmin[2]), double(L.bmax[2]));
    hands_decode_textures(L, side);
    hands_animation_nodes(m, L, side);
    XrRenderModelSpaceCreateInfoEXT sci{XR_TYPE_RENDER_MODEL_SPACE_CREATE_INFO_EXT};
    sci.renderModel = m.model;
    r = g_xrCreateSpace(g.session, &sci, &m.space);
    if (XR_FAILED(r)) { m.space = XR_NULL_HANDLE; if (m.attempts <= 5) vr_logf("[ct hands] %s: xrCreateRenderModelSpaceEXT failed: %s", side, result_text(r)); return; }
    vr_logf("[ct hands] %s: render model space created", side);
    {
        std::lock_guard<std::mutex> l(g_handMeshMu);
        L.images.clear();   // pointed into the GLB buffer, which ends here
        g_handMesh[h].sc = std::move(static_cast<ctglb::Scene&>(L));
        g_handMesh[h].fresh = true;
        g_handMesh[h].clear = false;
    }
    g_handMeshChanged = true;
    m.loaded = true;
}
// frame loop, after xrLocateViews / xrpad_sync (t: the predicted display time of this frame)
void hands_step(XrTime t) {
    if (!g_handsOn || g.session == XR_NULL_HANDLE) return;
    const auto now = std::chrono::steady_clock::now();
    static auto nextEnum = now;
    static unsigned enums = 0;
    const bool missing = !g_hm[0].id || !g_hm[1].id;
    if (g_handsDirty.exchange(false) || (missing && now >= nextEnum)) {
        ++enums;
        nextEnum = now + (enums < 30 ? std::chrono::seconds(2) : std::chrono::seconds(10));
        hands_enumerate();
    }
    for (int h = 0; h < 2; ++h) {
        HandModel& m = g_hm[h];
        if (m.id && !m.loaded && !m.failed && now >= m.nextTry) {
            m.nextTry = now + std::chrono::seconds(1);
            hands_advance(h);
        }
        if (!m.space) continue;
        uint32_t nAnim = 0;   // s13j: the animation state of this frame
        if (m.animOn && m.loaded) {
            XrRenderModelStateGetInfoEXT gi{XR_TYPE_RENDER_MODEL_STATE_GET_INFO_EXT};
            gi.displayTime = t;
            XrRenderModelStateEXT st{XR_TYPE_RENDER_MODEL_STATE_EXT};
            st.nodeStateCount = uint32_t(m.animBuf.size());
            st.nodeStates = m.animBuf.data();
            const XrResult sr = g_xrGetState(m.model, &gi, &st);
            if (XR_SUCCEEDED(sr)) {
                nAnim = std::min<uint32_t>(st.nodeStateCount, uint32_t(m.animBuf.size()));
                if (!m.stateLogged) {
                    m.stateLogged = true;
                    unsigned vis = 0;
                    for (uint32_t k = 0; k < nAnim; ++k) vis += m.animBuf[k].isVisible ? 1 : 0;
                    vr_logf("[ct hands] %s: first model state ok (%s): %u node state(s), %u visible", h ? "right" : "left", result_text(sr), nAnim, vis);
                }
            } else if (m.stateErrs++ < 5 || m.stateErrs % 600 == 0) {
                vr_logf("[ct hands] %s: xrGetRenderModelStateEXT failed: %s (error %u; the rest pose is drawn)", h ? "right" : "left", result_text(sr), m.stateErrs);
            }
        }
        XrSpaceLocation loc{XR_TYPE_SPACE_LOCATION};
        const XrResult r = xrLocateSpace(m.space, g.local, t, &loc);
        const XrSpaceLocationFlags need = XR_SPACE_LOCATION_POSITION_VALID_BIT | XR_SPACE_LOCATION_ORIENTATION_VALID_BIT;
        const bool good = XR_SUCCEEDED(r) && (loc.locationFlags & need) == need;
        if (int(good) != m.poseState) {
            m.poseState = int(good);
            vr_logf("[ct hands] %s model pose %s (%s, flags 0x%x)", h ? "right" : "left", good ? "valid" : "not valid", result_text(r), unsigned(loc.locationFlags));
        }
        std::lock_guard<std::mutex> l(g.poseMutex);
        g_handPose[h].valid = good;
        if (good) g_handPose[h].pose = loc.pose;
        g_handPose[h].nAnim = nAnim;
        for (uint32_t k = 0; k < nAnim; ++k) g_handPose[h].st[k] = m.animBuf[k];
    }
    static auto lastStat = now;
    if (now - lastStat >= std::chrono::seconds(5)) {
        lastStat = now;
        bool pv[2];
        { std::lock_guard<std::mutex> l(g.poseMutex); pv[0] = g_handPose[0].valid; pv[1] = g_handPose[1].valid; }
        vr_logf("[ct hands] 5 s: drawn left %u right %u (frames since the last line); model left %s right %s; pose valid left %d right %d",
                g_handsDrawn[0].exchange(0), g_handsDrawn[1].exchange(0), g_hm[0].loaded ? "loaded" : (g_hm[0].id ? "loading" : "none"),
                g_hm[1].loaded ? "loaded" : (g_hm[1].id ? "loading" : "none"), int(pv[0]), int(pv[1]));
    }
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
    {   // s13i: the whole list, once
        std::string line;
        unsigned perLine = 0;
        vr_logf("[ct hands] the runtime offers %u OpenXR extension(s):", count);
        for (const auto& e : extensions) {
            line += (line.empty() ? "" : ", ") + std::string(e.extensionName);
            if (++perLine == 6) { vr_logf("[ct hands]   %s", line.c_str()); line.clear(); perLine = 0; }
        }
        if (!line.empty()) vr_logf("[ct hands]   %s", line.c_str());
    }
    bool vulkan2 = false;
    for (const auto& e : extensions) vulkan2 |= !std::strcmp(e.extensionName, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
    if (!vulkan2) {
        vr_logf("[ct vr] the active VR runtime has no %s; running flat", XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
        return false;
    }
    // s13f: the Steam Frame controller profile, only if the runtime offers it (CT_VR_XRPAD=0: nothing is requested)
    g_xrpadOn = !env_off("CT_VR_XRPAD");
    g_xrpadLog = !env_off("CT_VR_XRPAD_LOG");
    { const char* e = std::getenv("CT_VR_XRPAD_CURSOR"); g_xrpadCursor = e && e[0] && e[0] != '0'; }
    vr_logf("[ct xrpad] CT_VR_XRPAD_CURSOR=%d (%s)", g_xrpadCursor ? 1 : 0, g_xrpadCursor ? "the Frame trigger can start the R2 cursor" : "the R2 cursor starts only from a gamepad's RT");
    bool frameExt = false;
    for (const auto& e : extensions) frameExt |= !std::strcmp(e.extensionName, "XR_VALVE_frame_controller_interaction");
    if (g_xrpadOn) vr_logf("[ct xrpad] CT_VR_XRPAD=1: runtime offers XR_VALVE_frame_controller_interaction: %s", frameExt ? "yes" : "no");
    else vr_logf("[ct xrpad] CT_VR_XRPAD=0: no Frame controller input");
    g_xrpadExt = g_xrpadOn && frameExt;
    // s13i: the controller models: all three extensions or none (CT_VR_HANDS=0: none)
    g_handsWanted = !env_off("CT_VR_HANDS");
    {
        bool eu = false, em = false, ei = false;
        for (const auto& e : extensions) {
            eu |= !std::strcmp(e.extensionName, "XR_EXT_uuid");
            em |= !std::strcmp(e.extensionName, "XR_EXT_render_model");
            ei |= !std::strcmp(e.extensionName, "XR_EXT_interaction_render_model");
        }
        if (!g_handsWanted) vr_logf("[ct hands] CT_VR_HANDS=0: no controller models (no render model extension requested)");
        else vr_logf("[ct hands] CT_VR_HANDS=1: runtime offers XR_EXT_uuid: %s, XR_EXT_render_model: %s, XR_EXT_interaction_render_model: %s",
                     eu ? "yes" : "no", em ? "yes" : "no", ei ? "yes" : "no");
        g_handsOn = g_handsWanted && eu && em && ei;
        if (g_handsWanted && !g_handsOn) vr_logf("[ct hands] not all three offered: no controller models will be drawn");
    }
    std::vector<const char*> enabled = {XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME};
    if (g_xrpadExt) enabled.push_back("XR_VALVE_frame_controller_interaction");
    if (g_handsOn) {
        enabled.push_back("XR_EXT_uuid");
        enabled.push_back("XR_EXT_render_model");
        enabled.push_back("XR_EXT_interaction_render_model");
    }
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    std::strncpy(ci.applicationInfo.applicationName, "Captain Toad Treasure Tracker VR", XR_MAX_APPLICATION_NAME_SIZE - 1);
    ci.applicationInfo.applicationVersion = 1;
    std::strncpy(ci.applicationInfo.engineName, "CaptainToadRecompVR", XR_MAX_ENGINE_NAME_SIZE - 1);
    ci.applicationInfo.engineVersion = 1;
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;  // every current PC runtime accepts 1.0
    ci.enabledExtensionCount = uint32_t(enabled.size());
    ci.enabledExtensionNames = enabled.data();
    if (!ok(xrCreateInstance(&ci, &g.instance), "creating the OpenXR instance")) return false;
    hands_load_procs();   // s13i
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
                xrpad_state(changed.state);  // s13f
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
            } else if (event.type == XR_TYPE_EVENT_DATA_INTERACTION_RENDER_MODELS_CHANGED_EXT) {
                vr_logf("[ct hands] interaction render models changed: enumerating again");   // s13i
                g_handsDirty = true;
            } else if (event.type == XR_TYPE_EVENT_DATA_INTERACTION_PROFILE_CHANGED) {
                xrpad_profile_event();  // s13f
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
            xrpad_sync(fs.predictedDisplayTime);  // s13f/s13g: the Frame controllers, FOCUSED only, same frame as the views
            hands_step(fs.predictedDisplayTime);  // s13i: the controller models' poses (any session state while running)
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
                    g_panX = 0.0; g_panZ = 0.0;  // s13l: the grab's pan is in the old reference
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
        const XrCompositionLayerBaseHeader* layers[3]{};  // s13a: 3 (the menu)
        XrCompositionLayerQuad menuQ{XR_TYPE_COMPOSITION_LAYER_QUAD};  // s13a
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
        // s13a: the VR menu, a third layer: a quad in the room, straight ahead at the HUD distance (the recentre direction the course and HUD use)
        if (g_vrMenu && g_menuPanel && g.menuChain && g.menuShown.load() && fs.shouldRender && !holdLayers) {
            static const float menuWidth = [] {
                const char* e = std::getenv("CT_VR_MENU_WIDTH");
                const float w = e && *e ? float(std::atof(e)) : 1.0f;
                return w >= 0.2f && w <= 10.0f ? w : 1.0f;
            }();
            double sn, cs, rp[3];
            { std::lock_guard<std::mutex> lk(g.poseMutex); sn = g.refSin; cs = g.refCos; for (int i = 0; i < 3; ++i) rp[i] = g.refPos[i]; }
            const double yaw = std::atan2(sn, cs), dist = double(g_menuDist.load());  // s13b: own distance, not the HUD's
            menuQ.space = g.local;
            menuQ.eyeVisibility = XR_EYE_VISIBILITY_BOTH;
            menuQ.subImage.swapchain = g.menuChain;
            menuQ.subImage.imageRect = {{0, 0}, {int32_t(kMenuW), int32_t(kMenuH)}};
            menuQ.pose.orientation = {0, float(std::sin(0.5 * yaw)), 0, float(std::cos(0.5 * yaw))};
            menuQ.pose.position = {float(rp[0] - sn * dist), float(rp[1] + g_layout.hud[2]), float(rp[2] - cs * dist)};
            menuQ.size = {menuWidth, menuWidth * float(kMenuH) / float(kMenuW)};
            layers[ei.layerCount++] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&menuQ);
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
        if (ended8) { failures = 0; ++g.xrFrames; }  // s13a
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
    xrpad_setup();  // s13f: action set, bindings, attach (before the frame thread; failures only logged)
    ct_stereo_set_lookup(camera_lookup);
    vr_logf("[ct vr] VR session opened; waiting for the headset");
    g.thread = std::thread(frame_loop);
}
namespace {
bool srgb(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB || f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}
// s13a: the VR menu's swapchain, made with the eye chains (so the SteamVR first-layer delay covers it): 1280x720, sRGB.
bool make_menu_chain(const std::vector<int64_t>& formats) {
    if (g_vrMenu) menu_dist_load();  // s13b
    if (!g_vrMenu || !g_menuPanel || g.menuChain || g.menuFailed) return true;
    VkFormat f = VK_FORMAT_UNDEFINED;
    for (VkFormat w : {VK_FORMAT_R8G8B8A8_SRGB, VK_FORMAT_B8G8R8A8_SRGB})
        for (int64_t x : formats)
            if (f == VK_FORMAT_UNDEFINED && x == int64_t(w)) f = w;
    g.menuFailed = true;  // until this succeeds
    if (f == VK_FORMAT_UNDEFINED) {
        vr_logf("[ct menu] the headset offers no 8-bit sRGB image format; no menu panel");
        return false;
    }
    XrSwapchainCreateInfo ci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
    ci.usageFlags = XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT | XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
    ci.format = int64_t(f);
    ci.sampleCount = 1;
    ci.width = kMenuW;
    ci.height = kMenuH;
    ci.faceCount = 1;
    ci.arraySize = 1;
    ci.mipCount = 1;
    if (!ok(xrCreateSwapchain(g.session, &ci, &g.menuChain), "making the menu image chain")) { g.menuChain = XR_NULL_HANDLE; return false; }
    uint32_t count = 0;
    xrEnumerateSwapchainImages(g.menuChain, 0, &count, nullptr);
    g.menuImages.assign(count, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR});
    if (!ok(xrEnumerateSwapchainImages(g.menuChain, count, &count, reinterpret_cast<XrSwapchainImageBaseHeader*>(g.menuImages.data())),
            "reading the menu images")) {
        xrDestroySwapchain(g.menuChain);
        g.menuChain = XR_NULL_HANDLE;
        return false;
    }
    g.menuViews.assign(count, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < count; ++i) {
        VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = g.menuImages[i].image;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = f;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        const VkResult r = gfxvk::vkCreateImageView(gfxvk::R.device, &vi, nullptr, &g.menuViews[i]);
        if (r != VK_SUCCESS) {
            vr_logf("[ct menu] vkCreateImageView for the menu failed (VkResult %d); no menu panel", int(r));
            xrDestroySwapchain(g.menuChain);
            g.menuChain = XR_NULL_HANDLE;
            g.menuViews.clear();
            return false;
        }
    }
    g.menuFormat = f;
    g.menuFailed = false;
    vr_logf("[ct menu] menu swapchain created: %ux%u, Vulkan format %d (%s), %u images", kMenuW, kMenuH, int(f), srgb(f) ? "sRGB" : "not sRGB", count);
    return true;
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
    make_menu_chain(formats);  // s13a: its failure only means no menu panel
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
std::atomic<bool> g_wipeFill{!env_off("CT_VR_WIPE_FILL")};  // s13e: atomic, the VR menu sets it (and ct_frame.cpp's recorder)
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


// s13h: the segment S..X (g.local) seen from an eye (position E, rotation m, picture tangents) -> out = picture coords 0..1 of both ends,
// the end behind the eye clipped to the near plane. False: all behind / not finite.
bool beam_project(const double* E, const double* m, double tl, double tr, double tu, double td, const double* S, const double* X, double* out) {
    double a[3], b[3];
    const double ws[3] = {S[0] - E[0], S[1] - E[1], S[2] - E[2]};
    const double wx[3] = {X[0] - E[0], X[1] - E[1], X[2] - E[2]};
    for (int i = 0; i < 3; ++i) {
        a[i] = m[i] * ws[0] + m[3 + i] * ws[1] + m[6 + i] * ws[2];
        b[i] = m[i] * wx[0] + m[3 + i] * wx[1] + m[6 + i] * wx[2];
    }
    const double zn = -0.05;
    if (a[2] > zn && b[2] > zn) return false;
    if (a[2] > zn) {
        const double t = (zn - a[2]) / (b[2] - a[2]);
        for (int i = 0; i < 3; ++i) a[i] += t * (b[i] - a[i]);
    } else if (b[2] > zn) {
        const double t = (zn - b[2]) / (a[2] - b[2]);
        for (int i = 0; i < 3; ++i) b[i] += t * (a[i] - b[i]);
    }
    out[0] = (a[0] / -a[2] - tl) / (tr - tl);
    out[1] = (tu - a[1] / -a[2]) / (tu - td);
    out[2] = (b[0] / -b[2] - tl) / (tr - tl);
    out[3] = (tu - b[1] / -b[2]) / (tu - td);
    for (int i = 0; i < 4; ++i) if (!std::isfinite(out[i])) return false;
    return true;
}

// s13g, render thread: where the laser dot goes in each eye image: X (g.local) seen from each eye of the recorded picture (so it sits at X's depth).
// A flat picture: view 0's u,v, the same pixel in both eyes.
void laser_pixels(bool flat, bool* ok, long* px, long* py, bool* bok, double (*bp)[4]) {   // s13h: bok/bp: the beam's two ends in pixels per eye
    ok[0] = ok[1] = false;
    bok[0] = bok[1] = false;
    double X[3], S[3], buv[4];
    bool vis, beam;
    {
        std::lock_guard<std::mutex> lock(g.poseMutex);
        vis = g_laserOut.vis;
        for (int k = 0; k < 3; ++k) X[k] = g_laserOut.X[k];
        beam = g_laserOut.beam && g_laserBeam.load();
        for (int k = 0; k < 3; ++k) S[k] = g_laserOut.S[k];
        for (int k = 0; k < 4; ++k) buv[k] = g_laserOut.buv[k];
    }
    if (!vis) return;
    const double W = double(g.width), H = double(g.height);
    const ViewSet& rec = g.recorded;
    if (!flat && rec.valid) {
        long qx[2] = {0, 0}, qy[2] = {0, 0};
        bool both = true;
        double bq[2][4] = {};
        bool bokq[2] = {false, false};
        for (int e = 0; e < 2 && both; ++e) {
            const double tl = std::tan(rec.eye[e].fov.angleLeft), tr = std::tan(rec.eye[e].fov.angleRight);
            const double tu = std::tan(rec.eye[e].fov.angleUp), td = std::tan(rec.eye[e].fov.angleDown);
            if (!(tr - tl > 0.1 && tu - td > 0.1)) { both = false; break; }
            double m[9];
            rotation(rec.eye[e].pose.orientation, m);
            const double w[3] = {X[0] - rec.eye[e].pose.position.x, X[1] - rec.eye[e].pose.position.y, X[2] - rec.eye[e].pose.position.z};
            double ve[3];
            for (int i = 0; i < 3; ++i) ve[i] = m[i] * w[0] + m[3 + i] * w[1] + m[6 + i] * w[2];
            if (!(ve[2] < -0.05)) { both = false; break; }
            qx[e] = std::lround((ve[0] / -ve[2] - tl) / (tr - tl) * W);
            qy[e] = std::lround((tu - ve[1] / -ve[2]) / (tu - td) * H);
            const double E[3] = {rec.eye[e].pose.position.x, rec.eye[e].pose.position.y, rec.eye[e].pose.position.z};
            bokq[e] = beam && beam_project(E, m, tl, tr, tu, td, S, X, bq[e]);
        }
        if (both) {
            for (int e = 0; e < 2; ++e) {
                ok[e] = true; px[e] = qx[e]; py[e] = qy[e];
                bok[e] = bokq[e];
                for (int k = 0; k < 4; ++k) bp[e][k] = bq[e][k] * ((k & 1) ? H : W);
            }
            return;
        }
    }
    for (int e = 0; e < 2; ++e) {
        ok[e] = true;
        px[e] = std::lround(double(g_lasU.load()) * W);
        py[e] = std::lround(double(g_lasV.load()) * H);
        bok[e] = beam;
        for (int k = 0; k < 4; ++k) bp[e][k] = buv[k] * ((k & 1) ? H : W);
    }
}
}  // namespace

// ---- s13i/s13j, render thread: the controller models drawn into each eye image (after the game picture, before the dot/beam copies) ----
// s13j: per node (own transform, animated from the runtime's node states), per primitive (material: base colour factor x base colour texture)
namespace {
const char* kHandVs = R"glsl(#version 450
layout(location=0) in vec3 pos;
layout(location=1) in vec3 nrm;
layout(location=2) in vec2 uv;
layout(push_constant) uniform P { mat4 mvp; vec4 r0; vec4 r1; vec4 r2; vec4 col; } p;   // r0.w: sRGB target, r1.w: textured
layout(location=0) out float lit;
layout(location=1) out vec2 tc;
void main() {
 vec3 n = normalize(vec3(dot(p.r0.xyz, nrm), dot(p.r1.xyz, nrm), dot(p.r2.xyz, nrm)));
 float d = max(dot(n, normalize(vec3(0.35, 0.85, 0.40))), 0.0);
 lit = p.r1.w > 0.5 ? 0.50 + 0.60 * d : 0.38 + 0.62 * d;
 tc = uv;
 gl_Position = p.mvp * vec4(pos, 1.0);
}
)glsl";
const char* kHandFs = R"glsl(#version 450
layout(set=0, binding=0) uniform sampler2D tex;
layout(push_constant) uniform P { mat4 mvp; vec4 r0; vec4 r1; vec4 r2; vec4 col; } p;
layout(location=0) in float lit;
layout(location=1) in vec2 tc;
layout(location=0) out vec4 o;
void main() {
 vec3 a = p.col.rgb;
 if (p.r1.w > 0.5) a *= texture(tex, tc).rgb;   // sRGB texture: sampled as linear
 vec3 c = a * lit;
 if (p.r0.w < 0.5) c = pow(c, vec3(1.0 / 2.2));   // a target that is not sRGB: encode ourselves
 o = vec4(c, 1.0);
}
)glsl";
struct HandPush { float mvp[16]; float r[12]; float col[4]; };
static_assert(sizeof(HandPush) == 128, "push constants");
struct HandTexGpu {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDescriptorSet set = VK_NULL_HANDLE;
    gfxvk::Buffer staging;
    std::vector<VkBufferImageCopy> copies;
    uint32_t w = 0, h = 0, levels = 0;
    bool pending = false;
};
struct HandGpu {
    gfxvk::Buffer vb, ib;
    bool ok = false;
    ctglb::Scene sc;               // nodes, prims, materials (vertex / index / pixel data are on the GPU or in staging by now)
    std::vector<HandTexGpu> tex;   // per image of the GLB
    std::vector<int> nodeAnim;     // node -> runtime animation state index, -1
};
HandGpu g_hg[2];
VkDescriptorSetLayout g_hSetLayout = VK_NULL_HANDLE;
VkDescriptorPool g_hPool = VK_NULL_HANDLE;
VkSampler g_hSampler = VK_NULL_HANDLE;
HandTexGpu g_hWhite;               // 1x1 white: bound for draws without a texture
constexpr uint32_t kHandMaxSets = 128;
uint32_t g_hSetsUsed = 0;
uint64_t g_hTexBytes = 0;          // texture memory in use (all mips)
constexpr float kHandGrey = 0.4558f;   // 0.70 (sRGB) in linear: the s13i grey
VkPipeline g_hPipe = VK_NULL_HANDLE;
VkPipelineLayout g_hLayout = VK_NULL_HANDLE;
VkFormat g_hPipeFmt = VK_FORMAT_UNDEFINED;
bool g_hBroken = false;
constexpr VkFormat kHandDepthFmt = VK_FORMAT_D32_SFLOAT;
struct EyeDepth { VkImage img = VK_NULL_HANDLE; VkDeviceMemory mem = VK_NULL_HANDLE; VkImageView view = VK_NULL_HANDLE; uint32_t w = 0, h = 0; };
EyeDepth g_hDepth[2];
std::vector<std::pair<VkImage, VkImageView>> g_hViews[2];   // views of the eye swapchain images, made on first use

VkShaderModule hand_module(const char* src, bool vertex) {
    std::string error;
    auto words = gfxvk::vk::compile_glsl(src, vertex, &error);
    if (words.empty() || !error.empty()) throw std::runtime_error("hand shader: " + error);
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = words.size() * 4;
    ci.pCode = words.data();
    VkShaderModule m = VK_NULL_HANDLE;
    gfxvk::vk_check(gfxvk::vkCreateShaderModule(gfxvk::R.device, &ci, nullptr, &m), "hand shader module");
    return m;
}
void hand_make_pipeline(VkFormat fmt) {
    using namespace gfxvk;
    if (!g_hLayout) {
        VkPushConstantRange pc{VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(HandPush)};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount = 1;
        li.pSetLayouts = &g_hSetLayout;
        li.pushConstantRangeCount = 1;
        li.pPushConstantRanges = &pc;
        vk_check(vkCreatePipelineLayout(R.device, &li, nullptr, &g_hLayout), "hand pipeline layout");
    }
    VkShaderModule vs = hand_module(kHandVs, true), fs = VK_NULL_HANDLE;
    try {
        fs = hand_module(kHandFs, false);
        VkPipelineShaderStageCreateInfo st[2]{};
        for (int i = 0; i < 2; ++i) {
            st[i].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            st[i].stage = i ? VK_SHADER_STAGE_FRAGMENT_BIT : VK_SHADER_STAGE_VERTEX_BIT;
            st[i].module = i ? fs : vs;
            st[i].pName = "main";
        }
        VkVertexInputBindingDescription bd{0, sizeof(ctglb::Vertex), VK_VERTEX_INPUT_RATE_VERTEX};
        VkVertexInputAttributeDescription ad[3] = {{0, 0, VK_FORMAT_R32G32B32_SFLOAT, uint32_t(offsetof(ctglb::Vertex, p))},
                                                   {1, 0, VK_FORMAT_R32G32B32_SFLOAT, uint32_t(offsetof(ctglb::Vertex, n))},
                                                   {2, 0, VK_FORMAT_R32G32_SFLOAT, uint32_t(offsetof(ctglb::Vertex, uv))}};
        VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        vi.vertexBindingDescriptionCount = 1;
        vi.pVertexBindingDescriptions = &bd;
        vi.vertexAttributeDescriptionCount = 3;
        vi.pVertexAttributeDescriptions = ad;
        VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        vp.viewportCount = vp.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo dsi{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        dsi.depthTestEnable = VK_TRUE;
        dsi.depthWriteEnable = VK_TRUE;
        dsi.depthCompareOp = VK_COMPARE_OP_LESS;
        VkPipelineColorBlendAttachmentState blend{};
        blend.colorWriteMask = 15;
        VkPipelineColorBlendStateCreateInfo bs{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        bs.attachmentCount = 1;
        bs.pAttachments = &blend;
        VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dyn.dynamicStateCount = 2;
        dyn.pDynamicStates = states;
        VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
        rendering.colorAttachmentCount = 1;
        rendering.pColorAttachmentFormats = &fmt;
        rendering.depthAttachmentFormat = kHandDepthFmt;
        VkGraphicsPipelineCreateInfo ci{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        pipeline_targets(ci, rendering);
        ci.stageCount = 2;
        ci.pStages = st;
        ci.pVertexInputState = &vi;
        ci.pInputAssemblyState = &ia;
        ci.pViewportState = &vp;
        ci.pRasterizationState = &rs;
        ci.pMultisampleState = &ms;
        ci.pDepthStencilState = &dsi;
        ci.pColorBlendState = &bs;
        ci.pDynamicState = &dyn;
        ci.layout = g_hLayout;
        VkPipeline pipe = VK_NULL_HANDLE;
        vk_check(vkCreateGraphicsPipelines(R.device, R.pipelineCache, 1, &ci, nullptr, &pipe), "hand pipeline");
        g_hPipe = pipe;   // an older pipeline (another eye format, never seen so far) is simply left
        g_hPipeFmt = fmt;
    } catch (...) {
        vkDestroyShaderModule(R.device, vs, nullptr);
        if (fs) vkDestroyShaderModule(R.device, fs, nullptr);
        throw;
    }
    vkDestroyShaderModule(R.device, vs, nullptr);
    vkDestroyShaderModule(R.device, fs, nullptr);
}
void hands_free_eye_depth(int eye) {
    EyeDepth& d = g_hDepth[eye];
    if (d.img) gfxvk::defer_surface_image(d.img, d.mem, d.view ? std::vector<VkImageView>{d.view} : std::vector<VkImageView>{});
    d = EyeDepth();
}
bool hand_ensure_depth(int eye) {
    using namespace gfxvk;
    EyeDepth& d = g_hDepth[eye];
    if (d.img && d.w == g.width && d.h == g.height) return true;
    hands_free_eye_depth(eye);
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = kHandDepthFmt;
    ci.extent = {g.width, g.height, 1};
    ci.mipLevels = ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vk_check(vkCreateImage(R.device, &ci, nullptr, &d.img), "hand depth image");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(R.device, d.img, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk_check(vkAllocateMemory(R.device, &ai, nullptr, &d.mem), "hand depth memory");
    vk_check(vkBindImageMemory(R.device, d.img, d.mem, 0), "hand depth bind");
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = d.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = kHandDepthFmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    vk_check(vkCreateImageView(R.device, &vi, nullptr, &d.view), "hand depth view");
    d.w = g.width;
    d.h = g.height;
    vr_logf("[ct hands] depth image for eye %d: %ux%u", eye, d.w, d.h);
    return true;
}
// the eye swapchains were destroyed (picture size changed): their image views go with them; the depth images follow the size by themselves
void hands_reset_eye_views() {
    for (int eye = 0; eye < 2; ++eye) {
        for (auto& pv : g_hViews[eye]) gfxvk::defer_surface_image(VK_NULL_HANDLE, VK_NULL_HANDLE, std::vector<VkImageView>{pv.second});
        g_hViews[eye].clear();
    }
}
VkImageView hand_eye_view(int eye, uint32_t idx) {
    const VkImage im = g.images[eye][idx].image;
    for (auto& pv : g_hViews[eye]) if (pv.first == im) return pv.second;
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = im;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = g.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkImageView v = VK_NULL_HANDLE;
    if (gfxvk::vkCreateImageView(gfxvk::R.device, &vi, nullptr, &v) != VK_SUCCESS) return VK_NULL_HANDLE;
    g_hViews[eye].emplace_back(im, v);
    return v;
}
// s13j: sampler, descriptor set layout + pool, the white texture (once)
void hand_common_init() {
    using namespace gfxvk;
    if (g_hSetLayout) return;
    VkDescriptorSetLayoutBinding b{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    VkDescriptorSetLayoutCreateInfo li{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    li.bindingCount = 1;
    li.pBindings = &b;
    vk_check(vkCreateDescriptorSetLayout(R.device, &li, nullptr, &g_hSetLayout), "hand set layout");
    VkDescriptorPoolSize ps{VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kHandMaxSets};
    VkDescriptorPoolCreateInfo pi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pi.maxSets = kHandMaxSets;
    pi.poolSizeCount = 1;
    pi.pPoolSizes = &ps;
    vk_check(vkCreateDescriptorPool(R.device, &pi, nullptr, &g_hPool), "hand descriptor pool");
    VkSamplerCreateInfo si{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    si.maxLod = 16.0f;
    si.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
    vk_check(vkCreateSampler(R.device, &si, nullptr, &g_hSampler), "hand sampler");
}
// image + view + staging (filled) + descriptor set for one decoded texture; the copy is recorded by hand_tex_record
void hand_tex_create(HandTexGpu& t, const ctglb::Tex& src) {
    using namespace gfxvk;
    if (g_hSetsUsed >= kHandMaxSets) throw std::runtime_error("hand descriptor pool is full");
    t.w = src.w;
    t.h = src.h;
    t.levels = src.levels;
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = VK_FORMAT_R8G8B8A8_SRGB;
    ci.extent = {src.w, src.h, 1};
    ci.mipLevels = src.levels;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    vk_check(vkCreateImage(R.device, &ci, nullptr, &t.img), "hand texture image");
    VkMemoryRequirements req;
    vkGetImageMemoryRequirements(R.device, t.img, &req);
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = memory_type(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    vk_check(vkAllocateMemory(R.device, &ai, nullptr, &t.mem), "hand texture memory");
    vk_check(vkBindImageMemory(R.device, t.img, t.mem, 0), "hand texture bind");
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = t.img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = ci.format;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, src.levels, 0, 1};
    vk_check(vkCreateImageView(R.device, &vi, nullptr, &t.view), "hand texture view");
    t.staging = create_buffer(src.px.size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (!t.staging.mapped) throw std::runtime_error("hand texture staging buffer is not mapped");
    std::memcpy(t.staging.mapped, src.px.data(), src.px.size());
    t.copies.clear();
    for (uint32_t lv = 0; lv < src.levels; ++lv) {
        VkBufferImageCopy c{};
        c.bufferOffset = src.off[lv];
        c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, lv, 0, 1};
        c.imageExtent = {std::max(1u, src.w >> lv), std::max(1u, src.h >> lv), 1};
        t.copies.push_back(c);
    }
    VkDescriptorSetAllocateInfo da{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    da.descriptorPool = g_hPool;
    da.descriptorSetCount = 1;
    da.pSetLayouts = &g_hSetLayout;
    vk_check(vkAllocateDescriptorSets(R.device, &da, &t.set), "hand descriptor set");
    ++g_hSetsUsed;
    VkDescriptorImageInfo ii{g_hSampler, t.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
    w.dstSet = t.set;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &ii;
    vkUpdateDescriptorSets(R.device, 1, &w, 0, nullptr);
    t.pending = true;
    g_hTexBytes += src.px.size();
}
void hand_tex_release(HandTexGpu& t) {
    if (t.staging.buffer) gfxvk::defer_buffer(t.staging);
    if (t.img) {
        gfxvk::defer_surface_image(t.img, t.mem, t.view ? std::vector<VkImageView>{t.view} : std::vector<VkImageView>{});
        uint64_t bytes = 0;
        for (const auto& c : t.copies) bytes += uint64_t(c.imageExtent.width) * c.imageExtent.height * 4;
        g_hTexBytes -= std::min(g_hTexBytes, bytes);
    }
    t = HandTexGpu();
}
void hand_release(int h) {
    HandGpu& G = g_hg[h];
    if (G.vb.buffer) gfxvk::defer_buffer(G.vb);
    if (G.ib.buffer) gfxvk::defer_buffer(G.ib);
    for (auto& t : G.tex) hand_tex_release(t);
    G = HandGpu();
}
// recorded outside any render pass, before the first draw that can use them (once per texture)
void hand_tex_record(VkCommandBuffer cmd, HandTexGpu& t) {
    using namespace gfxvk;
    if (!t.pending) return;
    t.pending = false;
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = t.img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, t.levels, 0, 1};
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.srcAccessMask = 0;
    b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    record::vkCmdCopyBufferToImage(cmd, t.staging.buffer, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(t.copies.size()), t.copies.data());
    b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
    gfxvk::defer_buffer(t.staging);   // freed once the GPU is done with this frame
    t.staging = gfxvk::Buffer();
}
// render thread, once per picture: new meshes from the frame thread go to the GPU (once per model), the pipeline exists. False: nothing to draw.
bool hands_gpu_prepare() {
    using namespace gfxvk;
    if (!g_handsOn || g_hBroken) return false;
    try {
        hand_common_init();
        if (!g_hWhite.img) {
            ctglb::Tex w;
            w.w = w.h = 1;
            w.levels = 1;
            w.px = {255, 255, 255, 255};
            w.off = {0};
            hand_tex_create(g_hWhite, w);
            g_hTexBytes -= 4;   // not counted
        }
        if (g_handMeshChanged.exchange(false)) {
            for (int h = 0; h < 2; ++h) {
                ctglb::Scene sc;
                bool fresh = false, clr = false;
                {
                    std::lock_guard<std::mutex> l(g_handMeshMu);
                    fresh = g_handMesh[h].fresh;
                    clr = g_handMesh[h].clear;
                    if (fresh) { sc = std::move(g_handMesh[h].sc); g_handMesh[h].sc = ctglb::Scene(); g_handMesh[h].fresh = false; }
                    g_handMesh[h].clear = false;
                }
                if ((fresh || clr) && (g_hg[h].ok || g_hg[h].vb.buffer)) hand_release(h);
                if (fresh && !sc.verts.empty() && !sc.idx.empty()) {
                    HandGpu& G = g_hg[h];
                    const VkMemoryPropertyFlags host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
                    G.vb = create_buffer(sc.verts.size() * sizeof(ctglb::Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, host);
                    G.ib = create_buffer(sc.idx.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, host);
                    if (!G.vb.mapped || !G.ib.mapped) throw std::runtime_error("hand buffers are not mapped");
                    std::memcpy(G.vb.mapped, sc.verts.data(), sc.verts.size() * sizeof(ctglb::Vertex));
                    std::memcpy(G.ib.mapped, sc.idx.data(), sc.idx.size() * sizeof(uint32_t));
                    const size_t nv = sc.verts.size(), ni = sc.idx.size();
                    std::vector<ctglb::Vertex>().swap(sc.verts);
                    std::vector<uint32_t>().swap(sc.idx);
                    G.nodeAnim.assign(sc.nodes.size(), -1);
                    for (size_t k = 0; k < sc.animNode.size(); ++k)
                        if (sc.animNode[k] >= 0 && size_t(sc.animNode[k]) < G.nodeAnim.size()) G.nodeAnim[size_t(sc.animNode[k])] = int(k);
                    unsigned ntex = 0;
                    G.tex.assign(sc.tex.size(), HandTexGpu());
                    if (g_handsTex)
                        for (size_t i = 0; i < sc.tex.size(); ++i)
                            if (sc.tex[i].w && sc.tex[i].levels) { hand_tex_create(G.tex[i], sc.tex[i]); ++ntex; }
                    std::vector<ctglb::Tex>().swap(sc.tex);
                    G.sc = std::move(sc);
                    G.ok = true;
                    vr_logf("[ct hands] %s mesh uploaded: %zu vertices, %zu indices, %zu node(s), %zu primitive(s), %u texture(s) (texture memory total now %.2f MB)", h ? "right" : "left",
                            nv, ni, G.sc.nodes.size(), G.sc.prims.size(), ntex, double(g_hTexBytes) / 1048576.0);
                }
            }
        }
        if (!g_hg[0].ok && !g_hg[1].ok) return false;
        if (!g_hPipe || g_hPipeFmt != g.format) hand_make_pipeline(g.format);
        return g_hPipe != VK_NULL_HANDLE;
    } catch (const std::exception& e) {
        g_hBroken = true;
        vr_logf("[ct hands] error preparing the models (hands stopped): %s", e.what());
    } catch (...) {
        g_hBroken = true;
        vr_logf("[ct hands] unknown error preparing the models (hands stopped)");
    }
    return false;
}
void hand_quat(const XrQuaternionf& q, double R[3][3]) {   // rotation matrix of a unit quaternion (child -> parent), R[row][col]
    double x = q.x, y = q.y, z = q.z, w = q.w;
    const double l = std::sqrt(x * x + y * y + z * z + w * w);
    if (l > 1e-12) { x /= l; y /= l; z /= l; w /= l; } else { x = y = z = 0; w = 1; }
    R[0][0] = 1 - 2 * (y * y + z * z); R[0][1] = 2 * (x * y - z * w);     R[0][2] = 2 * (x * z + y * w);
    R[1][0] = 2 * (x * y + z * w);     R[1][1] = 1 - 2 * (x * x + z * z); R[1][2] = 2 * (y * z - x * w);
    R[2][0] = 2 * (x * z - y * w);     R[2][1] = 2 * (y * z + x * w);     R[2][2] = 1 - 2 * (x * x + y * y);
}
// model -> clip for one eye: the hand pose (model -> g.local) then the eye's pose (g.local -> view) then the eye's asymmetric frustum
// (the same one the picture was drawn with: tangents of rec.eye[e].fov), near 0.05 m, far 20 m, Vulkan clip (y down, z 0..1)
bool hand_push(const XrPosef& hand, const EyeView& ev, bool srgbTarget, HandPush* out) {
    const double tl = std::tan(ev.fov.angleLeft), tr = std::tan(ev.fov.angleRight), tu = std::tan(ev.fov.angleUp), td = std::tan(ev.fov.angleDown);
    if (!(tr - tl > 0.1 && tu - td > 0.1)) return false;
    double Rm[3][3], Re[3][3];
    hand_quat(hand.orientation, Rm);
    hand_quat(ev.pose.orientation, Re);
    const double d[3] = {double(hand.position.x) - ev.pose.position.x, double(hand.position.y) - ev.pose.position.y, double(hand.position.z) - ev.pose.position.z};
    double A[3][3], b[3];
    for (int i = 0; i < 3; ++i) {
        b[i] = Re[0][i] * d[0] + Re[1][i] * d[1] + Re[2][i] * d[2];
        for (int j = 0; j < 3; ++j) A[i][j] = Re[0][i] * Rm[0][j] + Re[1][i] * Rm[1][j] + Re[2][i] * Rm[2][j];
    }
    const double zn = 0.05, zf = 20.0;
    const double sx = 2.0 / (tr - tl), ox = (tr + tl) / (tr - tl);
    const double sy = -2.0 / (tu - td), oy = -(tu + td) / (tu - td);
    const double az = -zf / (zf - zn), bz = -zf * zn / (zf - zn);
    double row[4][4];   // clip = row . (pos, 1)
    for (int j = 0; j < 3; ++j) {
        row[0][j] = sx * A[0][j] + ox * A[2][j];
        row[1][j] = sy * A[1][j] + oy * A[2][j];
        row[2][j] = az * A[2][j];
        row[3][j] = -A[2][j];
    }
    row[0][3] = sx * b[0] + ox * b[2];
    row[1][3] = sy * b[1] + oy * b[2];
    row[2][3] = az * b[2] + bz;
    row[3][3] = -b[2];
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            out->mvp[c * 4 + r] = float(row[r][c]);
            if (!std::isfinite(out->mvp[c * 4 + r])) return false;
        }
    for (int r = 0; r < 3; ++r) {
        out->r[r * 4 + 0] = float(Rm[r][0]);
        out->r[r * 4 + 1] = float(Rm[r][1]);
        out->r[r * 4 + 2] = float(Rm[r][2]);
        out->r[r * 4 + 3] = 0.0f;
    }
    out->r[3] = srgbTarget ? 1.0f : 0.0f;   // the shader reads r0.w: sRGB target, r1.w: textured (set per primitive)
    out->r[7] = out->r[11] = 0.0f;
    out->col[0] = out->col[1] = out->col[2] = 1.0f;
    out->col[3] = 0.0f;
    return true;
}
// model matrix of a node composed on a hand's push: mvp * W, rotation Rm * (W's 3x3 with unit columns)
void hand_compose(const HandPush& base, const float* W, HandPush* out) {
    *out = base;
    for (int c = 0; c < 4; ++c)
        for (int r = 0; r < 4; ++r) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += base.mvp[k * 4 + r] * W[c * 4 + k];
            out->mvp[c * 4 + r] = s;
        }
    float wn[3][3];   // wn[k][c]
    for (int c = 0; c < 3; ++c) {
        const float l = std::sqrt(W[c * 4] * W[c * 4] + W[c * 4 + 1] * W[c * 4 + 1] + W[c * 4 + 2] * W[c * 4 + 2]);
        const float il = l > 1e-9f ? 1.0f / l : 1.0f;
        for (int k = 0; k < 3; ++k) wn[k][c] = W[c * 4 + k] * il;
    }
    for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) {
            float s = 0;
            for (int k = 0; k < 3; ++k) s += base.r[r * 4 + k] * wn[k][c];
            out->r[r * 4 + c] = s;
        }
}
void hand_mul4(const float* a, const float* b, float* r) {   // r = a * b, column-major
    for (int c = 0; c < 4; ++c)
        for (int rr = 0; rr < 4; ++rr) {
            float s = 0;
            for (int k = 0; k < 4; ++k) s += a[k * 4 + rr] * b[c * 4 + k];
            r[c * 4 + rr] = s;
        }
}
void hands_draw_eye(VkCommandBuffer cmd, int eye, uint32_t idx, const HandPoseS* hp, const EyeView& ev) {
    using namespace gfxvk;
    HandPush push[2];
    bool draw[2] = {false, false};
    for (int h = 0; h < 2; ++h) draw[h] = hp[h].valid && g_hg[h].ok && hand_push(hp[h].pose, ev, srgb(g.format), &push[h]);
    if (!draw[0] && !draw[1]) return;
    if (!hand_ensure_depth(eye)) return;
    const VkImageView cv = hand_eye_view(eye, idx);
    if (!cv) return;
    hand_tex_record(cmd, g_hWhite);   // s13j: texture uploads (once each), before the pass
    for (int h = 0; h < 2; ++h)
        if (draw[h]) for (auto& t : g_hg[h].tex) hand_tex_record(cmd, t);
    const VkImage img = g.images[eye][idx].image;
    VkImageMemoryBarrier bar[2]{{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}, {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER}};
    bar[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;   // after the blit (and the wipe fill)
    bar[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    bar[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    bar[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    bar[0].srcQueueFamilyIndex = bar[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar[0].image = img;
    bar[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    bar[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;   // cleared below
    bar[1].newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    bar[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    bar[1].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    bar[1].srcQueueFamilyIndex = bar[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bar[1].image = g_hDepth[eye].img;
    bar[1].subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 0, 0, nullptr, 0, nullptr, 2, bar);
    VkRenderingAttachmentInfo ca{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    ca.imageView = cv;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingAttachmentInfo da{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    da.imageView = g_hDepth[eye].view;
    da.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    da.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    da.storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    da.clearValue.depthStencil = {1.0f, 0};
    const VkExtent2D extent{g.width, g.height};
    VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
    ri.renderArea.extent = extent;
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ri.pDepthAttachment = &da;
    const VkFormat fmt = g.format;
    begin_pass(cmd, ri, [&] {
        PassBegin pb = color_pass(fmt, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
        pb.formats.depth = kHandDepthFmt;
        pb.layouts[8] = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        return pb;
    });
    R.rendering = true;
    R.passTracked = false;
    const VkViewport vp{0.0f, 0.0f, float(g.width), float(g.height), 0.0f, 1.0f};
    const VkRect2D sc{{0, 0}, extent};
    record::vkCmdSetViewport(cmd, 0, 1, &vp);
    record::vkCmdSetScissor(cmd, 0, 1, &sc);
    record::vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_hPipe);
    static float W[ctglb::kMaxNodes][16];    // node -> model space (rest pose or animated), this hand, this eye
    static bool vis[ctglb::kMaxNodes];
    static bool haveNp[ctglb::kMaxNodes];
    static HandPush np[ctglb::kMaxNodes];
    for (int h = 0; h < 2; ++h) {
        if (!draw[h]) continue;
        const HandGpu& G = g_hg[h];
        const auto& nodes = G.sc.nodes;
        for (int n : G.sc.order) {   // parents first
            const ctglb::NodeRest& nr = nodes[size_t(n)];
            float local[16];
            std::memcpy(local, nr.local, sizeof local);
            bool visible = true;
            const int a = size_t(n) < G.nodeAnim.size() ? G.nodeAnim[size_t(n)] : -1;
            if (a >= 0 && uint32_t(a) < hp[h].nAnim) {
                const XrRenderModelNodeStateEXT& st = hp[h].st[a];
                double R[3][3];
                hand_quat(st.nodePose.orientation, R);
                for (int c = 0; c < 3; ++c)
                    for (int r = 0; r < 3; ++r) local[c * 4 + r] = float(R[r][c]) * nr.scale[c];
                local[3] = local[7] = local[11] = 0.0f;
                local[12] = st.nodePose.position.x;
                local[13] = st.nodePose.position.y;
                local[14] = st.nodePose.position.z;
                local[15] = 1.0f;
                visible = st.isVisible != 0;
            }
            if (nr.parent >= 0) { hand_mul4(W[nr.parent], local, W[n]); visible = visible && vis[nr.parent]; }
            else std::memcpy(W[n], local, sizeof local);
            vis[n] = visible;
            haveNp[n] = false;
        }
        const VkDeviceSize off = 0;
        record::vkCmdBindVertexBuffers(cmd, 0, 1, &G.vb.buffer, &off);
        record::vkCmdBindIndexBuffer(cmd, G.ib.buffer, 0, VK_INDEX_TYPE_UINT32);
        VkDescriptorSet bound = VK_NULL_HANDLE;
        for (const ctglb::Prim& pr : G.sc.prims) {
            if (pr.node < 0 || size_t(pr.node) >= nodes.size() || !vis[pr.node]) continue;
            if (!haveNp[pr.node]) { hand_compose(push[h], W[pr.node], &np[pr.node]); haveNp[pr.node] = true; }
            HandPush pc = np[pr.node];
            VkDescriptorSet set = g_hWhite.set;
            pc.col[0] = pc.col[1] = pc.col[2] = kHandGrey;
            pc.r[7] = 0.0f;
            if (g_handsTex && pr.material >= 0 && size_t(pr.material) < G.sc.mats.size()) {
                const ctglb::Material& mt = G.sc.mats[size_t(pr.material)];
                pc.col[0] = mt.base[0]; pc.col[1] = mt.base[1]; pc.col[2] = mt.base[2];
                if (mt.image >= 0 && size_t(mt.image) < G.tex.size() && G.tex[size_t(mt.image)].set) { set = G.tex[size_t(mt.image)].set; pc.r[7] = 1.0f; }
            }
            if (set != bound) { record::vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, g_hLayout, 0, 1, &set, 0, nullptr); bound = set; }
            record::vkCmdPushConstants(cmd, g_hLayout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(HandPush), &pc);
            record::vkCmdDrawIndexed(cmd, pr.indexCount, 1, pr.firstIndex, 0, 0);
        }
        if (eye == 0) ++g_handsDrawn[h];
    }
    end_pass(cmd);
    R.rendering = false;
    R.passTracked = false;
    VkImageMemoryBarrier back{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    back.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;   // as the cursor / beam copies and the final barrier expect it
    back.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    back.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    back.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    back.srcQueueFamilyIndex = back.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    back.image = img;
    back.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &back);
    static bool told = false;
    if (!told) {
        told = true;
        vr_logf("[ct hands] first frame drawn: eye %d, %ux%u, hands left %d right %d, eye format %d (%s)", eye, g.width, g.height, int(draw[0]), int(draw[1]),
                int(g.format), srgb(g.format) ? "sRGB" : "not sRGB");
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
        bool ctRebuilt = false;  // s13e
        if (g.swapchain[0] && (extent[0].width != g.pictureWidth || extent[0].height != g.pictureHeight)) {
            ctRebuilt = true;
            vr_logf("[ct menu] picture size changed %ux%u -> %ux%u: destroying the eye swapchains", unsigned(g.pictureWidth), unsigned(g.pictureHeight),
                    unsigned(extent[0].width), unsigned(extent[0].height));
            // the game picture changed size (resolution setting, or the eye-shaped targets coming on):
            // new eye images. Nothing is acquired here, and the frame loop reads them under this lock.
            for (auto& sc : g.swapchain) {
                if (sc) { CtWdScope wd("xrDestroySwapchain"); xrDestroySwapchain(sc); }
                sc = XR_NULL_HANDLE;
            }
            g.acquired[0] = g.acquired[1] = g.ready[0] = g.ready[1] = false;  // s11b: nothing stays acquired on destroyed chains
            g.hasPicture = false;
            g.format = VK_FORMAT_UNDEFINED;
            hands_reset_eye_views();  // s13i
        }
        if (!make_swapchains(source[0]->fmt.pixel, R.tv.scanSrgb, extent[0])) { if (ctRebuilt) vr_logf("[ct menu] eye swapchains rebuild FAILED"); return; }
        if (ctRebuilt) vr_logf("[ct menu] eye swapchains rebuilt at %ux%u", unsigned(extent[0].width), unsigned(extent[0].height));  // s13e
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
    bool bmOk[2]{false, false};   // s13h: the laser beam
    double bmP[2][4]{};
    long curX[2]{0, 0}, curY[2]{0, 0};
    static gfxvk::Buffer cursorBuf;
    static VkFormat cursorBufFormat = VK_FORMAT_UNDEFINED;
    constexpr VkDeviceSize kCursorBlock = 128 * 128 * 4;
    const bool lasDot = g_laserOn && g_lasVis.load();  // s13g: the laser dot (cyan) takes the cursor's place
    if (lasDot || (g_touchCursor && g_curOn.load())) {
        if (lasDot) laser_pixels(flatPicture, curOk, curX, curY, bmOk, bmP);
        else cursor_pixels(flatPicture, curOk, curX, curY);
        if (!cursorBuf.buffer)
            cursorBuf = gfxvk::create_buffer(4 * kCursorBlock, VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
                                             VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (cursorBuf.mapped && cursorBufFormat != g.format) {
            cursorBufFormat = g.format;
            const bool bgra = g.format == VK_FORMAT_B8G8R8A8_SRGB || g.format == VK_FORMAT_B8G8R8A8_UNORM;
            const uint8_t yellow[4] = {uint8_t(bgra ? 0 : 255), 225, uint8_t(bgra ? 255 : 0), 255};
            const uint8_t black[4] = {0, 0, 0, 255};
            const uint8_t cyan[4] = {uint8_t(bgra ? 255 : 0), 255, uint8_t(bgra ? 0 : 255), 255};  // s13g
            const uint8_t dim[4] = {uint8_t(bgra ? 170 : 0), 170, uint8_t(bgra ? 0 : 170), 255};  // s13h: the beam
            uint8_t* mem = static_cast<uint8_t*>(cursorBuf.mapped);
            for (VkDeviceSize i = 0; i < kCursorBlock; i += 4) {
                std::memcpy(mem + i, black, 4);
                std::memcpy(mem + kCursorBlock + i, yellow, 4);
                std::memcpy(mem + 2 * kCursorBlock + i, cyan, 4);
                std::memcpy(mem + 3 * kCursorBlock + i, dim, 4);
            }
        }
        if (!cursorBuf.mapped) curOk[0] = curOk[1] = false;
    }
    // s13i: the controller models: not on a flat picture (it would paint them onto the flat screen), not while the VR menu is open
    HandPoseS handPose[2];
    bool handsDraw = false;
    if (g_handsOn && !flatPicture && g.recorded.valid && !overlay::is_open()) {
        { std::lock_guard<std::mutex> l(g.poseMutex); handPose[0] = g_handPose[0]; handPose[1] = g_handPose[1]; }
        handsDraw = (handPose[0].valid || handPose[1].valid) && hands_gpu_prepare();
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
        if (handsDraw) hands_draw_eye(cmd, eye, index[eye], handPose, g.recorded.eye[eye]);  // s13i: under the dot and beam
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
            if (bmOk[eye]) {  // s13h: the beam: up to 48 dashes along the segment, dim cyan, under the dot
                const double bx0 = bmP[eye][0], by0 = bmP[eye][1], bx1 = bmP[eye][2], by1 = bmP[eye][3];
                const double len = std::hypot(bx1 - bx0, by1 - by0);
                if (std::isfinite(len) && len > 12.0 && len < 1.0e6) {
                    const bool horiz = std::fabs(bx1 - bx0) >= std::fabs(by1 - by0);
                    const int n = std::min(48, std::max(2, int(len / 10.0)));
                    const double step = len / n;
                    const int thick = std::max(2, S / 10);
                    const int dash = std::min(120, std::max(thick, int(step * 0.6)));
                    std::vector<VkBufferImageCopy> beam;
                    for (int i = 0; i < n; ++i) {
                        const double t = (i + 0.5) / n;
                        const double qx = bx0 + t * (bx1 - bx0), qy = by0 + t * (by1 - by0);
                        if (qx < -200.0 || qy < -200.0 || qx > W + 200.0 || qy > Hh + 200.0) continue;
                        const int mx = int(std::lround(qx)), my = int(std::lround(qy));
                        if (horiz) rect(beam, 3 * kCursorBlock, mx - dash / 2, my - thick / 2, mx + (dash + 1) / 2, my + (thick + 1) / 2);
                        else rect(beam, 3 * kCursorBlock, mx - thick / 2, my - dash / 2, mx + (thick + 1) / 2, my + (dash + 1) / 2);
                    }
                    if (!beam.empty()) {
                        record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &w);
                        record::vkCmdCopyBufferToImage(cmd, cursorBuf.buffer, b.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(beam.size()), beam.data());
                    }
                }
            }
            std::vector<VkBufferImageCopy> dark, bright;
            frame(dark, 0, half + ol, th + 2 * ol);
            rect(dark, 0, cx - 2, cy - 2, cx + 3, cy + 3);
            const VkDeviceSize brightOff = lasDot ? 2 * kCursorBlock : kCursorBlock;  // s13g
            frame(bright, brightOff, half, th);
            rect(bright, brightOff, cx - 1, cy - 1, cx + 2, cy + 2);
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


// s13a: the VR menu. Tick: draw the upstream Settings overlay into the menu swapchain (run with the render thread idle, g_exec_mutex held,
// by gx2::ct_with_render_idle from ct_xr_menu_pause). Pause: the game's main thread stays in here while the overlay is open.
namespace gx2 { void ct_with_render_idle(void (*fn)()); }
namespace {
bool g_menuBroken = false;
void menu_tick() {
    using namespace gfxvk;
    if (g_menuBroken || !g_menuPanel || !g.menuChain || g.menuViews.empty() || !g.running.load()) return;
    try {
        ImDrawData* d = overlay::frame(float(kMenuW), float(kMenuH), overlay_renderer_init);
        if (!d) return;
        uint32_t index = 0;
        {
            CtXrSite queue(CtXrSite::XrOnly, "queue lock wait: menu, acquiring the menu image", "queue lock held: menu, acquiring the menu image",
                           "xr mutex wait: menu, acquiring the menu image", "xr mutex held: menu, acquiring the menu image");
            XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
            if (!ok(xrAcquireSwapchainImage(g.menuChain, &ai, &index), "taking the menu image", "xrAcquireSwapchainImage")) return;
            XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
            wi.timeout = 100000000;
            const XrResult rw = xrWaitSwapchainImage(g.menuChain, &wi);
            if (!ok(rw, "waiting for the menu image", "xrWaitSwapchainImage") || rw == XR_TIMEOUT_EXPIRED) {
                XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
                xrReleaseSwapchainImage(g.menuChain, &ri);
                return;
            }
        }
        // the image is ours: record the overlay, run it, wait for it (flush drains, so no semaphore ordering is needed for the release)
        const VkFormat fmt = g.menuFormat;
        const VkExtent2D extent{kMenuW, kMenuH};
        end_encoder();
        overlay_prepare(d);
        VkCommandBuffer cmd = command_buffer();
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;  // cleared below, so the old contents do not matter
        b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = g.menuImages[index].image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        VkRenderingAttachmentInfo att{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
        att.imageView = g.menuViews[index];
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.clearValue.color.float32[0] = att.clearValue.color.float32[1] = att.clearValue.color.float32[2] = 0.02f;  // dark, opaque
        att.clearValue.color.float32[3] = 1.0f;
        VkRenderingInfo ri{VK_STRUCTURE_TYPE_RENDERING_INFO};
        ri.renderArea.extent = extent;
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;
        begin_pass(cmd, ri, [&] { return color_pass(fmt, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL); });
        R.rendering = true;
        R.passTracked = false;
        VkRect2D scissor{{0, 0}, extent};
        record::vkCmdSetScissor(cmd, 0, 1, &scissor);
        overlay_draw(d, cmd, fmt, extent, srgb(fmt), -1, 1.0f);
        end_pass(cmd);
        R.rendering = false;
        R.passTracked = false;
        b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;  // as the runtime takes it back
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.dstAccessMask = 0;
        record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        flush();
        {
            CtXrSite queue(CtXrSite::XrOnly, "queue lock wait: menu, handing the menu image back", "queue lock held: menu, handing the menu image back",
                           "xr mutex wait: menu, handing the menu image back", "xr mutex held: menu, handing the menu image back");
            XrSwapchainImageReleaseInfo rel{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
            if (!ok(xrReleaseSwapchainImage(g.menuChain, &rel), "handing the menu image back", "xrReleaseSwapchainImage")) return;
        }
        if (g.menuFrames.fetch_add(1) == 0) vr_logf("[ct menu] first menu frame drawn (%ux%u, image %u of %u)", kMenuW, kMenuH, index, unsigned(g.menuViews.size()));
        g.menuShown = true;
    } catch (const std::exception& e) {
        g_menuBroken = true;
        vr_logf("[ct menu] error while drawing the menu (menu panel stopped): %s", e.what());
    } catch (...) {
        g_menuBroken = true;
        vr_logf("[ct menu] unknown error while drawing the menu (menu panel stopped)");
    }
}

// ---- s13c: the "VR" tab of the settings overlay (stage 2, chunk A: View & comfort) ----
// Value priority: env var (item greyed out, "set by CT_...") > settings.ini (ct_vr_* key) > default. The tab draws on the game main thread
// while the game is parked (ct_xr_menu_pause), so a change is applied at once (atomics) and written to settings.ini when the menu closes.
enum class OptKind { Bool, Int, Float, Choice, Choice3, Res, Hand };   // s13h: Hand
void fp_eye_change(double delta);  // s13d
void fp_eye_save();
struct VrOpt {
    OptKind kind;
    const char* name;   // for the log
    const char* key;    // settings.ini key; null: kept elsewhere (table height: save/ct_vr_scale.txt, menu distance: ct_vr_menu_dist by s13b)
    const char* env;    // forcing env var, or null
    const char* label;
    const char* fmt = "%.2f";
    const char* help = nullptr;
    double def = 0, lo = 0, hi = 1;
    bool logScale = false, scale = false;  // scale: change is saved with save_scale()
    std::function<double()> get;
    std::function<void(double)> set;
    std::function<bool()> off;  // extra reason to grey it out
    const char* offNote = nullptr;
    const char* src = "default";
    bool forced = false, dirty = false, wipe = false;
    double before = 0;
    const char* group = nullptr;  // s13d: heading drawn above this item
    bool fpEyeFile = false;       // s13d: change is saved with fp_eye_save()
    bool noReset = false;         // s13e: Reset leaves it alone
    const char* after = nullptr;  // s13e: grey text under the item
    const char* ch[3] = {nullptr, nullptr, nullptr};  // s13d: Choice3 labels for 0, 1, 2
    std::function<bool(const std::string&, double&)> parse;  // s13d: settings.ini text -> value (default: a number)
    std::function<std::string(double)> toIni;                // s13d: value -> settings.ini text (default: %g)
};
std::vector<VrOpt> g_vrOpts;
bool g_vrShakeUi = false;
bool g_vrHideUi = [] { const char* e = std::getenv("CT_VR_FP_HIDE_MODEL"); return !(e && e[0] == '0'); }();  // s13d
// s13e: menu-side copies of ct_frame.cpp's run-time values (same env seeds)
bool g_vrTipsUi = [] { const char* e = std::getenv("CT_VR_TIPS"); return !(e && e[0] == '0'); }();
long g_vrHudX = [] { const char* e = std::getenv("CT_VR_HUD_X"); return e && *e ? std::lround(std::atof(e)) : -600L; }();
long g_vrHudY = [] { const char* e = std::getenv("CT_VR_HUD_Y"); return e && *e ? std::lround(std::atof(e)) : 300L; }();
double g_vrWideUi = [] {
    const char* e = std::getenv("CT_VR_WIDE_ASPECT");
    const double w = e && *e ? std::atof(e) : 3.2;
    return w >= 1.2 && w <= 3.9 ? w : 0.0;
}();
bool env_set(const char* n) {
    const char* e = std::getenv(n);
    return e && *e;
}
void vr_opts_build() {
    g_vrShakeUi = [] { const char* e = std::getenv("CT_VR_SHAKE"); return e && e[0] == '1'; }();
    auto& v = g_vrOpts;
    VrOpt o;
    o = VrOpt{OptKind::Bool, "follow", "ct_vr_follow", "CT_VR_TOAD_FOLLOW", "Follow Toad"};
    o.group = "View & comfort";
    o.help = "The course slides along with Captain Toad. The left stick click (L3) still toggles it for a while, without saving.";
    o.def = 1;
    o.get = [] { return g_followOn.load() ? 1.0 : 0.0; };
    o.set = [](double x) { g_followOn = g_followAllowed && x > 0.5; };
    v.push_back(o);
    o = VrOpt{OptKind::Int, "follow_dead", "ct_vr_follow_dead", "CT_VR_FOLLOW_DEAD", "Follow: dead zone", "%d game units"};
    o.help = "How far Toad can walk from the middle before the course follows.";
    o.def = 30; o.lo = 0; o.hi = 100;
    o.get = [] { return g_followDead.load(); };
    o.set = [](double x) { g_followDead.store(x); };
    v.push_back(o);
    o = VrOpt{OptKind::Float, "follow_tau", "ct_vr_follow_tau", "CT_VR_FOLLOW_TAU", "Follow: glide time", "%.2f s"};
    o.help = "Time the course takes to catch up (smaller = tighter).";
    o.def = 1.0; o.lo = 0.1; o.hi = 5.0;
    o.get = [] { return g_followTau.load(); };
    o.set = [](double x) { g_followTau.store(x); };
    v.push_back(o);
    o = VrOpt{OptKind::Bool, "follow_height", "ct_vr_follow_height", "CT_VR_FOLLOW_HEIGHT", "Follow Toad's height"};
    o.help = "The course also follows Toad up and down (stairs, towers).";
    o.def = 1;
    o.get = [] { return g_followHeight.load() ? 1.0 : 0.0; };
    o.set = [](double x) { g_followHeight = x > 0.5; };
    v.push_back(o);
    o = VrOpt{OptKind::Int, "follow_height_dead", "ct_vr_follow_height_dead", "CT_VR_FOLLOW_HEIGHT_DEAD", "Height follow: dead zone", "%d game units"};
    o.def = 40; o.lo = 0; o.hi = 100;
    o.get = [] { return g_followHeightDead.load(); };
    o.set = [](double x) { g_followHeightDead.store(x); };
    v.push_back(o);
    o = VrOpt{OptKind::Float, "follow_height_tau", "ct_vr_follow_height_tau", "CT_VR_FOLLOW_HEIGHT_TAU", "Height follow: glide time", "%.2f s"};
    o.def = 1.0; o.lo = 0.1; o.hi = 5.0;
    o.get = [] { return g_followHeightTau.load(); };
    o.set = [](double x) { g_followHeightTau.store(x); };
    v.push_back(o);
    o = VrOpt{OptKind::Float, "course_size", "ct_vr_course_size", "CT_VR_UNITS_PER_METRE", "Course size", "%.0f game units per metre"};
    o.help = "The size every course starts at. Smaller number = bigger course. In first person or the cart camera it applies at the next course.";
    o.def = 1200; o.lo = 400; o.hi = 4000; o.logScale = true;
    o.get = [] { return g_defaultUnits.load(); };
    o.set = [](double x) {
        g_defaultUnits.store(x);
        if (!g_fpOn.load() && !g_cartOn.load()) g_unitsPerMetre.store(x);
    };
    v.push_back(o);
    o = VrOpt{OptKind::Float, "table_height", nullptr, nullptr, "Table height", "%.2f m"};
    o.help = "Raises or lowers the course (also L1/R1 while playing). Kept in save/ct_vr_scale.txt.";
    o.def = 0; o.lo = -1.0; o.hi = 1.0; o.scale = true;
    o.src = "save/ct_vr_scale.txt";
    o.get = [] { return g_heightOffset.load(); };
    o.set = [](double x) { g_heightOffset.store(x); };
    o.off = [] { return !g_padHeight; };
    o.offNote = "off: CT_VR_PAD_HEIGHT=0";
    v.push_back(o);
    o = VrOpt{OptKind::Bool, "shake", "ct_vr_shake", "CT_VR_SHAKE", "Camera shake"};
    o.help = "Shows the game's camera shake (elevator stops, ...) in both eyes. Off is the comfortable choice.";
    o.def = 0;
    o.get = [] { return g_vrShakeUi ? 1.0 : 0.0; };
    o.set = [](double x) { g_vrShakeUi = x > 0.5; if (ct_frame_set_shake) ct_frame_set_shake(g_vrShakeUi); };
    v.push_back(o);
    o = VrOpt{OptKind::Choice, "recentre_glide", "ct_vr_recentre_glide", "CT_VR_RECENTRE_GLIDE", "Recentre"};
    o.help = "What the course does when you recentre (F8 / headset recentre): jump onto Toad, or glide there in one second.";
    o.def = 0; o.lo = 0; o.hi = 1;
    o.get = [] { return double(g_recentreGlide.load()); };
    o.set = [](double x) { g_recentreGlide = x > 0.5 ? 1 : 0; };
    v.push_back(o);
    o = VrOpt{OptKind::Float, "menu_dist", nullptr, "CT_VR_MENU_DIST", "Menu distance", "%.2f m"};
    o.help = "How far away this menu panel hangs (the right stick moves it too while the menu is open).";
    o.def = 1.5; o.lo = 0.5; o.hi = 4.0;
    o.src = "ct_vr_menu_dist";
    o.get = [] { return double(g_menuDist.load()); };
    o.set = [](double x) { g_menuDist.store(float(x)); };
    v.push_back(o);

    o = VrOpt{OptKind::Float, "fp_eye", nullptr, nullptr, "Eye height", "%.0f game units"};
    o.group = "First person";
    o.help = "Toad's eye height in first person (also L1/R1 while in first person). Kept in save/ct_vr_fp.txt.";
    o.def = 95; o.lo = 30; o.hi = 200; o.fpEyeFile = true;
    o.src = "save/ct_vr_fp.txt";
    o.get = [] { return g_fpEye.load(); };
    o.set = [](double x) { fp_eye_change(x - g_fpEye.load()); };
    v.push_back(o);
    o = VrOpt{OptKind::Choice3, "fp_turn", "ct_vr_fp_turn", "CT_VR_FP_TURN", "Turn"};
    o.help = "What the right stick does in first person. Toad: turns the view and Toad. Camera: turns the view only. Off: the view stays locked.";
    o.def = 2; o.lo = 0; o.hi = 2;
    o.ch[0] = "Off"; o.ch[1] = "Camera"; o.ch[2] = "Toad";
    o.get = [] { return double(g_fpTurnMode.load()); };
    o.set = [](double x) { g_fpTurnMode = int(std::lround(x)); g_fpCamHave = false; };
    o.parse = [](const std::string& s, double& x) {
        if (s == "toad" || s == "2") x = 2;
        else if (s == "cam" || s == "1") x = 1;
        else if (s == "0" || s == "off") x = 0;
        else return false;
        return true;
    };
    o.toIni = [](double x) { return std::string(x > 1.5 ? "toad" : x > 0.5 ? "cam" : "0"); };
    v.push_back(o);
    o = VrOpt{OptKind::Int, "fp_turn_speed", "ct_vr_fp_turn_speed", "CT_VR_FP_TURN_SPEED", "Turn speed", "%d deg/s"};
    o.help = "How fast Toad turns with the right stick in first person (Turn: Toad).";
    o.def = 90; o.lo = 30; o.hi = 360;
    o.get = [] { return g_fpTurnSpeed.load(); };
    o.set = [](double x) { g_fpTurnSpeed.store(x); };
    v.push_back(o);
    o = VrOpt{OptKind::Bool, "fp_hide_model", "ct_vr_fp_hide_model", "CT_VR_FP_HIDE_MODEL", "Hide Toad in first person"};
    o.help = "Hides Toad's own model while you look through his eyes. Off shows it again at once.";
    o.def = 1;
    o.get = [] { return g_vrHideUi ? 1.0 : 0.0; };
    o.set = [](double x) { g_vrHideUi = x > 0.5; if (ct_frame_set_fp_hide) ct_frame_set_fp_hide(g_vrHideUi); };
    v.push_back(o);

    o = VrOpt{OptKind::Bool, "touch_cursor", "ct_vr_touch_cursor", "CT_VR_TOUCH_CURSOR", "Touch cursor"};
    o.group = "Cursor & HUD";
    o.help = "Hold ZR: the right stick moves a cursor over the course for the touch screen. Off turns that mode off.";
    o.def = 1;
    o.get = [] { return g_touchCursor.load() ? 1.0 : 0.0; };
    o.set = [](double x) { g_touchCursor = x > 0.5; if (x <= 0.5) { g_curOn = false; g_curDown = false; } };
    v.push_back(o);
    o = VrOpt{OptKind::Float, "touch_speed", "ct_vr_touch_speed", "CT_VR_TOUCH_SPEED", "Cursor speed", "%.2f screens/s"};
    o.help = "How fast the right stick moves the touch cursor across the picture.";
    o.def = 1.0 / 1.2; o.lo = 0.2; o.hi = 2.0;
    o.get = [] { return g_touchSpeed.load(); };
    o.set = [](double x) { g_touchSpeed.store(x); };
    v.push_back(o);
    o = VrOpt{OptKind::Bool, "tips", "ct_vr_tips", "CT_VR_TIPS", "Movement tips"};
    o.help = "The how-to-play tips in a course: shown higher up and for 3 seconds. Off leaves them as the game does. Applies to the next tip shown.";
    o.def = 1;
    o.get = [] { return g_vrTipsUi ? 1.0 : 0.0; };
    o.set = [](double x) { g_vrTipsUi = x > 0.5; if (ct_frame_set_tips) ct_frame_set_tips(g_vrTipsUi); };
    v.push_back(o);
    o = VrOpt{OptKind::Int, "hud_x", "ct_vr_hud_x", "CT_VR_HUD_X", "HUD counters: X", "%d"};
    o.help = "Where the player / coin / item counters sit, left (-) to right (+), in screen layout units (1280 x 720). Default -600.";
    o.def = -600; o.lo = -640; o.hi = 640;
    o.get = [] { return double(g_vrHudX); };
    o.set = [](double x) { g_vrHudX = std::lround(x); if (ct_frame_set_hud) ct_frame_set_hud(float(g_vrHudX), float(g_vrHudY)); };
    v.push_back(o);
    o = VrOpt{OptKind::Int, "hud_y", "ct_vr_hud_y", "CT_VR_HUD_Y", "HUD counters: Y", "%d"};
    o.help = "Where the counters sit, bottom (-) to top (+), in screen layout units (1280 x 720). Default 300.";
    o.def = 300; o.lo = -360; o.hi = 360;
    o.get = [] { return double(g_vrHudY); };
    o.set = [](double x) { g_vrHudY = std::lround(x); if (ct_frame_set_hud) ct_frame_set_hud(float(g_vrHudX), float(g_vrHudY)); };
    v.push_back(o);
    o = VrOpt{OptKind::Bool, "wipe_fill", "ct_vr_wipe_fill", "CT_VR_WIPE_FILL", "Fill around screen wipes"};
    o.help = "The circle / fade at the start and end of a course is stretched over the whole view instead of leaving the edges bare.";
    o.def = 1;
    o.get = [] { return g_wipeFill.load() ? 1.0 : 0.0; };
    o.set = [](double x) { g_wipeFill = x > 0.5; if (ct_frame_set_wipe) ct_frame_set_wipe(x > 0.5); };
    v.push_back(o);

    // s13h: the controllers' laser pointer
    o = VrOpt{OptKind::Bool, "laser", "ct_vr_laser", "CT_VR_LASER", "Laser pointer"};
    o.group = "Controllers";
    o.help = "Hold the grip: a cyan dot and beam show where the controller points at the course, and the trigger touches there (that trigger is then not RT / ZR). Off: grip and trigger act as before, no pointer.";
    o.def = 1;
    o.get = [] { return g_laserOn.load() ? 1.0 : 0.0; };
    o.set = [](double x) { g_laserOn = x > 0.5; };
    o.off = [] { return !g_aimAct; };
    o.offNote = "off: the headset gave no pointer pose";
    v.push_back(o);
    o = VrOpt{OptKind::Bool, "laser_beam", "ct_vr_laser_beam", "CT_VR_LASER_BEAM", "Show beam"};
    o.help = "A line from the controller to the dot. Off: the dot only.";
    o.def = 1;
    o.get = [] { return g_laserBeam.load() ? 1.0 : 0.0; };
    o.set = [](double x) { g_laserBeam = x > 0.5; };
    v.push_back(o);
    o = VrOpt{OptKind::Hand, "laser_hand", "ct_vr_laser_hand", nullptr, "Pointer hand"};
    o.help = "The hand that points. Left: the left grip shows the pointer, the left trigger touches (and is then not LT).";
    o.def = 1; o.lo = 0; o.hi = 1;
    o.get = [] { return g_laserHand.load() ? 1.0 : 0.0; };
    o.set = [](double x) { g_laserHand = x > 0.5 ? 1 : 0; };
    o.off = [] { return !g_aimAct; };
    o.offNote = "off: the headset gave no pointer pose";
    o.parse = [](const std::string& s, double& x) {
        if (s == "right" || s == "1") x = 1;
        else if (s == "left" || s == "0") x = 0;
        else return false;
        return true;
    };
    o.toIni = [](double x) { return std::string(x > 0.5 ? "right" : "left"); };
    v.push_back(o);

    o = VrOpt{OptKind::Choice3, "cart_aim", "ct_vr_cart_aim", "CT_VR_CART_AIM", "Throw aim"};   // s13n
    o.group = "Mine cart";
    o.help = "Where a turnip goes in the mine-cart ride. Game: the game's own aim. Gaze: where you look. Pointer: where the right controller points (a beam shows; the Frame's right trigger throws).";
    o.def = 1; o.lo = 0; o.hi = 2;
    o.ch[0] = "Game"; o.ch[1] = "Gaze"; o.ch[2] = "Pointer";
    o.get = [] { return double(g_cartAimMode.load()); };
    o.set = [](double x) { g_cartAimMode = int(std::lround(x)); };
    o.parse = [](const std::string& s, double& x) {
        if (s == "pointer" || s == "2") x = 2;
        else if (s == "gaze" || s == "1") x = 1;
        else if (s == "game" || s == "0") x = 0;
        else return false;
        return true;
    };
    o.toIni = [](double x) { return std::string(x > 1.5 ? "pointer" : x > 0.5 ? "gaze" : "game"); };
    v.push_back(o);

    o = VrOpt{OptKind::Res, "resolution", nullptr, "WWHD_RES_SCALE", "Internal resolution"};
    o.group = "Picture & speed";
    o.help = "Same as Graphics > Internal resolution (that tab saves it). The eye images are as sharp as this. Higher costs speed.";
    o.after = "Applies when the menu closes (the eye images are rebuilt). Reset leaves it alone.";
    o.noReset = true;
    o.src = "Graphics tab";
    o.def = 1; o.lo = 0; o.hi = 4;
    o.get = [] { return double(hostui::res_scale()); };
    o.set = [](double x) {
        vr_logf("[ct menu] internal resolution %gx requested (applied on the main loop; eye swapchains rebuild when the picture size changes)", x);
        const float s = float(x);
        hostui::post([s] { hostui::set_res_scale(s); hostui::graphics_changed(); });
    };
    v.push_back(o);
    o = VrOpt{OptKind::Float, "wide_aspect", "ct_vr_wide_aspect", "CT_VR_WIDE_ASPECT", "Draw distance sideways (aspect)", "%.2f"};
    o.help = "How wide the game draws the course (2D-view shape 16:9 = 1.78). Wider = fewer things popping in at the sides, but slower.";
    o.after = "FXAA, dynamic resolution and bloom are in the Graphics tab.";
    o.def = 3.2; o.lo = 1.8; o.hi = 3.9;
    o.get = [] { return g_vrWideUi; };
    o.set = [](double x) { g_vrWideUi = x; if (ct_frame_set_wide) ct_frame_set_wide(float(x)); };
    v.push_back(o);
}
// once, main thread, after settings.ini is loaded
void vr_opts_load() {
    std::string line;
    char buf[160];
    for (auto& o : g_vrOpts) {
        if (o.env && env_set(o.env)) {
            o.forced = true;
            o.src = "env";
        } else if (o.key) {
            std::string s;
            if (hostui::get(o.key, s) && !s.empty()) {
                char* end = nullptr;
                double x = 0;
                bool ok;
                if (o.parse) ok = o.parse(s, x);
                else { x = std::strtod(s.c_str(), &end); ok = end && !*end; }
                if (ok && x >= o.lo && x <= o.hi) {
                    o.set(x);
                    o.src = "settings.ini";
                } else vr_logf("[ct menu] settings.ini %s=\"%s\" is not valid (%g..%g), default used", o.key, s.c_str(), o.lo, o.hi);
            }
        }
        std::snprintf(buf, sizeof buf, "%s%s=%g (%s)", line.empty() ? "" : ", ", o.name, o.get(), o.src);
        line += buf;
    }
    vr_logf("[ct menu] VR settings at start: %s", line.c_str());
}
void vr_opts_snapshot() {  // menu opened
    for (auto& o : g_vrOpts) o.before = o.get();
}
void vr_opts_close() {  // menu closed (game thread): log changes, save once
    if (g_vrOpts.empty()) return;
    std::vector<std::pair<std::string, std::string>> w;
    bool scale = false, eyeSave = false;
    char buf[48];
    for (auto& o : g_vrOpts) {
        const double now = o.get();
        if (now != o.before) {
            vr_logf("[ct menu] %s %g -> %g", o.name, o.before, now);
            if (o.scale) scale = true;
            if (o.fpEyeFile) eyeSave = true;  // s13d
        }
        if (o.dirty && o.key) {
            std::snprintf(buf, sizeof buf, "%g", now);
            w.emplace_back(o.key, o.wipe ? std::string() : o.toIni ? o.toIni(now) : std::string(buf));
        }
        o.dirty = o.wipe = false;
    }
    if (scale) save_scale();
    if (eyeSave) fp_eye_save();  // s13d
    if (!w.empty()) hostui::post([w] { for (const auto& kv : w) hostui::set(kv.first.c_str(), kv.second); });
}
void vr_tab_draw() {
    namespace W = overlay::widgets;
    for (auto& o : g_vrOpts) {
        if (o.group) ImGui::SeparatorText(o.group);  // s13d
        const bool off = o.forced || (o.off && o.off());
        ImGui::BeginDisabled(off);
        bool changed = false;
        double nv = o.get();
        switch (o.kind) {
        case OptKind::Bool: {
            bool b = nv > 0.5;
            changed = ImGui::Checkbox(o.label, &b);
            nv = b ? 1.0 : 0.0;
            break;
        }
        case OptKind::Int: {
            int i = int(std::lround(nv));
            changed = ImGui::SliderInt(o.label, &i, int(o.lo), int(o.hi), o.fmt);
            nv = i;
            break;
        }
        case OptKind::Float: {
            float f = float(nv);
            changed = ImGui::SliderFloat(o.label, &f, float(o.lo), float(o.hi), o.fmt, o.logScale ? ImGuiSliderFlags_Logarithmic : 0);
            nv = f;
            break;
        }
        case OptKind::Res: {  // s13e: the Graphics tab's resolution radios
            ImGui::TextUnformatted(o.label);
            static const float sc[4] = {1.0f, 1.5f, 2.0f, 3.0f};
            static const char* const nm[4] = {"1x", "1.5x", "2x", "3x"};
            for (int k = 0; k < 4; ++k) {
                ImGui::SameLine();
                char id[24];
                std::snprintf(id, sizeof id, "%s##res%d", nm[k], k);
                const bool cur = std::fabs(float(nv) - sc[k]) < 0.01f;
                if (ImGui::RadioButton(id, cur) && !cur) { changed = true; nv = sc[k]; }
            }
            break;
        }
        case OptKind::Choice3: {  // s13d
            ImGui::TextUnformatted(o.label);
            const int cur = int(std::lround(nv));
            for (int k = 2; k >= 0; --k) {  // shown in the order Toad, Camera, Off
                ImGui::SameLine();
                char id[40];
                std::snprintf(id, sizeof id, "%s##%s%d", o.ch[k], o.name, k);
                if (ImGui::RadioButton(id, cur == k) && cur != k) { changed = true; nv = k; }
            }
            break;
        }
        case OptKind::Hand: {  // s13h
            ImGui::TextUnformatted(o.label);
            const bool right = nv > 0.5;
            ImGui::SameLine();
            if (ImGui::RadioButton("Right##lh", right) && !right) { changed = true; nv = 1; }
            ImGui::SameLine();
            if (ImGui::RadioButton("Left##lh", !right) && right) { changed = true; nv = 0; }
            break;
        }
        case OptKind::Choice: {
            ImGui::TextUnformatted(o.label);
            ImGui::SameLine();
            const bool glide = nv > 0.5;
            if (ImGui::RadioButton("Snap##rc", !glide) && glide) { changed = true; nv = 0; }
            ImGui::SameLine();
            if (ImGui::RadioButton("Glide##rc", glide) && !glide) { changed = true; nv = 1; }
            break;
        }
        }
        ImGui::EndDisabled();
        if (o.help) W::help(o.help);
        if (changed && !off) {
            o.set(nv);
            o.dirty = true;
            o.wipe = false;
        }
        if (o.forced) W::note("set by %s", o.env);
        else if (o.off && o.off() && o.offNote) W::note("%s", o.offNote);
        if (o.after) {  // s13e
            ImGui::PushStyleColor(ImGuiCol_Text, ImGui::GetStyleColorVec4(ImGuiCol_TextDisabled));
            ImGui::TextWrapped("%s", o.after);
            ImGui::PopStyleColor();
        }
    }
    ImGui::Spacing();
    static bool armed = false;
    static std::chrono::steady_clock::time_point armedAt;
    if (armed && std::chrono::steady_clock::now() - armedAt > std::chrono::seconds(3)) armed = false;
    if (ImGui::Button(armed ? "Press again to reset" : "Reset VR settings to defaults")) {
        if (armed) {
            armed = false;
            for (auto& o : g_vrOpts) {
                if (o.forced || o.noReset || (o.off && o.off())) continue;  // s13e
                o.set(o.def);
                o.dirty = true;
                o.wipe = true;
            }
        } else {
            armed = true;
            armedAt = std::chrono::steady_clock::now();
        }
    }
    W::help("Puts the settings of this tab back to their defaults (items set by an environment variable are left alone; the internal resolution stays with the Graphics tab). Saved when the menu closes.");
}
}  // namespace

// hook_02420F10 (game main thread), once per game frame: while the Settings overlay is open in the headset the game waits here.
bool ct_xr_menu_pause() {
    if (!g_vrMenu || !g.running.load() || !overlay::is_open()) return false;
    const auto start = std::chrono::steady_clock::now();
    vr_logf("[ct menu] menu opened: game paused (panel %s)", g_menuPanel ? "on" : "off, CT_VR_MENU_PANEL=0");
    auto lastLog = start;
    menu_dist_load();  // s13b
    vr_opts_snapshot();  // s13c
    auto lastStick = start;
    unsigned long long lastMenu = g.menuFrames.load(), lastXr = g.xrFrames.load();
    while (g.running.load() && !g.stop.load() && overlay::is_open()) {
        if (g_menuPanel) gx2::ct_with_render_idle(menu_tick);
        const auto now = std::chrono::steady_clock::now();
        if (now - lastLog >= std::chrono::seconds(1)) {
            lastLog = now;
            vr_logf("[ct menu] open: %llu menu frames drawn (%llu total), %llu XR frames submitted", g.menuFrames.load() - lastMenu, g.menuFrames.load(),
                    g.xrFrames.load() - lastXr);
            lastMenu = g.menuFrames.load();
            lastXr = g.xrFrames.load();
        }
        {  // s13b: right stick up/down = panel further/nearer (the overlay ignores the right stick)
            const auto t = std::chrono::steady_clock::now();
            const float dt = std::fmin(std::chrono::duration<float>(t - lastStick).count(), 0.1f);
            lastStick = t;
            if (g_menuStick) {
                float v[input_map::kPadCount] = {};
                input::host_controller_values(v);
                const float y = v[input_map::kPadRSUp] - v[input_map::kPadRSDown];
                if (std::fabs(y) > 0.2f) {
                    const float s = (std::fabs(y) - 0.2f) / 0.8f * (y < 0 ? -1.0f : 1.0f);
                    g_menuDist.store(std::fmin(4.0f, std::fmax(0.5f, g_menuDist.load() + s * dt)));
                }
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(16));
    }
    vr_opts_close();  // s13c: log what changed, save once
    {  // s13b: remember the distance
        const float d = g_menuDist.load();
        vr_logf("[ct menu] distance %.2f m", d);
        hostui::post([d] { hostui::set("ct_vr_menu_dist", std::to_string(d)); });
    }
    g.menuShown = false;  // the frame loop stops sending the quad
    vr_logf("[ct menu] menu closed: game resumed after %.1f s", std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    return true;
}

// backend.cpp, right after hostui::load_saved_options() (main thread, before the overlay's first frame): s13c, the VR tab.
// CT_VR_MENU_TAB=0: no tab and no settings.ini values (as s13b).
void ct_xr_settings_init() {
    if (!wanted() || !g_vrMenu || env_off("CT_VR_MENU_TAB")) return;
    vr_opts_build();
    vr_opts_load();
    overlay::ext::add_tab(overlay::ext::Tab{"vr", "VR", vr_tab_draw, nullptr, nullptr}, "saves");
    vr_logf("[ct menu] VR tab registered (before Saves; CT_VR_MENU_TAB=0 removes it)");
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
    frame.table[0] = g_panX.load(std::memory_order_relaxed);  // s13l
    frame.table[1] = -g_layout.table[1] * g_reach.load() + height_offset();  // s10d: + the L1/R1 offset
    frame.table[2] = -g_layout.table[0] * g_reach.load() + g_panZ.load(std::memory_order_relaxed);  // s13l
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

// s13g, XR thread: the aim ray (g.local) -> X on the plane through the course anchor facing the head (fallback g_touchDepth along the ray)
// -> u,v 0..1 in view 0's picture (the head's midpoint, the left eye's turn and lens, as cursor_pixels). False: no head tracking / view / X behind.
bool laser_compute(const XrPosef& aim, double* X, double* uv, double* dist, bool* hitPlane, double* S, bool* beamOk, double* buv, double fixedS) {
    ViewSet v;
    CtVrFrame frame;
    if (!current_frame(v, frame)) return false;
    double sn, cs, ref[3];
    {
        std::lock_guard<std::mutex> lock(g.poseMutex);
        sn = g.refSin; cs = g.refCos;
        for (int i = 0; i < 3; ++i) ref[i] = g.refPos[i];
    }
    const XrFovf& f = v.eye[0].fov;
    const double tl = std::tan(f.angleLeft), tr = std::tan(f.angleRight), tu = std::tan(f.angleUp), td = std::tan(f.angleDown);
    if (!(tr - tl > 0.1 && tu - td > 0.1)) return false;
    double m0[9], mh[9];
    rotation(v.eye[0].pose.orientation, m0);
    rotation(aim.orientation, mh);
    const auto& a = v.eye[0].pose.position;
    const auto& b = v.eye[1].pose.position;
    const double P[3] = {0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z)};
    const double O[3] = {aim.position.x, aim.position.y, aim.position.z};
    const double D[3] = {-mh[2], -mh[5], -mh[8]};   // the aim pose looks down -z
    const double tx = frame.table[0], ty = frame.table[1], tz = frame.table[2];   // the anchor in the reference's frame -> g.local
    const double A[3] = {ref[0] + cs * tx + sn * tz, ref[1] + ty, ref[2] - sn * tx + cs * tz};
    double n[3] = {P[0] - A[0], P[1] - A[1], P[2] - A[2]};
    const double nl = std::sqrt(n[0] * n[0] + n[1] * n[1] + n[2] * n[2]);
    double s = fixedS > 0.0 ? fixedS : g_touchDepth;   // s13n
    bool hit = false;
    if (nl > 0.05 && !(fixedS > 0.0)) {
        for (double& c : n) c /= nl;
        const double nd = n[0] * D[0] + n[1] * D[1] + n[2] * D[2];
        if (std::fabs(nd) > 0.05) {
            const double cand = (n[0] * (A[0] - O[0]) + n[1] * (A[1] - O[1]) + n[2] * (A[2] - O[2])) / nd;
            if (cand > 0.05 && cand < 10.0) { s = cand; hit = true; }
        }
    }
    for (int k = 0; k < 3; ++k) X[k] = O[k] + s * D[k];
    const double w[3] = {X[0] - P[0], X[1] - P[1], X[2] - P[2]};
    double d[3];
    for (int i = 0; i < 3; ++i) d[i] = m0[i] * w[0] + m0[3 + i] * w[1] + m0[6 + i] * w[2];   // M^T w
    if (!(d[2] < -0.05)) return false;
    const double px = d[0] / -d[2], py = d[1] / -d[2];
    uv[0] = (px - tl) / (tr - tl);
    uv[1] = (tu - py) / (tu - td);
    *dist = s;
    *hitPlane = hit;
    *beamOk = false;   // s13h: the beam starts 6 cm in front of the hand
    if (g_laserBeam.load() && s > 0.15) {
        for (int k = 0; k < 3; ++k) S[k] = O[k] + 0.06 * D[k];
        *beamOk = beam_project(P, m0, tl, tr, tu, td, S, X, buv);
    }
    return std::isfinite(uv[0]) && std::isfinite(uv[1]);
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
    g_panX = 0.0; g_panZ = 0.0;  // s13l: a new course: the grab's pan back to 0
    if (g_unitsPerMetre.load() == g_defaultUnits.load() && g_reach.load() == 1.0) return;
    vr_logf("[ct vr] course size back to the default %.0f game units to a metre, distance x1 (%s; was %.0f, x%.2f)", g_defaultUnits.load(), why,
        g_unitsPerMetre.load(), g_reach.load());
    g_unitsPerMetre = g_defaultUnits.load();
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
    vr_logf("[ct turn] CT_VR_FP_TURN %s (%s; default toad, cam = view only, 0 = off)", g_fpTurnMode.load() == 0 ? "0" : g_fpTurnMode.load() == 1 ? "cam" : "toad",
        g_fpTurnMode == 0 ? "the right stick turns the game camera only, the view stays locked"
        : g_fpTurnMode == 1 ? "the view turns with the game camera while the right stick is held, Toad's facing untouched"
        : "the view turns with the game camera and Toad's front vector turns too");
    if (g_fpTurnMode == 2) vr_logf("[ct turn] Toad turns %.0f deg/s (CT_VR_FP_TURN_SPEED)", g_fpTurnSpeed.load());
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
struct CartAimFrame { double out[12] = {}, rot[9] = {}, head[3] = {}, units = 0.0; } g_cartAimFrame;   // s13n: g_drivenMutex, written with g_fpHeadFwd
bool ct_vr_fp_on() { return g_fpOn.load(std::memory_order_relaxed); }
bool ct_vr_cart_cam_on() { return g_cartOn.load(std::memory_order_relaxed); }  // s12m
bool ct_vr_fp_head_forward(double* fwd) {
    if (!fwd || !g_fpOn.load(std::memory_order_relaxed)) return false;   // s13o: first person only (the cart camera keeps the game's aim)
    std::lock_guard<std::mutex> lock(g_drivenMutex);
    if (g_fpHeadFwdFrame == ~0ull || g_gameFrames - g_fpHeadFwdFrame > 3) return false;
    for (int k = 0; k < 3; ++k) fwd[k] = g_fpHeadFwd[k];
    return true;
}
// s13n: 0 game, 1 gaze, 2 pointer (live). Game thread.
int ct_vr_cart_aim_mode() { return g_cartAimMode.load(std::memory_order_relaxed); }
// s13n: the right controller's ray in game world space: dirW unit, pointW the controller's place. The aim pose (g.poseMutex) and the driven frame
// (g_drivenMutex) are read one after the other, never nested. The eye rule: ref frame = Ry(ref) of g.local; view = rot^T (level V w + ...) = out w + t,
// so d_world = out3^T rot^T d_ref and P_world = out3^T (rot^T units (p_ref - head) - t).
bool ct_vr_cart_aim_target(double* dirW, double* pointW) {
    if (!dirW || !pointW || g_cartAimMode.load(std::memory_order_relaxed) != 2) return false;
    if (!g_fpOn.load(std::memory_order_relaxed)) return false;   // s13o: first person only
    XrPosef pose;
    double sn, cs, ref[3];
    {
        std::lock_guard<std::mutex> l(g.poseMutex);
        if (!g_cartAimPose.valid || std::chrono::steady_clock::now() - g_cartAimPose.stamp > std::chrono::milliseconds(300)) return false;
        pose = g_cartAimPose.pose;
        sn = g.refSin; cs = g.refCos;
        for (int i = 0; i < 3; ++i) ref[i] = g.refPos[i];
    }
    double mh[9];
    rotation(pose.orientation, mh);
    const double D[3] = {-mh[2], -mh[5], -mh[8]};
    const double dp[3] = {pose.position.x - ref[0], pose.position.y - ref[1], pose.position.z - ref[2]};
    const double pr[3] = {cs * dp[0] - sn * dp[2], dp[1], sn * dp[0] + cs * dp[2]};
    const double dr[3] = {cs * D[0] - sn * D[2], D[1], sn * D[0] + cs * D[2]};
    CartAimFrame a;
    {
        std::lock_guard<std::mutex> lock(g_drivenMutex);
        if (g_fpHeadFwdFrame == ~0ull || g_gameFrames - g_fpHeadFwdFrame > 3) return false;
        a = g_cartAimFrame;
    }
    if (!(a.units > 0.0)) return false;
    double dv[3], pv[3];
    for (int r = 0; r < 3; ++r) {
        dv[r] = pv[r] = 0.0;
        for (int i = 0; i < 3; ++i) {
            dv[r] += a.rot[3 * i + r] * dr[i];
            pv[r] += a.rot[3 * i + r] * a.units * (pr[i] - a.head[i]);
        }
    }
    for (int k = 0; k < 3; ++k) {
        dirW[k] = pointW[k] = 0.0;
        for (int r = 0; r < 3; ++r) {
            dirW[k] += a.out[4 * r + k] * dv[r];
            pointW[k] += a.out[4 * r + k] * (pv[r] - a.out[4 * r + 3]);
        }
    }
    const double n = std::sqrt(dirW[0] * dirW[0] + dirW[1] * dirW[1] + dirW[2] * dirW[2]);   // `out` is a rotation, normalised anyway
    if (!(n > 1e-6) || !std::isfinite(n + pointW[0] + pointW[1] + pointW[2])) return false;
    for (int k = 0; k < 3; ++k) dirW[k] /= n;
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
            double oldP[3];  // s13c
            std::memcpy(oldP, an.p, sizeof oldP);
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
            if (g_recentreGlide.load(std::memory_order_relaxed)) {  // s13c: glide (1 s) to the new anchor instead of the jump
                double tgt[3];
                std::memcpy(tgt, an.p, sizeof tgt);
                std::memcpy(an.p, oldP, sizeof oldP);
                glideTo(tgt[0], tgt[1], tgt[2]);
            }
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
            g_gameFrame.table[2] = -(g_layout.table[0] * g_reach.load() * (1.0 - lift) + (g_layout.hud[0] + 0.05) * lift) + g_panZ.load() * (1.0 - lift);  // s13l: + the grab's pan
            g_gameFrame.table[0] = g_panX.load() * (1.0 - lift);  // s13l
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
    if (g_fpOn.load(std::memory_order_relaxed) && g_fpHeadFwdFrame != g_gameFrames) {  // s12f (g_drivenMutex is held); s13o: first person only again
        const double fx = -double(out[8]), fy = -double(out[9]), fz = -double(out[10]);
        const double n = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (n > 1e-6) {
            g_fpHeadFwd[0] = fx / n;
            g_fpHeadFwd[1] = fy / n;
            g_fpHeadFwd[2] = fz / n;
            g_fpHeadFwdFrame = g_gameFrames;
            for (int k = 0; k < 12; ++k) g_cartAimFrame.out[k] = double(out[k]);   // s13n
            for (int k = 0; k < 9; ++k) g_cartAimFrame.rot[k] = rot[k];
            for (int k = 0; k < 3; ++k) g_cartAimFrame.head[k] = head[k];
            g_cartAimFrame.units = f.unitsPerMetre;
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

// s13k: input_sdl.cpp update(), every poll, before the virtual pad is merged: the SDL pads' RT
void ct_xr_sdl_rt(float rt) { g_sdlRt.store(rt, std::memory_order_relaxed); }

// s13f: input_sdl.cpp update() (present loop thread, every poll): the Frame controllers as one more pad. False: nothing pressed / not live
// (CT_VR_XRPAD=0, not FOCUSED, no sync for 100 ms). A button pressed since the last read counts once even if already released.
bool ct_xr_virtual_pad(float* d) {
    if (!g_xrpadOn) return false;
    std::lock_guard<std::mutex> l(g_padShared.m);
    if (!g_padShared.live || std::chrono::steady_clock::now() - g_padShared.stamp > std::chrono::milliseconds(100)) {
        std::fill(std::begin(g_padShared.pend), std::end(g_padShared.pend), false);
        return false;
    }
    for (int p = 0; p < input_map::kPadCount; ++p) {
        d[p] = g_padShared.pend[p] ? std::fmax(g_padShared.cur[p], 1.0f) : g_padShared.cur[p];
        g_padShared.pend[p] = false;
    }
    return true;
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
    if (g_vrMenu) {  // s13a: a quick tap of Minus (under 0.4 s) opens the Settings overlay; the game never sees Minus (input.h kMinus 0x0004)
        static bool was = false;
        static std::chrono::steady_clock::time_point t0;
        const bool down = (*buttons & 0x0004u) != 0;
        if (overlay::is_open()) {
            was = false;
        } else if (down && !was) {
            was = true;
            t0 = std::chrono::steady_clock::now();
        } else if (!down && was) {
            was = false;
            const double held = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (held < 0.4) {
                vr_logf("[ct menu] Minus tap (%.2f s): opening Settings", held);
                overlay::set_open(true);
            }
        }
        *buttons &= ~0x0004u;
    }
    {   // s13n: the mine-cart ride in pointer mode: Frame RT (> 0.5) = the game's A (input.h kA 0x8000; CT_VR_CART_AIM_BIT=<hex>), ZR hidden. The Xbox pad is untouched.
        static bool rideLogged = false, aLogged = false;
        static const uint32_t abit = [] { const char* e = std::getenv("CT_VR_CART_AIM_BIT"); const unsigned long v = e && *e ? std::strtoul(e, nullptr, 16) : 0; return v ? uint32_t(v) : 0x8000u; }();
        const bool view = g_fpOn.load() || g_cartOn.load();
        const bool ride = view && ct_truck_active();
        const int mode = g_cartAimMode.load();
        const bool fpRide = ride && g_fpOn.load();   // s13o: the override (beam, RT = A, no touch) only in first person
        g_cartPtrRide.store(fpRide && mode == 2);
        if (ride) {
            if (!rideLogged) {
                rideLogged = true;
                LOG("[ct cart aim] ride: mode %s, view %s%s", mode == 2 ? "pointer" : mode == 1 ? "gaze" : "game", g_fpOn.load() ? "FP" : "3rd",
                    !fpRide ? " (3rd person: the game's own aim)" : mode == 2 ? " (Frame RT = A, no touch, beam shows)" : "");
            }
            if (mode == 2 && fpRide && g_xrpadOn) {
                const float rt = g_frameRt.load(std::memory_order_relaxed);
                if (rt > 0.3f) *buttons &= ~0x40u;
                if (rt > 0.5f) {
                    *buttons |= abit;
                    if (!aLogged) { aLogged = true; LOG("[ct cart aim] first Frame RT -> A (VPAD bit 0x%04X) this ride", abit); }
                }
            }
        } else {
            rideLogged = aLogged = false;
        }
    }
    const bool pressed = (*buttons & 0x00040000u) != 0;  // input.h kStickL: the left stick pressed in
    static bool told = false;
    if (!told) {
        told = true;
        LOG("[ct follow] CT_VR_TOAD_FOLLOW %s (follow starts %s; L3 tap toggles; dead zone %.0f units, time constant %.2f s); "
            "[ct height] CT_VR_PAD_HEIGHT %s (R1 raise view / course down, L1 lower view / course up, 0.3 m/s; offset %+.2f m)",
            g_followAllowed ? "on" : "off", g_followOn.load() ? "on" : "off", g_followDead.load(), g_followTau.load(), g_padHeight ? "on" : "off",
            g_heightOffset.load());
        LOG("[ct follow] height follow %s (CT_VR_FOLLOW_HEIGHT; time constant %.2f s, dead zone %.0f units)",
            g_followHeight.load() ? "on" : "off", g_followHeightTau.load(), g_followHeightDead.load());
        LOG("[ct fp] CT_VR_FP %s (L2 toggles first person in a course; L1/R1 there = eye down/up (30..200, kept in save/ct_vr_fp.txt); Toad's eye %.0f units, player's eye %.2f m if no floor space, "
            "units override %.1f, smoothing %.2f, forward %.0f units)",
            g_fpAllowed ? "on" : "off", g_fpEye.load(), g_fpPlayerEye, g_fpUnitsEnv, g_fpSmooth, g_fpForward);
        LOG("[ct cart] CT_VR_CART_CAM %s%s (the mine-cart ride: the eye at the game camera, world yaw follows its heading, tau %.2f s; right stick left/right turns "
            "%.0f deg/s, up/down size off; L1/R1 = eye height; FP (L2) overrides)", g_cartMode ? "path" : "off", g_cartChaseAsked ? " ('chase' asked: not written)" : "",
            g_cartYawTau, g_cartStickSpeed);
        LOG("[ct touch] CT_VR_TOUCH_CURSOR %s (hold ZR: right stick moves the cursor, the pad's bottom button or L1 = touch; speed %.2f picture widths/s, "
            "cursor drawn %.1f m in front of the head; recentre at each ZR press %s; head follow %.2f)", g_touchCursor.load() ? "on" : "off", g_touchSpeed.load(),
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
        bool zrCur = (*buttons & 0x40u) != 0;
        if (zrCur && !g_xrpadCursor && g_xrpadOn && g_sdlRt.load(std::memory_order_relaxed) <= 0.3f) {  // s13k: ZR from the Frame only
            zrCur = false;
            static auto lastSup = std::chrono::steady_clock::now() - std::chrono::seconds(10);
            if (g_touchCursor && !wasOn && now - lastSup >= std::chrono::seconds(5)) {
                lastSup = now;
                LOG("[ct xrpad] R2 cursor start suppressed: the RT is the Frame's (CT_VR_XRPAD_CURSOR=0)");
            }
        }
        if (g_touchCursor && zrCur) {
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
            g_curU = float(std::fmin(1.0, std::fmax(0.0, double(g_curU.load()) + dead(*rx) * g_touchSpeed.load() * dt)));
            g_curV = float(std::fmin(1.0, std::fmax(0.0, double(g_curV.load()) - dead(*ry) * g_touchSpeed.load() * dt)));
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
    if (g.running && g_cartPtrRide.load(std::memory_order_relaxed)) return;   // s13n: pointer aim during the ride: no touch from the laser or the cursor
    if (g.running && g_laserOn && g_lasVis.load()) {  // s13g: the laser: down while the trigger is held inside the picture
        *touch = g_lasDown.load();
        *tx = g_lasU.load();
        *ty = g_lasV.load();
        return;
    }
    if (!g.running || !g_touchCursor || !g_curOn.load()) return;
    *touch = g_curDown.load();
    *tx = g_curU.load();
    *ty = g_curV.load();
}
#endif  // CT_OPENXR
