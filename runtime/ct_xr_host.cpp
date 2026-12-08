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
#include "gfx/stereo.h"
#define XR_USE_GRAPHICS_API_VULKAN
#include <vulkan/vulkan.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace gfxvk { std::mutex& graphics_queue_mutex(); }  // the renderer's queue lock (pod_commands.cpp)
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
    std::atomic<bool> hasPicture{false};   // a released picture can be shown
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
std::atomic<bool> g_showingCourse{false};  // frame loop: the head-tracked view is up (not the menu screen)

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
        LOG("[ct vr] a View the game uploads is not bit for bit the driven one (it is within 0.02 units): taken as that one");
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
        LOG("[ct vr] course size %.0f game units to a metre, distance x%.2f, menu screen x%.2f", g_unitsPerMetre.load(),
            g_reach.load(), g_screenScale.load());
        save_scale();
    }
}

const char* result_text(XrResult r) {
    static thread_local char text[XR_MAX_RESULT_STRING_SIZE];
    if (g.instance && XR_SUCCEEDED(xrResultToString(g.instance, r, text))) return text;
    std::snprintf(text, sizeof text, "XrResult %d", int(r));
    return text;
}
bool ok(XrResult r, const char* what) {
    if (XR_SUCCEEDED(r)) return true;
    LOG("[ct vr] %s failed: %s", what, result_text(r));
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
        LOG("[ct vr] the active VR runtime has no %s; running flat", XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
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
    if (XR_SUCCEEDED(xrGetInstanceProperties(g.instance, &ip)))
        LOG("[ct vr] runtime: %s %u.%u.%u", ip.runtimeName, XR_VERSION_MAJOR(ip.runtimeVersion),
            XR_VERSION_MINOR(ip.runtimeVersion), XR_VERSION_PATCH(ip.runtimeVersion));
    XrSystemGetInfo si{XR_TYPE_SYSTEM_GET_INFO};
    si.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    if (!ok(xrGetSystem(g.instance, &si, &g.system), "finding the headset (is it connected and awake?)")) {
        xrDestroyInstance(g.instance);
        g.instance = XR_NULL_HANDLE;
        return false;
    }
    XrSystemProperties sp{XR_TYPE_SYSTEM_PROPERTIES};
    if (XR_SUCCEEDED(xrGetSystemProperties(g.instance, g.system, &sp)))
        LOG("[ct vr] headset: %s (vendor %u), largest image %ux%u, position tracking %s", sp.systemName, sp.vendorId,
            sp.graphicsProperties.maxSwapchainImageWidth, sp.graphicsProperties.maxSwapchainImageHeight,
            sp.trackingProperties.positionTracking ? "yes" : "no");
    uint32_t views = 0;
    xrEnumerateViewConfigurationViews(g.instance, g.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &views, nullptr);
    std::vector<XrViewConfigurationView> vc(views, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
    if (views && XR_SUCCEEDED(xrEnumerateViewConfigurationViews(g.instance, g.system,
            XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, views, &views, vc.data())))
        for (uint32_t i = 0; i < views; ++i)
            LOG("[ct vr] eye %u: recommended image %ux%u (largest %ux%u), %u samples", i, vc[i].recommendedImageRectWidth,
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
        LOG("[ct vr] the runtime accepts Vulkan %u.%u to %u.%u", XR_VERSION_MAJOR(req.minApiVersionSupported),
            XR_VERSION_MINOR(req.minApiVersionSupported), XR_VERSION_MAJOR(req.maxApiVersionSupported),
            XR_VERSION_MINOR(req.maxApiVersionSupported));
    return true;
}

double degrees(float radians) { return double(radians) * 57.29577951308232; }

// The headset's frame loop (P4.5a: empty frames) and the session's life, on its own thread.
void frame_loop() {
    bool running = false, loggedViews = false, loggedRate = false;
    int shownAs = -1, layerLogs = 0;  // 1: around the player, 0: on the screen
    int failures = 0;  // in a row: the loop gives up after 20
    while (!g.stop) {
        XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
        while (xrPollEvent(g.instance, &event) == XR_SUCCESS) {
            if (event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                const auto& changed = *reinterpret_cast<XrEventDataSessionStateChanged*>(&event);
                LOG("[ct vr] session state %d", int(changed.state));
                if (changed.state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    running = ok(xrBeginSession(g.session, &bi), "starting the VR session");
                    g.running = running;
                    if (running) {
                        stereo::set_mode(stereo::FullSBS);  // both eyes' pictures (ct_stereo.cpp)
                        if (stereo::requestedDepth.load() < 0.05f) stereo::set_depth(1.0f);  // 0 would leave both eyes alike
                        LOG("[ct vr] VR session running; 3D output set to Full SBS for the headset");
                    }
                } else if (changed.state == XR_SESSION_STATE_STOPPING) {
                    running = false;
                    g.running = false;
                    ok(xrEndSession(g.session), "ending the VR session");
                } else if (changed.state == XR_SESSION_STATE_EXITING || changed.state == XR_SESSION_STATE_LOSS_PENDING) {
                    LOG("[ct vr] the runtime closed the session; the game continues flat");
                    return;
                }
            } else if (event.type == XR_TYPE_EVENT_DATA_REFERENCE_SPACE_CHANGE_PENDING) {
                // the headset's own recentre moved the seated space: start again from the head
                std::lock_guard<std::mutex> lock(g.poseMutex);
                g.recentre = true;
            } else if (event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
                LOG("[ct vr] the VR runtime is going away; the game continues flat");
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
        const XrResult r8 = xrWaitFrame(g.session, nullptr, &fs);
        const bool waited8 = XR_SUCCEEDED(r8);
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
                LOG("[ct vr timing] 3 s: %u headset frames (%u not to be drawn); loop interval avg %.2f max %.2f ms, %u over 12 ms; "
                    "xrWaitFrame avg %.2f max %.2f; queue lock wait at begin avg %.2f max %.2f (%u over 4 ms), at end avg %.2f max %.2f "
                    "(%u over 4 ms); xrEndFrame avg %.2f max %.2f; pictures handed to the headset %u; render thread: queue lock wait in "
                    "record avg %.2f max %.2f, eye image wait avg %.2f max %.2f, queue lock wait in hand-back avg %.2f max %.2f",
                    xrt::loop.n + 1, xrt::noRender, xrt::loop.avg(), xrt::loop.max, xrt::loop.over, xrt::waitFrame.avg(),
                    xrt::waitFrame.max, xrt::beginLock.avg(), xrt::beginLock.max, xrt::beginLock.over, xrt::endLock.avg(),
                    xrt::endLock.max, xrt::endLock.over, xrt::endFrame.avg(), xrt::endFrame.max, xrt::fresh, xrt::recordLock.avg(),
                    xrt::recordLock.max, xrt::imageWait.avg(), xrt::imageWait.max, xrt::submittedLock.avg(), xrt::submittedLock.max);
                xrt::loop = xrt::waitFrame = xrt::beginLock = xrt::endLock = xrt::endFrame = xrt::Stat{};
                xrt::recordLock = xrt::imageWait = xrt::submittedLock = xrt::Stat{};
                xrt::noRender = xrt::fresh = 0;
            }
        }
        if (!waited8) {
            ok(r8, "waiting for the headset's frame");
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        if (!loggedRate && fs.predictedDisplayPeriod > 0) {
            loggedRate = true;
            LOG("[ct vr] headset refresh %.1f Hz", 1e9 / double(fs.predictedDisplayPeriod));
        }
        {
            const auto t8 = xrt::clk::now();
            std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
            { std::lock_guard<std::mutex> l8(xrt::m); xrt::beginLock.add(xrt::ms(xrt::clk::now() - t8), 4.0); }
            if (!ok(xrBeginFrame(g.session, nullptr), "beginning a headset frame") && ++failures > 20) {
                LOG("[ct vr] the VR runtime keeps failing; VR stopped, the game continues flat");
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
                    LOG("[ct vr] F7: saving the next 120 frames as screenshots, with a trace of their matrices");
                }
                was = down;
            }
            {
                static bool was = false;
                const bool down = key_down(0x75 /* VK_F6 */);
                if (down && !was && g_burst.load() <= 0 && g_truth.load() <= 0) {
                    g_truth = 120;
                    g_burst = 120;
                    LOG("[ct vr] F6: comparison capture, 120 frames with the head pose frozen: 4 frames as usual, 4 from the left eye, 4 from the right eye, in turn");
                }
                was = down;
            }
            size_controls(fs.predictedDisplayPeriod > 0 ? double(fs.predictedDisplayPeriod) * 1e-9 : 1.0 / 90.0);
            const XrViewStateFlags tracked = XR_VIEW_STATE_POSITION_VALID_BIT | XR_VIEW_STATE_ORIENTATION_VALID_BIT;
            if (XR_SUCCEEDED(xrLocateViews(g.session, &li, &vs, 2, &n, v)) && n == 2 &&
                (vs.viewStateFlags & tracked) == tracked) {
                if (!loggedViews) {
                    loggedViews = true;
                    const auto& a = v[0].pose.position;
                    const auto& b = v[1].pose.position;
                    const double ipd = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
                    for (int i = 0; i < 2; ++i)
                        LOG("[ct vr] eye %d field of view: left %.1f, right %.1f, up %.1f, down %.1f degrees", i,
                            degrees(v[i].fov.angleLeft), degrees(v[i].fov.angleRight), degrees(v[i].fov.angleUp),
                            degrees(v[i].fov.angleDown));
                    LOG("[ct vr] eye distance %.1f mm; head %.2f m above the start point", ipd * 1000.0, (a.y + b.y) * 0.5);
                    LOG("[ct vr] head tracking %s; %.0f game units to a metre (right stick up/down; with L3 held: nearer/farther; Home resets); "
                        "course model %.2f m ahead, %.2f m below the eyes, %s; HUD panel %s (%.1f m away, %.1f m wide); "
                        "%s; F8 recentres",
                        g_headTracking ? "on" : "off (CT_VR_HEAD=0)", g_unitsPerMetre.load(), g_layout.table[0],
                        g_layout.table[1], g_level ? "level" : "along the game camera's axis",
                        g_layout.hudOn ? "on" : "off", g_layout.hud[0], g_layout.hud[1],
                        g_sharedFov ? "both eyes draw one shared frustum" : "each eye draws its own frustum");
                }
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
                    LOG("[ct vr] recentred: head at (%.2f, %.2f, %.2f) m, turned %.0f degrees", g.refPos[0], g.refPos[1],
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
        std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
        { std::lock_guard<std::mutex> l8(xrt::m); xrt::endLock.add(xrt::ms(xrt::clk::now() - t8end), 4.0); }
        if (fs.shouldRender && g.hasPicture && g.shownTracked) {
            for (int eye = 0; eye < 2; ++eye) {
                eyes[eye].pose = g.shown.eye[eye].pose;
                eyes[eye].fov = g.shown.eye[eye].fov;
                eyes[eye].subImage.swapchain = g.swapchain[eye];
                eyes[eye].subImage.imageRect = {{0, 0}, {int32_t(g.width), int32_t(g.height)}};
            }
            projection.space = g.local;
            projection.viewCount = 2;
            projection.views = eyes;
            layers[0] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&projection);
            ei.layerCount = 1;
            ei.layers = layers;
        } else if (fs.shouldRender && g.hasPicture) {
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
                LOG("[ct vr] 3 s: camera worked out %u times, %u different Views; pictures with their own eyes %u, with newer eyes %u, "
                    "not from a driven camera %u", g_countUpdates.exchange(0), g_countViews.exchange(0), g_countPictures.exchange(0),
                    g_countLost.exchange(0), g_countFlat.exchange(0));
            }
        }
        if (g.hasPicture && int(g.shownTracked) != shownAs && layerLogs < 12) {
            shownAs = int(g.shownTracked);
            ++layerLogs;
            LOG("[ct vr] showing the game %s", shownAs ? "around you, head-tracked" : "on the stereo screen (no course camera)");
        }
        const auto t8ef = xrt::clk::now();
        const bool ended8 = ok(xrEndFrame(g.session, &ei), "submitting a headset frame");
        { std::lock_guard<std::mutex> l8(xrt::m); xrt::endFrame.add(xrt::ms(xrt::clk::now() - t8ef), 4.0); }
        if (ended8) failures = 0;
        else if (++failures > 20) {
            LOG("[ct vr] the VR runtime keeps failing; VR stopped, the game continues flat");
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
    else LOG("[ct vr] Vulkan refused the instance the VR runtime asked for (VkResult %d)", int(vk));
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
        LOG("[ct vr] the game chose another GPU than the headset's (setting or WWHD_VK_DEVICE); running flat");
        return false;
    }
    XrVulkanDeviceCreateInfoKHR ci{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
    ci.systemId = g.system;
    ci.pfnGetInstanceProcAddr = getProc;
    ci.vulkanPhysicalDevice = physical;
    ci.vulkanCreateInfo = createInfo;
    VkResult vk = VK_SUCCESS;
    if (!ok(g.createDevice(g.instance, &ci, out, &vk), "creating the Vulkan device through the VR runtime"))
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
    XrSessionCreateInfo si{XR_TYPE_SESSION_CREATE_INFO};
    si.next = &binding;
    si.systemId = g.system;
    if (!ok(xrCreateSession(g.instance, &si, &g.session), "opening the VR session")) return;
    XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    rs.poseInReferenceSpace.orientation.w = 1;
    if (!ok(xrCreateReferenceSpace(g.session, &rs, &g.local), "creating the seated reference space")) return;
    ct_stereo_set_lookup(camera_lookup);
    LOG("[ct vr] VR session opened; waiting for the headset");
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
        LOG("[ct vr] the headset offers no 8-bit RGBA image format; no picture");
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
    LOG("[ct vr] eye images %ux%u, Vulkan format %d (game picture format %d, %s values)", g.width, g.height,
        int(g.format), int(source), linearValues ? "linear" : "display-encoded");
    return true;
}
}  // namespace

// backend.cpp present(), TV screen, after its composition is recorded (render thread): blit each eye's
// finished picture into that eye's swapchain image, in the renderer's command buffer.
void ct_xr_record() {
    using namespace gfxvk;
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
        std::lock_guard<std::mutex> queue(graphics_queue_mutex());
        { std::lock_guard<std::mutex> l8(xrt::m); xrt::recordLock.add(xrt::ms(xrt::clk::now() - t8), 4.0); }
        if (g.swapchain[0] && (extent[0].width != g.pictureWidth || extent[0].height != g.pictureHeight)) {
            // the game picture changed size (resolution setting, or the eye-shaped targets coming on):
            // new eye images. Nothing is acquired here, and the frame loop reads them under this lock.
            for (auto& sc : g.swapchain) {
                if (sc) xrDestroySwapchain(sc);
                sc = XR_NULL_HANDLE;
            }
            g.hasPicture = false;
            g.format = VK_FORMAT_UNDEFINED;
        }
        if (!make_swapchains(source[0]->fmt.pixel, R.tv.scanSrgb, extent[0])) return;
        for (int eye = 0; eye < 2; ++eye) {
            XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
            if (!ok(xrAcquireSwapchainImage(g.swapchain[eye], &ai, &index[eye]), "taking an eye image")) return;
            g.acquired[eye] = true;
            XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
            wi.timeout = 100000000;  // 100 ms
            const auto t8w = xrt::clk::now();
            const bool got8 = ok(xrWaitSwapchainImage(g.swapchain[eye], &wi), "waiting for an eye image");
            { std::lock_guard<std::mutex> l8(xrt::m); xrt::imageWait.add(xrt::ms(xrt::clk::now() - t8w), 4.0); }
            if (!got8) return;
        }
    }
    // this picture was drawn for these eyes; with no course camera in it, it is a flat picture
    g.recorded = g.drawing;
    g.recordedTracked = g.drawing.valid && trackedDraws > 0;
    if (!drivenSerial) ++g_countFlat;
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
        ++(found ? g_countPictures : g_countLost);
        if (!found) {
            static int reported = 0;
            if (reported < 10) {
                ++reported;
                LOG("[ct vr] the eyes of driven frame %u are gone (newest %u): its picture goes out with newer ones", drivenSerial,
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
            LOG("[ct vr] eye images: %s", flatPicture ? "flat picture, both eyes from the right eye's image" : "each eye its own image");
        }
    }
    if (flatPicture) {
        source[0] = source[1];
        extent[0] = extent[1];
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
    const auto t8 = xrt::clk::now();
    std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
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
        const VkResult idle = vkQueueWaitIdle(R.queue);
        static bool reported = false;
        if (idle != VK_SUCCESS && !reported) {
            reported = true;
            LOG("[ct vr] waiting for the GPU before handing the eye images back failed (VkResult %d)", int(idle));
        }
    }
    bool both = true;
    for (int eye = 0; eye < 2; ++eye) {
        if (!g.acquired[eye]) { both = false; continue; }
        XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        both &= ok(xrReleaseSwapchainImage(g.swapchain[eye], &ri), "handing an eye image back");
        g.acquired[eye] = false;
    }
    if (both) {
        { std::lock_guard<std::mutex> l8(xrt::m); ++xrt::fresh; }
        g.shown = g.recorded;
        g.shownTracked = g.recordedTracked;
    }
    if (both && !g.hasPicture.exchange(true)) LOG("[ct vr] first picture sent to the headset");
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
    frame.level = g_level;
    frame.table[0] = 0;
    frame.table[1] = -g_layout.table[1] * g_reach.load() + height_offset();  // s10d: + the L1/R1 offset
    frame.table[2] = -g_layout.table[0] * g_reach.load();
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
    LOG("[ct vr] course size back to the default %.0f game units to a metre, distance x1 (%s; was %.0f, x%.2f)", g_defaultUnits, why,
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
}  // namespace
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
                LOG("[ct vr] course %s: anchor (%.0f, %.0f, %.0f); objects seen from (%.0f, %.0f, %.0f) to (%.0f, %.0f, %.0f) in %u frames; "
                    "game camera %08X at (%.0f, %.0f, %.0f), target %.0f units ahead%s",
                    what, an.gliding ? an.to[0] : an.p[0], an.gliding ? an.to[1] : an.p[1], an.gliding ? an.to[2] : an.p[2], box->lo[0], box->lo[1],
                    box->lo[2], box->hi[0], box->hi[1], box->hi[2], box->frames, camera, cam[0], cam[1], cam[2], double(targetAway),
                    believable ? "" : " (not believable)");
            else
                LOG("[ct vr] course %s: anchor (%.0f, %.0f, %.0f); no objects seen; game camera %08X at (%.0f, %.0f, %.0f), target %.0f units ahead%s",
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
                LOG("[ct vr] the course's opening iris: the game's point on Captain Toad (%.0f, %.0f, %.0f) held straight ahead at eye height",
                    headPt[0], headPt[1], headPt[2]);
            }
            if (!now && opening) {
                double toad[3];
                if (toad_point(toad)) glideTo(toad[0], toad[1], toad[2]);
                liftFrom = g_gameFrames;
                LOG("[ct vr] the opening close-up is over: Captain Toad's middle to the table point over one second");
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
                        LOG("[ct vr] the opening close-up framed as in the flat game: %.0f game units to a metre (game camera %.0f units from his head)",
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
                    }
                }
            } else {
                followFrame = 0;
            }
        }
        for (int r = 0; r < 3; ++r)
            held[r] = double(view[4 * r]) * an.p[0] + double(view[4 * r + 1]) * an.p[1] + double(view[4 * r + 2]) * an.p[2] + double(view[4 * r + 3]);
    }
    // levelling, as ct_stereo.cpp does it
    double level[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    if (f.level) {
        const double up[3] = {view[1], view[5], view[9]};
        double ahead[3] = {up[2] * up[0], up[2] * up[1], up[2] * up[2] - 1.0};
        const double h = std::sqrt(ahead[0] * ahead[0] + ahead[1] * ahead[1] + ahead[2] * ahead[2]);
        if (h > 0.05) {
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
                LOG("[ct vr] two Views in game frame %llu: camera %08X against the frame's first %08X: game Views %.3f degrees and %.1f units apart, "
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
        LOG("[ct vr] driving the game's camera from the headset (%s; the course %s)",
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
    std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
    for (auto& sc : g.swapchain)
        if (sc) xrDestroySwapchain(sc);
    if (g.local) xrDestroySpace(g.local);
    if (g.session) xrDestroySession(g.session);
    xrDestroyInstance(g.instance);
    g.local = XR_NULL_HANDLE;
    g.session = XR_NULL_HANDLE;
    g.instance = XR_NULL_HANDLE;
    LOG("[ct vr] VR session closed");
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
        return;
    }
    const bool pressed = (*buttons & 0x00040000u) != 0;  // input.h kStickL: the left stick pressed in
    static bool told = false;
    if (!told) {
        told = true;
        LOG("[ct follow] CT_VR_TOAD_FOLLOW %s (follow starts %s; L3 tap toggles; dead zone %.0f units, time constant %.2f s); "
            "[ct height] CT_VR_PAD_HEIGHT %s (L1 lower, R1 raise, 0.3 m/s; offset %+.2f m)",
            g_followAllowed ? "on" : "off", g_followOn.load() ? "on" : "off", g_followDead, g_followTau, g_padHeight ? "on" : "off",
            g_heightOffset.load());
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
    {  // s10d: L1 (kL 0x20) lowers, R1 (kR 0x10) raises the course while held; the game does not see them (only while the course is shown)
        static auto last = std::chrono::steady_clock::now();
        static bool changing = false;
        const auto now = std::chrono::steady_clock::now();
        const double dt = std::fmin(std::chrono::duration<double>(now - last).count(), 0.05);
        last = now;
        int dir = 0;
        if (g_padHeight && g_showingCourse) {
            dir = ((*buttons & 0x10u) ? 1 : 0) - ((*buttons & 0x20u) ? 1 : 0);
            *buttons &= ~0x30u;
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
    *ry = 0;
    if (pressed) *rx = 0;
}
#endif  // CT_OPENXR
