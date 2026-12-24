// Captain Toad's frame start. The profile's hook list (profiles/*.json "hooks", tools/recompile.py)
// routes the game's per-frame function through hook_<address>: v16 0x02420F10 (USA and EUR share this
// code's layout; Cemu's KinopioAspectUWv16 patch uses one set of addresses for every v16 region), which runs the game
// logic, draws and swaps the TV/GamePad buffers, and which the main loop calls once a frame. Its entry
// is the point where save states are made and loaded (savestate.cpp ss::ct_service): the main thread
// is there on every frame with the same call chain, and the other game threads can be parked.
// Built only into the full reference runtime (CT_EXTRA_SOURCES).
#include "runtime.h"
#include "aspect.h"

#include "audio_out.h"

#include <SDL3/SDL.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#include <vector>

namespace ss { void ct_service(Cpu* c); }  // savestate.cpp, Captain Toad additions (tools/patch_runtime.py)

// weak: a build of another region has no such hook and no such function
extern "C" __attribute__((weak)) void f_02420F10_orig(Cpu* c);
// TV aspect ratio (Settings > Graphics > Aspect ratio, aspect.cpp): the runtime widens the screen-shaped
// render targets; the game's side is what Cemu's Resolution pack patches (KinopioAspectUWv16): three
// 16:9 constants in .rodata, written here at the start of each frame, and the camera aspect below.
static constexpr float kCtBaseAspect = 16.0f / 9.0f;
static void ct_aspect_constants() {
    static const uint32_t addresses[] = {0x100A2D38u, 0x100C0164u, 0x100D982Cu};
    static float written = kCtBaseAspect;
    static bool usable = [] {
        for (uint32_t a : addresses)
            if (u32_as_f32(ld32(a)) != kCtBaseAspect) {
                LOG("[aspect] constant at %08X is not 16:9: Captain Toad's aspect stays 16:9", a);
                return false;
            }
        return true;
    }();
    const float want = aspect::game();
    if (!usable || want == written) return;
    for (uint32_t a : addresses) st32(a, f32_as_u32(want));
    written = want;
}

// Save states need the frame hook: only a build whose profile hooks 0x02420F10 (USA and EUR v16) has the
// original function. A build without it never reaches ct_service, so
// a save request would wait for ever: the Saves tab says so instead (tools/runtime_patches/ui.py).
extern "C" bool ct_save_states_available() { return f_02420F10_orig != nullptr; }

// Background pause (Android): when the app leaves the screen the game's main thread waits here, at the
// start of the frame, until it is back, so the game does not go on playing unseen. Measured on the S25
// before this: the game kept running while away, and the audio device, paused by the system, came back
// with its 680 ms queue full of old sound; the queue is dropped when the game goes on. The events come
// through an event watch (SDL's event queue is not read while the app is in the background).
// CT_NO_BACKGROUND_PAUSE=1 turns it off.
static std::atomic<bool> g_ct_background{false};
static bool SDLCALL ct_lifecycle_watch(void*, SDL_Event* e) {
    if (e->type == SDL_EVENT_WILL_ENTER_BACKGROUND || e->type == SDL_EVENT_DID_ENTER_BACKGROUND)
        g_ct_background.store(true);
    else if (e->type == SDL_EVENT_DID_ENTER_FOREGROUND)
        g_ct_background.store(false);
    return true;
}
static void ct_background_pause() {
    static const bool watching = [] {
        if (std::getenv("CT_NO_BACKGROUND_PAUSE")) return false;
        return SDL_AddEventWatch(ct_lifecycle_watch, nullptr);
    }();
    if (!watching || !g_ct_background.load()) return;
    LOG("[ct] app in the background: game paused");
    const auto start = std::chrono::steady_clock::now();
    while (g_ct_background.load()) std::this_thread::sleep_for(std::chrono::milliseconds(20));
    audio::flush();
    LOG("[ct] app in the foreground: game resumed after %.1f s, audio queue dropped",
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
}

// Captain Toad VR (runtime/ct_xr_host.cpp); weak: absent unless built
__attribute__((weak)) void ct_xr_game_frame();
__attribute__((weak)) bool ct_xr_menu_pause();  // s13a: parks the game while the VR menu is open; true if it did
__attribute__((weak)) int ct_xr_drive_camera(float* view, float pivot, float* lens, unsigned camera);
__attribute__((weak)) double ct_xr_fp_near_units(double* metres);  // s11p: first person's near plane, game units (0: none)

// The game's lens for a layer (0 TV, 1 GamePad). The object hook_023734F8 leaves in r3 (the layer's
// camera is 0x18 further on) holds, read from the log of headset test 12:
//   +0x104 near, far, angle (radians), sin, cos, tan of half the angle, aspect   the projection in use
//   +0x128 near, +0x12C far, +0x130 aspect, +0x134 angle in degrees              what it is made from
// Each frame the game makes the first from the second, after the camera update: writing the first was
// undone every frame (headset test 10), and the aspect at +0x130, which hook_023734F8 sets once, sticks.
// So the headset's field of view goes into +0x130 and +0x134. Everything the game sizes by its lens (what
// it draws, the volume its shadow map is fitted to each frame, the lens rows its shaders get) follows.
// Written only while the four numbers there look like such a lens.
static uint32_t g_ct_layer_object[2] = {0, 0};
static float g_ct_lens_wanted[2] = {0, 0};  // tangents of the half angles, across and up; 0: none
// Session 7a: the game's own numbers of each object we changed, to give them back when the headset no
// longer drives a camera (after a course the course book was drawn with the headset's lens).
struct CtLensSaved { uint32_t object = 0; float aspect = 0, degrees = 0, ourAspect = 0, ourDegrees = 0; };
static CtLensSaved g_ct_lens_saved[2];
// s11p: the near plane (+0x128) while first person is on: the game's value and the one we wrote, per layer
struct CtNearSaved { uint32_t object = 0; float game = 0, ours = 0; };
static CtNearSaved g_ct_near_saved[2];
static bool g_ct_near_told = false;
static void ct_near_restore(int layer, bool writeBack, const char* why) {
    CtNearSaved& n = g_ct_near_saved[layer];
    if (!n.object) return;
    const float now = u32_as_f32(ld32(n.object + 0x128));
    const bool ours = writeBack && std::fabs(now - n.ours) <= 1e-6f * std::fabs(n.ours);
    if (ours) st32(n.object + 0x128, f32_as_u32(n.game));
    LOG("[ct fp] layer %d near plane back to the game's %.4g units (%s): %s", layer, n.game, why, ours ? "put back" : "left alone");
    n = CtNearSaved{};
}
static unsigned long long g_ct_lens_frame = 0, g_ct_lens_driven = 0;  // game frames; the last one with a driven lens
static void ct_lens_restore(const char* why, bool writeBack) {
    const bool wanted = g_ct_lens_wanted[0] > 0 || g_ct_lens_wanted[1] > 0;
    g_ct_lens_wanted[0] = g_ct_lens_wanted[1] = 0;
    static int logs = 0;
    for (int layer = 0; layer < 2; ++layer) ct_near_restore(layer, writeBack, why);
    for (int layer = 0; layer < 2; ++layer) {
        CtLensSaved& v = g_ct_lens_saved[layer];
        if (!v.object) continue;
        const float a = u32_as_f32(ld32(v.object + 0x130)), d = u32_as_f32(ld32(v.object + 0x134));
        // the old scene's object may already be freed: only written back when not leaving it
        const bool ours = writeBack && std::fabs(a - v.ourAspect) < 1e-4f && std::fabs(d - v.ourDegrees) < 1e-3f;
        if (ours) {
            st32(v.object + 0x130, f32_as_u32(v.aspect));
            st32(v.object + 0x134, f32_as_u32(v.degrees));
        }
        if (logs < 20) {
            ++logs;
            LOG("[ct camera] layer %d object %08X: the game's own lens back (%s): %s", layer, v.object, why,
                ours ? "put back" : writeBack ? "the game had already changed it, left alone" : "object of the old scene, forgotten");
        }
        v = CtLensSaved{};
    }
    if (wanted && logs < 20) {
        ++logs;
        LOG("[ct camera] headset lens no longer written (%s)", why);
    }
}
static void ct_write_lens(const char* when) {
    if (!(g_ct_lens_wanted[0] > 0) || !(g_ct_lens_wanted[1] > 0)) return;
    for (int layer = 0; layer < 2; ++layer) {
        const uint32_t o = g_ct_layer_object[layer];
        if (!o) continue;
        auto f = [&](uint32_t at) { return u32_as_f32(ld32(o + at)); };
        const float nearest = f(0x128), farthest = f(0x12C), was = f(0x130), degrees = f(0x134);
        const bool lens = nearest > 0 && farthest > nearest && was > 0.2f && was < 5.0f && degrees > 5.0f && degrees < 175.0f;
        static int reported[2] = {0, 0};
        if (!lens) {
            if (reported[layer] < 2) {
                ++reported[layer];
                LOG("[ct camera] layer %d object %08X: no lens at +0x128 (%.4g %.4g %.4g %.4g); left alone", layer, o, nearest,
                    farthest, was, degrees);
            }
            continue;
        }
        {
            // s11p: first person's near plane, the game's far kept (the game makes its projection from +0x128/+0x12C each frame)
            double metres = 0.0;
            const float wantNear = ct_xr_fp_near_units ? float(ct_xr_fp_near_units(&metres)) : 0.0f;
            CtNearSaved& ns = g_ct_near_saved[layer];
            if (wantNear > 0.0f) {
                const bool ours = ns.object == o && std::fabs(nearest - ns.ours) <= 1e-6f * std::fabs(ns.ours);
                if (!ours && wantNear < nearest) {
                    ns.object = o;
                    ns.game = nearest;
                    ns.ours = wantNear;
                    st32(o + 0x128, f32_as_u32(wantNear));
                    if (!g_ct_near_told) {
                        g_ct_near_told = true;
                        LOG("[ct fp] near %.4g units (%.3f m), far %.0f units (the game's near was %.4g)", wantNear, metres,
                            farthest, nearest);
                    }
                }
            } else {
                g_ct_near_told = false;
                ct_near_restore(layer, true, "first person is off");
            }
        }
        const float tall = 2.0f * std::atan(g_ct_lens_wanted[1]) * 57.29578f, aspect = g_ct_lens_wanted[0] / g_ct_lens_wanted[1];
        if (std::fabs(degrees - tall) < 1e-3f && std::fabs(was - aspect) < 1e-4f) continue;  // ours already
        if (reported[layer] < 8) {
            ++reported[layer];
            LOG("[ct camera] layer %d lens (%s): the game's %.1f degrees tall, aspect %.3f (in use: %.1f degrees, aspect %.3f) -> %.1f degrees, aspect %.3f",
                layer, when, degrees, was, f(0x10C) * 57.29578f, f(0x11C), tall, aspect);
        }
        CtLensSaved& sv = g_ct_lens_saved[layer];
        if (sv.object != o) {
            sv.object = o;
            sv.aspect = was;
            sv.degrees = degrees;
        }
        sv.ourAspect = aspect;
        sv.ourDegrees = tall;
        st32(o + 0x130, f32_as_u32(aspect));
        st32(o + 0x134, f32_as_u32(tall));
    }
}

// ---- Plan B, build 1: measuring the game's own scene draw (session 5; nothing here changes a picture
// unless the Insert key is used) ----
// EUR v16, found by reading the code (handoff "Session 5"):
//   0x02290ABC StageScene::drawMain (r3 scene): view 0 into the TV buffer, then the 2D lists
//   0x02290CD0 StageScene::drawSub: the GamePad picture
//   0x023CEDBC al::ViewRenderer::drawView (r3 renderer, r4 view index, r5 actor kit, r6 SceneCameraInfo,
//              r7 render buffer, r8 viewport, r9 and r10 flags; r10 also runs the screen fader's counter)
// SceneCameraInfo: [+4] the array of view pointers; a view: +4 valid (byte), +8 camera, +0xC projection.
// What it measures:
//   1. every 3 s, a log line: calls a frame, CPU time and GX2 draws a call, and whether the camera's View
//      is worked out inside or outside the scene draw;
//   2. Insert: drawMain runs twice a frame with nothing changed, until Insert is pressed again. On the
//      first such frame the game's memory (MEM2) is copied before the first call, between the calls and
//      after the second, and captures/planb-census-*.txt lists what the second call changed;
//   3. CT_VR_SLOT1=1: in that second run drawView is given view 1, with view 0's entry standing in for
//      view 1's in the view table (the way Nintendo's Switch VR mode draws the right eye in slot 1).
extern "C" __attribute__((weak)) void f_02290ABC_orig(Cpu* c);
extern "C" __attribute__((weak)) void f_02297CCC_orig(Cpu* c);  // the stage sequence's TV draw (build 2b)
extern "C" __attribute__((weak)) void f_02290CD0_orig(Cpu* c);
extern "C" __attribute__((weak)) void f_023CEDBC_orig(Cpu* c);
// draws the game has issued so far (gx2_core.cpp, tools/runtime_patches/graphics.py); weak: absent in an unpatched runtime
extern "C" __attribute__((weak)) unsigned long long ct_gx2_draw_count();
// Plan B, build 2: the game draws the scene once for each eye (handoff "Session 5").
//   ct_gx2_planb(what, arg), in the order of the game's draws: 0x101 the left eye's draws follow, 0x102
//   the right eye's; 0x103 the left picture is finished: the TV colour buffer is copied to the left
//   eye's scan image, TV scan copies from here on fill the right eye's, and with arg 1 the game waits
//   until the renderer has taken everything issued so far (gx2_core.cpp, vulkan/stereo.cpp).
extern "C" __attribute__((weak)) void ct_gx2_planb(unsigned what, unsigned arg);
extern "C" __attribute__((weak)) unsigned ct_gx2_tv_color_buffer();  // the image of the buffer of the game's last TV scan copy
__attribute__((weak)) bool ct_xr_eye_views(const float* head12, float* left12, float* right12);  // ct_xr_host.cpp
extern "C" __attribute__((weak)) void f_0235AB0C(Cpu* c);  // al::getSceneCameraInfo(r3 camera user): r3 SceneCameraInfo
extern "C" __attribute__((weak)) void f_023D1930(Cpu* c);  // s12c: the current player's controller port (no args): r3 port
extern "C" __attribute__((weak)) void f_0226EC3C(Cpu* c);  // s12g: model holder hide (r3 holder): sets byte +0x1D = 1 and hides the parts
extern "C" __attribute__((weak)) void f_0226EBC0(Cpu* c);  // s12g: model holder show (r3 holder): byte +0x1D = 0
__attribute__((weak)) bool ct_vr_fp_on();                  // s12g: ct_xr_host.cpp
extern "C" __attribute__((weak)) void f_02335610(Cpu* c);  // s12k: al::hideModel (r3 LiveActor / model holder entry M)
extern "C" __attribute__((weak)) void f_0233552C(Cpu* c);  // s12k: al::showModel (r3 same)
extern "C" __attribute__((weak)) void f_022B22D4(Cpu* c);  // s12c: PlayerHolder lookup (r3 holder, r4 port): r3 the player actor or 0
#ifdef _WIN32
extern "C" __declspec(dllimport) short __stdcall GetAsyncKeyState(int);
#endif

namespace {
using PbClock = std::chrono::steady_clock;
struct PbStats {
    unsigned frames = 0, mainCalls = 0, subCalls = 0, secondCalls = 0, viewCalls[2] = {0, 0}, viewOther = 0, fader = 0;
    double mainMs = 0, subMs = 0, secondMs = 0, viewMs[2] = {0, 0};
    unsigned long long mainDraws = 0, subDraws = 0, secondDraws = 0, viewDraws[2] = {0, 0};
    unsigned cameraInside = 0, cameraOutside = 0;
};
PbStats g_pb;
int g_pb_depth = 0;        // inside drawMain or drawSub
bool g_pb_second = false;  // inside the second drawMain of a frame
bool g_pb_double = false;  // Insert: drawMain twice a frame
bool g_pb_census = false;  // the next double frame compares memory
bool g_pb_planb = false;   // inside a plan B frame's two scene draws
bool g_pb_blocked = false; // session 7f: a new scene was set up; no plan B until a 3D view is drawn outside plan B
bool g_pb_viewThisFrame = false;  // session 7i: the game drew view 0 in this frame's plan B draw
bool g_pb_paused = false;         // session 7i: plan B frames without a 3D view (the pause)
// Session 6: which eye the game draws first (in view slot 0); the other is drawn second, in slot 1.
// CT_VR_PLANB_SWAP=1 starts with the right eye first; End switches while playing (logged).
bool g_pb_swap = [] { const char* e = std::getenv("CT_VR_PLANB_SWAP"); return e && e[0] == '1'; }();
int g_pb_first = 0;        // the eye of this frame's first picture
unsigned g_pb_shake_frames = 0, g_pb_shake_set = 0;  // camera shake (session 6): frames with a shake, offsets written
struct PbCam { uint32_t camera = 0, out = 0; unsigned long long driven = 0; };  // driven: game frame + 1 of the last driven update (session 7b)
PbCam g_pb_cams[4];        // the layer cameras and where each one's View is written (hook_022CBCAC)
// the counters build 1 saw move by one per drawMain call (level 1, heap addresses of that run)
const uint32_t kPbCounters[6] = {0x38AD9BF4u, 0x38AD9CD4u, 0x38AE2D24u, 0x38AD9CC0u, 0x38AE2D10u, 0x38A3A668u};
struct Pb2 {
    unsigned frames = 0, viewCalls = 0, swapped = 0;
    unsigned narrowAsked[2] = {0, 0}, narrowForced[2] = {0, 0}, sizeCalls[2] = {0, 0};  // buffer size: x, y
    double ms[2] = {0, 0};
    unsigned long long draws[2] = {0, 0};
    unsigned inView[6] = {}, inMain[6] = {};  // calls in which each counter moved
};
Pb2 g_pb2;
unsigned g_pb_double_frames = 0;

unsigned long long pb_draws() { return ct_gx2_draw_count ? ct_gx2_draw_count() : 0; }
double pb_ms(PbClock::time_point from) { return std::chrono::duration<double, std::milli>(PbClock::now() - from).count(); }
bool pb_slot1() {
    static const bool on = [] { const char* e = std::getenv("CT_VR_SLOT1"); return e && e[0] == '1'; }();
    return on;
}
bool pb_key(int key) {
#ifdef _WIN32
    return (GetAsyncKeyState(key) & 0x8000) != 0;
#else
    (void)key;
    return false;
#endif
}
bool pb_guest(uint32_t a) { return a >= mem::kMem2Start && a < mem::kMem2End - 0x100; }

// ---- the memory comparison ----
constexpr uint32_t kPbLo = mem::kMem2Start, kPbHi = mem::kMem2End;
constexpr size_t kPbSize = size_t(kPbHi - kPbLo);
bool pb_snap(std::unique_ptr<uint8_t[]>& to) {
    to.reset(new (std::nothrow) uint8_t[kPbSize]);
    if (!to) return false;
    std::memcpy(to.get(), ppc_ptr(kPbLo), kPbSize);
    return true;
}
uint32_t pb_word(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return __builtin_bswap32(v); }
enum { kPbStep, kPbFloatStep, kPbBack, kPbSecondOnly, kPbOther, kPbKinds };
const char* const kPbKindName[kPbKinds] = {
    "same whole-number step as the first call (a counter)", "same decimal step as the first call (a timer)",
    "back to the value before the first call", "written by the second call only", "written by both calls, other values"};
struct PbRegion { unsigned n[kPbKinds] = {}; };
// before: MEM2 before the first call; a: after the first; b: after the second (null: the live memory)
void pb_report(const uint8_t* before, const uint8_t* a, const uint8_t* b, uint32_t stackLo, uint32_t stackHi,
               const char* path, const char* heading) {
    FILE* f = std::fopen(path, "w");
    if (!f) { LOG("[ct planb] cannot write %s", path); return; }
    const uint8_t* live = ppc_ptr(kPbLo);
    if (!b) b = live;
    std::map<uint32_t, PbRegion> regions;
    struct Row { uint32_t at, s, a, b; };
    std::vector<Row> rows[kPbKinds];
    unsigned long long total[kPbKinds] = {}, stackWords = 0, pages = 0;
    for (size_t page = 0; page < kPbSize; page += 4096) {
        if (!std::memcmp(a + page, b + page, 4096)) continue;
        ++pages;
        for (size_t o = page; o < page + 4096; o += 4) {
            const uint32_t wa = pb_word(a + o), wb = pb_word(b + o);
            if (wa == wb) continue;
            const uint32_t at = kPbLo + uint32_t(o), ws = before ? pb_word(before + o) : wa;
            if (at >= stackLo && at < stackHi) { ++stackWords; continue; }
            int kind = kPbOther;
            const float fs = u32_as_f32(ws), fa = u32_as_f32(wa), fb = u32_as_f32(wb);
            if (ws == wa) kind = kPbSecondOnly;
            else if (wb - wa == wa - ws && (int32_t(wa - ws) < 0x10000 && int32_t(wa - ws) > -0x10000)) kind = kPbStep;
            else if (std::isfinite(fs) && std::isfinite(fa) && std::isfinite(fb) && std::fabs(fa) < 1e9f && std::fabs(fa - fs) > 1e-6f &&
                     std::fabs((fb - fa) - (fa - fs)) <= 1e-3f * std::fabs(fa - fs)) kind = kPbFloatStep;
            else if (wb == ws) kind = kPbBack;
            ++total[kind];
            ++regions[at >> 16].n[kind];
            if (rows[kind].size() < (kind <= kPbFloatStep ? 2000u : 300u)) rows[kind].push_back({at, ws, wa, wb});
        }
    }
    std::fprintf(f, "%s\n", heading);
    std::fprintf(f, "memory compared: %08X to %08X; pages that differ: %llu; words on this thread's stack (%08X to %08X, left out): %llu\n",
                 kPbLo, kPbHi, pages, stackLo, stackHi, stackWords);
    for (int k = 0; k < kPbKinds; ++k) std::fprintf(f, "  %-55s %llu words\n", kPbKindName[k], total[k]);
    std::fprintf(f, "\nby 64 KiB region (words: counter, timer, back, second only, other)\n");
    for (const auto& r : regions)
        std::fprintf(f, "  %08X  %6u %6u %6u %6u %6u\n", r.first << 16, r.second.n[0], r.second.n[1], r.second.n[2], r.second.n[3], r.second.n[4]);
    for (int k = 0; k < kPbKinds; ++k) {
        std::fprintf(f, "\n%s: first %zu of %llu (address: before, after call 1, after call 2; as decimals)\n", kPbKindName[k], rows[k].size(), total[k]);
        for (const Row& r : rows[k])
            std::fprintf(f, "  %08X: %08X %08X %08X   %g %g %g\n", r.at, r.s, r.a, r.b, u32_as_f32(r.s), u32_as_f32(r.a), u32_as_f32(r.b));
    }
    std::fclose(f);
    LOG("[ct planb] memory comparison written to %s: %llu pages differ; counter-like %llu, timer-like %llu, back %llu, second call only %llu, other %llu words (stack %llu left out)",
        path, pages, total[0], total[1], total[2], total[3], total[4], stackWords);
}

// What drawView is given, logged whenever it changes (at most 24 times).
void pb_log_view(const Cpu* c) {
    const uint32_t renderer = c->r[3], view = c->r[4], info = c->r[6], target = c->r[7], port = c->r[8];
    if (!pb_guest(info) || !pb_guest(port)) return;
    const uint32_t table = ld32(info + 4);
    uint32_t v[2] = {0, 0}, cam[2] = {0, 0}, proj[2] = {0, 0}, valid[2] = {0, 0};
    if (pb_guest(table))
        for (int i = 0; i < 2; ++i) {
            v[i] = ld32(table + 4 * i);
            if (!pb_guest(v[i])) continue;
            valid[i] = ld8(v[i] + 4);
            cam[i] = ld32(v[i] + 8);
            proj[i] = ld32(v[i] + 0xC);
        }
    uint32_t sig = renderer * 31 + view * 131 + info * 7 + target * 13 + c->lr * 17 + c->r[9] * 3 + c->r[10] * 5 + (g_pb_second ? 977 : 0);
    for (int i = 0; i < 2; ++i) sig = sig * 33 + v[i] + cam[i] * 3 + proj[i] * 5 + valid[i] * 7;
    for (int i = 0; i < 4; ++i) sig = sig * 33 + ld32(port + 4 * i);
    static uint32_t seen[64];
    static int logged = 0;
    if (logged >= 24) return;
    for (int i = 0; i < logged; ++i) if (seen[i] == sig) return;
    seen[logged++] = sig;
    LOG("[ct planb] drawView%s: view %u, called from %08X, renderer %08X, flags %u %u, viewport %.0f %.0f %.0f %.0f, target %08X (%08X %08X %08X %08X %08X %08X %08X %08X), camera info %08X (first word %08X)",
        g_pb_second ? " (second run)" : "", view, c->lr, renderer, c->r[9] & 0xFF, c->r[10] & 0xFF,
        u32_as_f32(ld32(port)), u32_as_f32(ld32(port + 4)), u32_as_f32(ld32(port + 8)), u32_as_f32(ld32(port + 12)), target,
        pb_guest(target) ? ld32(target) : 0, pb_guest(target) ? ld32(target + 4) : 0, pb_guest(target) ? ld32(target + 8) : 0,
        pb_guest(target) ? ld32(target + 12) : 0, pb_guest(target) ? ld32(target + 16) : 0, pb_guest(target) ? ld32(target + 20) : 0,
        pb_guest(target) ? ld32(target + 24) : 0, pb_guest(target) ? ld32(target + 28) : 0, info, ld32(info));
    for (int i = 0; i < 2; ++i)
        LOG("[ct planb]   view %d: object %08X, valid %u, camera %08X, projection %08X", i, v[i], valid[i], cam[i], proj[i]);
}

// Start of every game frame: the Insert key and the 3-second line.
void ct_planb_frame() {
    if (!f_02290ABC_orig) return;
    ++g_pb.frames;
    static bool was = false;
    const bool down = pb_key(0x2D /* VK_INSERT */);
    if (down && !was) {
        g_pb_double = !g_pb_double;
        g_pb_census = g_pb_double && !std::getenv("CT_PB_NO_CENSUS");
        g_pb_double_frames = 0;
        LOG("[ct planb] Insert: drawing the scene twice a frame is %s%s", g_pb_double ? "ON" : "off",
            !g_pb_double ? "" : pb_slot1() ? " (second run in view slot 1, CT_VR_SLOT1=1)" : " (second run the same as the first)");
    }
    was = down;
    static bool endWas = false;
    const bool end = pb_key(0x23 /* VK_END */);
    if (end && !endWas) {
        g_pb_swap = !g_pb_swap;
        LOG("[ct planb] End: from the next frame the %s eye is drawn first (view slot 0), the %s eye second (view slot 1)",
            g_pb_swap ? "RIGHT" : "left", g_pb_swap ? "left" : "right");
    }
    endWas = end;
    static PbClock::time_point last = PbClock::now();
    if (PbClock::now() - last < std::chrono::seconds(3)) return;
    last = PbClock::now();
    const PbStats s = g_pb;
    g_pb = PbStats{};
    const Pb2 s2 = g_pb2;
    g_pb2 = Pb2{};
    if (s2.frames)
        LOG("[ct planb] 3 s: eye order: %u of %u frames right eye first (slot 0); buffer size asked below full: width %u, height %u of %u / %u calls, "
            "forced to full: %u / %u; camera shake in %u frames, offset written %u times", s2.swapped, s2.frames, s2.narrowAsked[0], s2.narrowAsked[1],
            s2.sizeCalls[0], s2.sizeCalls[1], s2.narrowForced[0], s2.narrowForced[1], g_pb_shake_frames, g_pb_shake_set);
    g_pb_shake_frames = g_pb_shake_set = 0;
    if (s2.frames)
        LOG("[ct planb] build 2b, 3 s: %u frames drawn once per eye; first picture %.2f ms and %.0f draws, second %.2f ms and %.0f draws a frame; "
            "counters moved in drawMain calls / in drawView calls (of %u / %u): %08X %u/%u, %08X %u/%u, %08X %u/%u, %08X %u/%u, %08X %u/%u, %08X %u/%u",
            s2.frames, s2.ms[0] / s2.frames, double(s2.draws[0]) / s2.frames, s2.ms[1] / s2.frames, double(s2.draws[1]) / s2.frames,
            2 * s2.frames, s2.viewCalls, kPbCounters[0], s2.inMain[0], s2.inView[0], kPbCounters[1], s2.inMain[1], s2.inView[1],
            kPbCounters[2], s2.inMain[2], s2.inView[2], kPbCounters[3], s2.inMain[3], s2.inView[3], kPbCounters[4], s2.inMain[4],
            s2.inView[4], kPbCounters[5], s2.inMain[5], s2.inView[5]);
    if (!(s.mainCalls + s.subCalls + s.viewCalls[0] + s.viewCalls[1])) return;
    auto per = [](double sum, unsigned n) { return n ? sum / n : 0.0; };
    LOG("[ct planb] 3 s, %u frames: drawMain %u calls (%.2f ms, %.0f draws a call); drawSub %u (%.2f ms, %.0f draws); "
        "drawView view 0: %u (%.2f ms, %.0f draws), view 1: %u (%.2f ms, %.0f draws), other %u; fader flag in %u calls; "
        "camera View worked out %u times inside a scene draw, %u outside; second drawMain %u (%.2f ms, %.0f draws)%s",
        s.frames, s.mainCalls, per(s.mainMs, s.mainCalls), per(double(s.mainDraws), s.mainCalls), s.subCalls,
        per(s.subMs, s.subCalls), per(double(s.subDraws), s.subCalls), s.viewCalls[0], per(s.viewMs[0], s.viewCalls[0]),
        per(double(s.viewDraws[0]), s.viewCalls[0]), s.viewCalls[1], per(s.viewMs[1], s.viewCalls[1]),
        per(double(s.viewDraws[1]), s.viewCalls[1]), s.viewOther, s.fader, s.cameraInside, s.cameraOutside, s.secondCalls,
        per(s.secondMs, s.secondCalls), per(double(s.secondDraws), s.secondCalls),
        ct_gx2_draw_count ? "" : " [draw counter missing: run the full build so the runtime is patched]");
}

void pb_note_camera(uint32_t camera, uint32_t out) {
    for (PbCam& k : g_pb_cams)
        if (k.camera == camera || !k.camera) {
            k.camera = camera;
            k.out = out;
            return;
        }
    g_pb_cams[0] = {camera, out};
}
// session 7b: the headset drove this camera's View in this game frame
void pb_note_driven(uint32_t camera) {
    for (PbCam& k : g_pb_cams)
        if (k.camera == camera) k.driven = g_ct_lens_frame + 1;
}
bool pb_planb_on() {
    static const bool on = [] { const char* e = std::getenv("CT_VR_PLANB"); return !(e && e[0] == '0'); }();
    return on && ct_gx2_planb && ct_xr_eye_views && f_0235AB0C && f_023CEDBC_orig && f_02290ABC_orig && f_02297CCC_orig;
}
// Plan B frame (build 2b): the stage sequence's TV draw (0x02297CCC: the scene's drawMain, then the
// sequence's own 2D lists and screen cover) runs once with the game camera at the left eye, the picture
// is copied out, and once more with it at the right eye and the scene in view slot 1 (hook_023CEDBC);
// then the camera is put back. g_pb_outer: 0 not in the sequence's draw; 1 in its first run; 2 that run
// became the left eye's (pb_planb_begin, from the scene's drawMain); 3 the second run, the right eye's.
int g_pb_outer = 0;
struct PbEyes {
    uint32_t at = 0;
    float head[12]{}, eye[2][12]{};
} g_pb_eyes;
void pb_put_view(const float* v) {
    for (int i = 0; i < 12; ++i) st32(g_pb_eyes.at + 4 * i, f32_as_u32(v[i]));
}
int pb_sync_level() {  // CT_VR_PLANB_SYNC: 0 none, 1 (default) until the renderer has taken the left eye's draws, 2 until the GPU has drawn them (headset test of build 2b: no cure for the left eye, and the dynamic resolution dropped)
    static const int level = [] { const char* e = std::getenv("CT_VR_PLANB_SYNC"); return e && e[0] >= '0' && e[0] <= '2' ? e[0] - '0' : 1; }();
    return level;
}
// In the scene's drawMain, first run: the left eye, if the headset drives this scene's camera.
bool pb_planb_begin(Cpu* c) {
    const uint32_t scene = c->r[3];
    c->r[3] = scene + 0xC;
    f_0235AB0C(c);
    const uint32_t info = c->r[3];
    c->r[3] = scene;
    if (!pb_guest(info)) return false;
    const uint32_t table = ld32(info + 4);
    if (!pb_guest(table)) return false;
    const uint32_t v0 = ld32(table);
    if (!pb_guest(v0) || !pb_guest(ld32(table + 4))) return false;
    const uint32_t camera = ld32(v0 + 8);
    uint32_t at = 0;
    bool driven = false;
    for (const PbCam& k : g_pb_cams)
        if (k.camera == camera) {
            at = k.out;
            driven = k.driven != 0;  // session 7d: driven at least once since its scene was set up (a pause stops its updates)
        }
    if (!pb_guest(camera) || !pb_guest(at)) return false;
    if (g_pb_blocked) {
        static int told = 0;
        if (told < 6) {
            ++told;
            LOG("[ct planb] scene %08X: a new scene was set up and no 3D view drawn since; drawn as usual, not per eye", scene);
        }
        return false;
    }
    if (!driven) {
        static int told = 0;
        if (told < 6) {
            ++told;
            LOG("[ct planb] scene %08X: its camera %08X was never driven by the headset in this scene; drawn as usual, not per eye", scene, camera);
        }
        return false;
    }
    PbEyes& y = g_pb_eyes;
    for (int i = 0; i < 12; ++i) y.head[i] = u32_as_f32(ld32(at + 4 * i));
    if (!ct_xr_eye_views(y.head, y.eye[0], y.eye[1])) return false;
    y.at = at;
    static bool told = false;
    const uint32_t tv = ct_gx2_tv_color_buffer ? ct_gx2_tv_color_buffer() : 0;
    if (!told && tv) {
        told = true;
        LOG("[ct planb] build 2b: the game draws each eye itself. Scene %08X, camera %08X (View at %08X), left eye %.1f %.1f %.1f, "
            "right eye %.1f %.1f %.1f (View's place column); the left picture is copied from the buffer of the game's last TV scan copy "
            "(image %08X); between the eyes the game waits: %s",
            scene, camera, at, y.eye[0][3], y.eye[0][7], y.eye[0][11], y.eye[1][3], y.eye[1][7], y.eye[1][11], tv,
            pb_sync_level() == 2 ? "until the GPU has drawn the left eye" : pb_sync_level() == 1 ? "until the renderer has taken the left eye's draws (CT_VR_PLANB_SYNC=1)" : "not at all (CT_VR_PLANB_SYNC=0)");
    }
    g_pb_planb = true;
    g_pb_first = g_pb_swap ? 1 : 0;  // fixed for this frame's two runs
    ct_gx2_planb(0x101, unsigned(g_pb_first));  // arg 1: this first picture is the right eye's (renderer: ct_planb_swap)
    pb_put_view(y.eye[g_pb_first]);
    return true;
}
// The scene's drawMain for one eye, timed.
void pb_planb_scene(Cpu* c, int e) {
    uint32_t was[6];
    for (int i = 0; i < 6; ++i) was[i] = ld32(kPbCounters[i]);
    const auto t0 = PbClock::now();
    const unsigned long long d0 = pb_draws();
    g_pb_second = e == 1;
    ++g_pb_depth;
    f_02290ABC_orig(c);
    --g_pb_depth;
    g_pb_second = false;
    g_pb2.ms[e] += pb_ms(t0);
    g_pb2.draws[e] += pb_draws() - d0;
    for (int i = 0; i < 6; ++i)
        if (ld32(kPbCounters[i]) != was[i]) ++g_pb2.inMain[i];
}

// The game's own load control (al::GraphicsStressDirector; EUR v16 getBufferSizeX 0x023C9018, getBufferSizeY
// 0x023C90B0, read from the code): while its enable byte is set, view 0's scene buffers shrink when the
// game finds a frame slow (160 -> 141 -> 125 units of 8 pixels across: 1280, 1128, 1000). Headset run of
// build 2b (planb2c.log): with two scene draws a frame the left eye's scene went to 1128x720 buffers most of
// the time, which the renderer does not take for the screen, so that eye kept the game's lens and jumped in
// size whenever the game switched. In a plan B frame the enable byte is cleared before each scene draw
// (what the game's own setQualityControlEnable(false) does): full-size buffers.
// r3 of drawView is the ViewRenderer: [+0] GraphicsSystemInfo, [+0x60] the director, [+0x4B4] its settings.
void pb_quality_control_off(uint32_t renderer) {
    if (!pb_guest(renderer)) return;
    const uint32_t info = ld32(renderer);
    if (!pb_guest(info)) return;
    const uint32_t director = ld32(info + 0x60);
    if (!pb_guest(director)) return;
    const uint32_t settings = ld32(director + 0x4B4);
    if (!pb_guest(settings)) return;
    const uint8_t was = ld8(settings + 0x30);
    static int told = 0;
    if (told < 3 && (was || !told)) {
        ++told;
        LOG("[ct planb] the game's load control (director %08X): enable byte %u, levels %.3g %.3g %.3g, widest %u and tallest %u units of 8 pixels%s",
            director, was, u32_as_f32(ld32(settings + 0x14)), u32_as_f32(ld32(settings + 0x1C)), u32_as_f32(ld32(settings + 0x24)),
            ld32(director + 0x154), ld32(director + 0x164), was ? "; switched off for this draw" : "");
    }
    if (was) st8(settings + 0x30, 0);
}

// From the camera hook: where the look-at camera's View is worked out.
void pb_camera_update(const Cpu* c, uint32_t lr) {
    (void)c;
    if (g_pb_depth) ++g_pb.cameraInside; else ++g_pb.cameraOutside;
    static uint32_t seen[8];
    static int logged = 0;
    const uint32_t key = lr * 2 + (g_pb_depth ? 1 : 0);
    for (int i = 0; i < logged; ++i) if (seen[i] == key) return;
    if (logged >= 8) return;
    seen[logged++] = key;
    LOG("[ct planb] camera View worked out by a call from %08X, %s a scene draw", lr, g_pb_depth ? "inside" : "outside");
}
}  // namespace

// Session 6: the camera shake (elevator stopping, ...) is the projection's offset at +0xB0 / +0xB4 when the first
// scene draw of a frame starts; the second draw finds it reset to 0 (s6k log), so in plan B only the first-drawn
// eye shook. Default in VR: no shake (cleared before the first draw); CT_VR_SHAKE=1: both eyes the same shake.
std::atomic<bool> g_shakeBoth{false};  // s13c: run-time value (the VR menu); seeded from CT_VR_SHAKE
bool pb_shake_both() {
    static const bool seed = [] {
        const char* e = std::getenv("CT_VR_SHAKE");
        const bool v = e && e[0] == '1';
        g_shakeBoth.store(v);
        LOG("[ct shake] camera shake in VR: %s", v ? "the same in both eyes (CT_VR_SHAKE=1)" : "off (CT_VR_SHAKE=1 shows it in both eyes)");
        return v;
    }();
    (void)seed;
    return g_shakeBoth.load(std::memory_order_relaxed);
}
void ct_frame_set_shake(bool on) {  // s13c: VR menu; any thread
    (void)pb_shake_both();  // seed first, so the env value cannot overwrite this later
    g_shakeBoth.store(on);
}
// s15b/s15c: CT_VR_FP_HIDE_SILHOUETTE (default 1; 0 off): in first person also hide Toad's see-through-walls silhouettes.
// Only while 'Hide Toad in first person' is on: a shown Toad keeps his silhouette.
std::atomic<bool> g_fpHideSil{[] { const char* e = std::getenv("CT_VR_FP_HIDE_SILHOUETTE"); return !(e && e[0] == '0'); }()};
void ct_frame_set_silhouette(bool on) { g_fpHideSil.store(on); }
bool ct_frame_silhouette() { return g_fpHideSil.load(); }
std::atomic<bool> g_fpHideModel{true};  // s13d: run-time value (the VR menu); seeded from CT_VR_FP_HIDE_MODEL
bool pb_fp_hide_seed() {
    static const bool v = [] { const char* e = std::getenv("CT_VR_FP_HIDE_MODEL"); const bool b = !(e && e[0] == '0'); g_fpHideModel.store(b); return b; }();
    return v;
}
void ct_frame_set_fp_hide(bool on) {  // s13d: VR menu; any thread
    (void)pb_fp_hide_seed();
    g_fpHideModel.store(on);
}
uint32_t g_pb_shake[2] = {0, 0};  // the offset the first draw of this frame found (the game's shake)
int g_pb_shake_logged = 0;
void pb_shake(uint32_t info) {
    if (!pb_guest(info) || !pb_guest(ld32(info + 4)) || !pb_guest(ld32(ld32(info + 4)))) return;
    const uint32_t proj = ld32(ld32(ld32(info + 4)) + 0xC);  // view 0's entry (in the second run also at table[1])
    if (!pb_guest(proj)) return;
    const bool both = pb_shake_both();
    if (!g_pb_second) {
        g_pb_shake[0] = ld32(proj + 0xB0);
        g_pb_shake[1] = ld32(proj + 0xB4);
        if (g_pb_shake[0] || g_pb_shake[1]) {
            ++g_pb_shake_frames;
            if (g_pb_shake_logged < 40) {
                ++g_pb_shake_logged;
                LOG("[ct shake] frame %u: the first draw finds the projection offset %.6g %.6g (projection %08X)", g_pb2.frames,
                    u32_as_f32(g_pb_shake[0]), u32_as_f32(g_pb_shake[1]), proj);
            }
        }
    }
    const uint32_t want0 = both ? g_pb_shake[0] : 0, want1 = both ? g_pb_shake[1] : 0;
    if (ld32(proj + 0xB0) != want0 || ld32(proj + 0xB4) != want1) {
        st32(proj + 0xB0, want0);
        st32(proj + 0xB4, want1);
        st8(proj, 1);  // the projection's dirty byte (drawView sets it the same way at 0x023CF068)
        ++g_pb_shake_set;
    }
}
extern "C" void hook_023CEDBC(Cpu* c) {
    pb_log_view(c);
    const uint32_t view = c->r[4], info = c->r[6];
    const bool fader = (c->r[10] & 0xFF) != 0;
    // CT_VR_SLOT1=1, second run: view 1, with view 0's entry in view 1's place for the length of the call
    uint32_t table = 0, was = 0;
    bool swapped = false;
    if (g_pb_second && (pb_slot1() || g_pb_planb) && view == 0 && pb_guest(info)) {
        table = ld32(info + 4);
        if (pb_guest(table) && pb_guest(ld32(table)) && pb_guest(ld32(table + 4))) {
            was = ld32(table + 4);
            st32(table + 4, ld32(table));
            c->r[4] = 1;
            swapped = true;
        }
        static bool told = false;
        if (!told) { told = true; LOG("[ct planb] slot 1 run: %s", swapped ? "view 1 given view 0's entry" : "the view table could not be read; drawn as view 0"); }
    }
    const auto t0 = PbClock::now();
    static const bool qcOff = [] { const char* e = std::getenv("CT_VR_PLANB_QC_OFF"); return e && e[0] == '1'; }();
    if (g_pb_planb && qcOff) pb_quality_control_off(c->r[3]);  // session 5's change; shown to do nothing (planb2d.log), now opt-in
    const unsigned long long d0 = pb_draws();
    uint32_t counters[6] = {};
    if (g_pb_planb)
        for (int i = 0; i < 6; ++i) counters[i] = ld32(kPbCounters[i]);
    if (g_pb_planb) pb_shake(info);  // session 6: the same (or no) camera shake in both eyes
    if (g_pb_planb && view == 0) g_pb_viewThisFrame = true;  // session 7i
    if (!g_pb_planb && view == 0 && g_pb_blocked) {  // session 7f: 3D views drawn the usual way in 10 frames running: plan B may start
        static unsigned long long lastFrame = 0;
        static int run = 0;
        if (lastFrame != g_ct_lens_frame) {
            run = lastFrame + 1 == g_ct_lens_frame ? run + 1 : 1;
            lastFrame = g_ct_lens_frame;
        }
        if (run >= 10) {
            g_pb_blocked = false;
            run = 0;
            static int told = 0;
            if (told < 10) { ++told; LOG("[ct planb] 3D views drawn in 10 frames running after the new scene: plan B frames allowed again"); }
        }
    }
    f_023CEDBC_orig(c);
    if (swapped) st32(table + 4, was);
    if (g_pb_planb) {
        ++g_pb2.viewCalls;
        for (int i = 0; i < 6; ++i)
            if (ld32(kPbCounters[i]) != counters[i]) ++g_pb2.inView[i];
    }
    const int slot = swapped ? 1 : int(view);
    if (slot == 0 || slot == 1) {
        ++g_pb.viewCalls[slot];
        g_pb.viewMs[slot] += pb_ms(t0);
        g_pb.viewDraws[slot] += pb_draws() - d0;
    } else ++g_pb.viewOther;
    if (fader) ++g_pb.fader;
}

extern "C" void hook_02290CD0(Cpu* c) {
    const auto t0 = PbClock::now();
    const unsigned long long d0 = pb_draws();
    ++g_pb_depth;
    f_02290CD0_orig(c);
    --g_pb_depth;
    ++g_pb.subCalls;
    g_pb.subMs += pb_ms(t0);
    g_pb.subDraws += pb_draws() - d0;
}

// session 8c: Toad's position (P5.6 step 1), logging only. StageScene +0x68 = LiveActorKit; the kit's
// PlayerHolder (Switch +0x48, so +0x24 expected here; checked, and searched for if wrong): +0 entries of
// 0xC bytes (entry +0 = the player actor), +4 capacity, +8 count. A player's position: al::getTrans
// (0233AE14) = [actor+0x28] -> x, y, z. Once a second: each player, and the game camera's own place and
// target (not the headset's), so a short walk shows how well the camera target follows Toad.
namespace {
uint32_t g_toad_holder = 0, g_toad_kit = 0;
uint32_t g_stage_scene = 0;  // s15c: the StageScene last drawn (the course id is read live through it, never kept)
uint32_t g_toad_pick_actor = 0;  // s12c: the actor the game's own code picks as the current player (0: none known: entry 0)
unsigned long long g_toad_frame = ~0ull;
int g_toad_lines = 0, g_toad_notes = 0;
bool toad_holder_ok(uint32_t h) {
    if (!pb_guest(h)) return false;
    const uint32_t entries = ld32(h), capacity = ld32(h + 4), count = ld32(h + 8);
    // session 8g: capacity up to 64; the scene-info back-pointer check dropped
    if (!pb_guest(entries) || capacity == 0 || capacity > 64 || count == 0 || count > capacity) return false;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t actor = ld32(entries + i * 0xC);
        if (!pb_guest(actor)) return false;
        if (!pb_guest(ld32(actor + 0x28))) return false;
    }
    return true;
}
// session 8d: why a holder-like triple fails the check (0: passes)
int toad_why(uint32_t h) {
    if (!pb_guest(h)) return 1;
    const uint32_t entries = ld32(h), capacity = ld32(h + 4), count = ld32(h + 8);
    if (!pb_guest(entries)) return 2;
    if (capacity == 0 || capacity > 8 || count == 0 || count > capacity) return 3;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t actor = ld32(entries + i * 0xC);
        if (!pb_guest(actor)) return 4;
        const uint32_t info = ld32(actor + 0x7C);
        if (!pb_guest(info)) return 5;
        if (ld32(info + 0x10) != h) return 6;
        if (!pb_guest(ld32(actor + 0x28))) return 7;
    }
    return 0;
}
// session 8d: log every holder-like triple within two pointer steps of the kit, once per kit
void toad_search_log(uint32_t kit) {
    static uint32_t searched = 0;
    static int kits = 0;
    if (kit == searched || kits >= 6) return;
    searched = kit;
    ++kits;
    static const char* why[] = {"passes", "", "entries not a pointer", "capacity/count out of range", "a player not a pointer",
                                "its scene info not a pointer", "its scene info +0x10 is not this holder", "its position not a pointer"};
    int lines = 0;
    auto look = [&](uint32_t h, const char* path, uint32_t o1, uint32_t o2) {
        if (!pb_guest(h) || !pb_guest(ld32(h))) return;
        const uint32_t cap = ld32(h + 4), cnt = ld32(h + 8);
        if (cap == 0 || cap > 8 || cnt == 0 || cnt > cap || lines >= 40) return;
        ++lines;
        const int w = toad_why(h);
        const uint32_t a0 = ld32(ld32(h));
        const uint32_t si = pb_guest(a0) ? ld32(a0 + 0x7C) : 0;
        LOG("[ct toad] search kit %08X: %s+0x%X%s0x%X -> %08X {%08X, %u, %u}: %s (player 0 %08X, its +0x7C %08X, that +0x10 %08X)",
            kit, path, o1, o2 == 0xFFFFFFFF ? "" : "->+", o2 == 0xFFFFFFFF ? 0 : o2, h, ld32(h), cap, cnt, why[w], a0, si,
            pb_guest(si) ? ld32(si + 0x10) : 0);
    };
    for (uint32_t o1 = 0; o1 < 0x100; o1 += 4) {
        const uint32_t p1 = ld32(kit + o1);
        if (!pb_guest(p1)) continue;
        look(p1, "kit", o1, 0xFFFFFFFF);
        for (uint32_t o2 = 0; o2 < 0x100; o2 += 4) look(ld32(p1 + o2), "kit", o1, o2);
    }
    LOG("[ct toad] search kit %08X done: %d holder-like triples", kit, lines);
}
// session 8e: scan memory within 64 MiB of the kit for holder-shaped data; logs up to 30, returns the
// first that passes every check (0: none)
uint32_t toad_scan(uint32_t kit) {
    static const char* why[] = {"passes", "", "entries not a pointer", "capacity/count out of range", "a player not a pointer",
                                "its scene info not a pointer", "its scene info +0x10 is not this holder", "its position not a pointer"};
    const auto t0 = PbClock::now();
    const uint32_t lo = std::max<uint32_t>(mem::kMem2Start, kit > 0x04000000u ? (kit - 0x04000000u) & ~3u : 0);
    const uint32_t hi = std::min<uint32_t>(mem::kMem2End - 0x100, kit + 0x04000000u);
    uint32_t pass = 0;
    int logged = 0, shapes = 0;
    for (uint32_t h = lo; h < hi; h += 4) {
        const uint32_t cap = ld32(h + 4);
        if (cap == 0 || cap > 8) continue;
        const uint32_t cnt = ld32(h + 8);
        if (cnt == 0 || cnt > cap) continue;
        const uint32_t entries = ld32(h);
        if (!pb_guest(entries) || !pb_guest(ld32(entries))) continue;
        ++shapes;
        const int w = toad_why(h);
        if (w == 0 && !pass) pass = h;
        if (w == 6 && !pass) {  // session 8f: the scene info of an actor-like object: its +0x10 checked as the holder
            const uint32_t h2 = ld32(ld32(ld32(entries) + 0x7C) + 0x10);
            const int w2 = toad_why(h2);
            static int told = 0;
            if (told < 10) {
                ++told;
                LOG("[ct toad] scan: %08X's first entry %08X has scene info %08X; its +0x10 %08X {%08X, %u, %u}: %s", h, ld32(entries),
                    ld32(ld32(entries) + 0x7C), h2, pb_guest(h2) ? ld32(h2) : 0, pb_guest(h2) ? ld32(h2 + 4) : 0,
                    pb_guest(h2) ? ld32(h2 + 8) : 0, why[w2]);
            }
            if (w2 == 0) pass = h2;
        }
        if (w >= 5 && logged < 30) {  // a pointer to something in the first entry: worth a line
            ++logged;
            const uint32_t a0 = ld32(entries), si = ld32(a0 + 0x7C);
            LOG("[ct toad] scan: %08X {%08X, %u, %u}: %s (player 0 %08X, its +0x28 %08X, +0x7C %08X, that +0x10 %08X)", h, entries,
                cap, cnt, why[w], a0, ld32(a0 + 0x28), si, pb_guest(si) ? ld32(si + 0x10) : 0);
        }
    }
    LOG("[ct toad] scan of %08X-%08X: %d holder shapes, %s, %.0f ms", lo, hi, shapes, pass ? "one passes every check" : "none passes",
        pb_ms(t0));
    return pass;
}
}  // namespace
namespace {
// s12c: list index of the picked player (g_toad_pick_actor); 0 when it is not in the list (or the pick is off).
uint32_t toad_pick_index(uint32_t entries, uint32_t count) {
    if (!g_toad_pick_actor) return 0;
    for (uint32_t i = 0; i < count; ++i)
        if (ld32(entries + i * 0xC) == g_toad_pick_actor) return i;
    return 0;
}
}  // namespace
// The players' positions as the game holds them this frame: number found (0: none), up to `max`.
// s12c: out[0] is the picked (current) player, the others follow in list order.
int ct_toad_positions(float (*out)[3], int max) {
    if (!pb_guest(g_toad_holder) || !toad_holder_ok(g_toad_holder)) return 0;
    const uint32_t entries = ld32(g_toad_holder), count = ld32(g_toad_holder + 8);
    const uint32_t pi = toad_pick_index(entries, count);
    int n = 0;
    for (uint32_t j = 0; j < count && n < max; ++j, ++n) {
        const uint32_t i = j == 0 ? pi : (j <= pi ? j - 1 : j);
        const uint32_t trans = ld32(ld32(entries + i * 0xC) + 0x28);
        for (int k = 0; k < 3; ++k) out[n][k] = u32_as_f32(ld32(trans + 4 * k));
    }
    return n;
}
// s11r: player 0's facing from its pose keeper P = ld32(actor+0x28): the vtable at P+0xC says how the rotation is held.
//   TFSV/TFUSV/TFGSV (1009F23C/F2EC/F39C): front vector, 3 floats at P+0x10
//   TRSV/TRMSV (1009F0DC/F18C): Euler rotate at P+0x10, Euler DEGREES (x,y,z) seen as (0,y,0) and (180,y,180); forward = Rx*Ry*Rz*(0,0,1), horizontal part (sin y, cos y * cos x); CT_TOAD_YAW_UNIT=rad overrides the unit
//   TQSV/TQGSV (1009F44C/F4FC): quaternion x,y,z,w at P+0x10, forward = q * (0,0,1)
// Result: the horizontal facing (x, z; unit length). `raw`: the 4 numbers read; `vt`/`type`: for the log. Returns 0: no player / not readable,
// 1: unknown vtable (no facing), 2: facing valid.
namespace {
int toad_front_read(float* fx, float* fz, uint32_t* vtOut, const char** typeOut, float* raw) {
    if (!pb_guest(g_toad_holder) || !toad_holder_ok(g_toad_holder)) return 0;
    if (ld32(g_toad_holder + 8) < 1) return 0;
    const uint32_t entries = ld32(g_toad_holder);
    const uint32_t actor = ld32(entries + 0xC * toad_pick_index(entries, ld32(g_toad_holder + 8)));  // s12c: the picked player (entry 0 if none)
    if (!pb_guest(actor)) return 0;
    const uint32_t P = ld32(actor + 0x28);
    if (!pb_guest(P) || !pb_guest(P + 0x20)) return 0;
    const uint32_t vt = ld32(P + 0xC);
    raw[0] = raw[1] = raw[2] = raw[3] = 0.0f;
    if (vtOut) *vtOut = vt;
    const char* type = "?";
    enum { kUnknown, kFront, kYaw, kQuat } kind = kUnknown;
    switch (vt) {
    case 0x1009F23C: type = "TFSV"; kind = kFront; break;
    case 0x1009F2EC: type = "TFUSV"; kind = kFront; break;
    case 0x1009F39C: type = "TFGSV"; kind = kFront; break;
    case 0x1009F0DC: type = "TRSV"; kind = kYaw; break;
    case 0x1009F18C: type = "TRMSV"; kind = kYaw; break;
    case 0x1009F44C: type = "TQSV"; kind = kQuat; break;
    case 0x1009F4FC: type = "TQGSV"; kind = kQuat; break;
    default: break;
    }
    if (typeOut) *typeOut = type;
    {  // the first time each vtable is seen
        static uint32_t seen[16];
        static int nseen = 0;
        bool known = false;
        for (int i = 0; i < nseen; ++i) known = known || seen[i] == vt;
        if (!known && nseen < 16) {
            seen[nseen++] = vt;
            LOG("[ct toad] first sight of pose keeper vt=%08X (%s) at P=%08X, actor %08X; words +0x10..+0x1C: %g %g %g %g", vt, type, P, actor,
                u32_as_f32(ld32(P + 0x10)), u32_as_f32(ld32(P + 0x14)), u32_as_f32(ld32(P + 0x18)), u32_as_f32(ld32(P + 0x1C)));
        }
    }
    if (kind == kUnknown) return 1;
    double x = 0.0, z = 0.0;
    if (kind == kFront) {
        for (int k = 0; k < 3; ++k) raw[k] = u32_as_f32(ld32(P + 0x10 + 4 * k));
        if (!std::isfinite(raw[0] + raw[1] + raw[2])) return 1;
        x = raw[0];
        z = raw[2];
    } else if (kind == kYaw) {
        static const bool rad = [] {  // s11s: degrees always; CT_TOAD_YAW_UNIT=rad is the only override
            const char* e = std::getenv("CT_TOAD_YAW_UNIT");
            return e && !std::strcmp(e, "rad");
        }();
        static const double flip = [] { const char* e = std::getenv("CT_TOAD_YAW_FLIP"); return e && *e == '1' ? -1.0 : 1.0; }();
        for (int k = 0; k < 3; ++k) raw[k] = u32_as_f32(ld32(P + 0x10 + 4 * k));
        if (!std::isfinite(raw[0] + raw[1] + raw[2])) return 1;
        // Rx*Ry*Rz applied to +Z (Rz leaves it): (sin y, -cos y sin x, cos y cos x). (0,y,0) -> (sin y, cos y); (180,y,180) -> (sin y, -cos y) = yaw 180 - y.
        const double k = rad ? 1.0 : 3.14159265358979323846 / 180.0;
        const double ax = double(raw[0]) * k, ay = double(raw[1]) * k;
        x = flip * std::sin(ay);
        z = std::cos(ay) * std::cos(ax);
    } else {
        for (int k = 0; k < 4; ++k) raw[k] = u32_as_f32(ld32(P + 0x10 + 4 * k));
        if (!std::isfinite(raw[0] + raw[1] + raw[2] + raw[3])) return 1;
        const double qx = raw[0], qy = raw[1], qz = raw[2], qw = raw[3];
        const double n = std::sqrt(qx * qx + qy * qy + qz * qz + qw * qw);
        if (!(n > 0.9 && n < 1.1)) return 1;
        x = 2.0 * (qx * qz + qw * qy) / (n * n);
        z = (1.0 - 2.0 * (qx * qx + qy * qy) / (n * n));
    }
    const double h = std::sqrt(x * x + z * z);
    if (!(h > 1e-3) || !std::isfinite(h)) return 1;
    *fx = float(x / h);
    *fz = float(z / h);
    return 2;
}
}  // namespace
// s11r: player 0's horizontal facing (game world x, z; unit length). False: not known (no player, or an unknown pose keeper type).
bool ct_toad_front(float* fx, float* fz) {
    float raw[4];
    return toad_front_read(fx, fz, nullptr, nullptr, raw) == 2;
}
// s12o: the player's visible facing is a front vector in its PlayerProperty: Prop = ld32(ld32(actor + 0xBC)) (getProperty f_02245504),
// front = 3 big-endian f32 at Prop+0x0C..0x14 (default (0,0,1)), up = Prop+0x18..0x20 (default (0,1,0)). updatePosture (f_0224A6B4) rebuilds the
// actor's and the model's rotation from them.
namespace {
uint32_t toad_prop(uint32_t actor) {
    if (!pb_guest(actor) || !pb_guest(actor + 0xBC)) return 0;
    const uint32_t h = ld32(actor + 0xBC);
    if (!pb_guest(h)) return 0;
    const uint32_t prop = ld32(h);
    return pb_guest(prop) && pb_guest(prop + 0x20) ? prop : 0;
}
float g_turn_before[3], g_turn_wrote[3];
}  // namespace
// s12o: turn the picked player's facing by dLeftDeg degrees about its up vector (Rodrigues). Positive = left: for up (0,1,0) a right-handed rotation
// about +Y takes front (0,0,1) to (sin t, 0, cos t), so yaw = atan2(fx, fz) increases with t, the same left-positive convention as ct_toad_front.
// Returns true when written; *yawAfter = atan2(fx, fz) of the written front, in degrees.
bool ct_toad_turn(double dLeftDeg, double* yawAfter) {
    if (!pb_guest(g_toad_holder) || !toad_holder_ok(g_toad_holder)) return false;
    if (ld32(g_toad_holder + 8) < 1) return false;
    const uint32_t entries = ld32(g_toad_holder);
    const uint32_t prop = toad_prop(ld32(entries + 0xC * toad_pick_index(entries, ld32(g_toad_holder + 8))));
    if (!prop) return false;
    double f[3], u[3];
    for (int k = 0; k < 3; ++k) f[k] = u32_as_f32(ld32(prop + 0x0C + 4 * k)), u[k] = u32_as_f32(ld32(prop + 0x18 + 4 * k));
    if (!std::isfinite(f[0] + f[1] + f[2] + u[0] + u[1] + u[2])) return false;
    double un = std::sqrt(u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
    if (!(un > 1e-3)) u[0] = 0.0, u[1] = 1.0, u[2] = 0.0, un = 1.0;
    for (int k = 0; k < 3; ++k) u[k] /= un;
    const double fn = std::sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    if (!(fn > 1e-3)) return false;
    for (int k = 0; k < 3; ++k) g_turn_before[k] = float(f[k]);
    const double t = dLeftDeg * 3.14159265358979323846 / 180.0, c = std::cos(t), s = std::sin(t);
    const double ud = u[0] * f[0] + u[1] * f[1] + u[2] * f[2];
    const double cr[3] = {u[1] * f[2] - u[2] * f[1], u[2] * f[0] - u[0] * f[2], u[0] * f[1] - u[1] * f[0]};
    double n[3], nn = 0.0;
    for (int k = 0; k < 3; ++k) n[k] = f[k] * c + cr[k] * s + u[k] * ud * (1.0 - c), nn += n[k] * n[k];
    nn = std::sqrt(nn);
    if (!(nn > 1e-3)) return false;
    for (int k = 0; k < 3; ++k) {
        g_turn_wrote[k] = float(n[k] / nn);
        st32(prop + 0x0C + 4 * k, f32_as_u32(g_turn_wrote[k]));
    }
    if (yawAfter) *yawAfter = std::atan2(double(g_turn_wrote[0]), double(g_turn_wrote[2])) * 180.0 / 3.14159265358979323846;
    return true;
}
// s12o: the log line for the last ct_toad_turn write: front before, front written, front as it reads now (call from a later hook, before the next write).
bool ct_toad_turn_report(char* buf, size_t cap) {
    if (!pb_guest(g_toad_holder) || !toad_holder_ok(g_toad_holder) || ld32(g_toad_holder + 8) < 1) return false;
    const uint32_t entries = ld32(g_toad_holder);
    const uint32_t prop = toad_prop(ld32(entries + 0xC * toad_pick_index(entries, ld32(g_toad_holder + 8))));
    if (!prop) return false;
    float now[3];
    for (int k = 0; k < 3; ++k) now[k] = u32_as_f32(ld32(prop + 0x0C + 4 * k));
    std::snprintf(buf, cap, "front before (%.3f %.3f %.3f) -> wrote (%.3f %.3f %.3f); next frame (%.3f %.3f %.3f)%s", g_turn_before[0], g_turn_before[1],
        g_turn_before[2], g_turn_wrote[0], g_turn_wrote[1], g_turn_wrote[2], now[0], now[1], now[2],
        std::fabs(now[0] - g_turn_wrote[0]) + std::fabs(now[2] - g_turn_wrote[2]) < 0.01f ? " [kept]" : " [changed by the game]");
    return true;
}
// s15c: which course scene (its actor kit) and which player: a change means another course or another picked player. False: not readable.
bool ct_toad_ids(uint32_t* kit, uint32_t* actor) {
    if (!pb_guest(g_toad_holder) || !toad_holder_ok(g_toad_holder) || ld32(g_toad_holder + 8) < 1) return false;
    const uint32_t entries = ld32(g_toad_holder);
    *kit = g_toad_kit;
    *actor = ld32(entries + 0xC * toad_pick_index(entries, ld32(g_toad_holder + 8)));
    return true;
}
// s10d: true while the course scene is being drawn (ct_toad_probe runs from StageScene::drawMain, at most 2 game frames ago)
bool ct_toad_scene_active() { return g_toad_frame != ~0ull && g_ct_lens_frame <= g_toad_frame + 2; }
void ct_toad_probe(Cpu* c) {
    if (g_toad_frame == g_ct_lens_frame) return;  // once a game frame (plan B draws the scene twice)
    g_toad_frame = g_ct_lens_frame;
    const uint32_t scene = c->r[3];
    g_stage_scene = scene;  // s15c
    const uint32_t kit = pb_guest(scene) ? ld32(scene + 0x68) : 0;
    if (!pb_guest(kit)) return;
    {  // session 8g: once per kit, what [kit+0x28] holds
        static uint32_t dumped = 0;
        static int dumps = 0;
        if (dumped != kit && dumps < 8) {
            dumped = kit;
            ++dumps;
            const uint32_t h = ld32(kit + 0x28);
            const uint32_t e = pb_guest(h) ? ld32(h) : 0, a = pb_guest(e) ? ld32(e) : 0, t = pb_guest(a) ? ld32(a + 0x28) : 0;
            LOG("[ct toad] kit %08X +0x28 = %08X {%08X, %u, %u}; player 0 %08X, its +0x28 %08X -> (%g, %g, %g), its +0x7C %08X",
                kit, h, e, pb_guest(h) ? ld32(h + 4) : 0, pb_guest(h) ? ld32(h + 8) : 0, a, t, pb_guest(t) ? u32_as_f32(ld32(t)) : 0.0f,
                pb_guest(t) ? u32_as_f32(ld32(t + 4)) : 0.0f, pb_guest(t) ? u32_as_f32(ld32(t + 8)) : 0.0f, pb_guest(a) ? ld32(a + 0x7C) : 0);
        }
    }
    if (kit != g_toad_kit || !toad_holder_ok(g_toad_holder)) {
        g_toad_kit = kit;
        g_toad_holder = 0;
        uint32_t found = 0, at = 0;
        if (toad_holder_ok(ld32(kit + 0x28))) found = ld32(kit + 0x28), at = 0x28;  // session 8g: as 02291084 reads it
        for (uint32_t o = 0; !found && o < 0xC0; o += 4)
            if (toad_holder_ok(ld32(kit + o))) found = ld32(kit + o), at = o;
        if (!found) {
            // session 8d: from the 60th frame of a scene on, log where holder-like data is, once per kit
            static uint32_t kitSeen = 0;
            static unsigned long long since = 0;
            if (kitSeen != kit) kitSeen = kit, since = g_ct_lens_frame;
            if (g_ct_lens_frame - since > 60) {
                toad_search_log(kit);
                static uint32_t scanned = 0;
                static int scans = 0;
                if (scanned != kit && scans < 6) {  // session 8e
                    scanned = kit;
                    ++scans;
                    if (const uint32_t h = toad_scan(kit)) {
                        g_toad_holder = h;
                        LOG("[ct toad] scene %08X, actor kit %08X: player holder %08X found by the scan, %u of %u players", scene, kit, h,
                            ld32(h + 8), ld32(h + 4));
                    }
                }
            }
            return;  // no player yet (the course is still loading): tried again next frame
        }
        g_toad_holder = found;
        if (g_toad_notes < 20) {
            ++g_toad_notes;
            LOG("[ct toad] scene %08X, actor kit %08X: player holder %08X at kit+0x%X%s, %u of %u players", scene, kit, found, at,
                at == 0x28 ? " (as the game's own code reads it)" : " (NOT the expected +0x28)", ld32(found + 8), ld32(found + 4));
        }
    }
    {  // s12c: the player the game itself treats as current: 022B22D4(holder, 023D1930()); CT_VR_PLAYER_PICK=0 keeps entry 0
        static const bool on = [] { const char* e = std::getenv("CT_VR_PLAYER_PICK"); return !(e && e[0] == '0'); }();
        static uint32_t lastKit = 0, lastActor = ~0u;
        static int lastIdx = -2;
        if (on && f_023D1930 && f_022B22D4) {
            const uint32_t holder = g_toad_holder;
            const Cpu saved = *c;
            f_023D1930(c);
            const uint32_t port = c->r[3];
            c->r[3] = holder;
            c->r[4] = port;
            f_022B22D4(c);
            const uint32_t actor = c->r[3];
            *c = saved;
            const uint32_t entries = ld32(holder), count = ld32(holder + 8);
            int idx = -1;
            for (uint32_t i = 0; actor && i < count && i < 8; ++i)
                if (ld32(entries + i * 0xC) == actor) idx = int(i);
            g_toad_pick_actor = idx >= 0 ? actor : 0;  // not found in the list: fall back to entry 0
            if (kit != lastKit || idx != lastIdx || actor != lastActor) {
                lastKit = kit, lastIdx = idx, lastActor = actor;
                const uint32_t pa = idx >= 0 ? actor : ld32(entries);
                const uint32_t pk = pb_guest(pa) ? ld32(pa + 0x28) : 0;
                LOG("[ct toad] player pick: index %d of %u, actor 0x%08X, vt 0x%08X (port %u)%s", idx, count, actor,
                    pb_guest(pk) ? ld32(pk + 0xC) : 0, port, idx >= 0 ? "" : "; not in the list: entry 0");
            }
        } else {
            g_toad_pick_actor = 0;
        }
    }
    {  // s12g/s12k: hide the current player's model in first person (CT_VR_FP_HIDE_MODEL, default on; 0 off), show it again after.
        // s12k/s12l: CT_VR_FP_HIDE_MODE = model (default: each frame al::hideModel on the holder's current model M if it is not
        //       hidden or still draws; worked in the headset) | holder (holder hide f_0226EC3C; did not work) | actor (al::hideModel
        //       on the player actor) | both (holder + actor).
        // CT_VR_FP_HIDE_DIAG (default 0 = off; 1 on): "[ct hide]" lines, once a second and right after the hide.
        (void)pb_fp_hide_seed();
        const bool on = g_fpHideModel.load(std::memory_order_relaxed);  // s13d: live
        static const int mode = [] {  // 0 holder, 1 actor, 2 both, 3 model
            const char* e = std::getenv("CT_VR_FP_HIDE_MODE");
            if (e && !std::strcmp(e, "actor")) return 1;
            if (e && !std::strcmp(e, "both")) return 2;
            if (e && !std::strcmp(e, "holder")) return 0;
            return 3;
        }();
        static const bool diag = [] { const char* e = std::getenv("CT_VR_FP_HIDE_DIAG"); return e && e[0] == '1'; }();
        static bool modeLogged = false, arrLogged = false;
        static uint32_t enteredH = 0;  // the holder first person is hidden for (any mode)
        static uint32_t hiddenH = 0, hiddenKit = 0, hiddenActor = 0, hiddenA = 0, hiddenM = 0;
        static uint8_t hiddenPrev = 0, hiddenAPrev = 1;
        static auto lastDiag = PbClock::now();
        if (!modeLogged) {
            modeLogged = true;
            LOG("[ct fp] CT_VR_FP_HIDE_MODEL %s, CT_VR_FP_HIDE_MODE %s, CT_VR_FP_HIDE_DIAG %s", on ? "on" : "off",
                mode == 1 ? "actor" : mode == 2 ? "both" : mode == 3 ? "model" : "holder", diag ? "on" : "off");
        }
        auto holderOk = [](uint32_t h) { return pb_guest(h) && ld32(h) == 0x100794E4u && ld32(h + 4) == 0x10079554u; };
        auto runH = [&](void (*fn)(Cpu*), uint32_t h) {
            const Cpu saved = *c;
            c->r[3] = h;
            fn(c);
            *c = saved;
        };
        // [[X+0x80]+off] as a number, -1 when a pointer is not valid
        auto flag = [](uint32_t x, uint32_t off) -> int {
            if (!pb_guest(x)) return -1;
            const uint32_t q = ld32(x + 0x80);
            return pb_guest(q) ? int(ld8(q + off)) : -1;
        };
        // the draw-visible byte: [[[X+0x44]]+8]+0x10
        auto vis = [](uint32_t x) -> int {
            if (!pb_guest(x)) return -1;
            const uint32_t k = ld32(x + 0x44);
            if (!pb_guest(k)) return -1;
            const uint32_t k2 = ld32(k);
            if (!pb_guest(k2)) return -1;
            const uint32_t k3 = ld32(k2 + 8);
            return pb_guest(k3) ? int(ld8(k3 + 0x10)) : -1;
        };
        auto cur = [](uint32_t h) -> uint32_t {  // the holder's current model M
            const uint32_t arr = pb_guest(h) ? ld32(h + 0x14) : 0;
            if (!pb_guest(arr)) return 0;
            const uint32_t m = ld32(arr + 4 * ld32(h + 0x18));
            return pb_guest(m) ? m : 0;
        };
        auto num = [](int v, char* buf) { if (v < 0) std::strcpy(buf, "-"); else std::snprintf(buf, 8, "%d", v); };
        const bool fp = on && ct_vr_fp_on && ct_vr_fp_on();
        if (enteredH && (hiddenKit != kit || !holderOk(enteredH))) {  // the course is gone: nothing to call
            LOG("[ct fp] player model holder 0x%08X is gone (actor 0x%08X): forgotten", enteredH, hiddenActor);
            enteredH = hiddenH = hiddenA = hiddenM = 0;
        }
        uint32_t H = 0;
        const uint32_t actor = g_toad_pick_actor;
        if (actor && pb_guest(actor)) {
            const uint32_t h = ld32(actor + 0xF4);
            if (holderOk(h)) H = h;
        }
        bool diagNow = false;
        if (fp && H) {
            if (enteredH != H) {
                if (enteredH) {  // the earlier one comes back
                    if (hiddenH && hiddenPrev == 0 && f_0226EBC0) runH(f_0226EBC0, hiddenH);
                    if (hiddenA && hiddenAPrev == 0 && f_0233552C && pb_guest(hiddenA)) runH(f_0233552C, hiddenA);
                    if (hiddenM && f_0233552C && pb_guest(hiddenM)) runH(f_0233552C, hiddenM);
                }
                hiddenH = hiddenA = hiddenM = 0;
                if ((mode == 0 || mode == 2) && f_0226EC3C) {
                    hiddenPrev = ld8(H + 0x1D);
                    runH(f_0226EC3C, H);
                    hiddenH = H;
                }
                if ((mode == 1 || mode == 2) && f_02335610) {
                    const int f5 = flag(actor, 5);
                    hiddenAPrev = f5 < 0 ? 1 : uint8_t(f5);  // unreadable: do not show it again
                    runH(f_02335610, actor);
                    hiddenA = actor;
                }
                enteredH = H, hiddenKit = kit, hiddenActor = actor;
                diagNow = true;
                LOG("[ct fp] hid player model (mode %d): actor 0x%08X, holder 0x%08X, prev 0x1D=%u, now 0x1D=%u, actor f5 %d -> %d", mode, actor, H,
                    unsigned(hiddenPrev), unsigned(ld8(H + 0x1D)), flag(actor, 5) < 0 ? -1 : int(hiddenAPrev), flag(actor, 5));
                if (diag && !arrLogged) {
                    arrLogged = true;
                    const uint32_t arr = ld32(H + 0x14);
                    LOG("[ct hide] model array 0x%08X, index %u, field 1C %u:", arr, ld32(H + 0x18), ld32(H + 0x1C));
                    for (uint32_t i = 0; i < 4 && pb_guest(arr); ++i) {
                        const uint32_t m = ld32(arr + 4 * i);
                        char f0[8], f1[8], f5[8], v[8];
                        num(flag(m, 0), f0), num(flag(m, 1), f1), num(flag(m, 5), f5), num(vis(m), v);
                        LOG("[ct hide]   [%u] 0x%08X f0=%s f1=%s f5=%s vis=%s", i, m, f0, f1, f5, v);
                    }
                }
            }
            if (mode == 3 && f_02335610) {  // every frame: a re-show is undone
                const uint32_t M = cur(H);
                if (M && (flag(M, 5) == 0 || vis(M) > 0)) {
                    if (hiddenM && hiddenM != M && f_0233552C) runH(f_0233552C, hiddenM);
                    runH(f_02335610, M);
                    hiddenM = M;
                }
            }
            if (diag && (diagNow || PbClock::now() - lastDiag >= std::chrono::seconds(1))) {
                lastDiag = PbClock::now();
                const uint32_t M = cur(H);
                char mf0[8], mf1[8], mf5[8], mv[8], af5[8], av[8];
                num(flag(M, 0), mf0), num(flag(M, 1), mf1), num(flag(M, 5), mf5), num(vis(M), mv);
                num(flag(actor, 5), af5), num(vis(actor), av);
                LOG("[ct hide] H: 14=0x%08X 18=%u 1C=%u 1D=%u | M=0x%08X f0=%s f1=%s f5=%s vis=%s | A=0x%08X A44=0x%08X Af5=%s Avis=%s", ld32(H + 0x14),
                    ld32(H + 0x18), ld32(H + 0x1C), unsigned(ld8(H + 0x1D)), M, mf0, mf1, mf5, mv, actor, pb_guest(actor) ? ld32(actor + 0x44) : 0u, af5, av);
            }
        } else if (enteredH && !fp) {
            if (hiddenH && hiddenPrev == 0 && f_0226EBC0) runH(f_0226EBC0, hiddenH);
            if (hiddenA && hiddenAPrev == 0 && f_0233552C && pb_guest(hiddenA)) runH(f_0233552C, hiddenA);
            if (hiddenM && f_0233552C && pb_guest(hiddenM)) runH(f_0233552C, hiddenM);
            LOG("[ct fp] showed player model (mode %d): actor 0x%08X, holder 0x%08X, 0x1D=%u", mode, hiddenActor, enteredH, unsigned(ld8(enteredH + 0x1D)));
            enteredH = hiddenH = hiddenA = hiddenM = 0;
        }
        {   // s15b: the see-through-walls silhouettes are sub-actors (own class, vtable 100AB274) without IsSyncHide, so al::hideModel
            // on M leaves them drawn. The sub-actor keeper is [actor+0x74]: count +8, pointer array +0xC, an entry's actor at +0.
            constexpr int kMaxSil = 16, kMaxWalk = 64, kMaxDepth = 4;
            static uint32_t silKit = 0, silOwner[kMaxSil], silList[kMaxSil];  // the ones hidden by us, and the model each belongs to
            static int silN = 0;
            auto walk = [&](uint32_t root, uint32_t* out, int* walked) -> int {
                uint32_t stack[kMaxWalk];
                int depth[kMaxWalk], top = 0, seenActors = 0, n = 0;
                stack[top] = root, depth[top] = 0, ++top;
                while (top > 0) {
                    --top;
                    const uint32_t a = stack[top];
                    const int d = depth[top];
                    const uint32_t keeper = ld32(a + 0x74);
                    if (d >= kMaxDepth || !pb_guest(keeper)) continue;
                    const uint32_t count = ld32(keeper + 8), arr = ld32(keeper + 0xC);
                    if (count == 0 || count > 32 || !pb_guest(arr)) continue;
                    for (uint32_t i = 0; i < count && seenActors < kMaxWalk; ++i) {
                        const uint32_t e = ld32(arr + 4 * i);
                        if (!pb_guest(e)) continue;
                        const uint32_t child = ld32(e);
                        if (!pb_guest(child)) continue;
                        ++seenActors;
                        if (ld32(child) == 0x100AB274u && n < kMaxSil) {
                            bool dup = false;
                            for (int k = 0; k < n; ++k) dup |= out[k] == child;
                            if (!dup) out[n++] = child;
                        }
                        if (top < kMaxWalk) stack[top] = child, depth[top] = d + 1, ++top;
                    }
                }
                if (walked) *walked = seenActors;
                return n;
            };
            const bool hideSil = on && g_fpHideSil.load(std::memory_order_relaxed);  // s15c: never while Toad himself is shown
            const bool fpSil = ct_vr_fp_on && ct_vr_fp_on();
            const uint32_t curM = H ? cur(H) : 0;
            // show again (only ours): first person off, the switch off, Toad shown, or another model. s15c: one that the game's show
            // call did not take (clipped) stays in the list and is tried again every frame. Another course: forgotten, nothing to call.
            if (silN && kit != silKit) {
                LOG("[ct sil] another course: %d silhouette(s) forgotten", silN);
                silN = 0;
            }
            if (silN) {
                const char* whyShow = !fpSil ? "first person off" : !hideSil ? "switch off or Toad shown" : nullptr;
                int shown = 0, gone = 0, pending = 0, keep = 0;
                for (int i = 0; i < silN; ++i) {
                    const uint32_t s = silList[i], owner = silOwner[i];
                    if (whyShow || (curM && curM != owner)) {
                        uint32_t found[kMaxSil];
                        const int n = pb_guest(owner) ? walk(owner, found, nullptr) : 0;
                        bool present = false;
                        for (int k = 0; k < n; ++k) present |= found[k] == s;
                        if (!present) { ++gone; continue; }
                        if (flag(s, 5) == 1 && f_0233552C) runH(f_0233552C, s);
                        if (flag(s, 5) == 0) { ++shown; continue; }
                        ++pending;
                    }
                    silList[keep] = s, silOwner[keep] = owner, ++keep;
                }
                static int lastPending = 0;
                if (shown || gone || pending != lastPending) {
                    static int lines = 0;
                    if (lines < 200) {
                        ++lines;
                        LOG("[ct sil] %s: showed %d of %d silhouette(s) again, %d gone, %d still to show", whyShow ? whyShow : "another model", shown,
                            silN, gone, pending);
                    }
                }
                lastPending = pending;
                silN = keep;
            }
            if (fpSil && curM) {
                uint32_t found[kMaxSil];
                int walked = 0;
                const int n = walk(curM, found, &walked);
                static uint32_t toldM = 0, toldKit = 0;
                if (toldM != curM || toldKit != kit) {
                    toldM = curM, toldKit = kit;
                    LOG("[ct sil] model 0x%08X: %d sub-actor(s) walked, %d silhouette(s); CT_VR_FP_HIDE_SILHOUETTE %d", curM, walked, n, hideSil ? 1 : 0);
                }
                {  // address, flag5, visible byte: first time and on change, at most once a second
                    static uint32_t logA[kMaxSil];
                    static int logF[kMaxSil], logV[kMaxSil], logN = 0, lines = 0;
                    static auto lastSil = PbClock::time_point{};
                    const auto now = PbClock::now();
                    if (now - lastSil >= std::chrono::seconds(1)) {
                        int f5[kMaxSil], v[kMaxSil];
                        bool changed = n != logN;
                        for (int i = 0; i < n; ++i) {
                            f5[i] = flag(found[i], 5), v[i] = vis(found[i]);
                            changed |= i >= logN || logA[i] != found[i] || logF[i] != f5[i] || logV[i] != v[i];
                        }
                        if (changed && lines < 400) {
                            lastSil = now;
                            logN = n;
                            for (int i = 0; i < n; ++i) {
                                logA[i] = found[i], logF[i] = f5[i], logV[i] = v[i];
                                ++lines;
                                LOG("[ct sil] 0x%08X flag5=%d visible=%d (model 0x%08X)", found[i], f5[i], v[i], curM);
                            }
                        }
                    }
                }
                if (hideSil && f_02335610) {
                    for (int i = 0; i < n; ++i) {
                        if (flag(found[i], 5) != 0) continue;
                        runH(f_02335610, found[i]);
                        if (flag(found[i], 5) != 1) continue;  // dead or clipped: the game's call did nothing
                        bool have = false;
                        for (int k = 0; k < silN; ++k) have |= silList[k] == found[i];
                        if (!have && silN < kMaxSil) {
                            silOwner[silN] = curM;
                            silList[silN++] = found[i];
                            silKit = kit;
                            static int hlines = 0;
                            if (hlines < 100) { ++hlines; LOG("[ct sil] hid silhouette 0x%08X (model 0x%08X)", found[i], curM); }
                        }
                    }
                }
            }
        }
    }
    {  // s11r: the facing, once a second (CT_TOAD_FRONT_LOG=1 on; default off since s12a)
        static const bool on = [] { const char* e = std::getenv("CT_TOAD_FRONT_LOG"); return e && *e && *e != '0'; }();
        static auto lastFront = PbClock::now();
        static int frontLines = 0;
        if (on && frontLines < 3000 && PbClock::now() - lastFront >= std::chrono::seconds(1)) {
            lastFront = PbClock::now();
            ++frontLines;
            float fx = 0, fz = 0, raw[4];
            uint32_t vt = 0;
            const char* type = "?";
            const int st = toad_front_read(&fx, &fz, &vt, &type, raw);
            if (st == 2)
                LOG("[ct toad] vt=%08X type=%s raw=(%g, %g, %g, %g) yaw=%.1f deg (front %.3f, %.3f)", vt, type, raw[0], raw[1], raw[2], raw[3],
                    std::atan2(fx, fz) * 180.0 / 3.14159265358979323846, fx, fz);
            else
                LOG("[ct toad] vt=%08X type=%s raw=(%g, %g, %g, %g): %s", vt, type, raw[0], raw[1], raw[2], raw[3],
                    st == 1 ? "no facing (unknown type or bad numbers)" : "player not readable");
        }
    }
    static auto last = PbClock::now();
    if (PbClock::now() - last < std::chrono::seconds(1) || g_toad_lines >= 300) return;
    last = PbClock::now();
    ++g_toad_lines;
    float pos[4][3];
    const int n = ct_toad_positions(pos, 4);
    // the game camera of view 0 (its own place and target)
    float cam[3] = {0, 0, 0}, tgt[3] = {0, 0, 0};
    bool haveCam = false;
    if (f_0235AB0C) {
        const Cpu saved = *c;
        c->r[3] = scene + 0xC;
        f_0235AB0C(c);
        const uint32_t info = c->r[3];
        *c = saved;
        const uint32_t table = pb_guest(info) ? ld32(info + 4) : 0;
        const uint32_t v0 = pb_guest(table) ? ld32(table) : 0;
        const uint32_t camera = pb_guest(v0) ? ld32(v0 + 8) : 0;
        if (pb_guest(camera)) {
            haveCam = true;
            for (int k = 0; k < 3; ++k) {
                cam[k] = u32_as_f32(ld32(camera + 0x34 + 4 * k));
                tgt[k] = u32_as_f32(ld32(camera + 0x40 + 4 * k));
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        const float dx = tgt[0] - pos[i][0], dy = tgt[1] - pos[i][1], dz = tgt[2] - pos[i][2];
        const float ex = cam[0] - pos[i][0], ey = cam[1] - pos[i][1], ez = cam[2] - pos[i][2];
        LOG("[ct toad] player %d of %d at (%.0f, %.0f, %.0f); game camera at (%.0f, %.0f, %.0f), target (%.0f, %.0f, %.0f): "
            "target %.0f units from the player (%.0f, %.0f, %.0f), camera %.0f units away%s",
            i, n, pos[i][0], pos[i][1], pos[i][2], cam[0], cam[1], cam[2], tgt[0], tgt[1], tgt[2],
            std::sqrt(dx * dx + dy * dy + dz * dz), dx, dy, dz, std::sqrt(ex * ex + ey * ey + ez * ez),
            haveCam ? "" : " (no camera found)");
    }
}

// session 8l: the opening iris. StageScene's control (022916A8) sets the start wipe's hole every frame the
// wipe runs, at the layout position of the player's point (the player + the vector at 10109240) as the game
// camera sees it. In VR that camera is the headset's, so the hole is put at the layout's centre instead
// (the middle of the HUD panel, straight ahead), and the course holds that same point straight ahead
// (ct_xr_host.cpp, ct_iris_now).
extern "C" __attribute__((weak)) void f_0229D1CC_orig(Cpu* c);
namespace {
unsigned long long g_iris_frame = 0;  // the game frame the hole was last set in (0: never)
}  // namespace
// True while the game is setting the iris hole (this game frame or the one before); `point`: the game's
// point for it (player 0 + the offset).
bool ct_iris_now(double* point) {
    if (!g_iris_frame || g_ct_lens_frame > g_iris_frame + 180) return false;  // session 8n: set once; up to 3 s after
    float pos[4][3];
    if (ct_toad_positions(pos, 4) < 1) return false;
    for (int k = 0; k < 3; ++k) point[k] = double(pos[0][k]) + double(u32_as_f32(ld32(0x10109240u + 4 * k)));
    return std::isfinite(point[0] + point[1] + point[2]);
}
// session 8n: which setting of the hole (the game frame it was set in)
unsigned long long ct_iris_serial() { return g_iris_frame; }
extern "C" void hook_0229D1CC(Cpu* c) {
    const uint32_t at = c->r[4];
    const bool driven = g_ct_lens_driven != 0 && g_ct_lens_frame <= g_ct_lens_driven + 2;  // the headset drives the course camera
    {  // session 8m: the first calls, whatever they hold
        static int calls = 0;
        if (calls < 6) {
            ++calls;
            LOG("[ct iris] call %d: keeper %08X, position at %08X, from %08X, headset driving %d", calls, c->r[3], at, c->lr, driven ? 1 : 0);
        }
    }
    // session 8m: the position is on the caller's stack: the runtime's area (guest stacks) or MEM1
    const bool mem1 = (at >= mem::kRuntimeStart && at < mem::kRuntimeEnd - 8) || (at >= mem::kMem1 && at < mem::kMem1 + mem::kMem1Size - 8);
    if (pb_guest(at) || mem1) {
        const bool first = !g_iris_frame || g_ct_lens_frame > g_iris_frame + 30;
        g_iris_frame = g_ct_lens_frame;
        static int told = 0;
        if (first && told < 40) {
            ++told;
            LOG("[ct iris] the start wipe's hole at layout (%.1f, %.1f) as the game worked it out; offset above the player (%.0f, %.0f, %.0f)%s",
                u32_as_f32(ld32(at)), u32_as_f32(ld32(at + 4)), u32_as_f32(ld32(0x10109240u)), u32_as_f32(ld32(0x10109244u)),
                u32_as_f32(ld32(0x10109248u)), driven ? "; in VR put at the centre (0, 0)" : "");
        }
        if (driven) {
            st32(at, 0);
            st32(at + 4, 0);
        }
    }
    if (f_0229D1CC_orig) f_0229D1CC_orig(c);
}

// s12d: GuideMessage::startAppear (EUR v16 020F2A7C; r3 this, r4 icon type, r5 text, r6 duration in frames,
// -1 = no timer, f1 the root pane's Y in layout units; the End state runs when [this+0x5C] >= 0 and the step
// reaches it). The in-course how-to-play tips all pass -1 and f1 = 0 (the bottom of the screen). In VR (CT_VR=1):
// a timer (CT_VR_TIPS_FRAMES, default 180 = 3 s; 0 keeps -1) and Y moved up (CT_VR_TIPS_Y, default +550; 0 keeps
// the position). CT_VR_TIPS=0 leaves the tip untouched.
// s15c: Y defaults to +900 while the picture is head-tracked (the room view), +550 on the flat screen (CT_VR_TIPS_Y sets both);
// CT_VR_TIPS_COURSES (course ids, default "3,4" = 1-1 and 1-2; "all" = every course): tips in other courses are not shown.
// CT_VR_TIPS_TEST=1: the same in a flat run (CT_VR unset). Logged when something changes.
// s13e: run-time values for the VR menu (any thread); seeded once from the env vars, then the menu may overwrite them
std::atomic<bool> g_tipsOn{false}, g_wipeOn{false};
std::atomic<float> g_hudX{-600.0f}, g_hudY{300.0f}, g_vrWide{0.0f};
bool pb_menu_seed() {
    static const bool v = [] {
        const char* vr = std::getenv("CT_VR");
        const bool on = vr && vr[0] == '1';
        const char* e = std::getenv("CT_VR_TIPS");
        g_tipsOn.store(on && !(e && e[0] == '0'));
        e = std::getenv("CT_VR_WIPE_FILL");
        g_wipeOn.store(on && !(e && e[0] == '0'));
        e = std::getenv("CT_VR_HUD_X");
        g_hudX.store(e && *e ? float(std::atof(e)) : -600.0f);
        e = std::getenv("CT_VR_HUD_Y");
        g_hudY.store(e && *e ? float(std::atof(e)) : 300.0f);
        e = std::getenv("CT_VR_WIDE_ASPECT");
        const float w = !on ? 0.0f : e && *e ? float(std::atof(e)) : 3.2f;
        g_vrWide.store(w >= 1.2f && w <= 3.9f ? w : 0.0f);
        return true;
    }();
    return v;
}
void ct_frame_set_tips(bool on) { (void)pb_menu_seed(); g_tipsOn.store(on); }
void ct_frame_set_wipe(bool on) { (void)pb_menu_seed(); g_wipeOn.store(on); }
void ct_frame_set_hud(float x, float y) { (void)pb_menu_seed(); g_hudX.store(x); g_hudY.store(y); }
void ct_frame_set_wide(float a) { (void)pb_menu_seed(); g_vrWide.store(a); }
extern "C" __attribute__((weak)) void f_020F2A7C_orig(Cpu* c);
__attribute__((weak)) int ct_vr_flat_picture();  // ct_xr_host.cpp; 1 flat, 0 tracked, -1 not known yet
namespace {
struct TipsCfg {
    double yRoom = 900.0, yFlat = 550.0;
    bool test = false;
    int courses[32] = {};
    int nCourses = 0;  // 0: every course
};
const TipsCfg& tips_cfg() {
    static const TipsCfg cfg = [] {
        TipsCfg t;
        const char* e = std::getenv("CT_VR_TIPS_Y");
        if (e && *e) t.yRoom = t.yFlat = std::atof(e);
        const char* vr = std::getenv("CT_VR");
        e = std::getenv("CT_VR_TIPS_TEST");
        t.test = e && e[0] == '1' && !(vr && vr[0] == '1');
        e = std::getenv("CT_VR_TIPS_COURSES");
        for (const char* p = e ? e : "3,4"; *p && t.nCourses < 32;) {
            if (*p < '0' || *p > '9') { ++p; continue; }
            char* end = nullptr;
            t.courses[t.nCourses++] = int(std::strtol(p, &end, 10));
            p = end;
        }
        return t;
    }();
    return cfg;
}
// the course id as the game's own getter 022A322C reads it: [[[[StageScene+0xE4]+8]+0x40]+4]. -1: not readable.
int tips_course_id() {
    if (!ct_toad_scene_active()) return -1;  // the scene pointer may be a course that is gone
    uint32_t p = g_stage_scene;
    if (!pb_guest(p)) return -1;
    p = ld32(p + 0xE4);
    if (!pb_guest(p)) return -1;
    p = ld32(p + 8);
    if (!pb_guest(p)) return -1;
    p = ld32(p + 0x40);
    if (!pb_guest(p)) return -1;
    const int id = int(ld32(p + 4));
    return id > 0 && id < 1000 ? id : -1;
}
}  // namespace
void ct_frame_tips_config(char* buf, size_t cap) {
    const TipsCfg& t = tips_cfg();
    char list[200] = "all";
    int at = 0;
    for (int i = 0; i < t.nCourses && at < int(sizeof list) - 16; ++i) at += std::snprintf(list + at, sizeof list - at, "%s%d", i ? "," : "", t.courses[i]);
    std::snprintf(buf, cap, "CT_VR_TIPS_Y=%.0f (flat screen %.0f), CT_VR_TIPS_COURSES=%s, CT_VR_TIPS_TEST=%d", t.yRoom, t.yFlat, list, t.test ? 1 : 0);
}
extern "C" void hook_020F2A7C(Cpu* c) {
    (void)pb_menu_seed();
    const TipsCfg& cfg = tips_cfg();
    const char* tipsEnv = std::getenv("CT_VR_TIPS");
    const bool on = g_tipsOn.load(std::memory_order_relaxed) || (cfg.test && !(tipsEnv && tipsEnv[0] == '0'));  // s13e: live; s15c: the flat test
    static const int frames = [] {
        const char* e = std::getenv("CT_VR_TIPS_FRAMES");
        return e && *e ? std::atoi(e) : 180;
    }();
    if (on) {
        const bool room = ct_vr_flat_picture && ct_vr_flat_picture() == 0;
        const double dy = room ? cfg.yRoom : cfg.yFlat;
        const int id = tips_course_id();
        bool shown = cfg.nCourses == 0 || id < 0;  // unreadable: show
        for (int i = 0; i < cfg.nCourses; ++i) shown |= cfg.courses[i] == id;
        const int32_t oldFrames = int32_t(c->r[6]);
        const double oldY = c->f[1].ps0;
        int32_t newFrames = oldFrames;
        if (oldFrames == -1 && frames > 0) newFrames = frames;
        const double newY = oldY + dy;
        {  // log when it changes, per icon (one caller asks again every frame)
            const bool sc = pb_guest(g_stage_scene) && ct_toad_scene_active();
            const int d8 = sc ? int(ld32(g_stage_scene + 0xD8)) : -1, dc = sc ? int(ld32(g_stage_scene + 0xDC)) : -1,
                      e0 = sc ? int(ld32(g_stage_scene + 0xE0)) : -1;
            struct Told { int id, d8, dc, e0; bool shown, set; double y; };
            static Told told[16] = {};
            static int lines = 0;
            Told& t = told[c->r[4] & 15u];
            if (lines < 300 && (!t.set || t.id != id || t.d8 != d8 || t.dc != dc || t.e0 != e0 || t.shown != shown || t.y != newY)) {
                ++lines;
                t = Told{id, d8, dc, e0, shown, true, newY};
                LOG("[ct tips] %s: course id %d (scene +0xD8 %d, +0xDC %d, +0xE0 %d), icon %u, caller LR 0x%08X, frames %d->%d, y used %.1f->%.1f (%s)",
                    shown ? "shown" : "skipped", id, d8, dc, e0, c->r[4], c->lr, int(oldFrames), int(newFrames), oldY, newY,
                    room ? "room view" : "flat screen");
            }
        }
        if (!shown) return;  // s15c: not one of CT_VR_TIPS_COURSES: the tip is not started
        c->r[6] = uint32_t(newFrames);
        c->f[1].ps0 = newY;
    }
    if (f_020F2A7C_orig) f_020F2A7C_orig(c);
}

// s12e: the course HUD (StageSceneLayout, 1280x720; EUR v16 020F8394 = its exeWait, which runs during play,
// 020F7C20 = its constructor; r3 this). After the original: find panes with 0238ECCC (r3 = this+4, the IUseLayout
// interface; r4 = a pane name string in the game's rodata; r3 = the pane or 0). Pane: translation f32 x/y/z at
// +0x1C/+0x20/+0x24, flags byte at +0x44 (0x01 visible, 0x10 matrix dirty). "GuideMenu" (the "menu +" hint) is hidden;
// "Player", "Coin", "Item" get x = CT_VR_HUD_X (default -600.0) and y = CT_VR_HUD_Y (default 300.0), both absolute (owner's choice, s12 no-build run; layout axes: +x right, +y up; the HUD path does not clip at the canvas edge)
// (their own x/y are 0; the first originals are logged). CT_VR_HUD_TWEAK=0 off.
// s12h: pane pointers are cached for up to 4 layout instances (TV + GamePad alternate), LRU; looked up only when an entry is
// new or incomplete (120 tries per entry), and again if a cached pane left MEM2 or its vtable changed. Logged once per instance.
extern "C" __attribute__((weak)) void f_0238ECCC(Cpu* c);
extern "C" __attribute__((weak)) void f_020F8394_orig(Cpu* c);
extern "C" __attribute__((weak)) void f_020F7C20_orig(Cpu* c);
namespace {
void hud_tweak(Cpu* c, uint32_t self) {
    static const bool on = [] {
        const char* vr = std::getenv("CT_VR");
        const char* e = std::getenv("CT_VR_HUD_TWEAK");
        return vr && vr[0] == '1' && !(e && e[0] == '0');
    }();
    (void)pb_menu_seed();
    const float y = g_hudY.load(std::memory_order_relaxed), x = g_hudX.load(std::memory_order_relaxed);  // s13e: live
    if (!on || !f_0238ECCC || !pb_guest(self)) return;
    static const struct { const char* name; uint32_t at; } kNames[4] = {
        {"GuideMenu", 0x1002E3C8u}, {"Player", 0x10074424u}, {"Coin", 0x1000A568u}, {"Item", 0x10039824u}};
    static bool nameOk[4];
    static bool namesChecked = false;
    if (!namesChecked) {
        namesChecked = true;
        for (int i = 0; i < 4; ++i) {
            char got[16] = {};
            for (int k = 0; k < 15; ++k) got[k] = char(ld8(kNames[i].at + k));
            nameOk[i] = std::strcmp(got, kNames[i].name) == 0;
            LOG("[ct hud] pane name at 0x%08X: \"%s\" (%s \"%s\")", kNames[i].at, got, nameOk[i] ? "matches" : "DOES NOT MATCH, pane skipped, wanted", kNames[i].name);
        }
    }
    struct Ent {
        uint32_t self = 0;
        uint32_t pane[4] = {};
        uint32_t vt[4] = {};
        int tries = 0;
        unsigned long long stamp = 0;
        bool logged = false, doneLogged = false;
    };
    static Ent ents[4];
    static unsigned long long clock = 0;
    static bool origLogged[4] = {};
    Ent* e = nullptr;
    for (Ent& t : ents)
        if (t.self == self) e = &t;
    if (!e) {  // new instance: replace the least recently used entry
        e = &ents[0];
        for (Ent& t : ents)
            if (t.stamp < e->stamp) e = &t;
        *e = Ent();
        e->self = self;
    }
    e->stamp = ++clock;
    bool missing = false;
    for (int i = 0; i < 4; ++i) {
        if (!nameOk[i]) continue;
        if (e->pane[i] && !(pb_guest(e->pane[i]) && ld32(e->pane[i] + 8) == e->vt[i])) {  // stale (course changed, `this` reused)
            e->pane[i] = 0;
            e->tries = 0;
            e->doneLogged = false;
        }
        if (!e->pane[i]) missing = true;
    }
    if (missing && e->tries < 120) {
        const Cpu saved = *c;
        ++e->tries;
        for (int i = 0; i < 4; ++i) {
            if (!nameOk[i] || e->pane[i]) continue;
            c->r[3] = self + 4;
            c->r[4] = kNames[i].at;
            f_0238ECCC(c);
            const uint32_t p = c->r[3];
            e->pane[i] = pb_guest(p) ? p : 0;
            e->vt[i] = e->pane[i] ? ld32(p + 8) : 0;  // s12p: the pane vtable is at +8 (0238ECE4); word 0 is a list link
        }
        *c = saved;
        bool all = true;
        for (int i = 0; i < 4; ++i)
            if (nameOk[i] && !e->pane[i]) all = false;
        if ((!e->logged) || (all && !e->doneLogged)) {
            e->logged = true;
            e->doneLogged = all;
            LOG("[ct hud] StageSceneLayout this=0x%08X panes GuideMenu=0x%08X Player=0x%08X Coin=0x%08X Item=0x%08X%s, x=%.1f y=%.1f", self,
                e->pane[0], e->pane[1], e->pane[2], e->pane[3], all ? " (complete)" : " (incomplete)", double(x), double(y));
        }
    }
    uint32_t* pane = e->pane;
    if (pane[0]) st8(pane[0] + 0x44, uint8_t(ld8(pane[0] + 0x44) & ~0x01));
    for (int i = 1; i < 4; ++i) {
        if (!pane[i]) continue;
        if (!origLogged[i]) {
            origLogged[i] = true;
            LOG("[ct hud] %s original x=%.1f y=%.1f (pane 0x%08X)", kNames[i].name, double(u32_as_f32(ld32(pane[i] + 0x1C))),
                double(u32_as_f32(ld32(pane[i] + 0x20))), pane[i]);
        }
        st32(pane[i] + 0x1C, f32_as_u32(x));
        st32(pane[i] + 0x20, f32_as_u32(y));
        st8(pane[i] + 0x44, uint8_t(ld8(pane[i] + 0x44) | 0x10));
    }
}
}  // namespace
extern "C" void hook_020F8394(Cpu* c) {
    const uint32_t self = c->r[3];
    if (f_020F8394_orig) f_020F8394_orig(c);
    hud_tweak(c, self);
}
extern "C" void hook_020F7C20(Cpu* c) {
    const uint32_t self = c->r[3];
    if (f_020F7C20_orig) f_020F7C20_orig(c);
    hud_tweak(c, self);
}

// s12f: the mine-cart ride's turnip throw. 02201328 = the truck's shoot function (runs every frame of the ride);
// 021D01E0 (r3 bullet, r4 &origin (3 f32), r5 &dir (3 f32)) copies dir to bullet+0x90 and is called from the shoot
// function at 0x022014A4 (LR 0x022014A8). In first person (CT_VR_FP_HEAD_AIM, default on; 0 off) that dir is replaced by
// normalize(headForward*100 - (0, CT_VR_FP_AIM_DROP, 0)) (the game's own: normalize(target - position - (0, 8, 0))),
// headForward in game world space from ct_xr_host.cpp. Other callers of 021D01E0 are left alone. The first 10 throws
// of a ride are logged with the game's dir, ours and the head forward.
extern "C" __attribute__((weak)) void f_02201328_orig(Cpu* c);
extern "C" __attribute__((weak)) void f_021D01E0_orig(Cpu* c);
__attribute__((weak)) bool ct_vr_fp_on();                         // ct_xr_host.cpp
__attribute__((weak)) bool ct_vr_fp_head_forward(double* fwd);    // ct_xr_host.cpp
__attribute__((weak)) bool ct_vr_cart_cam_on();                    // s13n: ct_xr_host.cpp (also declared further down)
__attribute__((weak)) int ct_vr_cart_aim_mode();                   // s13n: 0 game, 1 gaze, 2 pointer
__attribute__((weak)) bool ct_vr_cart_aim_target(double* dirW, double* pointW);   // s13n: the controller's ray in game world space
namespace {
bool g_truck_seen = false;
unsigned long long g_truck_frame = 0;
int g_truck_logs = 0;
bool g_cart_aim_logged = false;   // s13n: the first override of a ride was logged
bool g_cart_org_logged = false;   // s13o: the first pointer throw (origin change) of a ride was logged
}
extern "C" void hook_02201328(Cpu* c) {
    if (!g_truck_seen || g_ct_lens_frame > g_truck_frame + 300) { g_truck_logs = 0; g_cart_aim_logged = false; g_cart_org_logged = false; }  // a new ride
    g_truck_seen = true;
    g_truck_frame = g_ct_lens_frame;
    if (f_02201328_orig) f_02201328_orig(c);
}
// s12j: the mine-cart ride is running (the truck's shoot function ran in the last 2 game frames). Game thread.
bool ct_truck_active() { return g_truck_seen && g_ct_lens_frame <= g_truck_frame + 2; }
extern "C" void hook_021D01E0(Cpu* c) {
    static const bool on = [] {
        const char* e = std::getenv("CT_VR_FP_HEAD_AIM");
        return !(e && e[0] == '0');
    }();
    static const double drop = [] {
        const char* e = std::getenv("CT_VR_FP_AIM_DROP");
        return e && *e ? std::atof(e) : 8.0;
    }();
    const uint32_t dir = c->r[5];
    static const double aimK = [] {
        const char* e = std::getenv("CT_VR_CART_AIM_DIST");
        const double v = e && *e ? std::atof(e) : 1500.0;
        return v > 1.0 ? v : 1500.0;
    }();
    auto okAddr = [](uint32_t a) {
        return !(a & 3) && ((a >= mem::kRuntimeStart && a < mem::kRuntimeEnd - 16) || (a >= mem::kMem1 && a < mem::kMem1 + mem::kMem1Size - 16) || pb_guest(a));
    };
    const int mode = ct_vr_cart_aim_mode ? ct_vr_cart_aim_mode() : 1;   // s13n: 0 game, 1 gaze, 2 pointer
    const bool viewOn = ct_vr_fp_on && ct_vr_fp_on();   // s13o: first person only; the cart's third-person camera keeps the game's aim
    static const bool orgController = [] {   // s13o: CT_VR_CART_AIM_ORIGIN = controller (default) | hand (s13n: origin kept, converge on pw + K * ray)
        const char* e = std::getenv("CT_VR_CART_AIM_ORIGIN");
        return !(e && !std::strcmp(e, "hand"));
    }();
    bool setOrg = false;
    double pwv[3] = {0, 0, 0};
    if (on && mode != 0 && c->lr == 0x022014A8u && okAddr(dir) && viewOn) {
        double d[3], h[3] = {0, 0, 0}, pt[3] = {0, 0, 0};
        bool have = false;
        const uint32_t org = c->r[4];
        if (mode == 2) {   // pointer: dir = normalize(P - origin), P = the controller's place + K * ray
            double dw[3], pw[3];
            if (okAddr(org) && ct_vr_cart_aim_target && ct_vr_cart_aim_target(dw, pw)) {
                const double o[3] = {double(u32_as_f32(ld32(org))), double(u32_as_f32(ld32(org + 4))), double(u32_as_f32(ld32(org + 8)))};
                for (int k = 0; k < 3; ++k) { h[k] = dw[k]; pt[k] = pw[k] + aimK * dw[k]; d[k] = orgController ? dw[k] : pt[k] - o[k]; pwv[k] = pw[k]; }
                setOrg = orgController && std::isfinite(pw[0] + pw[1] + pw[2]);
                if (setOrg && !g_cart_org_logged) {
                    g_cart_org_logged = true;
                    LOG("[ct cart aim] first pointer throw this ride: origin (%.1f, %.1f, %.1f) -> controller pw (%.1f, %.1f, %.1f), dir (%.3f, %.3f, %.3f)", o[0], o[1], o[2], pw[0], pw[1], pw[2], dw[0], dw[1], dw[2]);
                }
                const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
                if (n > 1e-6 && std::isfinite(n)) { for (double& v : d) v /= n; have = true; }
            }
        }
        if (!have && ct_vr_fp_head_forward && ct_vr_fp_head_forward(h)) {   // gaze (s12f, now also in the cart camera); s15i: also pointer mode without a tracked controller
            d[0] = h[0] * 100.0; d[1] = h[1] * 100.0 - drop; d[2] = h[2] * 100.0;
            const double n = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            if (n > 1e-6 && std::isfinite(n)) { for (double& v : d) v /= n; have = true; }
        }
        if (have) {
            if (g_truck_logs < 10) {
                ++g_truck_logs;
                LOG("[ct aim] truck throw (%s): game dir (%.3f, %.3f, %.3f) -> dir (%.3f, %.3f, %.3f); forward/ray (%.3f, %.3f, %.3f), drop %.1f, origin (%.1f, %.1f, %.1f)",
                    mode == 2 ? "pointer" : "gaze", double(u32_as_f32(ld32(dir))), double(u32_as_f32(ld32(dir + 4))), double(u32_as_f32(ld32(dir + 8))), d[0], d[1], d[2],
                    h[0], h[1], h[2], drop, double(u32_as_f32(ld32(org))), double(u32_as_f32(ld32(org + 4))), double(u32_as_f32(ld32(org + 8))));
            }
            if (!g_cart_aim_logged) {
                g_cart_aim_logged = true;
                LOG("[ct cart aim] first override this ride (%s): dir (%.3f, %.3f, %.3f)%s", mode == 2 ? "pointer" : "gaze", d[0], d[1], d[2],
                    mode == 2 ? " toward the controller ray's far point" : "");
            }
            for (int k = 0; k < 3; ++k) st32(dir + 4 * k, f32_as_u32(float(d[k])));
            if (setOrg) for (int k = 0; k < 3; ++k) st32(org + 4 * k, f32_as_u32(float(pwv[k])));   // s13o: r4 is a caller stack copy
        }
    }
    if (f_021D01E0_orig) f_021D01E0_orig(c);
}

// s14c: the headlamp follows the head in first person (CT_VR_FP_LAMP: default 2 since s14f; 0 = off, 1 = the drawn light only,
// 2 = the drawn light and the gameplay query). 023E501C (r3 joint connector, r4 &position, r5 &quaternion x,y,z,w, r6 &scale) is the pose
// of a light's joint. The spot light update 023AE190 calls it with LR 0x023AE230 (the drawn light, with its wall ray); the gameplay query
// 023A29E4 calls it through 023E4748 with LR 0x023A2AA8. The light direction is minus the quaternion's Y axis (02323414: Y = (2(xy-zw),
// 1-2(x^2+z^2), 2(yz+xw))). After the original, in first person, when r3 is the headlamp connector (L+0x28) of the current player model M
// (keeper [M+0x6C]: count +0, array of lights +8; L+0x24 = name; the name is the Shift-JIS string of the headlamp, as in
// InitPrePassLight.byml), the quaternion at r5 is turned by the shortest rotation so that minus its Y axis is the head direction.
// Position and scale stay. The beam effect (0226B874, matrix at M+0xD4) is only logged. Other lights (BoxLight, SpotLightPatroller)
// have another connector and are not touched.
extern "C" __attribute__((weak)) void f_023E501C_orig(Cpu* c);
namespace {
struct LampLog {
    int lines = 0, notFound = 0, cntDrawn = 0, cntQuery = 0;
    PbClock::time_point last{};
    bool started = false;
} g_lamp;
bool lamp_range(uint32_t a) {   // a guest address that may be read (as okAddr in hook_021D01E0, without the alignment)
    return (a >= mem::kRuntimeStart && a < mem::kRuntimeEnd - 16) || (a >= mem::kMem1 && a < mem::kMem1 + mem::kMem1Size - 16) || pb_guest(a);
}
bool lamp_name_ok(uint32_t p) {
    static const uint8_t sjis[12] = {0x83, 0x77, 0x83, 0x62, 0x83, 0x68, 0x83, 0x89, 0x83, 0x43, 0x83, 0x67};
    static const uint8_t utf8[18] = {0xE3, 0x83, 0x98, 0xE3, 0x83, 0x83, 0xE3, 0x83, 0x89, 0xE3, 0x83, 0xA9, 0xE3, 0x82, 0xA4, 0xE3, 0x83, 0x88};
    if (!lamp_range(p) || !lamp_range(p + 24)) return false;
    bool a = true, b = true;
    for (int i = 0; i < 12 && a; ++i) a = ld8(p + i) == sjis[i];
    if (a) return ld8(p + 12) == 0;
    for (int i = 0; i < 18 && b; ++i) b = ld8(p + i) == utf8[i];
    return b && ld8(p + 18) == 0;
}
// the headlamp connector (L+0x28) of the current player's model; 0 when not found. *Mout = the model (0 if not reached).
uint32_t lamp_find(uint32_t* Mout) {
    *Mout = 0;
    const uint32_t A = g_toad_pick_actor;
    if (!pb_guest(A)) return 0;
    const uint32_t H = ld32(A + 0xF4);
    if (!(pb_guest(H) && ld32(H) == 0x100794E4u && ld32(H + 4) == 0x10079554u)) return 0;
    const uint32_t arr = ld32(H + 0x14), idx = ld32(H + 0x18);
    if (!pb_guest(arr) || idx > 15) return 0;
    const uint32_t M = ld32(arr + 4 * idx);
    if (!pb_guest(M)) return 0;
    *Mout = M;
    const uint32_t K = ld32(M + 0x6C);
    if (!pb_guest(K)) return 0;
    const uint32_t n = ld32(K), a = ld32(K + 8);
    if (n == 0 || n > 32 || !pb_guest(a)) return 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t L = ld32(a + 4 * i);
        if (pb_guest(L) && lamp_name_ok(ld32(L + 0x24))) return ld32(L + 0x28);
    }
    return 0;
}
// the light's direction from a quaternion (x, y, z, w; need not be exactly unit): minus its Y axis, normalised. False when the quaternion is bad.
bool lamp_dir(const double* q, double* d) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (!(n > 1e-6) || !std::isfinite(n)) return false;
    const double x = q[0] / n, y = q[1] / n, z = q[2] / n, w = q[3] / n;
    d[0] = -2.0 * (x * y - z * w);
    d[1] = -(1.0 - 2.0 * (x * x + z * z));
    d[2] = -2.0 * (y * z + x * w);
    return true;
}
double lamp_angle(const double* a, const double* b) {
    double dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
    dot = dot > 1.0 ? 1.0 : dot < -1.0 ? -1.0 : dot;
    return std::acos(dot) * 180.0 / 3.14159265358979323846;
}
// ---- s14e ----
int lamp_mode() {
    static const int mode = [] {
        const char* e = std::getenv("CT_VR_FP_LAMP");
        const int v = e && *e ? std::atoi(e) : 2;   // s14f: on by default (locked in by the owner)
        const int m = v <= 0 ? 0 : v == 1 ? 1 : 2;
        LOG("[ct lamp] CT_VR_FP_LAMP=%d (0 off, 1 the drawn light, 2 the drawn light and the gameplay query)", m);
        return m;
    }();
    return mode;
}
// s14e (mode 2): the gameplay of the lamp is decided by the player's "FlashRange" hit sensor (radius 400), which sits at the body offset (-50, 200, 500); the lamp
// handler 0224878C runs only for objects overlapping it. Sensor = element of the actor's keeper [A+0x4C] (+4 count, +8 array of sensors; 0237CC08 adds one, 0237B6DC
// fills it: +0 name pointer, +0x2C owner, +0x30 pointer to the position, +0x38..0x40 local offset). 0237B838 sets the world position (+8, +0xC, +0x10) = *(+0x30) + R * offset
// (0251155C: rows of the matrix at A+0x1D8, row stride 0x10). We rewrite the local offset so that R * offset = (-50, 200, 500) turned to the head's yaw.
const float kFlashOrig[3] = {-50.0f, 200.0f, 500.0f};
struct FlashState {
    uint32_t actor = 0, keeper = 0, sensor = 0;
    int nameAt = 0;
    bool written = false;
    unsigned long long lastFrame = 0;
    unsigned writes = 0, mismatch = 0, matrixOdd = 0, headBad = 0, flatBad = 0, notFound = 0;
    double want[3] = {0, 0, 0}, act[3] = {0, 0, 0};
    int logs = 0;
} g_flash;
struct FrontLog {   // the Boo facing test's front vector (hook_0233B11C)
    unsigned calls[3] = {0, 0, 0}, mine[3] = {0, 0, 0}, over[3] = {0, 0, 0};
    double body[3] = {0, 0, 0}, head[3] = {0, 0, 0};
    bool have = false;
} g_front;
bool flash_name_ok(uint32_t p) {
    static const char n[] = "FlashRange";   // sizeof 11: with the terminator
    if (!lamp_range(p) || !lamp_range(p + 16)) return false;
    for (int i = 0; i < 11; ++i) if (ld8(p + i) != uint8_t(n[i])) return false;
    return true;
}
uint32_t flash_find(uint32_t A, uint32_t* keeperOut, int* nameAt) {   // the FlashRange sensor of actor A, 0 if none
    if (!pb_guest(A)) return 0;
    const uint32_t K = ld32(A + 0x4C);
    if (!pb_guest(K)) return 0;
    const uint32_t n = ld32(K + 4), arr = ld32(K + 8);
    if (n == 0 || n > 64 || !pb_guest(arr)) return 0;
    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t S = ld32(arr + 4 * i);
        if (!pb_guest(S) || !pb_guest(S + 0x48) || ld32(S + 0x2C) != A) continue;
        for (int at = 0; at <= 4; at += 4)
            if (flash_name_ok(ld32(S + at))) { *keeperOut = K; *nameAt = at; return S; }
    }
    return 0;
}
bool flash_matrix(uint32_t A, double r[3][3]) {   // rows of the 3x4 matrix at A+0x1D8 (row stride 0x10)
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            const float v = u32_as_f32(ld32(A + 0x1D8 + 16 * i + 4 * j));
            if (!std::isfinite(v) || std::fabs(v) > 1e4f) return false;
            r[i][j] = double(v);
        }
    return true;
}
bool flash_inv(const double a[3][3], double o[3][3], double* det) {
    const double d = a[0][0] * (a[1][1] * a[2][2] - a[1][2] * a[2][1]) - a[0][1] * (a[1][0] * a[2][2] - a[1][2] * a[2][0]) + a[0][2] * (a[1][0] * a[2][1] - a[1][1] * a[2][0]);
    *det = d;
    if (!std::isfinite(d) || std::fabs(d) < 1e-9) return false;
    o[0][0] = (a[1][1] * a[2][2] - a[1][2] * a[2][1]) / d; o[0][1] = (a[0][2] * a[2][1] - a[0][1] * a[2][2]) / d; o[0][2] = (a[0][1] * a[1][2] - a[0][2] * a[1][1]) / d;
    o[1][0] = (a[1][2] * a[2][0] - a[1][0] * a[2][2]) / d; o[1][1] = (a[0][0] * a[2][2] - a[0][2] * a[2][0]) / d; o[1][2] = (a[0][2] * a[1][0] - a[0][0] * a[1][2]) / d;
    o[2][0] = (a[1][0] * a[2][1] - a[1][1] * a[2][0]) / d; o[2][1] = (a[0][1] * a[2][0] - a[0][0] * a[2][1]) / d; o[2][2] = (a[0][0] * a[1][1] - a[0][1] * a[1][0]) / d;
    return true;
}
void flash_mul(const double m[3][3], const double* v, double* o) {
    for (int i = 0; i < 3; ++i) o[i] = m[i][0] * v[0] + m[i][1] * v[1] + m[i][2] * v[2];
}
// put the original offset back, only if the actor, keeper, sensor and the name are still what we wrote to
void flash_restore(const char* why) {
    FlashState& f = g_flash;
    if (!f.written) return;
    f.written = false;
    bool ok = pb_guest(f.actor) && ld32(f.actor + 0x4C) == f.keeper && pb_guest(f.keeper) && pb_guest(f.sensor) && pb_guest(f.sensor + 0x48) && ld32(f.sensor + 0x2C) == f.actor &&
              flash_name_ok(ld32(f.sensor + f.nameAt));
    if (ok) {
        const uint32_t n = ld32(f.keeper + 4), arr = ld32(f.keeper + 8);
        bool in = false;
        if (n > 0 && n <= 64 && pb_guest(arr)) for (uint32_t i = 0; i < n && !in; ++i) in = ld32(arr + 4 * i) == f.sensor;
        ok = in;
    }
    if (ok) for (int k = 0; k < 3; ++k) st32(f.sensor + 0x38 + 4 * k, f32_as_u32(kFlashOrig[k]));
    if (f.logs < 30 && g_lamp.lines < 300) {
        ++f.logs; ++g_lamp.lines;
        LOG("[ct lamp] s14e: FlashRange sensor offset %s (%s); actor 0x%08X sensor 0x%08X", ok ? "restored to (-50, 200, 500)" : "NOT restored (actor, keeper or sensor changed)", why, f.actor, f.sensor);
    }
}
// on the drawn-light call: the sensor's local offset so that the world offset is (-50,200,500) turned to the head's yaw
void flash_update(uint32_t A) {
    FlashState& f = g_flash;
    double h[3];
    if (!(ct_vr_fp_head_forward && ct_vr_fp_head_forward(h))) { ++f.headBad; return; }
    const double hn = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]), hfl = std::sqrt(h[0] * h[0] + h[2] * h[2]);
    if (!(hn > 1e-6) || !std::isfinite(hn)) { ++f.headBad; return; }
    if (hfl / hn < 0.1) { ++f.flatBad; return; }   // looking (nearly) straight up or down: the offset stays as it is
    uint32_t K = 0;
    int at = 0;
    const uint32_t S = flash_find(A, &K, &at);
    if (!S) { ++f.notFound; return; }
    if (f.written && (f.sensor != S || f.actor != A)) flash_restore("sensor or actor changed");
    double R[3][3], Ri[3][3], det = 0;
    if (!flash_matrix(A, R) || !flash_inv(R, Ri, &det) || std::fabs(det) < 0.01 || std::fabs(det) > 100.0) { ++f.matrixOdd; return; }   // scale is handled by the inverse, but not a crazy one
    const double bf = std::sqrt(R[0][2] * R[0][2] + R[2][2] * R[2][2]);
    if (!(bf > 0.2)) { ++f.matrixOdd; return; }
    const uint32_t pos = ld32(S + 0x30);
    if (!pb_guest(pos) || !pb_guest(pos + 0x10)) { ++f.notFound; return; }
    double cur[3], exp0[3];
    for (int k = 0; k < 3; ++k) cur[k] = double(u32_as_f32(ld32(S + 0x38 + 4 * k)));
    flash_mul(R, cur, exp0);
    const double sp[3] = {double(u32_as_f32(ld32(S + 8))), double(u32_as_f32(ld32(S + 0xC))), double(u32_as_f32(ld32(S + 0x10)))};
    const double pp[3] = {double(u32_as_f32(ld32(pos))), double(u32_as_f32(ld32(pos + 4))), double(u32_as_f32(ld32(pos + 8)))};
    for (int k = 0; k < 3; ++k) f.act[k] = sp[k] - pp[k];
    {   // the matrix at A+0x1D8 must be the one the game turns the offset with: the sensor's world offset from its last update should look like R * (its offset)
        double d2 = 0, e2 = 0;
        for (int k = 0; k < 3; ++k) { d2 += (f.act[k] - exp0[k]) * (f.act[k] - exp0[k]); e2 += exp0[k] * exp0[k]; }
        if (!std::isfinite(d2) || !(e2 > 1.0) || std::sqrt(d2) > 0.8 * std::sqrt(e2)) { ++f.mismatch; return; }
    }
    double O[3] = {double(kFlashOrig[0]), double(kFlashOrig[1]), double(kFlashOrig[2])}, W0[3];
    flash_mul(R, O, W0);   // the body's own world offset
    const double bx = R[0][2] / bf, bz = R[2][2] / bf, hx = h[0] / hfl, hz = h[2] / hfl;
    const double c = bx * hx + bz * hz, s = bz * hx - bx * hz;   // turn about the vertical axis, body front -> head front (flat)
    const double W[3] = {W0[0] * c + W0[2] * s, W0[1], -W0[0] * s + W0[2] * c}, *Wp = W;
    double v[3];
    flash_mul(Ri, Wp, v);
    for (int k = 0; k < 3; ++k) if (!std::isfinite(v[k]) || std::fabs(v[k]) > 1e5) { ++f.matrixOdd; return; }
    for (int k = 0; k < 3; ++k) st32(S + 0x38 + 4 * k, f32_as_u32(float(v[k])));
    const bool first = !f.written || f.sensor != S;
    f.actor = A; f.keeper = K; f.sensor = S; f.nameAt = at; f.written = true; f.lastFrame = g_ct_lens_frame;
    for (int k = 0; k < 3; ++k) f.want[k] = W[k];
    ++f.writes;
    if (first && f.logs < 30 && g_lamp.lines < 300) {
        ++f.logs; ++g_lamp.lines;
        LOG("[ct lamp] s14e: FlashRange sensor 0x%08X (name at +%d) of actor 0x%08X: local offset (%.1f, %.1f, %.1f) -> (%.1f, %.1f, %.1f), world offset (%.1f, %.1f, %.1f) -> (%.1f, %.1f, %.1f) (body front -> head yaw)",
            S, at, A, cur[0], cur[1], cur[2], v[0], v[1], v[2], W0[0], W0[1], W0[2], W[0], W[1], W[2]);
    }
}
}  // namespace
extern "C" void hook_023E501C(Cpu* c) {
    const int mode = lamp_mode();
    const uint32_t lr = c->lr, conn = c->r[3], quat = c->r[5];
    if (f_023E501C_orig) f_023E501C_orig(c);
    if (mode == 0) return;
    const bool drawn = lr == 0x023AE230u, query = mode == 2 && lr == 0x023A2AA8u;
    if (!drawn && !query) return;
    if (!(ct_vr_fp_on && ct_vr_fp_on())) return;
    const auto now = PbClock::now();
    uint32_t M = 0;
    const uint32_t lamp = lamp_find(&M);
    if (!lamp) {
        if (g_lamp.notFound < 20 && g_lamp.lines < 300 && (!g_lamp.started || now - g_lamp.last >= std::chrono::seconds(1))) {
            ++g_lamp.notFound; ++g_lamp.lines;
            LOG("[ct lamp] headlamp connector not found (actor 0x%08X, model 0x%08X, caller LR 0x%08X, r3 0x%08X)", g_toad_pick_actor, M, lr, conn);
        }
        return;
    }
    if (conn != lamp) return;   // another light (BoxLight, SpotLightPatroller, ...)
    if (drawn && mode == 2) flash_update(g_toad_pick_actor);   // s14e: the FlashRange sensor follows the head's yaw
    double hd[3] = {0, 0, 0}, gd[3] = {0, 0, 0}, ang = 0;
    bool headOk = false, gameOk = false, wrote = false;
    if (lamp_range(quat) && !(quat & 3)) {
        double q[4];
        for (int k = 0; k < 4; ++k) q[k] = double(u32_as_f32(ld32(quat + 4 * k)));
        gameOk = lamp_dir(q, gd);
        double h[3];
        if (gameOk && ct_vr_fp_head_forward && ct_vr_fp_head_forward(h)) {
            const double hn = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]);
            if (hn > 1e-6 && std::isfinite(hn)) { for (int k = 0; k < 3; ++k) hd[k] = h[k] / hn; headOk = true; }
        }
        if (headOk) {
            const double dot = gd[0] * hd[0] + gd[1] * hd[1] + gd[2] * hd[2];
            ang = lamp_angle(gd, hd);
            double dq[4];   // the shortest rotation from gd to hd (x, y, z, w)
            double ax[3] = {gd[1] * hd[2] - gd[2] * hd[1], gd[2] * hd[0] - gd[0] * hd[2], gd[0] * hd[1] - gd[1] * hd[0]};
            if (dot < -0.999999) {   // opposite: any axis perpendicular to gd, a half turn
                const double t[3] = {std::fabs(gd[0]) > 0.9 ? 0.0 : 1.0, std::fabs(gd[0]) > 0.9 ? 1.0 : 0.0, 0.0};
                ax[0] = gd[1] * t[2] - gd[2] * t[1]; ax[1] = gd[2] * t[0] - gd[0] * t[2]; ax[2] = gd[0] * t[1] - gd[1] * t[0];
                dq[3] = 0.0;
            } else {
                dq[3] = 1.0 + dot;
            }
            dq[0] = ax[0]; dq[1] = ax[1]; dq[2] = ax[2];
            const double dn = std::sqrt(dq[0] * dq[0] + dq[1] * dq[1] + dq[2] * dq[2] + dq[3] * dq[3]);
            if (dn > 1e-9 && std::isfinite(dn) && ang > 1e-4) {
                for (double& v : dq) v /= dn;
                const double qn = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
                const double b[4] = {q[0] / qn, q[1] / qn, q[2] / qn, q[3] / qn};
                double r[4];   // dq * b (Hamilton): the game's rotation first, then dq in world space
                r[3] = dq[3] * b[3] - (dq[0] * b[0] + dq[1] * b[1] + dq[2] * b[2]);
                r[0] = dq[3] * b[0] + b[3] * dq[0] + (dq[1] * b[2] - dq[2] * b[1]);
                r[1] = dq[3] * b[1] + b[3] * dq[1] + (dq[2] * b[0] - dq[0] * b[2]);
                r[2] = dq[3] * b[2] + b[3] * dq[2] + (dq[0] * b[1] - dq[1] * b[0]);
                const double rn = std::sqrt(r[0] * r[0] + r[1] * r[1] + r[2] * r[2] + r[3] * r[3]);
                if (rn > 1e-9 && std::isfinite(rn)) {
                    for (int k = 0; k < 4; ++k) st32(quat + 4 * k, f32_as_u32(float(r[k] / rn)));
                    wrote = true;
                }
            }
        }
    }
    if (wrote || (headOk && ang <= 1e-4)) { if (drawn) ++g_lamp.cntDrawn; else ++g_lamp.cntQuery; }
    if (!drawn || g_lamp.lines >= 300) return;   // one log line per second, on the drawn light's call
    if (g_lamp.started && now - g_lamp.last < std::chrono::seconds(1)) return;
    g_lamp.started = true;
    g_lamp.last = now;
    ++g_lamp.lines;
    const uint32_t A = g_toad_pick_actor;
    char beam[200] = "n/a";
    if (M && pb_guest(M)) {
        float bm[12];
        bool ok = true;
        for (int k = 0; k < 12; ++k) { bm[k] = u32_as_f32(ld32(M + 0xD4 + 4 * k)); ok = ok && std::isfinite(bm[k]); }
        if (ok)
            std::snprintf(beam, sizeof beam, "[%.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f | %.3f %.3f %.3f %.3f]", double(bm[0]), double(bm[1]), double(bm[2]),
                          double(bm[3]), double(bm[4]), double(bm[5]), double(bm[6]), double(bm[7]), double(bm[8]), double(bm[9]), double(bm[10]), double(bm[11]));
    }
    double after[3] = {0, 0, 0};
    double resid = -1.0;
    if (wrote) {
        double q2[4];
        for (int k = 0; k < 4; ++k) q2[k] = double(u32_as_f32(ld32(quat + 4 * k)));
        if (lamp_dir(q2, after)) resid = lamp_angle(after, hd);
    }
    LOG("[ct lamp] game dir (%.3f, %.3f, %.3f), head dir %s(%.3f, %.3f, %.3f), angle %.1f deg, residual after %.2f deg; overridden in the last second: drawn %d, query %d; "
        "A+298/299/29A = %u/%u/%u; beam matrix at M+0xD4 (3x4 as stored) %s",
        gd[0], gd[1], gd[2], headOk ? "" : "NOT VALID ", hd[0], hd[1], hd[2], ang, resid, g_lamp.cntDrawn, g_lamp.cntQuery,
        pb_guest(A) ? unsigned(ld8(A + 0x298)) : 0u, pb_guest(A) ? unsigned(ld8(A + 0x299)) : 0u, pb_guest(A) ? unsigned(ld8(A + 0x29A)) : 0u, beam);
    g_lamp.cntDrawn = g_lamp.cntQuery = 0;
}

// s14e: the Boo's facing test. 0233B11C (r3 output: the player's front vector, 3 floats; r4 the actor) is called from about 205 places; Teresa's 020B4E14 compares it with the
// direction to the Boo (>= 0.5) at LR 0x020B5198, 0x020B5B44 and 0x020B57E8. In first person, mode 2, for those three callers and the current player actor, the head's forward
// vector, flattened to the horizontal plane and normalised, replaces it (not when the head looks nearly straight up or down: the game's value stays).
extern "C" __attribute__((weak)) void f_0233B11C_orig(Cpu* c);
extern "C" void hook_0233B11C(Cpu* c) {
    const uint32_t out = c->r[3], actor = c->r[4], lr = c->lr;
    if (f_0233B11C_orig) f_0233B11C_orig(c);
    const int k = lr == 0x020B5198u ? 0 : lr == 0x020B5B44u ? 1 : lr == 0x020B57E8u ? 2 : -1;
    if (k < 0) return;
    ++g_front.calls[k];
    if (lamp_mode() != 2 || !(ct_vr_fp_on && ct_vr_fp_on())) return;
    if (!actor || actor != g_toad_pick_actor) return;
    ++g_front.mine[k];
    if (!out || (out & 3)) return;
    double h[3];
    if (!(ct_vr_fp_head_forward && ct_vr_fp_head_forward(h))) return;
    const double hn = std::sqrt(h[0] * h[0] + h[1] * h[1] + h[2] * h[2]), hfl = std::sqrt(h[0] * h[0] + h[2] * h[2]);
    if (!(hn > 1e-6) || !std::isfinite(hn) || hfl / hn < 0.1) return;
    for (int j = 0; j < 3; ++j) g_front.body[j] = double(u32_as_f32(ld32(out + 4 * j)));
    g_front.head[0] = h[0] / hfl; g_front.head[1] = 0.0; g_front.head[2] = h[2] / hfl;
    g_front.have = true;
    for (int j = 0; j < 3; ++j) st32(out + 4 * j, f32_as_u32(float(g_front.head[j])));
    ++g_front.over[k];
}
// s14n: ambient occlusion (AO) in both eyes. The game computes AO (02442540, view index r4) and uses it in the deferred lighting (02442C28, view index in r28) for view 0 only.
// CT_VR_AO_EYES=1: in plan B's second run (view 1, the right eye) the AO pass runs as view 0, and the lighting binds the AO texture and selects the USING_SSAO variation as it does for view 0.
// Default 0 = off: the three hooks pass straight to the original.
namespace {
bool ao_eyes() {
    static const bool on = [] {
        const char* e = std::getenv("CT_VR_AO_EYES");
        const bool b = e && e[0] == '1';
        LOG("[ct ao] CT_VR_AO_EYES=%d (1 = ambient occlusion also in view 1 of plan B's second run)", b ? 1 : 0);
        return b;
    }();
    return on;
}
bool ao_active() { return g_pb_planb && g_pb_second; }
bool ao_obj_on(uint32_t o) { return o >= 0x1000u && ld8(o + 0x1B8) != 0; }   // the game's own test (02442FDC / 02443440): byte +0x1B8 of the AO parameter object
struct AoStats {
    unsigned pass[2] = {0, 0}, varForced = 0, bindForced = 0, restored = 0;
    int lines = 0;
    bool started = false;
    PbClock::time_point last{};
    bool held = false;   // the lighting's r28 is shown as 0 until the call at 0x02443484
};
AoStats g_ao;
}  // namespace
extern "C" __attribute__((weak)) void f_02442540_orig(Cpu* c);
extern "C" void hook_02442540(Cpu* c) {
    if (!ao_eyes()) { if (f_02442540_orig) f_02442540_orig(c); return; }
    const uint32_t view = c->r[4];
    uint32_t o = c->r[3] >= 0x1000u ? ld32(c->r[3]) : 0;
    o = o >= 0x1000u ? ld32(o + 0x68) : 0;
    if (o) o = ld32(o + 0xA8);
    const bool on = ao_obj_on(o);
    const bool act = ao_active();
    if (on && view < 2) ++g_ao.pass[view];
    if (g_ao.lines < 200) {
        const auto now = PbClock::now();
        if (g_ao.lines < 5 || !g_ao.started || now - g_ao.last >= std::chrono::seconds(10)) {
            g_ao.started = true;
            g_ao.last = now;
            ++g_ao.lines;
            LOG("[ct ao] AO %s for this object, plan B second run %s; since the last line: AO passes view 0: %u, view 1: %u (run as view 0), USING_SSAO variation set for view 1: %u, "
                "AO texture bound for view 1: %u (restored %u)",
                on ? "ON" : "off", act ? "yes" : "no", g_ao.pass[0], g_ao.pass[1], g_ao.varForced, g_ao.bindForced, g_ao.restored);
            g_ao.pass[0] = g_ao.pass[1] = g_ao.varForced = g_ao.bindForced = g_ao.restored = 0;
        }
    }
    if (view == 1 && act) c->r[4] = 0;
    if (f_02442540_orig) f_02442540_orig(c);
}
extern "C" __attribute__((weak)) void f_022E8418_orig(Cpu* c);
extern "C" void hook_022E8418(Cpu* c) {
    if (ao_eyes() && c->lr == 0x02443020u && c->r[28] == 1 && ao_active() && ao_obj_on(c->r[19]) && c->r[6] >= 0x1000u && c->r[21] >= 0x1000u) {
        st32(c->r[6] + 0x1C, c->r[21]);   // the game's store at 02442FF0 (word [r1+0xDC] = r21), which it skips for view != 0
        ++g_ao.varForced;
    }
    if (f_022E8418_orig) f_022E8418_orig(c);
}
extern "C" __attribute__((weak)) void f_022E5EF0_orig(Cpu* c);
extern "C" void hook_022E5EF0(Cpu* c) {
    if (!ao_eyes()) { if (f_022E5EF0_orig) f_022E5EF0_orig(c); return; }
    const uint32_t lr = c->lr;
    if (f_022E5EF0_orig) f_022E5EF0_orig(c);
    if (lr == 0x02443440u) {
        g_ao.held = false;
        if (c->r[28] == 1 && ao_active() && ao_obj_on(c->r[19])) {   // the test at 02443440..0244344C: AO on, then r28 != 0 skips the bind
            c->r[28] = 0;
            g_ao.held = true;
            ++g_ao.bindForced;
        }
    } else if (lr == 0x02443484u && g_ao.held) {
        c->r[28] = 1;
        g_ao.held = false;
        ++g_ao.restored;
    }
}
// s14o: "Background blur" (CT_VR_DOF; 1 = the game's blur, 0 = removed; default 0 in VR, 1 flat; the VR tab sets it through ct_frame_set_dof).
// The depth-of-field pass (caller 0254E4C8: H1 0254BB50 then H2 0254BF60, one pair per view) makes a down-sized blurred copy with mips; the composite blends it in.
// The game has its own full-size copy mode: 02548954(P) true (P = the view's DofParam object, [[r3+0x328] + 4 * (view & [r3+0x10])]). 02548954 is true when 02548920 is
// (bytes P+0x8C, P+0x1C and word P+0x2D0 all set) and (byte P+0xCC set or int([P+0x11C]) == 0). With blur off, H1/H2 make it true for the duration of the original and
// H3 gives the copy 1 mip, so the composite samples a sharp picture. P+0xCC / 0x1C / 0x8C are read as bytes, P+0x2D0 only tested (02548920), never dereferenced.
namespace {
std::atomic<bool> g_dofOn{true};
bool dof_seed() {
    static const bool v = [] {
        const char* vr = std::getenv("CT_VR");
        const bool inVr = vr && vr[0] == '1';
        const char* e = std::getenv("CT_VR_DOF");
        const bool expl = e && *e;
        const bool on = expl ? e[0] == '1' : !inVr;
        g_dofOn.store(on);
        LOG("[ct dof] background blur at start: %s (%s)", on ? "ON, as the game ships" : "OFF, the distance stays sharp",
            expl ? "CT_VR_DOF" : inVr ? "VR default, CT_VR_DOF=1 or the VR tab turns it on" : "flat default, CT_VR_DOF=0 turns it off");
        return on;
    }();
    return v;
}
bool dof_ok(uint32_t a) { return a >= 0x10000000u && a < 0xE0000000u && !(a & 3); }
struct DofState {
    bool latch = true;    // blur on? decided at the first run of a frame (the second run of plan B uses it, so both eyes agree)
    bool run = false;     // H1's original is running with the mode forced (arms H3)
    bool pass = false;    // H1 forced this pass (H2 follows with the same P)
    bool logAlloc = false;
    uint32_t P = 0;
    uint32_t seen[40] = {};
    int nseen = 0;
};
DofState g_dof;
struct DofSave { uint8_t b1c, b8c, bcc; uint32_t w; };
void dof_force(uint32_t P, DofSave& s) {
    s.b1c = ld8(P + 0x1C); s.b8c = ld8(P + 0x8C); s.bcc = ld8(P + 0xCC); s.w = ld32(P + 0x2D0);
    st8(P + 0x1C, 1); st8(P + 0x8C, 1); st8(P + 0xCC, 1);
    if (!s.w) st32(P + 0x2D0, 1);
}
void dof_restore(uint32_t P, const DofSave& s) {
    st8(P + 0x1C, s.b1c); st8(P + 0x8C, s.b8c); st8(P + 0xCC, s.bcc); st32(P + 0x2D0, s.w);
}
bool dof_first(uint32_t P) {   // true the first time P is seen (up to 40 objects)
    for (int i = 0; i < g_dof.nseen; ++i) if (g_dof.seen[i] == P) return false;
    if (g_dof.nseen >= 40) return false;
    g_dof.seen[g_dof.nseen++] = P;
    return true;
}
}  // namespace
void ct_frame_set_dof(bool on) {   // VR menu / settings.ini; any thread
    (void)dof_seed();
    if (g_dofOn.exchange(on) != on) LOG("[ct dof] background blur %s (VR tab)", on ? "ON, as the game ships" : "OFF, the distance stays sharp");
}
extern "C" __attribute__((weak)) void f_0254BB50_orig(Cpu* c);
extern "C" void hook_0254BB50(Cpu* c) {
    (void)dof_seed();
    g_dof.pass = false;
    if (!(g_pb_planb && g_pb_second)) g_dof.latch = g_dofOn.load(std::memory_order_relaxed);   // the second run of plan B keeps the first run's decision
    if (g_dof.latch) { if (f_0254BB50_orig) f_0254BB50_orig(c); return; }
    const uint32_t d = c->r[3], view = c->r[4];
    uint32_t P = 0;
    if (dof_ok(d)) {
        const uint32_t n = ld32(d + 0x324), tab = ld32(d + 0x328);
        uint32_t i = view & ld32(d + 0x10);
        if (i >= n) i = 0;
        if (dof_ok(tab)) P = ld32(tab + 4 * i);
    }
    if (!dof_ok(P)) { if (f_0254BB50_orig) f_0254BB50_orig(c); return; }
    const bool lev = ldf32(P + 0x11C) > 0.0f;                       // level: 0 = no blur
    const bool farOn = ld8(P + 0x1C) && lev, nearOn = ld8(P + 0x0C) && lev, edgeOn = ld8(P + 0x4C) != 0;   // s14p: far_enable, near_enable, vignetting blur
    const bool first = dof_first(P | (farOn ? 1u : 0u) | (nearOn || edgeOn ? 2u : 0u));   // P is 4-aligned: its low bits carry the mode
    if (first)
        LOG("[ct dof] DofParam %08X (view %u): far blur %s, near blur %s, edge blur %s, level %.2f, haze %s, colour control %s -> %s", P, view, farOn ? "on" : "off", nearOn ? "on" : "off",
            edgeOn ? "on" : "off", double(ldf32(P + 0x11C)), ld8(P + 0x8C) ? "on" : "off", ld8(P + 0x6C) ? "on" : "off", farOn || nearOn || edgeOn ? "sharp full-size copy (blur removed)" : "nothing to blur: the game's path, untouched");
    if (!farOn && !nearOn && !edgeOn) { if (f_0254BB50_orig) f_0254BB50_orig(c); return; }
    DofSave s;
    dof_force(P, s);
    g_dof.P = P; g_dof.pass = true; g_dof.run = true; g_dof.logAlloc = first;
    if (f_0254BB50_orig) f_0254BB50_orig(c);
    g_dof.run = false;
    dof_restore(P, s);
}
extern "C" __attribute__((weak)) void f_0254BF60_orig(Cpu* c);
extern "C" void hook_0254BF60(Cpu* c) {
    if (g_dof.pass) {
        g_dof.pass = false;
        const uint32_t ctx = c->r[4];
        const uint32_t P = ctx >= 0x10000u ? ld32(ctx + 0x0C) : 0;
        if (P == g_dof.P && dof_ok(P)) {
            DofSave s;
            dof_force(P, s);
            if (f_0254BF60_orig) f_0254BF60_orig(c);   // r3 (the return value) is the original's
            dof_restore(P, s);
            return;
        }
    }
    if (f_0254BF60_orig) f_0254BF60_orig(c);
}
extern "C" __attribute__((weak)) void f_022F70A0_orig(Cpu* c);
extern "C" void hook_022F70A0(Cpu* c) {   // the shared texture allocator: the check below is all other callers pay
    if (c->lr == 0x0254B8CCu && g_dof.run) {   // the "dof_blur_mipmap" texture of 0254B644: r5 format, r6 width, r7 height, r8 mips
        const uint32_t fmt = c->r[5], w = c->r[6], h = c->r[7], mips = c->r[8];
        c->r[8] = 1;
        if (g_dof.logAlloc) {
            LOG("[ct dof] DofParam %08X: allocating the blur texture %ux%u format 0x%X, %u mip (the game asked for %u), about %u MB. If the game stops right after this line "
                "the pool had no room for the full-size copy: start with CT_VR_DOF=1", g_dof.P, w, h, fmt, 1u, mips, unsigned((uint64_t(w) * h * 4) >> 20));
            if (f_022F70A0_orig) f_022F70A0_orig(c);
            const uint32_t t = c->r[3];
            LOG("[ct dof] DofParam %08X: blur texture %08X, memory %08X (%s)", g_dof.P, t, dof_ok(t) ? ld32(t + 0x88) : 0u, dof_ok(t) && ld32(t + 0x88) ? "allocated" : "NOT allocated");
            g_dof.logAlloc = false;
            return;
        }
    }
    if (f_022F70A0_orig) f_022F70A0_orig(c);
}
// s14e: the plan B pause detection (g_pb_paused) for ct_xr_host.cpp: D-pad down reaches the game while the game is paused.
bool ct_vr_game_paused() { return g_pb_paused; }
// s14e: every game frame (hook_02420F10). Puts the FlashRange offset back when it is no longer ours to keep, and writes the once-a-second proof line.
void ct_lamp_tick() {
    const int mode = lamp_mode();
    if (mode != 2) return;
    FlashState& f = g_flash;
    const bool fp = ct_vr_fp_on && ct_vr_fp_on();
    double h[3] = {0, 0, 1};
    const bool headOk = fp && ct_vr_fp_head_forward && ct_vr_fp_head_forward(h);
    if (f.written) {
        const char* why = nullptr;
        if (!fp) why = "first person ended";
        else if (!headOk) why = "head direction not valid";
        else if (g_toad_pick_actor != f.actor) why = "the player actor changed";
        else if (g_ct_lens_frame - f.lastFrame >= 3) why = "the lamp light was not drawn for 3 game frames";
        if (why) flash_restore(why);
    }
    if (!fp || g_lamp.lines >= 300) return;
    static PbClock::time_point last{};
    static bool started = false;
    const auto now = PbClock::now();
    if (started && now - last < std::chrono::seconds(1)) return;
    started = true;
    last = now;
    ++g_lamp.lines;
    const uint32_t A = g_toad_pick_actor;
    double R[3][3];
    const bool haveR = pb_guest(A) && flash_matrix(A, R);
    const double bodyYaw = haveR ? std::atan2(R[0][2], R[2][2]) * 180.0 / 3.14159265358979323846 : 0.0;
    const double headYaw = std::atan2(h[0], h[2]) * 180.0 / 3.14159265358979323846;
    uint32_t K = 0;
    int at = 0;
    const uint32_t S = flash_find(A, &K, &at);
    double rel[3] = {0, 0, 0}, loc[3] = {0, 0, 0};
    if (S) {
        const uint32_t pos = ld32(S + 0x30);
        const bool pok = pb_guest(pos) && pb_guest(pos + 0x10);
        for (int k = 0; k < 3; ++k) {
            loc[k] = double(u32_as_f32(ld32(S + 0x38 + 4 * k)));
            rel[k] = pok ? double(u32_as_f32(ld32(S + 8 + 4 * k))) - double(u32_as_f32(ld32(pos + 4 * k))) : 0.0;
        }
    }
    const double dotBH = g_front.have ? g_front.body[0] * g_front.head[0] + g_front.body[1] * g_front.head[1] + g_front.body[2] * g_front.head[2] : 0.0;
    LOG("[ct lamp] s14e: body yaw %.1f deg (matrix %s), head yaw %.1f deg%s; FlashRange sensor %s (0x%08X), local offset (%.1f, %.1f, %.1f), sensor position minus player position (%.1f, %.1f, %.1f), "
        "wanted world offset (%.1f, %.1f, %.1f), offset %s; last second: sensor writes %u, skipped: head %u, near-vertical %u, not found %u, matrix odd %u, matrix mismatch %u; "
        "front-vector queries (0233B11C) LR 020B5198: %u (player actor %u, replaced %u), LR 020B5B44: %u (%u, %u), LR 020B57E8: %u (%u, %u); last replaced: game front (%.3f, %.3f, %.3f), head front (%.3f, %.3f, %.3f), "
        "dot %.3f (the direction to the Boo is made after the call: not readable here)",
        bodyYaw, haveR ? "ok" : "unreadable", headYaw, headOk ? "" : " (NOT valid)", S ? "found" : "NOT found", S, loc[0], loc[1], loc[2], rel[0], rel[1], rel[2], f.want[0], f.want[1], f.want[2],
        f.written ? "ours" : "the game's", f.writes, f.headBad, f.flatBad, f.notFound, f.matrixOdd, f.mismatch,
        g_front.calls[0], g_front.mine[0], g_front.over[0], g_front.calls[1], g_front.mine[1], g_front.over[1], g_front.calls[2], g_front.mine[2], g_front.over[2],
        g_front.body[0], g_front.body[1], g_front.body[2], g_front.head[0], g_front.head[1], g_front.head[2], dotBH);
    f.writes = f.headBad = f.flatBad = f.notFound = f.matrixOdd = f.mismatch = 0;
    for (int k = 0; k < 3; ++k) g_front.calls[k] = g_front.mine[k] = g_front.over[k] = 0;
}

// s14d: the blow button for the microphone lifts (CT_VR_MIC_BUTTON, CT_VR_MIC_POWER; runtime/ct_xr_host.cpp holds the button, D-pad down in a course).
// 02451C54 (r3 the microphone object; returns the breath power in f1; LiftMike, through 021A8500: a lift starts above 80, speed grows with the power, max 35) and
// 02451C2C (r3 -> the breath flag in r3; LiftMikeSlide, LiftMikeBlockRail). The byte at object+0x10 is set when the game has the microphone enabled in play;
// when it is 0 nothing is changed (logged). Words at +0x10 and +0x14 are logged.
extern "C" __attribute__((weak)) void f_02451C2C_orig(Cpu* c);
extern "C" __attribute__((weak)) void f_02451C54_orig(Cpu* c);
__attribute__((weak)) bool ct_vr_mic_blow(unsigned* id);   // ct_xr_host.cpp
__attribute__((weak)) int ct_vr_mic_power();               // ct_xr_host.cpp
namespace {
struct MicLog {
    int lines = 0;
    unsigned hold = ~0u;             // the hold the counters belong to
    bool seen[2] = {false, false};   // each getter logged in this hold
    unsigned answered[2] = {0, 0}, unchanged[2] = {0, 0};
    PbClock::time_point last{};
} g_mic;
// k: 0 = flag (02451C2C), 1 = power (02451C54). obj: r3 at entry. own: the game's own value. ret: what would be returned. True: replace the value.
bool mic_handle(int k, uint32_t obj, unsigned id, double own, double ret) {
    const auto now = PbClock::now();
    if (g_mic.hold != id) {   // a new press
        g_mic.hold = id;
        g_mic.seen[0] = g_mic.seen[1] = false;
        g_mic.answered[0] = g_mic.answered[1] = g_mic.unchanged[0] = g_mic.unchanged[1] = 0;
        g_mic.last = now;
    }
    const bool ok = pb_guest(obj) && pb_guest(obj + 0x18);
    const unsigned b10 = ok ? unsigned(ld8(obj + 0x10)) : 0u, w10 = ok ? ld32(obj + 0x10) : 0u, w14 = ok ? ld32(obj + 0x14) : 0u;
    const bool en = ok && b10 != 0 && w14 != 0;   // s14e: the originals also need the pointer [r3+0x14]
    if (en) ++g_mic.answered[k]; else ++g_mic.unchanged[k];
    if (!g_mic.seen[k] && g_mic.lines < 150) {
        g_mic.seen[k] = true;
        ++g_mic.lines;
        LOG("[ct mic] hold %u, first %s call: r3 0x%08X, byte +0x10 = %u, word +0x10 = 0x%08X, word +0x14 = 0x%08X, game's own value %.3f, %s %.3f", id,
            k ? "power (02451C54)" : "flag (02451C2C)", obj, b10, w10, w14, own, en ? "returned" : "enable byte 0, [r3+0x14] 0 or r3 unreadable: UNCHANGED, would have returned", ret);
    }
    if (now - g_mic.last >= std::chrono::seconds(1) && g_mic.lines < 150) {
        ++g_mic.lines;
        LOG("[ct mic] hold %u, last second: flag getter answered %u (left unchanged %u), power getter answered %u (left unchanged %u)", id, g_mic.answered[0],
            g_mic.unchanged[0], g_mic.answered[1], g_mic.unchanged[1]);
        g_mic.answered[0] = g_mic.answered[1] = g_mic.unchanged[0] = g_mic.unchanged[1] = 0;
        g_mic.last = now;
    }
    return en;
}
}  // namespace
extern "C" void hook_02451C2C(Cpu* c) {
    const uint32_t obj = c->r[3];
    if (f_02451C2C_orig) f_02451C2C_orig(c);
    unsigned id = 0;
    if (!ct_vr_mic_blow || !ct_vr_mic_blow(&id)) return;
    const double own = double(c->r[3] & 0xFFu);
    if (mic_handle(0, obj, id, own, 1.0)) c->r[3] = 1;
}
extern "C" void hook_02451C54(Cpu* c) {
    const uint32_t obj = c->r[3];
    if (f_02451C54_orig) f_02451C54_orig(c);
    unsigned id = 0;
    if (!ct_vr_mic_blow || !ct_vr_mic_blow(&id)) return;
    const double own = c->f[1].ps0, power = ct_vr_mic_power ? double(ct_vr_mic_power()) : 0.0;
    if (mic_handle(1, obj, id, own, double(float(power)))) { c->f[1].ps0 = double(float(power)); c->f[1].ps1 = c->f[1].ps0; }
}

// s12r: screen wipes (course start circle, clear, miss, fades). Pane::CalculateMtx (EUR v16 024CC1EC, r3 pane) runs for every
// drawn pane every frame: after the original, a pane named WinCircle00/01, WinCircle, WinCircleDemo, WinMiss (window panes) or
// PicWipeFade (the full-screen fade picture) has its 4 corners in layout space recorded (global matrix 3x4 row-major at +0x48 applied
// to (+-w/2, +-h/2) with the size at +0x3C/+0x40; pane origin taken as the centre), the global alpha (+0x46) and the colour (a window:
// the first frame's material, +0xD0 -> entry +4 -> material +4 RGB; the fade picture: CT_VR_WIPE_PIC_COLOR=RRGGBB, default 000000).
// Of the wipe panes drawn in one game frame the one with the largest area is kept; the render side (ct_xr_host.cpp) fills each eye
// outside its quad. CT_VR_WIPE_FILL=0 off (also off without CT_VR=1). The hook's cost: a range check, one 4-byte read and a compare
// per pane; only the 3 first-letter patterns read on.
__attribute__((weak)) int ct_vr_flat_picture();   // s14a: ct_xr_host.cpp; 1 flat, 0 tracked, -1 not known yet
extern "C" __attribute__((weak)) void f_024CC1EC_orig(Cpu* c);
namespace {
struct WipeRec {
    bool valid = false;
    char name[24] = {};
    float cr[8] = {};
    int alpha = 0, col[3] = {0, 0, 0};
    unsigned long long frame = 0;
    float area = 0;
};
std::mutex g_wipe_mu;
WipeRec g_wipe_cur, g_wipe_pub;  // cur: the game frame being drawn; pub: the last complete game frame's
// s14a: VR only; CT_VR_WIPE_FADE_SCALE (default 20, 1 = off): PicWipeFade's own scale, written before CalculateMtx (absolute value each call)
bool wl_vr() {
    static const bool v = [] { const char* e = std::getenv("CT_VR"); return e && e[0] == '1'; }();
    return v;
}
float wl_fade_scale() {
    static const float s = [] {
        const char* e = std::getenv("CT_VR_WIPE_FADE_SCALE");
        const float v = e && *e ? float(std::atof(e)) : 20.0f;
        return std::isfinite(v) && v > 0.0f ? v : 20.0f;
    }();
    return s;
}
// s14a: the log of the wipe panes (log only; nothing here feeds the fill). Game thread only (hook_024CC1EC, hook_02420F10), under a mutex anyway.
struct WlPane {
    const char* name;
    bool active = false, seen = false;
    unsigned long long last = 0, start = 0, lastLog = 0;
    int alpha = 0, logs = 0, frames = 0;
    float m3 = 0, lastLogM3 = 0;
};
constexpr int kWlDetail = 4;   // the first four are logged in detail; the window panes only say whether they are live
std::mutex g_wl_mu;
WlPane g_wl[9] = {{"PicCurtainBase"}, {"PicFilterT"}, {"PicFilterB"}, {"PicWipeFade"}, {"WinCircle00"}, {"WinCircle01"}, {"WinCircle"}, {"WinCircleDemo"}, {"WinMiss"}};
int g_wl_flat = -1;   // the picture kind at the last log line while a detail pane was live
bool wl_log_on() {
    static const bool v = wl_vr() && !([] { const char* e = std::getenv("CT_VR_WIPE_LOG"); return e && e[0] == '0'; }());
    return v;
}
int wl_flat_now() { return ct_vr_flat_picture ? ct_vr_flat_picture() : -1; }
const char* wl_flat_str(int f) { return f == 1 ? "flat" : f == 0 ? "tracked" : "unknown"; }
bool wl_live(const WlPane& e, unsigned long long f) { return e.seen && f - e.last < 10; }
void wl_others(char* buf, size_t n, int self, unsigned long long f) {
    buf[0] = 0;
    size_t len = 0;
    for (int j = 0; j < 9; ++j) {
        if (j == self || !wl_live(g_wl[j], f)) continue;
        const int w = std::snprintf(buf + len, n - len, "%s%s", len ? "," : "", g_wl[j].name);
        if (w < 0 || size_t(w) >= n - len) break;
        len += size_t(w);
    }
    if (!len) std::snprintf(buf, n, "none");
}
void wl_pane(uint32_t pane) {
    char name[24];
    for (int i = 0; i < 23; ++i) name[i] = char(ld8(pane + 0x80 + i));
    name[23] = 0;
    int idx = -1;
    for (int j = 0; j < 9; ++j) if (std::strcmp(g_wl[j].name, name) == 0) { idx = j; break; }
    if (idx < 0) return;
    const unsigned long long f = g_ct_lens_frame;
    std::lock_guard<std::mutex> lock(g_wl_mu);
    WlPane& e = g_wl[idx];
    if (idx >= kWlDetail) { e.seen = true; e.last = f; return; }
    const int alpha = ld8(pane + 0x46);
    const float m3 = u32_as_f32(ld32(pane + 0x48 + 4 * 3)), m7 = u32_as_f32(ld32(pane + 0x48 + 4 * 7));
    const bool start = !e.active;
    if (start || (idx == 0 && f - e.lastLog >= 10 && std::fabs(m3 - e.lastLogM3) > 0.001f && e.logs < 10)) {
        const int flat = wl_flat_now();
        char others[160];
        wl_others(others, sizeof others, idx, f);
        if (start) {
            const uint32_t mat = ld32(pane + 0xA4);
            char mb[40] = "n/a";
            if (pb_guest(mat))
                std::snprintf(mb, sizeof mb, "%02X%02X%02X%02X/%02X%02X%02X%02X", ld8(mat), ld8(mat + 1), ld8(mat + 2), ld8(mat + 3),
                              ld8(mat + 4), ld8(mat + 5), ld8(mat + 6), ld8(mat + 7));
            LOG("[ct wipelog] START %s frame %llu picture %s alpha %d origin 0x%02X m[3] %.2f m[7] %.2f size %.1f x %.1f material +0/+4 %s; other wipe panes live: %s",
                name, f, wl_flat_str(flat), alpha, ld8(pane + 0x47), double(m3), double(m7), double(u32_as_f32(ld32(pane + 0x3C))),
                double(u32_as_f32(ld32(pane + 0x40))), mb, others);
            e.active = true; e.start = f; e.logs = 0; e.frames = 0;
            if (g_wl_flat == -1) g_wl_flat = flat;
        } else {
            LOG("[ct wipelog] MOVE %s frame %llu picture %s alpha %d m[3] %.2f (was %.2f) m[7] %.2f", name, f, wl_flat_str(flat), alpha, double(m3),
                double(e.lastLogM3), double(m7));
            ++e.logs;
        }
        e.lastLog = f; e.lastLogM3 = m3;
    }
    if (!e.seen || e.last != f) ++e.frames;
    e.seen = true; e.last = f; e.alpha = alpha; e.m3 = m3;
}
// every game frame (hook_02420F10, after the frame counter moved): the END lines and the flat / tracked change line
void wl_tick() {
    if (!wl_log_on()) return;
    const unsigned long long f = g_ct_lens_frame;
    std::lock_guard<std::mutex> lock(g_wl_mu);
    bool any = false;
    for (int j = 0; j < kWlDetail; ++j) {
        WlPane& e = g_wl[j];
        if (!e.active) continue;
        if (f - e.last >= 10) {
            e.active = false;
            LOG("[ct wipelog] END %s: last frame %llu, last alpha %d, last m[3] %.2f, %d game frames seen, picture now %s", e.name, e.last, e.alpha,
                double(e.m3), e.frames, wl_flat_str(wl_flat_now()));
        } else {
            any = true;
        }
    }
    if (!any) { g_wl_flat = -1; return; }
    const int flat = wl_flat_now();
    if (flat < 0 || flat == g_wl_flat) return;
    char others[160];
    wl_others(others, sizeof others, -1, f);
    if (g_wl_flat != -1) LOG("[ct wipelog] picture changed: %s -> %s at frame %llu (wipe panes live: %s)", wl_flat_str(g_wl_flat), wl_flat_str(flat), f, others);
    g_wl_flat = flat;
}
}  // namespace
void ct_wipelog_tick() { wl_tick(); }
extern "C" void hook_024CC1EC(Cpu* c) {
    const uint32_t pane = c->r[3];
    // s14a: cheap test first (first 4 characters of the name: "PicW", "PicC", "PicF", "WinC", "WinM"); only VR
    uint32_t w0pre = 0;
    if (wl_vr() && pb_guest(pane)) {
        w0pre = ld32(pane + 0x80);
        if (w0pre == 0x50696357u) {   // "PicW": PicWipeFade exactly -> scale it before the game computes its matrix
            static const char want[12] = {'P', 'i', 'c', 'W', 'i', 'p', 'e', 'F', 'a', 'd', 'e', 0};
            bool is = true;
            for (int i = 4; i < 12 && is; ++i) is = ld8(pane + 0x80 + i) == uint8_t(want[i]);
            const float s = wl_fade_scale();
            if (is && s != 1.0f) {
                st32(pane + 0x34, f32_as_u32(s));
                st32(pane + 0x38, f32_as_u32(s));
                st8(pane + 0x44, uint8_t(ld8(pane + 0x44) | 0x10));   // dirty: CalculateMtx recomputes (024CC4C8: bit 0x10 cleared, scale read from +0x34/+0x38)
            }
        }
    }
    if (f_024CC1EC_orig) f_024CC1EC_orig(c);
    if ((w0pre == 0x50696357u || w0pre == 0x50696343u || w0pre == 0x50696346u || w0pre == 0x57696E43u || w0pre == 0x57696E4Du) && wl_log_on()) wl_pane(pane);   // s14a: log only
    (void)pb_menu_seed();
    const bool on = g_wipeOn.load(std::memory_order_relaxed);  // s13e: live
    if (!on || !pb_guest(pane)) return;
    const uint32_t w0 = ld32(pane + 0x80);
    if (w0 != 0x57696E43u && w0 != 0x57696E4Du && w0 != 0x50696357u) return;  // "WinC", "WinM", "PicW"
    WipeRec r;
    for (int i = 0; i < 23; ++i) r.name[i] = char(ld8(pane + 0x80 + i));
    r.name[23] = 0;
    static const char* const names[] = {"WinCircle00", "WinCircle01", "WinCircle", "WinCircleDemo", "WinMiss", "PicWipeFade"};
    bool known = false;
    for (const char* n : names) known = known || std::strcmp(n, r.name) == 0;
    if (!known) return;
    if (!(ld8(pane + 0x44) & 1)) return;
    r.alpha = ld8(pane + 0x46);
    if (r.alpha <= 0) return;
    float m[12];
    for (int i = 0; i < 12; ++i) m[i] = u32_as_f32(ld32(pane + 0x48 + 4 * i));
    const float w = u32_as_f32(ld32(pane + 0x3C)), h = u32_as_f32(ld32(pane + 0x40));
    if (!(w > 0 && h > 0) || !std::isfinite(w + h)) return;
    for (float v : m) if (!std::isfinite(v)) return;
    static const float sx[4] = {-0.5f, 0.5f, 0.5f, -0.5f}, sy[4] = {-0.5f, -0.5f, 0.5f, 0.5f};
    for (int k = 0; k < 4; ++k) {
        const float x = sx[k] * w, y = sy[k] * h;
        r.cr[2 * k] = m[0] * x + m[1] * y + m[3];
        r.cr[2 * k + 1] = m[4] * x + m[5] * y + m[7];
    }
    float a2 = 0;
    for (int k = 0; k < 4; ++k) a2 += r.cr[2 * k] * r.cr[2 * ((k + 1) & 3) + 1] - r.cr[2 * ((k + 1) & 3)] * r.cr[2 * k + 1];
    r.area = std::fabs(a2);
    if (w0 == 0x50696357u) {  // the fade picture
        // s14a: live colour from the picture's material ([pane+0xA4] -> +4 RGB); CT_VR_WIPE_PIC_COLOR overrides; a bad pointer: black
        static const char* const envRgb = [] { const char* e = std::getenv("CT_VR_WIPE_PIC_COLOR"); return e && *e ? e : nullptr; }();
        if (envRgb) {
            const unsigned rgb = unsigned(std::strtoul(envRgb, nullptr, 16));
            r.col[0] = int(rgb >> 16 & 255); r.col[1] = int(rgb >> 8 & 255); r.col[2] = int(rgb & 255);
        } else {
            const uint32_t mat = ld32(pane + 0xA4);
            if (pb_guest(mat))
                for (int k = 0; k < 3; ++k) r.col[k] = ld8(mat + 4 + k);
        }
    } else {
        const uint32_t fr = ld32(pane + 0xD0);
        const uint32_t mat = pb_guest(fr) ? ld32(fr + 4) : 0;
        if (pb_guest(mat))
            for (int k = 0; k < 3; ++k) r.col[k] = ld8(mat + 4 + k);
    }
    r.frame = g_ct_lens_frame;
    r.valid = true;
    std::lock_guard<std::mutex> lock(g_wipe_mu);
    if (g_wipe_cur.valid && g_wipe_cur.frame != r.frame) {
        g_wipe_pub = g_wipe_cur;
        g_wipe_cur.valid = false;
    }
    if (!g_wipe_cur.valid || r.area > g_wipe_cur.area) g_wipe_cur = r;
}
// Render thread: the wipe of the last complete game frame, if it is at most 2 game frames old. name 24 chars, cr 4 layout-space corners
// (x, y), alpha 0..255, col RGB, frame the game frame.
bool ct_wipe_get(char* name, float* cr, int* alpha, int* col, unsigned long long* frame) {
    std::lock_guard<std::mutex> lock(g_wipe_mu);
    const WipeRec& p = g_wipe_pub;
    if (!p.valid || g_ct_lens_frame > p.frame + 2) return false;
    std::memcpy(name, p.name, 24);
    std::memcpy(cr, p.cr, sizeof p.cr);
    *alpha = p.alpha;
    for (int k = 0; k < 3; ++k) col[k] = p.col[k];
    *frame = p.frame;
    return true;
}

// s15e: the game's one-frame screen capture ([sequence+0xA0]): +4 TV armed, +6 TV captured (0243C3B8). The TV draw 02297CCC draws the scene,
// shows the capture if +6 (0243C4A0), then captures if armed. hook_02297CCC runs that once per eye, so the right eye found the left eye's
// +6 and showed the left eye's picture. CT_VR_CAPTURE_SKIP (default 1; 0 = as before), frames drawn once per eye only:
//   a short freeze (armed by the sequence state 02299D0C, return address 02299EAC): +6 is cleared before each eye, both show the live scene;
//   any other capture: the right eye does not show what the left eye captured in this very frame.
// Both put +6 back after the right eye's draw as the game expects it. +7 (GamePad) and the freeze's frame counter are not touched.
namespace {
std::atomic<bool> g_capSkip{[] { const char* e = std::getenv("CT_VR_CAPTURE_SKIP"); return !(e && e[0] == '0'); }()};
uint32_t g_capShort = 0;  // the capture object armed as a short freeze; 0: none
struct CapDraw {
    uint32_t obj = 0;      // this TV draw's capture object (0: leave it alone)
    bool act = false;      // the switch, as it was when this TV draw began
    bool shortFreeze = false;
    uint8_t before = 0;    // +6 before the left eye's draw
    uint8_t after = 0;     // +6 after the left eye's draw
    bool wrote = false;    // +6 changed by us
} g_cap;
void cap_begin(uint32_t sequence) {  // before the first (or only) draw of a plan B frame
    g_cap = CapDraw{};
    const uint32_t obj = pb_guest(sequence) ? ld32(sequence + 0xA0) : 0;
    if (!pb_guest(obj)) return;
    const uint8_t armed = ld8(obj + 4), taken = ld8(obj + 6);
    if (g_capShort && (g_capShort != obj || (!armed && !taken))) g_capShort = 0;  // the game has cleared it (02298344), or another sequence
    g_cap.obj = obj;
    g_cap.act = g_capSkip.load(std::memory_order_relaxed);
    g_cap.shortFreeze = g_capShort == obj;
    g_cap.before = taken;
}
void cap_left() {  // the frame is one with a draw for each eye: before the left eye's scene
    if (!g_cap.obj || !g_cap.act || !g_cap.shortFreeze) return;
    st8(g_cap.obj + 6, 0);
    g_cap.wrote = true;
}
void cap_right() {  // between the two eyes' draws
    if (!g_cap.obj || !g_cap.act) return;
    g_cap.after = ld8(g_cap.obj + 6);
    // no second capture follows: the left eye's draw has used up the arm (+4), so the texture keeps the left eye's picture
    if (g_cap.shortFreeze || (!g_cap.before && g_cap.after)) {
        st8(g_cap.obj + 6, 0);
        g_cap.wrote = true;
    }
}
void cap_end() {  // after the right eye's draw
    if (g_cap.obj && g_cap.act) {
        if (g_cap.wrote) st8(g_cap.obj + 6, g_cap.before || g_cap.after ? 1 : 0);
        // a line when what is done changes (0: nothing captured, nothing to say)
        static int told = 0, lines = 0;
        static unsigned long long last = 0;
        const int what = g_cap.shortFreeze ? (g_cap.before ? 2 : g_cap.after ? 1 : 0)
                         : g_cap.before    ? (g_cap.after ? 4 : 0)
                                           : (g_cap.after ? 3 : 0);
        if (what && (what != told || g_ct_lens_frame - last > 2) && lines < 400) {
            static const char* const text[5] = {
                "",
                "short freeze, capture taken: left eye live, right eye live (not shown)",
                "short freeze: left eye live, right eye live (the frozen picture is not shown)",
                "transition, capture taken: left eye live, right eye live (the left eye's new picture is not shown)",
                "transition: left eye and right eye show the captured picture, as before"};
            ++lines;
            LOG("[ct capture] frame %llu: %s", static_cast<unsigned long long>(g_ct_lens_frame), text[what]);
        }
        told = what;
        last = g_ct_lens_frame;
    }
    g_cap = CapDraw{};
}
}  // namespace
void ct_frame_set_capture_skip(bool on) { g_capSkip.store(on); }
bool ct_frame_capture_skip() { return g_capSkip.load(); }

// EUR v16 0x02298334 (r3 the stage sequence): arms the capture (0243C38C on [r3+0xA0], tag 0, clears +6 and +7). Seven call sites: the
// sequence state 02299D0C's freeze request (return address 02299EAC) and six where the scene is ending.
extern "C" __attribute__((weak)) void f_02298334_orig(Cpu* c);
extern "C" void hook_02298334(Cpu* c) {
    const uint32_t lr = c->lr, seq = c->r[3];
    const bool shortFreeze = lr == 0x02299EACu;
    g_capShort = shortFreeze && pb_guest(seq) ? ld32(seq + 0xA0) : 0;
    static uint32_t lastLr = 0;
    static unsigned long long lastFrame = 0;
    static int lines = 0;
    if ((lr != lastLr || g_ct_lens_frame - lastFrame > 1) && lines < 300) {
        ++lines;
        int left = -1;  // the freeze's frame counter, [[scene+0x80]] (read only); r31 is the state 02299D0C's object there
        if (shortFreeze && pb_guest(c->r[31])) {
            const uint32_t scene = ld32(c->r[31] + 0x18);
            const uint32_t freeze = pb_guest(scene) ? ld32(scene + 0x80) : 0;
            if (pb_guest(freeze)) left = int(ld32(freeze));
        }
        const char* caller = lr == 0x02299EACu   ? "02299D0C, freeze request"
                             : lr == 0x02299E70u ? "02299D0C, scene ending"
                             : lr == 0x0229884Cu ? "0229881C"
                             : lr == 0x02298E78u || lr == 0x02298EE8u ? "02298DC8"
                             : lr == 0x022994A0u ? "02299474"
                             : lr == 0x0229AD34u ? "0229ACE4"
                                                 : "unknown";
        LOG("[ct capture] armed: lr %08X, frame %llu, caller %s, %s (freeze frames %d), CT_VR_CAPTURE_SKIP %d", lr,
            static_cast<unsigned long long>(g_ct_lens_frame), caller, shortFreeze ? "short freeze" : "transition", left,
            g_capSkip.load() ? 1 : 0);
    }
    lastLr = lr;
    lastFrame = g_ct_lens_frame;
    f_02298334_orig(c);
}

extern "C" void hook_02290ABC(Cpu* c) {
    ct_toad_probe(c);  // session 8c
    // build 2b: inside the sequence's draw in the headset, this is one eye's picture
    if (g_pb_outer == 1 && pb_planb_begin(c)) {
        g_pb_outer = 2;
        cap_left();  // s15e
    }
    if (g_pb_outer == 2 || g_pb_outer == 3) {
        pb_planb_scene(c, g_pb_outer == 3 ? 1 : 0);
        return;
    }
    const uint32_t scene = c->r[3];
    const bool twice = g_pb_double;
    const bool census = twice && g_pb_census;
    std::unique_ptr<uint8_t[]> before, between, after;
    bool snapped = false;
    if (census) {
        g_pb_census = false;
        snapped = pb_snap(before);
        if (!snapped) LOG("[ct planb] memory comparison skipped: not enough memory for the copies (3 GiB)");
    }
    auto t0 = PbClock::now();
    unsigned long long d0 = pb_draws();
    ++g_pb_depth;
    f_02290ABC_orig(c);
    ++g_pb.mainCalls;
    const double firstMs = pb_ms(t0);
    const unsigned long long firstDraws = pb_draws() - d0;
    g_pb.mainMs += firstMs;
    g_pb.mainDraws += firstDraws;
    if (twice) {
        if (snapped) snapped = pb_snap(between);
        c->r[3] = scene;
        t0 = PbClock::now();
        d0 = pb_draws();
        g_pb_second = true;
        f_02290ABC_orig(c);
        g_pb_second = false;
        const double secondMs = pb_ms(t0);
        const unsigned long long secondDraws = pb_draws() - d0;
        ++g_pb.secondCalls;
        g_pb.secondMs += secondMs;
        g_pb.secondDraws += secondDraws;
        if (snapped && pb_snap(after)) {
            uint32_t lo = 0, hi = 0;
            if (!threads::current_stack_bounds(c, lo, hi) || hi <= lo) { hi = c->r[1] + 0x100; lo = c->r[1] - 0x100000; }
            static int run = 0;
            ++run;
            char path[128], heading[400];
            std::snprintf(path, sizeof path, "captures/planb-census-%s-%d.txt", pb_slot1() ? "slot1" : "same", run);
            std::snprintf(heading, sizeof heading,
                          "Captain Toad plan B, build 1: what a second drawMain in the same frame changed (%s). Scene %08X. "
                          "First call %.2f ms, %llu draws; second call %.2f ms, %llu draws.",
                          pb_slot1() ? "second run in view slot 1" : "second run the same as the first", scene, firstMs, firstDraws,
                          secondMs, secondDraws);
            pb_report(before.get(), between.get(), after.get(), lo, hi, path, heading);
            // control: what changes with no call at all (other threads), between the last copy and now
            std::snprintf(path, sizeof path, "captures/planb-census-%s-%d-control.txt", pb_slot1() ? "slot1" : "same", run);
            pb_report(nullptr, after.get(), nullptr, lo, hi, path,
                      "Control: what changed in memory with no draw call, between the last copy and the end of the comparison (other threads).");
        }
        if (++g_pb_double_frames == 1)
            LOG("[ct planb] first double frame: first call %.2f ms and %llu draws, second call %.2f ms and %llu draws", firstMs,
                firstDraws, secondMs, secondDraws);
    }
    --g_pb_depth;
}

// Session 6: the game's buffer size for view 0's scene (al::GraphicsStressDirector getBufferSizeX 0x023C9018 /
// getBufferSizeY 0x023C90B0; r3 the director, result in r3, in pixels). Read from build\gen: X = 8 * min([d+0x154],
// cap) with cap 160 while the settings' enable byte [[d+0x4B4]+0x30] is 0, else 141 or 125 by the levels at
// settings +0x14 / +0x1C; Y likewise with [d+0x164] and a level at +0x24. Session 5's logs: the byte was 0, yet
// the left eye drew into 1128x720 (141 units) at times, so the cap is not what narrows it; [d+0x154] is the
// candidate. Every distinct reason is logged (up to 32 lines); in plan B frames a size below 1280 / 720 is
// replaced by the full size (CT_VR_FULL_BUFFERS=0: left as the game asks, logged only).
extern "C" __attribute__((weak)) void f_023C9018_orig(Cpu* c);
extern "C" __attribute__((weak)) void f_023C90B0_orig(Cpu* c);
namespace {
bool pb_full_buffers() {
    static const bool on = [] { const char* e = std::getenv("CT_VR_FULL_BUFFERS"); return !(e && e[0] == '0'); }();
    return on;
}
void pb_buffer_size(Cpu* c, int axis) {
    const uint32_t director = c->r[3];
    // session 8p: the game's own dynamic resolution held at full size in plan B frames: its limits (units of
    // 8 pixels) set to 1280 x 720 before it reads them, so all its passes plan the same full-size buffers
    if (g_pb_planb && pb_full_buffers() && pb_guest(director)) {
        const uint32_t w = ld32(director + 0x154), h = ld32(director + 0x164);
        if (w < 160 || h < 90) {
            static int told = 0;
            if (told < 6) {
                ++told;
                LOG("[ct planb] the game's dynamic resolution held at full size (director %08X: width limit %u, height limit %u units -> 160, 90)",
                    director, w, h);
            }
            if (w < 160) st32(director + 0x154, 160);
            if (h < 90) st32(director + 0x164, 90);
        }
    }
    if (axis == 0) f_023C9018_orig(c); else f_023C90B0_orig(c);
    const uint32_t asked = c->r[3], full = axis == 0 ? 1280u : 720u;
    if (!g_pb_planb) return;
    ++g_pb2.sizeCalls[axis];
    if (asked >= full) return;
    ++g_pb2.narrowAsked[axis];
    uint32_t settings = 0, limit = 0;
    unsigned enable = 255;
    float lv[3] = {0, 0, 0};
    if (pb_guest(director)) {
        settings = ld32(director + 0x4B4);
        limit = ld32(director + (axis == 0 ? 0x154 : 0x164));
        if (pb_guest(settings)) {
            enable = ld8(settings + 0x30);
            lv[0] = u32_as_f32(ld32(settings + 0x14)); lv[1] = u32_as_f32(ld32(settings + 0x1C)); lv[2] = u32_as_f32(ld32(settings + 0x24));
        }
    }
    static uint32_t seen[32];
    static int nSeen = 0;
    const uint32_t sig = asked * 2654435761u ^ limit * 40503u ^ enable * 977u ^ uint32_t(axis) * 7u ^ uint32_t(c->lr);
    bool known = false;
    for (int i = 0; i < nSeen; ++i) known |= seen[i] == sig;
    if (!known && nSeen < 32) {
        seen[nSeen++] = sig;
        LOG("[ct planb] buffer %s: the game asks %u pixels (caller %08X, director %08X; limit [+0x%X] %u units; enable byte %u; "
            "levels %.4g %.4g %.4g; drawing the %s eye in slot %d)%s", axis == 0 ? "width" : "height", asked, c->lr, director,
            axis == 0 ? 0x154 : 0x164, limit, enable, lv[0], lv[1], lv[2], (g_pb_second ? 1 - g_pb_first : g_pb_first) ? "right" : "left",
            g_pb_second ? 1 : 0, pb_full_buffers() ? "; given the full size" : "; left as asked (CT_VR_FULL_BUFFERS=0)");
    }
    if (pb_full_buffers()) {
        c->r[3] = full;
        ++g_pb2.narrowForced[axis];
    }
}
}  // namespace
extern "C" void hook_023C9018(Cpu* c) { pb_buffer_size(c, 0); }
extern "C" void hook_023C90B0(Cpu* c) { pb_buffer_size(c, 1); }

// EUR v16 0x02297CCC (r3 the stage sequence): the TV picture: the current scene's drawMain, the screen
// capture, then the sequence's own 2D lists (0x02297C48) and screen cover (0x0241F718: wipes, the vignette
// a course opens with). Headset test of build 2 (2026-12-05): with only the scene's drawMain run for each
// eye, that vignette was in the right eye's picture alone. So the whole of this runs once for each eye.
__attribute__((weak)) void ct_stereo_set_paused(bool paused);  // ct_stereo.cpp (session 7i)
extern "C" void hook_02297CCC(Cpu* c) {
    const uint32_t sequence = c->r[3];
    g_pb_outer = pb_planb_on() ? 1 : 0;
    g_pb_viewThisFrame = false;
    g_cap = CapDraw{};  // s15e
    if (g_pb_outer == 1) cap_begin(sequence);
    f_02297CCC_orig(c);
    if (g_pb_outer == 2) {
        ct_gx2_planb(0x103, unsigned(pb_sync_level()));
        ct_gx2_planb(0x102, unsigned(g_pb_first));
        pb_put_view(g_pb_eyes.eye[1 - g_pb_first]);
        if (g_pb_first) ++g_pb2.swapped;
        g_pb_outer = 3;
        c->r[3] = sequence;
        cap_right();  // s15e
        f_02297CCC_orig(c);
        cap_end();
        pb_put_view(g_pb_eyes.head);
        g_pb_planb = false;
        ++g_pb2.frames;
    }
    // session 7i: a plan B frame with no 3D view is a pause; any frame with one, or no plan B frame, ends it
    const bool paused = g_pb_outer == 3 && !g_pb_viewThisFrame;
    if (paused != g_pb_paused) {
        g_pb_paused = paused;
        static int told = 0;
        if (told < 20) {
            ++told;
            LOG("[ct planb] %s", paused ? "a per-eye frame without a 3D view: the pause (menu in the room)" : "the pause is over");
        }
    }
    if (ct_stereo_set_paused) ct_stereo_set_paused(g_pb_paused);
    g_pb_outer = 0;
}

void ct_wipelog_tick();   // s14a: defined with hook_024CC1EC
extern "C" void hook_02420F10(Cpu* c) {
    ct_planb_frame();  // plan B, build 1: the Insert key and the 3-second line
    if (ct_xr_game_frame) ct_xr_game_frame();  // the eyes for this game frame's camera
    ++g_ct_lens_frame;
    ct_wipelog_tick();   // s14a: END lines of the wipe log (log only)
    ct_lamp_tick();      // s14e: FlashRange offset restore + proof line
    if ((g_ct_lens_wanted[0] > 0 || g_ct_lens_saved[0].object || g_ct_lens_saved[1].object) &&
        g_ct_lens_frame - g_ct_lens_driven > 30)
        ct_lens_restore("no camera driven by the headset for 30 frames", true);
    ct_write_lens("frame start");
    ct_background_pause();
    if (ct_xr_menu_pause && ct_xr_menu_pause()) audio::flush();  // s13a: sound queued during the menu is dropped
    ss::ct_service(c);
    ct_aspect_constants();
    f_02420F10_orig(c);
}

// v16 0x023734F8 (r3 renderer, r4 viewport {left, top, right, bottom}, r5 layer: 0 TV, 1 GamePad)
// stores the viewport's width / height as the layer camera's projection aspect (+0x130). For the TV's
// 1280x720 and the GamePad's 854x480 the picture shape replaces it: the runtime widens both screens'
// buffers (tools/patch_runtime.py, screen_shaped).
extern "C" __attribute__((weak)) void f_023734F8_orig(Cpu* c);
// A wider picture needs the camera hook too: without it the game keeps a 16:9
// projection and widened screens would stretch it, so the picture shape stays 16:9 (aspect.cpp).
extern "C" bool ct_camera_hook_available() { return f_023734F8_orig != nullptr; }

extern "C" void hook_023734F8(Cpu* c) {
    const uint32_t rect = c->r[4], layer = c->r[5];
    const float w = u32_as_f32(ld32(rect + 8)) - u32_as_f32(ld32(rect)),
                h = u32_as_f32(ld32(rect + 12)) - u32_as_f32(ld32(rect + 4));
    f_023734F8_orig(c);
    // r3 as the function leaves it: the object whose +0x130 is the aspect (what the line below writes)
    if (layer < 2) {
        // a new scene's layer object starts with the game's own lens (session 7a)
        if (g_ct_layer_object[layer] && g_ct_layer_object[layer] != c->r[3] &&
            (g_ct_lens_wanted[0] > 0 || g_ct_lens_saved[layer].object))
            ct_lens_restore("a new scene set up its camera", false);
        // session 7d: and no camera of the old scene counts for plan B any more
        if (g_ct_layer_object[layer] != c->r[3]) {
            int had = 0;
            for (PbCam& k : g_pb_cams) {
                had += k.camera != 0;
                k = PbCam{};
            }
            g_pb_blocked = true;  // session 7f
            static int told = 0;
            if (had && told < 10) {
                ++told;
                LOG("[ct planb] a new scene set up layer %u (object %08X): %d cameras of the old scene forgotten", layer, c->r[3], had);
            }
        }
        g_ct_layer_object[layer] = c->r[3];
    }
    float want = aspect::game();
    // Captain Toad VR (CT_VR=1): the headset draws each eye with its own frustum whatever lens the game
    // uses (ct_stereo.cpp), so a wider game lens only changes what the game decides to draw. Headset test
    // 2 (2026-12-05): with 3.2 objects no longer pop in at the sides, so the game culls with this lens.
    // CT_VR_WIDE_ASPECT=<number> changes it, 0 keeps 16:9. The tall direction still needs opening (P4.2).
    (void)pb_menu_seed();
    const float vrWide = g_vrWide.load(std::memory_order_relaxed);  // s13e: live
    if (vrWide > 0 && layer == 0) want = vrWide;
    if (h > 0 && std::fabs(w / h - kCtBaseAspect) < 0.01f && want != kCtBaseAspect) st32(c->r[3] + 0x130, f32_as_u32(want));
    static const bool log_cameras = std::getenv("CT_LOG_ASPECT") != nullptr;  // each camera's viewport and aspect
    if (log_cameras) LOG("[aspect] camera: viewport %.0fx%.0f, layer %u, aspect %.4f", w, h, layer,
                 u32_as_f32(ld32(c->r[3] + 0x130)));
}

// Return addresses that continue the same way, for the save-state check that a parked thread is where
// the state saved it (threads.cpp same_chain). sead::Thread::run (v16 0x022DA820) waits on its
// message queue first before its loop (returning to 0x022DA840) and then in the loop (0x022DA870); both
// test the message for quit, call calc and wait again. A thread that has not yet had a message, as in a
// game started afresh, can so load a state saved after it had one (sead::MicConnectThread).
// The polling loop at v16 0x0241EBC4 has four branches that end in OSSleepTicks (returning to
// 0x0241EC68, 0x0241ECB4, 0x0241ED18 and 0x0241ED74); each reloads the same registers and then tests r11
// to loop or leave. Every pair was checked in the generated code to reload the same register set.
extern "C" uint32_t ct_equivalent_return(uint32_t lr) {
    switch (lr) {
    case 0x022DA840u: return 0x022DA870u;
    case 0x0241EC68u: case 0x0241ECB4u: case 0x0241ED18u: return 0x0241ED74u;
    default: return lr;
    }
}

// EUR v16 0x022CBCAC: the look-at camera's "work out the View" (r3 camera: View 3x4 at +0, position at
// +0x34, target at +0x40, up at +0x4C; r4 where the View goes). Found from the camera probe of headset
// test 6 (the camera objects at 38A1F0C8 / 38A1F494 hold exactly that, each followed at +0x5C by its
// layer's perspective projection) and the vtable at 10087258. In the headset the View of a layer camera
// becomes the player's head (ct_xr_drive_camera), so the game draws, culls, lights and shadows from
// there; position and target stay the game's own, they are what the game's camera logic steers.
extern "C" __attribute__((weak)) void f_022CBCAC_orig(Cpu* c);
extern "C" void hook_022CBCAC(Cpu* c) {
    const uint32_t camera = c->r[3], out = c->r[4];
    const uint32_t from = c->lr;
    f_022CBCAC_orig(c);
    // plan B, build 1: a layer camera (a perspective projection follows it) had its View worked out
    if (camera && u32_as_f32(ld32(camera + 0x94)) == -1.0f && u32_as_f32(ld32(camera + 0x5C)) > 0) {
        pb_camera_update(c, from);
        pb_note_camera(camera, out);
    }
    if (!ct_xr_drive_camera || !camera || !out) return;
    // a layer camera: a perspective projection (row 3 = 0 0 -1 0) follows it
    if (u32_as_f32(ld32(camera + 0x94)) != -1.0f || !(u32_as_f32(ld32(camera + 0x5C)) > 0)) return;
    float view[12], d[3];
    for (int i = 0; i < 12; ++i) view[i] = u32_as_f32(ld32(out + 4 * i));
    for (int i = 0; i < 3; ++i) d[i] = u32_as_f32(ld32(camera + 0x40 + 4 * i)) - u32_as_f32(ld32(camera + 0x34 + 4 * i));
    const float pivot = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
    static const bool log_cameras = std::getenv("CT_LOG_CAMERA") != nullptr;
    static int logged = 0;
    if (log_cameras && logged < 40) {
        ++logged;
        LOG("[ct camera] update: camera %08X, View to %08X, target %.0f units away", camera, out, pivot);
    }
    // session 7c: small 3D scenes of the menus (the course book's camera: 10 units from the origin,
    // target 10 units ahead) keep the game's own camera; only course cameras are driven by the head
    static const float minPivot = [] {
        const char* e = std::getenv("CT_VR_MIN_PIVOT");
        const float v = e && *e ? float(std::atof(e)) : 50.0f;
        return v >= 0.0f ? v : 50.0f;
    }();
    if (!(pivot >= minPivot)) {
        static uint32_t told[8];
        static int nTold = 0;
        bool known = false;
        for (int i = 0; i < nTold; ++i) known = known || told[i] == camera;
        if (!known && nTold < 8) {
            told[nTold++] = camera;
            LOG("[ct camera] camera %08X: target %.1f units ahead (under %.0f, CT_VR_MIN_PIVOT): a menu's 3D scene, left as the game made it",
                camera, pivot, minPivot);
        }
        return;
    }
    float lens[2] = {u32_as_f32(ld32(camera + 0x5C)), u32_as_f32(ld32(camera + 0x5C + 0x14))};
    const int did = ct_xr_drive_camera(view, pivot, lens, camera);
    if (!did) return;
    pb_note_driven(camera);
    for (int i = 0; i < 12; ++i) st32(out + 4 * i, f32_as_u32(view[i]));
    if (!(did & 2)) return;
    g_ct_lens_wanted[0] = lens[0];
    g_ct_lens_wanted[1] = lens[1];
    g_ct_lens_driven = g_ct_lens_frame;
    ct_write_lens("camera update");
}

// EUR v16 0x0235D76C: is a sphere (r4 centre, f1 radius) inside the view kept at r3 (View at +0, near
// and far at +0x30, the four side planes' directions from +0x38)? Returns 1 or 0 in r3. Read from the
// generated code and the camera probe (copies 7-9 and 11 of the View are such objects). In the headset
// everything counts as in view (ct_xr_no_culling).
extern "C" __attribute__((weak)) void f_0235D76C_orig(Cpu* c);
__attribute__((weak)) bool ct_xr_no_culling();
__attribute__((weak)) bool ct_vr_fp_on();        // ct_xr_host.cpp
__attribute__((weak)) bool ct_vr_cart_cam_on();  // s12m: ct_xr_host.cpp
extern "C" void hook_0235D76C(Cpu* c) {
    if (ct_xr_no_culling && ct_xr_no_culling()) {
        c->r[3] = 1;
        return;
    }
    // s12m: the actor clipping judge uses this test and stops the hit sensors of actors "out of view", so in first
    // person / the cart camera (where the game's own camera is not what we see) everything counts as in view.
    // CT_VR_FP_CLIP (default 1; 0 = keep the game's test), read once.
    static const bool clip = [] {
        const char* e = std::getenv("CT_VR_FP_CLIP");
        const bool on = !(e && e[0] == '0');
        LOG("[ct fp] clipping bypass in first person / cart camera: %s (CT_VR_FP_CLIP)", on ? "on" : "off");
        return on;
    }();
    if (clip && ((ct_vr_fp_on && ct_vr_fp_on()) || (ct_vr_cart_cam_on && ct_vr_cart_cam_on()))) {
        c->r[3] = 1;
        return;
    }
    f_0235D76C_orig(c);
}
