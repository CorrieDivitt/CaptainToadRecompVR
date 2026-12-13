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
// s10d: true while the course scene is being drawn (ct_toad_probe runs from StageScene::drawMain, at most 2 game frames ago)
bool ct_toad_scene_active() { return g_toad_frame != ~0ull && g_ct_lens_frame <= g_toad_frame + 2; }
void ct_toad_probe(Cpu* c) {
    if (g_toad_frame == g_ct_lens_frame) return;  // once a game frame (plan B draws the scene twice)
    g_toad_frame = g_ct_lens_frame;
    const uint32_t scene = c->r[3];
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
// the position). CT_VR_TIPS=0 leaves the tip untouched. Every call is logged (re-shows are visible).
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
extern "C" void hook_020F2A7C(Cpu* c) {
    (void)pb_menu_seed();
    const bool on = g_tipsOn.load(std::memory_order_relaxed);  // s13e: live
    static const int frames = [] {
        const char* e = std::getenv("CT_VR_TIPS_FRAMES");
        return e && *e ? std::atoi(e) : 180;
    }();
    static const double dy = [] {
        const char* e = std::getenv("CT_VR_TIPS_Y");
        return e && *e ? std::atof(e) : 550.0;
    }();
    if (on) {
        const int32_t oldFrames = int32_t(c->r[6]);
        const double oldY = c->f[1].ps0;
        int32_t newFrames = oldFrames;
        if (oldFrames == -1 && frames > 0) newFrames = frames;
        const double newY = oldY + dy;
        c->r[6] = uint32_t(newFrames);
        c->f[1].ps0 = newY;
        LOG("[ct tips] show: caller LR 0x%08X, icon %u, text 0x%08X, frames %d->%d, y %.1f->%.1f", c->lr, c->r[4], c->r[5],
            int(oldFrames), int(newFrames), oldY, newY);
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
        } else if (ct_vr_fp_head_forward && ct_vr_fp_head_forward(h)) {   // gaze (s12f, now also in the cart camera)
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

// s12r: screen wipes (course start circle, clear, miss, fades). Pane::CalculateMtx (EUR v16 024CC1EC, r3 pane) runs for every
// drawn pane every frame: after the original, a pane named WinCircle00/01, WinCircle, WinCircleDemo, WinMiss (window panes) or
// PicWipeFade (the full-screen fade picture) has its 4 corners in layout space recorded (global matrix 3x4 row-major at +0x48 applied
// to (+-w/2, +-h/2) with the size at +0x3C/+0x40; pane origin taken as the centre), the global alpha (+0x46) and the colour (a window:
// the first frame's material, +0xD0 -> entry +4 -> material +4 RGB; the fade picture: CT_VR_WIPE_PIC_COLOR=RRGGBB, default 000000).
// Of the wipe panes drawn in one game frame the one with the largest area is kept; the render side (ct_xr_host.cpp) fills each eye
// outside its quad. CT_VR_WIPE_FILL=0 off (also off without CT_VR=1). The hook's cost: a range check, one 4-byte read and a compare
// per pane; only the 3 first-letter patterns read on.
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
}  // namespace
extern "C" void hook_024CC1EC(Cpu* c) {
    const uint32_t pane = c->r[3];
    if (f_024CC1EC_orig) f_024CC1EC_orig(c);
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
        static const unsigned rgb = [] {
            const char* e = std::getenv("CT_VR_WIPE_PIC_COLOR");
            return e && *e ? unsigned(std::strtoul(e, nullptr, 16)) : 0u;
        }();
        r.col[0] = int(rgb >> 16 & 255); r.col[1] = int(rgb >> 8 & 255); r.col[2] = int(rgb & 255);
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

extern "C" void hook_02290ABC(Cpu* c) {
    ct_toad_probe(c);  // session 8c
    // build 2b: inside the sequence's draw in the headset, this is one eye's picture
    if (g_pb_outer == 1 && pb_planb_begin(c)) g_pb_outer = 2;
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
    f_02297CCC_orig(c);
    if (g_pb_outer == 2) {
        ct_gx2_planb(0x103, unsigned(pb_sync_level()));
        ct_gx2_planb(0x102, unsigned(g_pb_first));
        pb_put_view(g_pb_eyes.eye[1 - g_pb_first]);
        if (g_pb_first) ++g_pb2.swapped;
        g_pb_outer = 3;
        c->r[3] = sequence;
        f_02297CCC_orig(c);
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

extern "C" void hook_02420F10(Cpu* c) {
    ct_planb_frame();  // plan B, build 1: the Insert key and the 3-second line
    if (ct_xr_game_frame) ct_xr_game_frame();  // the eyes for this game frame's camera
    ++g_ct_lens_frame;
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
