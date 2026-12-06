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
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <thread>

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
__attribute__((weak)) int ct_xr_drive_camera(float* view, float pivot, float* lens, unsigned camera);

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
        const float tall = 2.0f * std::atan(g_ct_lens_wanted[1]) * 57.29578f, aspect = g_ct_lens_wanted[0] / g_ct_lens_wanted[1];
        if (std::fabs(degrees - tall) < 1e-3f && std::fabs(was - aspect) < 1e-4f) continue;  // ours already
        if (reported[layer] < 8) {
            ++reported[layer];
            LOG("[ct camera] layer %d lens (%s): the game's %.1f degrees tall, aspect %.3f (in use: %.1f degrees, aspect %.3f) -> %.1f degrees, aspect %.3f",
                layer, when, degrees, was, f(0x10C) * 57.29578f, f(0x11C), tall, aspect);
        }
        st32(o + 0x130, f32_as_u32(aspect));
        st32(o + 0x134, f32_as_u32(tall));
    }
}

extern "C" void hook_02420F10(Cpu* c) {
    if (ct_xr_game_frame) ct_xr_game_frame();  // the eyes for this game frame's camera
    ct_write_lens("frame start");
    ct_background_pause();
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
    if (layer < 2) g_ct_layer_object[layer] = c->r[3];
    float want = aspect::game();
    // Captain Toad VR (CT_VR=1): the headset draws each eye with its own frustum whatever lens the game
    // uses (ct_stereo.cpp), so a wider game lens only changes what the game decides to draw. Headset test
    // 2 (2026-12-05): with 3.2 objects no longer pop in at the sides, so the game culls with this lens.
    // CT_VR_WIDE_ASPECT=<number> changes it, 0 keeps 16:9. The tall direction still needs opening (P4.2).
    static const float vrWide = [] {
        const char* vr = std::getenv("CT_VR");
        const char* e = std::getenv("CT_VR_WIDE_ASPECT");
        const float v = !(vr && vr[0] == '1') ? 0.0f : e && *e ? float(std::atof(e)) : 3.2f;
        return v >= 1.2f && v <= 3.9f ? v : 0.0f;
    }();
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
    f_022CBCAC_orig(c);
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
    float lens[2] = {u32_as_f32(ld32(camera + 0x5C)), u32_as_f32(ld32(camera + 0x5C + 0x14))};
    const int did = ct_xr_drive_camera(view, pivot, lens, camera);
    if (!did) return;
    for (int i = 0; i < 12; ++i) st32(out + 4 * i, f32_as_u32(view[i]));
    if (!(did & 2)) return;
    g_ct_lens_wanted[0] = lens[0];
    g_ct_lens_wanted[1] = lens[1];
    ct_write_lens("camera update");
}

// EUR v16 0x0235D76C: is a sphere (r4 centre, f1 radius) inside the view kept at r3 (View at +0, near
// and far at +0x30, the four side planes' directions from +0x38)? Returns 1 or 0 in r3. Read from the
// generated code and the camera probe (copies 7-9 and 11 of the View are such objects). In the headset
// everything counts as in view (ct_xr_no_culling).
extern "C" __attribute__((weak)) void f_0235D76C_orig(Cpu* c);
__attribute__((weak)) bool ct_xr_no_culling();
extern "C" void hook_0235D76C(Cpu* c) {
    if (ct_xr_no_culling && ct_xr_no_culling()) {
        c->r[3] = 1;
        return;
    }
    f_0235D76C_orig(c);
}
