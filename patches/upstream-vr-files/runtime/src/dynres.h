// Dynamic resolution (Settings > Graphics > Dynamic resolution): while the GPU holds the game below
// its frame rate, the renderers draw at a lower resolution (down to the chosen minimum, a fraction of
// the internal resolution); with room again they go back up. Decision logic: dynres_core.h.
// Off (the default) leaves everything as before: the factor is exactly 1 and no GPU timing is added.
// Idea: GreenNaugahyde's Android fork, v0.9.5.
#pragma once
#include <cstdint>
#include <string>

namespace dynres {

// the setting: the lowest factor of the internal resolution, 0 = off (0.75 or 0.5). Any thread.
void set_min(float factor);
float min_factor();
bool on();
bool min_from_env();  // WWHD_DYNRES_MIN chose it for this run (the saved setting is not applied)

// Captain Toad VR s14j: the performance preset (ct_xr_host.cpp). While set, min_factor() is the preset's floor (unless WWHD_DYNRES_MIN is
// set), the target is `targetFps` pictures/s and a GPU budget of `budgetMs` per picture replaces the busy-share test. CT_VR_DYNRES_FPS
// and CT_VR_DYNRES_MS win over it. Nothing set (no preset, no variable): as before. Any thread.
void set_preset(float floorFactor, double targetFps, double budgetMs);
void clear_preset();
double effective_target_fps();  // the target in use (CT_VR_DYNRES_FPS, else the preset's, else the game's: 30 in Captain Toad)
double effective_budget_ms();   // the GPU budget in use (0 = none: the busy-share rule)
struct GpuTotals { double busyMs = 0; uint64_t frames = 0; };  // GPU busy time and frames of all judged windows so far
GpuTotals gpu_totals();

// GPU timing (renderers, any thread): one command buffer's GPU interval in ns of the renderer's
// GPU clock. Reported only while on() (renderers add no timing work while off).
void gpu_interval(double startNs, double endNs);

// render thread, once per frame at the frame boundary (the renderers' latch_res_scale): decides and
// returns the factor for the next frame. `base` is the internal resolution (for the log and report).
float latch(uint64_t frame, float base);
float factor();  // the factor in effect (any thread)

// The renderers keep the render target images of the levels next to the current one and make them ahead
// while on (a few a frame): a one-level scale change then only copies. Released when off.
int levels();        // levels in use: 1 + the lowest level (1 while off)
float level_factor(int level);
constexpr int kPrecreatePerFrame = 4;  // images made ahead per frame (spreads the allocation cost)

// the performance report's line ("Dynamic resolution: ..."), without newline
std::string status();

// counters for tests and the report
struct Stats {
    uint64_t changes = 0;   // scale changes
    uint64_t reused = 0;    // render target images taken from the kept ones at a change
    uint64_t created = 0;   // render target images created at a change
};
Stats stats();
void count_reused();
void count_created();
// render thread: time spent at a scale change (logged with WWHD_DYNRES_LOG_FRAMES, per frame)
void note_rescale(bool created, double createMs, double copyMs);
void note_precreated(int images, double ms);
void note_view();   // an image view was created (render thread)
void note_image();  // any image was created (render thread; render targets, mip chains, AO, feedback copies)

}  // namespace dynres
