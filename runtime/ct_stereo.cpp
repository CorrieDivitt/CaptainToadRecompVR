// Captain Toad camera stereo (VR project, phase 4 step 1).
//
// The reference renderer's stereo mode (gfx/stereo_projection.h) looks for a bare GX2 perspective matrix
// in each draw's vertex uniforms and shifts it per eye. Captain Toad never uploads one for its 3D draws:
// uniform dumps (runtime/ct_uniform_dump.cpp, 2026-12-04) show a combined ViewProj (4x4, row-major,
// row 3 = -View row 2) next to the View (3x4): View at byte 48 and ViewProj at 96 in the packed support
// uniforms, or View at 0 / InvView at 48 / ViewProj at 96 in uniform block 1. Some draws upload
// ViewProj * World instead. So this file:
//   1. finds the main course camera (a View followed 48 or 96 bytes later by its ViewProj, with a wide
//      aspect, which leaves the square shadow-map light camera out),
//   2. treats every 4x4 X in the vertex uniforms as camera-derived when ViewProj^-1 * X is affine
//      (last row 0 0 0 1), which covers ViewProj itself and any ViewProj * World,
//   3. re-targets those to the eye: X' = P_eye * P^-1 * X. For the parallel off-axis eyes of the
//      reference's stereo mode only row 0 changes:
//          row0' = row0 + (e * p0 / convergence) * row3 - (0, 0, 0, e * p0)
//      (p0 = P[0][0]; derivation in the VR handoff).
//   4. in the headset (P4.5c, ct_xr_host.cpp gives both eyes each frame through ct_stereo_set_eyes): the
//      same detection, then the whole matrix X' = M_eye * X with M_eye = P_eye * E_eye * P^-1, where
//      P = ViewProj * View^-1 is the game's lens, E_eye takes the game camera's space to the eye's (the
//      head's movement since the recentre, in game units) and P_eye is the headset's own frustum for
//      that eye with the game's near and far planes. All four rows change, wherever the shader keeps them.
//
// Captain Toad's world is large next to the reference's eye distance (the course camera sits a few
// thousand units away), so the eye offset is scaled (CT_STEREO_SCALE, default 40) and the zero-parallax
// distance defaults to the camera's distance from the world origin (CT_STEREO_CONVERGENCE overrides it).
// CT_STEREO=0 switches this off and leaves the reference's own detector in charge. While it is on, the log
// gets a line per distinct camera and a 3-second summary of the eye decisions (CT_STEREO_STATS=0: none).
// Called through weak declarations from gfx/vulkan/shaders.cpp and draw.cpp (tools/runtime_patches/
// graphics.py), so builds without this file are unchanged. Built only into the full reference runtime.
#include "runtime.h"
#include "ct_vr.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <vector>
#ifdef _WIN32
extern "C" __declspec(dllimport) short __stdcall GetAsyncKeyState(int);  // the Delete key of the session-6 draw skip
#endif
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <cstdio>
#include <mutex>
#include <string>

namespace {
struct Camera {
    bool valid = false;
    float vp[16]{};
    double inv[16]{};
    float p0 = 0, p1 = 0, distance = 0;
    // the lens alone, P = ViewProj * View^-1, and its inverse (View * ViewProj^-1): for the headset's eyes
    bool lens = false;
    double p[16]{}, pinv[16]{};
    // camera space -> the same place with the game world's up (y) as up and the camera's heading kept
    double level[9]{1, 0, 0, 0, 1, 0, 0, 0, 1};
    double det = 0;    // of ViewProj: a World without mirroring keeps its sign
    double pivot = 0;  // distance along the camera's axis to the point it looks at (g_target)
    bool driven = false;  // this View is the player's head already (the host drove the game's camera)
    CtVrFrame frame{};    // ... and was made for these eyes
    uint64_t id = 0;
};
std::mutex g_mutex;
Camera g_camera;
// session 7e: frames counted at ct_stereo_set_eyes, and the frame the camera was last seen in (g_mutex)
std::atomic<uint64_t> g_frameNo{0}, g_planbSeen{0};  // session 7f: atomic; the last frame with a plan B eye
uint64_t g_cameraSeen = 0;
bool g_cameraGone = false;
unsigned g_seenRun = 0;  // session 7h: frames running in which the camera was seen
// session 7i: a pause (from the game thread) and the panel place latched when it began (metres, room frame)
std::atomic<bool> g_pausedNow{false};
bool g_pauseLatched = false;
double g_pauseCentre[3]{}, g_pauseFacing[3]{};
// s15b: CT_VR_GONE_FRAMES (1..5, default 2; 5 = as before): frames without the course camera until frames are no longer placed in the
// room. Always 5 while the game is paused (its pause menu, or our VR menu).
const int g_goneEnv = [] {
    const char* e = std::getenv("CT_VR_GONE_FRAMES");
    const int v = e && *e ? std::atoi(e) : 2;
    return v < 1 ? 1 : v > 5 ? 5 : v;
}();
std::atomic<int> g_goneFrames{g_goneEnv};
std::atomic<bool> g_menuOpen{false};
bool g_loggedCamera = false;
uint64_t g_cameraId = 0;
// The headset's eyes for the frame being drawn (ct_stereo_set_eyes) and the matrices made from them for
// the current camera; all under g_mutex.
struct Eyes {
    bool valid = false;
    uint64_t id = 0;
    CtVrFrame f{};
} g_eyes;
struct EyeMatrices {
    bool valid = false;
    uint64_t camera = 0, eyes = 0;
    double m[2][16]{};
    double hud[2][16]{};  // layout clip space -> the eye's, by way of the panel in the room
    double sky[2][16]{};  // for what the game centres on its camera: the eye's turn only
    double turn[2][9]{};  // game camera space -> eye space, directions only
    double tangent[2][2]{};  // the eye's half field of view, across and up
    double offset[2][3]{};   // with turn: the head's (or game camera's) space -> the eye's
    double lensShift[2]{};   // driven: the eye's sideways place in the head's space over the course's distance
} g_matrices;
// The point the game camera looks at, in the game world. The camera gives only its place and direction,
// so the point is kept on its axis at a remembered distance: carried along when the camera moves,
// left behind when the camera closes in along its axis, and corrected whenever the camera turns (the old and the new axis cross at what it turns about). The course model is held by
// this point (CtVrFrame::table), so turning or tilting the game camera turns the model in place
// instead of swinging the world around the player.
struct Target {
    bool valid = false;
    double point[3]{}, eye[3]{}, ahead[3]{};
} g_target;

std::atomic<unsigned> g_tracked{0}, g_driven{0};
// The cameras of the last two frames with their eye matrices. With the game's camera driven from the
// head the View is new every frame, and a draw whose matrix the game worked out with last frame's camera
// (it does that for some objects) matches no camera of this frame: it then kept the game's own lens and
// the head's middle while everything around it had the eye's, and showed in the wrong place for that
// frame (headset test 14: geometry flickering where it should not be). Such a matrix is re-targeted with
// the camera it was made for.
struct Old {
    bool valid = false;
    double inv[16]{}, pinv[16]{}, det = 0;
    float p0 = 0, p1 = 0, distance = 0;
    double gameCamera[3]{};
    double m[2][16]{}, sky[2][16]{};
};
Old g_old[2];
std::atomic<unsigned long long> g_lateMatches{0};
// the course's box (ct_vr.h): object places of the frame being drawn, and the last finished frame's box
std::mutex g_boxMutex;
float g_boxPoints[2048][3];
unsigned g_boxCount = 0, g_boxSeq = 0;
double g_boxLo[3]{}, g_boxHi[3]{};
bool g_boxValid = false;
// runs of four rows the rows-2/3 test took for a camera matrix before it was made strict (session 4)
std::atomic<unsigned long long> g_nearMisses{0};
// frame trace (ct_stereo_trace): g_traceFrame > 0 while on; the file is written under g_traceMutex
std::atomic<int> g_traceFrame{0};
std::mutex g_traceMutex;
FILE* g_traceFile = nullptr;
unsigned g_traceSets = 0, g_traceLoose = 0;
CtVrLookup g_lookup = nullptr;
std::atomic<bool> g_loggedTracked{false};
std::atomic<bool> g_loggedApply{false};

// Diagnostics (CT_STEREO_STATS=0 switches them off): what the renderer asks of each eye, every 3 s.
struct Stats {
    uint64_t draws[2]{}, zeroOff = 0, zeroLayout = 0, zeroTarget = 0;
    uint64_t applyZero = 0, applyEye = 0, applyChanged = 0, cameraChanges = 0;
    uint32_t zeroTargetW = 0, zeroTargetH = 0, layoutTargetW = 0, layoutTargetH = 0;
};
Stats g_stats;
int g_reports = 0;
std::chrono::steady_clock::time_point g_lastReport{};
struct SeenCamera { int fov, distance; };
SeenCamera g_seen[12];
int g_seenCount = 0;
const bool g_statsOn = [] {
    const char* e = std::getenv("CT_STEREO_STATS");
    return !(e && e[0] == '0');
}();

float env_float(const char* name, float fallback) {
    const char* v = std::getenv(name);
    return v && *v ? (float)std::atof(v) : fallback;
}
const float g_scale = env_float("CT_STEREO_SCALE", 40.0f);
const float g_convergence = env_float("CT_STEREO_CONVERGENCE", 0.0f);  // 0: automatic

float len3(const float* v) { return std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]); }
bool finite(const float* v, int n) {
    for (int i = 0; i < n; ++i)
        if (!std::isfinite(v[i])) return false;
    return true;
}

// A 3x4 row-major view: orthonormal rotation rows and a translation column.
bool view34(const float* v) {
    if (!finite(v, 12)) return false;
    for (int r = 0; r < 3; ++r)
        if (std::fabs(len3(v + 4 * r) - 1.0f) > 0.02f) return false;
    auto dot = [&](int a, int b) { return v[4 * a] * v[4 * b] + v[4 * a + 1] * v[4 * b + 1] + v[4 * a + 2] * v[4 * b + 2]; };
    return std::fabs(dot(0, 1)) < 0.02f && std::fabs(dot(0, 2)) < 0.02f && std::fabs(dot(1, 2)) < 0.02f;
}

bool invert4(const float* m, double* out) {
    double a[16];
    for (int i = 0; i < 16; ++i) a[i] = m[i];
    double inv[16];
    inv[0] = a[5]*a[10]*a[15] - a[5]*a[11]*a[14] - a[9]*a[6]*a[15] + a[9]*a[7]*a[14] + a[13]*a[6]*a[11] - a[13]*a[7]*a[10];
    inv[4] = -a[4]*a[10]*a[15] + a[4]*a[11]*a[14] + a[8]*a[6]*a[15] - a[8]*a[7]*a[14] - a[12]*a[6]*a[11] + a[12]*a[7]*a[10];
    inv[8] = a[4]*a[9]*a[15] - a[4]*a[11]*a[13] - a[8]*a[5]*a[15] + a[8]*a[7]*a[13] + a[12]*a[5]*a[11] - a[12]*a[7]*a[9];
    inv[12] = -a[4]*a[9]*a[14] + a[4]*a[10]*a[13] + a[8]*a[5]*a[14] - a[8]*a[6]*a[13] - a[12]*a[5]*a[10] + a[12]*a[6]*a[9];
    inv[1] = -a[1]*a[10]*a[15] + a[1]*a[11]*a[14] + a[9]*a[2]*a[15] - a[9]*a[3]*a[14] - a[13]*a[2]*a[11] + a[13]*a[3]*a[10];
    inv[5] = a[0]*a[10]*a[15] - a[0]*a[11]*a[14] - a[8]*a[2]*a[15] + a[8]*a[3]*a[14] + a[12]*a[2]*a[11] - a[12]*a[3]*a[10];
    inv[9] = -a[0]*a[9]*a[15] + a[0]*a[11]*a[13] + a[8]*a[1]*a[15] - a[8]*a[3]*a[13] - a[12]*a[1]*a[11] + a[12]*a[3]*a[9];
    inv[13] = a[0]*a[9]*a[14] - a[0]*a[10]*a[13] - a[8]*a[1]*a[14] + a[8]*a[2]*a[13] + a[12]*a[1]*a[10] - a[12]*a[2]*a[9];
    inv[2] = a[1]*a[6]*a[15] - a[1]*a[7]*a[14] - a[5]*a[2]*a[15] + a[5]*a[3]*a[14] + a[13]*a[2]*a[7] - a[13]*a[3]*a[6];
    inv[6] = -a[0]*a[6]*a[15] + a[0]*a[7]*a[14] + a[4]*a[2]*a[15] - a[4]*a[3]*a[14] - a[12]*a[2]*a[7] + a[12]*a[3]*a[6];
    inv[10] = a[0]*a[5]*a[15] - a[0]*a[7]*a[13] - a[4]*a[1]*a[15] + a[4]*a[3]*a[13] + a[12]*a[1]*a[7] - a[12]*a[3]*a[5];
    inv[14] = -a[0]*a[5]*a[14] + a[0]*a[6]*a[13] + a[4]*a[1]*a[14] - a[4]*a[2]*a[13] - a[12]*a[1]*a[6] + a[12]*a[2]*a[5];
    inv[3] = -a[1]*a[6]*a[11] + a[1]*a[7]*a[10] + a[5]*a[2]*a[11] - a[5]*a[3]*a[10] - a[9]*a[2]*a[7] + a[9]*a[3]*a[6];
    inv[7] = a[0]*a[6]*a[11] - a[0]*a[7]*a[10] - a[4]*a[2]*a[11] + a[4]*a[3]*a[10] + a[8]*a[2]*a[7] - a[8]*a[3]*a[6];
    inv[11] = -a[0]*a[5]*a[11] + a[0]*a[7]*a[9] + a[4]*a[1]*a[11] - a[4]*a[3]*a[9] - a[8]*a[1]*a[7] + a[8]*a[3]*a[5];
    inv[15] = a[0]*a[5]*a[10] - a[0]*a[6]*a[9] - a[4]*a[1]*a[10] + a[4]*a[2]*a[9] + a[8]*a[1]*a[6] - a[8]*a[2]*a[5];
    const double det = a[0] * inv[0] + a[1] * inv[4] + a[2] * inv[8] + a[3] * inv[12];
    if (!(std::fabs(det) > 1e-30)) return false;
    for (int i = 0; i < 16; ++i) out[i] = inv[i] / det;
    return true;
}

double det3(double a, double b, double c, double d, double e, double f, double g, double h, double i) {
    return a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
}
template <class T> double det4(const T* m) {
    return m[0] * det3(m[5], m[6], m[7], m[9], m[10], m[11], m[13], m[14], m[15]) -
           m[1] * det3(m[4], m[6], m[7], m[8], m[10], m[11], m[12], m[14], m[15]) +
           m[2] * det3(m[4], m[5], m[7], m[8], m[9], m[11], m[12], m[13], m[15]) -
           m[3] * det3(m[4], m[5], m[6], m[8], m[9], m[10], m[12], m[13], m[14]);
}
double dot3(const double* a, const double* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }

// The distance from this camera (View v) to the point it looks at; updates g_target (lock held).
double track_target(const float* v, double distance) {
    double eye[3], ahead[3];
    for (int k = 0; k < 3; ++k) {
        eye[k] = -(double(v[k]) * v[3] + double(v[4 + k]) * v[7] + double(v[8 + k]) * v[11]);
        ahead[k] = -double(v[8 + k]);
    }
    // first guess: the point of the axis nearest the world's origin (courses are built around it)
    double first = -double(v[11]);
    if (!(first > 0.2 * distance && first < 5.0 * distance)) first = distance;
    if (!(first > 1.0)) first = 1000.0;
    Target& t = g_target;
    double d = first;
    bool keep = t.valid;
    if (keep) {
        double was[3], moved[3];
        for (int k = 0; k < 3; ++k) {
            was[k] = t.point[k] - t.eye[k];
            moved[k] = eye[k] - t.eye[k];
        }
        d = dot3(was, t.ahead);
        // The camera moved. Straight along its own axis it is closing in or backing off (the game's
        // zoom): the point stays and the distance changes. Any other way it is following Captain Toad
        // or circling: the point keeps its distance and goes along.
        const double along = dot3(moved, t.ahead), all = dot3(moved, moved);
        if (all > 1e-6 && all - along * along < 4e-4 * all) d -= along;
        // a cut to another camera: start again
        keep = d > 0.05 * first && d < 20.0 * first && all < 0.25 * d * d;
        if (!keep) d = first;
    }
    if (keep) {
        const double b = dot3(t.ahead, ahead);
        if (b < 0.999994) {  // turned more than a fifth of a degree
            const double w[3] = {t.eye[0] - eye[0], t.eye[1] - eye[1], t.eye[2] - eye[2]};
            const double dd = dot3(t.ahead, w), e = dot3(ahead, w), den = 1.0 - b * b;
            const double so = (b * e - dd) / den, tn = (e - b * dd) / den;
            double miss = 0;
            for (int k = 0; k < 3; ++k) {
                const double gap = (t.eye[k] + so * t.ahead[k]) - (eye[k] + tn * ahead[k]);
                miss += gap * gap;
            }
            if (so > 0 && tn > 0.2 * d && tn < 5.0 * d && miss < 9e-4 * tn * tn) d += 0.25 * (tn - d);
        }
    }
    for (int k = 0; k < 3; ++k) {
        t.point[k] = eye[k] + d * ahead[k];
        t.eye[k] = eye[k];
        t.ahead[k] = ahead[k];
    }
    t.valid = true;
    return d;
}

void mul4(const double* a, const double* b, double* out) {
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) {
            double v = 0;
            for (int i = 0; i < 4; ++i) v += a[4 * r + i] * b[4 * i + c];
            out[4 * r + c] = v;
        }
}

// Look for the main camera in a run of floats; updates g_camera when found (caller holds the lock).
void observe_locked(const float* f, size_t n) {
    for (size_t a = 12; a + 16 <= n; a += 4) {
        const float* vp = f + a;
        if (!finite(vp, 16)) continue;
        if (std::fabs(len3(vp + 12) - 1.0f) > 0.02f || std::fabs(vp[15]) < 1e-3f) continue;
        for (size_t back : {size_t(12), size_t(24)}) {
            if (a < back) continue;
            const float* v = f + a - back;
            if (!view34(v)) continue;
            bool match = true;
            for (int i = 0; i < 4 && match; ++i)
                match = std::fabs(vp[12 + i] + v[8 + i]) <= 1e-3f * std::fmax(1.0f, std::fabs(v[8 + i]));
            if (!match) continue;
            const float p0 = len3(vp), p1 = len3(vp + 4);
            // The game's own course camera is wide and the light's is square. A View the host drove is the
            // course camera whatever its shape: with the headset's lens it is about as tall as it is wide
            // (headset test 13: it was taken for a light, no eye got its own picture).
            CtVrFrame drivenFrame{};
            const bool isDriven = g_lookup && g_lookup(v, &drivenFrame);
            if (!(p0 > 0) || (!isDriven && (p1 / p0 < 1.2f || p1 / p0 > 4.0f))) continue;
            if (g_camera.valid && !std::memcmp(g_camera.vp, vp, sizeof g_camera.vp)) {
                g_cameraSeen = g_frameNo;
                return;
            }
            Camera c;
            std::memcpy(c.vp, vp, sizeof c.vp);
            if (!invert4(c.vp, c.inv)) continue;
            c.p0 = p0;
            c.p1 = p1;
            c.distance = std::sqrt(v[3] * v[3] + v[7] * v[7] + v[11] * v[11]);
            {
                const double view[16] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], 0, 0, 0, 1};
                double back[16] = {v[0], v[4], v[8], 0, v[1], v[5], v[9], 0, v[2], v[6], v[10], 0, 0, 0, 0, 1};  // View^-1
                for (int r = 0; r < 3; ++r)
                    back[4 * r + 3] = -(back[4 * r] * v[3] + back[4 * r + 1] * v[7] + back[4 * r + 2] * v[11]);
                double vpd[16];
                for (int i = 0; i < 16; ++i) vpd[i] = c.vp[i];
                mul4(vpd, back, c.p);
                mul4(view, c.inv, c.pinv);
                // a perspective lens looking down -z: clip w = -z
                // the world's up seen from the camera is the View's middle column; ahead is -z. Level axes:
                // right = ahead x up, up, back = -(ahead with its up part removed). Looking straight down
                // (or up) leaves no heading: the camera's own axes stay.
                const double up[3] = {v[1], v[5], v[9]};
                double ahead[3] = {up[2] * up[0], up[2] * up[1], up[2] * up[2] - 1.0};  // (0,0,-1) - ((0,0,-1).up) up
                const double h = std::sqrt(ahead[0] * ahead[0] + ahead[1] * ahead[1] + ahead[2] * ahead[2]);
                if (h > 0.05) {
                    for (double& a : ahead) a /= h;
                    const double right[3] = {ahead[1] * up[2] - ahead[2] * up[1], ahead[2] * up[0] - ahead[0] * up[2],
                                             ahead[0] * up[1] - ahead[1] * up[0]};
                    for (int k = 0; k < 3; ++k) {
                        c.level[k] = right[k];
                        c.level[3 + k] = up[k];
                        c.level[6 + k] = -ahead[k];
                    }
                }
                c.lens = std::fabs(c.p[14] + 1.0) < 1e-3 && std::fabs(c.p[12]) < 1e-3 && std::fabs(c.p[13]) < 1e-3 &&
                         std::fabs(c.p[15]) < 1.0;
            }
            c.det = det4(c.vp);
            c.driven = isDriven;
            if (isDriven) c.frame = drivenFrame;
            else c.pivot = track_target(v, c.distance);
            c.id = ++g_cameraId;
            c.valid = true;
            if (g_camera.valid && g_matrices.valid && g_matrices.camera == g_camera.id) {
                g_old[1] = g_old[0];
                Old& o = g_old[0];
                o.valid = true;
                std::memcpy(o.inv, g_camera.inv, sizeof o.inv);
                std::memcpy(o.pinv, g_camera.pinv, sizeof o.pinv);
                o.det = g_camera.det;
                o.p0 = g_camera.p0;
                o.p1 = g_camera.p1;
                o.distance = g_camera.distance;
                for (int k = 0; k < 3; ++k) o.gameCamera[k] = g_camera.driven ? g_camera.frame.gameCamera[k] : 0.0;
                std::memcpy(o.m, g_matrices.m, sizeof o.m);
                std::memcpy(o.sky, g_matrices.sky, sizeof o.sky);
            }
            g_camera = c;
            g_cameraSeen = g_frameNo;
            ++g_stats.cameraChanges;
            if (g_traceFrame.load(std::memory_order_relaxed) > 0) {
                std::lock_guard<std::mutex> tl(g_traceMutex);
                if (g_traceFile)
                    std::fprintf(g_traceFile, "camera %llu driven %d serial %u after %u sets | view %.5f %.5f %.5f %.3f / %.5f %.5f %.5f %.3f / %.5f %.5f %.5f %.3f | lens %.4f %.4f\n",
                                 (unsigned long long)c.id, c.driven ? 1 : 0, c.driven ? c.frame.serial : 0u, g_traceSets,
                                 v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], p0, p1);
                if (g_traceFile && c.driven) std::fprintf(g_traceFile, " game lens %.5f %.5f\n", c.frame.gameLens[0], c.frame.gameLens[1]);
            }
            if (g_statsOn) {
                const int fov = int(std::lround(2.0 * std::atan(1.0 / p1) * 57.29578));
                const int dist = int(std::lround(c.distance / 50.0) * 50);
                bool seen = false;
                for (int i = 0; i < g_seenCount; ++i) seen |= g_seen[i].fov == fov && g_seen[i].distance == dist;
                if (!seen && g_seenCount < 12) {
                    g_seen[g_seenCount++] = {fov, dist};
                    LOG("[ct stereo] camera %d: vertical FOV %d deg, aspect %.3f, about %d units from the origin, "
                        "view row 2 (%.3f %.3f %.3f)", g_seenCount, fov, p1 / p0, dist, v[8], v[9], v[10]);
                }
            }
            if (!g_loggedCamera) {
                g_loggedCamera = true;
                LOG("[ct stereo] course camera found: vertical FOV %.1f deg, aspect %.3f, %.0f units from the origin "
                    "(eye scale %.1f, convergence %s)", 2.0 * std::atan(1.0 / p1) * 57.29578, p1 / p0, c.distance,
                    g_scale, g_convergence > 0 ? "set" : "automatic");
            }
            return;
        }
    }
}

// Camera-derived: ViewProj^-1 * X has the affine last row (0, 0, 0, 1), for X = ViewProj * World.
// Shaders keep the four rows of such a matrix in any order (the shader compiler's choice: dump 3,
// 2026-12-04, found rows stored as 3,0,1,2 / 0,3,1,2 / 2,1,0,3), so a run of four 16-byte rows is
// matched under every order. ViewProj^-1's last row weighs only clip z and w (a, b), so the test
// a*row2 + b*row3 == (0, 0, 0, 1) finds rows 2 and 3; rows 0 and 1 are told apart by their length
// against row 3 (p0 and p1 times the World scale; row 1 is the longer one at 16:9). pos[k]: the
// stored position of row k.
// The test is relative to the rows' own size (session 4). With a far plane far away a is about -0.005
// and b +0.005, so the old limit of 0.002 on every number passed any two rows that point roughly the
// same way and whose fourth numbers differ by 200 +- 0.4: a block's World row and a ViewProj row, for the
// one frame the moving camera put them there (trace 3 frame 38 of headset test 21: World row 1
// (0, 1, 0, -250) with ViewProj row 1 (0.176, 0.607, -0.071, -49.9), error 0.00195). The rows before the
// real matrix were then re-aimed per eye, which threw the block to opposite sides in the two eyes for
// that frame. Real products are exact to about 3e-7 of the rows' size (both F9 dumps, 15,336 matrices).
// nearMiss: set when only the old limit would have accepted the run.
template <class C> bool match_camera(const C& c, const float* x, int pos[4], bool* nearMiss = nullptr) {
    if (!finite(x, 16)) return false;
    const double a = c.inv[14], b = c.inv[15];
    const bool standard = std::fabs(c.inv[12]) < 1e-6 * (std::fabs(a) + std::fabs(b)) &&
                          std::fabs(c.inv[13]) < 1e-6 * (std::fabs(a) + std::fabs(b));
    for (int i3 = 0; i3 < 4; ++i3) {
        const float* w = x + 4 * i3;
        const float wl = len3(w);
        if (!(wl > 1e-6f)) continue;
        for (int i2 = 0; i2 < 4; ++i2) {
            if (i2 == i3) continue;
            if (!standard && (i2 != 2 || i3 != 3)) continue;  // unusual projection: stored order only
            bool ok = true, strict = true;
            for (int j = 0; j < 4 && ok; ++j) {
                double v = a * x[4 * i2 + j] + b * w[j];
                if (!standard) {
                    v = 0;
                    for (int i = 0; i < 4; ++i) v += c.inv[12 + i] * x[4 * i + j];
                }
                const double off = std::fabs(v - (j == 3 ? 1.0 : 0.0));
                ok = off <= 2e-3;
                if (standard && off > 1e-3 * (j == 3 ? std::fabs(b * w[3]) + 1.0 : std::fabs(b) * double(wl))) strict = false;
            }
            if (!ok) continue;
            if (!strict) {
                if (nearMiss) *nearMiss = true;
                continue;
            }
            int rest[2], n = 0;
            for (int i = 0; i < 4; ++i)
                if (i != i2 && i != i3) rest[n++] = i;
            // lengths against row 3: row 0 is p0 long, row 1 p1 (the course camera's lens, 16:9)
            const double q0 = len3(x + 4 * rest[0]) / wl, q1 = len3(x + 4 * rest[1]) / wl;
            const double d00 = std::fabs(std::log(q0 / c.p0)), d11 = std::fabs(std::log(q1 / c.p1));
            const double d01 = std::fabs(std::log(q0 / c.p1)), d10 = std::fabs(std::log(q1 / c.p0));
            // the better fit must be clearly better: a World that stretches x and y differently changes
            // both lengths (dump 3: 7bd32223 stretches y about 9x), so no fixed tolerance
            if (d00 + d11 + 0.2 < d01 + d10) { pos[0] = rest[0]; pos[1] = rest[1]; }
            else if (d01 + d10 + 0.2 < d00 + d11) { pos[0] = rest[1]; pos[1] = rest[0]; }
            else {
                // the lengths cannot tell (a World stretched one way, like the long glow quads of shader
                // 7bd32223): a World that does not mirror keeps the sign of ViewProj's determinant, and
                // swapping two rows flips it. (Dump 1: the two rules agree on 2,983 of 2,995 matrices
                // the lengths decide; the other 12 are mirrored models.)
                float rows[16];
                const int order[4] = {rest[0], rest[1], i2, i3};
                for (int k = 0; k < 4; ++k) std::memcpy(rows + 4 * k, x + 4 * order[k], 16);
                const double sign = det4(rows) * c.det;
                if (!(std::fabs(sign) > 0)) return false;
                pos[0] = sign > 0 ? rest[0] : rest[1];
                pos[1] = sign > 0 ? rest[1] : rest[0];
            }
            pos[2] = i2;
            pos[3] = i3;
            return true;
        }
    }
    return false;
}

// The camera, and with the headset's eyes set, each eye's matrix M = P_eye * E_eye * P^-1 for it.
struct Snapshot {
    Camera c;
    bool tracked = false, hud = false;
    unsigned driven = 0;
    Old old[2];
    double gameCamera[3]{}, gameLens[2]{};
    double m[2][16], hud_m[2][16], sky_m[2][16], turn[2][9], tangent[2][2], lensShift[2];
    double offset[2][3];  // driven: with turn, the head's space -> the eye's (x_eye = turn * x + offset)
};

// A layout draw's matrix (HUD, menus), rows in their own order. The layout library draws on a plane
// 1280x720 units large seen by its own fixed camera (dump 1: rows 2 and 3 are (0, 0, -1.0002, 2733.0)
// and (0, 0, -1, 2734.5) in every pane's matrix and in the text shader's projection).
bool layout_matrix(const float* x) {
    if (!finite(x, 16)) return false;
    return std::fabs(x[12]) < 1e-5f && std::fabs(x[13]) < 1e-5f && std::fabs(x[14] + 1.0f) < 1e-4f && x[15] > 300.0f &&
           x[15] < 30000.0f && std::fabs(x[8]) < 1e-5f && std::fabs(x[9]) < 1e-5f && std::fabs(x[10] + 1.0f) < 0.01f;
}
// s12t: the layout panel's matrix for one eye of a frame (row-major; clip (x, y, ., w) of a layout draw -> room). camP: the game camera's
// projection (only its row 3 is used). g_mutex held by the caller (pause state).
void hud_matrix(const CtVrFrame& f, const CtVrEye& y, const double* camP, double* out) {
    double lens[16]{}, le[16];
    lens[0] = 2.0 / (y.tanRight - y.tanLeft);
    lens[2] = (y.tanRight + y.tanLeft) / (y.tanRight - y.tanLeft);
    lens[5] = 2.0 / (y.tanUp - y.tanDown);
    lens[6] = (y.tanUp + y.tanDown) / (y.tanUp - y.tanDown);
    for (int i = 12; i < 16; ++i) lens[i] = camP[i];
    // the layout panel: clip (x, y, ., w) of a layout draw -> the point (x/w, y/w) of a 16:9 panel
    // in the room, facing the recentre point; 1,000 units to a metre here. Clip z is 0: in front
    // of everything, whatever the draw's depth test.
    // session 7j: during a pause the panel is as wide as the menu screen's view (CT_VR_PAUSE_WIDTH, metres)
    static const double pauseWidth = [] {
        const char* e = std::getenv("CT_VR_PAUSE_WIDTH");
        const double v = e && *e ? std::atof(e) : 2.6;
        return v > 0.3 && v < 10.0 ? v : 2.6;
    }();
    const double k = 1000.0, hw = (g_pauseLatched ? 0.5 * pauseWidth : f.hudHalfWidth) * k, hh = hw * 9.0 / 16.0;
    // session 7i: any direction; the panel faces the recentre point, or during a pause the place
    // the player's head was when it began (the panel then sits in front of their gaze)
    double c[3], nrm[3];
    for (int q = 0; q < 3; ++q) {
        c[q] = g_pauseLatched ? g_pauseCentre[q] : f.hudCentre[q];
        nrm[q] = (g_pauseLatched ? g_pauseFacing[q] : 0.0) - c[q];
    }
    {
        const double nl = std::sqrt(nrm[0] * nrm[0] + nrm[1] * nrm[1] + nrm[2] * nrm[2]);
        for (int q = 0; q < 3; ++q) nrm[q] = nl > 0 ? nrm[q] / nl : (q == 2 ? 1.0 : 0.0);
    }
    double rt[3] = {nrm[2], 0, -nrm[0]};  // (0, 1, 0) x normal
    {
        const double rl = std::sqrt(rt[0] * rt[0] + rt[2] * rt[2]);
        if (rl > 1e-6) { rt[0] /= rl; rt[2] /= rl; } else { rt[0] = 1; rt[2] = 0; }
    }
    const double upv[3] = {nrm[1] * rt[2] - nrm[2] * rt[1], nrm[2] * rt[0] - nrm[0] * rt[2], nrm[0] * rt[1] - nrm[1] * rt[0]};
    const double panel[16] = {hw * rt[0], hh * upv[0], 0, c[0] * k,
                              hw * rt[1], hh * upv[1], 0, c[1] * k,
                              hw * rt[2], hh * upv[2], 0, c[2] * k,
                              0,          0,           0, 1};
    double view[16]{};
    for (int r = 0; r < 3; ++r) {
        double t = 0;
        for (int c = 0; c < 3; ++c) {
            view[4 * r + c] = y.rot[3 * c + r];
            t += y.rot[3 * c + r] * y.pos[c] * k;
        }
        view[4 * r + 3] = -t;
    }
    view[15] = 1;
    mul4(lens, view, le);
    mul4(le, panel, out);
}
Snapshot snapshot() {
    std::lock_guard<std::mutex> lock(g_mutex);
    Snapshot s;
    s.c = g_camera;
    const bool driven = g_camera.driven;
    // session 7e: a camera not seen in the uniforms for 30 frames is gone (the course was left)
    // session 7f: a plan B eye counts as seeing it (a pause draws no 3D view, the eye pictures keep the course)
    // session 7g: no longer (the owner wants a pause full screen); only the camera itself counts, 5 frames
    // session 7i: a plan B eye counts again: the pause stays in the room (the owner's choice)
    const uint64_t seen = std::max<uint64_t>(g_cameraSeen, g_planbSeen.load(std::memory_order_relaxed));
    // session 7h: once gone, back only after 10 frames running with the camera (the exit draws a few stray ones)
    const int goneAfter = g_pausedNow.load(std::memory_order_relaxed) || g_menuOpen.load(std::memory_order_relaxed)
                              ? 5 : g_goneFrames.load(std::memory_order_relaxed);  // s15b
    const bool gone = g_camera.valid && (g_cameraGone ? g_seenRun < 10 : g_frameNo > seen + uint64_t(goneAfter));
    if (gone != g_cameraGone) {
        g_cameraGone = gone;
        static int told = 0;
        if (told < 20) {
            ++told;
            if (gone) LOG("[ct stereo] no course camera for %d frames: frames are no longer placed in the room (layouts drawn as the game draws them)", goneAfter);
            else LOG("[ct stereo] the course camera is seen again (10 frames running)");
        }
    }
    if (gone) return s;
    // session 7i: a pause moves the layout panel in front of the player's gaze at that moment
    {
        const bool paused = g_pausedNow.load(std::memory_order_relaxed);
        if (paused != g_pauseLatched) {
            bool ok = !paused;
            if (paused && g_eyes.valid) {
                const CtVrFrame& n = g_eyes.f;
                double mid[3], fwd[3];
                for (int k = 0; k < 3; ++k) mid[k] = 0.5 * (n.eye[0].pos[k] + n.eye[1].pos[k]);
                fwd[0] = -n.eye[0].rot[2];
                fwd[1] = 0;
                fwd[2] = -n.eye[0].rot[8];
                const double l = std::sqrt(fwd[0] * fwd[0] + fwd[2] * fwd[2]);
                const double dist = std::fabs(n.hudCentre[2]) > 0.3 ? std::fabs(n.hudCentre[2]) : 2.0;
                if (l > 0.1) {
                    for (int k = 0; k < 3; ++k) {
                        g_pauseCentre[k] = mid[k] + dist * fwd[k] / l;
                        g_pauseFacing[k] = mid[k];
                    }
                    ok = true;
                }
            }
            if (ok) {
                g_pauseLatched = paused;
                g_matrices.valid = false;
                static int told = 0;
                if (told < 20) {
                    ++told;
                    if (paused)
                        LOG("[ct stereo] pause: the menu panel placed where you look, at (%.2f, %.2f, %.2f) m", g_pauseCentre[0],
                            g_pauseCentre[1], g_pauseCentre[2]);
                    else
                        LOG("[ct stereo] pause over: the panel back at the HUD place");
                }
            }
        }
    }
    if (!g_camera.valid || !g_camera.lens || (!driven && !g_eyes.valid)) return s;
    const uint64_t eyesId = driven ? 0 : g_eyes.id;  // a driven camera carries its own eyes
    if (!g_matrices.valid || g_matrices.camera != g_camera.id || g_matrices.eyes != eyesId) {
        const CtVrFrame& f = driven ? g_camera.frame : g_eyes.f;
        // driven: the View is a pose in the room already (CtVrFrame::headRot, headPos)
        const double* mid = f.headPos;
        static const double same[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        const double* level = f.level ? g_camera.level : same;
        for (int e = 0; e < 2; ++e) {
            const CtVrEye& y = f.eye[e];
            // the eye's own frustum, with the game's near and far planes (rows 2 and 3 of its lens)
            double lens[16]{};
            lens[0] = 2.0 / (y.tanRight - y.tanLeft);
            lens[2] = (y.tanRight + y.tanLeft) / (y.tanRight - y.tanLeft);
            lens[5] = 2.0 / (y.tanUp - y.tanDown);
            lens[6] = (y.tanUp + y.tanDown) / (y.tanUp - y.tanDown);
            for (int i = 8; i < 16; ++i) lens[i] = g_camera.p[i];
            if (f.nearUnits > 0) {
                // s11p: first person: a nearer near plane, the game's far kept. Row 2 = (0 0 A B), A = -(f+n)/(f-n), B = -2fn/(f-n)
                // (GL clip, row-major, row 3 = 0 0 -1 0): n = B/(A-1), f = B/(A+1)
                const double A = lens[10], B = lens[11];
                const double gn = (A - 1.0) != 0.0 ? B / (A - 1.0) : 0.0, gf = (A + 1.0) != 0.0 ? B / (A + 1.0) : 0.0;
                if (gn > 0 && gf > gn && f.nearUnits < gn) {
                    lens[10] = -(gf + f.nearUnits) / (gf - f.nearUnits);
                    lens[11] = -2.0 * gf * f.nearUnits / (gf - f.nearUnits);
                }
            }
            // game camera space -> eye space, in game units: level it (L), move the point the camera
            // looks at (0, 0, -pivot) to the table, then into the eye:
            //   x_eye = R^T * (L * (x - target) + units * (table - eye position))
            double eye[16]{};
            for (int r = 0; r < 3; ++r) {
                double t = 0;
                for (int k = 0; k < 3; ++k) {
                    for (int i = 0; i < 3; ++i) eye[4 * r + k] += y.rot[3 * i + r] * level[3 * i + k];
                    t += y.rot[3 * k + r] * (level[3 * k + 2] * g_camera.pivot + f.unitsPerMetre * (f.table[k] - y.pos[k]));
                }
                eye[4 * r + 3] = t;
            }
            if (driven) {
                // head space -> this eye's: x_eye = R_eye^T * (R_head * x - units * (eye position - middle))
                for (int r = 0; r < 3; ++r) {
                    double t = 0;
                    for (int k = 0; k < 3; ++k) {
                        eye[4 * r + k] = 0;
                        for (int i = 0; i < 3; ++i) eye[4 * r + k] += y.rot[3 * i + r] * f.headRot[3 * i + k];
                        t += y.rot[3 * k + r] * f.unitsPerMetre * (mid[k] - y.pos[k]);
                    }
                    eye[4 * r + 3] = t;
                }
            }
            eye[15] = 1;
            for (int r = 0; r < 3; ++r) g_matrices.offset[e][r] = eye[4 * r + 3];
            double le[16];
            mul4(lens, eye, le);
            mul4(le, g_camera.pinv, g_matrices.m[e]);
            // What the game centres on its own camera (a sky dome) is scenery at no particular distance:
            // it stays centred on the eye and only turns with it. Placed like the course, it became a
            // bubble around the spot where the game camera would be, close to the player's head, growing
            // and shrinking with the model (headset test 2).
            eye[3] = eye[7] = eye[11] = 0;
            mul4(lens, eye, le);
            mul4(le, g_camera.pinv, g_matrices.sky[e]);
            // ... and behind everything: clip z just short of clip w, the far plane. At its own radius the
            // dome cut through the course whenever the model was set large or far (headset test 3).
            for (int i = 0; i < 4; ++i) g_matrices.sky[e][8 + i] = 0.99995 * g_matrices.sky[e][12 + i];
            for (int r = 0; r < 3; ++r)
                for (int k = 0; k < 3; ++k) g_matrices.turn[e][3 * r + k] = eye[4 * r + k];
            g_matrices.tangent[e][0] = 0.5 * (y.tanRight - y.tanLeft);
            g_matrices.tangent[e][1] = 0.5 * (y.tanUp - y.tanDown);
            // Driven: light, shadow and fog data are in the head's space, but an effect that rebuilds a
            // pixel's place from depth gets it in the eye's, half the eye distance to the side (181 game
            // units at the size of headset test 9). The lens row has an offset term; with the eye's
            // sideways place over the course's distance in it, the rebuilt place is the head's at that
            // distance and close to it around it.
            g_matrices.lensShift[e] = 0;
            if (driven && f.focus > 1.0) {
                double side = 0;
                for (int k = 0; k < 3; ++k) side += f.headRot[3 * k] * (y.pos[k] - mid[k]);
                g_matrices.lensShift[e] = side * f.unitsPerMetre / f.focus;
            }
            hud_matrix(f, y, g_camera.p, g_matrices.hud[e]);  // s12t
        }
        g_matrices.camera = g_camera.id;
        g_matrices.eyes = eyesId;
        g_matrices.valid = true;
    }
    s.tracked = true;
    s.old[0] = g_old[0];
    s.old[1] = g_old[1];
    s.driven = driven ? g_camera.frame.serial : 0;
    if (driven) {
        std::memcpy(s.gameCamera, g_camera.frame.gameCamera, sizeof s.gameCamera);
        std::memcpy(s.gameLens, g_camera.frame.gameLens, sizeof s.gameLens);
    }
    s.hud = driven ? g_camera.frame.hud : g_eyes.f.hud;
    std::memcpy(s.m, g_matrices.m, sizeof s.m);
    std::memcpy(s.hud_m, g_matrices.hud, sizeof s.hud_m);
    std::memcpy(s.sky_m, g_matrices.sky, sizeof s.sky_m);
    std::memcpy(s.turn, g_matrices.turn, sizeof s.turn);
    std::memcpy(s.tangent, g_matrices.tangent, sizeof s.tangent);
    std::memcpy(s.lensShift, g_matrices.lensShift, sizeof s.lensShift);
    std::memcpy(s.offset, g_matrices.offset, sizeof s.offset);
    return s;
}
}  // namespace

// s12r: the panel's matrix for each eye (what a layout draw's clip position is multiplied by).
bool ct_stereo_hud_matrices(double out[2][16]) {
    const Snapshot s = snapshot();
    if (!s.tracked || !s.hud) return false;
    std::memcpy(out, s.hud_m, sizeof s.hud_m);
    return true;
}

// s12t: the same panel matrix for one eye of a given frame (the frame that drew that eye's picture). False: no camera yet.
bool ct_stereo_hud_matrix_for(const CtVrFrame& f, int eye, double out[16]) {
    if (eye < 0 || eye > 1) return false;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (!g_camera.valid) return false;
    hud_matrix(f, f.eye[eye], g_camera.p, out);
    return true;
}

bool ct_stereo_frame_box(double lo[3], double hi[3], unsigned* seq) {
    std::lock_guard<std::mutex> lock(g_boxMutex);
    if (!g_boxValid) return false;
    std::memcpy(lo, g_boxLo, sizeof g_boxLo);
    std::memcpy(hi, g_boxHi, sizeof g_boxHi);
    if (seq) *seq = g_boxSeq;
    return true;
}

void ct_stereo_set_eyes(const CtVrFrame* frame) {
    {
        // a frame ends: its objects' places become the frame's box
        std::lock_guard<std::mutex> lock(g_boxMutex);
        if (g_boxCount >= 16) {
            static float axis[2048];
            // each axis by itself, every place counted once however many draws share it (a backdrop drawn in
            // many pieces at one far place took more than 2% of the draws in the F9 dump), 4% off each end
            for (int k = 0; k < 3; ++k) {
                for (unsigned i = 0; i < g_boxCount; ++i) axis[i] = std::round(g_boxPoints[i][k]);
                std::sort(axis, axis + g_boxCount);
                const unsigned distinct = unsigned(std::unique(axis, axis + g_boxCount) - axis);
                const unsigned cut = distinct / 25;
                g_boxLo[k] = axis[cut];
                g_boxHi[k] = axis[distinct - 1 - cut];
            }
            g_boxValid = true;
            ++g_boxSeq;
        }
        g_boxCount = 0;
    }
    std::lock_guard<std::mutex> lock(g_mutex);
    g_seenRun = g_cameraSeen == g_frameNo ? g_seenRun + 1 : 0;  // session 7h: seen in the frame that ends here
    ++g_frameNo;  // session 7e
    g_eyes.valid = frame != nullptr && frame->unitsPerMetre > 0;
    ++g_eyes.id;
    if (g_eyes.valid) g_eyes.f = *frame;
}

unsigned ct_stereo_take_tracked() { return g_tracked.exchange(0); }
void ct_stereo_set_paused(bool paused) { g_pausedNow.store(paused, std::memory_order_relaxed); }  // session 7i (game thread)
// s15b: ct_xr_host.cpp (our VR menu, the R3 comparison, the start log)
void ct_stereo_set_menu_open(bool open) { g_menuOpen.store(open, std::memory_order_relaxed); }
void ct_stereo_gone_new(bool on) { g_goneFrames.store(on ? (g_goneEnv < 5 ? g_goneEnv : 2) : 5); }
int ct_stereo_gone_frames() { return g_goneFrames.load(); }

void ct_stereo_set_lookup(CtVrLookup lookup) {
    std::lock_guard<std::mutex> lock(g_mutex);
    g_lookup = lookup;
}
unsigned ct_stereo_take_driven() { return g_driven.exchange(0); }

__attribute__((weak)) void ct_dump_frame(int frame);  // ct_uniform_dump.cpp: F7 also writes an aligned uniform dump
void ct_stereo_trace(int frame, const char* dir) {
    if (ct_dump_frame) ct_dump_frame(frame);
    std::lock_guard<std::mutex> tl(g_traceMutex);
    if (frame > 0) {
        static int burst = 0;
        if (frame == 1 && g_traceFile) {
            std::fclose(g_traceFile);
            g_traceFile = nullptr;
        }
        if (!g_traceFile) {
            const std::string path = std::string(dir && *dir ? dir : ".") + "/trace-" + std::to_string(++burst) + ".txt";
            g_traceFile = std::fopen(path.c_str(), "w");
            LOG("[ct stereo] frame trace %d: %s", burst, g_traceFile ? path.c_str() : "could not be opened");
        }
        if (g_traceFile) std::fprintf(g_traceFile, "frame %d\n", frame);
        g_traceSets = g_traceLoose = 0;
    } else if (g_traceFile) {
        std::fclose(g_traceFile);
        g_traceFile = nullptr;
    }
    g_traceFrame.store(frame > 0 && g_traceFile ? frame : 0, std::memory_order_relaxed);
}

// Effects that rebuild a pixel's place from the depth picture (session 4c, headset tests 23-24: one of
// Captain Toad's two shadows, the lamp's light, shadows "in the wrong focal plane"). Their vertex shader
// hands on a view ray (the lens row), their pixel shader multiplies it by the pixel's depth and compares
// the place with numbers the game worked out in the space of its camera. With the camera driven that
// space is the head's, but each eye draws its own depth picture, so the rebuilt place is in the eye's
// space, half the eye distance to the side: every such effect sat a little to the side, opposite ways in
// the two eyes, which reads as another depth. The numbers are moved into the eye's space here, exactly:
//   a place p (a light):                    p' = A p + b
//   a row r with r.xyz * place + r.w (view -> shadow map, view -> a decal's own space):
//                                           r'.xyz = A r.xyz,  r'.w = r.w - r'.xyz * b
// with x_eye = A x_head + b (Snapshot::turn, offset). Directions are left alone (A is the turn between the
// head and the eye, nothing or next to nothing). Which rows are which was read from each shader's text
// (uniform-dump-shaders.txt of headset test 24; build\ctcheck\s4). CT_VR_EYE_EFFECTS=0 switches it off.
std::atomic<unsigned long long> g_pixelSets{0};
namespace {
struct PixelRule { unsigned long long key; size_t size; unsigned rows, places; };  // bit k: row k of the set
const PixelRule kPixelRules[] = {
        {0xe063fcf0fd743fdbull, 128, 1u << 4 | 1u << 5 | 1u << 7, 0},           // round drop shadow (vertex 7bd32223)
        {0x8e9481bb18d8c869ull, 144, 1u << 4 | 1u << 5 | 1u << 7, 0},           // box drop shadow (vertex 7bd32223)
        {0x8ac796bd24ce5b3cull, 192, 1u << 4 | 1u << 5 | 1u << 7 | 1u << 8, 0}, // shadow map pass (vertex cc130573)
        {0x3c74bdd7c88ddceaull, 48, 0, 1u << 2},                                // point light (vertex f779384c)
        {0xbe9f1fbc0e5c8d81ull, 96, 0, 1u << 2},                                // Captain Toad's lamp (vertex 01e8c813)
};
bool pixel_rules_on() {
    static const bool on = [] { const char* e = std::getenv("CT_VR_EYE_EFFECTS"); return !(e && e[0] == '0'); }();
    return on;
}
}  // namespace
// The renderer gives a pixel stage no eye (offset 0) and lets the second eye reuse the first eye's numbers
// (draw.cpp; session 4c's first build therefore never reached ct_stereo_apply_pixel: its counter stayed 0
// in headset test 25). For the shaders of the table it asks here and then passes the eye on.
// Plan B (ct_vr.h): while the game draws an eye's picture itself, every draw is that eye's, whichever
// eye the renderer draws it as. The cameras of those draws are in the host's list as frames whose two
// eyes are both that eye (as in the F6 comparison capture), so their matrices only get the eye's lens;
// a matrix still made with the head's View gets that eye's offset, as before plan B.
static std::atomic<int> g_planbEye{-1};
void ct_stereo_planb_eye(int eye) {
    g_planbEye.store(eye, std::memory_order_relaxed);
    if (eye >= 0) g_planbSeen.store(g_frameNo.load(std::memory_order_relaxed), std::memory_order_relaxed);  // session 7f
}
int ct_stereo_planb_eye_now() { return g_planbEye.load(std::memory_order_relaxed); }  // ct_uniform_dump.cpp
// Session 6 diagnostic: CT_SKIP_SHADERS=<hex>[,<hex>...] drops every draw whose vertex or pixel shader key is listed
// (draw.cpp, render thread), to see whether a draw makes a fault. Delete switches the skip off and on; every switch
// and each key's first skipped draw are logged, and the 3-second count of skipped draws.
bool ct_skip_draw(unsigned long long vs, unsigned long long ps) {
    static const std::vector<unsigned long long> keys = [] {
        std::vector<unsigned long long> k;
        if (const char* e = std::getenv("CT_SKIP_SHADERS"))
            for (const char* p = e; *p;) {
                char* end = nullptr;
                const unsigned long long v = std::strtoull(p, &end, 16);
                if (end == p) break;
                k.push_back(v);
                p = *end ? end + 1 : end;
            }
        if (!k.empty()) LOG("[ct skip] CT_SKIP_SHADERS: %zu shader key(s); their draws are dropped (Delete switches this off and on)", k.size());
        return k;
    }();
    // s10a: the game's edge-smoothing pass (1280x720, about 4 draws a frame) makes soft glows around far
    // characters in VR (run s10a). Dropped in VR; both keys must match (the vertex shader is a generic quad).
    // CT_VR_EDGE_AA=1 keeps the pass.
    static const bool dropEdgeAa = [] {
        const char* vr = std::getenv("CT_VR");
        const char* e = std::getenv("CT_VR_EDGE_AA");
        const bool isVr = vr && vr[0] == '1', keep = e && e[0] == '1';
        if (isVr) LOG("[ct edgeaa] edge-smoothing pass (vertex 308ea5a18e405e2d, pixel c60208757deb8064): %s (CT_VR_EDGE_AA=1 keeps it)", keep ? "KEPT" : "DROPPED");
        return isVr && !keep;
    }();
    if (dropEdgeAa && vs == 0x308ea5a18e405e2dull && ps == 0xc60208757deb8064ull) {
        static bool told = false;
        if (!told) { told = true; LOG("[ct edgeaa] first edge-smoothing draw dropped"); }
        return true;
    }
    if (keys.empty()) return false;
    static bool on = true, wasDown = false;
    static std::chrono::steady_clock::time_point lastPoll{}, lastLog = std::chrono::steady_clock::now();
    static unsigned long long skipped = 0, seen = 0;
    const auto now = std::chrono::steady_clock::now();
#ifdef _WIN32
    if (now - lastPoll > std::chrono::milliseconds(30)) {
        lastPoll = now;
        const bool down = (GetAsyncKeyState(0x2E /* VK_DELETE */) & 0x8000) != 0;
        if (down && !wasDown) { on = !on; LOG("[ct skip] Delete: the listed shaders are now %s", on ? "SKIPPED" : "drawn as usual"); }
        wasDown = down;
    }
#endif
    if (now - lastLog > std::chrono::seconds(3)) {
        lastLog = now;
        if (seen) LOG("[ct skip] 3 s: %llu draws of the listed shaders, %llu skipped", seen, skipped);
        seen = skipped = 0;
    }
    for (size_t i = 0; i < keys.size(); ++i)
        if (keys[i] == vs || keys[i] == ps) {
            ++seen;
            static bool told[16] = {};
            if (i < 16 && !told[i]) { told[i] = true; LOG("[ct skip] first draw of %016llx (vertex %016llx, pixel %016llx)", keys[i], vs, ps); }
            if (on) ++skipped;
            return on;
        }
    return false;
}
// Session 6 diagnostic: CT_VR_PLANB_PURE=1 leaves every uniform of a plan B frame exactly as the game made it
// =2: the camera is still observed (camera blocks keep the renderer's eye-copy path), nothing is written
static int planb_pure() {
    static const int mode = [] {
        const char* e = std::getenv("CT_VR_PLANB_PURE");
        const int v = e && e[0] >= '0' && e[0] <= '3' ? e[0] - '0' : 3;  // default 3 (session 6: the fix)
        if (v == 1) LOG("[ct stereo] CT_VR_PLANB_PURE=1: in plan B frames no uniform is changed (no re-targeting, lens rows, sprite hiding, HUD panel or pixel rules)");
        if (v == 2) LOG("[ct stereo] CT_VR_PLANB_PURE=2: in plan B frames the camera is still observed (camera blocks keep their eye copy) but no uniform is changed");
        if (v == 3) LOG("[ct stereo] plan B frames: the camera is observed and the HUD moved onto its panel; nothing else is changed (session 6; CT_VR_PLANB_PURE=0 for the old behaviour)");
        if (v == 0) LOG("[ct stereo] CT_VR_PLANB_PURE=0: plan B frames get every change as before session 6 (lens rows, re-targeting, sprite hiding, HUD panel)");
        return v;
    }();
    return g_planbEye.load(std::memory_order_relaxed) >= 0 ? mode : 0;
}
static std::atomic<unsigned long long> g_pureSkipped{0};
static float planb_side(float eyeOffset) {
    const int e = g_planbEye.load(std::memory_order_relaxed);
    return e < 0 || eyeOffset == 0 ? eyeOffset : e ? std::fabs(eyeOffset) : -std::fabs(eyeOffset);
}

bool ct_stereo_pixel_eye(unsigned long long key) {
    if (!pixel_rules_on()) return false;
    for (const PixelRule& r : kPixelRules)
        if (r.key == key) return true;
    return false;
}
bool ct_stereo_apply_pixel(unsigned long long key, unsigned char* bytes, size_t size, float eyeOffset) {
    if (planb_pure()) return false;
    eyeOffset = planb_side(eyeOffset);
    const PixelRule* rule = nullptr;
    for (const PixelRule& r : kPixelRules)
        if (r.key == key && r.size == size) rule = &r;
    if (!rule || !pixel_rules_on()) return false;
    const Snapshot snap = snapshot();
    if (!snap.tracked || !snap.driven) return false;
    const int e2 = eyeOffset > 0 ? 1 : 0;
    const double* a = snap.turn[e2];
    const double* b = snap.offset[e2];
    for (unsigned k = 0; 16 * (k + 1) <= size; ++k) {
        const bool row = rule->rows >> k & 1u, place = rule->places >> k & 1u;
        if (!row && !place) continue;
        float r[4];
        std::memcpy(r, bytes + 16 * k, 16);
        if (!finite(r, 4)) continue;
        double v[3];
        for (int i = 0; i < 3; ++i) v[i] = a[3 * i] * r[0] + a[3 * i + 1] * r[1] + a[3 * i + 2] * r[2];
        if (place) {
            for (int i = 0; i < 3; ++i) r[i] = float(v[i] + b[i]);
        } else {
            for (int i = 0; i < 3; ++i) r[i] = float(v[i]);
            r[3] = float(double(r[3]) - (v[0] * b[0] + v[1] * b[1] + v[2] * b[2]));
        }
        std::memcpy(bytes + 16 * k, r, 16);
    }
    g_pixelSets.fetch_add(1, std::memory_order_relaxed);
    return true;
}

bool ct_stereo_active() {
    static const bool on = [] {
        const char* e = std::getenv("CT_STEREO");
        return !(e && e[0] == '0');
    }();
    return on;
}

// Whether a uniform block holds anything ct_stereo_apply would change (read in place).
bool ct_stereo_block_has_camera(const unsigned char* bytes, size_t size) {
    if (!bytes) return false;
    const Camera c = snapshot().c;
    if (!c.valid) return false;
    float x[16];
    int pos[4];
    for (size_t at = 0; at + 64 <= size; at += 16) {
        std::memcpy(x, bytes + at, 64);
        if (match_camera(c, x, pos)) return true;
    }
    return false;
}

// Observe the course camera in this vertex-uniform data, then (eyeOffset != 0) re-target every
// camera-derived matrix to the eye. Returns true when bytes changed.
bool ct_stereo_apply(unsigned char* bytes, size_t size, float eyeOffset, float /*convergence*/) {
    if (!bytes || size < 16) return false;
    const int pure = planb_pure();
    if (pure) {
        const unsigned long long n = g_pureSkipped.fetch_add(1, std::memory_order_relaxed) + 1;
        if ((n & 0x3FFFF) == 1) LOG("[ct stereo] plan B (mode %d): %llu uniform sets seen (mode 3: only HUD sets changed; 1, 2: none)", pure, n);
        if (pure == 1) return false;
        if (pure == 3) goto planb_hud_only;
        if (size >= 64) {  // mode 2: observe only
            static thread_local float obs[16384];
            const size_t k = size / 4 < 16384 ? size / 4 : 16384;
            std::memcpy(obs, bytes, k * 4);
            std::lock_guard<std::mutex> lock(g_mutex);
            observe_locked(obs, k);
        }
        return false;
    }
planb_hud_only:
    eyeOffset = planb_side(eyeOffset);
    const size_t n = size / 4;
    if (size >= 64) {
        // floats on a 4-byte boundary are copied to stay safe with any alignment of the buffer
        static thread_local float scratch[16384];
        const size_t m = n < 16384 ? n : 16384;
        std::memcpy(scratch, bytes, m * 4);
        std::lock_guard<std::mutex> lock(g_mutex);
        observe_locked(scratch, m);
    }
    if (eyeOffset == 0) {
        if (g_statsOn) { std::lock_guard<std::mutex> lock(g_mutex); ++g_stats.applyZero; }
        return false;
    }
    const Snapshot snap = snapshot();
    const Camera& c = snap.c;
    if (g_statsOn) { std::lock_guard<std::mutex> lock(g_mutex); ++g_stats.applyEye; }
    if (!c.valid) return false;
    const float e = eyeOffset * g_scale;
    const float convergence = g_convergence > 0 ? g_convergence : (c.distance > 1 ? c.distance : 1000.0f);
    bool changed = false, layout = false, lens = false;
    float first[12]{};  // the set's first three rows as the game sent them: an object's World in most sets
    if (size >= 112) std::memcpy(first, bytes, sizeof first);
    size_t firstCamera = size;
    float x[16];
    int pos[4];
    // Frame trace: one letter per matrix found (C camera, S sky, O an earlier camera, H layout, x rows only
    // the old loose camera test would have taken: written out as "not a camera"), L for a
    // lens row, G a hidden sprite; then every 4x4 nothing matched that still looks made with a camera
    // (one row a unit direction with a fourth number: clip w of a rigid World), written out in full.
    const bool trace = g_traceFrame.load(std::memory_order_relaxed) > 0;
    char letters[40];
    int letterCount = 0;
    float loose[2][16];
    size_t looseAt[2]{};
    int looseCount = 0;
    float miss[16];  // the first run of rows only the old, loose camera test would have taken
    size_t missAt = 0;
    bool missed = false;
    double skyGap = -1;
    float rows[3][3];  // rows shaped like a lens row: (across, up, 1 replaced / 0 kept)
    size_t rowAt[3]{};
    int rowCount = 0;
    const auto note = [&](char ch) { if (trace && letterCount < 39) letters[letterCount++] = ch; };
    const auto traceOut = [&] {
        if (!trace) return;
        std::lock_guard<std::mutex> tl(g_traceMutex);
        if (!g_traceFile) return;
        ++g_traceSets;
        letters[letterCount] = 0;
        std::fprintf(g_traceFile, "%c %zu cam %llu %s", eyeOffset > 0 ? 'R' : 'L', size, (unsigned long long)c.id, letterCount ? letters : "-");
        if (skyGap >= 0) std::fprintf(g_traceFile, " sky %.3f", skyGap);
        std::fprintf(g_traceFile, "\n");
        for (int q = 0; q < rowCount; ++q)
            std::fprintf(g_traceFile, " row at %zu: %.6g %.6g %s\n", rowAt[q], rows[q][0], rows[q][1], rows[q][2] > 0 ? "replaced" : "kept");
        for (int q = 0; q < looseCount; ++q) {
            if (g_traceLoose++ >= 400) break;
            std::fprintf(g_traceFile, " loose at %zu:", looseAt[q]);
            for (int i = 0; i < 16; ++i) std::fprintf(g_traceFile, " %.6g", loose[q][i]);
            std::fprintf(g_traceFile, "\n");
        }
        if (missed) {
            std::fprintf(g_traceFile, " not a camera at %zu:", missAt);
            for (int i = 0; i < 16; ++i) std::fprintf(g_traceFile, " %.6g", miss[i]);
            std::fprintf(g_traceFile, "\n");
        }
    };
    // Screen-space sprites (glare and lens-flare shapes; dump 1, shader e502cbbb: exactly three rows,
    // (width, height, aspect, 1) (., ., ., .) (x, y, ., 1), with x, y a place on the screen the game worked
    // out with its own camera). That place means nothing to a head-tracked eye, where they showed as a
    // bright spot and shapes that follow the head, so they are drawn with no size. CT_VR_SPRITES=1 keeps them.
    // The game's lens as two half-angle tangents, the row (tan across, -tan up, 0, 0). Shaders that rebuild
    // a pixel's place in front of the camera from the depth picture multiply the pixel's screen position
    // by it: Captain Toad's headlamp light, the glow quads of shaders 7bd32223 / f779384c (byte 64 of
    // their 80), the fog pass cc130573, and every shader that reads byte 320 of the camera's uniform
    // block (dump of headset test 4). Left as the game's lens, those effects landed somewhere else in the
    // eye's much wider picture: the bright yellow spot that came and went with the head's position.
    // The eye's own half angles go in; the host draws both eyes with one frustum, the same to either
    // side and up and down (ct_xr_host.cpp), so half angles describe it fully.
    const bool hudOnly = planb_pure() == 3;  // session 6: plan B frames: only the HUD panel is written
    bool planbSeen = false;  // a current-camera matrix recognised in a plan B frame (tags the frame's driven camera)
    if (!hudOnly && snap.tracked && c.p0 > 0 && c.p1 > 0) {
        const int e2 = eyeOffset > 0 ? 1 : 0;
        for (size_t at = 0; at + 16 <= size; at += 16) {
            float r[4];
            std::memcpy(r, bytes + at, 16);
            if (r[2] != 0 || r[3] != 0 || !(r[0] > 0) || !(r[1] < 0)) continue;
            const bool current = std::fabs(r[0] * c.p0 - 1.0f) <= 2e-3f && std::fabs(r[1] * c.p1 + 1.0f) <= 2e-3f;
            const bool own = snap.gameLens[0] > 0 && std::fabs(r[0] * snap.gameLens[0] - 1.0) <= 2e-3 &&
                             std::fabs(r[1] * snap.gameLens[1] + 1.0) <= 2e-3;
            if (trace && rowCount < 3 && r[0] > 0.02f && r[0] < 50.0f && r[1] < -0.02f && r[1] > -50.0f) {
                rows[rowCount][0] = r[0];
                rows[rowCount][1] = r[1];
                rows[rowCount][2] = current || own ? 1.0f : 0.0f;
                rowAt[rowCount++] = at;
            }
            if (!current && !own) continue;
            r[0] = float(snap.tangent[e2][0]);
            r[1] = float(-snap.tangent[e2][1]);
            // The row's third number as a sideways offset for the eye (lensShift) is off: it was meant to
            // put rebuilt positions back in the head's space, but some shaders use it when they look the
            // finished picture up on the screen (effects around a moving Captain Toad), and it showed
            // objects a second time beside themselves, to opposite sides in the two eyes (headset tests
            // 14-16; it came in with the build of test 14). CT_VR_LENS_SHIFT=1 turns it on for experiments.
            static const bool shift = [] { const char* e = std::getenv("CT_VR_LENS_SHIFT"); return e && e[0] == '1'; }();
            if (shift) r[2] = float(snap.lensShift[e2]);
            std::memcpy(bytes + at, r, 12);
            lens = true;
            note('L');
        }
        if (lens) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) LOG("[ct stereo] depth-reading effects given the headset's lens");
        }
    }
    static const bool keepSprites = [] { const char* e = std::getenv("CT_VR_SPRITES"); return e && e[0] == '1'; }();
    if (!hudOnly && snap.tracked && !keepSprites && size == 48) {
        float s[12];
        std::memcpy(s, bytes, 48);
        if (finite(s, 12) && s[3] == 1.0f && s[11] == 1.0f && s[2] > 1.3f && s[2] < 4.0f && std::fabs(s[0]) <= 1.0f &&
            std::fabs(s[1]) <= 1.0f && (s[0] != 0 || s[1] != 0)) {
            s[0] = s[1] = 0;
            std::memcpy(bytes, s, 8);
            note('G');
            traceOut();
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) LOG("[ct stereo] screen-space glare sprites hidden");
            return true;
        }
    }
    for (size_t at = 0; at + 64 <= size; at += 16) {
        std::memcpy(x, bytes + at, 64);
        bool nearMiss = false;
        if (!match_camera(c, x, pos, &nearMiss)) {
            if (nearMiss) {
                g_nearMisses.fetch_add(1, std::memory_order_relaxed);
                if (trace && !missed) {
                    missed = true;
                    missAt = at;
                    std::memcpy(miss, x, 64);
                }
                note('x');
            }
            const Old* late = nullptr;
            for (const Old& o : snap.old)
                if (snap.tracked && !late && o.valid && match_camera(o, x, pos)) late = &o;
            if (late && !hudOnly) {
                // made with an earlier frame's camera: that camera's eye matrix
                const int e2 = eyeOffset > 0 ? 1 : 0;
                double in[16];
                for (int k = 0; k < 4; ++k)
                    for (int j = 0; j < 4; ++j) in[4 * k + j] = x[4 * pos[k] + j];
                double origin = 0;
                for (int r = 0; r < 3; ++r) {
                    double t = 0;
                    for (int i = 0; i < 4; ++i) t += late->pinv[4 * r + i] * in[4 * i + 3];
                    t -= late->gameCamera[r];
                    origin += t * t;
                }
                const double reach = 0.5 + 0.002 * late->distance;
                const double* m = origin < reach * reach ? late->sky[e2] : late->m[e2];
                for (int k = 0; k < 4; ++k)
                    for (int j = 0; j < 4; ++j) {
                        double v = 0;
                        for (int i = 0; i < 4; ++i) v += m[4 * k + i] * in[4 * i + j];
                        x[4 * pos[k] + j] = float(v);
                    }
                std::memcpy(bytes + at, x, 64);
                changed = true;
                g_lateMatches.fetch_add(1, std::memory_order_relaxed);
                note('O');
                at += 48;
                continue;
            }
            if (snap.tracked && snap.hud && layout_matrix(x)) {
                // a layout draw: onto the panel in the room
                const double* m = snap.hud_m[eyeOffset > 0 ? 1 : 0];
                float out[16];
                for (int k = 0; k < 4; ++k)
                    for (int j = 0; j < 4; ++j) {
                        double v = 0;
                        for (int i = 0; i < 4; ++i) v += m[4 * k + i] * x[4 * i + j];
                        out[4 * k + j] = float(v);
                    }
                std::memcpy(bytes + at, out, 64);
                layout = true;
                note('H');
                at += 48;
            } else if (trace && looseCount < 2 && finite(x, 16)) {
                for (int r = 0; r < 4; ++r) {
                    const float* w = x + 4 * r;
                    if (std::fabs(len3(w) - 1.0f) < 0.02f && std::fabs(w[3]) > 1.0f) {
                        std::memcpy(loose[looseCount], x, 64);
                        looseAt[looseCount++] = at;
                        note('?');
                        break;
                    }
                }
            }
            continue;
        }
        if (hudOnly) {  // a camera matrix in a plan B frame: the game drew it for this eye already
            note('c');
            planbSeen = true;
            if (at < firstCamera) firstCamera = at;
            at += 48;
            continue;
        }
        if (snap.tracked) {
            // the headset's eye (eye 0, the left one, has the negative offset): every row changes
            const double* m = snap.m[eyeOffset > 0 ? 1 : 0];
            double in[16];
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j) in[4 * k + j] = x[4 * pos[k] + j];
            // where the draw's own origin is, seen from the game camera (the last column of View * World
            // = P^-1 * X): at the camera itself for what the game centres on it
            double origin = 0;
            for (int r = 0; r < 3; ++r) {
                double t = 0;
                for (int i = 0; i < 4; ++i) t += c.pinv[4 * r + i] * in[4 * i + 3];
                t -= snap.gameCamera[r];  // a driven View: the game's own camera is somewhere else
                origin += t * t;
            }
            const double reach = 0.5 + 0.002 * c.distance;
            if (origin < reach * reach) m = snap.sky_m[eyeOffset > 0 ? 1 : 0];
            note(origin < reach * reach ? 'S' : 'C');
            if (at < firstCamera) firstCamera = at;
            if (trace && origin < 1e4 * reach * reach && (skyGap < 0 || origin < skyGap * skyGap)) skyGap = std::sqrt(origin);
            for (int k = 0; k < 4; ++k)
                for (int j = 0; j < 4; ++j) {
                    double v = 0;
                    for (int i = 0; i < 4; ++i) v += m[4 * k + i] * in[4 * i + j];
                    x[4 * pos[k] + j] = float(v);
                }
            std::memcpy(bytes + at, x, 64);
            changed = true;
            at += 48;
            continue;
        }
        const int r0 = pos[0], r3 = pos[3];
        const float k = e * c.p0 / convergence;
        float* row0 = x + 4 * r0;
        for (int j = 0; j < 4; ++j) row0[j] += k * x[4 * r3 + j];
        row0[3] -= e * c.p0;
        std::memcpy(bytes + at + 16 * r0, row0, 16);  // only row 0 changes
        changed = true;
        at += 48;
    }
    if (changed && g_statsOn) { std::lock_guard<std::mutex> lock(g_mutex); ++g_stats.applyChanged; }
    traceOut();
    if ((changed || planbSeen) && snap.tracked && !(eyeOffset > 0) && size >= 112 && firstCamera >= 48 && firstCamera < size && finite(first, 12)) {
        // rows at right angles to each other with a place beside them: an object's World
        const float* r0 = first; const float* r1 = first + 4; const float* r2 = first + 8;
        const float l0 = len3(r0), l1 = len3(r1), l2 = len3(r2);
        const auto dot = [](const float* a, const float* b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; };
        if (l0 > 1e-3f && l1 > 1e-3f && l2 > 1e-3f && std::fabs(dot(r0, r1)) < 0.02f * l0 * l1 && std::fabs(dot(r0, r2)) < 0.02f * l0 * l2 &&
            std::fabs(dot(r1, r2)) < 0.02f * l1 * l2 && std::fabs(r0[3]) < 1e5f && std::fabs(r1[3]) < 1e5f && std::fabs(r2[3]) < 1e5f) {
            // not the camera's own View, which starts the camera's uniform block (View = P^-1 * ViewProj)
            bool isView = true;
            for (int r = 0; r < 3 && isView; ++r)
                for (int j = 0; j < 4 && isView; ++j) {
                    double v = 0;
                    for (int i = 0; i < 4; ++i) v += c.pinv[4 * r + i] * double(c.vp[4 * i + j]);
                    isView = std::fabs(v - double(first[4 * r + j])) <= 1e-3 * (1.0 + std::fabs(v));
                }
            std::lock_guard<std::mutex> lock(g_boxMutex);
            if (!isView && g_boxCount < 2048) {
                g_boxPoints[g_boxCount][0] = r0[3];
                g_boxPoints[g_boxCount][1] = r1[3];
                g_boxPoints[g_boxCount][2] = r2[3];
                ++g_boxCount;
            }
        }
    }
    // session 7k: in a pause the frame has only layout draws; placed on the panel they make it a tracked frame
    const bool pauseLayout = layout && g_pausedNow.load(std::memory_order_relaxed);
    if ((changed || planbSeen || pauseLayout) && snap.tracked) {
        g_tracked.fetch_add(1, std::memory_order_relaxed);
        if (snap.driven) {
            g_driven.store(snap.driven, std::memory_order_relaxed);
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true)) LOG("[ct stereo] the game's camera is the player's head: eyes offset from it");
        }
        if (!g_loggedTracked.exchange(true)) LOG("[ct stereo] head-tracked eye matrices applied");
        return true;
    }
    if (layout) {
        static std::atomic<bool> logged{false};
        if (!logged.exchange(true)) LOG("[ct stereo] layout draws (HUD, menus) placed on the panel in the room");
        return true;
    }
    if (lens) return true;
    if (changed && !g_loggedApply.exchange(true)) {
        LOG("[ct stereo] eye matrices applied (eye offset %.1f units, zero parallax at %.0f units)", e, convergence);
    }
    return changed;
}

// Each draw's eye decision (gfx/vulkan/draw.cpp, where cameraEye is set); reports every 3 seconds.
struct PlanbSize { uint32_t w = 0, h = 0; unsigned long long n[3][2] = {}; };
static PlanbSize g_planbSizes[14];  // g_mutex
void ct_stereo_note_draw(uint32_t width, uint32_t height, int mode, unsigned layoutDepth, int eye, float cameraEye) {
    if (!g_statsOn) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    ++g_stats.draws[eye ? 1 : 0];
    if (cameraEye == 0) {
        if (mode == 0) ++g_stats.zeroOff;
        else if (layoutDepth) { ++g_stats.zeroLayout; g_stats.layoutTargetW = width; g_stats.layoutTargetH = height; }
        else { ++g_stats.zeroTarget; g_stats.zeroTargetW = width; g_stats.zeroTargetH = height; }
    }
    {
        // plan B (session 5): the sizes of the targets drawn into, by the eye being drawn (0 none, 1 left, 2 right),
        // with and without an eye offset: which of an eye's draws count as the screen's
        const int who = g_planbEye.load(std::memory_order_relaxed) + 1;
        if (who >= 0 && who < 3) {
            PlanbSize* slot = nullptr;
            for (PlanbSize& q : g_planbSizes)
                if ((q.w == width && q.h == height) || !q.w) { slot = &q; break; }
            if (slot) {
                slot->w = width;
                slot->h = height;
                ++slot->n[who][cameraEye != 0 ? 1 : 0];
            }
        }
    }
    const auto now = std::chrono::steady_clock::now();
    if (g_lastReport.time_since_epoch().count() == 0) g_lastReport = now;
    if (now - g_lastReport < std::chrono::seconds(3) || g_reports >= 40) return;
    g_lastReport = now;
    ++g_reports;
    const Stats& s = g_stats;
    LOG("[ct stereo] 3 s: draws eye0 %llu eye1 %llu; no eye offset: stereo off %llu, layout %llu (last %ux%u), "
        "not a screen target %llu (last %ux%u); uniform packs: mono %llu, per eye %llu, changed %llu; camera changes %llu; matrices from an earlier frame's camera %llu; "
        "look-alike rows the camera test turned away %llu; depth-reading effects moved to the eye %llu",
        (unsigned long long)s.draws[0], (unsigned long long)s.draws[1], (unsigned long long)s.zeroOff,
        (unsigned long long)s.zeroLayout, s.layoutTargetW, s.layoutTargetH, (unsigned long long)s.zeroTarget,
        s.zeroTargetW, s.zeroTargetH, (unsigned long long)s.applyZero, (unsigned long long)s.applyEye,
        (unsigned long long)s.applyChanged, (unsigned long long)s.cameraChanges,
        g_lateMatches.exchange(0, std::memory_order_relaxed), g_nearMisses.exchange(0, std::memory_order_relaxed), g_pixelSets.exchange(0, std::memory_order_relaxed));
    g_stats = Stats{};
    if (g_planbSizes[0].w) {
        char text[1400];
        int at = 0;
        for (const PlanbSize& q : g_planbSizes)
            if (q.w && at < int(sizeof text) - 120)
                at += std::snprintf(text + at, sizeof text - at, " %ux%u: none %llu/%llu, left %llu/%llu, right %llu/%llu;", q.w, q.h,
                                    q.n[0][1], q.n[0][0], q.n[1][1], q.n[1][0], q.n[2][1], q.n[2][0]);
        LOG("[ct stereo] plan B, draws by target size and eye being drawn (with an eye offset / without):%s", text);
        for (PlanbSize& q : g_planbSizes) q = PlanbSize{};
    }
}
