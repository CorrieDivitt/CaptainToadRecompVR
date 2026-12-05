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
//      (p0 = P[0][0]; derivation in the VR handoff). The headset version (phase 4, later) uses the same
//      detection with a full 4x4 P_eye * V_eye * ViewProj^-1.
//
// Captain Toad's world is large next to the reference's eye distance (the course camera sits a few
// thousand units away), so the eye offset is scaled (CT_STEREO_SCALE, default 40) and the zero-parallax
// distance defaults to the camera's distance from the world origin (CT_STEREO_CONVERGENCE overrides it).
// CT_STEREO=0 switches this off and leaves the reference's own detector in charge. While it is on, the log
// gets a line per distinct camera and a 3-second summary of the eye decisions (CT_STEREO_STATS=0: none).
// Called through weak declarations from gfx/vulkan/shaders.cpp and draw.cpp (tools/runtime_patches/
// graphics.py), so builds without this file are unchanged. Built only into the full reference runtime.
#include "runtime.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <mutex>

namespace {
struct Camera {
    bool valid = false;
    float vp[16]{};
    double inv[16]{};
    float p0 = 0, p1 = 0, distance = 0;
};
std::mutex g_mutex;
Camera g_camera;
bool g_loggedCamera = false;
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
            if (!(p0 > 0) || p1 / p0 < 1.2f || p1 / p0 > 4.0f) continue;  // the course camera is wide; the light's is square
            if (g_camera.valid && !std::memcmp(g_camera.vp, vp, sizeof g_camera.vp)) return;
            Camera c;
            std::memcpy(c.vp, vp, sizeof c.vp);
            if (!invert4(c.vp, c.inv)) continue;
            c.p0 = p0;
            c.p1 = p1;
            c.distance = std::sqrt(v[3] * v[3] + v[7] * v[7] + v[11] * v[11]);
            c.valid = true;
            g_camera = c;
            ++g_stats.cameraChanges;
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
// against row 3 (p0 and p1 times the World scale; row 1 is the longer one at 16:9). r0/r3: the
// stored positions of rows 0 and 3.
bool match_camera(const Camera& c, const float* x, int& r0, int& r3) {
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
            bool ok = true;
            for (int j = 0; j < 4 && ok; ++j) {
                double v = a * x[4 * i2 + j] + b * w[j];
                if (!standard) {
                    v = 0;
                    for (int i = 0; i < 4; ++i) v += c.inv[12 + i] * x[4 * i + j];
                }
                ok = std::fabs(v - (j == 3 ? 1.0 : 0.0)) <= 2e-3;
            }
            if (!ok) continue;
            int rest[2], n = 0;
            for (int i = 0; i < 4; ++i)
                if (i != i2 && i != i3) rest[n++] = i;
            // lengths against row 3: row 0 is p0 long, row 1 p1 (the course camera's lens, 16:9)
            const double q0 = len3(x + 4 * rest[0]) / wl, q1 = len3(x + 4 * rest[1]) / wl;
            const double d00 = std::fabs(std::log(q0 / c.p0)), d11 = std::fabs(std::log(q1 / c.p1));
            const double d01 = std::fabs(std::log(q0 / c.p1)), d10 = std::fabs(std::log(q1 / c.p0));
            // the better fit must be clearly better: a World that stretches x and y differently changes
            // both lengths (dump 3: 7bd32223 stretches y about 9x), so no fixed tolerance
            if (d00 + d11 + 0.2 < d01 + d10) r0 = rest[0];
            else if (d01 + d10 + 0.2 < d00 + d11) r0 = rest[1];
            else return false;  // ambiguous: leave it alone
            r3 = i3;
            return true;
        }
    }
    return false;
}

Camera snapshot() {
    std::lock_guard<std::mutex> lock(g_mutex);
    return g_camera;
}
}  // namespace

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
    const Camera c = snapshot();
    if (!c.valid) return false;
    float x[16];
    int r0, r3;
    for (size_t at = 0; at + 64 <= size; at += 16) {
        std::memcpy(x, bytes + at, 64);
        if (match_camera(c, x, r0, r3)) return true;
    }
    return false;
}

// Observe the course camera in this vertex-uniform data, then (eyeOffset != 0) re-target every
// camera-derived matrix to the eye. Returns true when bytes changed.
bool ct_stereo_apply(unsigned char* bytes, size_t size, float eyeOffset, float /*convergence*/) {
    if (!bytes || size < 64) return false;
    const size_t n = size / 4;
    {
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
    const Camera c = snapshot();
    if (g_statsOn) { std::lock_guard<std::mutex> lock(g_mutex); ++g_stats.applyEye; }
    if (!c.valid) return false;
    const float e = eyeOffset * g_scale;
    const float convergence = g_convergence > 0 ? g_convergence : (c.distance > 1 ? c.distance : 1000.0f);
    bool changed = false;
    float x[16];
    int r0, r3;
    for (size_t at = 0; at + 64 <= size; at += 16) {
        std::memcpy(x, bytes + at, 64);
        if (!match_camera(c, x, r0, r3)) continue;
        const float k = e * c.p0 / convergence;
        float* row0 = x + 4 * r0;
        for (int j = 0; j < 4; ++j) row0[j] += k * x[4 * r3 + j];
        row0[3] -= e * c.p0;
        std::memcpy(bytes + at + 16 * r0, row0, 16);  // only row 0 changes
        changed = true;
        at += 48;
    }
    if (changed && g_statsOn) { std::lock_guard<std::mutex> lock(g_mutex); ++g_stats.applyChanged; }
    if (changed && !g_loggedApply.exchange(true)) {
        LOG("[ct stereo] eye matrices applied (eye offset %.1f units, zero parallax at %.0f units)", e, convergence);
    }
    return changed;
}

// Each draw's eye decision (gfx/vulkan/draw.cpp, where cameraEye is set); reports every 3 seconds.
void ct_stereo_note_draw(uint32_t width, uint32_t height, int mode, unsigned layoutDepth, int eye, float cameraEye) {
    if (!g_statsOn) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    ++g_stats.draws[eye ? 1 : 0];
    if (cameraEye == 0) {
        if (mode == 0) ++g_stats.zeroOff;
        else if (layoutDepth) { ++g_stats.zeroLayout; g_stats.layoutTargetW = width; g_stats.layoutTargetH = height; }
        else { ++g_stats.zeroTarget; g_stats.zeroTargetW = width; g_stats.zeroTargetH = height; }
    }
    const auto now = std::chrono::steady_clock::now();
    if (g_lastReport.time_since_epoch().count() == 0) g_lastReport = now;
    if (now - g_lastReport < std::chrono::seconds(3) || g_reports >= 40) return;
    g_lastReport = now;
    ++g_reports;
    const Stats& s = g_stats;
    LOG("[ct stereo] 3 s: draws eye0 %llu eye1 %llu; no eye offset: stereo off %llu, layout %llu (last %ux%u), "
        "not a screen target %llu (last %ux%u); uniform packs: mono %llu, per eye %llu, changed %llu; camera changes %llu",
        (unsigned long long)s.draws[0], (unsigned long long)s.draws[1], (unsigned long long)s.zeroOff,
        (unsigned long long)s.zeroLayout, s.layoutTargetW, s.layoutTargetH, (unsigned long long)s.zeroTarget,
        s.zeroTargetW, s.zeroTargetH, (unsigned long long)s.applyZero, (unsigned long long)s.applyEye,
        (unsigned long long)s.applyChanged, (unsigned long long)s.cameraChanges);
    g_stats = Stats{};
}
