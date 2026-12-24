// Captain Toad VR diagnostic: dump the vertex-shader uniform data of every draw for a short burst, to
// find how the game hands its camera (view / projection matrices) to the GPU. The pinned reference's
// stereo mode looks for a GX2 row-major perspective matrix (gfx/stereo_projection.h camera_projection)
// and found none in Captain Toad's courses, so the layout has to be read from real frames.
//
// Off unless CT_DUMP_UNIFORMS is set (any value). Then F9 (Windows) or CT_DUMP_UNIFORMS_AFTER=<seconds>
// starts one capture: the next CT_DUMP_UNIFORMS_COUNT records (default 8000) or 2 seconds, whichever
// comes first. Each press of F9 after a capture starts a new one. Output goes to CT_DUMP_DIR (default
// local-reports): uniform-dump-<n>.bin and uniform-dump-shaders.txt (vertex shader GLSL when the
// renderer kept it, e.g. with WWHD_VK_SHADER_SOURCE_VERIFY=1). The files hold numbers and shader text
// generated from the player's own game: keep them local.
//
// Record layout (little-endian): "CTU1", u32 kind (0 = packed support/register uniforms, 1..16 =
// uniform block index + 1), u64 shader key, u64 pipeline id, u32 guest address of the block (0 for
// kind 0), u32 PA_CL_VPORT_XSCALE bits, u32 PA_CL_VPORT_YSCALE bits, u32 sequence number, u32 byte count,
// then the bytes as the renderer uploads them.
// Session 6: with CT_DUMP_UNIFORMS set, F7 (the 120-frame burst, ct_xr_host.cpp) also starts a capture of
// all its frames (no record or time limit) with marker records (byte count 0): kind 0xFF, address = the
// burst's frame number (as in trace-N.txt and the pictures); kind 0xFE, address = plan B eye + 1 (0 none,
// 1 left, 2 right) whenever the eye being drawn changes. Analyser: tools\s6\dumpframes.py (not part of the source).
// Built only into the full reference runtime (CT_EXTRA_SOURCES); draw.cpp calls it through a weak
// declaration, so builds without this file are unchanged.
#include "runtime.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_set>
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace {
using clock_type = std::chrono::steady_clock;
std::mutex g_mutex;
FILE* g_file = nullptr;
uint32_t g_written = 0, g_limit = 8000, g_capture = 0;
clock_type::time_point g_started, g_lastPoll, g_enabledAt;
std::unordered_set<uint64_t> g_sourcesWritten;
bool g_initialised = false, g_autoDone = false, g_keyWasDown = false;
double g_after = -1;
bool g_burst = false;  // the capture follows an F7 burst (session 6)
int g_lastEye = -2;
std::string g_dir = "local-reports";

bool enabled() {
    static const bool on = std::getenv("CT_DUMP_UNIFORMS") != nullptr;
    return on;
}

void init_locked() {
    if (g_initialised) return;
    g_initialised = true;
    if (const char* d = std::getenv("CT_DUMP_DIR"); d && *d) g_dir = d;
    if (const char* n = std::getenv("CT_DUMP_UNIFORMS_COUNT"); n && *n) g_limit = (uint32_t)std::strtoul(n, nullptr, 10);
    if (const char* a = std::getenv("CT_DUMP_UNIFORMS_AFTER"); a && *a) g_after = std::atof(a);
    g_enabledAt = g_lastPoll = clock_type::now();
    LOG("[ct dump] uniform dump armed: press F9 in the game window to capture (output in %s)", g_dir.c_str());
}

bool trigger_locked(clock_type::time_point now) {
    if (g_after >= 0 && !g_autoDone && std::chrono::duration<double>(now - g_enabledAt).count() >= g_after) {
        g_autoDone = true;
        return true;
    }
#ifdef _WIN32
    if (now - g_lastPoll < std::chrono::milliseconds(30)) return false;
    g_lastPoll = now;
    const bool down = (GetAsyncKeyState(VK_F9) & 0x8000) != 0;
    const bool pressed = down && !g_keyWasDown;
    g_keyWasDown = down;
    return pressed;
#else
    return false;
#endif
}

void start_locked(clock_type::time_point now) {
    ++g_capture;
    const std::string path = g_dir + "/uniform-dump-" + std::to_string(g_capture) + ".bin";
    g_file = std::fopen(path.c_str(), "wb");
    g_written = 0;
    g_started = now;
    if (g_file) LOG("[ct dump] capture %u started: %s", g_capture, path.c_str());
    else LOG("[ct dump] cannot write %s", path.c_str());
}

void stop_locked() {
    if (!g_file) return;
    std::fclose(g_file);
    g_file = nullptr;
    LOG("[ct dump] capture %u finished: %u records", g_capture, g_written);
}

// Camera probe: with each capture, find where the game itself keeps the camera's View matrix. The
// course's View arrives in uniform block 1 (View at byte 0, ViewProj at byte 96, little-endian as the
// GPU wants them); the game's own copies are big-endian in its heap. Each place found is logged with the
// numbers around it (the camera's position, target and lens should sit nearby), so the game's camera can
// be driven from the headset later instead of correcting its picture afterwards.
bool g_probePending = false;
float be_float(const uint8_t* p) {
    const uint32_t v = (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | p[3];
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}
void probe_camera(const uint8_t* block, size_t size) {
#ifdef _WIN32
    if (size < 160) return;
    float v[12], vp3[4];
    std::memcpy(v, block, 48);
    std::memcpy(vp3, block + 96 + 48, 16);
    for (int r = 0; r < 3; ++r) {
        const float len = v[4 * r] * v[4 * r] + v[4 * r + 1] * v[4 * r + 1] + v[4 * r + 2] * v[4 * r + 2];
        if (!(len > 0.96f && len < 1.04f)) return;
    }
    for (int i = 0; i < 3; ++i)
        if (!(vp3[i] + v[8 + i] < 1e-3f && vp3[i] + v[8 + i] > -1e-3f)) return;  // ViewProj row 3 = -View row 2
    g_probePending = false;
    uint8_t key[48];
    for (int i = 0; i < 12; ++i) {
        uint32_t w;
        std::memcpy(&w, &v[i], 4);
        key[4 * i] = uint8_t(w >> 24); key[4 * i + 1] = uint8_t(w >> 16); key[4 * i + 2] = uint8_t(w >> 8); key[4 * i + 3] = uint8_t(w);
    }
    LOG("[ct camera] View: (%.4f %.4f %.4f %.2f) (%.4f %.4f %.4f %.2f) (%.4f %.4f %.4f %.2f); looking for it in the game's memory",
        v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11]);
    int found = 0;
    uint64_t scanned = 0;
    const uint8_t* at = mem::ptr(mem::kMem2Start);
    const uint8_t* const end = mem::ptr(mem::kMem2End - 4);
    while (at < end + 4 && found < 24) {
        MEMORY_BASIC_INFORMATION info{};
        if (!VirtualQuery(at, &info, sizeof info)) break;
        const uint8_t* regionEnd = static_cast<const uint8_t*>(info.BaseAddress) + info.RegionSize;
        if (regionEnd > end + 4) regionEnd = end + 4;
        const bool readable = info.State == MEM_COMMIT && !(info.Protect & (PAGE_NOACCESS | PAGE_GUARD)) &&
                              (info.Protect & (PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE));
        if (readable) {
            scanned += uint64_t(regionEnd - at);
            for (const uint8_t* p = at; p + 48 <= regionEnd && found < 24; p += 4) {
                if (std::memcmp(p, key, 16) || std::memcmp(p + 16, key + 16, 32)) continue;
                ++found;
                const uint32_t ea = mem::guest(p);
                char text[1400];
                int n = std::snprintf(text, sizeof text, "[ct camera] copy %d at %08X; 16 numbers before:", found, ea);
                const bool before = p - 64 >= at, after = p + 48 + 128 <= regionEnd;
                for (int i = -16; before && i < 0; ++i) n += std::snprintf(text + n, sizeof text - n, " %.5g", be_float(p + 4 * i));
                n += std::snprintf(text + n, sizeof text - n, "; 32 after:");
                for (int i = 12; after && i < 44; ++i) n += std::snprintf(text + n, sizeof text - n, " %.5g", be_float(p + 4 * i));
                LOG("%s", text);
                p += 44;
            }
        }
        at = regionEnd;
    }
    LOG("[ct camera] %d cop%s found in %llu MB of game memory", found, found == 1 ? "y" : "ies", (unsigned long long)(scanned >> 20));
#else
    (void)block;
    (void)size;
#endif
}

void put32(uint32_t v) { std::fwrite(&v, 4, 1, g_file); }
void put64(uint64_t v) { std::fwrite(&v, 8, 1, g_file); }
void marker_locked(uint32_t kind, uint32_t value) {
    std::fwrite("CTU1", 4, 1, g_file);
    put32(kind);
    put64(0);
    put64(0);
    put32(value);
    put32(0);
    put32(0);
    put32(g_written);
    put32(0);
}
}  // namespace
__attribute__((weak)) int ct_stereo_planb_eye_now();  // ct_stereo.cpp
// Render thread, at each frame boundary of an F7 burst (ct_stereo_trace): frame 1 starts a capture, 0 ends it.
void ct_dump_frame(int frame) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    init_locked();
    if (frame <= 0) {
        if (g_burst) { stop_locked(); g_burst = false; }
        return;
    }
    if (frame == 1 || !g_file) {
        if (g_file) stop_locked();
        start_locked(clock_type::now());
        g_burst = g_file != nullptr;
        g_lastEye = -2;
        if (g_burst) LOG("[ct dump] this capture follows the F7 burst: every frame, with frame and eye markers");
    }
    if (g_file) marker_locked(0xFF, uint32_t(frame));
}

void ct_dump_vertex_uniforms(uint64_t shaderKey, uint64_t pipelineId, uint32_t kind, uint32_t addr,
                             uint32_t vpXScaleBits, uint32_t vpYScaleBits, const void* bytes, size_t size,
                             const std::string& source) {
    if (!enabled()) return;
    std::lock_guard<std::mutex> lock(g_mutex);
    init_locked();
    const auto now = clock_type::now();
    if (!g_file) {
        if (!trigger_locked(now)) return;
        start_locked(now);
        if (!g_file) return;
        g_probePending = true;
    }
    if (g_probePending && kind == 2 && addr && bytes) probe_camera(static_cast<const uint8_t*>(bytes), size);
    if (!g_burst && (g_written >= g_limit || now - g_started > std::chrono::seconds(2))) {
        stop_locked();
        return;
    }
    if (g_burst) {
        const int e = ct_stereo_planb_eye_now ? ct_stereo_planb_eye_now() : -1;
        if (e != g_lastEye) { g_lastEye = e; marker_locked(0xFE, uint32_t(e + 1)); }
    }
    std::fwrite("CTU1", 4, 1, g_file);
    put32(kind);
    put64(shaderKey);
    put64(pipelineId);
    put32(addr);
    put32(vpXScaleBits);
    put32(vpYScaleBits);
    put32(g_written);
    const uint32_t n = bytes ? (uint32_t)size : 0;
    put32(n);
    if (n) std::fwrite(bytes, 1, n, g_file);
    ++g_written;
    if (!source.empty() && g_sourcesWritten.insert(shaderKey).second) {
        const std::string path = g_dir + "/uniform-dump-shaders.txt";
        if (FILE* t = std::fopen(path.c_str(), "ab")) {
            std::fprintf(t, "==== shader %016llx pipeline %016llx\n%s\n", (unsigned long long)shaderKey,
                         (unsigned long long)pipelineId, source.c_str());
            std::fclose(t);
        }
    }
}
