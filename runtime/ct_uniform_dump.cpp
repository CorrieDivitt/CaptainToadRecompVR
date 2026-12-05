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
// Built only into the full reference runtime (CT_EXTRA_SOURCES); draw.cpp calls it through a weak
// declaration, so builds without this file are unchanged.
#include "runtime.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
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

void put32(uint32_t v) { std::fwrite(&v, 4, 1, g_file); }
void put64(uint64_t v) { std::fwrite(&v, 8, 1, g_file); }
}  // namespace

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
    }
    if (g_written >= g_limit || now - g_started > std::chrono::seconds(2)) {
        stop_locked();
        return;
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
