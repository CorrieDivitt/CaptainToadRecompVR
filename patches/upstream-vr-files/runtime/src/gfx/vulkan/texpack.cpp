// s14r: texture replacement at upload time (texpack.h). The worker thread only ever sees an id, a path and file bytes:
// it never touches a Surface. Everything that touches Surfaces or Vulkan runs on the render thread.
#include "deferred_dispatch.h"
#include "backend.h"
#include "stereo.h"
#include "texpack.h"
#include "runtime.h"
#include "render_prof.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
namespace gfxvk {
bool g_texpack_use = false;
namespace {
namespace fs = std::filesystem;
constexpr uint64_t kFrameBytes = 8ull << 20;   // finished reads uploaded per frame (always at least one)
constexpr uint64_t kMaxFile = 256ull << 20;    // a bigger file is rejected unread
constexpr uint32_t kMaxDim = 16384;
constexpr size_t kDataOffset = 4 + 124 + 20;   // 'DDS ', DDS_HEADER, DDS_HEADER_DXT10

using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
std::string path_str(const fs::path& p) { try { return p.string(); } catch (...) { return "?"; } }

struct Entry { fs::path path; uint32_t w = 0, h = 0, mips = 0, fmt = 0, crc = 0; };
std::string name_of(uint32_t w, uint32_t h, uint32_t mips, uint32_t fmt, uint32_t crc) {
    char b[80];
    snprintf(b, sizeof b, "%ux%u_m%u_%x_%08x", w, h, mips, fmt, crc);
    return b;
}
// the size + format part of a key: what is known before the crc is taken
uint32_t sig_of(uint32_t w, uint32_t h, uint32_t mips, uint32_t fmt) {
    uint32_t v[4] = {w, h, mips, fmt}, x = 2166136261u;
    for (uint32_t a : v) for (int i = 0; i < 4; ++i) { x ^= (a >> (i * 8)) & 0xFF; x *= 16777619u; }
    return x;
}
uint64_t key_of(uint32_t w, uint32_t h, uint32_t mips, uint32_t fmt, uint32_t crc) {
    return (uint64_t(crc) << 32) | sig_of(w, h, mips, fmt);
}
uint32_t crc32_of(const uint8_t* p, size_t n) {  // zlib's crc32
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) { uint32_t c = i; for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1; t[i] = c; }
        return t;
    }();
    uint32_t c = 0xFFFFFFFFu;
    for (size_t i = 0; i < n; ++i) c = table[(c ^ p[i]) & 0xFF] ^ (c >> 8);
    return ~c;
}

struct Config {
    std::atomic<int> state{0};  // 0 not read yet, 1 off (hooks return at once), 2 on
    std::mutex initMutex;
    fs::path folder;
    uint64_t budget = 1024ull << 20;
    bool log = false;
    std::unordered_map<uint64_t, Entry> entries;
    std::unordered_set<uint32_t> sigs;
    std::atomic<bool> requested{true};
    size_t files = 0, rejectedFiles = 0;
} C;

// strict number parse: 1..8 digits of the base, nothing else
bool parse_uint(const std::string& s, int base, uint32_t& out) {
    if (s.empty() || s.size() > 8) return false;
    uint64_t v = 0;
    for (char ch : s) {
        int d = ch >= '0' && ch <= '9' ? ch - '0' : ch >= 'a' && ch <= 'f' ? ch - 'a' + 10 : ch >= 'A' && ch <= 'F' ? ch - 'A' + 10 : 99;
        if (d >= base) return false;
        v = v * base + uint64_t(d);
    }
    out = uint32_t(v);
    return true;
}
// <w>x<h>_m<mips>_<fmt hex>_<crc 8 hex>
bool parse_name(const std::string& stem, Entry& e) {
    std::vector<std::string> p;
    size_t from = 0;
    for (;;) {
        size_t u = stem.find('_', from);
        p.push_back(stem.substr(from, u == std::string::npos ? std::string::npos : u - from));
        if (u == std::string::npos) break;
        from = u + 1;
    }
    if (p.size() != 4) return false;
    size_t x = p[0].find('x');
    if (x == std::string::npos || p[1].size() < 2 || p[1][0] != 'm' || p[3].size() != 8) return false;
    return parse_uint(p[0].substr(0, x), 10, e.w) && parse_uint(p[0].substr(x + 1), 10, e.h) && parse_uint(p[1].substr(1), 10, e.mips) &&
           parse_uint(p[2], 16, e.fmt) && parse_uint(p[3], 16, e.crc) && e.w >= 1 && e.h >= 1 && e.w <= kMaxDim && e.h <= kMaxDim &&
           e.mips >= 1 && e.mips <= 15 && e.fmt <= 0xFFFF;
}

// the BC formats a replacement may use, with the Vulkan format of the original it must equal
struct DxgiFormat { uint32_t dxgi, blockBytes; VkFormat vk; };
const DxgiFormat kFormats[] = {
    {71, 8, VK_FORMAT_BC1_RGBA_UNORM_BLOCK}, {72, 8, VK_FORMAT_BC1_RGBA_SRGB_BLOCK},
    {74, 16, VK_FORMAT_BC2_UNORM_BLOCK},     {75, 16, VK_FORMAT_BC2_SRGB_BLOCK},
    {77, 16, VK_FORMAT_BC3_UNORM_BLOCK},     {78, 16, VK_FORMAT_BC3_SRGB_BLOCK},
    {80, 8, VK_FORMAT_BC4_UNORM_BLOCK},      {81, 8, VK_FORMAT_BC4_SNORM_BLOCK},
    {83, 16, VK_FORMAT_BC5_UNORM_BLOCK},     {84, 16, VK_FORMAT_BC5_SNORM_BLOCK},
};
const DxgiFormat* find_format(uint32_t dxgi) {
    for (const auto& f : kFormats) if (f.dxgi == dxgi) return &f;
    return nullptr;
}
uint64_t level_bytes(uint32_t w, uint32_t h, uint32_t level, uint32_t blockBytes) {
    const uint64_t lw = std::max(w >> level, 1u), lh = std::max(h >> level, 1u);
    return ((lw + 3) / 4) * ((lh + 3) / 4) * blockBytes;
}

// ---------------------------------------------------------------- worker thread
struct Job { uint64_t id = 0; fs::path path; };
struct Result {
    uint64_t id = 0;
    bool ok = false;
    std::string reason, file;
    std::vector<uint8_t> data;  // the whole file; level data from kDataOffset on
    uint32_t w = 0, h = 0, mips = 0, dxgi = 0;
    double ms = 0;
};
struct Worker {
    std::mutex m;
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::deque<Result> done;
    bool started = false, failed = false;
};
Worker* W = new Worker;  // never destroyed: the thread is detached and may outlive static destruction

uint32_t rd32(const std::vector<uint8_t>& f, size_t off) { uint32_t v; memcpy(&v, f.data() + off, 4); return v; }  // little-endian hosts
// the file's contents are untrusted: every field is range-checked, the size must match exactly. "" = fine
std::string parse_dds(const std::vector<uint8_t>& f, Result& r) {
    if (f.size() < kDataOffset) return "file too small for a DX10 DDS header";
    if (memcmp(f.data(), "DDS ", 4) != 0) return "not a DDS file";
    if (rd32(f, 4) != 124) return "bad DDS header size";
    const uint32_t flags = rd32(f, 8), h = rd32(f, 12), w = rd32(f, 16), mips = (flags & 0x20000) ? rd32(f, 28) : 1;
    if ((flags & 0x6) != 0x6) return "DDS header lacks width/height";
    if (rd32(f, 76) != 32 || !(rd32(f, 80) & 0x4) || memcmp(f.data() + 84, "DX10", 4) != 0) return "not a DX10 DDS (FourCC DX10 missing)";
    if (rd32(f, 112) & (0x200 | 0x200000)) return "cube map or volume DDS";
    if (w < 1 || h < 1 || w > kMaxDim || h > kMaxDim) return "picture size out of range";
    if (mips < 1 || mips > 15) return "mip count out of range";
    const uint32_t dxgi = rd32(f, 128), dimension = rd32(f, 132), misc = rd32(f, 136), array = rd32(f, 140);
    const DxgiFormat* fmt = find_format(dxgi);
    if (!fmt) return "DXGI format " + std::to_string(dxgi) + " is not BC1-BC5";
    if (dimension != 3 || (misc & 4) || array != 1) return "not a single 2D texture";
    uint64_t total = 0;
    for (uint32_t l = 0; l < mips; ++l) total += level_bytes(w, h, l, fmt->blockBytes);
    if (f.size() != kDataOffset + total) return "file size " + std::to_string(f.size()) + " does not match the header (" + std::to_string(kDataOffset + total) + ")";
    r.w = w; r.h = h; r.mips = mips; r.dxgi = dxgi;
    return "";
}
void worker_main() {
    for (;;) {
        Job j;
        {
            std::unique_lock<std::mutex> lock(W->m);
            W->cv.wait(lock, [] { return !W->jobs.empty(); });
            j = std::move(W->jobs.front());
            W->jobs.pop_front();
        }
        Result r;
        r.id = j.id;
        r.file = path_str(j.path.filename());
        const auto t0 = Clock::now();
        try {
            std::ifstream in(j.path, std::ios::binary | std::ios::ate);
            if (!in) r.reason = "cannot open";
            else {
                const std::streamoff size = in.tellg();
                if (size < 0 || uint64_t(size) > kMaxFile) r.reason = "file larger than 256 MiB";
                else {
                    r.data.resize(size_t(size));
                    in.seekg(0);
                    if (!in.read(reinterpret_cast<char*>(r.data.data()), size)) r.reason = "read error";
                    else { r.reason = parse_dds(r.data, r); r.ok = r.reason.empty(); }
                }
            }
        } catch (const std::exception& e) { r.ok = false; r.reason = std::string("exception: ") + e.what(); }
        catch (...) { r.ok = false; r.reason = "exception"; }
        if (!r.ok) r.data.clear();
        r.ms = ms_since(t0);
        std::lock_guard<std::mutex> lock(W->m);
        W->done.push_back(std::move(r));
    }
}
// false: no worker could be started (the job is not queued)
bool enqueue(uint64_t id, const fs::path& path) {
    std::lock_guard<std::mutex> lock(W->m);
    if (W->failed) return false;
    if (!W->started) {
        try { std::thread(worker_main).detach(); W->started = true; }
        catch (...) { W->failed = true; return false; }
    }
    W->jobs.push_back({id, path});
    W->cv.notify_one();
    return true;
}

// ---------------------------------------------------------------- render thread state
struct Pending { Surface* s = nullptr; uint64_t key = 0, hash = 0; };
struct State {
    std::unordered_map<uint64_t, Pending> pending;  // by job id
    std::vector<Surface*> held;                     // surfaces that own a replacement
    std::deque<Result> ready;                       // finished reads not yet uploaded
    std::unordered_set<uint64_t> missed, hitLogged;
    uint64_t nextId = 1;
    uint64_t hits = 0, misses = 0, rejects = 0, evicted = 0, dropped = 0;
    bool evictLogged = false;
} S;

uint64_t held_bytes() {
    uint64_t n = 0;
    for (Surface* s : S.held) if (s->replacement) n += uint64_t(s->replacement->allocationBytes);
    return n;
}
// the replacement's image goes through the renderer's deferred destruction (the GPU may still be using it)
void drop_replacement(Surface* s) {
    auto it = std::find(S.held.begin(), S.held.end(), s);
    if (it == S.held.end()) {
        // a plain copy of a surface (draw.cpp keeps copies of render targets) shares the pointer but owns nothing
        s->replacement.reset();
        return;
    }
    S.held.erase(it);
    if (s->replacement) {
        destroy_surface_image(s->replacement.get());
        s->replacement.reset();
    }
    ++g_surface_epoch;  // sampled views change
}
void forget_pending(Surface* s) {
    for (auto it = S.pending.begin(); it != S.pending.end();) it = it->second.s == s ? S.pending.erase(it) : std::next(it);
}
void log_totals(const char* what) {
    LOG("[ct texpack] %s: %zu replacements (%.1f MiB), hits %llu, misses %llu, rejects %llu, evicted %llu, dropped on re-upload %llu",
        what, S.held.size(), double(held_bytes()) / (1024.0 * 1024.0), (unsigned long long)S.hits, (unsigned long long)S.misses,
        (unsigned long long)S.rejects, (unsigned long long)S.evicted, (unsigned long long)S.dropped);
}

void init() {
    std::lock_guard<std::mutex> lock(C.initMutex);
    if (C.state.load() != 0) return;
    const char* folder = std::getenv("CT_VR_TEXPACK");
    if (!folder || !*folder) { C.state = 1; return; }
    if (const char* e = std::getenv("CT_VR_TEXPACK_ON")) C.requested = std::strcmp(e, "0") != 0;
    if (const char* e = std::getenv("CT_VR_TEXPACK_MB")) {
        const long mb = std::strtol(e, nullptr, 10);
        if (mb > 0 && mb <= (1l << 20)) C.budget = uint64_t(mb) << 20;
    }
    if (const char* e = std::getenv("CT_VR_TEXPACK_LOG")) C.log = std::strcmp(e, "0") != 0;
    C.folder = fs::path(folder);
    std::error_code ec;
    if (!fs::is_directory(C.folder, ec)) {
        LOG("[ct texpack] folder %s: not a folder, the pack stays off", folder);
        C.state = 1;
        return;
    }
    fs::recursive_directory_iterator it(C.folder, fs::directory_options::skip_permission_denied, ec), end;
    for (; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_regular_file(e2)) continue;
        const fs::path& p = it->path();
        std::string ext = path_str(p.extension());
        for (char& c : ext) c = char(std::tolower((unsigned char)c));
        if (ext != ".dds") continue;
        Entry e;
        e.path = p;
        if (!parse_name(path_str(p.stem()), e)) {
            ++C.rejectedFiles;
            LOG("[ct texpack] reject %s: the name is not <w>x<h>_m<mips>_<format hex>_<crc32 8 hex>.dds", path_str(p.filename()).c_str());
            continue;
        }
        const uint64_t key = key_of(e.w, e.h, e.mips, e.fmt, e.crc);
        if (!C.entries.emplace(key, e).second) {
            ++C.rejectedFiles;
            LOG("[ct texpack] reject %s: the same key is already taken by another file", path_str(p.filename()).c_str());
            continue;
        }
        C.sigs.insert(sig_of(e.w, e.h, e.mips, e.fmt));
    }
    C.files = C.entries.size();
    LOG("[ct texpack] %s, %zu files (%zu rejected), switch %s, budget %llu MiB%s", path_str(C.folder).c_str(), C.files, C.rejectedFiles,
        C.requested.load() ? "on" : "off", (unsigned long long)(C.budget >> 20), C.log ? ", logging misses" : "");
    C.state = C.files ? 2 : 1;
}
// true: a pack with files is configured
inline bool active() {
    int s = C.state.load(std::memory_order_acquire);
    if (s == 0) { init(); s = C.state.load(std::memory_order_acquire); }
    return s == 2;
}

// Upload one finished read as a replacement of s. Returns the bytes uploaded (0 = not attached).
uint64_t attach(Result& r) {
    auto found = S.pending.find(r.id);
    if (found == S.pending.end()) return 0;  // the surface was released meanwhile
    const Pending p = found->second;
    S.pending.erase(found);
    Surface* s = p.s;
    auto reject = [&](const std::string& why) -> uint64_t {
        ++S.rejects;
        LOG("[ct texpack] reject %s: %s", r.file.c_str(), why.c_str());
        return 0;
    };
    if (!r.ok) return reject(r.reason);
    // still the surface, and the content, the read was asked for?
    if (s->packKey != p.key || s->contentHash != p.hash || !s->image || s->gpuWritten || s->replacement) return 0;
    const DxgiFormat* fmt = find_format(r.dxgi);
    if (!fmt || fmt->vk != s->fmt.pixel) return reject("the DDS format differs from the original's");
    if (r.w < s->width || r.h < s->height || uint64_t(r.w) * s->height != uint64_t(r.h) * s->width)
        return reject("size " + std::to_string(r.w) + "x" + std::to_string(r.h) + " is smaller than the original's or has another aspect ratio");
    if (r.w > R.properties.limits.maxImageDimension2D || r.h > R.properties.limits.maxImageDimension2D) return reject("larger than the device's image limit");
    uint32_t full = 1;
    for (uint32_t d = std::max(r.w, r.h); d > 1; d >>= 1) ++full;
    if (r.mips != full) return reject("needs the full mip chain (" + std::to_string(full) + " levels), has " + std::to_string(r.mips));
    const size_t bytes = r.data.size() - kDataOffset;
    if (bytes > C.budget) return reject("larger than CT_VR_TEXPACK_MB");
    const auto t0 = Clock::now();
    RendererCommands renderer;  // the upload belongs to the renderer's stream, whichever eye is selected
    auto rep = std::make_shared<Surface>();
    rep->width = r.w; rep->height = r.h; rep->slices = 1; rep->mips = r.mips;
    rep->dim = s->dim; rep->format = s->format; rep->fmt = s->fmt; rep->isDepth = false;
    rep->gpuWritten = false; rep->dirty = false;
    try {
        create_surface_image(rep.get(), false);
        end_encoder();
        transition_image(rep.get(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        std::vector<VkBufferImageCopy> copies;
        uint64_t offset = 0;
        for (uint32_t l = 0; l < r.mips; ++l) {
            VkBufferImageCopy c{};
            c.bufferOffset = offset;
            c.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1};
            c.imageExtent = {std::max(r.w >> l, 1u), std::max(r.h >> l, 1u), 1};
            copies.push_back(c);
            offset += level_bytes(r.w, r.h, l, fmt->blockBytes);
        }
        Buffer staging = create_buffer(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if (!staging.mapped) { defer_buffer(staging); throw std::runtime_error("staging buffer is not mapped"); }
        memcpy(staging.mapped, r.data.data() + kDataOffset, bytes);
        rprof::add_upload(rprof::kUpTexture, bytes);
        record::vkCmdCopyBufferToImage(command_buffer(), staging.buffer, rep->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(copies.size()), copies.data());
        defer_buffer(staging);
        transition_image(rep.get(), VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
    } catch (const std::exception& e) {
        destroy_surface_image(rep.get());
        return reject(std::string("upload failed: ") + e.what());
    } catch (...) {
        destroy_surface_image(rep.get());
        return reject("upload failed");
    }
    s->replacement = rep;
    S.held.push_back(s);
    ++S.hits;
    ++g_surface_epoch;  // sampled views change
    if (S.hitLogged.insert(p.key).second)
        LOG("[ct texpack] hit %s %ux%u -> %ux%u, %.2f MiB, read %.1f ms, upload %.1f ms", name_of(s->width, s->height, s->mips, s->format, uint32_t(p.key >> 32)).c_str(),
            s->width, s->height, r.w, r.h, double(bytes) / (1024.0 * 1024.0), r.ms, ms_since(t0));
    return bytes;
}
}  // namespace

void texpack_uploaded(Surface* s, uint32_t guestAddr, uint32_t guestBytes) {
    if (!active()) return;
    // new content: the old replacement shows the old picture. Drop it (deferred: the GPU may still sample it) and ask again.
    if (s->replacement || s->packKey) {
        if (s->replacement) ++S.dropped;
        forget_pending(s);
        drop_replacement(s);
        s->packKey = 0;
    }
    if (!s->image || s->gpuWritten || s->bcDecoded || !s->fmt.compressed || s->mips < 2 || s->slices != 1 || s->arrayLayers != 1 ||
        s->imageType != VK_IMAGE_TYPE_2D || s->viewType != VK_IMAGE_VIEW_TYPE_2D)
        return;
    // first the size and format; the crc only for textures the pack has a size for (all of them with CT_VR_TEXPACK_LOG)
    if (!C.log && !C.sigs.count(sig_of(s->width, s->height, s->mips, s->format))) return;
    if (!guestBytes) return;
    const uint32_t crc = crc32_of(mem::ptr(guestAddr), guestBytes);
    const uint64_t key = key_of(s->width, s->height, s->mips, s->format, crc);
    auto it = C.entries.find(key);
    if (it == C.entries.end() || it->second.w != s->width || it->second.h != s->height || it->second.mips != s->mips ||
        it->second.fmt != s->format || it->second.crc != crc) {
        if (C.log && S.missed.insert(key).second) {
            ++S.misses;
            LOG("[ct texpack] miss %s", name_of(s->width, s->height, s->mips, s->format, crc).c_str());
        }
        return;
    }
    const uint64_t id = S.nextId++;
    if (!enqueue(id, it->second.path)) return;
    s->packKey = key;
    S.pending[id] = {s, key, s->contentHash};
}

void texpack_released(Surface* s) {
    if (!s || (!s->packKey && !s->replacement)) return;
    if (C.state.load(std::memory_order_acquire) != 2) return;
    forget_pending(s);
    drop_replacement(s);
    s->packKey = 0;
}

void texpack_frame() {
    if (!active()) return;
    const bool want = C.requested.load();
    if (want != g_texpack_use) {
        g_texpack_use = want;
        ++g_surface_epoch;  // every texture's view changes
        log_totals(want ? "switch on" : "switch off");
    }
    {
        std::lock_guard<std::mutex> lock(W->m);
        while (!W->done.empty()) { S.ready.push_back(std::move(W->done.front())); W->done.pop_front(); }
    }
    if (S.ready.empty() || stereoEye != 0) return;  // (a second-eye frame state: next frame)
    uint64_t spent = 0;
    while (!S.ready.empty() && (spent == 0 || spent < kFrameBytes)) {
        Result r = std::move(S.ready.front());
        S.ready.pop_front();
        spent += attach(r);
    }
    // over budget: the replacements whose texture was checked longest ago go first
    uint64_t total = held_bytes();
    while (total > C.budget && !S.held.empty()) {
        auto oldest = std::min_element(S.held.begin(), S.held.end(), [](Surface* a, Surface* b) { return a->lastCheckedFrame < b->lastCheckedFrame; });
        Surface* s = *oldest;
        const uint64_t bytes = s->replacement ? uint64_t(s->replacement->allocationBytes) : 0;
        drop_replacement(s);
        s->packKey = 0;
        ++S.evicted;
        total = bytes > total ? 0 : total - bytes;
        if (!S.evictLogged) { S.evictLogged = true; LOG("[ct texpack] over the budget of %llu MiB: the oldest replacements are dropped (counted in the totals)", (unsigned long long)(C.budget >> 20)); }
    }
}

void ct_set_texpack(bool on) {
    active();  // reads the environment first, so that it does not override this
    C.requested.store(on);
}
bool ct_texpack_on() {
    active();
    return C.requested.load();
}
bool ct_texpack_present() { return active(); }
}  // namespace gfxvk
