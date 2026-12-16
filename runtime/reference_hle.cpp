// Captain Toad imports that the reference runtime does not export. Behavior follows Cemu
// (MPL-2.0): padscore.cpp, coreinit_Misc.cpp, snd_user.cpp, mic.cpp and nn_nfp.cpp.
// Built only into the full reference runtime (tools/patch_runtime.py, CT_EXTRA_SOURCES).
#include "runtime.h"
#include "overlay/overlay.h"  // s14i: is_open (the VR menu parks the game's main thread)
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

// ---------------------------------------------------------------- padscore
// The reference input layer has no Wii Remote pointer (DPD); enabling it changes no host state.
HLE(padscore, KPADEnableDPD) { LOG("[ct-pad] KPADEnableDPD(%d): no pointer input", (int32_t)arg(c, 0)); }
HLE(padscore, KPADDisableDPD) {}

// ---------------------------------------------------------------- coreinit
HLE(coreinit, COSWarn) {
    // (moduleId, format, ...): the format string alone; arguments are not expanded.
    LOG("[COSWarn-%d] %s", (int32_t)arg(c, 0), arg(c, 1) ? mem::read_cstr(arg(c, 1)).c_str() : "");
}
HLE(coreinit, OSCoherencyBarrier) {}  // host memory is coherent

// ---------------------------------------------------------------- snd_core / snd_user
HLE(snd_core, AXSetPpcLoadLimit) { ret(c, 0); }
// (device, deviceIndex, volume 0x8000 = 1.0): the reference mixer has no device master volume yet.
HLE(snd_core, AXSetDeviceVolume) {
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true))
        LOG("[ct-ax] AXSetDeviceVolume(%u, %u, %04X) accepted; host output volume unchanged", arg(c, 0), arg(c, 1), arg(c, 2) & 0xFFFF);
    ret(c, 0);
}
namespace {
std::atomic<uint32_t> fx_alloc{0}, fx_free{0};
}
HLE(snd_user, AXFXSetHooks) { fx_alloc = arg(c, 0); fx_free = arg(c, 1); }
HLE(snd_user, AXFXGetHooks) {
    if (arg(c, 0)) st32(arg(c, 0), fx_alloc);
    if (arg(c, 1)) st32(arg(c, 1), fx_free);
}

// ---------------------------------------------------------------- nn_save
// Other titles' saves (Captain Toad looks for Super Mario 3D World, unique id 0x145D) are not
// installed: lookups report FS_STATUS_NOT_FOUND (-6) as Cemu does for an absent save.
constexpr uint32_t kFsNotFound = uint32_t(-6);
HLE(nn_save, SAVEGetStatOtherNormalApplication) {
    LOG("[ct-save] no save of title 00050000%08X: %s", (arg(c, 2) << 8) | 0x10000000u, arg(c, 4) ? mem::read_cstr(arg(c, 4)).c_str() : "");
    ret(c, kFsNotFound);
}
HLE(nn_save, SAVEOpenFileOtherNormalApplication) { ret(c, kFsNotFound); }
// (client, block, accountSlot, u64* freeSize, errHandling): a fixed 1 GiB of save space
HLE(nn_save, SAVEGetFreeSpaceSize) {
    if (arg(c, 3)) { st32(arg(c, 3), 0); st32(arg(c, 3) + 4, 0x40000000u); }
    ret(c, 0);
}

// ---------------------------------------------------------------- mic
// No GamePad microphone is connected: MICInit reports NOT_CONNECTED (-8) and returns -1.
HLE(mic, MICInit) {
    if (arg(c, 3)) st32(arg(c, 3), uint32_t(-8));
    ret(c, uint32_t(-1));
}

// ---------------------------------------------------------------- erreula
// Captain Toad finds these through OSDynLoad_FindExport. Cemu registers none of them: its lookup
// hands out an unsupported-import stub that returns without doing anything. The reference error
// viewer is never drawn and has one layout, so the version and the appear sound change nothing.
HLE(erreula, ErrEulaSetVersion__3RplFi) { LOG("[ct-erreula] ErrEulaSetVersion(%d): one viewer layout", (int32_t)arg(c, 0)); }
HLE(erreula, ErrEulaPlayAppearSE__3RplFb) {}
// (url or title argument, length): leaving the game for another application is not supported.
HLE(erreula, ErrEulaJump__3RplFPCcUi) {
    fatal("[ct-stop] erreula.ErrEulaJump(%s, %u): jumping to another application is not supported",
          arg(c, 0) ? mem::read_cstr(arg(c, 0)).c_str() : "", arg(c, 1));
}

// ---------------------------------------------------------------- nn_nfp (amiibo)
// The reader initializes and searches. s14i: a tap queued from the VR menu (ct_nfp_tap) makes the game
// believe a figure was held on the reader. The sequence runs inside GetNfpState, on the game's reader
// thread (0241EB94, polls every 10 ms): state 3 + activate event (the thread then calls GetTagInfo, MountRom,
// GetNfpRomInfo), after CT_VR_AMIIBO_MS state 4 + deactivate event, and the game's own StartDetection (0241E598,
// state 4 with its "removed" byte set) returns the state to 2. The periodic Stop + Start (state 2 for 300 polls)
// never happens while a tag is present: the game resets that counter whenever the state is not 2.
namespace {
constexpr uint32_t kNfpSuccess = 27u << 20;  // BUILD_NN_RESULT(SUCCESS, NN_NFP, 0)
constexpr uint32_t kNfpNoTag = 0xC0A01000u;  // failure (sign bit set): the game's wrappers only test the sign bit
std::atomic<bool> nfp_initialized{false}, nfp_detecting{false};
void init_auto_event(Cpu* c, uint32_t event) {
    static auto os_init_event = hle_find("coreinit", "OSInitEvent");
    if (!os_init_event) fatal("[ct-stop] OSInitEvent is unavailable for nn_nfp");
    Cpu call = *c;
    call.r[3] = event; call.r[4] = 0; call.r[5] = 1;  // not signaled, auto reset
    os_init_event(&call);
}
void signal_event(Cpu* c, uint32_t event) {  // the runtime's own OSSignalEvent, on this thread's context
    static auto os_signal_event = hle_find("coreinit", "OSSignalEvent");
    if (!os_signal_event) fatal("[ct-stop] OSSignalEvent is unavailable for nn_nfp");
    if (!event) return;
    Cpu call = *c;
    call.r[3] = event;
    os_signal_event(&call);
}
bool amiibo_on() {  // CT_VR_AMIIBO=0: off
    static const bool on = [] { const char* e = std::getenv("CT_VR_AMIIBO"); return !(e && e[0] == '0'); }();
    return on;
}
int amiibo_hold_ms() {  // CT_VR_AMIIBO_MS, 50..10000, default 500
    static const int ms = [] {
        const char* e = std::getenv("CT_VR_AMIIBO_MS");
        const long v = e && *e ? std::atol(e) : 500;
        return int(v < 50 ? 50 : v > 10000 ? 10000 : v);
    }();
    return ms;
}
bool amiibo_fixed_uid() { const char* e = std::getenv("CT_VR_AMIIBO_UID"); return e && !std::strcmp(e, "fixed"); }
void amiibo_log(const char* fmt, ...) __attribute__((format(printf, 1, 2)));
void amiibo_log(const char* fmt, ...) {  // capped at 60 lines
    static std::atomic<int> n{0};
    const int k = ++n;
    if (k > 60) return;
    char body[256];
    va_list ap;
    va_start(ap, fmt);
    std::vsnprintf(body, sizeof body, fmt, ap);
    va_end(ap);
    LOG("[ct amiibo] %s%s", body, k == 60 ? " (log limit reached)" : "");
}
using Clock = std::chrono::steady_clock;
struct NfpTap {
    std::mutex m;
    uint32_t actEv = 0, deactEv = 0;  // the game's OSEvent addresses
    int req = 0;                      // queued by the host UI thread: 1 Toad, 2 other
    bool closedSet = false;           // the menu has closed since the request
    Clock::time_point closedAt;
    int phase = 0;                    // 0 none, 1 tag present (state 3), 2 tag removed (state 4)
    int kind = 0;
    uint8_t uid[7] = {};
    Clock::time_point t0;
    uint64_t rng = 0;
};
NfpTap& tp() { static NfpTap t; return t; }
void make_uid(NfpTap& t, int kind) {  // plainly invented values: 7F 'C' 'T' ...
    static const uint8_t toad[7] = {0x7F, 0x43, 0x54, 0x54, 0x4F, 0x41, 0x44};   // "..CTTOAD"
    static const uint8_t other[7] = {0x7F, 0x43, 0x54, 0x4F, 0x54, 0x48, 0x52};  // "..CTOTHR"
    if (kind == 1) { std::memcpy(t.uid, toad, 7); return; }
    std::memcpy(t.uid, other, 7);
    if (amiibo_fixed_uid()) return;
    if (!t.rng) t.rng = uint64_t(Clock::now().time_since_epoch().count()) * 0x9E3779B97F4A7C15ull | 1;
    for (int i = 3; i < 7; ++i) {  // xorshift64: four random-looking bytes
        t.rng ^= t.rng << 13; t.rng ^= t.rng >> 7; t.rng ^= t.rng << 17;
        t.uid[i] = uint8_t(t.rng >> 24);
    }
}
// Tag removed: phase 2, deactivate event (caller signals it outside the lock). Lock held.
uint32_t end_tag_locked(NfpTap& t) {
    t.phase = 2;
    amiibo_log("tag removed (kind %d)", t.kind);
    return t.deactEv;
}
void zero_guest(uint32_t a, uint32_t n) { for (uint32_t i = 0; i < n; ++i) st8(a + i, 0); }
}
// Host API (any thread). Declared in ct_xr_host.cpp.
bool ct_nfp_enabled() { return amiibo_on(); }
bool ct_nfp_detecting() {
    if (!amiibo_on() || !nfp_initialized.load() || !nfp_detecting.load()) return false;
    NfpTap& t = tp();
    std::lock_guard<std::mutex> lk(t.m);
    return t.actEv && t.deactEv;
}
// kind 1 = Toad, 2 = other. False: not accepted (off, or the last tap is still running).
bool ct_nfp_tap(int kind) {
    if (!amiibo_on() || (kind != 1 && kind != 2)) return false;
    NfpTap& t = tp();
    std::lock_guard<std::mutex> lk(t.m);
    if (t.req || t.phase) { amiibo_log("tap %d ignored: the last tap is still running", kind); return false; }
    t.req = kind;
    t.closedSet = false;
    amiibo_log("request queued (%s)", kind == 1 ? "Toad" : "other");
    return true;
}
// ct_xr_menu_pause: the menu has just closed. The 3 s for the game to be detecting start now.
void ct_nfp_menu_closed() {
    NfpTap& t = tp();
    std::lock_guard<std::mutex> lk(t.m);
    if (t.req) { t.closedSet = true; t.closedAt = Clock::now(); }
}
HLE(nn_nfp, Initialize__Q2_2nn3nfpFv) {
    nfp_initialized = true; nfp_detecting = false;
    { NfpTap& t = tp(); std::lock_guard<std::mutex> lk(t.m); t.req = 0; t.phase = 0; t.closedSet = false; }
    ret(c, 0);
}
HLE(nn_nfp, Finalize__Q2_2nn3nfpFv) {
    nfp_initialized = false; nfp_detecting = false;
    { NfpTap& t = tp(); std::lock_guard<std::mutex> lk(t.m); t.req = 0; t.phase = 0; t.closedSet = false; t.actEv = t.deactEv = 0; }
    ret(c, 0);
}
HLE(nn_nfp, GetNfpState__Q2_2nn3nfpFv) {
    if (!nfp_initialized) { ret(c, 0); return; }
    if (!amiibo_on()) { ret(c, nfp_detecting ? 2 : 1); return; }
    uint32_t sigAct = 0, sigDeact = 0;
    uint32_t state;
    {
        NfpTap& t = tp();
        std::lock_guard<std::mutex> lk(t.m);
        const auto now = Clock::now();
        if (t.phase == 1 && now - t.t0 >= std::chrono::milliseconds(amiibo_hold_ms())) sigDeact = end_tag_locked(t);
        if (t.phase == 0 && t.req) {
            if (overlay::is_open()) {
                t.closedSet = false;  // the menu parks the game's main thread: wait for it to close
            } else {
                if (!t.closedSet) { t.closedSet = true; t.closedAt = now; }
                if (now - t.closedAt > std::chrono::seconds(3)) {
                    amiibo_log("request dropped: the game was not detecting within 3 s after the menu closed (%s)", t.req == 1 ? "Toad" : "other");
                    t.req = 0;
                } else if (nfp_detecting && t.actEv && t.deactEv) {
                    t.kind = t.req;
                    t.req = 0;
                    make_uid(t, t.kind);
                    t.phase = 1;
                    t.t0 = now;
                    sigAct = t.actEv;
                    amiibo_log("tap started: %s, UID %02X%02X%02X%02X%02X%02X%02X, held %d ms", t.kind == 1 ? "Toad" : "other", t.uid[0], t.uid[1], t.uid[2],
                               t.uid[3], t.uid[4], t.uid[5], t.uid[6], amiibo_hold_ms());
                }
            }
        }
        state = t.phase == 1 ? 3 : t.phase == 2 ? 4 : nfp_detecting ? 2 : 1;
    }
    if (sigAct) signal_event(c, sigAct);
    if (sigDeact) signal_event(c, sigDeact);
    ret(c, state);
}
HLE(nn_nfp, SetActivateEvent__Q2_2nn3nfpFP7OSEvent) {
    if (arg(c, 0)) {
        init_auto_event(c, arg(c, 0));
        NfpTap& t = tp();
        std::lock_guard<std::mutex> lk(t.m);
        if (t.actEv != arg(c, 0)) amiibo_log("activate event at %08X", arg(c, 0));
        t.actEv = arg(c, 0);
    }
    ret(c, 0);
}
HLE(nn_nfp, SetDeactivateEvent__Q2_2nn3nfpFP7OSEvent) {
    if (arg(c, 0)) {
        init_auto_event(c, arg(c, 0));
        NfpTap& t = tp();
        std::lock_guard<std::mutex> lk(t.m);
        if (t.deactEv != arg(c, 0)) amiibo_log("deactivate event at %08X", arg(c, 0));
        t.deactEv = arg(c, 0);
    }
    ret(c, 0);
}
HLE(nn_nfp, StartDetection__Q2_2nn3nfpFv) {
    nfp_detecting = true;
    {  // the game restarts detection after the tag left (state 4 -> 2)
        NfpTap& t = tp();
        std::lock_guard<std::mutex> lk(t.m);
        if (t.phase == 2) t.phase = 0;
    }
    ret(c, kNfpSuccess);
}
HLE(nn_nfp, StopDetection__Q2_2nn3nfpFv) {
    nfp_detecting = false;
    uint32_t sigDeact = 0;
    if (amiibo_on()) {  // a tag still present when detection stops: it leaves now, so the game is told
        NfpTap& t = tp();
        std::lock_guard<std::mutex> lk(t.m);
        if (t.phase == 1) sigDeact = end_tag_locked(t);
    }
    if (sigDeact) signal_event(c, sigDeact);
    ret(c, kNfpSuccess);
}
// (TagInfo*): 0x54 bytes. Byte 0 = UID length, bytes 1..7 = UID.
HLE(nn_nfp, GetTagInfo__Q2_2nn3nfpFPQ3_2nn3nfp7TagInfo) {
    if (!amiibo_on()) { amiibo_log("GetTagInfo: CT_VR_AMIIBO=0, unimplemented"); ret(c, 0); return; }
    NfpTap& t = tp();
    std::lock_guard<std::mutex> lk(t.m);
    if (!t.phase) { amiibo_log("GetTagInfo: no tag, failing"); ret(c, kNfpNoTag); return; }
    if (arg(c, 0)) {
        zero_guest(arg(c, 0), 0x54);
        st8(arg(c, 0), 7);
        for (int i = 0; i < 7; ++i) st8(arg(c, 0) + 1 + i, t.uid[i]);
    }
    amiibo_log("GetTagInfo -> UID length 7");
    ret(c, kNfpSuccess);
}
HLE(nn_nfp, MountRom__Q2_2nn3nfpFv) {
    if (!amiibo_on()) { amiibo_log("MountRom: CT_VR_AMIIBO=0, unimplemented"); ret(c, 0); return; }
    NfpTap& t = tp();
    std::lock_guard<std::mutex> lk(t.m);
    amiibo_log("MountRom -> %s", t.phase ? "ok" : "no tag");
    ret(c, t.phase ? kNfpSuccess : kNfpNoTag);
}
// (RomInfo*): 0x36 bytes. Bytes 0..2 = identity checked at 022B545C: Toad 00 0A 00, other 00 00 00.
HLE(nn_nfp, GetNfpRomInfo__Q2_2nn3nfpFPQ3_2nn3nfp7RomInfo) {
    if (!amiibo_on()) { amiibo_log("GetNfpRomInfo: CT_VR_AMIIBO=0, unimplemented"); ret(c, 0); return; }
    NfpTap& t = tp();
    std::lock_guard<std::mutex> lk(t.m);
    if (!t.phase) { amiibo_log("GetNfpRomInfo: no tag, failing"); ret(c, kNfpNoTag); return; }
    if (arg(c, 0)) {
        zero_guest(arg(c, 0), 0x36);
        if (t.kind == 1) st8(arg(c, 0) + 1, 0x0A);
    }
    amiibo_log("GetNfpRomInfo -> identity %s", t.kind == 1 ? "00 0A 00 (Toad)" : "00 00 00 (other)");
    ret(c, kNfpSuccess);
}
