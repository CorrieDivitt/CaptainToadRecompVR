// Captain Toad VR: the Windows OpenXR host (phase 4, P4.5a bring-up).
//
// On only with CT_VR=1. The reference renderer creates its Vulkan instance and device through the VR
// runtime (XR_KHR_vulkan_enable2), so the runtime can add what it needs and both use the GPU the headset
// is attached to; then this file opens a session and runs the headset's frame loop on its own thread.
// It logs what the runtime reports (runtime, headset, refresh rate, per-eye image size, field of view,
// eye distance). P4.5b: each eye's finished picture (the TV scan = eye 0, stereoRight's scan = eye 1, in
// Full SBS stereo, switched on with VR) is blitted into that eye's swapchain image inside the renderer's
// TV present, and the headset shows it as a stereo screen 4 m wide, 3 m ahead (one quad layer per eye;
// CT_VR_SCREEN_DISTANCE moves it). P4.5c replaces the screen with head-tracked eyes (handoff "P4.5 plan").
//
// Called through weak declarations from gfx/vulkan/backend.cpp (tools/runtime_patches/graphics.py); the
// OpenXR loader is linked statically on Windows (tools/runtime_patches/core.py, CMakeLists), which
// defines CT_OPENXR. Without it, or without CT_VR=1, the renderer creates its Vulkan objects as before.
#include "runtime.h"

#ifdef CT_OPENXR
#include "gfx/vulkan/backend.h"
#include "gfx/vulkan/deferred_dispatch.h"
#include "gfx/vulkan/stereo.h"
#include "gfx/stereo.h"
#define XR_USE_GRAPHICS_API_VULKAN
#include <vulkan/vulkan.h>
#include <openxr/openxr.h>
#include <openxr/openxr_platform.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace gfxvk { std::mutex& graphics_queue_mutex(); }  // the renderer's queue lock (pod_commands.cpp)

namespace {
struct Host {
    XrInstance instance = XR_NULL_HANDLE;
    XrSystemId system = XR_NULL_SYSTEM_ID;
    XrSession session = XR_NULL_HANDLE;
    XrSpace local = XR_NULL_HANDLE;
    PFN_xrGetVulkanGraphicsRequirements2KHR requirements = nullptr;
    PFN_xrCreateVulkanInstanceKHR createInstance = nullptr;
    PFN_xrGetVulkanGraphicsDevice2KHR graphicsDevice = nullptr;
    PFN_xrCreateVulkanDeviceKHR createDevice = nullptr;
    VkInstance vkInstance = VK_NULL_HANDLE;   // created through the runtime
    VkPhysicalDevice vkPhysical = VK_NULL_HANDLE;
    bool vkDevice = false;                    // the device was created through the runtime
    std::thread thread;
    std::atomic<bool> stop{false};
    std::atomic<bool> running{false};      // the session is between begin and end
    // P4.5b: one swapchain per eye, filled on the render thread, shown by the frame loop
    XrSwapchain swapchain[2]{XR_NULL_HANDLE, XR_NULL_HANDLE};
    std::vector<XrSwapchainImageVulkan2KHR> images[2];
    uint32_t width = 1920, height = 1080;
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool swapchainsFailed = false;
    bool acquired[2]{false, false};        // render thread: an image waits for its release
    std::atomic<bool> hasPicture{false};   // a released picture can be shown
    ~Host() {
        // process exit: end the frame loop; the runtime cleans up after the process
        stop = true;
        if (thread.joinable()) thread.join();
    }
};
Host g;
bool g_tried = false;

bool wanted() {
    static const bool on = [] {
        const char* e = std::getenv("CT_VR");
        return e && e[0] == '1';
    }();
    return on;
}

const char* result_text(XrResult r) {
    static thread_local char text[XR_MAX_RESULT_STRING_SIZE];
    if (g.instance && XR_SUCCEEDED(xrResultToString(g.instance, r, text))) return text;
    std::snprintf(text, sizeof text, "XrResult %d", int(r));
    return text;
}
bool ok(XrResult r, const char* what) {
    if (XR_SUCCEEDED(r)) return true;
    LOG("[ct vr] %s failed: %s", what, result_text(r));
    return false;
}
template <class F> bool proc(const char* name, F& out) {
    return ok(xrGetInstanceProcAddr(g.instance, name, reinterpret_cast<PFN_xrVoidFunction*>(&out)), name) && out;
}

// The OpenXR instance and the headset (once, at the renderer's first Vulkan call). False: run flat.
bool start_instance() {
    if (g_tried) return g.instance != XR_NULL_HANDLE;
    g_tried = true;
    uint32_t count = 0;
    if (!ok(xrEnumerateInstanceExtensionProperties(nullptr, 0, &count, nullptr),
            "listing the VR runtime's extensions (is a VR runtime installed and active?)"))
        return false;
    std::vector<XrExtensionProperties> extensions(count, {XR_TYPE_EXTENSION_PROPERTIES});
    xrEnumerateInstanceExtensionProperties(nullptr, count, &count, extensions.data());
    bool vulkan2 = false;
    for (const auto& e : extensions) vulkan2 |= !std::strcmp(e.extensionName, XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
    if (!vulkan2) {
        LOG("[ct vr] the active VR runtime has no %s; running flat", XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME);
        return false;
    }
    const char* enabled[] = {XR_KHR_VULKAN_ENABLE2_EXTENSION_NAME};
    XrInstanceCreateInfo ci{XR_TYPE_INSTANCE_CREATE_INFO};
    std::strncpy(ci.applicationInfo.applicationName, "Captain Toad Treasure Tracker VR", XR_MAX_APPLICATION_NAME_SIZE - 1);
    ci.applicationInfo.applicationVersion = 1;
    std::strncpy(ci.applicationInfo.engineName, "CaptainToadRecompVR", XR_MAX_ENGINE_NAME_SIZE - 1);
    ci.applicationInfo.engineVersion = 1;
    ci.applicationInfo.apiVersion = XR_API_VERSION_1_0;  // every current PC runtime accepts 1.0
    ci.enabledExtensionCount = 1;
    ci.enabledExtensionNames = enabled;
    if (!ok(xrCreateInstance(&ci, &g.instance), "creating the OpenXR instance")) return false;
    XrInstanceProperties ip{XR_TYPE_INSTANCE_PROPERTIES};
    if (XR_SUCCEEDED(xrGetInstanceProperties(g.instance, &ip)))
        LOG("[ct vr] runtime: %s %u.%u.%u", ip.runtimeName, XR_VERSION_MAJOR(ip.runtimeVersion),
            XR_VERSION_MINOR(ip.runtimeVersion), XR_VERSION_PATCH(ip.runtimeVersion));
    XrSystemGetInfo si{XR_TYPE_SYSTEM_GET_INFO};
    si.formFactor = XR_FORM_FACTOR_HEAD_MOUNTED_DISPLAY;
    if (!ok(xrGetSystem(g.instance, &si, &g.system), "finding the headset (is it connected and awake?)")) {
        xrDestroyInstance(g.instance);
        g.instance = XR_NULL_HANDLE;
        return false;
    }
    XrSystemProperties sp{XR_TYPE_SYSTEM_PROPERTIES};
    if (XR_SUCCEEDED(xrGetSystemProperties(g.instance, g.system, &sp)))
        LOG("[ct vr] headset: %s (vendor %u), largest image %ux%u, position tracking %s", sp.systemName, sp.vendorId,
            sp.graphicsProperties.maxSwapchainImageWidth, sp.graphicsProperties.maxSwapchainImageHeight,
            sp.trackingProperties.positionTracking ? "yes" : "no");
    uint32_t views = 0;
    xrEnumerateViewConfigurationViews(g.instance, g.system, XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, 0, &views, nullptr);
    std::vector<XrViewConfigurationView> vc(views, {XR_TYPE_VIEW_CONFIGURATION_VIEW});
    if (views && XR_SUCCEEDED(xrEnumerateViewConfigurationViews(g.instance, g.system,
            XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO, views, &views, vc.data())))
        for (uint32_t i = 0; i < views; ++i)
            LOG("[ct vr] eye %u: recommended image %ux%u (largest %ux%u), %u samples", i, vc[i].recommendedImageRectWidth,
                vc[i].recommendedImageRectHeight, vc[i].maxImageRectWidth, vc[i].maxImageRectHeight,
                vc[i].recommendedSwapchainSampleCount);
    if (!proc("xrGetVulkanGraphicsRequirements2KHR", g.requirements) ||
        !proc("xrCreateVulkanInstanceKHR", g.createInstance) ||
        !proc("xrGetVulkanGraphicsDevice2KHR", g.graphicsDevice) ||
        !proc("xrCreateVulkanDeviceKHR", g.createDevice)) {
        xrDestroyInstance(g.instance);
        g.instance = XR_NULL_HANDLE;
        return false;
    }
    // must precede the Vulkan calls and the session
    XrGraphicsRequirementsVulkan2KHR req{XR_TYPE_GRAPHICS_REQUIREMENTS_VULKAN2_KHR};
    if (ok(g.requirements(g.instance, g.system, &req), "reading the runtime's Vulkan requirements"))
        LOG("[ct vr] the runtime accepts Vulkan %u.%u to %u.%u", XR_VERSION_MAJOR(req.minApiVersionSupported),
            XR_VERSION_MINOR(req.minApiVersionSupported), XR_VERSION_MAJOR(req.maxApiVersionSupported),
            XR_VERSION_MINOR(req.maxApiVersionSupported));
    return true;
}

double degrees(float radians) { return double(radians) * 57.29577951308232; }

// The headset's frame loop (P4.5a: empty frames) and the session's life, on its own thread.
void frame_loop() {
    bool running = false, loggedViews = false, loggedRate = false;
    int failures = 0;  // in a row: the loop gives up after 20
    while (!g.stop) {
        XrEventDataBuffer event{XR_TYPE_EVENT_DATA_BUFFER};
        while (xrPollEvent(g.instance, &event) == XR_SUCCESS) {
            if (event.type == XR_TYPE_EVENT_DATA_SESSION_STATE_CHANGED) {
                const auto& changed = *reinterpret_cast<XrEventDataSessionStateChanged*>(&event);
                LOG("[ct vr] session state %d", int(changed.state));
                if (changed.state == XR_SESSION_STATE_READY) {
                    XrSessionBeginInfo bi{XR_TYPE_SESSION_BEGIN_INFO};
                    bi.primaryViewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
                    running = ok(xrBeginSession(g.session, &bi), "starting the VR session");
                    g.running = running;
                    if (running) {
                        stereo::set_mode(stereo::FullSBS);  // both eyes' pictures (ct_stereo.cpp)
                        LOG("[ct vr] VR session running; 3D output set to Full SBS for the headset");
                    }
                } else if (changed.state == XR_SESSION_STATE_STOPPING) {
                    running = false;
                    g.running = false;
                    ok(xrEndSession(g.session), "ending the VR session");
                } else if (changed.state == XR_SESSION_STATE_EXITING || changed.state == XR_SESSION_STATE_LOSS_PENDING) {
                    LOG("[ct vr] the runtime closed the session; the game continues flat");
                    return;
                }
            } else if (event.type == XR_TYPE_EVENT_DATA_INSTANCE_LOSS_PENDING) {
                LOG("[ct vr] the VR runtime is going away; the game continues flat");
                return;
            }
            event = {XR_TYPE_EVENT_DATA_BUFFER};
        }
        if (!running) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        XrFrameState fs{XR_TYPE_FRAME_STATE};
        if (!ok(xrWaitFrame(g.session, nullptr, &fs), "waiting for the headset's frame")) {
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            continue;
        }
        if (!loggedRate && fs.predictedDisplayPeriod > 0) {
            loggedRate = true;
            LOG("[ct vr] headset refresh %.1f Hz", 1e9 / double(fs.predictedDisplayPeriod));
        }
        {
            std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
            if (!ok(xrBeginFrame(g.session, nullptr), "beginning a headset frame") && ++failures > 20) {
                LOG("[ct vr] the VR runtime keeps failing; VR stopped, the game continues flat");
                return;
            }
        }
        if (!loggedViews && fs.shouldRender) {
            XrViewLocateInfo li{XR_TYPE_VIEW_LOCATE_INFO};
            li.viewConfigurationType = XR_VIEW_CONFIGURATION_TYPE_PRIMARY_STEREO;
            li.displayTime = fs.predictedDisplayTime;
            li.space = g.local;
            XrViewState vs{XR_TYPE_VIEW_STATE};
            XrView v[2]{{XR_TYPE_VIEW}, {XR_TYPE_VIEW}};
            uint32_t n = 0;
            if (XR_SUCCEEDED(xrLocateViews(g.session, &li, &vs, 2, &n, v)) && n == 2 &&
                (vs.viewStateFlags & XR_VIEW_STATE_POSITION_VALID_BIT)) {
                loggedViews = true;
                const auto& a = v[0].pose.position;
                const auto& b = v[1].pose.position;
                const double ipd = std::sqrt((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y) + (a.z - b.z) * (a.z - b.z));
                for (int i = 0; i < 2; ++i)
                    LOG("[ct vr] eye %d field of view: left %.1f, right %.1f, up %.1f, down %.1f degrees", i,
                        degrees(v[i].fov.angleLeft), degrees(v[i].fov.angleRight), degrees(v[i].fov.angleUp),
                        degrees(v[i].fov.angleDown));
                LOG("[ct vr] eye distance %.1f mm; head %.2f m above the start point", ipd * 1000.0, (a.y + b.y) * 0.5);
            }
        }
        XrFrameEndInfo ei{XR_TYPE_FRAME_END_INFO};
        ei.displayTime = fs.predictedDisplayTime;
        ei.environmentBlendMode = XR_ENVIRONMENT_BLEND_MODE_OPAQUE;
        // the stereo screen: one quad per eye at the same place, each seen by its own eye
        XrCompositionLayerQuad quad[2]{{XR_TYPE_COMPOSITION_LAYER_QUAD}, {XR_TYPE_COMPOSITION_LAYER_QUAD}};
        const XrCompositionLayerBaseHeader* layers[2]{};
        if (fs.shouldRender && g.hasPicture) {
            for (int eye = 0; eye < 2; ++eye) {
                auto& q = quad[eye];
                q.space = g.local;
                q.eyeVisibility = eye ? XR_EYE_VISIBILITY_RIGHT : XR_EYE_VISIBILITY_LEFT;
                q.subImage.swapchain = g.swapchain[eye];
                q.subImage.imageRect = {{0, 0}, {int32_t(g.width), int32_t(g.height)}};
                q.pose.orientation.w = 1;
                // CT_VR_SCREEN_DISTANCE (metres, default 3); the width keeps the same angle of view
                static const float distance = [] {
                    const char* e = std::getenv("CT_VR_SCREEN_DISTANCE");
                    const float d = e && *e ? float(std::atof(e)) : 3.0f;
                    return d >= 0.5f && d <= 50.0f ? d : 3.0f;
                }();
                const float width = distance * (4.0f / 3.0f);
                q.pose.position = {0.0f, 0.0f, -distance};
                q.size = {width, width * float(g.height) / float(g.width)};
                layers[eye] = reinterpret_cast<const XrCompositionLayerBaseHeader*>(&q);
            }
            ei.layerCount = 2;
            ei.layers = layers;
        }
        std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
        if (ok(xrEndFrame(g.session, &ei), "submitting a headset frame")) failures = 0;
        else if (++failures > 20) {
            LOG("[ct vr] the VR runtime keeps failing; VR stopped, the game continues flat");
            return;
        }
    }
}
}  // namespace

// backend.cpp, in place of vkCreateInstance. False: not handled here (VR off or unavailable); the
// renderer creates the instance itself and the game runs flat.
bool ct_xr_create_vk_instance(const VkInstanceCreateInfo* createInfo, PFN_vkGetInstanceProcAddr getProc,
                              VkInstance* out, VkResult* result) {
    if (!wanted() || !getProc || !start_instance()) return false;
    XrVulkanInstanceCreateInfoKHR ci{XR_TYPE_VULKAN_INSTANCE_CREATE_INFO_KHR};
    ci.systemId = g.system;
    ci.pfnGetInstanceProcAddr = getProc;
    ci.vulkanCreateInfo = createInfo;
    VkResult vk = VK_SUCCESS;
    if (!ok(g.createInstance(g.instance, &ci, out, &vk), "creating the Vulkan instance through the VR runtime"))
        return false;
    *result = vk;
    if (vk == VK_SUCCESS) g.vkInstance = *out;
    else LOG("[ct vr] Vulkan refused the instance the VR runtime asked for (VkResult %d)", int(vk));
    return true;
}

// backend.cpp, after its own choice: the GPU the headset is attached to (null: no preference).
VkPhysicalDevice ct_xr_vk_physical_device(VkInstance instance) {
    if (!g.instance || instance != g.vkInstance) return VK_NULL_HANDLE;
    XrVulkanGraphicsDeviceGetInfoKHR gi{XR_TYPE_VULKAN_GRAPHICS_DEVICE_GET_INFO_KHR};
    gi.systemId = g.system;
    gi.vulkanInstance = instance;
    VkPhysicalDevice device = VK_NULL_HANDLE;
    if (!ok(g.graphicsDevice(g.instance, &gi, &device), "asking the VR runtime for its GPU")) return VK_NULL_HANDLE;
    g.vkPhysical = device;
    return device;
}

// backend.cpp, in place of vkCreateDevice. False: not handled here.
bool ct_xr_create_vk_device(VkPhysicalDevice physical, const VkDeviceCreateInfo* createInfo,
                            PFN_vkGetInstanceProcAddr getProc, VkDevice* out, VkResult* result) {
    if (!g.instance || !g.vkPhysical) return false;
    if (physical != g.vkPhysical) {
        LOG("[ct vr] the game chose another GPU than the headset's (setting or WWHD_VK_DEVICE); running flat");
        return false;
    }
    XrVulkanDeviceCreateInfoKHR ci{XR_TYPE_VULKAN_DEVICE_CREATE_INFO_KHR};
    ci.systemId = g.system;
    ci.pfnGetInstanceProcAddr = getProc;
    ci.vulkanPhysicalDevice = physical;
    ci.vulkanCreateInfo = createInfo;
    VkResult vk = VK_SUCCESS;
    if (!ok(g.createDevice(g.instance, &ci, out, &vk), "creating the Vulkan device through the VR runtime"))
        return false;
    *result = vk;
    g.vkDevice = vk == VK_SUCCESS;
    return true;
}

// backend.cpp, once the device and its queue exist: open the session and start the frame loop.
void ct_xr_vk_ready(VkInstance instance, VkPhysicalDevice physical, VkDevice device, uint32_t queueFamily,
                    uint32_t queueIndex) {
    if (!g.instance || !g.vkDevice || g.session) return;
    XrGraphicsBindingVulkan2KHR binding{XR_TYPE_GRAPHICS_BINDING_VULKAN2_KHR};
    binding.instance = instance;
    binding.physicalDevice = physical;
    binding.device = device;
    binding.queueFamilyIndex = queueFamily;
    binding.queueIndex = queueIndex;
    XrSessionCreateInfo si{XR_TYPE_SESSION_CREATE_INFO};
    si.next = &binding;
    si.systemId = g.system;
    if (!ok(xrCreateSession(g.instance, &si, &g.session), "opening the VR session")) return;
    XrReferenceSpaceCreateInfo rs{XR_TYPE_REFERENCE_SPACE_CREATE_INFO};
    rs.referenceSpaceType = XR_REFERENCE_SPACE_TYPE_LOCAL;
    rs.poseInReferenceSpace.orientation.w = 1;
    if (!ok(xrCreateReferenceSpace(g.session, &rs, &g.local), "creating the seated reference space")) return;
    LOG("[ct vr] VR session opened; waiting for the headset");
    g.thread = std::thread(frame_loop);
}
namespace {
bool srgb(VkFormat f) {
    return f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB || f == VK_FORMAT_A8B8G8R8_SRGB_PACK32;
}
// The eyes' swapchains, made at the first picture: an sRGB format when the game's picture is sRGB (a blit
// then keeps its colours), otherwise an 8-bit UNORM one.
bool make_swapchains(VkFormat source, bool linearValues) {
    if (g.swapchain[0]) return true;
    if (g.swapchainsFailed) return false;
    g.swapchainsFailed = true;  // until this succeeds
    uint32_t n = 0;
    xrEnumerateSwapchainFormats(g.session, 0, &n, nullptr);
    std::vector<int64_t> formats(n);
    if (!n || !ok(xrEnumerateSwapchainFormats(g.session, n, &n, formats.data()), "listing the headset's image formats"))
        return false;
    // linear values (an sRGB game buffer; the renderer's scanSrgb) go into an sRGB image: the blit encodes
    // them and the runtime decodes them again. Display-encoded values stay as they are in a UNORM image.
    const bool encode = linearValues || srgb(source);
    const VkFormat wanted[] = {encode ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM,
                               encode ? VK_FORMAT_B8G8R8A8_SRGB : VK_FORMAT_B8G8R8A8_UNORM};
    for (VkFormat w : wanted)
        for (int64_t f : formats)
            if (g.format == VK_FORMAT_UNDEFINED && f == int64_t(w)) g.format = w;
    if (g.format == VK_FORMAT_UNDEFINED) {
        LOG("[ct vr] the headset offers no 8-bit RGBA image format; no picture");
        return false;
    }
    for (int eye = 0; eye < 2; ++eye) {
        XrSwapchainCreateInfo ci{XR_TYPE_SWAPCHAIN_CREATE_INFO};
        ci.usageFlags = XR_SWAPCHAIN_USAGE_TRANSFER_DST_BIT | XR_SWAPCHAIN_USAGE_COLOR_ATTACHMENT_BIT |
                        XR_SWAPCHAIN_USAGE_SAMPLED_BIT;
        ci.format = int64_t(g.format);
        ci.sampleCount = 1;
        ci.width = g.width;
        ci.height = g.height;
        ci.faceCount = 1;
        ci.arraySize = 1;
        ci.mipCount = 1;
        if (!ok(xrCreateSwapchain(g.session, &ci, &g.swapchain[eye]), "making an eye's image chain")) return false;
        uint32_t count = 0;
        xrEnumerateSwapchainImages(g.swapchain[eye], 0, &count, nullptr);
        g.images[eye].assign(count, {XR_TYPE_SWAPCHAIN_IMAGE_VULKAN2_KHR});
        if (!ok(xrEnumerateSwapchainImages(g.swapchain[eye], count, &count,
                    reinterpret_cast<XrSwapchainImageBaseHeader*>(g.images[eye].data())), "reading an eye's images"))
            return false;
    }
    g.swapchainsFailed = false;
    LOG("[ct vr] eye images %ux%u, Vulkan format %d (game picture format %d, %s values)", g.width, g.height,
        int(g.format), int(source), linearValues ? "linear" : "display-encoded");
    return true;
}
}  // namespace

// backend.cpp present(), TV screen, after its composition is recorded (render thread): blit each eye's
// finished picture into that eye's swapchain image, in the renderer's command buffer.
void ct_xr_record() {
    using namespace gfxvk;
    if (!g.running || !R.tv.scan || !stereoRight.scan) return;
    Surface* source[2] = {R.tv.scan.get(), stereoRight.scan.get()};
    const VkExtent3D extent[2] = {scan_display_extent(R.tv), scan_display_extent(stereoRight)};
    if (!extent[0].width || !extent[1].width) return;
    uint32_t index[2]{};
    {
        // the runtime may use the queue in any of these calls, making the swapchains included (made
        // outside the lock, the first headset picture lost the device once, 2026-12-05)
        std::lock_guard<std::mutex> queue(graphics_queue_mutex());
        if (!make_swapchains(source[0]->fmt.pixel, R.tv.scanSrgb)) return;
        for (int eye = 0; eye < 2; ++eye) {
            XrSwapchainImageAcquireInfo ai{XR_TYPE_SWAPCHAIN_IMAGE_ACQUIRE_INFO};
            if (!ok(xrAcquireSwapchainImage(g.swapchain[eye], &ai, &index[eye]), "taking an eye image")) return;
            g.acquired[eye] = true;
            XrSwapchainImageWaitInfo wi{XR_TYPE_SWAPCHAIN_IMAGE_WAIT_INFO};
            wi.timeout = 100000000;  // 100 ms
            if (!ok(xrWaitSwapchainImage(g.swapchain[eye], &wi), "waiting for an eye image")) return;
        }
    }
    VkCommandBuffer cmd = command_buffer();
    for (int eye = 0; eye < 2; ++eye) {
        transition_image(source[eye], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_ACCESS_TRANSFER_READ_BIT);
        VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        b.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;  // as the runtime hands it over
        b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = g.images[eye][index[eye]].image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b);
        VkImageBlit blit{};
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1] = {int32_t(extent[eye].width), int32_t(extent[eye].height), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1] = {int32_t(g.width), int32_t(g.height), 1};
        record::vkCmdBlitImage(cmd, source[eye]->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, b.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;  // as the runtime takes it back
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = 0;
        record::vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &b);
    }
}

// backend.cpp present(), TV screen, after its commands were submitted: hand the eye images back.
void ct_xr_submitted() {
    if (!g.acquired[0] && !g.acquired[1]) return;
    std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
    bool both = true;
    for (int eye = 0; eye < 2; ++eye) {
        if (!g.acquired[eye]) { both = false; continue; }
        XrSwapchainImageReleaseInfo ri{XR_TYPE_SWAPCHAIN_IMAGE_RELEASE_INFO};
        both &= ok(xrReleaseSwapchainImage(g.swapchain[eye], &ri), "handing an eye image back");
        g.acquired[eye] = false;
    }
    if (both && !g.hasPicture.exchange(true)) LOG("[ct vr] first picture sent to the headset");
}

// backend.cpp quit_game, before the process ends: stop the frame loop and close the session while the
// renderer's Vulkan device still exists.
void ct_xr_shutdown() {
    if (!g.instance) return;
    g.stop = true;
    if (g.thread.joinable()) g.thread.join();
    std::lock_guard<std::mutex> queue(gfxvk::graphics_queue_mutex());
    for (auto& sc : g.swapchain)
        if (sc) xrDestroySwapchain(sc);
    if (g.local) xrDestroySpace(g.local);
    if (g.session) xrDestroySession(g.session);
    xrDestroyInstance(g.instance);
    g.local = XR_NULL_HANDLE;
    g.session = XR_NULL_HANDLE;
    g.instance = XR_NULL_HANDLE;
    LOG("[ct vr] VR session closed");
}
#endif  // CT_OPENXR
