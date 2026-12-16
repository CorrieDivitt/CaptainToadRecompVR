#pragma once
// s14r: texture replacement at upload time. CT_VR_TEXPACK=<folder> holds DDS files named
// <w>x<h>_m<mips>_<GX2 format hex>_<crc32 of the tiled guest level 0, 8 hex>.dds (any subfolder). When the game uploads a
// compressed 2D texture with that size, format and crc, a larger picture in the original's own BC format is read on
// one worker thread and then replaces the texture in sampled_texture_view. Unset: every call returns at once.
// CT_VR_TEXPACK_ON=0|1 (default 1) the switch at start, CT_VR_TEXPACK_MB (default 1024) the budget for the replacement
// images, CT_VR_TEXPACK_LOG=1 also logs misses. Render thread only, except the three ct_ functions.
#include <cstdint>
namespace gfxvk {
struct Surface;
extern bool g_texpack_use;  // the switch as latched at the frame boundary (texpack_frame); read by sampled_texture_view
// upload_surface, after the surface was uploaded: guest address and bytes of its level 0 (the crc is taken here)
void texpack_uploaded(Surface* s, uint32_t guestAddr, uint32_t guestBytes);
// destroy_surface_image: forget the surface's pending read and release its replacement
void texpack_released(Surface* s);
// frame boundary (swap, next to latch_res_scale): latch the switch, attach finished reads
void texpack_frame();
// switch for the menu and the A/B table (any thread; applied at the next frame boundary)
void ct_set_texpack(bool on);
bool ct_texpack_on();       // the requested switch
bool ct_texpack_present();  // CT_VR_TEXPACK names a folder with at least one usable file
}
