# Upstream files changed for Captain Toad VR (snapshot)

`upstream\` (ZeldaWWHDRecomp at `59aa6dd`, set up by `setup_reference.ps1`) is its own git repository and is
not tracked by this fork. These are copies of the upstream files that hold the VR work (renderer stereo and
headset hooks, plan B's `ct_gx2_planb`, session 8b's console thread in `core.cpp`, and the CT set-up's own
changes in the same files), taken 2026-12-06 (session 8). Paths are relative to `upstream\`.

To restore after a fresh `setup_reference.ps1`: copy this folder's `runtime\` over `upstream\runtime\`.
(s15g: also `CMakeLists.txt` and `cmake\windows\app.rc.in`, the product name in the exe's version information.)
Refresh the snapshot whenever one of these files changes (until P0.3, a proper ZeldaWWHDRecomp fork).

Added in session 14 (s14j): `runtime/src/dynres.cpp`, `dynres.h` and `gfx/vulkan/overlay_sdl.cpp` (dynamic resolution target/budget
and the performance preset's hooks; before s14j there was no copy of these). `draw.cpp` also carries s14g/s14h/s14j changes.

Added in session 14 (s14l): `runtime/src/core.cpp` (Linux guest-memory mapping: MAP_NORESERVE, clear error message) and
`runtime/include/ppc.h` (the build switch CT_LOW_MEM_BASE for the 64 GiB guest base; before s14l there was no copy of ppc.h).
`upstream\CMakeLists.txt` is not copied here: `tools/patch_runtime.py` (tools/runtime_patches/core.py) writes the OpenXR block into it,
and s14l changed that block's condition to `if((WIN32 OR (UNIX AND NOT APPLE)) AND NOT ANDROID)` at the source and in the upstream file.

Added in session 14 (s14r): `runtime/src/gfx/vulkan/texpack.cpp` and `texpack.h` (texture replacement at upload time, CT_VR_TEXPACK), and the s14r hooks in
`backend.h` (Surface::replacement, packKey), `surfaces.cpp` (upload_surface, destroy_surface_image, sampled_texture_view) and `backend.cpp` (texpack_frame in swap).
The CMake glob `runtime/src/gfx/vulkan/*.cpp` picks texpack.cpp up (Windows and Linux ARM64).

Added in session 15 (s15r): `cmake/windows/app.ico` and the ICON line in `app.rc.in` (the program icon).
