# Third-party references and licenses

## ZeldaWWHDRecomp

- Source: https://github.com/ZeldaWWHDRecomp/ZeldaWWHDRecomp
- Pinned reference commit: `59aa6ddeadd08b557a17743834a2d89a1d2dfc11`.
- License: Mozilla Public License 2.0.
- `patches/recompiler-hook-paths.patch` modifies `tools/recomp/recomp.py` to accept an explicit hook list. Omitting the argument preserves the original behavior.
- `patches/strict-diagnostic-hle.patch` modifies `runtime/src/core.cpp` only when `CT_DIAGNOSTIC_STRICT_HLE` is enabled.
- The `upstream/` checkout is downloaded separately. Its files, licenses and third-party credits remain in that checkout and are not incorporated into this repository's history.
- ZeldaWWHDRecomp's Android integration includes contributions by rhemfur, who also owns this project.

## Adapted diagnostic runtime components

- `runtime/filesystem.cpp` adapts ZeldaWWHDRecomp's `runtime/src/hle/fs.cpp` under MPL-2.0, removing Zelda's mod/language redirections and restricting paths and writes.
- `runtime/coreinit_boot.cpp` adapts debugger and clock queries from the same project's `coreinit_misc.cpp`.
- Fast-mutex, MCP and UC layouts/behavior were researched in Cemu's MPL-2.0 source:
  - [coreinit_Thread.h](https://github.com/cemu-project/Cemu/blob/main/src/Cafe/OS/libs/coreinit/coreinit_Thread.h)
  - [coreinit_Synchronization.cpp](https://github.com/cemu-project/Cemu/blob/main/src/Cafe/OS/libs/coreinit/coreinit_Synchronization.cpp)
  - [coreinit_MCP.h](https://github.com/cemu-project/Cemu/blob/main/src/Cafe/OS/libs/coreinit/coreinit_MCP.h)
  - [coreinit_MCP.cpp](https://github.com/cemu-project/Cemu/blob/main/src/Cafe/OS/libs/coreinit/coreinit_MCP.cpp)

## Full reference runtime build

- `tools/patch_runtime.py` modifies the separate `upstream/` checkout (MPL-2.0) before `tools/build_game_windows.ps1` builds it: the executable name, Wind Waker HD guest address handling, `OSWaitRendezvous`, CPU surface-copy depth detection, crash reports and appended exports. Those changes stay in that checkout.
- Its weak guest stubs follow [nsmbu-recomp](https://github.com/IrishBruse/nsmbu-recomp) `tools/recomp/guest_stubs.py` (MPL-2.0); no file from that project is copied.
- `runtime/reference_hle.cpp` and the appended exports follow Cemu's MPL-2.0 sources: `padscore.cpp`, `coreinit_Misc.cpp`, `snd_user.cpp`, `ax_aux.cpp`, `mic.cpp`, `nn_nfp.cpp`, `nn_save.cpp`, `GX2_State.cpp`, `GX2_Streamout.cpp` and `coreinit_Synchronization.cpp`.

## cdecrypt

- Source: https://github.com/VitaSmith/cdecrypt
- Commit used for the initial local extraction: `0ca58c66b0f23309c69b691caf6d39bf8868d96d`.
- The extractor was obtained and compiled separately. No cdecrypt source or binary is included in this repository.
- Consult the original project's license and credits before redistributing that tool.

## cttt-decomp

- Source: https://github.com/shibbo/cttt-decomp
- Research reference for the Switch version. No source from this project has been incorporated into the prototype.

No Nintendo game assets or generated game code are included in this repository.

## GX2 resource bridge

- `runtime/gx2_bridge.cpp` adapts default GPU register state from the pinned ZeldaWWHDRecomp `gx2_core.cpp`; its display-list/context bridge is project code.
- `runtime/gx2_texture.cpp` adapts texture, sampler and render-target bindings from that project's `gx2_resources.cpp`.
- `runtime/gx2_fetch.cpp` adapts its native fetch-descriptor encoding. The format identifier is preserved for compatibility; it is not hardware shader microcode.
- `runtime/gx2_copy.cpp` adapts the CPU-backed tiling conversion path from `gfx/vulkan/surfaces.cpp`.
- Scan-buffer/ring calculations were checked against the reference and Cemu's `GX2_shader_legacy.cpp`; display-list write status was checked against Cemu's `GX2_Command.cpp`. HiZ enable's signature was checked against devkitPro/wut `include/gx2/surface.h`; no wut source was incorporated.
- The build reuses the reference's Cemu-derived surface calculator, AddrLib, texture-register helpers and GX2 state setters from the separate checkout. Their MPL-2.0 notices remain there. It also uses vendored fmt headers (MIT), with their license in the reference checkout.
- `runtime/vulkan_device.cpp` implements the project's device bootstrap and synthetic GPU transfer test. These operations do not include game assets or shaders.

## Everything shipped in the release package (tools/release_vr)

The package holds no Nintendo files and no game code. Licence texts are in its `licences/` folder. The source of the
MPL-2.0 parts is in the `-source.zip` published with it (see `SOURCE.txt`).

In the program (the runtime built into the player's `wwhd.exe`, and the DLLs next to it):

| Component | Version | Licence |
|---|---|---|
| ZeldaWWHDRecomp runtime and recompiler, with this project's changes | 59aa6dd | MPL-2.0 |
| This project's runtime (`runtime/`) and tools | | MPL-2.0 |
| Cemu: GPU address library, shader decompiler and related parts | as vendored upstream | MPL-2.0; AMD address library notices in the files |
| Boost container headers (used by the Cemu parts) | as vendored upstream | BSL-1.0 |
| SDL3 (with hidapi, taken under its BSD terms, and yuv2rgb) | 3.4.18 | zlib, BSD-3-Clause |
| OpenXR loader (Khronos), with jsoncpp | 1.1.63 | Apache-2.0 OR MIT; jsoncpp public domain / MIT |
| glslang | 16.0.0 | BSD-3-Clause, BSD-2-Clause, MIT, Apache-2.0; the generated parser GPL-3.0 with the Bison exception |
| zlib | 1.3.1 | zlib |
| LZ4 (library only) | 1.10.0 | BSD-2-Clause |
| Zstandard | 1.5.7 | BSD-3-Clause |
| fmt, Dear ImGui (with its built-in font and stb parts), ImGuizmo | as vendored upstream | MIT |
| xxHash | as vendored upstream | BSD-2-Clause |
| stb_image | as vendored upstream and in `runtime/ct_stb_image.h` | MIT or public domain |
| Vulkan headers (declarations only) | 1.4.363 | Apache-2.0 OR MIT |
| LLVM libc++, libunwind, compiler-rt | 23 | Apache-2.0 with LLVM exceptions |
| mingw-w64 C runtime and winpthreads | llvm-mingw 20261202 | see `licences/mingw-w64` |

Tools in the package (they run on the player's PC to build the program):

| Component | Version | Licence |
|---|---|---|
| llvm-mingw: clang, lld, llvm-ar, Windows headers and libraries (no busybox, no make) | 20261202 | Apache-2.0 with LLVM exceptions; mingw-w64 licences; llvm-mingw's own wrapper program (ISC, see `licences/llvm-mingw`) |
| Python, embeddable package (with OpenSSL, libffi, zstd and others listed in its LICENSE.txt) | 3.14.8 | PSF-2.0 and the licences listed there |

Launcher:

- Parts adapted from the launcher of the Sky Odyssey beta (MIT) and from ps2-native-recomp (MIT): `launcher/NOTICES.md`.
- `launcher/engine/wua.py` reads Cemu's archive format as described by ZArchive (https://github.com/Exzap/ZArchive, MIT-0).
