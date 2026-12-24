# The kit: what the install engine needs in <install folder>\kit

Made by tools\release_vr (build_kit.ps1). Read by check_rom.ps1 (engine\romcheck.py) and install.ps1 (engine\install.py).
The release zip holds the Start file, the whole launcher folder **including launcher\engine**, and kit.

    kit\python\python.exe          embeddable Python 3.14 (needs compression.zstd for .wua)
    kit\toolchain\                 trimmed llvm-mingw
    kit\recomp\tools\              recompile.py, rpx.py, recomp\ (the upstream recompiler modules and builds\)
    kit\recomp\profiles\*.json     one for each accepted game: name, title_id, update_title_id, update_version, rpx,
                                   rpx_sha256, hooks. EUR v16 and USA v16 (USA: the EUR hooks, identical program code)
    kit\files\<profile name>.json  {"files": {"content/x/y.szs": bytes, ...}}: names and sizes, no contents
    kit\sdk\sdk.json, obj\, include\
    kit\bin\*.dll                  copied next to the program (SDL3, libc++, libunwind)
    kit\kit.json                   {"format":1, "version":"...", "files":{"sdk/obj/runtime.a":"<sha256>", ...}}

## kit.json
Every file of the kit except kit.json itself, path with "/". All are hashed at the start of every build; a missing or
changed one stops it with its name. The engine runs Python with -B, so nothing is added to the kit on the tester's PC.

## sdk.json
    {"format":1, "version":"...", "llvm":"...", "units_expected": 50,
     "compile": {"exe": "toolchain/bin/x86_64-w64-mingw32-clang.exe", "args": [..., "-c", "{src}", "-o", "{out}"]},
     "link":    {"exe": "toolchain/bin/x86_64-w64-mingw32-clang++.exe", "args": [..., "{objs}", ..., "{out}"]}}

- exe: relative to kit\.
- {gen} {sdk} {out} {src} {kit} are replaced inside any argument. {sdk} = kit\sdk, {gen} = the translated code.
- {objs} must be an argument of its own: it becomes the list of object files.
- The link arguments are written to a response file (@file), so their number does not matter.
- units_expected = number of .c files the translation writes.
- The runtime's resources must keep the UTF-8 code page manifest (the game reads paths as char).

## What the engine writes (all under <install folder>\data)
    game\            only for base + update or .wua (about 1.2 GB), written as game.new and renamed; game.json
    work\            translation and objects; kept after a stop or a failure so that the next run continues; then deleted
    runtime\         wwhd.exe (linked as wwhd.new.exe, then renamed) and the DLLs
    engine.json      {gameDir, region, version, profile, kind}; gameDir relative to data, or absolute (used in place)
    engine_build.json  kit version, hashes of the inputs (kit, program file, profile), of the program and the DLLs

## Scripts
- check_rom.ps1 -Path <folder or .wua>: "@progress n text" lines, then one JSON line
  {ok, reason, region, version, kind: folder|pair|wua, title, artDir}. -Kit / -Python: tests only.
- install.ps1 -Game <folder or .wua>, env TT_INSTALL_ROOT: @step / @progress lines, exit 0 done, 1 failed, 2 copy refused.
- TT_SIM=1: the launcher uses the stand-ins (check_rom_basic.ps1, install_sim.ps1) even though the real scripts are
  there (selftest and window tests without a kit).
