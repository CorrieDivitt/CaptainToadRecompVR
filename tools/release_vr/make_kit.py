#!/usr/bin/env python3
"""Build the release kit (kit/), the licence folder (licences/) and the proof that the prebuilt runtime holds
nothing made from the game. Run through build_kit.ps1.

The runtime is built from the working patched tree (ct/upstream + ct/runtime, copied into OUT/work) against
PLACEHOLDER guest code written here: one stub per hook of the EUR profile. No file of the game is read for the
build. (--proof-game is only read afterwards, to look for its strings and code in the result.)

The "prebuilt runtime, compile only the game code" idea and the way the recipe is taken from the build follow
ZeldaWWHDRecomp tools/release/package.py and tools/recomp/stubgen.py (MPL-2.0).
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CT = os.path.dirname(os.path.dirname(HERE))
LLVM_DIR = 'llvm-mingw-20261202-ucrt-x86_64'
LLVM_VERSION = '20261202'
TRIPLE = 'x86_64-w64-mingw32'
DEPS = ['glslang', 'sdl3', 'zlib', 'lz4', 'zstd', 'ct_openxr_sdk']
TOOLCHAIN_BIN = ['ar.exe', 'clang++.exe', 'clang-23.exe', 'clang-target-wrapper.exe', 'clang.exe', 'ld.lld.exe',
                 'libLLVM-23.dll', 'libc++.dll', 'libclang-cpp.dll', 'libunwind.dll', 'libwinpthread-1.dll',
                 'llvm-ar.exe', 'mingw32-common.cfg', 'x86_64-pc-windows-gnu.cfg', 'x86_64-w64-mingw32-clang++.exe',
                 'x86_64-w64-mingw32-clang.exe', 'x86_64-w64-mingw32-ld', 'x86_64-w64-windows-gnu.cfg']
RUNTIME_DLLS = ['libc++.dll', 'libunwind.dll']
# files tools/patch_runtime.py copies from ct/runtime into upstream/runtime
PATCH_COPIES = [('cheats.cpp', 'src/mods/cheats.cpp'), ('ct_save.h', 'src/mods/ct_save.h'),
                ('ct_touch_menu.cpp', 'src/ct_touch_menu.cpp'), ('ct_touch_menu.h', 'src/ct_touch_menu.h')]


def log(msg):
    print('[kit %s] %s' % (time.strftime('%H:%M:%S'), msg), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def fwd(p):
    return p.replace('\\', '/')


def copy(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)


def copy_tree(src, dst, skip_dirs=('__pycache__', '.git')):
    for dirpath, dirs, names in os.walk(src):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for n in names:
            if not n.endswith('.pyc'):
                copy(os.path.join(dirpath, n), os.path.join(dst, os.path.relpath(os.path.join(dirpath, n), src)))


def run(cmd, logfile=None, **kw):
    if logfile:
        with open(logfile, 'wb') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, **kw)
    else:
        r = subprocess.run(cmd, **kw)
    if r.returncode:
        if logfile:
            with open(logfile, encoding='utf-8', errors='replace') as f:
                print(''.join(f.readlines()[-60:]))
        sys.exit('failed (%d): %s%s' % (r.returncode, cmd[0], '  log: ' + logfile if logfile else ''))
    return r


def tokens(command):
    """Split a command line as Ninja runs it on Windows."""
    out, cur, quoted, have = [], [], False, False
    for ch in command:
        if ch == '"':
            quoted, have = not quoted, True
        elif ch in ' \t\r\n' and not quoted:
            if have:
                out.append(''.join(cur))
            cur, have = [], False
        else:
            cur.append(ch)
            have = True
    if have:
        out.append(''.join(cur))
    return out


# ---------------------------------------------------------------- kit parts that need no build

def unpack_toolchains(llvm_zip, full, trimmed):
    """full: the x86_64 part of llvm-mingw (to build the runtime). trimmed: what the kit ships."""
    log('unpacking llvm-mingw')
    keep_full = re.compile(r'^(bin/|include/|lib/clang/|x86_64-w64-mingw32/|LICENSE\.TXT$)')
    with zipfile.ZipFile(llvm_zip) as z:
        for info in z.infolist():
            top, _, rel = info.filename.partition('/')
            if top != LLVM_DIR or info.is_dir() or not keep_full.match(rel):
                continue
            data = z.read(info)
            targets = [full]
            parts = rel.split('/')
            if (rel == 'LICENSE.TXT' or parts[0] == 'include'
                    or (parts[0] == 'bin' and len(parts) == 2 and parts[1] in TOOLCHAIN_BIN)
                    or rel.startswith('lib/clang/23/include/')
                    or rel == 'lib/clang/23/lib/windows/libclang_rt.builtins-x86_64.a'
                    or (parts[0] == TRIPLE and not re.search(r'/(libomp|libclang_rt\.asan)[^/]*$', rel))):
                targets.append(trimmed)
            for t in targets:
                out = os.path.join(t, *parts)
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with open(out, 'wb') as f:
                    f.write(data)
    missing = [n for n in TOOLCHAIN_BIN if not os.path.isfile(os.path.join(trimmed, 'bin', n))]
    if missing:
        sys.exit('llvm-mingw lacks: ' + ', '.join(missing))


def make_recomp(kit):
    tools = os.path.join(kit, 'recomp', 'tools')
    copy(os.path.join(CT, 'tools', 'recompile.py'), os.path.join(tools, 'recompile.py'))
    up = os.path.join(CT, 'upstream', 'tools')
    copy(os.path.join(up, 'rpx.py'), os.path.join(tools, 'rpx.py'))
    for n in ('recomp.py', 'analyze.py', 'ppc2c.py', 'builds.py', 'crlive.py', 'leaflocal.py', 'rawstore.py', 'ppc_nan.h'):
        copy(os.path.join(up, 'recomp', n), os.path.join(tools, 'recomp', n))
    for n in os.listdir(os.path.join(up, 'recomp', 'builds')):
        if n.endswith('.json'):
            copy(os.path.join(up, 'recomp', 'builds', n), os.path.join(tools, 'recomp', 'builds', n))
    # profiles: EUR as it is; USA with the same hooks (the two games' code and data are byte for byte the same)
    with open(os.path.join(CT, 'profiles', 'captain-toad-eur-v16.json'), encoding='utf-8') as f:
        eur = json.load(f)
    with open(os.path.join(CT, 'profiles', 'captain-toad-usa-v16.json'), encoding='utf-8') as f:
        usa = json.load(f)
    if len(eur['hooks']) != 28:
        print('NOTE: the EUR profile has %d hooks now (28 when the USA code was compared)' % len(eur['hooks']))
    usa['hooks'] = list(eur['hooks'])
    usa['hook_notes'] = dict(eur['hook_notes'])
    usa['status'] = 'same code as EUR v16; not run yet'
    for name, prof in (('captain-toad-eur-v16.json', eur), ('captain-toad-usa-v16.json', usa)):
        path = os.path.join(kit, 'recomp', 'profiles', name)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'w', encoding='utf-8', newline='\n') as f:
            json.dump(prof, f, indent=2)
            f.write('\n')
    for prof in (eur, usa):
        src = os.path.join(HERE, 'files', prof['name'] + '.json')
        with open(src, encoding='utf-8') as f:
            if json.load(f)['rpx_sha256'] != prof['rpx_sha256']:
                sys.exit('%s: RPX hash differs from the profile' % src)
        copy(src, os.path.join(kit, 'files', prof['name'] + '.json'))


# ---------------------------------------------------------------- the runtime build

def placeholder_gen(gen, hooks):
    """build/gen without the game: each hooked function as a stub that only calls the port's hook."""
    os.makedirs(gen, exist_ok=True)
    funcs = sorted(int(h, 16) for h in hooks)

    def write(name, text):
        with open(os.path.join(gen, name), 'w', encoding='utf-8', newline='\n') as f:
            f.write('/* placeholder written by tools/release_vr/make_kit.py: not game code */\n' + text)

    write('funcs.h', '#pragma once\n#include "ppc.h"\n\n' + ''.join(
        'void f_%08X(Cpu* __restrict c);\nvoid f_%08X_orig(Cpu* __restrict c);\nvoid hook_%08X(Cpu* c);\n' % (e, e, e)
        for e in funcs))
    write('code_000.c', '#include "funcs.h"\n\n' + ''.join(
        'void f_%08X(Cpu* __restrict c) { hook_%08X(c); }\n'
        'void f_%08X_orig(Cpu* __restrict c) { ppc_unimplemented(c, 0x%08Xu, 0); }\n' % (e, e, e, e) for e in funcs))
    write('table.c', '#include "funcs.h"\n#include "recomp_table.h"\n\nconst RecompEntry g_recomp_funcs[] = {\n' +
          ''.join('    {0x%08Xu, f_%08X},\n' % (e, e) for e in funcs) +
          '};\nconst unsigned g_recomp_func_count = %d;\n'
          'const RecompImport g_recomp_imports[] = {{0, 0, "", "", 0, 0}};\n'
          'const unsigned g_recomp_import_count = 0;\n'
          'const uint32_t g_recomp_entry_point = 0u; /* matches no RPX */\n' % len(funcs))
    write('imports.c', '#include "funcs.h"\n')


def extra_sources():
    """The list tools/build_game_windows.ps1 builds with, so the two cannot drift apart."""
    with open(os.path.join(CT, 'tools', 'build_game_windows.ps1'), encoding='utf-8') as f:
        m = re.search(r'\$taskExtra = @\((.*?)\|', f.read(), re.S)
    names = re.findall(r"'([\w.]+\.cpp)'", m.group(1)) if m else []
    if not names:
        sys.exit('cannot read the extra source list from tools/build_game_windows.ps1')
    return names


def make_source_tree(src):
    """A copy of the working tree as it is built: ct/{runtime,upstream}. This is what the owner compiles:
    tools/patch_runtime.py is NOT run again (it was applied when the tree was set up and no longer accepts
    the files changed since); the files it would copy into upstream are compared instead."""
    log('copying the working patched tree')
    shutil.rmtree(src, ignore_errors=True)
    up, dst = os.path.join(CT, 'upstream'), os.path.join(src, 'upstream')
    for n in ('CMakeLists.txt', 'LICENSE', 'README.md', 'CHANGELOG.md', 'cmake', 'runtime', 'tools'):
        p = os.path.join(up, n)
        if os.path.isdir(p):
            copy_tree(p, os.path.join(dst, n))
        else:
            copy(p, os.path.join(dst, n))
    copy_tree(os.path.join(CT, 'runtime'), os.path.join(src, 'runtime'))
    for name, where in PATCH_COPIES:
        with open(os.path.join(src, 'runtime', name), 'rb') as a, open(os.path.join(dst, 'runtime', where), 'rb') as b:
            if a.read().replace(b'\r\n', b'\n') != b.read().replace(b'\r\n', b'\n'):
                sys.exit('ct/runtime/%s and ct/upstream/runtime/%s differ: copy the newer one over the other' % (name, where))
    return dst


def tree_hashes(root):
    out = {}
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = [d for d in dirs if d not in ('__pycache__', 'build')]
        for n in names:
            p = os.path.join(dirpath, n)
            out[fwd(os.path.relpath(p, root))] = sha256(p)
    return out


def build_runtime(a, work, hooks, version):
    src = os.path.join(work, 'src', 'ct')
    build = os.path.join(src, 'build', 'game-windows')
    gen = os.path.join(src, 'build', 'gen')
    up = make_source_tree(src)
    placeholder_gen(gen, hooks)

    deps = os.path.join(work, 'deps')
    for d in DEPS:
        target = os.path.join(deps, d + '-src')
        if not os.path.isdir(target):
            source = os.path.join(a.deps, d + '-src')
            if not os.path.isdir(source):
                sys.exit('dependency source missing: ' + source)
            log('copying %s source' % d)
            copy_tree(source, target)

    llvm = os.path.join(work, 'llvm')
    dummy_vulkan = os.path.join(work, 'unused-vulkan-1.lib')
    open(dummy_vulkan, 'ab').close()
    # no build path may end up in an object, a library or a DLL
    maps = ['-ffile-prefix-map=%s=.' % fwd(work), '-ffile-prefix-map=%s=.' % work]
    flags = '-DCT_DIAGNOSTIC_STRICT_HLE=1 -DCT_FOREIGN_GUEST=1 ' + ' '.join(maps)
    cmake = os.path.join(a.cmake_root, 'CMake', 'bin', 'cmake.exe')
    ninja = os.path.join(a.cmake_root, 'Ninja', 'ninja.exe')
    extra = ';'.join(fwd(os.path.join(src, 'runtime', n)) for n in extra_sources())
    args = [cmake, '-S', fwd(up), '-B', fwd(build), '-G', 'Ninja', '-DCMAKE_MAKE_PROGRAM=' + fwd(ninja),
            '-DCMAKE_C_COMPILER=' + fwd(os.path.join(llvm, 'bin', TRIPLE + '-clang.exe')),
            '-DCMAKE_CXX_COMPILER=' + fwd(os.path.join(llvm, 'bin', TRIPLE + '-clang++.exe')),
            '-DCMAKE_BUILD_TYPE=Release', '-DWWHD_BUNDLED_DEPS=ON', '-DWWHD_VERSION=' + version,
            '-DCMAKE_C_FLAGS=' + flags, '-DCMAKE_CXX_FLAGS=' + flags, '-DGEN_DIR=' + fwd(gen),
            '-DCT_EXTRA_SOURCES=' + extra, '-DVulkan_INCLUDE_DIR=' + fwd(a.vulkan_include),
            '-DVulkan_LIBRARY=' + fwd(dummy_vulkan), '-DFETCHCONTENT_FULLY_DISCONNECTED=ON',
            '-DCMAKE_DISABLE_FIND_PACKAGE_Python3=ON', '-DCMAKE_DISABLE_FIND_PACKAGE_Git=ON']
    for d in DEPS:
        args.append('-DFETCHCONTENT_SOURCE_DIR_%s=%s' % (d.upper(), fwd(os.path.join(deps, d + '-src'))))
    env = dict(os.environ)
    env['PATH'] = os.pathsep.join([os.path.join(llvm, 'bin'), os.path.join(os.environ['SystemRoot'], 'System32'),
                                   os.environ['SystemRoot']])
    shutil.rmtree(build, ignore_errors=True)
    log('configuring')
    run(args, os.path.join(work, 'configure.log'), env=env)
    log('building the runtime (this is the long step)')
    t = time.time()
    run([cmake, '--build', build, '--target', 'wwhd', '--parallel', str(a.jobs)], os.path.join(work, 'build.log'), env=env)
    log('built in %.0f s' % (time.time() - t))
    return src, build, gen, ninja


def read_recipe(build, ninja, work):
    """(compile flags of the game code, link arguments, object/library inputs) from the build that was just made."""
    db = json.loads(subprocess.run([ninja, '-C', build, '-t', 'compdb', '-x'], capture_output=True, check=True).stdout)
    cc = next(c for c in db if fwd(c['file']).endswith('build/gen/code_000.c'))
    link = [c for c in db if c['output'].endswith('wwhd.exe') and 'libgamecode.a' in c['command']][-1]['command']
    cmd = re.search(r'cd \. && (.*?) && ', link).group(1)
    return tokens(cc['command']), tokens(cmd)


def make_sdk(kit, work, src, build, ninja, version):
    llvm = os.path.join(work, 'llvm')
    ar = os.path.join(llvm, 'bin', 'llvm-ar.exe')
    sdk = os.path.join(kit, 'sdk')
    obj = os.path.join(sdk, 'obj')
    os.makedirs(obj)
    cc, link = read_recipe(build, ninja, work)

    # the game code's compile line, with placeholders
    flags, i = [], 1
    inc_runtime = os.path.normcase(os.path.join(src, 'upstream', 'runtime', 'include'))
    inc_gen = os.path.normcase(os.path.join(src, 'build', 'gen'))
    while i < len(cc):
        x = cc[i]
        i += 1
        if x in ('-o', '-c', '-MF', '-MT', '-MQ'):
            i += 1
        elif x == '-MD' or x.startswith('-ffile-prefix-map='):
            pass
        elif x.startswith('-I'):
            p = os.path.normcase(os.path.normpath(x[2:]))
            if p == inc_runtime:
                flags.append('-I{sdk}/include')
            elif p == inc_gen:
                flags.append('-I{gen}')
            else:
                sys.exit('unexpected include directory for the game code: ' + x)
        else:
            flags.append(x)

    # the link line: runtime objects go into one archive linked whole (the line stays short), libraries by name
    recipe, runtime_objs, resources, libs, placed = [], [], [], {}, False
    for x in link[1:]:
        if x.startswith('-Wl,--out-implib') or x.startswith('-ffile-prefix-map='):
            continue
        path = x if os.path.isabs(x) else os.path.join(build, x)
        if x == 'wwhd.exe':
            recipe.append('{out}')
        elif x.startswith('-') or not os.path.isfile(path):
            recipe.append(x)
        elif os.path.basename(x) == 'libgamecode.a':
            recipe += ['{objs}']  # lld's MinGW driver rejects --start-lib/--end-lib; every unit is linked
        elif x.endswith(('.obj', '.o')):
            if not placed:
                recipe += ['-Wl,--whole-archive', '{sdk}/obj/runtime.a', '-Wl,--no-whole-archive']
                placed = True
            runtime_objs.append(path)
        elif x.endswith('.res'):
            resources.append(path)
            recipe.append('{sdk}/obj/' + os.path.basename(path))
        elif x.endswith('.a'):
            name = os.path.basename(x)
            if libs.setdefault(name, os.path.normcase(os.path.abspath(path))) != os.path.normcase(os.path.abspath(path)):
                sys.exit('two libraries named ' + name)
            recipe.append('{sdk}/obj/' + name)
        else:
            sys.exit('unexpected file on the link line: ' + x)
    if not placed or '{objs}' not in recipe or '{out}' not in recipe:
        sys.exit('link line not understood: ' + ' '.join(link))

    stage = os.path.join(work, 'stage')
    shutil.rmtree(stage, ignore_errors=True)
    os.makedirs(stage)
    names = []
    for n, p in enumerate(runtime_objs):
        name = '%03d_%s' % (n, re.sub(r'\.(obj|o)$', '.o', os.path.basename(p)))
        shutil.copy2(p, os.path.join(stage, name))
        names.append(name)
    with open(os.path.join(stage, 'members.rsp'), 'w') as f:
        f.write('\n'.join(names))
    run([ar, 'qcsD', os.path.join(obj, 'runtime.a'), '@members.rsp'], cwd=stage)
    for p in resources:
        copy(p, os.path.join(obj, os.path.basename(p)))
    for name, p in libs.items():
        copy(p, os.path.join(obj, name))
    copy_tree(os.path.join(src, 'upstream', 'runtime', 'include'), os.path.join(sdk, 'include'))

    manifest = {
        'format': 1, 'version': version, 'llvm': LLVM_VERSION,
        'compile': {'exe': 'toolchain/bin/%s-clang.exe' % TRIPLE,
                    'args': flags + ['-c', '{src}', '-o', '{out}']},
        'link': {'exe': 'toolchain/bin/%s-clang++.exe' % TRIPLE, 'args': recipe},
        'units_expected': None,  # filled in from the profile's translation by units_expected()
    }
    bin_dir = os.path.join(kit, 'bin')
    copy(os.path.join(build, 'SDL3.dll'), os.path.join(bin_dir, 'SDL3.dll'))
    for n in RUNTIME_DLLS:
        copy(os.path.join(llvm, TRIPLE, 'bin', n), os.path.join(bin_dir, n))
    return manifest, runtime_objs


def strip_paths(kit, work):
    """Remove the debug records (COFF .file names among them) from what was compiled here."""
    strip = os.path.join(work, 'llvm', 'bin', 'llvm-strip.exe')
    obj = os.path.join(kit, 'sdk', 'obj')
    for n in os.listdir(obj):
        if n.endswith('.a') and not n.endswith('.dll.a'):
            run([strip, '--strip-debug', os.path.join(obj, n)])
    run([strip, '--strip-debug', os.path.join(kit, 'bin', 'SDL3.dll')])


# ---------------------------------------------------------------- proof

def occurring(haystack, needles):
    """The needles {bytes: its first 16 bytes} found in haystack, in one pass over it."""
    by_start = {}
    for needle, start in needles.items():
        by_start.setdefault(start, []).append(needle)
    found = set()
    for i in range(len(haystack) - 15):
        start = haystack[i:i + 16]
        if start in by_start:
            found.update(n for n in by_start[start] if haystack.startswith(n, i))
    return found

def nm(llvm, path, *opts):
    r = subprocess.run([os.path.join(llvm, 'bin', 'llvm-nm.exe'), '--format=posix', *opts, path],
                       capture_output=True, text=True, errors='replace', check=True)
    out = []
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) >= 2 and len(parts[1]) == 1:
            out.append((parts[0], parts[1]))
    return out


def prove(kit, work, src, build, ninja, runtime_objs, real_gen, game):
    log('proof: what the runtime takes from generated code')
    llvm = os.path.join(work, 'llvm')
    lines, problems = [], []
    say = lines.append
    say('PROOF: the prebuilt runtime holds nothing made from the game')
    say('Built from placeholder guest code; the game folder is not an input of the build.')

    # 1. headers: which files under build/gen did the runtime objects include
    deps = subprocess.run([ninja, '-C', build, '-t', 'deps'], capture_output=True, text=True, errors='replace',
                          check=True).stdout
    runtime_rel = {fwd(os.path.relpath(p, build)) for p in runtime_objs}
    current, from_gen, seen = None, [], set()
    gen_key = fwd(os.path.join(src, 'build', 'gen')).lower()
    for line in deps.splitlines():
        if line and not line.startswith(' '):
            current = fwd(line.split(': #deps')[0])
            current = current if current in runtime_rel else None
            if current:
                seen.add(current)
        elif current and gen_key in fwd(line.strip()).lower():
            from_gen.append('%s includes %s' % (current, os.path.basename(line.strip())))
    say('\n1. Runtime objects: %d (%d with a recorded header list). Headers or files taken from build/gen: %d'
        % (len(runtime_rel), len(seen), len(from_gen)))
    lines.extend('   ' + x for x in from_gen)
    if from_gen:
        problems.append('runtime objects include generated files')

    # 2. symbols: what they expect from the game code at link time
    rt = nm(llvm, os.path.join(kit, 'sdk', 'obj', 'runtime.a'))
    placeholder = {n for n, t in nm(llvm, os.path.join(build, 'libgamecode.a'), '--defined-only')
                   if t.isupper() and not n.startswith('.')}
    undefined = {n for n, t in rt if t in 'Uwv'}
    defined = {n for n, t in rt if t not in 'Uwv'}
    taken = sorted((undefined - defined) & placeholder)
    say('\n2. Symbols the runtime takes from the game code at link time (%d): function addresses named in the port\'s'
        ' own source, and the table/import symbols' % len(taken))
    lines.extend('   ' + x for x in taken)
    # the addresses the port's own runtime refers to weakly: they are filled in from the player's translation
    named = set()
    for dirpath, _, names in os.walk(os.path.join(src, 'runtime')):
        for n in names:
            if n.endswith(('.cpp', '.c', '.h')):
                with open(os.path.join(dirpath, n), 'rb') as f:
                    named |= set(re.findall(rb'\bf_([0-9A-F]{8})\b', f.read()))
    say('   besides these, the port\'s source names %d game functions by address (weak references, filled in on the'
        ' player\'s PC)' % len(named))
    with open(os.path.join(src, 'upstream', 'runtime', 'src', 'ct_guest_stubs.c'), 'rb') as f:
        stubs = {m.decode() for m in re.findall(rb'\b(f_[0-9A-F]{8}(?:_orig)?)\s*\(Cpu', f.read())}
    say('\n3. Weak stubs for the other game\'s addresses (runtime/src/ct_guest_stubs.c, written by tools/patch_runtime.py;'
        ' they only stop with "unimplemented"): %d symbols' % len(stubs))
    if real_gen and os.path.isfile(os.path.join(real_gen, 'table.c')):
        with open(os.path.join(real_gen, 'table.c'), encoding='utf-8') as f:
            real = set(re.findall(r'\bf_[0-9A-F]{8}\b', f.read()))  # full names: x_orig is another symbol
        both = sorted(stubs & real)
        say('   against the real translation (%d functions, read only here): %d of them have the name of a Captain Toad function'
            % (len(real), len(both)))
        if both:
            problems.append('weak stubs collide with game functions: ' + ', '.join(both[:10]))
    if not stubs:
        problems.append('no stubs read from ct_guest_stubs.c')

    # 4. game strings and code bytes in the shipped objects and DLLs
    if game and os.path.isfile(os.path.join(game, 'code', 'Kinopio.rpx')):
        sys.path[:0] = [os.path.join(kit, 'recomp', 'tools')]
        from rpx import Rpx
        rpx = Rpx(os.path.join(game, 'code', 'Kinopio.rpx'))
        blobs = []
        for d in (os.path.join(kit, 'sdk'), os.path.join(kit, 'bin')):
            for dirpath, _, names in os.walk(d):
                for n in names:
                    with open(os.path.join(dirpath, n), 'rb') as f:
                        blobs.append((n, f.read()))
        everything = b'\0'.join(b for _, b in blobs)
        samples = {}
        for name in ('.text', '.rodata', '.data'):
            s = rpx.by_name.get(name)
            data = bytes(s.data) if s else b''
            for off in range(0, len(data) - 64, 1024):
                c = data[off:off + 64]
                if len(set(c)) >= 24:  # padding and tables of one or two values say nothing
                    samples[c] = c[:16]
        hits = len(occurring(everything, samples))
        say('\n4. Game program bytes: %d samples of 64 bytes (code and data of Kinopio.rpx) searched in kit/sdk and'
            ' kit/bin: %d found' % (len(samples), hits))
        if hits:
            problems.append('%d samples of the game program found in the kit' % hits)
        ro = bytes(rpx.by_name['.rodata'].data)
        strings = {m.group() for m in re.finditer(rb'[\x20-\x7e]{16,}', ro)}
        texts = b'\0'.join(re.findall(rb'[\x20-\x7e]{16,}', everything))
        found = sorted(occurring(texts, {s: s[:16] for s in strings}))
        source = []
        for root in (os.path.join(src, 'upstream', 'runtime'), os.path.join(src, 'runtime'),
                     os.path.join(work, 'deps'), os.path.join(llvm, 'include')):
            for dirpath, _, names in os.walk(root):
                for n in names:
                    if n.endswith(('.c', '.cpp', '.h', '.hpp', '.inl', '.inc', '.json')):
                        with open(os.path.join(dirpath, n), 'rb') as f:
                            source.append(f.read())
        source = b'\0'.join(source)
        unexplained = [s for s in found if s not in source]
        say('\n5. Game strings of 16 characters or more: %d; also present in kit/sdk or kit/bin: %d; of those not'
            ' written anywhere in the port\'s or the libraries\' own source: %d' % (len(strings), len(found), len(unexplained)))
        lines.extend('   in our source too: ' + s.decode() for s in found if s in source)
        lines.extend('   NOT in the source: ' + s.decode() for s in unexplained)
    else:
        say('\n4. No game given (--proof-game): the byte and string search was skipped.')
    say('\nResult: ' + ('PROBLEMS: ' + '; '.join(problems) if problems else 'no game-derived content found'))
    text = '\n'.join(lines) + '\n'
    with open(os.path.join(work, 'proof.txt'), 'w', encoding='utf-8') as f:
        f.write(text)
    print(text)
    if problems:
        sys.exit('proof failed: ' + '; '.join(problems))


# ---------------------------------------------------------------- licences

def make_licences(out, kit, work, downloads):
    log('collecting licence texts')
    dest = os.path.join(out, 'licences')
    shutil.rmtree(dest, ignore_errors=True)
    up, deps = os.path.join(CT, 'upstream'), os.path.join(work, 'deps')
    third = os.path.join(up, 'runtime', 'third_party')
    xr = os.path.join(deps, 'ct_openxr_sdk-src')
    mingw = os.path.join(kit, 'toolchain', TRIPLE, 'share', 'mingw32')
    items = [  # (folder name, what it covers, [files])
        ('ZeldaWWHDRecomp', 'recompiler and runtime (MPL-2.0)', [os.path.join(up, 'LICENSE')]),
        ('Captain-Toad-port', 'this project\'s runtime and tools (MPL-2.0)', [os.path.join(CT, 'LICENSE')]),
        ('Cemu', 'GPU address library and shader decompiler (MPL-2.0)',
         [os.path.join(third, 'cemu', 'LICENSE.txt'), os.path.join(third, 'cemu', 'LICENSE-MPL-2.0.txt')]),
        ('Boost', 'container headers used by the Cemu parts (BSL-1.0)',
         [os.path.join(deps, 'zlib-src', 'contrib', 'dotzlib', 'LICENSE_1_0.txt')]),
        ('SDL3', 'window, input, audio (zlib), with hidapi (BSD choice) and yuv2rgb',
         [os.path.join(deps, 'sdl3-src', 'LICENSE.txt'), os.path.join(deps, 'sdl3-src', 'src', 'hidapi', 'LICENSE-bsd.txt'),
          os.path.join(deps, 'sdl3-src', 'src', 'video', 'yuv2rgb', 'LICENSE')]),
        ('OpenXR-loader', 'VR runtime loader (Apache-2.0), with jsoncpp (public domain / MIT)',
         [os.path.join(xr, 'LICENSE'), os.path.join(xr, 'COPYING.adoc'), os.path.join(xr, 'LICENSES', 'Apache-2.0.txt'),
          os.path.join(xr, 'LICENSES', 'MIT.txt'), os.path.join(xr, 'src', 'external', 'jsoncpp', 'LICENSE')]),
        ('glslang', 'shader compiler', [os.path.join(deps, 'glslang-src', 'LICENSE.txt')]),
        ('zlib', 'compression', [os.path.join(deps, 'zlib-src', 'LICENSE')]),
        ('LZ4', 'compression, lib folder (BSD-2-Clause)', [os.path.join(deps, 'lz4-src', 'lib', 'LICENSE')]),
        ('Zstandard', 'compression (BSD-3-Clause)', [os.path.join(deps, 'zstd-src', 'LICENSE')]),
        ('fmt', 'text formatting (MIT)', [os.path.join(third, 'fmt', 'LICENSE')]),
        ('Dear-ImGui', 'settings overlay (MIT)', [os.path.join(third, 'imgui', 'LICENSE.txt')]),
        ('ImGuizmo', 'editor handles (MIT)', [os.path.join(third, 'imguizmo', 'LICENSE')]),
        ('xxHash', 'hashing (BSD-2-Clause)', [os.path.join(third, 'xxhash', 'LICENSE')]),
        ('stb', 'image loading (MIT or public domain)', [os.path.join(third, 'stb', 'LICENSE')]),
        ('LLVM', 'compiler, linker, libc++, libunwind, compiler-rt (Apache-2.0 with LLVM exceptions)',
         [os.path.join(kit, 'toolchain', 'LICENSE.TXT')]),
        ('llvm-mingw', 'the small programs that start the compiler (ISC)',
         [os.path.join(HERE, 'files', 'llvm-mingw-wrapper-LICENSE.txt')]),
        ('mingw-w64', 'Windows headers and C runtime, winpthreads',
         [os.path.join(mingw, n) for n in (sorted(os.listdir(mingw)) if os.path.isdir(mingw) else [])]),
        ('Python', 'the Python that translates the game (PSF, with its bundled libraries)',
         [os.path.join(kit, 'python', 'LICENSE.txt')]),
        ('Launcher-parts', 'Sky Odyssey beta launcher and ps2-native-recomp (MIT)',
         [os.path.join(CT, 'launcher', 'NOTICES.md')]),
    ]
    index, missing = ['Licences of the software in this package:', ''], []
    for folder, what, files in items:
        got = []
        for f in files:
            if os.path.isfile(f):
                name = os.path.basename(f)
                if os.path.isfile(os.path.join(dest, folder, name)):
                    name = os.path.basename(os.path.dirname(f)) + '-' + name
                copy(f, os.path.join(dest, folder, name))
                got.append(name)
        if not files or len(got) < len(files):
            missing.append('%s: %s' % (folder, ', '.join(os.path.basename(f) for f in files if not os.path.isfile(f)) or 'no file'))
        index.append('  %-20s %s' % (folder, what))
    vk = os.path.join(downloads, 'vulkan-headers-1.4.363.0.tar.gz')
    if os.path.isfile(vk):
        import tarfile
        with tarfile.open(vk) as t:
            for m in t.getmembers():
                if m.isfile() and re.search(r'/(LICENSE\.md|LICENSES/[^/]+\.txt)$', m.name):
                    path = os.path.join(dest, 'Vulkan-Headers', os.path.basename(m.name))
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    with open(path, 'wb') as f:
                        f.write(t.extractfile(m).read())
        index.append('  %-20s %s' % ('Vulkan-Headers', 'declarations compiled into the runtime (Apache-2.0 / MIT)'))
    else:
        missing.append('Vulkan-Headers: ' + os.path.basename(vk))
    with open(os.path.join(dest, 'README.txt'), 'w', encoding='utf-8', newline='\r\n') as f:
        f.write('\n'.join(index) + '\n')
    for m in missing:
        print('LICENCE TEXT MISSING: ' + m)
    with open(os.path.join(work, 'licences_missing.txt'), 'w', encoding='utf-8') as f:
        f.write('\n'.join(missing) + '\n')


# ---------------------------------------------------------------- the whole kit

def units_expected(kit, work, game):
    """How many C files the translation of this game code writes (code_*.c, table.c, imports.c). The number
    depends on the profile's hooks and the game code, so it is taken from a real translation when one is given."""
    gen = os.path.join(CT, 'build', 'gen')
    if os.path.isfile(os.path.join(gen, 'captain-toad-generation.json')):
        return len([n for n in os.listdir(gen) if n.endswith('.c')])
    sys.exit('no %s: translate the game once (tools/recompile.py) so the unit count is known' % gen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', required=True)
    ap.add_argument('--llvm-zip', required=True)
    ap.add_argument('--downloads', required=True)
    ap.add_argument('--deps', default=os.path.join(CT, 'build', 'game-windows', '_deps'))
    ap.add_argument('--vulkan-include', required=True)
    ap.add_argument('--cmake-root', required=True)
    ap.add_argument('--proof-game', default=os.path.join(CT, 'game'))
    ap.add_argument('--jobs', type=int, default=os.cpu_count())
    a = ap.parse_args()
    out = os.path.abspath(a.out)
    kit, work = os.path.join(out, 'kit'), os.path.join(out, 'work')
    if ' ' in work:
        sys.exit('the output folder must have no spaces in its path (build paths are removed by prefix): ' + work)
    os.makedirs(work, exist_ok=True)
    for d in ('toolchain', 'recomp', 'sdk', 'bin', 'files'):  # kit/python is put there by build_kit.ps1
        shutil.rmtree(os.path.join(kit, d), ignore_errors=True)
    with open(os.path.join(CT, 'launcher', 'app.json'), encoding='utf-8-sig') as f:
        app = json.load(f)
    t0 = time.time()

    if os.path.isdir(os.path.join(work, 'llvm')):
        shutil.rmtree(os.path.join(work, 'llvm'))
    unpack_toolchains(a.llvm_zip, os.path.join(work, 'llvm'), os.path.join(kit, 'toolchain'))
    make_recomp(kit)
    with open(os.path.join(kit, 'recomp', 'profiles', 'captain-toad-eur-v16.json'), encoding='utf-8') as f:
        hooks = json.load(f)['hooks']
    version = app['version'] + '.0' * (2 - app['version'].count('.'))
    src, build, gen, ninja = build_runtime(a, work, hooks, version)
    manifest, runtime_objs = make_sdk(kit, work, src, build, ninja, app['version'])
    strip_paths(kit, work)
    manifest['units_expected'] = units_expected(kit, work, a.proof_game)
    with open(os.path.join(kit, 'sdk', 'sdk.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump(manifest, f, indent=1)
        f.write('\n')
    prove(kit, work, src, build, ninja, runtime_objs, os.path.join(CT, 'build', 'gen'), a.proof_game)
    make_licences(out, kit, work, a.downloads)

    # what the source package must hold: the tree as built (placeholder code and build outputs left out)
    with open(os.path.join(work, 'source_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({'upstream': tree_hashes(os.path.join(src, 'upstream')),
                   'runtime': tree_hashes(os.path.join(src, 'runtime'))}, f, indent=1)

    for dirpath, dirs, _ in os.walk(kit):
        for d in [d for d in dirs if d == '__pycache__']:
            shutil.rmtree(os.path.join(dirpath, d))
            dirs.remove(d)
    log('writing kit.json')
    files = [os.path.join(dp, n) for dp, _, ns in os.walk(kit) for n in ns if not (dp == kit and n == 'kit.json')]
    with concurrent.futures.ThreadPoolExecutor(a.jobs) as ex:
        sums = list(ex.map(sha256, files))
    with open(os.path.join(kit, 'kit.json'), 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'format': 1, 'version': app['version'],
                   'files': dict(sorted((fwd(os.path.relpath(p, kit)), s) for p, s in zip(files, sums)))}, f, indent=1)
        f.write('\n')
    total = sum(os.path.getsize(p) for p in files)
    log('kit ready: %s (%d files, %.0f MB) in %.0f s' % (kit, len(files), total / 1e6, time.time() - t0))


if __name__ == '__main__':
    main()
