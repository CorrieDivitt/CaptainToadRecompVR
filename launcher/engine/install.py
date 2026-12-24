"""Builds the game from the player's copy with the tools in <root>\\kit. Run by install.ps1:
  python install.py --root <install folder> --game <folder or .wua>
Prints @step / @progress lines; exit 0 done, 1 failed, 2 this copy is not accepted. Writes only under <root>\\data.
Steps already done with the same inputs are skipped, so a stopped or failed build continues where it was."""
import argparse
import ctypes
import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import romcheck
from romcheck import Refused, long_path

STEPS = [('check', 'Checking your copy'), ('game', 'Preparing the game files'),
         ('translate', 'Turning the game into a PC program'), ('compile', 'Building the program'),
         ('finish', 'Finishing')]
BELOW_NORMAL = 0x00004000
NO_WINDOW = 0x08000000


class Failed(Exception):
    """A plain-language reason why the build stopped."""


_out_lock = threading.Lock()


def say(text):
    with _out_lock:
        print(text, flush=True)


def step(i, state, text=None):
    say('@step %s %s %d %d %s' % (STEPS[i][0], state, i + 1, len(STEPS), text or STEPS[i][1]))


def progress(value, text):
    say('@progress %d %s' % (value, text))


# ---------------------------------------------------------------- small file helpers
def sha_file(path):
    h = hashlib.sha256()
    with open(long_path(path), 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def sha_of(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode('utf-8')).hexdigest()


def read_json(path):
    try:
        with open(long_path(path), encoding='utf-8-sig') as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def replace(src, dst):
    """os.replace, waiting out a virus scanner that still holds the new file."""
    for attempt in range(20):
        try:
            os.replace(long_path(src), long_path(dst))
            return
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def write_json(path, value):
    with open(long_path(path + '.new'), 'w', encoding='utf-8') as f:
        json.dump(value, f, indent=2)
    replace(path + '.new', path)


def size_of(path):
    try:
        return os.path.getsize(long_path(path))
    except OSError:
        return -1


def remove_tree(path):
    """Deletes a folder; a link or junction is removed itself, never followed."""
    p = long_path(path)
    if not os.path.lexists(p):
        return
    if os.path.isjunction(p) or os.path.islink(p):
        os.rmdir(p)
        return
    for attempt in range(5):
        try:
            shutil.rmtree(p)
            return
        except OSError:
            if attempt == 4:
                raise
            time.sleep(0.5)


def makedirs(path):
    os.makedirs(long_path(path), exist_ok=True)


# ---------------------------------------------------------------- the kit
def verify_kit(kit):
    """Every file listed in kit.json is there with its SHA-256. Returns (kit version, {path: sha})."""
    manifest = read_json(os.path.join(kit, 'kit.json'))
    if not isinstance(manifest, dict) or 'files' not in manifest:
        raise Failed('The file kit\\kit.json is missing or damaged. Unzip the launcher again; your antivirus may have '
                     'removed it.')
    files = manifest['files']
    if isinstance(files, list):
        files = {f['path']: f['sha256'] for f in files}
    files = {k.replace('\\', '/'): str(v.get('sha256') if isinstance(v, dict) else v).lower() for k, v in files.items()}

    def check(item):
        rel, sha = item
        try:
            return None if sha_file(os.path.join(kit, *rel.split('/'))) == sha else (rel, 'changed')
        except OSError:
            return (rel, 'missing')
    with ThreadPoolExecutor(8) as ex:
        bad = [b for b in ex.map(check, sorted(files.items())) if b]
    if bad:
        for rel, what in bad[:20]:
            say('kit: %s is %s' % (rel, what))
        rel, what = bad[0]
        more = ' (and %d more)' % (len(bad) - 1) if len(bad) > 1 else ''
        raise Failed('A file of the launcher is %s: kit\\%s%s. Your antivirus may have removed or blocked it. Check its '
                     'history, allow the launcher folder, then unzip the launcher again.' % (what, rel.replace('/', '\\'), more))
    return str(manifest.get('version', '')), files


def clean_environment(kit, tmp):
    """The only variables the build tools see. Nothing of the player's PATH, PYTHON*, CPATH, INCLUDE, LIB..."""
    root = os.environ.get('SystemRoot') or os.environ.get('SYSTEMROOT') or r'C:\Windows'
    env = {'SystemRoot': root, 'windir': root, 'SystemDrive': os.path.splitdrive(root)[0],
           'ComSpec': os.path.join(root, 'System32', 'cmd.exe'),
           'PATH': ';'.join([os.path.join(kit, 'toolchain', 'bin'), os.path.join(root, 'System32'), root]),
           'PATHEXT': '.COM;.EXE;.BAT;.CMD', 'TEMP': tmp, 'TMP': tmp}
    for name in ('NUMBER_OF_PROCESSORS', 'PROCESSOR_ARCHITECTURE'):
        if os.environ.get(name):
            env[name] = os.environ[name]
    return env


def job_count():
    cores = os.cpu_count() or 1
    jobs = max(1, cores - 1)

    class Memory(ctypes.Structure):
        _fields_ = [('length', ctypes.c_uint32), ('load', ctypes.c_uint32)] + \
                   [(n, ctypes.c_uint64) for n in ('total', 'avail', 'page', 'availpage', 'virt', 'availvirt', 'ext')]
    m = Memory()
    m.length = ctypes.sizeof(m)
    if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
        free = min(m.avail, m.availpage) / 2**30
        jobs = min(jobs, max(1, int((free - 0.5) / 0.6)))        # up to about 0.5 GB for each compiler
    return jobs


def tool_path(kit, exe):
    exe = exe.replace('{kit}', kit).replace('{sdk}', os.path.join(kit, 'sdk')).replace('/', '\\')
    for base in ('', kit, os.path.join(kit, 'sdk'), os.path.join(kit, 'toolchain'), os.path.join(kit, 'toolchain', 'bin')):
        p = os.path.normpath(os.path.join(base, exe) if base else exe)
        if os.path.isabs(p) and os.path.isfile(long_path(p)):
            return p
    raise Failed('The compiler is missing from the launcher (%s). Unzip the launcher again; your antivirus may have '
                 'removed it.' % os.path.basename(exe))


def fill(arg, values):
    for name, value in values.items():
        arg = arg.replace('{%s}' % name, value)
    return arg


# ---------------------------------------------------------------- the game folder
def prepare_game(plan, data, root_game):
    """Writes data\\game from a base + update or a .wua, through data\\game.new. Files already copied are kept."""
    files = sorted((rel, size) for rel, size, _, _ in plan['files'].values())
    sources = []
    if plan['kind'] == 'wua':
        st = os.stat(long_path(plan['chosen']))
        sources = [st.st_size, st.st_mtime_ns]
    else:
        sources = sorted((size, os.stat(long_path(t.files[k][2])).st_mtime_ns)
                         for _, size, t, k in plan['files'].values())
    key = sha_of([plan['profile']['rpx_sha256'], files, sources])
    stamp = os.path.join(data, 'game.json')

    def complete(folder):
        return all(size_of(os.path.join(folder, *rel.split('/'))) == size for rel, size in files)
    if (read_json(stamp) or {}).get('key') == key and complete(root_game):
        say('the game folder is already there')
        return
    new = root_game + '.new'
    new_stamp = os.path.join(data, 'game.new.json')
    if (read_json(new_stamp) or {}).get('key') != key:
        remove_tree(new)
        makedirs(new)
        write_json(new_stamp, {'key': key})
    total = sum(size for _, size in files) or 1
    need = total - sum(max(0, size_of(os.path.join(new, *rel.split('/')))) for rel, _ in files)
    free = shutil.disk_usage(data).free
    if free < need + (600 << 20):
        raise Failed('There is not enough free space: about %.1f GB is needed and the drive has %.1f GB.'
                     % ((need + (600 << 20)) / 2**30, free / 2**30))
    done, last = 0, 0.0
    # in archive order: each block of a .wua is then unpacked once
    order = sorted(plan['files'].values(), key=lambda f: f[2].arc.files[f[2].files[f[3]][2]][0] if f[2].arc else 0)
    for rel, size, title, lower in order:
        dest = os.path.join(new, *rel.split('/'))
        if size_of(dest) != size:
            makedirs(os.path.dirname(dest))
            got = 0
            try:
                with open(long_path(dest + '.part'), 'wb') as out:
                    for chunk in title.chunks(lower):
                        out.write(chunk)
                        got += len(chunk)
            except romcheck.wua.BadArchive as e:
                raise Failed('The .wua file could not be read: %s.' % e)
            if got != size:
                raise Failed('A game file changed while it was copied: %s. Try again.' % rel)
            replace(dest + '.part', dest)
        done += size
        if time.monotonic() - last > 0.5:
            last = time.monotonic()
            progress(5 + 12 * done // total, 'Unpacking the game: %d of %d MB' % (done >> 20, total >> 20))
    rpx = plan['profile'].get('rpx', 'Kinopio.rpx')
    if sha_file(os.path.join(new, 'code', rpx)) != plan['profile']['rpx_sha256']:
        remove_tree(new)
        raise Failed('The copied program file is damaged. Try again.')
    if os.path.exists(long_path(stamp)):
        os.remove(long_path(stamp))
    remove_tree(root_game)
    replace(new, root_game)
    write_json(stamp, {'key': key})
    os.remove(long_path(new_stamp))


# ---------------------------------------------------------------- translate, compile, link
def translate(kit, work, game_dir, plan, key, env):
    gen = os.path.join(work, 'gen')
    stamp = os.path.join(work, 'gen.json')
    old = read_json(stamp) or {}
    if old.get('key') == key and old.get('files') and \
            all(os.path.isfile(long_path(os.path.join(gen, n))) and sha_file(os.path.join(gen, n)) == s
                for n, s in old['files'].items()):
        say('the translation is already done')
        return old['files']
    new = gen + '.new'
    remove_tree(new)
    remove_tree(gen)
    recomp = os.path.join(kit, 'recomp')
    cmd = [sys.executable, '-I', '-B', os.path.join(recomp, 'tools', 'recompile.py'), '--upstream', recomp,
           '--game', game_dir, '--profile', plan['profile_path'], '--output', new]
    p = subprocess.Popen(cmd, env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                         creationflags=BELOW_NORMAL | NO_WINDOW)
    start, done = time.monotonic(), threading.Event()

    def tick():                                 # the translator says little while it works
        while not done.wait(2):
            progress(18 + min(11, int((time.monotonic() - start) / 6)), 'Translating (about a minute)')
    threading.Thread(target=tick, daemon=True).start()
    tail = []
    for line in p.stdout:
        line = line.decode('utf-8', 'replace').rstrip()
        tail = (tail + [line])[-40:]
    code = p.wait()
    done.set()
    if code:
        for line in tail:
            say(line)
        raise Failed('Translating the game did not work. The log in the logs folder has the details.')
    replace(new, gen)
    files = {n: sha_file(os.path.join(gen, n)) for n in sorted(os.listdir(long_path(gen)))
             if os.path.isfile(long_path(os.path.join(gen, n)))}
    write_json(stamp, {'key': key, 'files': files})
    return files


def compile_all(kit, work, sdk, gen_files, kit_key, env):
    gen, objdir = os.path.join(work, 'gen'), os.path.join(work, 'obj')
    makedirs(objdir)
    sources = [n for n in gen_files if n.endswith('.c')]
    expected = sdk.get('units_expected')
    if expected and len(sources) != int(expected):
        raise Failed('The translated game has %d parts where %d were expected: the launcher files do not fit together. '
                     'Unzip the launcher again.' % (len(sources), int(expected)))
    exe = tool_path(kit, sdk['compile']['exe'])
    headers = {n: s for n, s in gen_files.items() if n.endswith('.h')}
    base_key = [kit_key, sdk['compile'], headers]
    sources.sort(key=lambda n: -size_of(os.path.join(gen, n)))          # largest first: no long tail
    objs = {n: os.path.join(objdir, os.path.splitext(n)[0] + '.o') for n in sources}
    keys = {n: sha_of(base_key + [gen_files[n]]) for n in sources}

    def done_already(n):
        rec = read_json(objs[n] + '.json')
        return bool(rec) and rec.get('key') == keys[n] and size_of(objs[n]) == rec.get('bytes')
    todo = [n for n in sources if not done_already(n)]
    total, count = len(sources), len(sources) - len(todo)
    jobs = job_count()
    say('compiling %d of %d parts with %d at a time' % (len(todo), total, jobs))
    progress(30 + 63 * count // total, '%d of %d parts' % (count, total))
    lock, running, stop = threading.Lock(), set(), threading.Event()
    failures = []

    def one(n):
        nonlocal count
        if stop.is_set():
            return
        values = {'gen': gen, 'sdk': os.path.join(kit, 'sdk'), 'kit': kit,
                  'out': objs[n] + '.tmp', 'src': os.path.join(gen, n)}
        cmd = [exe] + [fill(a, values) for a in sdk['compile']['args']]
        p = subprocess.Popen(cmd, env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                             creationflags=BELOW_NORMAL | NO_WINDOW)
        with lock:
            running.add(p)
        out = p.communicate()[0]
        with lock:
            running.discard(p)
            if p.returncode or size_of(objs[n] + '.tmp') <= 0:
                if not stop.is_set():
                    failures.append((n, p.returncode, out.decode('utf-8', 'replace')[-3000:]))
                return
        replace(objs[n] + '.tmp', objs[n])
        write_json(objs[n] + '.json', {'key': keys[n], 'bytes': size_of(objs[n])})
        with lock:
            count += 1
            progress(30 + 63 * count // total, '%d of %d parts' % (count, total))

    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(one, todo))
    if failures:                                # once more, one at a time: the usual cause is a lack of memory
        again = [f[0] for f in failures]
        say('retrying %d part(s) one at a time' % len(again))
        failures.clear()
        for n in again:
            one(n)
            if failures:
                stop.set()
                break
    if failures:
        n, code, out = failures[0]
        say(out)
        raise Failed('Building the program did not work (part %s, code %s). The log in the logs folder has the details.'
                     % (n, code))
    return [objs[n] for n in sorted(sources)]


def link(kit, work, runtime, sdk, objs, env):
    exe = tool_path(kit, sdk['link']['exe'])
    out = os.path.join(runtime, 'wwhd.new.exe')
    values = {'sdk': os.path.join(kit, 'sdk'), 'kit': kit, 'gen': os.path.join(work, 'gen'), 'out': out}
    args = []
    for a in sdk['link']['args']:
        if a == '{objs}':
            args += objs
        else:
            args.append(fill(a, values))
    rsp = os.path.join(work, 'link.rsp')        # hundreds of objects: too long for a command line
    with open(long_path(rsp), 'w', encoding='utf-8') as f:
        f.write('\n'.join('"%s"' % a.replace('\\', '/').replace('"', '\\"') for a in args))
    p = subprocess.run([exe, '@' + rsp], env=env, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       creationflags=BELOW_NORMAL | NO_WINDOW)
    if p.returncode or size_of(out) <= 0:
        say(p.stdout.decode('utf-8', 'replace')[-4000:])
        raise Failed('Putting the program together did not work (code %d). The log in the logs folder has the details.'
                     % p.returncode)
    return out


def put_exe(new, exe):
    try:
        replace(new, exe)
    except PermissionError:
        raise Failed('The game program cannot be replaced. Close the game and build again.')


def copy_dlls(kit, runtime):
    out = {}
    bin_dir = os.path.join(kit, 'bin')
    for name in sorted(os.listdir(long_path(bin_dir))):
        src, dst = os.path.join(bin_dir, name), os.path.join(runtime, name)
        out[name] = sha_file(src)
        if size_of(dst) >= 0 and sha_file(dst) == out[name]:
            continue
        shutil.copyfile(long_path(src), long_path(dst + '.new'))
        put_exe(dst + '.new', dst)
    return out


# ---------------------------------------------------------------- the run
def build(root, game, current):
    kit = os.path.join(root, 'kit')
    data = os.path.join(root, 'data')
    work, runtime = os.path.join(data, 'work'), os.path.join(data, 'runtime')
    tmp = os.path.join(work, 'tmp')
    exe = os.path.join(runtime, 'wwhd.exe')
    marker_path = os.path.join(data, 'engine_build.json')

    current[0] = 0
    step(0, 'start')
    progress(1, 'Checking the launcher files')
    version, kit_files = verify_kit(kit)
    sdk = read_json(os.path.join(kit, 'sdk', 'sdk.json'))
    if not sdk or sdk.get('format') != 1 or 'compile' not in sdk or 'link' not in sdk:
        raise Failed('The file kit\\sdk\\sdk.json is missing or damaged. Unzip the launcher again.')
    progress(3, 'Checking your copy')
    plan = romcheck.inspect(game, kit)
    info = romcheck.answer(plan)
    say('copy: %s, %s, version %s' % (plan['shape'] if plan['kind'] != 'wua' else 'wua', info['region'], info['version']))
    step(0, 'done')

    makedirs(tmp)
    makedirs(runtime)
    env = clean_environment(kit, tmp)
    os.environ['TEMP'] = os.environ['TMP'] = tmp
    lock = open(long_path(os.path.join(work, 'lock')), 'a+b')
    import msvcrt
    try:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError:
        raise Failed('Another build of this folder is still running. Wait for it, or restart the PC.')

    current[0] = 1
    step(1, 'start')
    progress(5, 'Preparing the game files')
    own_game = os.path.join(data, 'game')
    if plan['shape'] == 'merged' and plan['kind'] == 'folder':
        game_dir, game_entry = plan['base'].label, plan['base'].label
        inside = os.path.normcase(game_dir).startswith(os.path.normcase(data) + os.sep)
        if inside:
            game_entry = os.path.relpath(game_dir, data)
    else:
        prepare_game(plan, data, own_game)
        game_dir, game_entry = own_game, 'game'
    step(1, 'done')

    rpx_sha = plan['profile']['rpx_sha256']
    kit_key = sha_of(kit_files)
    inputs = {'kit': kit_key, 'rpx': rpx_sha, 'profile': sha_file(plan['profile_path'])}
    old = read_json(marker_path) or {}
    built = old.get('inputs') == inputs and size_of(exe) >= 0 and sha_file(exe) == old.get('exe_sha256')
    if built:
        for i in (2, 3):
            current[0] = i
            step(i, 'start')
            say('already built from the same files')
            step(i, 'done')
        current[0] = 4
        step(4, 'start')
    else:
        current[0] = 2
        step(2, 'start')
        progress(18, 'Translating (about a minute)')
        gen_files = translate(kit, work, game_dir, plan, sha_of([inputs, sys.version]), env)
        step(2, 'done')
        current[0] = 3
        step(3, 'start')
        objs = compile_all(kit, work, sdk, gen_files, kit_key, env)
        step(3, 'done')
        current[0] = 4
        step(4, 'start')
        progress(94, 'Putting the program together')
        new = link(kit, work, runtime, sdk, objs, env)
        if os.path.exists(long_path(marker_path)):
            os.remove(long_path(marker_path))
        put_exe(new, exe)
    dlls = copy_dlls(kit, runtime)
    if size_of(exe) <= 0:
        raise Failed('The program was built and then disappeared. Your antivirus has probably removed '
                     'data\\runtime\\wwhd.exe: allow the launcher folder and build again.')
    write_json(os.path.join(data, 'engine.json'),
               {'gameDir': game_entry, 'region': info['region'], 'version': info['version'],
                'profile': plan['profile']['name'], 'kind': plan['kind']})
    write_json(marker_path, {'format': 1, 'version': version, 'inputs': inputs, 'exe_sha256': sha_file(exe),
                             'dlls': dlls, 'built': time.strftime('%Y-%m-%dT%H:%M:%S')})
    lock.close()
    try:
        remove_tree(work)
        remove_tree(own_game + '.new')
        if game_entry != 'game' and not os.path.normcase(game_dir).startswith(os.path.normcase(own_game)):
            remove_tree(own_game)               # left from an earlier build from another kind of copy
            if os.path.exists(long_path(os.path.join(data, 'game.json'))):
                os.remove(long_path(os.path.join(data, 'game.json')))
    except OSError as e:
        say('not everything temporary could be deleted: %s' % e)
    step(4, 'done')
    progress(100, 'Done')


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    sys.stderr = sys.stdout
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True)
    ap.add_argument('--game', required=True)
    args = ap.parse_args()
    current = [0]
    try:
        build(os.path.abspath(args.root), args.game, current)
        return 0
    except Refused as e:
        step(current[0], 'fail', str(e))
        return 2
    except Failed as e:
        step(current[0], 'fail', str(e))
    except OSError as e:
        traceback.print_exc(file=sys.stdout)
        if e.errno == errno.ENOSPC or getattr(e, 'winerror', 0) in (39, 112):
            step(current[0], 'fail', 'The drive is full. Free some space and build again.')
        else:
            step(current[0], 'fail', 'A file could not be written or read (%s: %s). A virus scanner or OneDrive may be '
                 'holding it; try again.' % (e.strerror or type(e).__name__, os.path.basename(str(e.filename or ''))))
    except Exception as e:
        traceback.print_exc(file=sys.stdout)
        step(current[0], 'fail', 'The build stopped with an unexpected error (%s). The log in the logs folder has the '
             'details.' % type(e).__name__)
    return 1


if __name__ == '__main__':
    sys.exit(main())
