"""Fast tests of the copy check and of the install engine's steps, on made-up data (no game, no compiler).
  python selftest_engine.py <empty work folder>      (run by selftest.ps1). Exit 1 if a check fails."""
import contextlib
import hashlib
import io
import json
import os
import shutil
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.dont_write_bytecode = True
import install
import romcheck

fails = count = 0


def check(name, ok, info=''):
    global fails, count
    count += 1
    fails += not ok
    print('  %s  %s%s' % ('ok  ' if ok else 'FAIL', name, '' if ok else '   (%s)' % info))


def write(path, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'wb') as f:
        f.write(data)


def write_json(path, value):
    write(path, json.dumps(value).encode('utf-8'))


RPX = {'EU': b'eu program v16 ' * 100, 'US': b'us program v16 ' * 100}
LOW = {'EU': '10180700', 'US': '10180600', 'JP': '10180500'}
CONTENT = {'content/a/big.szs': bytes(range(256)) * 700, 'content/a/small.szs': b'small', 'content/b/extra.bin': b'x' * 70000}
CONTENT.update({'content/c/%d.szs' % i: b'data %d' % i for i in range(8)})
PATCH = {'content/a/small.szs': b'small, updated', 'content/a/patch.szs': b'patch'}


def app(tid, ver):
    return ('<app><title_id>%s</title_id><title_version>%04X</title_version></app>' % (tid, ver)).encode()


def meta(tid, ver, name='Captain Toad'):
    return ('<menu><title_version>%d</title_version><title_id>%s</title_id><longname_en>%s</longname_en></menu>'
            % (ver, tid, name)).encode()


def base_files(r):
    t = '00050000' + LOW[r]
    return dict(CONTENT, **{'code/app.xml': app(t, 0), 'code/cos.xml': b'c', 'code/Kinopio.rpx': b'old program',
                            'meta/meta.xml': meta(t, 0)})


def update_files(r):
    return dict(PATCH, **{'code/app.xml': app('0005000E' + LOW[r], 16), 'code/cos.xml': b'cc',
                          'code/Kinopio.rpx': RPX.get(r, b'jp'), 'meta/meta.xml': meta('00050000' + LOW[r], 16)})


def merged_files(r):
    return dict(base_files(r), **update_files(r))


def tree(folder, files):
    for rel, data in files.items():
        write(os.path.join(folder, *rel.split('/')), data)
    return folder


def make_kit(kit):
    for r, name in (('EU', 'CT-EUR-v16'), ('US', 'CT-USA-v16')):
        write_json(os.path.join(kit, 'recomp', 'profiles', name.lower() + '.json'),
                   {'name': name, 'title_id': '00050000' + LOW[r], 'update_title_id': '0005000e' + LOW[r],
                    'update_version': 16, 'rpx': 'Kinopio.rpx', 'rpx_sha256': hashlib.sha256(RPX[r]).hexdigest()})
        write_json(os.path.join(kit, 'files', name + '.json'),
                   {'format': 1, 'files': {k: len(v) for k, v in merged_files(r).items()}})


def make_wua(path, titles):
    """titles: {folder name: {path: bytes}}"""
    try:
        from compression import zstd
    except ImportError:
        zstd = None
    root = {}
    for top, files in titles.items():
        for rel, data in files.items():
            node = root
            parts = [top] + rel.split('/')
            for p in parts[:-1]:
                node = node.setdefault(p, {})
            node[parts[-1]] = data
    names, data, entries, queue = bytearray(), bytearray(), [], [('', root)]
    nxt, i = 1, 0
    while i < len(queue):                       # breadth first: the children of a folder lie together
        name, node = queue[i]
        i += 1
        off = 0x7FFFFFFF
        if name:
            off = len(names)
            names += bytes([len(name)]) + name.encode('cp1252')
        if isinstance(node, dict):
            entries.append((off, nxt, len(node), 0))
            nxt += len(node)
            queue += sorted(node.items())
        else:
            entries.append((off | 0x80000000, len(data), len(node), 0))
            data += node
    if zstd is None:
        data += bytes(-len(data) % 65536)
    out, sizes = bytearray(), []
    for i in range(0, len(data), 65536):
        block = bytes(data[i:i + 65536])
        if zstd:
            packed = zstd.compress(block)
            if len(packed) < 65536:
                block = packed
        sizes.append(len(block))
        out += block
    records, pos = bytearray(), 0
    for i in range(0, len(sizes), 16):
        group = sizes[i:i + 16]
        records += struct.pack('>Q16H', pos, *([s - 1 for s in group] + [0] * (16 - len(group))))
        pos += sum(group)
    treeb = b''.join(struct.pack('>IIII', *e) for e in entries)
    secs, blob = [], bytearray()
    for part in (out, records, names, treeb, b'', b''):
        secs += [len(blob), len(part)]
        blob += part
    total = len(blob) + 144
    write(path, bytes(blob) + struct.pack('>12Q', *secs) + bytes(32) + struct.pack('>QII', total, 0x61BF3A01, 0x169F52D6))


def rom_tests(work, kit):
    print('copy check')
    n = [0]

    def fresh():
        n[0] += 1
        return os.path.join(work, 'r%d' % n[0])

    def look(path):
        try:
            return romcheck.answer(romcheck.inspect(path, kit))
        except romcheck.Refused as e:
            return dict(ok=False, reason=str(e), region='', kind='')

    def accepts(name, path, region, kind):
        a = look(path)
        check(name, a['ok'] and a['region'] == region and a['kind'] == kind, a)

    def refuses(name, path, words):
        a = look(path)
        check(name, not a['ok'] and words.lower() in a['reason'].lower(), a['reason'])

    for r, region in (('EU', 'Europe'), ('US', 'USA')):
        d = tree(fresh(), merged_files(r))
        accepts('merged folder, ' + region, d, region, 'folder')
    accepts('a folder inside it chosen', os.path.join(d, 'content'), 'USA', 'folder')
    pair = fresh()
    b, u = tree(os.path.join(pair, 'the base'), base_files('EU')), tree(os.path.join(pair, 'the update'), update_files('EU'))
    accepts('base + update: their parent', pair, 'Europe', 'pair')
    accepts('base + update: the base chosen', b, 'Europe', 'pair')
    accepts('base + update: the update chosen', u, 'Europe', 'pair')
    cemu = fresh()
    c = tree(os.path.join(cemu, 'mlc01', 'usr', 'title', '00050000', LOW['US']), base_files('US'))
    tree(os.path.join(cemu, 'mlc01', 'usr', 'title', '0005000e', LOW['US']), update_files('US'))
    for name, p in (('Cemu folder', cemu), ('mlc01', os.path.join(cemu, 'mlc01')), ('base title', c)):
        accepts('Cemu layout: %s chosen' % name, p, 'USA', 'pair')
    lone = fresh()
    refuses('update 16 missing', tree(os.path.join(lone, 'g'), base_files('EU')), 'update 16 is missing')
    old = dict(update_files('EU'), **{'code/app.xml': app('0005000E' + LOW['EU'], 8), 'code/Kinopio.rpx': b'v8'})
    both = fresh()
    tree(os.path.join(both, 'b'), base_files('EU'))
    tree(os.path.join(both, 'u'), old)
    refuses('an older update', both, 'update 16 is missing')
    refuses('base game missing', tree(os.path.join(fresh(), 'u'), update_files('EU')), 'base game is missing')
    d = tree(fresh(), merged_files('EU'))
    os.remove(os.path.join(d, 'content', 'b', 'extra.bin'))
    refuses('a file missing, named', d, '1 file is missing (extra.bin)')
    write(os.path.join(d, 'content', 'b', 'extra.bin'), b'')
    refuses('a zero-byte file', d, 'empty')
    d = tree(fresh(), dict(merged_files('EU'), **{'code/Kinopio.rpx': b'modded'}))
    refuses('changed program file', d, 'changed or damaged')
    refuses('Japanese copy', tree(fresh(), merged_files('JP')), 'japanese')
    d = tree(fresh(), {'code/app.xml': app('0005000010143500', 16), 'code/x.rpx': b'x',
                       'meta/meta.xml': meta('0005000010143500', 16, 'Another Game'), 'content/c': b'c'})
    refuses('another game, named', d, 'another game')
    d = fresh()
    write(os.path.join(d, 'disc.wux'), b'WUX0')
    refuses('encrypted disc image (file)', os.path.join(d, 'disc.wux'), 'encrypted')
    refuses('encrypted disc image (folder)', d, 'encrypted')
    d = fresh()
    write(os.path.join(d, 'title.tmd'), b't')
    write(os.path.join(d, '00000000.app'), b't')
    refuses('download package (NUS) folder', d, 'extracted folder or a .wua')
    d = fresh()
    os.makedirs(d)
    refuses('an empty folder', d, 'no game was found')
    wu = os.path.join(fresh(), 'my game.wua')
    titles = {'00050000%s_v0' % LOW['US']: base_files('US'), '0005000e%s_v16' % LOW['US']: update_files('US')}
    make_wua(wu, titles)
    accepts('.wua with base + update 16', wu, 'USA', 'wua')
    only = os.path.join(fresh(), 'base only.wua')
    make_wua(only, {'00050000%s_v0' % LOW['US']: base_files('US')})
    refuses('.wua without the update', only, 'update 16 is missing')
    with open(wu, 'rb') as f:
        cut = f.read()[:-100]
    write(wu + '2.wua', cut)
    refuses('a cut off .wua', wu + '2.wua', 'could not be read')
    return pair, wu


FAKE_RECOMP = '''import os, sys
out = sys.argv[sys.argv.index('--output') + 1]
os.makedirs(out)
for n in ['funcs.h'] + ['code_%03d.c' % i for i in range(6)]:
    open(os.path.join(out, n), 'w').write(n + ' ' * len(n))
'''
FAKE_CC = '''import os, sys
kit, src, out = sys.argv[1:4]
bad = [k for k in ('CPATH', 'INCLUDE', 'LIB', 'PYTHONPATH', 'TT_LEAK') if k in os.environ]
if bad or (os.path.basename(src) == 'code_003.c' and os.path.exists(os.path.join(kit, '..', 'break'))):
    sys.exit('refused: %s' % bad)
os.makedirs(os.path.join(kit, '..', 'compiled'), exist_ok=True)    # one file each: they run at the same time
open(os.path.join(kit, '..', 'compiled', os.path.basename(src)), 'w').close()
open(out, 'w').write('obj of ' + os.path.basename(src))
'''


def install_tests(work, kit, pair, wu):
    print('install engine (made-up kit: no real compiler)')
    root = os.path.join(work, "i's [1] \u00e9")
    k = os.path.join(root, 'kit')
    shutil.copytree(kit, k)
    write(os.path.join(k, 'recomp', 'tools', 'recompile.py'), FAKE_RECOMP.encode())
    write(os.path.join(k, 'fakecc.py'), FAKE_CC.encode())
    write(os.path.join(k, 'bin', 'x.dll'), b'dll')
    write_json(os.path.join(k, 'sdk', 'sdk.json'),
               {'format': 1, 'units_expected': 6, 'link': {'exe': sys.executable, 'args': ['{objs}']},
                'compile': {'exe': sys.executable, 'args': ['-I', '-B', '{kit}/fakecc.py', '{kit}', '{src}', '{out}']}})
    files = {}
    for dp, _, names in os.walk(k):
        for name in names:
            p = os.path.join(dp, name)
            files[os.path.relpath(p, k).replace(os.sep, '/')] = install.sha_file(p)
    write_json(os.path.join(k, 'kit.json'), {'format': 1, 'version': 't', 'files': files})

    def fake_link(kit_, work_, runtime, sdk, objs, env):
        out = os.path.join(runtime, 'wwhd.new.exe')
        write(out, ''.join(open(o).read() for o in objs).encode())
        return out
    install.link = fake_link

    def run(game):
        log = os.path.join(root, 'compiled')
        shutil.rmtree(log, ignore_errors=True)
        out = io.StringIO()
        argv = sys.argv
        sys.argv = ['install.py', '--root', root, '--game', game]
        saved = dict(os.environ)
        os.environ.update(CPATH='x', INCLUDE='x', LIB='x', TT_LEAK='x')
        stream = io.TextIOWrapper(io.BytesIO(), encoding='utf-8')
        stream.write = out.write
        real = sys.stdout, sys.stderr
        sys.stdout = stream
        try:
            code = install.main()
        finally:
            sys.stdout, sys.stderr = real
            sys.argv = argv
            os.environ.clear()
            os.environ.update(saved)
        compiled = os.listdir(log) if os.path.exists(log) else []
        return code, out.getvalue(), compiled

    data = os.path.join(root, 'data')
    exe = os.path.join(data, 'runtime', 'wwhd.exe')
    write(os.path.join(root, 'break'), b'')
    code, out, compiled = run(pair)
    check('a failing part: exit 1 and a @step fail line', code == 1 and '@step compile fail 4 5' in out, out[-600:])
    check('game files written, no temp folder left',
          os.path.isfile(os.path.join(data, 'game', 'content', 'a', 'patch.szs'))
          and not os.path.exists(os.path.join(data, 'game.new')) and not os.path.exists(exe))
    with open(os.path.join(data, 'game', 'content', 'a', 'small.szs'), 'rb') as f:
        check('the update\'s file wins', f.read() == PATCH['content/a/small.szs'])
    os.remove(os.path.join(root, 'break'))
    code, out, compiled = run(pair)
    check('resume: only the unfinished parts are compiled', code == 0 and 'the translation is already done' in out
          and 'the game folder is already there' in out and 1 <= len(compiled) < 6 and 'code_003.c' in compiled,
          (code, compiled, out[-600:]))
    info = install.read_json(os.path.join(data, 'engine.json'))
    check('engine.json, marker, DLL, work folder cleaned',
          info and info['gameDir'] == 'game' and os.path.isfile(os.path.join(data, 'engine_build.json'))
          and os.path.isfile(os.path.join(data, 'runtime', 'x.dll')) and not os.path.exists(os.path.join(data, 'work')))
    code, out, compiled = run(pair)
    check('again: everything skipped', code == 0 and not compiled and 'already built' in out, out[-600:])
    d = tree(os.path.join(work, 'merged \u00fc (2)'), merged_files('EU'))
    code, out, compiled = run(d)
    info = install.read_json(os.path.join(data, 'engine.json'))
    check('merged folder: used in place, old copy removed', code == 0 and info['gameDir'] == d
          and not os.path.exists(os.path.join(data, 'game')), (info, out[-600:]))
    code, out, compiled = run(wu)
    check('.wua: unpacked and built', code == 0 and len(compiled) == 6
          and os.path.getsize(os.path.join(data, 'game', 'content', 'b', 'extra.bin')) == 70000, out[-900:])
    code, out, _ = run(os.path.join(work, 'nothing'))
    check('a refused copy: exit 2', code == 2 and '@step check fail' in out, out)
    write(os.path.join(k, 'bin', 'x.dll'), b'changed')
    code, out, _ = run(pair)
    check('a changed kit file is named', code == 1 and 'kit\\bin\\x.dll' in out and 'antivirus' in out, out)
    os.remove(os.path.join(k, 'bin', 'x.dll'))
    code, out, _ = run(pair)
    check('a removed kit file is named', code == 1 and 'is missing: kit\\bin\\x.dll' in out, out)


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    work = os.path.abspath(sys.argv[1])
    os.makedirs(work, exist_ok=True)
    kit = os.path.join(work, 'kit')
    make_kit(kit)
    pair, wu = rom_tests(work, kit)
    install_tests(work, kit, pair, wu)
    print('engine: %d checks, %d failed' % (count, fails))
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
