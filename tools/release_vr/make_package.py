#!/usr/bin/env python3
"""Assemble TreasureTrackerVR-<version>.zip from an allow-list, read it back and delete it if anything in it
must not be published (check_release.py). Run through make_package.ps1."""
import argparse
import hashlib
import json
import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import check_release

START = 'Start Treasure Tracker VR.cmd'     # ct/launcher -> the top of the zip
LAUNCHER = ['app.json', 'check_rom.ps1', 'core.ps1', 'get_art.ps1', 'install.ps1', 'launcher.ps1', 'window.xaml',
            'NOTICES.md', 'icon.ico', 'engine/install.py', 'engine/romcheck.py', 'engine/wua.py']
# in ct/launcher but not for the tester: stand-ins used without a kit, tests, notes for developers
NOT_SHIPPED = ['install_sim.ps1', 'check_rom_basic.ps1', 'selftest.ps1', 'engine/selftest_engine.py', 'KIT.md',
               '.gitattributes']
CRLF = ('.cmd', '.ps1', '.txt', '.md', '.xaml')


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    with open(path, 'rb') as f:
        data = f.read()
    return data


def walk(root):
    for dirpath, dirs, names in os.walk(root):
        dirs[:] = sorted(d for d in dirs if d != '__pycache__')
        for n in sorted(names):
            full = os.path.join(dirpath, n)
            yield os.path.relpath(full, root).replace(os.sep, '/'), full


def entries(a, app):
    """[(name in the zip, bytes)]; stops on anything that does not fit the allow-list."""
    problems, out = [], []

    def add(name, data, text=False):
        if text:
            data = data.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')
        out.append((name, data))

    launcher = os.path.join(CT, 'launcher')
    present = {rel for rel, _ in walk(launcher)}
    for rel in sorted(present - set(LAUNCHER) - set(NOT_SHIPPED) - {START}):
        problems.append('launcher/%s is neither on the allow-list nor on the list of files left out '
                        '(make_package.py)' % rel)
    for rel in LAUNCHER + [START]:
        if rel not in present:
            problems.append('launcher/%s is missing' % rel)
            continue
        name = START if rel == START else 'launcher/' + rel
        add(name, read(os.path.join(launcher, *rel.split('/'))), name.lower().endswith(CRLF))

    kit = os.path.join(a.kit_root, 'kit')
    with open(os.path.join(kit, 'kit.json'), encoding='utf-8') as f:
        manifest = json.load(f)
    if manifest['version'] != app['version']:
        problems.append('the kit is version %s, app.json says %s: build the kit again' % (manifest['version'], app['version']))
    found = dict(walk(kit))
    for rel in sorted(set(found) - set(manifest['files']) - {'kit.json'}):
        problems.append('kit/%s is not in kit.json: build the kit again' % rel)
    for rel, sha in sorted(manifest['files'].items()):
        if rel not in found:
            problems.append('kit/%s is missing' % rel)
            continue
        data = read(found[rel])
        if sha256(data) != sha:
            problems.append('kit/%s changed since the kit was built' % rel)
        add('kit/' + rel, data)
    add('kit/kit.json', read(os.path.join(kit, 'kit.json')))

    licences = os.path.join(a.kit_root, 'licences')
    if not os.path.isfile(os.path.join(licences, 'README.txt')):
        problems.append('no licences folder: build the kit again')
    for rel, full in walk(licences):
        add('licences/' + rel, read(full))

    add('README-FIRST.txt', read(os.path.join(HERE, 'README-FIRST.txt')), True)
    add('SOURCE.txt', read(os.path.join(HERE, 'SOURCE.txt')), True)
    add('THIRD_PARTY_NOTICES.md', read(os.path.join(CT, 'THIRD_PARTY_NOTICES.md')), True)
    add('LICENSE.txt', read(os.path.join(CT, 'LICENSE')), True)
    if problems:
        sys.exit('not packaged:\n  ' + '\n  '.join(problems))
    return out


def group(name):
    parts = name.split('/')
    if parts[0] == 'kit' and len(parts) > 2:
        return 'kit/' + parts[1]
    return parts[0] + ('/' if len(parts) > 1 else '')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kit-root', required=True, help='the -Out folder of build_kit.ps1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--game', default=os.path.join(CT, 'game'), help='nothing identical to its files may be in the zip')
    a = ap.parse_args()
    with open(os.path.join(CT, 'launcher', 'app.json'), encoding='utf-8-sig') as f:
        app = json.load(f)
    if not os.path.isdir(a.game):
        sys.exit('no game folder to compare with: ' + a.game)
    path = os.path.join(os.path.abspath(a.out), '%s-%s.zip' % (app['name'].replace(' ', ''), app['version']))
    items = entries(a, app)
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in items:
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), data, zipfile.ZIP_DEFLATED, 9)
    print('reading the zip back and checking it ...', flush=True)
    try:
        problems, count, ngame = check_release.check_zip(path, a.game, extra=[os.path.abspath(a.kit_root)])
        if count != len(items):
            problems.append('the zip holds %d entries, %d were written' % (count, len(items)))
        if not ngame:
            problems.append('no game files were read for the comparison')
    except BaseException:
        os.remove(path)
        raise
    if problems:
        os.remove(path)
        sys.exit('REFUSED, the zip was deleted:\n  ' + '\n  '.join(problems[:60]))
    table = {}
    with zipfile.ZipFile(path) as z:
        for i in z.infolist():
            t = table.setdefault(group(i.filename), [0, 0, 0])
            t[0] += 1
            t[1] += i.file_size
            t[2] += i.compress_size
    print('\n%-30s %7s %12s %12s' % ('content', 'files', 'unpacked MB', 'in zip MB'))
    for k in sorted(table):
        print('%-30s %7d %12.1f %12.1f' % (k, table[k][0], table[k][1] / 1e6, table[k][2] / 1e6))
    total = [sum(t[i] for t in table.values()) for i in range(3)]
    print('%-30s %7d %12.1f %12.1f' % ('total', total[0], total[1] / 1e6, total[2] / 1e6))
    print('\ncompared with %d distinct game files: nothing forbidden found\n%s  (%.1f MB)\nSHA-256 %s'
          % (ngame, path, os.path.getsize(path) / 1e6, sha256(read(path))))


if __name__ == '__main__':
    main()
