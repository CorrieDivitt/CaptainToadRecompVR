#!/usr/bin/env python3
"""Write <product>-<version>-source.zip: the source that goes with the package (Mozilla Public License 2.0):
this repository's files and the patched upstream tree exactly as the kit was built from it. Run through
make_source.ps1; needs git and a kit built from the current tree."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
CT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import check_release


def read(path):
    with open(path, 'rb') as f:
        return f.read()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--kit-root', required=True, help='the -Out folder of build_kit.ps1')
    ap.add_argument('--out', required=True)
    ap.add_argument('--game', default=os.path.join(CT, 'game'))
    a = ap.parse_args()
    with open(os.path.join(CT, 'launcher', 'app.json'), encoding='utf-8-sig') as f:
        app = json.load(f)
    work = os.path.join(a.kit_root, 'work')
    with open(os.path.join(work, 'source_manifest.json'), encoding='utf-8') as f:
        built = json.load(f)

    items, problems = {}, []
    # the upstream tree and ct/runtime as built; they must still be what is in the working folder
    for part, snapshot, live in (('upstream', os.path.join(work, 'src', 'ct', 'upstream'), os.path.join(CT, 'upstream')),
                                 ('runtime', os.path.join(work, 'src', 'ct', 'runtime'), os.path.join(CT, 'runtime'))):
        for rel, sha in sorted(built[part].items()):
            data = read(os.path.join(snapshot, *rel.split('/')))
            now = os.path.join(live, *rel.split('/'))
            if hashlib.sha256(data).hexdigest() != sha:
                problems.append('%s/%s in the build folder changed after the build' % (part, rel))
            elif not os.path.isfile(now) or read(now) != data:
                problems.append('%s/%s changed since the kit was built: build the kit again' % (part, rel))
            items['%s/%s' % (part, rel)] = data
    listed = subprocess.run(['git', '-C', CT, 'ls-files', '-z', '-co', '--exclude-standard'], capture_output=True)
    if listed.returncode:
        sys.exit('git ls-files failed in ' + CT)
    for rel in sorted(filter(None, listed.stdout.decode('utf-8').split('\0'))):
        if rel.startswith(('upstream/', 'runtime/')) or '__pycache__' in rel or not os.path.isfile(os.path.join(CT, rel)):
            continue
        items[rel] = read(os.path.join(CT, rel))
    items['SOURCE.txt'] = read(os.path.join(HERE, 'SOURCE.txt'))
    if problems:
        sys.exit('not written:\n  ' + '\n  '.join(problems[:40]))

    path = os.path.join(os.path.abspath(a.out), '%s-%s-source.zip' % (app['name'].replace(' ', ''), app['version']))
    os.makedirs(a.out, exist_ok=True)
    if os.path.exists(path):
        os.remove(path)
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name in sorted(items):
            z.writestr(zipfile.ZipInfo(name, (2026, 1, 1, 0, 0, 0)), items[name], zipfile.ZIP_DEFLATED, 9)
    try:
        problems, count, ngame = check_release.check_zip(path, a.game, extra=[os.path.abspath(a.kit_root)])
        if not ngame:
            problems.append('no game files were read for the comparison')
    except BaseException:
        os.remove(path)
        raise
    if problems:
        os.remove(path)
        sys.exit('REFUSED, the zip was deleted:\n  ' + '\n  '.join(problems[:60]))
    print('%s: %d files, %.1f MB, compared with %d distinct game files' % (path, count, os.path.getsize(path) / 1e6, ngame))


if __name__ == '__main__':
    main()
