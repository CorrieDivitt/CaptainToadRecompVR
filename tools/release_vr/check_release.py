#!/usr/bin/env python3
"""The release checks: reads a zip back and lists everything in it that must not be published.

usage: check_release.py [--game DIR] ZIP

Refused: wwhd.exe; recompiled game code; game files (by extension, by folder, and by size + SHA-256 against
--game); saves, settings, logs; .glb; pictures; the builder's user name, personal paths and build paths, in
texts and inside binaries (nested zips are opened). Ideas and several patterns follow ZeldaWWHDRecomp
tools/release/guard.py (MPL-2.0).
"""
import argparse
import hashlib
import io
import os
import re
import sys
import zipfile

BAD_NAMES = [
    (r'(^|/)wwhd[^/]*\.exe$', 'the built game'),
    (r'(^|/)code_\d+\.c$', 'recompiled game code'),
    (r'(^|/)(table|imports)\.c$|(^|/)imports\.json$|(^|/)funcs\.h$|captain-toad-generation\.json$', 'translation output'),
    (r'(^|/)(lib)?gamecode\.(a|lib)$', 'compiled game code'),
    (r'\.(rpx|rpl|wua|wux|wud|iso|rvz|gci|szs|sarc|bfres|bflim|bflyt|bflan|byml|byaml|msbt|bars|bfsar|bfstm|bfwav|gtx|h3|app)$',
     'game file or disc image'),
    (r'(^|/)(title\.(tik|tmd|cert)|common\.key)$|\.key$', 'key or ticket'),
    (r'\.sav$|(^|/)GameData\.bin$|(^|/)save/|(^|/)ct_vr_[^/]*\.txt$', 'save file'),
    (r'\.ini$|(^|/)settings[^/]*\.(json|txt|bin)$|(^|/)engine(_build)?\.json$|(^|/)game\.json$', 'settings or build state'),
    (r'\.log$|(^|/)(logs|captures|local-reports)/', 'log or capture'),
    (r'\.glb$', 'model file'),
    (r'\.(png|jpe?g|bmp|gif|tga|dds|ico|webp|mp4)$', 'picture or video'),
    (r'(^|/)(game|meta)/', 'game file tree'),
    (r'\.(spv|metallib)$|(^|/)shadercache/(?!README\.md$|template\.ref$)', 'shader cache'),
    (r'(^|/)__pycache__/|\.pyc$', 'Python cache'),
]
BAD_NAMES = [(re.compile(rx, re.I), why) for rx, why in BAD_NAMES]
PYTHON_OWN = re.compile(r'python314\.zip!(tomllib|_pyrepl)/mypy\.ini$')
# a function body as tools/recomp/recomp.py writes it
GEN_CODE = re.compile(rb'void f_[0-9A-F]{8}\(Cpu\* __restrict c\) \{\n')
# user folders that are made-up examples in upstream and launcher texts and tests
PLACEHOLDERS = {'a', 'alice', 'bob', 'me', 'player', 'jo doe', 'jane doe', 'other person', 'somebody else', 'public',
                'default', 'runneradmin', 'galahad'}  # galahad: an example in Python's own help texts
# the one personal handle that has to stay: the copyright line of the MIT licence of the launcher's parts
NOTICE_LINE = b'Copyright (c) 2026 Corrie' b'Divitt and Ultimate Sky Odyssey Recomp contributors'
# and the public project address, where the owner wants reports (2026-12-24): this repository and its issues, nothing else
PROJECT_URL = re.compile(rb'https://github\.com/Corrie' rb'Divitt/CaptainToadRecompVR(?:/issues)?(?![A-Za-z0-9_./-])')


# our own icon (drawn for this project, files/icon.svg): these places, and only this very file
OWN_ICON = re.compile(r'^(launcher/icon|(upstream|patches/upstream-vr-files)/cmake/windows/app)\.ico$')
OWN_ICON_SHA = 'dbf37d7c1f870e96d0cd6b3ffc3d67c4aae93edd2464f3c47453d8e065414814'


def personal_patterns(extra=()):
    words = {os.environ.get('USERNAME', ''), 'Corrie' 'Divitt'} - {''}
    parts = [r'(?<![A-Za-z])%s(?![A-Za-z])' % re.escape(w) for w in sorted(words)]
    parts += [r'F:[\\/]+TTT', r'F:[\\/]+Recomps', r'F:[\\/]+ClaudeTemp', r'ClaudeTemp[\\/]', r'[\\/]TTT[\\/]ct[\\/]',
              r'F:[\\/]+Sky Odyssey']
    for p in extra:
        parts.append(r'[\\/]+'.join(re.escape(x) for x in re.split(r'[\\/]+', p) if x))
    return re.compile('|'.join(parts).encode(), re.I)


USERS = re.compile(rb'[A-Za-z]:(?:\\\\|\\|/)+Users(?:\\\\|\\|/)+([A-Za-z0-9_. -]{1,40}?)(?=[\\/"\'`\r\n\x00)<>,;:]|$)', re.I)


def file_hashes(folder):
    """{size: {sha256}} of the files of the game folder."""
    out = {}
    for dirpath, _, names in os.walk(folder):
        for n in names:
            p = os.path.join(dirpath, n)
            size = os.path.getsize(p)
            if size:
                with open(p, 'rb') as f:
                    out.setdefault(size, set()).add(hashlib.sha256(f.read()).hexdigest())
    return out


def check_entry(name, data, problems, personal, game, depth=0):
    for rx, why in BAD_NAMES:
        if PYTHON_OWN.search(name):     # type checker settings that are part of Python's standard library
            continue
        if why == 'picture or video' and OWN_ICON.search(name) and hashlib.sha256(data).hexdigest() == OWN_ICON_SHA:
            continue
        if rx.search(name):
            problems.append('%s: %s' % (name, why))
    if game and len(data) in game and hashlib.sha256(data).hexdigest() in game[len(data)]:
        problems.append('%s: identical to a file of the game' % name)
    if GEN_CODE.search(data):
        problems.append('%s: contains recompiled game functions' % name)
    text = data.replace(NOTICE_LINE, b'') if name.endswith('NOTICES.md') else data
    if name.endswith(('launcher/app.json', 'README-FIRST.txt')) or name == 'README.md':
        text = PROJECT_URL.sub(b'', text)
    # as bytes, and once more as UTF-16 text inside binaries
    views = [text]
    if b'\0' in text[:4096]:
        views += [text[0::2], text[1::2]]
    for view in views:
        m = personal.search(view)
        if m:
            around = view[max(0, m.start() - 30):m.end() + 50].decode('latin-1').replace('\n', ' ').replace('\0', ' ')
            problems.append('%s: personal name or build path: ...%s...' % (name, around))
            break
    for view in views:
        hit = next((m for m in USERS.finditer(view)
                    if m.group(1).decode('latin-1').strip().lower() not in PLACEHOLDERS), None)
        if hit:
            problems.append('%s: a user folder path: %s' % (name, hit.group(0).decode('latin-1')))
            break
    if depth < 2 and data[:4] == b'PK\x03\x04':
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for i in z.infolist():
                    if not i.is_dir():
                        # compiled modules of Python's own library: check their contents, not the .pyc names
                        inner = i.filename[:-1] if name.endswith('python314.zip') and i.filename.endswith('.pyc') else i.filename
                        check_entry(name + '!' + inner, z.read(i), problems, personal, game, depth + 1)
        except zipfile.BadZipFile:
            problems.append('%s: unreadable zip inside' % name)


def check_zip(path, game_dir=None, extra=()):
    personal = personal_patterns(extra)
    game = file_hashes(game_dir) if game_dir and os.path.isdir(game_dir) else {}
    problems, count = [], 0
    with zipfile.ZipFile(path) as z:
        for info in z.infolist():
            if info.is_dir():
                continue
            count += 1
            check_entry(info.filename, z.read(info), problems, personal, game)
    return problems, count, sum(len(v) for v in game.values())


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--game')
    ap.add_argument('zip')
    a = ap.parse_args()
    problems, count, ngame = check_zip(a.zip, a.game)
    for p in problems:
        print('  ' + p)
    print('%s: %d entries, compared with %d game files, %d problem(s)' % (a.zip, count, ngame, len(problems)))
    sys.exit(1 if problems else 0)


if __name__ == '__main__':
    main()
