"""Works out what the player chose and whether it is a complete copy of the game, version 16, Europe or USA.
Used by check_rom.ps1 (the launcher) and by the install engine. Never writes anything.
  python romcheck.py --path <folder or file> --kit <kit folder>   -> @progress lines, then one JSON line"""
import argparse
import hashlib
import json
import os
import re
import sys
import xml.etree.ElementTree as ET

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import wua

JAPAN = 0x10180500
REGIONS = {0x10180700: 'Europe', 0x10180600: 'USA', JAPAN: 'Japan'}
PARTS = ('code', 'content', 'meta')
ENCRYPTED = ('This is an encrypted disc image or download package, which cannot be read. '
             'Use an extracted folder or a .wua file.')


class Refused(Exception):
    """A plain-language reason why the chosen thing cannot be used."""


def long_path(p):
    """Lets Windows open paths longer than 260 characters."""
    p = os.path.abspath(p)
    if os.name != 'nt' or p.startswith('\\\\?\\'):
        return p
    return '\\\\?\\UNC\\' + p[2:] if p.startswith('\\\\') else '\\\\?\\' + p


# ---------------------------------------------------------------- the kit's facts
def load_profiles(kit):
    """[(profile dict, its file, {lower path: (path, size)})] for the profiles that have a file list."""
    out = []
    folder = os.path.join(kit, 'recomp', 'profiles')
    try:
        for f in sorted(os.listdir(long_path(folder))):
            if not f.endswith('.json'):
                continue
            path = os.path.join(folder, f)
            with open(long_path(path), encoding='utf-8-sig') as h:
                prof = json.load(h)
            listing = os.path.join(kit, 'files', prof['name'] + '.json')
            if not os.path.exists(long_path(listing)):
                continue
            out.append((prof, path, read_file_list(listing)))
    except (OSError, ValueError, KeyError) as e:
        raise Refused('A file of the launcher is missing or damaged (%s). Unzip the launcher again; '
                      'your antivirus may have removed it.' % type(e).__name__)
    if not out:
        raise Refused('A file of the launcher is missing (the list of game files). Unzip the launcher again; '
                      'your antivirus may have removed it.')
    return out


def read_file_list(path):
    """{"files": [{"path": "content/x", "bytes": 1}, ...]}; "size", [path, size] pairs and {path: size} are accepted too."""
    with open(long_path(path), encoding='utf-8-sig') as h:
        data = json.load(h)
    items = data.get('files', data) if isinstance(data, dict) else data
    if isinstance(items, dict):
        items = list(items.items())
    out = {}
    for it in items:
        if isinstance(it, dict):
            name, size = it['path'], it['bytes'] if 'bytes' in it else it['size']
        else:
            name, size = it[0], it[1]
        name = str(name).replace('\\', '/')
        while name.startswith('./'):
            name = name[2:]
        out[name.casefold()] = (name, int(size))
    return out


# ---------------------------------------------------------------- a title: one code/content/meta tree
class Title:
    def __init__(self, label):
        self.label = label          # the folder (folders) or the folder inside the archive (.wua)
        self.files = {}             # lower path -> (path, size, key)
        self.tid = None             # low 32 bits of the title id
        self.kind = None            # 'base' (0005000) / 'update' (0005000e)
        self.version = None
        self.name = ''
        self.arc = None

    def read(self, lower):
        rel, size, key = self.files[lower]
        if self.arc:
            return self.arc.read(key)
        with open(long_path(key), 'rb') as h:
            return h.read()

    def chunks(self, lower):
        rel, size, key = self.files[lower]
        if self.arc:
            yield from self.arc.chunks(*self.arc.files[key])
            return
        with open(long_path(key), 'rb') as h:
            while True:
                b = h.read(1 << 20)
                if not b:
                    return
                yield b

    def rpx_sha(self, rpx):
        lower = 'code/' + rpx.casefold()
        if lower not in self.files or self.files[lower][1] > 64 << 20:
            return ''
        try:
            return hashlib.sha256(self.read(lower)).hexdigest()
        except OSError:
            raise Refused('A file could not be read: %s. Copy your game to this PC again.' % self.files[lower][0])

    def identify(self):
        def xml(lower):
            if lower not in self.files or self.files[lower][1] > 1 << 20:
                return None
            try:
                return ET.fromstring(self.read(lower).decode('utf-8-sig').encode('utf-8'))
            except (ET.ParseError, UnicodeError):
                return None
            except OSError:
                raise Refused('A file could not be read: %s. Copy your game to this PC again.' % self.files[lower][0])

        def text(root, tag):
            return (root.findtext(tag) or '').strip() if root is not None else ''

        app, meta = xml('code/app.xml'), xml('meta/meta.xml')
        tid = text(app, 'title_id') or text(meta, 'title_id')
        if re.fullmatch(r'[0-9A-Fa-f]{16}', tid):
            self.tid = int(tid[8:], 16)
            self.kind = 'update' if tid[:8].lower() == '0005000e' else 'base'
        av, mv = text(app, 'title_version'), text(meta, 'title_version')
        if re.fullmatch(r'[0-9A-Fa-f]{1,4}', av):
            self.version = int(av, 16)          # app.xml: hexadecimal
        elif mv.isdigit():
            self.version = int(mv)              # meta.xml: decimal
        self.name = ' '.join(text(meta, 'longname_en').split())


def is_title_dir(d):
    code = os.path.join(d, 'code')
    try:
        if os.path.isfile(long_path(os.path.join(code, 'app.xml'))):
            return True
        return any(n.lower().endswith('.rpx') for n in os.listdir(long_path(code)))
    except OSError:
        return False


def folder_title(d):
    t = Title(d)
    for part in PARTS:
        top = os.path.join(d, part)
        todo = [(top, part)]
        while todo:
            path, rel = todo.pop()
            try:
                with os.scandir(long_path(path)) as it:
                    for e in it:
                        r = rel + '/' + e.name
                        if e.is_dir():
                            todo.append((os.path.join(path, e.name), r))
                        else:
                            t.files[r.casefold()] = (r, e.stat().st_size, os.path.join(path, e.name))
            except FileNotFoundError:
                if path != top:
                    raise Refused('A folder could not be read: %s' % rel)
            except OSError:
                raise Refused('A folder could not be read: %s. Copy your game to this PC again.' % rel)
    t.identify()
    return t


def subdirs(d):
    try:
        with os.scandir(long_path(d)) as it:
            return sorted(e.name for e in it if e.is_dir())
    except OSError:
        return []


def find_title_dirs(chosen):
    """The chosen folder's own title, the one beside it, or what is inside it (also Cemu's mlc01/usr/title layout)."""
    if os.path.basename(chosen).lower() in PARTS and is_title_dir(os.path.dirname(chosen)):
        chosen = os.path.dirname(chosen)
    if is_title_dir(chosen):
        found = [chosen]
        parent = os.path.dirname(chosen)
        if parent != chosen:
            for n in subdirs(parent)[:200]:
                d = os.path.join(parent, n)
                if d != chosen and is_title_dir(d):
                    found.append(d)
            # Cemu: title\00050000\<id> and title\0005000e\<id>
            if os.path.basename(parent).lower() in ('00050000', '0005000e'):
                other = '0005000e' if os.path.basename(parent).lower() == '00050000' else '00050000'
                d = os.path.join(os.path.dirname(parent), other, os.path.basename(chosen))
                if is_title_dir(d):
                    found.append(d)
        return found, True
    found, todo, seen = [], [(chosen, 0)], 0
    known = ('mlc01', 'usr', 'title', '00050000', '0005000e')
    while todo and seen < 3000:
        d, depth = todo.pop(0)
        for n in subdirs(d):
            seen += 1
            if seen >= 3000:
                break
            c = os.path.join(d, n)
            if n.lower() not in PARTS and is_title_dir(c):
                found.append(c)
            elif n.lower() not in PARTS and depth < 6 and (depth < 1 or n.lower() in known
                                                           or os.path.basename(d).lower() in ('00050000', '0005000e')):
                todo.append((c, depth + 1))
    return found, False


def encrypted_folder(d):
    try:
        names = [n.lower() for n in os.listdir(long_path(d))]
    except OSError:
        return False
    return any(n in ('title.tmd', 'title.tik') or n.endswith(('.wux', '.wud', '.app', '.h3')) for n in names)


# ---------------------------------------------------------------- the judgement
def union(base, update):
    files = {}
    for t in (base, update):
        if t is None:
            continue
        for k, (rel, size, key) in t.files.items():
            # keep the base game's spelling for paths the update replaces
            files[k] = (files[k][0] if k in files else rel, size, t, k)
    return files


def compare(files, listing):
    """(missing, wrong size, how many of those are empty). meta/ and the two small xml files in code/ differ between
    dumps and are not needed to run the game, so they are not compared."""
    missing, wrong, empty = [], [], 0
    for k, (rel, size) in listing.items():
        if k.startswith('meta/') or k in ('code/app.xml', 'code/cos.xml'):
            continue
        if k not in files:
            missing.append(rel)
        elif files[k][1] != size:
            wrong.append(files[k][0])
            empty += files[k][1] == 0
    return sorted(missing), sorted(wrong), empty


def bad_files(missing, wrong, empty):
    def some(names):
        return ', '.join(n.split('/')[-1] for n in names[:3]) + (', ...' if len(names) > 3 else '')

    def count(n):
        return '1 file is' if n == 1 else '%d files are' % n
    parts = []
    if missing:
        parts.append('%s missing (%s)' % (count(len(missing)), some(missing)))
    if wrong:
        parts.append('%s damaged or changed (%s)%s' % (count(len(wrong)), some(wrong),
                                                       ', %d of them empty' % empty if empty else ''))
    return 'This copy is not complete: ' + '; '.join(parts) + '. Copy your game to this PC again.'


def judge(titles, profiles, own):
    """The plan for the first profile the titles satisfy, else Refused. own: titles[0] is the folder the player chose;
    the folders beside it then only serve as the other half of a base + update pair."""
    if not titles:
        raise Refused('No game was found there. Choose the folder that holds code, content and meta, the folder that '
                      'holds the base game and the update, or a .wua file.')
    ids = {p['name']: int(p['title_id'][8:], 16) for p, _, _ in profiles}
    chosen = titles[0] if own else None
    ours = [t for t in titles if t.tid in ids.values()]
    if own:
        ours = [t for t in ours if t.tid == chosen.tid]
        titles = titles if ours else [chosen]
    if not ours:
        if any(t.tid == JAPAN for t in titles):
            raise Refused('This is the Japanese version. The European or American version is needed.')
        name = next((t.name for t in titles if t.name), '')
        raise Refused('This is not Captain Toad: Treasure Tracker%s.' % (' (it is %s)' % name if name else ''))
    refusal = None
    for prof, prof_path, listing in profiles:
        group = [t for t in ours if t.tid == ids[prof['name']]]
        if not group:
            continue
        rpx = prof.get('rpx', 'Kinopio.rpx')
        want = prof.get('update_version', 16)
        good = [t for t in group if t.rpx_sha(rpx) == prof['rpx_sha256']]
        for t in ([t for t in good if t is chosen] if own else good):   # a folder with the update merged into it
            files = union(t, None)
            if not any(compare(files, listing)[:2]):
                return dict(profile=prof, profile_path=prof_path, files=files, shape='merged', base=t, update=None)
        bases = [t for t in group if t.kind == 'base' and t.version in (0, None)]
        if own:                                 # the chosen folder is one of the two halves
            if chosen in good:
                good, bases = [chosen], [b for b in bases if b is not chosen]
            elif chosen in bases:
                bases = [chosen]
            else:
                good, bases, group = [], [], [chosen]
        if good:                                # the update is there
            u = good[0]
            others = [b for b in bases if b is not u]
            if others:
                files = union(others[0], u)
                m, w, e = compare(files, listing)
                if not m and not w:
                    return dict(profile=prof, profile_path=prof_path, files=files, shape='pair', base=others[0], update=u)
                refusal = refusal or bad_files(m, w, e)
            else:
                m, w, e = compare(union(u, None), listing)
                if u.kind == 'update' and len(m) > len(listing) // 2:
                    refusal = refusal or ('The base game is missing: only the update was found. Put the base game and '
                                          'the update side by side and choose the folder that holds both.')
                else:
                    refusal = refusal or bad_files(m, w, e)
        elif any(t.version == want for t in group):
            refusal = refusal or ('The program file %s is missing, changed or damaged. An unmodified copy of version %d '
                                  'is needed.' % (rpx, want))
        else:
            v = sorted({t.version for t in group if t.version is not None})
            refusal = refusal or ('Update %d is missing%s. Add the update next to the base game, or merge it into the game '
                                  'folder.' % (want, ' (this is version %d)' % v[0] if v else ''))
    raise Refused(refusal or 'This copy of the game cannot be used.')


def inspect(path, kit, progress=lambda pct, text: None):
    """The plan: profile, profile_path, files {lower: (path, size, title, key in title)}, shape, kind, chosen, base, update."""
    profiles = load_profiles(kit)
    path = os.path.abspath(path)
    progress(15, 'Looking at what you chose')
    try:
        if os.path.isfile(long_path(path)):
            ext = os.path.splitext(path)[1].lower()
            if ext in ('.wux', '.wud', '.iso', '.tmd', '.tik', '.app', '.h3'):
                raise Refused(ENCRYPTED)
            if ext == '.rpx' and is_title_dir(os.path.dirname(os.path.dirname(path))):
                path = os.path.dirname(os.path.dirname(path))
            elif ext != '.wua':
                raise Refused('That file is not a .wua file. Choose the game folder or a .wua file.')
            else:
                return inspect_wua(path, profiles, progress)
        if not os.path.isdir(long_path(path)):
            raise Refused('That folder or file cannot be found.')
        dirs, own = find_title_dirs(path)
        if not dirs:
            if encrypted_folder(path):
                raise Refused(ENCRYPTED)
            try:
                names = os.listdir(long_path(path))
            except OSError:
                raise Refused('That folder could not be read.')
            if any(n.lower().endswith('.wua') for n in names):
                raise Refused('There is a .wua file in that folder: use "Choose a file" and pick it.')
        progress(40, 'Reading the game files')
        titles = [folder_title(d) for d in dirs[:40]]
        progress(75, 'Comparing with the game')
        plan = judge(titles, profiles, own)
        plan.update(kind='folder' if plan['shape'] == 'merged' else 'pair', chosen=path, titles=titles)
        return plan
    except OSError as e:
        raise Refused('The game could not be read (%s). Copy your game to this PC again.' % (e.strerror or type(e).__name__))


def inspect_wua(path, profiles, progress):
    try:
        arc = wua.Archive(long_path(path))
        titles = {}
        for name, (off, size) in arc.files.items():
            top, _, rest = name.partition('/')
            m = re.fullmatch(r'([0-9A-Fa-f]{8})([0-9A-Fa-f]{8})_v(\d+)', top)
            if not m or rest.partition('/')[0].lower() not in PARTS:
                continue
            if top not in titles:
                t = titles[top] = Title(top)
                t.arc = arc
                t.tid = int(m.group(2), 16)
                t.kind = 'update' if m.group(1).lower() == '0005000e' else 'base'
                t.version = int(m.group(3))
            titles[top].files[rest.casefold()] = (rest, size, name)
        for t in titles.values():
            if 'meta/meta.xml' in t.files:
                tid, kind, ver = t.tid, t.kind, t.version
                t.identify()
                t.tid, t.kind, t.version = tid, kind, ver       # the archive's folder name decides
        progress(60, 'Reading the archive')
        wanted = [t for t in titles.values() if t.kind in ('base', 'update')]   # add-on content is left alone
        plan = judge(wanted, profiles, False)
    except wua.BadArchive as e:
        raise Refused('The .wua file could not be read: %s.' % e)
    plan.update(kind='wua', chosen=path, titles=wanted)
    return plan


def meta_folder(plan):
    """A folder with meta\\bootTvTex.tga for the launcher's art, or ''."""
    for t in (plan.get('update'), plan.get('base')):
        if t is not None and not t.arc and 'meta/boottvtex.tga' in t.files:
            return t.label
    return ''


def answer(plan):
    region = REGIONS[int(plan['profile']['title_id'][8:], 16)]
    return dict(ok=True, reason='This is the right game.', region=region,
                version=str(plan['profile'].get('update_version', 16)), kind=plan['kind'],
                title='Captain Toad: Treasure Tracker', artDir=meta_folder(plan))


def main():
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    ap = argparse.ArgumentParser()
    ap.add_argument('--path', required=True)
    ap.add_argument('--kit', required=True)
    args = ap.parse_args()

    def progress(pct, text):
        print('@progress %d %s' % (pct, text), flush=True)
    try:
        out = answer(inspect(args.path, args.kit, progress))
    except Refused as e:
        out = dict(ok=False, reason=str(e), region='', version='', kind='', title='', artDir='')
    except Exception as e:
        import traceback
        traceback.print_exc(file=sys.stdout)
        out = dict(ok=False, reason='The game could not be read (%s).' % type(e).__name__, region='', version='',
                   kind='', title='', artDir='')
    print(json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
