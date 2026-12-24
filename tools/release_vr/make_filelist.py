#!/usr/bin/env python3
"""Write tools/release_vr/files/<profile>.json: the names and sizes of the game's files (no contents, no hashes
except the RPX's, which the profile has anyway). The kit copies these to kit/files.

usage: make_filelist.py PROFILE.json SOURCE OUT.json
SOURCE: a merged game folder (code/ content/ meta/), or the manifest tools/prepare_game.py wrote for one.
"""
import json
import os
import sys


def main():
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    profile_path, source, out = sys.argv[1:]
    with open(profile_path, encoding='utf-8') as f:
        profile = json.load(f)
    files = {}
    if os.path.isdir(source):
        for top in ('code', 'content', 'meta'):
            for dirpath, _, names in os.walk(os.path.join(source, top)):
                for name in names:
                    full = os.path.join(dirpath, name)
                    files[os.path.relpath(full, source).replace(os.sep, '/')] = os.path.getsize(full)
    else:
        with open(source, encoding='utf-8') as f:
            files = {e['path']: e['bytes'] for e in json.load(f)['files']}
    if 'code/' + profile['rpx'] not in files:
        sys.exit('%s: no code/%s' % (source, profile['rpx']))
    with open(out, 'w', encoding='utf-8', newline='\n') as f:
        json.dump({'format': 1, 'name': profile['name'], 'title_id': profile['title_id'],
                   'update_version': profile['update_version'], 'rpx': 'code/' + profile['rpx'],
                   'rpx_sha256': profile['rpx_sha256'], 'files': dict(sorted(files.items()))}, f, indent=1)
        f.write('\n')
    print('%s: %d files' % (out, len(files)))


if __name__ == '__main__':
    main()
