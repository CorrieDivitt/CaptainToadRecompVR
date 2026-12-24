"""Reader for .wua files (Cemu's ZArchive format, https://github.com/Exzap/ZArchive, MIT-0). Read only.
Big-endian footer at the end; data in 64 KiB blocks, zstd-compressed unless a block's stored size is the full 64 KiB."""
import struct

BLOCK = 64 * 1024
PER_RECORD = 16
FOOTER = 6 * 16 + 32 + 8 + 4 + 4
MAGIC = 0x169F52D6
VERSION1 = 0x61BF3A01


class BadArchive(Exception):
    pass


def _decompressor():
    try:
        from compression import zstd            # Python 3.14+
        return lambda data: zstd.decompress(data)
    except ImportError:
        try:
            import zstandard                    # developer PCs with an older Python
        except ImportError:
            raise BadArchive('this Python cannot unpack .wua files')
        d = zstandard.ZstdDecompressor()
        return lambda data: d.decompress(data, max_output_size=BLOCK)


class Archive:
    """files: {path with '/': (offset, size)}; paths start with the title folder, e.g. 0005000010180700_v0/code/..."""

    def __init__(self, path):
        self.f = open(path, 'rb')
        try:
            self._index()
        except BadArchive:
            self.close()
            raise
        except Exception as e:                  # damaged tables: struct, index, unicode errors
            self.close()
            raise BadArchive('the archive is damaged (%s)' % type(e).__name__)

    def close(self):
        self.f.close()

    def _index(self):
        size = self.f.seek(0, 2)
        if size < FOOTER:
            raise BadArchive('not a .wua file')
        self.f.seek(size - FOOTER)
        foot = self.f.read(FOOTER)
        secs = struct.unpack('>12Q', foot[:96])
        total, version, magic = struct.unpack('>QII', foot[128:144])
        if magic != MAGIC or version != VERSION1 or total != size:
            raise BadArchive('not a .wua file, or it is cut off')
        self.data_off, self.data_size, rec_off, rec_size, names_off, names_size, tree_off, tree_size = secs[:8]
        if max(rec_off + rec_size, names_off + names_size, tree_off + tree_size) > size or max(rec_size, names_size, tree_size) > 1 << 28:
            raise BadArchive('the archive is damaged (tables outside the file)')
        self.f.seek(rec_off)
        raw = self.f.read(rec_size)
        self.records = [struct.unpack_from('>Q16H', raw, i) for i in range(0, rec_size, 40)]
        self.f.seek(names_off)
        names = self.f.read(names_size)
        self.f.seek(tree_off)
        raw = self.f.read(tree_size)
        tree = [struct.unpack_from('>IIII', raw, i) for i in range(0, tree_size, 16)]
        self.dec = _decompressor()
        self.cache_idx, self.cache = -1, b''

        def name(off):
            n = names[off] & 0x7F
            if names[off] & 0x80:
                n |= names[off + 1] << 7
                off += 2
            else:
                off += 1
            s = names[off:off + n].decode('cp1252')
            # names become file names on disk: nothing that could leave the output folder
            if s in ('', '.', '..') or any(c in s for c in '/\\:*?"<>|') or any(ord(c) < 32 for c in s) or s[-1] in ' .':
                raise BadArchive('the archive holds a file name Windows does not allow')
            return s

        self.files = {}
        todo, seen = [(0, '')], set()
        while todo:
            idx, prefix = todo.pop()
            if idx in seen:
                raise BadArchive('the archive is damaged (folder loop)')
            seen.add(idx)
            head, a, b, c = tree[idx]
            if head & 0x80000000:
                self.files[prefix] = (a | ((c & 0xFFFF) << 32), b | ((c & 0xFFFF0000) << 16))
                continue
            for child in range(a, a + b):
                n = name(tree[child][0] & 0x7FFFFFFF)
                todo.append((child, prefix + '/' + n if prefix else n))

    def _block(self, idx):
        if idx != self.cache_idx:
            rec = self.records[idx // PER_RECORD]
            sub = idx % PER_RECORD
            off = rec[0] + sum(rec[1 + i] + 1 for i in range(sub))
            csize = rec[1 + sub] + 1
            self.f.seek(self.data_off + off)
            data = self.f.read(csize)
            if len(data) != csize:
                raise BadArchive('the archive is cut off')
            if csize != BLOCK:
                try:
                    data = self.dec(data)
                except BadArchive:
                    raise
                except Exception:
                    raise BadArchive('the archive is damaged (a block does not unpack)')
            self.cache_idx, self.cache = idx, data
        return self.cache

    def chunks(self, offset, size):
        while size:
            b, inner = divmod(offset, BLOCK)
            step = min(size, BLOCK - inner)
            piece = self._block(b)[inner:inner + step]
            if len(piece) != step:
                raise BadArchive('the archive is damaged (a block is too short)')
            yield piece
            offset += step
            size -= step

    def read(self, name):
        offset, size = self.files[name]
        return b''.join(self.chunks(offset, size))
