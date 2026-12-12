"""Download only the KITTI tracking training sequences needed (default: the KITTI MOTS validation
split) from the official data_tracking_image_{2,3}.zip files (~15 GB each) with HTTP range requests.
The zips store PNGs uncompressed, so each sequence is one contiguous byte range (~0.3 GB/camera).

Usage: python3 fetch_kitti_val.py <out_images_dir> [seq ...]
Writes <out_images_dir>/<seq>/image_2/*.png and image_3/*.png.
"""
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

BASE = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_%s.zip'
VAL = ['0002', '0006', '0007', '0008', '0010', '0013', '0014', '0016', '0018']
CHUNK = 16 << 20


class HttpFile(io.RawIOBase):
    """Read-only seekable view of a remote file (enough for zipfile to read the central directory)."""

    def __init__(self, url):
        super().__init__()
        self.url, self.pos = url, 0
        head = urllib.request.urlopen(urllib.request.Request(url, method='HEAD'))  # nosec B310 (fixed https URL)
        self.size = int(head.headers['Content-Length'])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        req = urllib.request.Request(self.url, headers={'Range': 'bytes=%d-%d' % (self.pos, self.pos + n - 1)})
        data = urllib.request.urlopen(req).read()  # nosec B310 (fixed https URL)
        b[:len(data)] = data
        self.pos += len(data)
        return len(data)


def get_range(url, a, b, path):
    for _ in range(5):
        r = subprocess.run(['curl', '-sf', '-r', '%d-%d' % (a, b), '-o', path, url], check=False)
        if r.returncode == 0 and os.path.getsize(path) == b - a + 1:
            return
    raise RuntimeError('range %d-%d of %s failed' % (a, b, url))


def fetch(cam, out, seqs):
    url = BASE % cam
    members = {}
    for info in zipfile.ZipFile(io.BufferedReader(HttpFile(url), buffer_size=1 << 20)).infolist():
        parts = info.filename.split('/')
        if len(parts) == 4 and parts[0] == 'training' and parts[2] in seqs and parts[3].endswith('.png'):
            assert info.compress_type == zipfile.ZIP_STORED
            members.setdefault(parts[2], []).append((info.filename, info.header_offset, info.compress_size))
    for seq in seqs:
        files = members[seq]
        od = os.path.join(out, seq, cam)
        if os.path.isdir(od) and len(os.listdir(od)) == len(files):
            print(seq, cam, 'already there', flush=True)
            continue
        lo, hi = min(f[1] for f in files), max(f[1] + f[2] for f in files) + 1024
        tmp = tempfile.mkdtemp()
        jobs = [(url, a, min(a + CHUNK, hi) - 1, os.path.join(tmp, '%012d' % a)) for a in range(lo, hi, CHUNK)]
        with ThreadPoolExecutor(12) as ex:
            list(ex.map(lambda j: get_range(*j), jobs))
        blob = b''.join(open(j[3], 'rb').read() for j in jobs)
        shutil.rmtree(tmp)
        os.makedirs(od, exist_ok=True)
        for name, off, size in files:
            o = off - lo
            n, e = struct.unpack('<HH', blob[o + 26:o + 30])
            data = blob[o + 30 + n + e:o + 30 + n + e + size]
            assert data[:8] == b'\x89PNG\r\n\x1a\n', name
            with open(os.path.join(od, os.path.basename(name)), 'wb') as f:
                f.write(data)
        print(seq, cam, len(files), 'images', flush=True)


def main():
    out = sys.argv[1]
    seqs = sys.argv[2:] or VAL
    for cam in ('image_2', 'image_3'):
        fetch(cam, out, seqs)
    print(json.dumps({s: len(os.listdir(os.path.join(out, s, 'image_2'))) for s in seqs}))


if __name__ == '__main__':
    main()
