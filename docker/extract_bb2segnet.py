"""Extract the PReMVOS refinement-net 'general' checkpoint from a byte range of PReMVOS_weights.zip
and store it under the name that external/BB2SegNet/refinement_net/configs/live loads.

The MOTSFusion BB2SegNet checkpoint (Google Drive id 1Jj3VpAo7WJ-8Tvr7M3XLTA2WrUivvvNA) is no longer
available; BB2SegNet is the PReMVOS refinement network (paper ref. [21]), whose general (not
video-specific) weights are still published in PReMVOS_weights.zip.

Usage: python3 extract_bb2segnet.py <range.bin> <out_dir>  (range.bin: bytes 1047844550-1505259367 of the zip)
"""
import os
import struct
import sys
import zlib

NAME = 'mapillary_quarter_jitter005_deeplab'
CKPT = NAME + '-00000020'


def main():
    blob = open(sys.argv[1], 'rb').read()
    out = os.path.join(sys.argv[2], NAME)
    os.makedirs(out, exist_ok=True)
    pos = 0
    while pos + 30 <= len(blob) and blob[pos:pos + 4] == b'PK\x03\x04':
        flags, method, _, _, _, csize, _, n, e = struct.unpack('<HHHHIIIHH', blob[pos + 6:pos + 30])
        name = blob[pos + 30:pos + 30 + n].decode()
        start = pos + 30 + n + e
        if name.endswith('/'):
            pos = start + csize
            continue
        if method == 8:
            d = zlib.decompressobj(-15)
            data = d.decompress(blob[start:])
            end = len(blob) - len(d.unused_data)
            if flags & 8:  # data descriptor follows the compressed data
                end += 16 if d.unused_data[:4] == b'PK\x07\x08' else 12
        else:
            data = blob[start:start + csize]
            end = start + csize
        ext = name.split('.', 1)[1]
        if 'general_weights' in name:
            with open(os.path.join(out, CKPT + '.' + ext), 'wb') as f:
                f.write(data)
            print('extracted', name, '->', CKPT + '.' + ext, len(data))
        pos = end


if __name__ == '__main__':
    main()
