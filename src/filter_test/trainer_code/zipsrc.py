"""zipsrc.py - pictures read straight out of a dataset zip, so the zip never has to be unpacked.

A picture's "path" may be  zip://<path of the zip>|<name inside it>  (for example  zip://E:\\data\\set.zip|images/633642968db2.jpg).  opener(path) gives what PIL's Image.open takes: the
path itself when it is an ordinary file, else the bytes of that member.  The zip's pictures are stored, not compressed, so reading one is a seek and a read; a compressed member (deflate) is
unpacked as it is read.  The zip's list of members is read once in each process, and every thread keeps its own open file.

This file is the filter test's own; the two places of the Trainer's code that read a picture (lidar_data.read_depth_mm and lidar_net.load_picture) call it, and that is the only change
made to those copies.
"""
import io
import os
import struct
import threading
import zipfile
import zlib

PREFIX = "zip://"
SEP = "|"
_lock = threading.Lock()
_index = {}                    # zip path -> {member name: (offset of its local header, stored size, method)}
_local = threading.local()     # this thread's open files: {zip path: file}


def make_path(zip_path, name):
    return PREFIX + os.path.abspath(zip_path) + SEP + str(name)


def is_zip_path(path):
    return isinstance(path, str) and path.startswith(PREFIX)


def split(path):
    """(path of the zip, name of the member)."""
    zp, _sep, name = path[len(PREFIX):].rpartition(SEP)
    return zp, name


def members(zip_path):
    """{member name: (offset, stored size, method)} of the zip (read once in this process)."""
    zip_path = os.path.abspath(zip_path)
    with _lock:
        idx = _index.get(zip_path)
        if idx is None:
            idx = {}
            with zipfile.ZipFile(zip_path) as z:
                for i in z.infolist():
                    if not i.is_dir():
                        idx[i.filename] = (i.header_offset, i.compress_size, i.compress_type)
            _index[zip_path] = idx
        return idx


def _file(zip_path):
    files = getattr(_local, "files", None)
    if files is None:
        files = _local.files = {}
    f = files.get(zip_path)
    if f is None or f.closed:
        f = files[zip_path] = open(zip_path, "rb")
    return f


def read_bytes(path):
    """The bytes of a member of a zip, from a zip:// path."""
    zp, name = split(path)
    try:
        off, size, method = members(zp)[name]
    except KeyError:
        raise FileNotFoundError(f"{name} is not in {zp}") from None
    f = _file(zp)
    f.seek(off)
    head = f.read(30)
    if len(head) < 30 or head[:4] != b"PK\x03\x04":
        raise OSError(f"{name} is not where the list of {zp} says it is: was the zip changed?")
    nlen, elen = struct.unpack("<HH", head[26:30])
    f.seek(off + 30 + nlen + elen)
    data = f.read(size)
    if len(data) != size:
        raise OSError(f"{name} could not be read to its end from {zp}")
    if method == 0:
        return data
    if method == 8:
        return zlib.decompress(data, -15)
    raise OSError(f"{name} is stored with zip method {method}, which is not supported")


def opener(path):
    """What Image.open takes for `path`."""
    return io.BytesIO(read_bytes(path)) if is_zip_path(path) else path
