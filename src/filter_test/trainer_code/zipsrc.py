"""zipsrc.py - pictures read straight out of a dataset zip, so the zip never has to be unpacked.

A picture's "path" may be  zip://<path of the zip>|<name inside it>  (for example  zip://E:\\data\\set.zip|images/633642968db2.jpg).  opener(path) gives what PIL's Image.open takes: the
path itself when it is an ordinary file, else the bytes of that member.  The zip's pictures are stored, not compressed, so reading one is a seek and a read; a compressed member (deflate) is
unpacked as it is read.  The zip's list of members is read once in each process, and every thread keeps its own open file.

This file is the filter test's own; the two places of the Trainer's code that read a picture (lidar_data.read_depth_mm and lidar_net.load_picture) call it, and that is the only change
made to those copies.
"""
import io  # wraps bytes so PIL can open them
import os  # file paths
import struct  # reads the numbers in a zip member's header
import threading  # a lock, and a separate open file for each thread
import zipfile  # reads the zip's list of members
import zlib  # unpacks compressed members

PREFIX = "zip://"  # every zip path starts with this
SEP = "|"  # separates the zip's path from the name inside it
# Only one thread builds a zip's list of members at a time.
_lock = threading.Lock()
_index = {}                    # zip path -> {member name: (offset of its local header, stored size, method)}
_local = threading.local()     # this thread's open files: {zip path: file}


def make_path(zip_path, name):
    # zip:// then the zip's full path, a bar, and the member's name.
    return PREFIX + os.path.abspath(zip_path) + SEP + str(name)


def is_zip_path(path):
    # True for text that starts with zip://.
    return isinstance(path, str) and path.startswith(PREFIX)


def split(path):
    """(path of the zip, name of the member)."""
    # Cut off the prefix, then split at the LAST bar, so a bar inside the zip's own path is harmless.
    zp, _sep, name = path[len(PREFIX):].rpartition(SEP)
    # The zip's path and the member's name.
    return zp, name


def members(zip_path):
    """{member name: (offset, stored size, method)} of the zip (read once in this process)."""
    # The full path, so one zip is always listed under one name.
    zip_path = os.path.abspath(zip_path)
    # One thread at a time.
    with _lock:
        # The list made earlier, if there is one.
        idx = _index.get(zip_path)
        # It has not been read yet.
        if idx is None:
            # Start an empty list.
            idx = {}
            # Read the zip's list of members.
            with zipfile.ZipFile(zip_path) as z:
                # Each entry.
                for i in z.infolist():
                    # Folders are skipped.
                    if not i.is_dir():
                        # Remember where the member's header is, its stored size and how it is stored.
                        idx[i.filename] = (i.header_offset, i.compress_size, i.compress_type)
            # Keep the list for next time.
            _index[zip_path] = idx
        # The list.
        return idx


# This thread's own open file for the zip.
def _file(zip_path):
    # This thread's dictionary of open files.
    files = getattr(_local, "files", None)
    # There is none yet...
    if files is None:
        # ...so make it.
        files = _local.files = {}
    # The open file for this zip, if there is one.
    f = files.get(zip_path)
    # It is not open...
    if f is None or f.closed:
        # ...so open it.
        f = files[zip_path] = open(zip_path, "rb")
    # The open file.
    return f


def read_bytes(path):
    """The bytes of a member of a zip, from a zip:// path."""
    # The zip's path and the member's name.
    zp, name = split(path)
    # Look the member up.
    try:
        # Where it starts, how big it is and how it is stored.
        off, size, method = members(zp)[name]
    # The zip has no such member.
    except KeyError:
        # Say so.
        raise FileNotFoundError(f"{name} is not in {zp}") from None
    # This thread's open file.
    f = _file(zp)
    # Go to the member's header.
    f.seek(off)
    # Read the 30 fixed bytes of the header.
    head = f.read(30)
    # A real header starts with the letters PK and a code.
    if len(head) < 30 or head[:4] != b"PK\x03\x04":
        # It does not: the zip has probably changed.
        raise OSError(f"{name} is not where the list of {zp} says it is: was the zip changed?")
    # The lengths of the name and of the extra data that follow.
    nlen, elen = struct.unpack("<HH", head[26:30])
    # Skip them: the member's data comes next.
    f.seek(off + 30 + nlen + elen)
    # Read the data.
    data = f.read(size)
    # The file ended too soon.
    if len(data) != size:
        # Say so.
        raise OSError(f"{name} could not be read to its end from {zp}")
    # Stored, not compressed...
    if method == 0:
        # ...so it is used as it is.
        return data
    # Deflate...
    if method == 8:
        # ...is unpacked (-15 means raw data without a header).
        return zlib.decompress(data, -15)
    # Any other method is not supported.
    raise OSError(f"{name} is stored with zip method {method}, which is not supported")


def opener(path):
    """What Image.open takes for `path`."""
    # A zip path gives the member's bytes wrapped as a file; an ordinary path is given back as it is.
    return io.BytesIO(read_bytes(path)) if is_zip_path(path) else path
