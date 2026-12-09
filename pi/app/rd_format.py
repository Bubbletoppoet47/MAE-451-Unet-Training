"""
rd_format.py - the raw R&D recording format.  The SAME file lives on the Pi (next to gimble_rd_record.py) and on the PC
(Gimble_RD), so what one writes the other reads.  Standard library only.

A recording is one folder, rd_dataset/<date_time>/ on the drive:

    meta.json        calibration and settings (the same fields the normal Record data writes), plus an "rd" block:
                     format name, when it started, counts when it ended
    frames.csv       idx, time_unix, file, reason, turn_deg, change      one row per saved camera picture; time_unix is the Pi clock when
                     the picture arrived.  The last three are only for looking at: readers use the first three.  reason is first | rate | all
                     (recordings made with the picture-rate selector; turn_deg and change are then 0) or first | turned | view | time | all
                     (older recordings made with the adaptive rules, where they say why the picture was saved).
    frames/000001.jpg ...
    udp.bin          every LiDAR UDP datagram exactly as it came (point packets and IMU packets), each with the Pi clock at arrival

udp.bin:   6 bytes of magic, then records of  float64 t_arrival (seconds, Pi clock), uint32 length, <length> bytes.
A record that was cut off (power pulled, drive unplugged) is ignored, everything before it is still read.

Nothing here is calculated from the LiDAR: no points, no projection.  That all happens afterwards on the PC.
"""
import csv
import json
import os
import struct

FORMAT = "gimble-rd-1"
UDP_FILE = "udp.bin"
FRAMES_CSV = "frames.csv"
FRAMES_DIR = "frames"
META_FILE = "meta.json"
RD_FOLDER = "rd_dataset"            # next to dataset/ on the drive; the normal programs never look in it

UDP_MAGIC = b"GRDU1\n"
_REC = struct.Struct("<dI")

# --- the Unitree L2 wire format (the parts needed to tell packets apart) ---
FRAME_MAGIC = bytes([0x55, 0xAA, 0x05, 0x0A])
HEADER_SIZE = 12                    # magic(4) packet_type(4) packet_size(4)
TAIL_SIZE = 12
TYPE_POINT = 102
TYPE_IMU = 104
POINT_BODY = 1020
IMU_BODY = 56
_HDR = struct.Struct("<4sII")
_INFO = struct.Struct("<IIII")      # DataInfo: seq, payload_size, stamp.sec, stamp.nsec  (first 16 bytes of a point or IMU body)


def peek(data):
    """(packet_type, seq, stamp_seconds) of one datagram, or None when it is not an L2 packet.
    seq and stamp are None for a packet type that has none (version, ack ...)."""
    if len(data) < HEADER_SIZE + TAIL_SIZE or data[:4] != FRAME_MAGIC:
        return None
    _m, ptype, _size = _HDR.unpack_from(data, 0)
    if ptype not in (TYPE_POINT, TYPE_IMU) or len(data) < HEADER_SIZE + _INFO.size + TAIL_SIZE:
        return ptype, None, None
    seq, _ps, sec, nsec = _INFO.unpack_from(data, HEADER_SIZE)
    return ptype, seq, sec + nsec * 1e-9


_QUAT = struct.Struct("<4f")


def peek_quat(data):
    """(x, y, z, w) of an IMU packet's quaternion as it came (not normalised), or None when the datagram is not a whole IMU packet."""
    if len(data) < HEADER_SIZE + IMU_BODY + TAIL_SIZE or data[:4] != FRAME_MAGIC:
        return None
    if _HDR.unpack_from(data, 0)[1] != TYPE_IMU:
        return None
    return _QUAT.unpack_from(data, HEADER_SIZE + _INFO.size)


class UdpLogWriter:
    """Appends datagrams to udp.bin.  Not thread safe: one writer thread owns it."""

    def __init__(self, path):
        self.path = path
        self.f = open(path, "wb")
        self.f.write(UDP_MAGIC)
        self.records = 0
        self.bytes = len(UDP_MAGIC)

    def write(self, t, data):
        self.f.write(_REC.pack(t, len(data)))
        self.f.write(data)
        self.records += 1
        self.bytes += _REC.size + len(data)

    def flush(self, sync=False):
        self.f.flush()
        if sync:
            try:
                os.fsync(self.f.fileno())
            except OSError:
                pass

    def close(self):
        try:
            self.f.flush()
        finally:
            self.f.close()


def read_udp_log(path):
    """Yields (t_arrival, datagram_bytes) in the order they arrived.  Stops quietly at a cut-off last record."""
    with open(path, "rb") as f:
        if f.read(len(UDP_MAGIC)) != UDP_MAGIC:
            raise ValueError(f"{path} is not a Gimble R&D udp.bin")
        while True:
            head = f.read(_REC.size)
            if len(head) < _REC.size:
                return
            t, n = _REC.unpack(head)
            data = f.read(n)
            if len(data) < n:
                return
            yield t, data


def read_frames_csv(path):
    """[(idx, time_unix, file), ...]; rows that are cut off or unreadable are skipped."""
    rows = []
    with open(path, newline="") as f:
        for r in csv.reader(f):
            if not r or r[0] == "idx":
                continue
            try:
                rows.append((int(r[0]), float(r[1]), r[2]))
            except (ValueError, IndexError):
                continue
    return rows


def read_meta(folder):
    with open(os.path.join(folder, META_FILE)) as f:
        return json.load(f)
