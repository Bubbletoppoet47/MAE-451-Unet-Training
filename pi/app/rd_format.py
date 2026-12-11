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
import csv  # reads frames.csv
import json  # reads meta.json
import os  # file paths, flushing to disk
import struct  # packs and unpacks binary records

# The recording format's name, stored in meta.json.
FORMAT = "gimble-rd-1"
# File name of the raw LiDAR packet log.
UDP_FILE = "udp.bin"
# File name of the list of camera pictures.
FRAMES_CSV = "frames.csv"
# Folder of the camera pictures.
FRAMES_DIR = "frames"
# File name of the calibration and settings.
META_FILE = "meta.json"
# Folder on the drive that holds recordings.
RD_FOLDER = "rd_dataset"            # next to dataset/ on the drive; the normal programs never look in it

# First bytes of udp.bin; a different start means it is not one of ours.
UDP_MAGIC = b"GRDU1\n"
# Each record starts with the arrival time (float64) and the packet length (uint32).
_REC = struct.Struct("<dI")

# The LiDAR's packet layout: just enough to tell the packets apart.
# --- the Unitree L2 wire format (the parts needed to tell packets apart) ---
# Every packet starts with these four bytes.
FRAME_MAGIC = bytes([0x55, 0xAA, 0x05, 0x0A])
# Bytes before the packet's body.
HEADER_SIZE = 12                    # magic(4) packet_type(4) packet_size(4)
# Bytes after the packet's body.
TAIL_SIZE = 12
# Packet type number of a packet of LiDAR points.
TYPE_POINT = 102
# Packet type number of an IMU packet (the sensor's own motion measurement).
TYPE_IMU = 104
# Size of a point packet's body in bytes.
POINT_BODY = 1020
# Size of an IMU packet's body in bytes.
IMU_BODY = 56
# The header: magic, type, total size.
_HDR = struct.Struct("<4sII")
# Counter, payload size and time stamp: the first 16 bytes of a point or IMU body.
_INFO = struct.Struct("<IIII")      # DataInfo: seq, payload_size, stamp.sec, stamp.nsec  (first 16 bytes of a point or IMU body)


# Read just the type, counter and time of a packet, without decoding it.
def peek(data):
    """(packet_type, seq, stamp_seconds) of one datagram, or None when it is not an L2 packet.
    seq and stamp are None for a packet type that has none (version, ack ...)."""
    # Too short, or wrong first bytes: not a LiDAR packet.
    if len(data) < HEADER_SIZE + TAIL_SIZE or data[:4] != FRAME_MAGIC:
        # Tell the caller it is not one.
        return None
    # Unpack the header; only the type is needed.
    _m, ptype, _size = _HDR.unpack_from(data, 0)
    # Other packet types (version, ack ...) have no counter or time.
    if ptype not in (TYPE_POINT, TYPE_IMU) or len(data) < HEADER_SIZE + _INFO.size + TAIL_SIZE:
        # Give the type alone.
        return ptype, None, None
    # Read the counter and the time stamp (seconds and nanoseconds).
    seq, _ps, sec, nsec = _INFO.unpack_from(data, HEADER_SIZE)
    # Type, counter and the time in seconds.
    return ptype, seq, sec + nsec * 1e-9


# Four 32-bit floats: the IMU's orientation quaternion.
_QUAT = struct.Struct("<4f")


# Read just the orientation of an IMU packet.
def peek_quat(data):
    """(x, y, z, w) of an IMU packet's quaternion as it came (not normalised), or None when the datagram is not a whole IMU packet."""
    # Not a whole IMU packet.
    if len(data) < HEADER_SIZE + IMU_BODY + TAIL_SIZE or data[:4] != FRAME_MAGIC:
        return None
    # It is some other packet type.
    if _HDR.unpack_from(data, 0)[1] != TYPE_IMU:
        return None
    # The quaternion sits right after the 16-byte info block.
    return _QUAT.unpack_from(data, HEADER_SIZE + _INFO.size)


# Writes packets to udp.bin as they arrive.
class UdpLogWriter:
    """Appends datagrams to udp.bin.  Not thread safe: one writer thread owns it."""

    # Open the file and write the magic bytes first.
    def __init__(self, path):
        # Remember the path.
        self.path = path
        # Open for writing in binary.
        self.f = open(path, "wb")
        # The file's first bytes.
        self.f.write(UDP_MAGIC)
        # Number of packets written.
        self.records = 0
        # Bytes written so far.
        self.bytes = len(UDP_MAGIC)

    # Append one packet with the time it arrived.
    def write(self, t, data):
        # The record header: arrival time and length.
        self.f.write(_REC.pack(t, len(data)))
        # The packet itself, exactly as it came.
        self.f.write(data)
        # Count it.
        self.records += 1
        # Add its size to the byte count.
        self.bytes += _REC.size + len(data)

    # Push what has been written out of Python's buffer.
    def flush(self, sync=False):
        # Hand it to the operating system.
        self.f.flush()
        # Optionally force it onto the disk itself (survives pulling the power).
        if sync:
            # Some drives do not support this.
            try:
                # Ask the operating system to write it to the drive.
                os.fsync(self.f.fileno())
            # Not supported or failed...
            except OSError:
                # ...then carry on without it.
                pass

    # Finish the file.
    def close(self):
        # Flush first...
        try:
            # ...so every record is written...
            self.f.flush()
        # ...and close the file even if the flush failed.
        finally:
            # Close it.
            self.f.close()


# Read the packets back, one at a time.
def read_udp_log(path):
    """Yields (t_arrival, datagram_bytes) in the order they arrived.  Stops quietly at a cut-off last record."""
    # Open the log for reading.
    with open(path, "rb") as f:
        # The first bytes must be the magic.
        if f.read(len(UDP_MAGIC)) != UDP_MAGIC:
            # Not our file: say so.
            raise ValueError(f"{path} is not a Gimble R&D udp.bin")
        # Read record after record.
        while True:
            # The record header.
            head = f.read(_REC.size)
            # The file ends here.
            if len(head) < _REC.size:
                # Stop.
                return
            # Arrival time and packet length.
            t, n = _REC.unpack(head)
            # The packet.
            data = f.read(n)
            # The last record was cut off (power pulled): ignore it.
            if len(data) < n:
                # Stop quietly; everything before it was read.
                return
            # Hand this packet to the caller, then carry on.
            yield t, data


# Read the list of camera pictures.
def read_frames_csv(path):
    """[(idx, time_unix, file), ...]; rows that are cut off or unreadable are skipped."""
    # The pictures found.
    rows = []
    # Open the CSV.
    with open(path, newline="") as f:
        # One row at a time.
        for r in csv.reader(f):
            # Skip empty lines and the header row.
            if not r or r[0] == "idx":
                continue
            # Convert the first three columns.
            try:
                # Picture number, time on the Pi's clock, file name.
                rows.append((int(r[0]), float(r[1]), r[2]))
            # A cut-off or damaged row...
            except (ValueError, IndexError):
                # ...is skipped.
                continue
    # All the good rows.
    return rows


# Read the recording's settings file.
def read_meta(folder):
    # Open meta.json.
    with open(os.path.join(folder, META_FILE)) as f:
        # Parse it.
        return json.load(f)
