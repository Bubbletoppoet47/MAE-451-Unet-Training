"""
lidar_udp_reader.py

A from-scratch Python reader for the Unitree 4D LiDAR L2, talking directly
to it over Ethernet/UDP - no vendor app, no C++ build required. This exists
because Unitree doesn't actually ship a standalone Windows viewer app (the
"Unilidar 2 User Manual" describes software that isn't separately
downloadable); all they publish is the closed-source C++ SDK
(unilidar_sdk2), which only builds on Linux.

Everything this script needs was pulled directly from that SDK's own
headers (which are just data + open, readable math - not reverse
engineered) and cross-checked by compiling a tiny C++ probe against them
to get ground-truth struct sizes/offsets, since a couple of the header's
own doc comments turned out to be stale:
  - unitree_lidar_sdk2/unitree_lidar_sdk/include/unitree_lidar_protocol.h
    (wire format: frame header/tail, packet types, struct layouts)
  - unitree_lidar_sdk2/unitree_lidar_sdk/include/unitree_lidar_utilities.h
    (parseFromPacketToPointCloud - the raw-scan-line -> XYZ math)

The one part that ISN'T pulled from readable source: the SDK's actual
socket/command-sending code lives only as compiled object code inside
libunitree_lidar_sdk2.a, not as headers, so the outbound CRC's byte range
wasn't documented anywhere. It's now been confirmed empirically instead
(see lidar_command_probe.py): the CRC32 in the tail covers ONLY the
8-byte command payload (cmd_type + cmd_value), not the 12-byte frame
header, and msg_type_check is 0. build_user_ctrl_cmd_packet() below uses
that confirmed formula - verified against real hardware via ACK_SUCCESS
plus an actual stop/resume of rotation, not just a guess anymore.

Setup (matches what we already worked out for the vendor app):
  1. Give your Ethernet adapter the static IP 192.168.1.2 / 255.255.255.0
  2. Plug the L2 in via Ethernet and power it on
  3. Run this script - no admin/root needed, it's just a UDP socket

Usage:
    python lidar_udp_reader.py
    python lidar_udp_reader.py --local-port 6201
    python lidar_udp_reader.py --no-start-command   # just listen, don't send anything
"""
import argparse  # the command-line options
import math  # sines and cosines
import socket  # UDP network sockets
import struct  # turns bytes into numbers and back
import sys  # exit codes
import time  # times the one-second summaries
import zlib  # crc32, the checksum of the command packet

import numpy as np  # numpy: arrays

# ---------------------------------------------------------------------------
# Wire format constants (from unitree_lidar_protocol.h)
# ---------------------------------------------------------------------------

FRAME_HEADER_MAGIC = bytes([0x55, 0xAA, 0x05, 0x0A])  # the four bytes every packet starts with
FRAME_TAIL_MAGIC = bytes([0x00, 0xFF])  # the two bytes every packet ends with

LIDAR_USER_CMD_PACKET_TYPE = 100  # a command, sent to the L2
LIDAR_ACK_DATA_PACKET_TYPE = 101  # the L2's answer to a command
LIDAR_POINT_DATA_PACKET_TYPE = 102  # one scan line of points
LIDAR_2D_POINT_DATA_PACKET_TYPE = 103  # a 2D scan packet
LIDAR_IMU_DATA_PACKET_TYPE = 104  # motion-sensor readings
LIDAR_VERSION_PACKET_TYPE = 105  # version information
LIDAR_WORK_MODE_CONFIG_PACKET_TYPE = 107  # work mode settings

# LidarUserCtrlCmd.cmd_type values
USER_CMD_STANDBY_TYPE = 2   # cmd_value 0: start: cmd_value 1: standby

# The names of the status codes an ACK can carry.
ACK_STATUS_NAMES = {
    1: "ACK_SUCCESS",
    2: "ACK_CRC_ERROR",
    3: "ACK_HEADER_ERROR",
    4: "ACK_BLOCK_ERROR",
    5: "ACK_WAIT_ERROR (data not ready)",
}

FRAME_HEADER_SIZE = 12  # 4-byte magic + uint32 packet_type + uint32 packet_size
FRAME_TAIL_SIZE = 12    # uint32 crc32 + uint32 msg_type_check + 2 reserve + 2 tail magic

# Ground-truth byte offsets/sizes for LidarPointData, confirmed by compiling
# a small probe against the real header (the header's own "@note N bytes"
# comments for this struct and for LidarImuData/LidarVersionData turned out
# to be stale - these numbers are compiler-verified, not from the comments).
POINT_DATA_SIZE = 1020  # bytes in one point-data payload
POINT_DATA_OFF_INFO = 0  # where the info block starts
POINT_DATA_OFF_STATE = 16  # where the state block starts
POINT_DATA_OFF_PARAM = 52  # where the L2's eight calibration numbers start
POINT_DATA_OFF_SCALARS = 84   # com_horizontal_angle_start .. point_num
POINT_DATA_OFF_RANGES = 120   # uint16[300]
POINT_DATA_OFF_INTENSITIES = 720  # uint8[300]
POINT_DATA_NUM_RANGES = 300  # readings in one scan line

IMU_DATA_SIZE = 56  # bytes in an IMU payload
VERSION_DATA_SIZE = 80  # bytes in a version payload
ACK_DATA_SIZE = 16  # bytes in an ACK payload
USER_CTRL_CMD_PACKET_SIZE = 32  # compiler-verified: header(12) + cmd(8) + tail(12)

# ---------------------------------------------------------------------------
# Struct format strings (all little-endian, matching the compiled offsets)
# ---------------------------------------------------------------------------

_HEADER_FMT = struct.Struct("<4sII")                # magic, packet_type, packet_size
_TAIL_FMT = struct.Struct("<II2s2s")                # crc32, msg_type_check, reserve, tail

# LidarCalibParam: 8 floats (a_axis_dist, b_axis_dist, theta_angle_bias,
# alpha_angle_bias, beta_angle, xi_angle, range_bias, range_scale)
_PARAM_FMT = struct.Struct("<8f")  # eight decimals

# The 9 scalar fields between "param" and the ranges/intensities arrays:
# com_horizontal_angle_start, com_horizontal_angle_step, scan_period,
# range_min, range_max, angle_min, angle_increment, time_increment, point_num
_SCALARS_FMT = struct.Struct("<8fI")  # eight decimals, then a whole number (the point count)

_RANGES_FMT = struct.Struct(f"<{POINT_DATA_NUM_RANGES}H")  # 300 ranges, each a 16-bit whole number
_INTENSITIES_FMT = struct.Struct(f"<{POINT_DATA_NUM_RANGES}B")  # 300 intensities, each an 8-bit whole number

# LidarImuData: DataInfo(seq, payload_size, stamp.sec, stamp.nsec) +
# quaternion[4] + angular_velocity[3] + linear_acceleration[3]
_IMU_FMT = struct.Struct("<IIII4f3f3f")  # four whole numbers, then 4 + 3 + 3 decimals

# LidarVersionData: hw_version[4], sw_version[4], name[24], date[8], reserve[40]
_VERSION_FMT = struct.Struct("<4s4s24s8s40s")  # five fixed-length strings of bytes

# LidarAckData: packet_type, cmd_type, cmd_value, status (all uint32)
_ACK_FMT = struct.Struct("<IIII")  # four whole numbers

# LidarUserCtrlCmd: cmd_type, cmd_value (both uint32)
_USER_CTRL_CMD_FMT = struct.Struct("<II")  # two whole numbers: the command type and value


def build_user_ctrl_cmd_packet(cmd_type: int, cmd_value: int) -> bytes:
    """
    Build a LidarUserCtrlCmdPacket. CRC formula confirmed against real
    hardware by lidar_command_probe.py: crc32 over the 8-byte command
    payload only (header is NOT included), msg_type_check = 0.
    """
    # The 8-byte command payload.
    data = _USER_CTRL_CMD_FMT.pack(cmd_type, cmd_value)
    # The frame header: the marker, "command" as the packet type, and the packet size.
    header = _HEADER_FMT.pack(FRAME_HEADER_MAGIC, LIDAR_USER_CMD_PACKET_TYPE,
                               USER_CTRL_CMD_PACKET_SIZE)
    # The checksum of the payload alone, as an unsigned number.
    crc = zlib.crc32(data) & 0xFFFFFFFF
    # The tail: the checksum, a zero check field, two reserved bytes and the end marker.
    tail = _TAIL_FMT.pack(crc, 0, b"\x00\x00", FRAME_TAIL_MAGIC)
    # The whole packet.
    return header + data + tail


def parse_point_cloud(data: bytes):
    """
    Vectorized port of parseFromPacketToPointCloud() from
    unitree_lidar_utilities.h. `data` is the 1020-byte LidarPointData
    payload (i.e. the packet with the 12-byte frame header and 12-byte
    frame tail already stripped off).

    Returns an (M, 4) numpy array of [x, y, z, intensity] rows in meters.
    This used to be a pure-Python per-point loop with a couple of
    math.sin/cos calls per point; at ~55-60k points/sec that loop was the
    main source of lag (both its own cost, and it hogging the GIL and
    starving the plotting thread). Verified against the original
    scalar-loop version on synthetic data - identical output.
    """
    # The L2's eight calibration numbers, read from the payload.
    (a_axis_dist, b_axis_dist, theta_angle_bias, alpha_angle_bias,
     beta_angle, xi_angle, range_bias, range_scale) = _PARAM_FMT.unpack_from(
        data, POINT_DATA_OFF_PARAM)

    # Nine more numbers: the scan angles and limits, and the point count.
    (horiz_start, horiz_step, scan_period, range_min, range_max,
     angle_min, angle_increment, time_increment, point_num) = \
        _SCALARS_FMT.unpack_from(data, POINT_DATA_OFF_SCALARS)

    # How many readings in this scan line are real (at most 300).
    num_of_points = int(min(point_num, POINT_DATA_NUM_RANGES))

    # The raw range of each reading, as decimals.
    ranges = np.frombuffer(data, dtype="<u2", count=POINT_DATA_NUM_RANGES,
                            offset=POINT_DATA_OFF_RANGES)[:num_of_points].astype(np.float64)
    # The intensity of each reading.
    intensities = np.frombuffer(data, dtype="<u1", count=POINT_DATA_NUM_RANGES,
                                 offset=POINT_DATA_OFF_INTENSITIES)[:num_of_points]

    # The reading numbers 0, 1, 2 and so on.
    j = np.arange(num_of_points, dtype=np.float64)
    # Each reading's angle along the scan line: the start angle plus the bias, one step per reading.
    alpha = angle_min + alpha_angle_bias + j * angle_increment
    # Each reading's horizontal angle: the start angle plus the bias, one step per reading.
    theta = horiz_start + theta_angle_bias + j * horiz_step

    # The sine and cosine of the fixed angle beta...
    sin_beta, cos_beta = math.sin(beta_angle), math.cos(beta_angle)
    # ...and of the fixed angle xi.
    sin_xi, cos_xi = math.sin(xi_angle), math.cos(xi_angle)
    # Products of those, used several times below.
    cos_beta_sin_xi = cos_beta * sin_xi
    sin_beta_cos_xi = sin_beta * cos_xi
    sin_beta_sin_xi = sin_beta * sin_xi
    cos_beta_cos_xi = cos_beta * cos_xi

    # Each range with the L2's own bias and scale applied.
    range_float = range_scale * (ranges + range_bias)
    # Keep readings that are at least 1 and inside the allowed range.
    valid = (ranges >= 1) & (range_float >= range_min) & (range_float <= range_max)

    # The sines and cosines of the angles, for every reading.
    sin_alpha = np.sin(alpha)
    cos_alpha = np.cos(alpha)
    sin_theta = np.sin(theta)
    cos_theta = np.cos(theta)

    # Three values that mix the ranges with the angles (the L2's own geometry, ported from the SDK).
    A = (-cos_beta_sin_xi + sin_beta_cos_xi * sin_alpha) * range_float + b_axis_dist
    B = cos_alpha * cos_xi * range_float
    C = (sin_beta_sin_xi + cos_beta_cos_xi * sin_alpha) * range_float

    # Turn them by theta into x and y; z is C plus a fixed offset.
    x = cos_theta * A - sin_theta * B
    y = sin_theta * A + cos_theta * B
    z = C + a_axis_dist

    # Keep only the valid readings.
    x, y, z = x[valid], y[valid], z[valid]
    # Their intensities as decimals.
    intensity = intensities[valid].astype(np.float64)

    # One row per point: x, y, z, intensity.
    return np.column_stack([x, y, z, intensity])

def parse_imu(data: bytes):
    # Unpack the numbers: sequence number, payload size, time stamp, orientation, spin rate and acceleration.
    seq, payload_size, stamp_sec, stamp_nsec, qx, qy, qz, qw, \
        wx, wy, wz, ax, ay, az = _IMU_FMT.unpack_from(data, 0)
    # Keep the sequence number, orientation (quaternion), angular velocity and linear acceleration.
    return {
        "seq": seq,
        "quaternion": (qx, qy, qz, qw),
        "angular_velocity": (wx, wy, wz),
        "linear_acceleration": (ax, ay, az),
    }


def parse_version(data: bytes):
    # Unpack the fixed-length fields.
    hw, sw, name, date, _reserve = _VERSION_FMT.unpack_from(data, 0)

    # Text up to the first zero byte.
    def clean(b: bytes) -> str:
        # Cut at the first zero byte and read the rest as plain text.
        return b.split(b"\x00", 1)[0].decode("ascii", errors="replace")

    # The two versions written as a.b.c.d, and the name and date as text.
    return {
        "hw_version": ".".join(str(b) for b in hw),
        "sw_version": ".".join(str(b) for b in sw),
        "name": clean(name),
        "date": clean(date),
    }


def parse_ack(data: bytes):
    # Unpack the four numbers of the answer.
    packet_type, cmd_type, cmd_value, status = _ACK_FMT.unpack_from(data, 0)
    # The numbers, plus the status in words.
    return {
        "packet_type": packet_type,
        "cmd_type": cmd_type,
        "cmd_value": cmd_value,
        "status": status,
        "status_name": ACK_STATUS_NAMES.get(status, f"unknown ({status})"),
    }


def main():
    # The command-line options (the note at the top of this file is the help text).
    ap = argparse.ArgumentParser(description=__doc__)
    # The options: where to listen, where the L2 is, and whether to send the start command.
    ap.add_argument("--local-ip", default="0.0.0.0",
                     help="Local address to bind to (default: all interfaces)")
    ap.add_argument("--local-port", type=int, default=6201,
                     help="Local UDP port the L2 sends data to (default: 6201, "
                          "matches the L2's factory-default target port)")
    ap.add_argument("--lidar-ip", default="192.168.1.62",
                     help="L2's IP address (factory default: 192.168.1.62)")
    ap.add_argument("--lidar-port", type=int, default=6101,
                     help="L2's UDP port (factory default: 6101)")
    ap.add_argument("--no-start-command", action="store_true",
                     help="Just listen, don't send the experimental start command")
    # Read what was typed.
    args = ap.parse_args()

    # A UDP socket.
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    # Listen on the chosen address and port.
    sock.bind((args.local_ip, args.local_port))
    print(f"Listening for L2 UDP packets on {args.local_ip}:{args.local_port} ...")
    print("(If nothing arrives at all: check the static IP on your Ethernet "
          "adapter is 192.168.1.2/255.255.255.0, and that the L2 has power + "
          "link light.)")

    # Unless told not to, send the command that starts the L2 turning.
    if not args.no_start_command:
        cmd_packet = build_user_ctrl_cmd_packet(USER_CMD_STANDBY_TYPE, 0)  # 0 = start
        # Send it to the L2.
        sock.sendto(cmd_packet, (args.lidar_ip, args.lidar_port))
        print(f"Sent experimental 'start rotation' command to "
              f"{args.lidar_ip}:{args.lidar_port} ({len(cmd_packet)} bytes). "
              f"Watch for an ACK packet below to see if the L2 accepted it.\n")

    # When the last one-line summary was printed.
    last_report = time.time()
    # Counts since that summary: scan-line packets, IMU packets and points.
    cloud_packets_since_report = 0
    imu_packets_since_report = 0
    points_since_report = 0
    # The packet types seen so far, so each is announced once.
    seen_packet_types = set()

    try:
        # Receive packets until Ctrl+C.
        while True:
            # Wait for one packet and note who sent it.
            packet, addr = sock.recvfrom(4096)

            # Too short for a header and a tail: ignore it.
            if len(packet) < FRAME_HEADER_SIZE + FRAME_TAIL_SIZE:
                continue

            # Read the header.
            magic, packet_type, packet_size = _HEADER_FMT.unpack_from(packet, 0)
            # Not a packet from the L2: say so and ignore it.
            if magic != FRAME_HEADER_MAGIC:
                print(f"[warn] bad frame header from {addr}: {magic!r}")
                continue

            # The first packet of a new type: announce it.
            if packet_type not in seen_packet_types:
                seen_packet_types.add(packet_type)
                print(f"[info] first time seeing packet_type={packet_type}, "
                      f"len={len(packet)} bytes")

            # The payload between the header and the tail.
            body = packet[FRAME_HEADER_SIZE:-FRAME_TAIL_SIZE]

            # A scan line of points.
            if packet_type == LIDAR_POINT_DATA_PACKET_TYPE and len(body) >= POINT_DATA_SIZE:
                # Turn it into rows of x, y, z, intensity.
                points = parse_point_cloud(body)
                # Update the counts.
                cloud_packets_since_report += 1
                points_since_report += len(points)
                # The first scan line since the last summary: print a few of its points.
                if cloud_packets_since_report == 1:
                    print(f"\nFirst point-cloud scan line: {len(points)} valid points")
                    for p in points[:5]:
                        print(f"  x={p[0]:+.3f}  y={p[1]:+.3f}  z={p[2]:+.3f}  intensity={p[3]}")

            # A motion-sensor packet.
            elif packet_type == LIDAR_IMU_DATA_PACKET_TYPE and len(body) >= IMU_DATA_SIZE:
                imu_packets_since_report += 1
                # Show the first one since the last summary.
                if imu_packets_since_report == 1:
                    imu = parse_imu(body)
                    print(f"\nFirst IMU packet: quaternion={imu['quaternion']}")

            # A version packet: show it.
            elif packet_type == LIDAR_VERSION_PACKET_TYPE and len(body) >= VERSION_DATA_SIZE:
                v = parse_version(body)
                print(f"\nLiDAR version info: {v}")

            # The L2's answer to a command: show it.
            elif packet_type == LIDAR_ACK_DATA_PACKET_TYPE and len(body) >= ACK_DATA_SIZE:
                ack = parse_ack(body)
                print(f"\nACK received: {ack}")

            # Print a one-line throughput summary every second.
            now = time.time()
            if now - last_report >= 1.0:
                print(f"[{time.strftime('%H:%M:%S')}] "
                      f"{cloud_packets_since_report} scan-line packets "
                      f"({points_since_report} pts), "
                      f"{imu_packets_since_report} IMU packets in the last "
                      f"{now - last_report:.1f}s")
                # Start a new second: reset the counts.
                last_report = now
                cloud_packets_since_report = 0
                imu_packets_since_report = 0
                points_since_report = 0

    except KeyboardInterrupt:
        print("\nStopped.")
        # Close the socket.
        sock.close()
        # Leave quietly.
        sys.exit(0)


# Run when the file is started directly.
if __name__ == "__main__":
    main()
