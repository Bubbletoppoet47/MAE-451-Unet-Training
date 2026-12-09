"""
rd_lidar.py - reads Unitree L2 packets.  The point maths is the same as Gimble's lidar_udp_reader.parse_point_cloud (a copy, so this
folder stands on its own), with two additions: it also returns the packet's own time stamp and the time of every point inside the packet.

The builders at the bottom make packets in the same wire format; the simulator uses them, and the tests check that what the builder
writes is what the parser reads back.
"""
import math
import struct

import numpy as np

import rd_format as fmt

OFF_PARAM = 52
OFF_SCALARS = 84
OFF_RANGES = 120
OFF_INTENS = 720
N_RANGES = 300
_PARAM = struct.Struct("<8f")
_SCALARS = struct.Struct("<8fI")
_IMU = struct.Struct("<IIII4f3f3f")
_INFO = struct.Struct("<IIII")


def body_of(datagram):
    return datagram[fmt.HEADER_SIZE:-fmt.TAIL_SIZE]


def parse_point_packet(datagram):
    """One point packet (the whole UDP datagram) -> dict with
         seq, stamp           the sensor's own counter and time (s)
         pts                  (M,4) x,y,z (m, LiDAR frame), intensity
         dt                   (M,) seconds from the packet's stamp to each point (0 when the packet gives no usable time step)
       or None when it is not a complete point packet."""
    body = body_of(datagram)
    if len(body) < fmt.POINT_BODY:
        return None
    seq, _ps, sec, nsec = _INFO.unpack_from(body, 0)
    (a_axis, b_axis, theta_bias, alpha_bias, beta, xi, range_bias, range_scale) = _PARAM.unpack_from(body, OFF_PARAM)
    (h_start, h_step, scan_period, r_min, r_max, a_min, a_inc, t_inc, point_num) = _SCALARS.unpack_from(body, OFF_SCALARS)
    n = int(min(point_num, N_RANGES))
    ranges = np.frombuffer(body, dtype="<u2", count=N_RANGES, offset=OFF_RANGES)[:n].astype(np.float64)
    inten = np.frombuffer(body, dtype="<u1", count=N_RANGES, offset=OFF_INTENS)[:n]
    j = np.arange(n, dtype=np.float64)
    alpha = a_min + alpha_bias + j * a_inc
    theta = h_start + theta_bias + j * h_step
    sb, cb, sx, cx = math.sin(beta), math.cos(beta), math.sin(xi), math.cos(xi)
    r = range_scale * (ranges + range_bias)
    valid = (ranges >= 1) & (r >= r_min) & (r <= r_max)
    sa, ca, st, ct = np.sin(alpha), np.cos(alpha), np.sin(theta), np.cos(theta)
    A = (-cb * sx + sb * cx * sa) * r + b_axis
    B = ca * cx * r
    C = (sb * sx + cb * cx * sa) * r
    x = ct * A - st * B
    y = st * A + ct * B
    z = C + a_axis
    pts = np.column_stack([x, y, z, inten.astype(np.float64)])[valid].astype(np.float32)
    step = float(t_inc) if (np.isfinite(t_inc) and 0.0 < t_inc < 0.01) else 0.0
    return dict(seq=seq, stamp=sec + nsec * 1e-9, pts=pts, dt=(j[valid] * step).astype(np.float32))


def parse_imu_packet(datagram):
    """-> dict(seq, stamp, q (x,y,z,w), w (rad/s), a (m/s^2)) or None."""
    body = body_of(datagram)
    if len(body) < fmt.IMU_BODY:
        return None
    seq, _ps, sec, nsec, qx, qy, qz, qw, wx, wy, wz, ax, ay, az = _IMU.unpack_from(body, 0)
    return dict(seq=seq, stamp=sec + nsec * 1e-9, q=(qx, qy, qz, qw), w=(wx, wy, wz), a=(ax, ay, az))


# ---------------------------------------------------------------------------------------------------------------------
# Builders (the simulator and the tests)
# ---------------------------------------------------------------------------------------------------------------------

def _wrap(ptype, body):
    return struct.pack("<4sII", fmt.FRAME_MAGIC, ptype, len(body) + fmt.HEADER_SIZE + fmt.TAIL_SIZE) + body + b"\x00" * fmt.TAIL_SIZE


def _split_stamp(t):
    sec = int(math.floor(t))
    nsec = int(round((t - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec, nsec = sec + 1, nsec - 1_000_000_000
    return sec, nsec


def build_point_packet(seq, stamp, theta_start, theta_step, alpha_min, alpha_step, ranges_m, intensities=None,
                       time_increment=0.0, range_min=0.05, range_max=40.0):
    """A point packet with the simplest calibration (no biases, beta = xi = 0): the direction of sample j is
       (-sin(theta) cos(alpha), cos(theta) cos(alpha), sin(alpha)),  theta = theta_start + j*theta_step,  alpha = alpha_min + j*alpha_step.
       ranges_m: up to 300 distances in metres (0 = no return)."""
    ranges_m = np.asarray(ranges_m, np.float64)
    n = len(ranges_m)
    if n > N_RANGES:
        raise ValueError("a point packet holds at most 300 points")
    body = bytearray(fmt.POINT_BODY)
    sec, nsec = _split_stamp(stamp)
    _INFO.pack_into(body, 0, seq & 0xFFFFFFFF, fmt.POINT_BODY, sec, nsec)
    _PARAM.pack_into(body, OFF_PARAM, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.001)      # range_scale: the ranges are millimetres
    _SCALARS.pack_into(body, OFF_SCALARS, theta_start, theta_step, 0.0, range_min, range_max, alpha_min, alpha_step,
                       time_increment, n)
    mm = np.clip(np.round(ranges_m * 1000.0), 0, 65535).astype("<u2")
    body[OFF_RANGES:OFF_RANGES + 2 * n] = mm.tobytes()
    if intensities is None:
        intensities = np.full(n, 100, np.uint8)
    body[OFF_INTENS:OFF_INTENS + n] = np.asarray(intensities, np.uint8).tobytes()
    return _wrap(fmt.TYPE_POINT, bytes(body))


def build_imu_packet(seq, stamp, q, w, a):
    sec, nsec = _split_stamp(stamp)
    body = _IMU.pack(seq & 0xFFFFFFFF, fmt.IMU_BODY, sec, nsec, *q, *w, *a)
    return _wrap(fmt.TYPE_IMU, body)
