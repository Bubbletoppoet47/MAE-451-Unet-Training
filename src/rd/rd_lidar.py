"""
rd_lidar.py - reads Unitree L2 packets.  The point maths is the same as Gimble's lidar_udp_reader.parse_point_cloud (a copy, so this
folder stands on its own), with two additions: it also returns the packet's own time stamp and the time of every point inside the packet.

The builders at the bottom make packets in the same wire format; the simulator uses them, and the tests check that what the builder
writes is what the parser reads back.
"""
import math  # sine, cosine, floor
import struct  # unpacks the binary packets

# numpy: arrays of points.
import numpy as np

# Packet sizes and type numbers.
import rd_format as fmt

# Byte positions inside a point packet's body: the calibration numbers...
OFF_PARAM = 52
# ...the scan settings...
OFF_SCALARS = 84
# ...the 300 measured distances...
OFF_RANGES = 120
# ...and the 300 brightness values.
OFF_INTENS = 720
# A point packet holds at most 300 points.
N_RANGES = 300
# Eight calibration numbers (floats).
_PARAM = struct.Struct("<8f")
# Eight scan numbers (floats) and the point count.
_SCALARS = struct.Struct("<8fI")
# The IMU packet's body: counter, size, time, quaternion, turning rates, accelerations.
_IMU = struct.Struct("<IIII4f3f3f")
# Counter, payload size and time stamp at the start of every body.
_INFO = struct.Struct("<IIII")


# The part of a datagram between its header and its tail.
def body_of(datagram):
    return datagram[fmt.HEADER_SIZE:-fmt.TAIL_SIZE]


# Turn one point packet into x, y, z points in the LiDAR's own frame.
def parse_point_packet(datagram):
    """One point packet (the whole UDP datagram) -> dict with
         seq, stamp           the sensor's own counter and time (s)
         pts                  (M,4) x,y,z (m, LiDAR frame), intensity
         dt                   (M,) seconds from the packet's stamp to each point (0 when the packet gives no usable time step)
       or None when it is not a complete point packet."""
    # Cut off the header and tail.
    body = body_of(datagram)
    # Too short to be a whole point packet.
    if len(body) < fmt.POINT_BODY:
        # Say so.
        return None
    # The packet's counter and its time stamp.
    seq, _ps, sec, nsec = _INFO.unpack_from(body, 0)
    # The sensor's calibration: axis offsets, angle biases, mirror angles and the distance bias and scale.
    (a_axis, b_axis, theta_bias, alpha_bias, beta, xi, range_bias, range_scale) = _PARAM.unpack_from(body, OFF_PARAM)
    # The scan settings: start angle and step, distance limits, angle and time steps, number of points.
    (h_start, h_step, scan_period, r_min, r_max, a_min, a_inc, t_inc, point_num) = _SCALARS.unpack_from(body, OFF_SCALARS)
    # How many points this packet really holds.
    n = int(min(point_num, N_RANGES))
    # The measured distances (raw units).
    ranges = np.frombuffer(body, dtype="<u2", count=N_RANGES, offset=OFF_RANGES)[:n].astype(np.float64)
    # The brightness of each point.
    inten = np.frombuffer(body, dtype="<u1", count=N_RANGES, offset=OFF_INTENS)[:n]
    # Point numbers 0, 1, 2 ... n-1.
    j = np.arange(n, dtype=np.float64)
    # Up-down angle of each point: start + bias + number * step.
    alpha = a_min + alpha_bias + j * a_inc
    # Turning angle of each point, the same way.
    theta = h_start + theta_bias + j * h_step
    # Sine and cosine of the two mirror angles.
    sb, cb, sx, cx = math.sin(beta), math.cos(beta), math.sin(xi), math.cos(xi)
    # Distance in metres: raw value plus bias, times scale.
    r = range_scale * (ranges + range_bias)
    # Keep a point only if it has a return and lies between the minimum and maximum distance.
    valid = (ranges >= 1) & (r >= r_min) & (r <= r_max)
    # Sine and cosine of the two direction angles.
    sa, ca, st, ct = np.sin(alpha), np.cos(alpha), np.sin(theta), np.cos(theta)
    # The next three lines are the sensor's own formula (copied from Gimble's reader) that turns angle and distance into a position.
    A = (-cb * sx + sb * cx * sa) * r + b_axis
    B = ca * cx * r
    C = (sb * sx + cb * cx * sa) * r
    # Final x...
    x = ct * A - st * B
    # ...y...
    y = st * A + ct * B
    # ...and z, in metres.
    z = C + a_axis
    # Points as rows of x, y, z and brightness, valid ones only.
    pts = np.column_stack([x, y, z, inten.astype(np.float64)])[valid].astype(np.float32)
    # Time between neighbouring points, if the packet gives a believable one (under 10 ms).
    step = float(t_inc) if (np.isfinite(t_inc) and 0.0 < t_inc < 0.01) else 0.0
    # The result: counter, packet time, points, and each point's time after the packet's time.
    return dict(seq=seq, stamp=sec + nsec * 1e-9, pts=pts, dt=(j[valid] * step).astype(np.float32))


# Turn one IMU packet into orientation, turning rates and accelerations.
def parse_imu_packet(datagram):
    """-> dict(seq, stamp, q (x,y,z,w), w (rad/s), a (m/s^2)) or None."""
    # Cut off the header and tail.
    body = body_of(datagram)
    # Too short to be a whole IMU packet.
    if len(body) < fmt.IMU_BODY:
        # Say so.
        return None
    # Counter, time, quaternion (qx..qw), turning rates (w) and accelerations (a).
    seq, _ps, sec, nsec, qx, qy, qz, qw, wx, wy, wz, ax, ay, az = _IMU.unpack_from(body, 0)
    # Gather them in a dictionary.
    return dict(seq=seq, stamp=sec + nsec * 1e-9, q=(qx, qy, qz, qw), w=(wx, wy, wz), a=(ax, ay, az))


# Packet BUILDERS follow: the simulator and the tests use them to make fake packets.
# ---------------------------------------------------------------------------------------------------------------------
# Builders (the simulator and the tests)
# ---------------------------------------------------------------------------------------------------------------------

# Put the magic, type and size in front of a body and an empty tail behind it.
def _wrap(ptype, body):
    # Header, body, then 12 zero bytes of tail.
    return struct.pack("<4sII", fmt.FRAME_MAGIC, ptype, len(body) + fmt.HEADER_SIZE + fmt.TAIL_SIZE) + body + b"\x00" * fmt.TAIL_SIZE


# Split a time in seconds into whole seconds and nanoseconds, as the sensor stores it.
def _split_stamp(t):
    # Whole seconds.
    sec = int(math.floor(t))
    # The rest, in nanoseconds.
    nsec = int(round((t - sec) * 1e9))
    # Rounding can give a full second...
    if nsec >= 1_000_000_000:
        # ...so carry it over.
        sec, nsec = sec + 1, nsec - 1_000_000_000
    # The two numbers.
    return sec, nsec


# Make a point packet with the simplest calibration (no biases, mirror angles zero).
def build_point_packet(seq, stamp, theta_start, theta_step, alpha_min, alpha_step, ranges_m, intensities=None,
                       time_increment=0.0, range_min=0.05, range_max=40.0):
    """A point packet with the simplest calibration (no biases, beta = xi = 0): the direction of sample j is
       (-sin(theta) cos(alpha), cos(theta) cos(alpha), sin(alpha)),  theta = theta_start + j*theta_step,  alpha = alpha_min + j*alpha_step.
       ranges_m: up to 300 distances in metres (0 = no return)."""
    # Distances in metres, as numbers.
    ranges_m = np.asarray(ranges_m, np.float64)
    # How many points.
    n = len(ranges_m)
    # A packet cannot hold more than 300.
    if n > N_RANGES:
        # Say so.
        raise ValueError("a point packet holds at most 300 points")
    # An empty body of the right size.
    body = bytearray(fmt.POINT_BODY)
    # The time stamp in the sensor's form.
    sec, nsec = _split_stamp(stamp)
    # Write the counter, size and time.
    _INFO.pack_into(body, 0, seq & 0xFFFFFFFF, fmt.POINT_BODY, sec, nsec)
    # Write the calibration: all zero except the scale, so raw units are millimetres.
    _PARAM.pack_into(body, OFF_PARAM, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.001)      # range_scale: the ranges are millimetres
    # Write the scan settings and the point count.
    _SCALARS.pack_into(body, OFF_SCALARS, theta_start, theta_step, 0.0, range_min, range_max, alpha_min, alpha_step,
                       time_increment, n)
    # Distances in millimetres, as 16-bit whole numbers.
    mm = np.clip(np.round(ranges_m * 1000.0), 0, 65535).astype("<u2")
    # Put them in the body.
    body[OFF_RANGES:OFF_RANGES + 2 * n] = mm.tobytes()
    # No brightness given...
    if intensities is None:
        # ...use 100 for every point.
        intensities = np.full(n, 100, np.uint8)
    # Put the brightness values in the body.
    body[OFF_INTENS:OFF_INTENS + n] = np.asarray(intensities, np.uint8).tobytes()
    # Add the header and tail.
    return _wrap(fmt.TYPE_POINT, bytes(body))


# Make an IMU packet from an orientation, turning rates and accelerations.
def build_imu_packet(seq, stamp, q, w, a):
    # The time stamp in the sensor's form.
    sec, nsec = _split_stamp(stamp)
    # Pack everything into the body.
    body = _IMU.pack(seq & 0xFFFFFFFF, fmt.IMU_BODY, sec, nsec, *q, *w, *a)
    # Add the header and tail.
    return _wrap(fmt.TYPE_IMU, body)
