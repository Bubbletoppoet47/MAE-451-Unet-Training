"""
rd_rot.py - small rotation toolbox (numpy only): quaternions (x, y, z, w), rotation matrices, integrating a gyro, looking up the
orientation at any time, and the 24 axis-aligned ways two sensors can be mounted relative to each other.
"""
import itertools
import math

import numpy as np


def quat_to_mat(q):
    """(...,4) x,y,z,w -> (...,3,3).  The quaternion is normalised first."""
    q = np.asarray(q, float)
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    R = np.empty(q.shape[:-1] + (3, 3))
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return R


def mat_to_quat(R):
    """(...,3,3) -> (...,4) x,y,z,w with w >= 0."""
    R = np.asarray(R, float)
    lead = R.shape[:-2]
    R = R.reshape(-1, 3, 3)
    t = np.stack([R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], 1)
    k = np.argmax(t, 1)
    q = np.zeros((len(R), 4))
    for case in range(4):
        m = k == case
        if not m.any():
            continue
        r = R[m]
        if case == 0:
            s = np.sqrt(1 + t[m, 0]) * 2
            w, x, y, z = s / 4, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 1, 0] - r[:, 0, 1]) / s
        elif case == 1:
            s = np.sqrt(1 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2
            x, w, y, z = s / 4, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s
        elif case == 2:
            s = np.sqrt(1 - r[:, 0, 0] + r[:, 1, 1] - r[:, 2, 2]) * 2
            y, w, x, z = s / 4, (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 1, 2] + r[:, 2, 1]) / s
        else:
            s = np.sqrt(1 - r[:, 0, 0] - r[:, 1, 1] + r[:, 2, 2]) * 2
            z, w, x, y = s / 4, (r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s, (r[:, 1, 2] + r[:, 2, 1]) / s
        q[m] = np.stack([x, y, z, w], 1)
    q[q[:, 3] < 0] *= -1
    return q.reshape(lead + (4,))


def make_continuous(q):
    """Flips the sign of quaternions where needed so neighbours are close (q and -q are the same rotation)."""
    q = np.array(q, float)
    if len(q) < 2:
        return q
    d = np.sum(q[1:] * q[:-1], axis=1)
    sign = np.concatenate([[1.0], np.cumprod(np.where(d < 0, -1.0, 1.0))])
    return q * sign[:, None]


def quat_at(t_track, q_track, t):
    """Orientation (unit quaternions, normalised linear interpolation) at times t.  Outside the track the end values are held."""
    t_track = np.asarray(t_track, float)
    t = np.asarray(t, float)
    n = len(t_track)
    if n == 1:
        return np.tile(q_track[0], (len(t), 1))
    i = np.clip(np.searchsorted(t_track, t), 1, n - 1)
    t0, t1 = t_track[i - 1], t_track[i]
    f = np.clip((t - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)[:, None]
    q = (1 - f) * q_track[i - 1] + f * q_track[i]
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


def integrate_gyro(t, w):
    """Orientation from angular rates.  t (n,) seconds, w (n,3) rad/s in the sensor's own axes.
    Returns (n,4) quaternions x,y,z,w: the orientation of the sensor at each time relative to where it started (identity at t[0])."""
    t = np.asarray(t, float)
    w = np.asarray(w, float)
    n = len(t)
    q = np.zeros((n, 4))
    q[:, 3] = 1.0
    x, y, z, s = 0.0, 0.0, 0.0, 1.0
    for k in range(1, n):
        dt = t[k] - t[k - 1]
        if dt <= 0:
            q[k] = (x, y, z, s)
            continue
        wx, wy, wz = (w[k - 1] + w[k]) * 0.5
        ang = math.sqrt(wx * wx + wy * wy + wz * wz) * dt
        if ang < 1e-12:
            q[k] = (x, y, z, s)
            continue
        h = ang * 0.5
        c, sn = math.cos(h), math.sin(h) / (ang / dt)       # sin(h) * (axis) = sin(h) * w / |w|
        dx, dy, dz, dw = wx * sn, wy * sn, wz * sn, c
        # q = q * dq  (rotation about the sensor's own axes)
        nx = s * dx + x * dw + y * dz - z * dy
        ny = s * dy - x * dz + y * dw + z * dx
        nz = s * dz + x * dy - y * dx + z * dw
        ns = s * dw - x * dx - y * dy - z * dz
        norm = math.sqrt(nx * nx + ny * ny + nz * nz + ns * ns)
        x, y, z, s = nx / norm, ny / norm, nz / norm, ns / norm
        q[k] = (x, y, z, s)
    return q


def axes_24():
    """The 24 proper rotations that map each axis onto an axis (every way two sensors can be bolted to the same rig)."""
    mats = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            M = np.zeros((3, 3))
            for i, (p, sg) in enumerate(zip(perm, signs)):
                M[i, p] = sg
            if np.linalg.det(M) > 0:
                mats.append(M)
    return mats


def axes_name(M):
    """'x -> -y, y -> x, z -> z'-style name of an axis map: where each IMU axis points in the LiDAR's axes."""
    M = np.asarray(M)
    names = "xyz"
    parts = []
    for j in range(3):                                   # IMU axis j is column j of M (p_lidar = M p_imu)
        i = int(np.argmax(np.abs(M[:, j])))
        parts.append(f"{names[j]}->{'-' if M[i, j] < 0 else ''}{names[i]}")
    return "  ".join(parts)


def rodrigues(rv):
    """Rotation vector (...,3) -> matrices (...,3,3)."""
    rv = np.asarray(rv, float)
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    k = rv / np.maximum(th, 1e-12)
    K = np.zeros(rv.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s = np.sin(th)[..., None]
    c = np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def rot_angle_deg(R):
    """Angle of a rotation matrix, degrees."""
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    return np.degrees(np.arccos(np.clip(c, -1, 1)))
