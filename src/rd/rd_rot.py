"""
rd_rot.py - small rotation toolbox (numpy only): quaternions (x, y, z, w), rotation matrices, integrating a gyro, looking up the
orientation at any time, and the 24 axis-aligned ways two sensors can be mounted relative to each other.
"""
import itertools  # all permutations and sign combinations
import math  # square roots, sine, cosine

# numpy: arrays and matrices
import numpy as np


# Turn orientation quaternions (x, y, z, w) into 3x3 rotation matrices.
def quat_to_mat(q):
    """(...,4) x,y,z,w -> (...,3,3).  The quaternion is normalised first."""
    # The quaternions as numbers.
    q = np.asarray(q, float)
    # Make each one length 1, as a rotation needs (never divide by zero).
    q = q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)
    # The four parts of each quaternion.
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    # Room for the matrices.
    R = np.empty(q.shape[:-1] + (3, 3))
    # The nine entries of the rotation matrix, from the standard formula.
    R[..., 0, 0] = 1 - 2 * (y * y + z * z)
    R[..., 0, 1] = 2 * (x * y - z * w)
    R[..., 0, 2] = 2 * (x * z + y * w)
    R[..., 1, 0] = 2 * (x * y + z * w)
    R[..., 1, 1] = 1 - 2 * (x * x + z * z)
    R[..., 1, 2] = 2 * (y * z - x * w)
    R[..., 2, 0] = 2 * (x * z - y * w)
    R[..., 2, 1] = 2 * (y * z + x * w)
    R[..., 2, 2] = 1 - 2 * (x * x + y * y)
    # The rotation matrices.
    return R


# Turn rotation matrices back into quaternions (the reverse of the function above).
def mat_to_quat(R):
    """(...,3,3) -> (...,4) x,y,z,w with w >= 0."""
    # The matrices as numbers.
    R = np.asarray(R, float)
    # Remember the leading shape so it can be restored at the end.
    lead = R.shape[:-2]
    # Treat them as one flat list of matrices.
    R = R.reshape(-1, 3, 3)
    # The trace and the three diagonal values: their largest tells which formula is safest.
    t = np.stack([R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], R[:, 0, 0], R[:, 1, 1], R[:, 2, 2]], 1)
    # For each matrix, which of the four is largest.
    k = np.argmax(t, 1)
    # Room for the answers.
    q = np.zeros((len(R), 4))
    # Handle the matrices of each case together.
    for case in range(4):
        # Which matrices belong to this case.
        m = k == case
        # None do.
        if not m.any():
            # Skip this case.
            continue
        # Those matrices.
        r = R[m]
        # The trace is the largest: solve for w first.
        if case == 0:
            # A scale factor from the trace.
            s = np.sqrt(1 + t[m, 0]) * 2
            # w from s; x, y, z from differences of matrix entries.
            w, x, y, z = s / 4, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 1, 0] - r[:, 0, 1]) / s
        # The first diagonal value is the largest: solve for x first.
        elif case == 1:
            s = np.sqrt(1 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2
            x, w, y, z = s / 4, (r[:, 2, 1] - r[:, 1, 2]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s
        # The second is the largest: solve for y first.
        elif case == 2:
            s = np.sqrt(1 - r[:, 0, 0] + r[:, 1, 1] - r[:, 2, 2]) * 2
            y, w, x, z = s / 4, (r[:, 0, 2] - r[:, 2, 0]) / s, (r[:, 0, 1] + r[:, 1, 0]) / s, (r[:, 1, 2] + r[:, 2, 1]) / s
        # The third is the largest: solve for z first.
        else:
            s = np.sqrt(1 - r[:, 0, 0] - r[:, 1, 1] + r[:, 2, 2]) * 2
            z, w, x, y = s / 4, (r[:, 1, 0] - r[:, 0, 1]) / s, (r[:, 0, 2] + r[:, 2, 0]) / s, (r[:, 1, 2] + r[:, 2, 1]) / s
        # Store the answers in x, y, z, w order.
        q[m] = np.stack([x, y, z, w], 1)
    # q and -q are the same rotation; always keep w positive.
    q[q[:, 3] < 0] *= -1
    # Give the answer back in the original shape.
    return q.reshape(lead + (4,))


# Flip signs so each quaternion is close to the one before it (no sudden jumps in a track).
def make_continuous(q):
    """Flips the sign of quaternions where needed so neighbours are close (q and -q are the same rotation)."""
    # A copy as numbers.
    q = np.array(q, float)
    # One quaternion or none: nothing to fix.
    if len(q) < 2:
        # Give it back as it is.
        return q
    # How well each quaternion lines up with the one before it (negative = pointing the opposite way).
    d = np.sum(q[1:] * q[:-1], axis=1)
    # A running +1 / -1 sign: flips each time the neighbours disagree.
    sign = np.concatenate([[1.0], np.cumprod(np.where(d < 0, -1.0, 1.0))])
    # Apply the signs.
    return q * sign[:, None]


# Look up the orientation at any times, from a track of orientations.
def quat_at(t_track, q_track, t):
    """Orientation (unit quaternions, normalised linear interpolation) at times t.  Outside the track the end values are held."""
    # The times of the track.
    t_track = np.asarray(t_track, float)
    # The times asked for.
    t = np.asarray(t, float)
    # Length of the track.
    n = len(t_track)
    # A track with one point...
    if n == 1:
        # ...gives that orientation at every time.
        return np.tile(q_track[0], (len(t), 1))
    # For each time, the track point just after it.
    i = np.clip(np.searchsorted(t_track, t), 1, n - 1)
    # The track points on each side.
    t0, t1 = t_track[i - 1], t_track[i]
    # How far between them (0 to 1); outside the track the end value is held.
    f = np.clip((t - t0) / np.maximum(t1 - t0, 1e-12), 0.0, 1.0)[:, None]
    # Blend the two neighbouring quaternions.
    q = (1 - f) * q_track[i - 1] + f * q_track[i]
    # Make the result length 1 again.
    return q / np.maximum(np.linalg.norm(q, axis=1, keepdims=True), 1e-12)


# Add up the gyro's turning rates over time to get an orientation.
def integrate_gyro(t, w):
    """Orientation from angular rates.  t (n,) seconds, w (n,3) rad/s in the sensor's own axes.
    Returns (n,4) quaternions x,y,z,w: the orientation of the sensor at each time relative to where it started (identity at t[0])."""
    # The times in seconds.
    t = np.asarray(t, float)
    # The turning rates (rad/s) around the sensor's three axes.
    w = np.asarray(w, float)
    # Number of samples.
    n = len(t)
    # Room for the orientations.
    q = np.zeros((n, 4))
    # The first orientation is "no turn".
    q[:, 3] = 1.0
    # The running orientation as a quaternion (s is the w part).
    x, y, z, s = 0.0, 0.0, 0.0, 1.0
    # Step from sample to sample.
    for k in range(1, n):
        # Time since the previous sample.
        dt = t[k] - t[k - 1]
        # Same time or out of order: no change.
        if dt <= 0:
            # Keep the previous orientation.
            q[k] = (x, y, z, s)
            # Next sample.
            continue
        # The turning rate over this step: the average of its two ends.
        wx, wy, wz = (w[k - 1] + w[k]) * 0.5
        # The angle turned during the step.
        ang = math.sqrt(wx * wx + wy * wy + wz * wz) * dt
        # Practically no turn...
        if ang < 1e-12:
            # ...keep the previous orientation.
            q[k] = (x, y, z, s)
            # Next sample.
            continue
        # Half the angle (quaternions use half angles).
        h = ang * 0.5
        # Cosine of the half angle, and sine of it scaled so it can multiply the rate directly.
        c, sn = math.cos(h), math.sin(h) / (ang / dt)       # sin(h) * (axis) = sin(h) * w / |w|
        # The small rotation of this step as a quaternion.
        dx, dy, dz, dw = wx * sn, wy * sn, wz * sn, c
        # Multiply the running orientation by the small rotation (turning about the sensor's own axes).
        # q = q * dq  (rotation about the sensor's own axes)
        nx = s * dx + x * dw + y * dz - z * dy
        ny = s * dy - x * dz + y * dw + z * dx
        nz = s * dz + x * dy - y * dx + z * dw
        ns = s * dw - x * dx - y * dy - z * dz
        # Length of the result.
        norm = math.sqrt(nx * nx + ny * ny + nz * nz + ns * ns)
        # Keep the quaternion at length 1 so rounding errors do not build up.
        x, y, z, s = nx / norm, ny / norm, nz / norm, ns / norm
        # Record the orientation at this sample.
        q[k] = (x, y, z, s)
    # All the orientations.
    return q


# List the 24 ways to bolt one sensor to another, square to each other.
def axes_24():
    """The 24 proper rotations that map each axis onto an axis (every way two sensors can be bolted to the same rig)."""
    # The matrices found.
    mats = []
    # Every order of the three axes...
    for perm in itertools.permutations(range(3)):
        # ...with every choice of + or - for each axis...
        for signs in itertools.product((1, -1), repeat=3):
            # ...makes a matrix with one +1 or -1 in each row and column.
            M = np.zeros((3, 3))
            # Fill it in.
            for i, (p, sg) in enumerate(zip(perm, signs)):
                M[i, p] = sg
            # Keep only true rotations (not mirror images): 24 of the 48.
            if np.linalg.det(M) > 0:
                # Keep this one.
                mats.append(M)
    # The 24 matrices.
    return mats


# Describe an axis map in words, like "x->-y  y->x  z->z".
def axes_name(M):
    """'x -> -y, y -> x, z -> z'-style name of an axis map: where each IMU axis points in the LiDAR's axes."""
    # The matrix as numbers.
    M = np.asarray(M)
    # Axis names.
    names = "xyz"
    # One piece of text per axis.
    parts = []
    # Each IMU axis is a column of the matrix.
    for j in range(3):                                   # IMU axis j is column j of M (p_lidar = M p_imu)
        # Which LiDAR axis it points along.
        i = int(np.argmax(np.abs(M[:, j])))
        # Write it, with a minus sign if it points the opposite way.
        parts.append(f"{names[j]}->{'-' if M[i, j] < 0 else ''}{names[i]}")
    # The three pieces together.
    return "  ".join(parts)


# Turn a rotation vector (axis times angle) into a rotation matrix (Rodrigues' formula).
def rodrigues(rv):
    """Rotation vector (...,3) -> matrices (...,3,3)."""
    # The vectors as numbers.
    rv = np.asarray(rv, float)
    # The angle: the vector's length.
    th = np.linalg.norm(rv, axis=-1, keepdims=True)
    # The axis: the vector as length 1.
    k = rv / np.maximum(th, 1e-12)
    # A matrix that does "cross product with the axis".
    K = np.zeros(rv.shape[:-1] + (3, 3))
    # Fill in the three rows of that matrix.
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    # Sine of the angle.
    s = np.sin(th)[..., None]
    # Cosine of the angle.
    c = np.cos(th)[..., None]
    # The rotation matrix from Rodrigues' formula.
    return np.eye(3) + s * K + (1 - c) * (K @ K)


# How many degrees a rotation matrix turns by.
def rot_angle_deg(R):
    """Angle of a rotation matrix, degrees."""
    # The cosine of the angle comes from the matrix's trace.
    c = (np.trace(R, axis1=-2, axis2=-1) - 1) / 2
    # Convert to degrees (clipped so rounding cannot break arccos).
    return np.degrees(np.arccos(np.clip(c, -1, 1)))
