"""
rd_sim.py - a made-up raw recording with the answer known.

A rig (camera + L2 + IMU) is turned, swung on the end of an arm, or walked through a room made of flat walls.  The simulator writes
exactly the files the Pi recorder writes (meta.json, frames.csv, frames/, udp.bin), so the PC program reads it like a real one, and
it also writes truth.json (what the motion really was) and can draw the true depth image for any picture, so tests can check the
dots against the real distances.

What is simulated, on purpose imperfectly:
  - the L2's clock runs on its own, with a little drift, and its packets reach the Pi after a delay that is never the same twice
  - the camera picture is stamped when it ARRIVES, some tens of milliseconds after it was taken
  - the IMU is mounted turned relative to the LiDAR (axes differ), with gyro noise and a gyro bias
  - LiDAR distances have a little noise
What is NOT simulated: the L2's real scan pattern (it shoots spokes that turn by the golden angle, in the cone around the camera's
view direction), moving objects, glass, the real L2's time stamp convention, lens distortion.
"""
import argparse  # command-line options
import json  # writes meta.json and truth.json
import os  # file paths and folders
from dataclasses import dataclass  # a small settings class (SimConfig)

# OpenCV: writes the simulated camera pictures
import cv2
# numpy: arrays and random numbers
import numpy as np

# The recording's file layout and the packet log writer.
import rd_format as fmt
# Builds the LiDAR and IMU packets.
import rd_lidar as ll
# Rotation helpers.
import rd_rot as rot

# The simulated Pi clock starts at this time (seconds since 1970).
T0_PI = 1_780_000_000.0


# The next class is a plain record of settings.
@dataclass
# Every setting of one simulated recording.
class SimConfig:
    seconds: float = 4.0  # length of the recording in seconds
    fps: float = 30.0  # camera pictures per second
    size: tuple = (320, 240)  # picture width and height in pixels
    f: float = 200.0                      # focal length in pixels (a 77 degree wide picture at 320 px)
    kind: str = "rotate"                  # rotate | swing | walk
    yaw_amp_deg: float = 30.0  # how far the rig turns left and right (degrees)
    yaw_hz: float = 0.4  # how many left-right swings per second
    pitch_amp_deg: float = 6.0  # how far it tips up and down (degrees)
    pitch_hz: float = 0.27  # how many up-down swings per second
    pivot_back_m: float = 0.0             # how far behind the camera the rig turns about (an arm swing: about 0.6)
    velocity: tuple = (0.0, 0.0, 0.0)     # m/s in camera axes (x right, y down, z forward)
    room_depth: float = 4.0               # the front wall is this far in front of the start
    cam_latency_s: float = 0.060          # the picture is stamped this long after it was taken
    cam_jitter_s: float = 0.002  # random variation of the camera delay
    net_floor_s: float = 0.0015  # the smallest delay of a LiDAR packet on its way to the Pi
    net_jitter_s: float = 0.0015  # random extra delay on top of that
    sensor_ppm: float = 30.0              # the L2 clock runs this much fast
    sensor_t0: float = 52.0  # where the LiDAR's own clock starts
    stamp_mode: str = "sensor"            # sensor | zero (an L2 whose packets carry no time)
    stamp_rate: float = 1.0               # the L2's stamps tick at this multiple of real time (Ian's real L2 ran at about 0.5)
    pi_step_s: float = 0.0                # the Pi's clock is set (by the network) this many seconds forward during the recording ...
    pi_step_at_s: float = 0.4             # ... this long after the recording started (a Pi has no battery clock)
    lose_every: int = 0                   # lose every Nth LiDAR packet (the real recording lost about 5 %: one in twenty)
    imu_axes: tuple = ((0, 0, 1), (1, 0, 0), (0, 1, 0))     # S: p_lidar = S p_imu  (the IMU is mounted turned)
    imu_hz: float = 250.0  # IMU samples per second
    gyro_noise_dps: float = 0.3  # random noise on the turning rates (degrees per second)
    gyro_bias_dps: tuple = (0.4, -0.3, 0.2)  # a constant offset on the turning rates
    quat_noise_deg: float = 0.05  # random noise on the orientation (degrees)
    range_noise_m: float = 0.005  # random noise on each distance (metres)
    pkt_hz: float = 64000.0 / 300.0  # LiDAR packets per second
    n_per_packet: int = 300  # points per packet
    R_cl: tuple = None                    # camera-from-LiDAR rotation (None: the default Gimble axes); t_cl: its translation in metres
    t_cl: tuple = None
    cone_rad: float = 0.9                 # the spokes reach this far from the LiDAR's z axis
    make_images: bool = True  # write the camera pictures (False for a LiDAR-only test)
    seed: int = 1  # seed for the random numbers: the same seed gives the same recording


# ---------------------------------------------------------------------------------------------------------------------------
# The room
# ---------------------------------------------------------------------------------------------------------------------------

# The room: a few flat walls and a board standing in front of the far wall.
class Scene:
    """Flat, axis-aligned rectangles.  Each: (axis, value, (a1, a2), (lo1, hi1, lo2, hi2), colour)."""

    # Build the room's six walls and, optionally, the board.
    def __init__(self, depth=4.0, slab=(-0.5, 0.6, -0.5, 0.4, 2.0)):
        # The list of flat rectangles.
        self.planes = []
        # The room's edges: left, right, up, down, behind and in front.
        xl, xr, yu, yd, zb, zf = -2.5, 2.5, -1.2, 1.4, -3.0, depth
        # The left wall...
        self.planes.append((0, xl, (1, 2), (yu, yd, zb, zf), (200, 120, 90)))
        # ...the right wall...
        self.planes.append((0, xr, (1, 2), (yu, yd, zb, zf), (90, 150, 210)))
        # ...the front wall...
        self.planes.append((2, zf, (0, 1), (xl, xr, yu, yd), (120, 200, 120)))
        # ...the wall behind...
        self.planes.append((2, zb, (0, 1), (xl, xr, yu, yd), (200, 200, 100)))
        # ...the ceiling...
        self.planes.append((1, yu, (0, 2), (xl, xr, zb, zf), (180, 180, 180)))
        # ...and the floor, each with its own colour.
        self.planes.append((1, yd, (0, 2), (xl, xr, zb, zf), (140, 110, 90)))
        # A board standing in front of the wall gives something to hide dots behind.
        if slab is not None:                              # a board standing in front of the wall: something to hide dots behind
            # The board's edges and its distance.
            x0, x1, y0, y1, z = slab
            # Add it as one more rectangle.
            self.planes.append((2, z, (0, 1), (x0, x1, y0, y1), (230, 90, 90)))

    # Shoot rays and find where each one first hits a wall.
    def cast(self, o, d):
        """Rays o + t d (o, d: (N,3)).  Returns t (N,) (inf: nothing hit) and the number of the plane hit (-1: none)."""
        # How many rays.
        n = len(o)
        # The nearest hit found so far for each ray (none yet).
        best = np.full(n, np.inf)
        # Which wall that is (none yet).
        pid = np.full(n, -1)
        # Try each wall in turn.
        for i, (axis, val, (a1, a2), (lo1, hi1, lo2, hi2), _c) in enumerate(self.planes):
            # How fast each ray moves toward or away from this wall.
            da = d[:, axis]
            # A ray parallel to the wall would divide by zero; that is expected and ignored.
            with np.errstate(divide="ignore", invalid="ignore"):
                # How far along each ray the wall is.
                t = (val - o[:, axis]) / da
                # Valid only if it is in front of the ray and nearer than anything found before.
                ok = (t > 1e-3) & (t < best)
                # Where the ray crosses the wall's plane, first coordinate...
                p1 = o[:, a1] + t * d[:, a1]
                # ...and second coordinate.
                p2 = o[:, a2] + t * d[:, a2]
                # The hit must lie inside the wall's edges.
                ok &= (p1 >= lo1) & (p1 <= hi1) & (p2 >= lo2) & (p2 <= hi2)
            # Remember the new nearest distance.
            best = np.where(ok, t, best)
            # And which wall it was.
            pid = np.where(ok, i, pid)
        # Distances and wall numbers.
        return best, pid

    # Give each ray a colour: its wall's colour with a checker pattern.
    def shade(self, o, d, t, pid):
        """A colour for each ray: the wall's colour times a checker pattern."""
        # How many rays.
        n = len(t)
        # The colours, black to start.
        img = np.zeros((n, 3), np.float32)
        # Go through the walls.
        for i, (axis, _v, (a1, a2), _b, col) in enumerate(self.planes):
            # The rays that hit this wall.
            m = pid == i
            # None did.
            if not m.any():
                # Skip this wall.
                continue
            # The points where those rays hit.
            p = o[m] + t[m, None] * d[m]
            # A checker pattern with 25 cm squares: 0 or 1.
            chk = ((np.floor(p[:, a1] / 0.25) + np.floor(p[:, a2] / 0.25)) % 2).astype(np.float32)
            # Dark squares at 55 % brightness, light squares at full.
            k = 0.55 + 0.45 * chk
            # The wall's colour times the pattern (blue-green-red order for OpenCV).
            img[m] = np.array(col[::-1], np.float32)[None, :] * k[:, None]          # BGR for OpenCV
        # The colours.
        return img


# ---------------------------------------------------------------------------------------------------------------------------
# The motion
# ---------------------------------------------------------------------------------------------------------------------------

# Rotation matrices for turning about the y axis (left-right)...
def _ry(a):
    # Cosine and sine of the angle.
    c, s = np.cos(a), np.sin(a)
    # Room for the matrices.
    R = np.zeros(np.shape(a) + (3, 3))
    # Fill in the entries.
    R[..., 0, 0], R[..., 0, 2], R[..., 1, 1], R[..., 2, 0], R[..., 2, 2] = c, s, 1.0, -s, c
    # The matrices.
    return R


# ...and about the x axis (up-down).
def _rx(a):
    # Cosine and sine of the angle.
    c, s = np.cos(a), np.sin(a)
    # Room for the matrices.
    R = np.zeros(np.shape(a) + (3, 3))
    # Fill in the entries.
    R[..., 0, 0], R[..., 1, 1], R[..., 1, 2], R[..., 2, 1], R[..., 2, 2] = 1.0, c, -s, s, c
    # The matrices.
    return R


# How the camera is turned and moved over time.
class Motion:
    """The camera's orientation and position in the room as functions of true time (seconds from the start)."""

    # Set up the motion from the settings.
    def __init__(self, cfg):
        # Keep the settings.
        self.c = cfg
        # The walking velocity.
        self.walk = np.array(cfg.velocity, float)
        # The point the rig turns about, behind the camera.
        self.pivot_cam = np.array([0.0, 0.0, -cfg.pivot_back_m])      # the point the rig turns about, in camera axes
        # Does this kind of motion turn at all (walking does not).
        self.turning = cfg.kind in ("rotate", "swing")
        # The turning point's place in the room, fixed, so the camera starts at the origin.
        self.Wc = self.R_wc(np.array([0.0]))[0] @ self.pivot_cam      # the pivot, fixed in the room, so the camera starts at the origin

    # The camera's orientation at times t.
    def R_wc(self, t):
        # The times as an array.
        t = np.atleast_1d(np.asarray(t, float))
        # Walking: no turning...
        if not self.turning:
            # ...so the identity matrix every time.
            return np.tile(np.eye(3), (len(t), 1, 1))
        # The settings.
        c = self.c
        # Left-right angle: a sine wave.
        yaw = np.radians(c.yaw_amp_deg) * np.sin(2 * np.pi * c.yaw_hz * t)
        # Up-down angle: a slower sine wave.
        pitch = np.radians(c.pitch_amp_deg) * np.sin(2 * np.pi * c.pitch_hz * t + 0.8)
        # Turn left-right, then up-down.
        return _ry(yaw) @ _rx(pitch)

    # The camera's position at times t.
    def X_c(self, t):
        # The times as an array.
        t = np.atleast_1d(np.asarray(t, float))
        # The orientation at those times.
        R = self.R_wc(t)
        # The camera swings round the fixed turning point.
        X = self.Wc[None, :] - np.einsum("nij,j->ni", R, self.pivot_cam)
        # When walking...
        if self.walk.any():
            # ...it also moves along at the walking speed.
            X = X + t[:, None] * self.walk[None, :]
        # The positions.
        return X

    # How fast the camera turns at times t, in its own axes (rad/s).
    def omega_c(self, t, h=1e-4):
        """Angular velocity in camera axes (rad/s)."""
        # The times as an array.
        t = np.atleast_1d(np.asarray(t, float))
        # The orientation a moment before and a moment after.
        R0, R1 = self.R_wc(t - h), self.R_wc(t + h)
        # The small turn between the two, in camera axes.
        dR = np.einsum("nji,njk->nik", R0, R1)           # R0^T R1: the turn over 2h, in camera axes
        # Read the turning rate out of that small turn.
        return np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / (4 * h)


# ---------------------------------------------------------------------------------------------------------------------------
# The recording
# ---------------------------------------------------------------------------------------------------------------------------

# Packets on one cable arrive in the order they were sent.
def _in_order(t):
    """Packets on one cable arrive in the order they were sent: a late one holds up the ones behind it."""
    # A late packet holds up the ones behind it.
    return np.maximum.accumulate(t)


# The camera's rotation relative to the LiDAR (the default rig).
R_CL = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])        # the default Gimble axes: camera from LiDAR
# The camera's shift relative to the LiDAR (metres).
T_CL = np.array([-0.0955, 0.0, 0.0])


# Everything the simulator knows: the room, the motion, the camera and the clocks.
class World:
    """Everything the simulator knows: the room, the motion, the camera, and the clocks."""

    # Build the world from the settings.
    def __init__(self, cfg):
        # Keep the settings.
        self.cfg = cfg
        # The room, with the board in a different place when walking.
        self.scene = Scene(cfg.room_depth, slab=(-0.5, 0.6, -0.5, 0.4, 2.0) if cfg.kind != "walk" else (0.8, 1.8, -0.5, 0.4, 3.0))
        # The motion.
        self.motion = Motion(cfg)
        # Picture width and height.
        w, h = cfg.size
        # The camera matrix.
        self.K = np.array([[cfg.f, 0, w / 2.0], [0, cfg.f, h / 2.0], [0, 0, 1.0]])
        # How the IMU is mounted relative to the LiDAR.
        self.S = np.array(cfg.imu_axes, float)
        # The IMU's own reference frame is turned relative to the room, so the tools must not depend on it.
        self.Q_ref = _ry(0.7) @ _rx(0.2)                    # the IMU's own world is turned relative to the room: the tool must not care
        # The random number generator, from the seed.
        self.rng = np.random.default_rng(cfg.seed)

    # The LiDAR clock's reading at true time t (offset, speed and drift).
    def sensor_time(self, t):
        # The conversion.
        return self.cfg.sensor_t0 + self.cfg.stamp_rate * (1.0 + self.cfg.sensor_ppm * 1e-6) * t

    # What the Pi's clock reads: true time, plus the clock-setting jump once it has happened.
    def pi_clock(self, t_pi):
        """What the Pi's clock reads at true Pi time t_pi (an array): the same, plus the step once it has been set."""
        # The times as numbers.
        t_pi = np.asarray(t_pi, float)
        # The size of the jump (zero for none).
        step = self.cfg.pi_step_s
        # Add the jump to every time after it happened.
        return t_pi + (step * (t_pi >= T0_PI + self.cfg.pi_step_at_s) if step else 0.0)

    # Draw the camera picture taken at time t_cap, with its true depth.
    def render(self, t_cap):
        """The camera picture taken at true time t_cap and its true z-depth (metres, along the optical axis)."""
        # Picture width and height.
        w, h = self.cfg.size
        # The column and row of every pixel.
        u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
        # The direction of the ray through each pixel, in camera axes.
        dc = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
        # The camera's orientation at that time.
        R = self.motion.R_wc(t_cap)[0]
        # The camera's position at that time.
        X = self.motion.X_c(t_cap)[0]
        # The rays in room axes.
        d = dc @ R.T
        # All rays start at the camera.
        o = np.tile(X, (len(d), 1))
        # Where each ray hits a wall.
        t, pid = self.scene.cast(o, d)
        # The colour at each hit.
        img = self.scene.shade(o, d, t, pid)
        # The true depth: the ray length (the rays have z = 1, so it is the depth along the optical axis); 0 where nothing was hit.
        depth = np.where(np.isfinite(t), t, 0.0).reshape(h, w)           # dc has z = 1, so t is the z-depth
        # The picture, and the depth picture.
        return np.clip(img, 0, 255).astype(np.uint8).reshape(h, w, 3), depth.astype(np.float32)

    # The true depth picture at time t_cap (for tests).
    def truth_depth(self, t_cap):
        # Only the depth part.
        return self.render(t_cap)[1]


# Write a complete simulated recording to a folder.
def make_recording(out_dir, cfg=None):
    """Writes a raw recording into out_dir (made if needed) and returns (World, truth dict)."""
    # Use the default settings if none were given.
    cfg = cfg or SimConfig()
    # Make the folder and its pictures folder.
    os.makedirs(os.path.join(out_dir, fmt.FRAMES_DIR), exist_ok=True)
    # Build the world.
    W = World(cfg)
    # The camera-from-LiDAR rotation: the default, or the one in the settings.
    R_cl = R_CL if cfg.R_cl is None else np.array(cfg.R_cl, float)
    # The shift: the default, or the one in the settings.
    T_cl = T_CL if cfg.t_cl is None else np.array(cfg.t_cl, float)
    # The random number generator.
    rng = W.rng
    # The motion.
    mo = W.motion

    # Part 1: the LiDAR packets.
    # ---- LiDAR packets
    # How many packets to make.
    n_pkt = int(cfg.seconds * cfg.pkt_hz)
    # Time between packets.
    dt_pkt = 1.0 / cfg.pkt_hz
    # Points per packet.
    n = cfg.n_per_packet
    # Packet numbers.
    k = np.arange(n_pkt)
    # The time of each packet.
    t_k = k * dt_pkt
    # Each packet's turn angle: the golden angle each time, so the spokes spread evenly.
    theta0 = (k * 2.399963229728653) % (2 * np.pi)                 # the golden angle: spokes spread evenly over time
    # The lowest up-down angle of the spoke.
    alpha_min = np.pi / 2 - cfg.cone_rad
    # The up-down angle step between neighbouring points of a packet.
    alpha_step = cfg.cone_rad / n
    # Point numbers within a packet.
    j = np.arange(n)
    # Time between points within a packet.
    time_inc = dt_pkt / n
    # The up-down angle of each point.
    alpha = alpha_min + j * alpha_step
    # The distances, filled in below.
    ranges = np.zeros((n_pkt, n))
    # Work 64 packets at a time to keep memory small.
    for a in range(0, n_pkt, 64):                                   # in batches: 64 packets x 300 rays
        # The end of this batch.
        b = min(a + 64, n_pkt)
        # The time of every point in the batch.
        tt = (t_k[a:b, None] + j[None, :] * time_inc).reshape(-1)
        # The turn angle of every point.
        th = np.repeat(theta0[a:b], n)
        # The up-down angle of every point.
        al = np.tile(alpha, b - a)
        # Each point's direction in LiDAR axes.
        dl = np.stack([-np.sin(th) * np.cos(al), np.cos(th) * np.cos(al), np.sin(al)], 1)         # direction in LiDAR axes
        # The camera's orientation at each point's time.
        Rwc = mo.R_wc(tt)
        # Each direction in room axes.
        dw = np.einsum("nij,nj->ni", Rwc, dl @ R_cl.T)
        # Where each ray starts: the LiDAR's position in the room.
        o = mo.X_c(tt) + np.einsum("nij,j->ni", Rwc, T_cl)
        # Shoot the rays and find the walls.
        tc, _pid = W.scene.cast(o, dw)
        # The distances, with a little random noise.
        r = np.where(np.isfinite(tc), tc, 0.0) + rng.normal(0, cfg.range_noise_m, len(tc))
        # Keep them (0 where nothing was hit).
        ranges[a:b] = np.where(tc > 0, r, 0).reshape(b - a, n)

    # All packets, each with its arrival time at the Pi.
    events = []                                                      # (t_arrival, bytes)
    # When each LiDAR packet arrives: sent time plus a delay, never out of order.
    arr = W.pi_clock(_in_order(T0_PI + t_k + dt_pkt + cfg.net_floor_s + rng.exponential(cfg.net_jitter_s, n_pkt)))
    # Make each packet.
    for i in range(n_pkt):
        # Skip every Nth packet when asked to lose some...
        if cfg.lose_every and i > 0 and i % cfg.lose_every == 0:
            # ...so the counter shows a gap.
            continue                                                 # never arrived: the counter in the next packet shows the gap
        # The packet's time stamp: zero if the simulated LiDAR gives none.
        stamp = 0.0 if cfg.stamp_mode == "zero" else W.sensor_time(t_k[i])
        # Build the packet.
        pk = ll.build_point_packet(i, stamp, theta0[i], 0.0, alpha_min, alpha_step, ranges[i], time_increment=time_inc * cfg.stamp_rate)
        # Remember it with its arrival time.
        events.append((arr[i], pk))

    # Part 2: the IMU packets.
    # ---- IMU
    # How many IMU samples.
    n_imu = int(cfg.seconds * cfg.imu_hz)
    # The time of each sample.
    t_i = np.arange(n_imu) / cfg.imu_hz
    # The camera's orientation at each sample.
    Rwc_i = mo.R_wc(t_i)
    # The IMU's orientation in the room (with its mounting).
    R_wi = Rwc_i @ R_cl @ W.S                                       # IMU axes -> room
    # As quaternions, in the IMU's own reference frame.
    q = rot.mat_to_quat(W.Q_ref @ R_wi)
    # Add a little noise.
    q = q + rng.normal(0, np.radians(cfg.quat_noise_deg) / 2, q.shape)
    # Make them length 1 again.
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    # The true turning rates, in camera axes.
    w_c = mo.omega_c(t_i)
    # Converted to LiDAR axes...
    w_l = w_c @ R_cl                                                # camera axes -> LiDAR axes (R_cl^T applied to a row vector)
    # ...and then to the IMU's axes.
    w_i = w_l @ W.S                                                 # LiDAR axes -> IMU axes (S^T applied to a row vector)
    # Add the gyro's constant offset and noise.
    w_i = w_i + np.radians(np.array(cfg.gyro_bias_dps))[None, :] + rng.normal(0, np.radians(cfg.gyro_noise_dps), w_i.shape)
    # When each IMU packet arrives.
    arr_i = W.pi_clock(_in_order(T0_PI + t_i + cfg.net_floor_s + rng.exponential(cfg.net_jitter_s, n_imu)))
    # Make each packet.
    for i in range(n_imu):
        # Its time stamp.
        stamp = 0.0 if cfg.stamp_mode == "zero" else W.sensor_time(t_i[i])
        # Build it (gravity as the acceleration) and remember it with its arrival time.
        events.append((arr_i[i], ll.build_imu_packet(i, stamp, tuple(q[i]), tuple(w_i[i]), (0.0, 0.0, 9.81))))
    # Put all the packets, LiDAR and IMU, in arrival order.
    events.sort(key=lambda e: e[0])
    # Open the packet log.
    wr = fmt.UdpLogWriter(os.path.join(out_dir, fmt.UDP_FILE))
    # Write every packet...
    for t, b in events:
        # ...with its arrival time.
        wr.write(t, b)
    # Finish the file.
    wr.close()

    # Part 3: the camera pictures.
    # ---- pictures
    # How many pictures (a few fewer than seconds times fps).
    n_fr = int(cfg.seconds * cfg.fps) - 3
    # The time each picture is taken.
    t_cap = (np.arange(n_fr) + 2) / cfg.fps
    # When each picture arrives at the Pi: taken, plus the camera delay, plus some jitter.
    t_rec = W.pi_clock(T0_PI + t_cap + cfg.cam_latency_s + rng.normal(0, cfg.cam_jitter_s, n_fr))
    # Write the list of pictures.
    with open(os.path.join(out_dir, fmt.FRAMES_CSV), "w", newline="") as f:
        # The header row.
        f.write("idx,time_unix,file\n")
        # One picture at a time.
        for i in range(n_fr):
            # Its file name.
            name = f"{fmt.FRAMES_DIR}/{i + 1:06d}.jpg"
            # If pictures are wanted...
            if cfg.make_images:
                # ...draw the picture seen at that moment...
                img, _d = W.render(t_cap[i])
                # ...and save it.
                cv2.imwrite(os.path.join(out_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            # Add its line to the list.
            f.write(f"{i + 1},{t_rec[i]:.4f},{name}\n")

    # Part 4: the settings file and the answer file.
    # ---- meta and truth
    # Picture width and height.
    w_px, h_px = cfg.size
    # The settings file: picture size, camera matrix, calibration, and a note that this is simulated.
    meta = dict(created="simulated", image_size=[w_px, h_px], camera_matrix=W.K.tolist(), distortion=[0.0, 0.0, 0.0, 0.0, 0.0],
                R_camera_from_lidar=R_cl.tolist(), t_camera_from_lidar_m=T_cl.tolist(),
                calibration_note="SIMULATED - not a real calibration", lidar_frame="Unitree L2, metres; p_cam = R @ p_lidar + t",
                camera_lag_s=0.0, depth_range_m=[0.15, 10.0],
                rd=dict(format=fmt.FORMAT, simulated=True, frames=int(n_fr), lidar_packets=int(n_pkt), imu_packets=int(n_imu)))
    # Write it.
    with open(os.path.join(out_dir, fmt.META_FILE), "w") as f:
        # Indented so it is easy to read.
        json.dump(meta, f, indent=2)
    # The answers: what the motion really was, for checking the tools against.
    truth = dict(t_cap=t_cap.tolist(), cam_latency_s=cfg.cam_latency_s, pivot_back_m=cfg.pivot_back_m, velocity=list(cfg.velocity),
                 imu_axes=np.array(cfg.imu_axes).tolist(), sensor_t0=cfg.sensor_t0, sensor_ppm=cfg.sensor_ppm,
                 net_floor_s=cfg.net_floor_s, dt_pkt=dt_pkt, kind=cfg.kind, config=json.loads(json.dumps(cfg.__dict__, default=list)))
    # Write it (the real recorder never writes this file).
    with open(os.path.join(out_dir, "truth.json"), "w") as f:
        # As JSON.
        json.dump(truth, f)
    # The world and the true values.
    return W, truth


# Make one simulated recording from the command line.
def main(argv=None):
    """python rd_sim.py OUT_FOLDER [--kind rotate|swing|walk]: a SIMULATED recording to try the scrubber on.  Not real data."""
    # Command-line options; the docstring is the --help text.
    ap = argparse.ArgumentParser(description=main.__doc__)
    # Where to write the recording.
    ap.add_argument("out", help="folder to write the simulated recording into")
    # Which motion: rotate, swing or walk.
    ap.add_argument("--kind", choices=("rotate", "swing", "walk"), default="swing")
    # How long it is.
    ap.add_argument("--seconds", type=float, default=6.0)
    # Read the command line.
    a = ap.parse_args(argv)
    # The settings for the chosen kind of motion.
    cfg = SimConfig(kind=a.kind, seconds=a.seconds, pivot_back_m=0.6 if a.kind == "swing" else 0.0,
                    velocity=(0.0, 0.0, 1.2) if a.kind == "walk" else (0.0, 0.0, 0.0))
    # Make the recording.
    _W, truth = make_recording(a.out, cfg)
    # Say what was made.
    print(f"Simulated {a.kind} recording written to {a.out}")
    # Show the true values to check the tools against.
    print("The simulation's true values, to check the scrubber's Find buttons against:")
    # The camera delay, about.
    print(f"  camera delay       {truth['cam_latency_s'] + truth['net_floor_s']:.3f} s (about)")
    # How the IMU is mounted.
    print(f"  IMU axes S         {truth['imu_axes']}  (the scrubber shows a 24-axes name)")
    # The turning point and the speed.
    print(f"  pivot behind camera {truth['pivot_back_m']} m     velocity {truth['velocity']} m/s (camera axes)")
    # Exit code 0 = success.
    return 0


# Only run when started as a program.
if __name__ == "__main__":
    # Needed only for the exit code.
    import sys
    # Pass main()'s result on as the exit code.
    sys.exit(main())
