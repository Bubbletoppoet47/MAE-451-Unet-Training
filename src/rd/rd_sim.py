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
import argparse
import json
import os
from dataclasses import dataclass

import cv2
import numpy as np

import rd_format as fmt
import rd_lidar as ll
import rd_rot as rot

T0_PI = 1_780_000_000.0


@dataclass
class SimConfig:
    seconds: float = 4.0
    fps: float = 30.0
    size: tuple = (320, 240)
    f: float = 200.0                      # focal length in pixels (a 77 degree wide picture at 320 px)
    kind: str = "rotate"                  # rotate | swing | walk
    yaw_amp_deg: float = 30.0
    yaw_hz: float = 0.4
    pitch_amp_deg: float = 6.0
    pitch_hz: float = 0.27
    pivot_back_m: float = 0.0             # how far behind the camera the rig turns about (an arm swing: about 0.6)
    velocity: tuple = (0.0, 0.0, 0.0)     # m/s in camera axes (x right, y down, z forward)
    room_depth: float = 4.0               # the front wall is this far in front of the start
    cam_latency_s: float = 0.060          # the picture is stamped this long after it was taken
    cam_jitter_s: float = 0.002
    net_floor_s: float = 0.0015
    net_jitter_s: float = 0.0015
    sensor_ppm: float = 30.0              # the L2 clock runs this much fast
    sensor_t0: float = 52.0
    stamp_mode: str = "sensor"            # sensor | zero (an L2 whose packets carry no time)
    stamp_rate: float = 1.0               # the L2's stamps tick at this multiple of real time (Ian's real L2 ran at about 0.5)
    pi_step_s: float = 0.0                # the Pi's clock is set (by the network) this many seconds forward during the recording ...
    pi_step_at_s: float = 0.4             # ... this long after the recording started (a Pi has no battery clock)
    lose_every: int = 0                   # lose every Nth LiDAR packet (the real recording lost about 5 %: one in twenty)
    imu_axes: tuple = ((0, 0, 1), (1, 0, 0), (0, 1, 0))     # S: p_lidar = S p_imu  (the IMU is mounted turned)
    imu_hz: float = 250.0
    gyro_noise_dps: float = 0.3
    gyro_bias_dps: tuple = (0.4, -0.3, 0.2)
    quat_noise_deg: float = 0.05
    range_noise_m: float = 0.005
    pkt_hz: float = 64000.0 / 300.0
    n_per_packet: int = 300
    R_cl: tuple = None                    # camera-from-LiDAR rotation (None: the default Gimble axes); t_cl: its translation in metres
    t_cl: tuple = None
    cone_rad: float = 0.9                 # the spokes reach this far from the LiDAR's z axis
    make_images: bool = True
    seed: int = 1


# ---------------------------------------------------------------------------------------------------------------------------
# The room
# ---------------------------------------------------------------------------------------------------------------------------

class Scene:
    """Flat, axis-aligned rectangles.  Each: (axis, value, (a1, a2), (lo1, hi1, lo2, hi2), colour)."""

    def __init__(self, depth=4.0, slab=(-0.5, 0.6, -0.5, 0.4, 2.0)):
        self.planes = []
        xl, xr, yu, yd, zb, zf = -2.5, 2.5, -1.2, 1.4, -3.0, depth
        self.planes.append((0, xl, (1, 2), (yu, yd, zb, zf), (200, 120, 90)))
        self.planes.append((0, xr, (1, 2), (yu, yd, zb, zf), (90, 150, 210)))
        self.planes.append((2, zf, (0, 1), (xl, xr, yu, yd), (120, 200, 120)))
        self.planes.append((2, zb, (0, 1), (xl, xr, yu, yd), (200, 200, 100)))
        self.planes.append((1, yu, (0, 2), (xl, xr, zb, zf), (180, 180, 180)))
        self.planes.append((1, yd, (0, 2), (xl, xr, zb, zf), (140, 110, 90)))
        if slab is not None:                              # a board standing in front of the wall: something to hide dots behind
            x0, x1, y0, y1, z = slab
            self.planes.append((2, z, (0, 1), (x0, x1, y0, y1), (230, 90, 90)))

    def cast(self, o, d):
        """Rays o + t d (o, d: (N,3)).  Returns t (N,) (inf: nothing hit) and the number of the plane hit (-1: none)."""
        n = len(o)
        best = np.full(n, np.inf)
        pid = np.full(n, -1)
        for i, (axis, val, (a1, a2), (lo1, hi1, lo2, hi2), _c) in enumerate(self.planes):
            da = d[:, axis]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = (val - o[:, axis]) / da
                ok = (t > 1e-3) & (t < best)
                p1 = o[:, a1] + t * d[:, a1]
                p2 = o[:, a2] + t * d[:, a2]
                ok &= (p1 >= lo1) & (p1 <= hi1) & (p2 >= lo2) & (p2 <= hi2)
            best = np.where(ok, t, best)
            pid = np.where(ok, i, pid)
        return best, pid

    def shade(self, o, d, t, pid):
        """A colour for each ray: the wall's colour times a checker pattern."""
        n = len(t)
        img = np.zeros((n, 3), np.float32)
        for i, (axis, _v, (a1, a2), _b, col) in enumerate(self.planes):
            m = pid == i
            if not m.any():
                continue
            p = o[m] + t[m, None] * d[m]
            chk = ((np.floor(p[:, a1] / 0.25) + np.floor(p[:, a2] / 0.25)) % 2).astype(np.float32)
            k = 0.55 + 0.45 * chk
            img[m] = np.array(col[::-1], np.float32)[None, :] * k[:, None]          # BGR for OpenCV
        return img


# ---------------------------------------------------------------------------------------------------------------------------
# The motion
# ---------------------------------------------------------------------------------------------------------------------------

def _ry(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0], R[..., 0, 2], R[..., 1, 1], R[..., 2, 0], R[..., 2, 2] = c, s, 1.0, -s, c
    return R


def _rx(a):
    c, s = np.cos(a), np.sin(a)
    R = np.zeros(np.shape(a) + (3, 3))
    R[..., 0, 0], R[..., 1, 1], R[..., 1, 2], R[..., 2, 1], R[..., 2, 2] = 1.0, c, -s, s, c
    return R


class Motion:
    """The camera's orientation and position in the room as functions of true time (seconds from the start)."""

    def __init__(self, cfg):
        self.c = cfg
        self.walk = np.array(cfg.velocity, float)
        self.pivot_cam = np.array([0.0, 0.0, -cfg.pivot_back_m])      # the point the rig turns about, in camera axes
        self.turning = cfg.kind in ("rotate", "swing")
        self.Wc = self.R_wc(np.array([0.0]))[0] @ self.pivot_cam      # the pivot, fixed in the room, so the camera starts at the origin

    def R_wc(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        if not self.turning:
            return np.tile(np.eye(3), (len(t), 1, 1))
        c = self.c
        yaw = np.radians(c.yaw_amp_deg) * np.sin(2 * np.pi * c.yaw_hz * t)
        pitch = np.radians(c.pitch_amp_deg) * np.sin(2 * np.pi * c.pitch_hz * t + 0.8)
        return _ry(yaw) @ _rx(pitch)

    def X_c(self, t):
        t = np.atleast_1d(np.asarray(t, float))
        R = self.R_wc(t)
        X = self.Wc[None, :] - np.einsum("nij,j->ni", R, self.pivot_cam)
        if self.walk.any():
            X = X + t[:, None] * self.walk[None, :]
        return X

    def omega_c(self, t, h=1e-4):
        """Angular velocity in camera axes (rad/s)."""
        t = np.atleast_1d(np.asarray(t, float))
        R0, R1 = self.R_wc(t - h), self.R_wc(t + h)
        dR = np.einsum("nji,njk->nik", R0, R1)           # R0^T R1: the turn over 2h, in camera axes
        return np.stack([dR[:, 2, 1] - dR[:, 1, 2], dR[:, 0, 2] - dR[:, 2, 0], dR[:, 1, 0] - dR[:, 0, 1]], 1) / (4 * h)


# ---------------------------------------------------------------------------------------------------------------------------
# The recording
# ---------------------------------------------------------------------------------------------------------------------------

def _in_order(t):
    """Packets on one cable arrive in the order they were sent: a late one holds up the ones behind it."""
    return np.maximum.accumulate(t)


R_CL = np.array([[-1.0, 0, 0], [0, -1.0, 0], [0, 0, 1.0]])        # the default Gimble axes: camera from LiDAR
T_CL = np.array([-0.0955, 0.0, 0.0])


class World:
    """Everything the simulator knows: the room, the motion, the camera, and the clocks."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.scene = Scene(cfg.room_depth, slab=(-0.5, 0.6, -0.5, 0.4, 2.0) if cfg.kind != "walk" else (0.8, 1.8, -0.5, 0.4, 3.0))
        self.motion = Motion(cfg)
        w, h = cfg.size
        self.K = np.array([[cfg.f, 0, w / 2.0], [0, cfg.f, h / 2.0], [0, 0, 1.0]])
        self.S = np.array(cfg.imu_axes, float)
        self.Q_ref = _ry(0.7) @ _rx(0.2)                    # the IMU's own world is turned relative to the room: the tool must not care
        self.rng = np.random.default_rng(cfg.seed)

    def sensor_time(self, t):
        return self.cfg.sensor_t0 + self.cfg.stamp_rate * (1.0 + self.cfg.sensor_ppm * 1e-6) * t

    def pi_clock(self, t_pi):
        """What the Pi's clock reads at true Pi time t_pi (an array): the same, plus the step once it has been set."""
        t_pi = np.asarray(t_pi, float)
        step = self.cfg.pi_step_s
        return t_pi + (step * (t_pi >= T0_PI + self.cfg.pi_step_at_s) if step else 0.0)

    def render(self, t_cap):
        """The camera picture taken at true time t_cap and its true z-depth (metres, along the optical axis)."""
        w, h = self.cfg.size
        u, v = np.meshgrid(np.arange(w) + 0.0, np.arange(h) + 0.0)
        dc = np.stack([(u - self.K[0, 2]) / self.K[0, 0], (v - self.K[1, 2]) / self.K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
        R = self.motion.R_wc(t_cap)[0]
        X = self.motion.X_c(t_cap)[0]
        d = dc @ R.T
        o = np.tile(X, (len(d), 1))
        t, pid = self.scene.cast(o, d)
        img = self.scene.shade(o, d, t, pid)
        depth = np.where(np.isfinite(t), t, 0.0).reshape(h, w)           # dc has z = 1, so t is the z-depth
        return np.clip(img, 0, 255).astype(np.uint8).reshape(h, w, 3), depth.astype(np.float32)

    def truth_depth(self, t_cap):
        return self.render(t_cap)[1]


def make_recording(out_dir, cfg=None):
    """Writes a raw recording into out_dir (made if needed) and returns (World, truth dict)."""
    cfg = cfg or SimConfig()
    os.makedirs(os.path.join(out_dir, fmt.FRAMES_DIR), exist_ok=True)
    W = World(cfg)
    R_cl = R_CL if cfg.R_cl is None else np.array(cfg.R_cl, float)
    T_cl = T_CL if cfg.t_cl is None else np.array(cfg.t_cl, float)
    rng = W.rng
    mo = W.motion

    # ---- LiDAR packets
    n_pkt = int(cfg.seconds * cfg.pkt_hz)
    dt_pkt = 1.0 / cfg.pkt_hz
    n = cfg.n_per_packet
    k = np.arange(n_pkt)
    t_k = k * dt_pkt
    theta0 = (k * 2.399963229728653) % (2 * np.pi)                 # the golden angle: spokes spread evenly over time
    alpha_min = np.pi / 2 - cfg.cone_rad
    alpha_step = cfg.cone_rad / n
    j = np.arange(n)
    time_inc = dt_pkt / n
    alpha = alpha_min + j * alpha_step
    ranges = np.zeros((n_pkt, n))
    for a in range(0, n_pkt, 64):                                   # in batches: 64 packets x 300 rays
        b = min(a + 64, n_pkt)
        tt = (t_k[a:b, None] + j[None, :] * time_inc).reshape(-1)
        th = np.repeat(theta0[a:b], n)
        al = np.tile(alpha, b - a)
        dl = np.stack([-np.sin(th) * np.cos(al), np.cos(th) * np.cos(al), np.sin(al)], 1)         # direction in LiDAR axes
        Rwc = mo.R_wc(tt)
        dw = np.einsum("nij,nj->ni", Rwc, dl @ R_cl.T)
        o = mo.X_c(tt) + np.einsum("nij,j->ni", Rwc, T_cl)
        tc, _pid = W.scene.cast(o, dw)
        r = np.where(np.isfinite(tc), tc, 0.0) + rng.normal(0, cfg.range_noise_m, len(tc))
        ranges[a:b] = np.where(tc > 0, r, 0).reshape(b - a, n)

    events = []                                                      # (t_arrival, bytes)
    arr = W.pi_clock(_in_order(T0_PI + t_k + dt_pkt + cfg.net_floor_s + rng.exponential(cfg.net_jitter_s, n_pkt)))
    for i in range(n_pkt):
        if cfg.lose_every and i > 0 and i % cfg.lose_every == 0:
            continue                                                 # never arrived: the counter in the next packet shows the gap
        stamp = 0.0 if cfg.stamp_mode == "zero" else W.sensor_time(t_k[i])
        pk = ll.build_point_packet(i, stamp, theta0[i], 0.0, alpha_min, alpha_step, ranges[i], time_increment=time_inc * cfg.stamp_rate)
        events.append((arr[i], pk))

    # ---- IMU
    n_imu = int(cfg.seconds * cfg.imu_hz)
    t_i = np.arange(n_imu) / cfg.imu_hz
    Rwc_i = mo.R_wc(t_i)
    R_wi = Rwc_i @ R_cl @ W.S                                       # IMU axes -> room
    q = rot.mat_to_quat(W.Q_ref @ R_wi)
    q = q + rng.normal(0, np.radians(cfg.quat_noise_deg) / 2, q.shape)
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    w_c = mo.omega_c(t_i)
    w_l = w_c @ R_cl                                                # camera axes -> LiDAR axes (R_cl^T applied to a row vector)
    w_i = w_l @ W.S                                                 # LiDAR axes -> IMU axes (S^T applied to a row vector)
    w_i = w_i + np.radians(np.array(cfg.gyro_bias_dps))[None, :] + rng.normal(0, np.radians(cfg.gyro_noise_dps), w_i.shape)
    arr_i = W.pi_clock(_in_order(T0_PI + t_i + cfg.net_floor_s + rng.exponential(cfg.net_jitter_s, n_imu)))
    for i in range(n_imu):
        stamp = 0.0 if cfg.stamp_mode == "zero" else W.sensor_time(t_i[i])
        events.append((arr_i[i], ll.build_imu_packet(i, stamp, tuple(q[i]), tuple(w_i[i]), (0.0, 0.0, 9.81))))
    events.sort(key=lambda e: e[0])
    wr = fmt.UdpLogWriter(os.path.join(out_dir, fmt.UDP_FILE))
    for t, b in events:
        wr.write(t, b)
    wr.close()

    # ---- pictures
    n_fr = int(cfg.seconds * cfg.fps) - 3
    t_cap = (np.arange(n_fr) + 2) / cfg.fps
    t_rec = W.pi_clock(T0_PI + t_cap + cfg.cam_latency_s + rng.normal(0, cfg.cam_jitter_s, n_fr))
    with open(os.path.join(out_dir, fmt.FRAMES_CSV), "w", newline="") as f:
        f.write("idx,time_unix,file\n")
        for i in range(n_fr):
            name = f"{fmt.FRAMES_DIR}/{i + 1:06d}.jpg"
            if cfg.make_images:
                img, _d = W.render(t_cap[i])
                cv2.imwrite(os.path.join(out_dir, name), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            f.write(f"{i + 1},{t_rec[i]:.4f},{name}\n")

    # ---- meta and truth
    w_px, h_px = cfg.size
    meta = dict(created="simulated", image_size=[w_px, h_px], camera_matrix=W.K.tolist(), distortion=[0.0, 0.0, 0.0, 0.0, 0.0],
                R_camera_from_lidar=R_cl.tolist(), t_camera_from_lidar_m=T_cl.tolist(),
                calibration_note="SIMULATED - not a real calibration", lidar_frame="Unitree L2, metres; p_cam = R @ p_lidar + t",
                camera_lag_s=0.0, depth_range_m=[0.15, 10.0],
                rd=dict(format=fmt.FORMAT, simulated=True, frames=int(n_fr), lidar_packets=int(n_pkt), imu_packets=int(n_imu)))
    with open(os.path.join(out_dir, fmt.META_FILE), "w") as f:
        json.dump(meta, f, indent=2)
    truth = dict(t_cap=t_cap.tolist(), cam_latency_s=cfg.cam_latency_s, pivot_back_m=cfg.pivot_back_m, velocity=list(cfg.velocity),
                 imu_axes=np.array(cfg.imu_axes).tolist(), sensor_t0=cfg.sensor_t0, sensor_ppm=cfg.sensor_ppm,
                 net_floor_s=cfg.net_floor_s, dt_pkt=dt_pkt, kind=cfg.kind, config=json.loads(json.dumps(cfg.__dict__, default=list)))
    with open(os.path.join(out_dir, "truth.json"), "w") as f:
        json.dump(truth, f)
    return W, truth


def main(argv=None):
    """python rd_sim.py OUT_FOLDER [--kind rotate|swing|walk]: a SIMULATED recording to try the scrubber on.  Not real data."""
    ap = argparse.ArgumentParser(description=main.__doc__)
    ap.add_argument("out", help="folder to write the simulated recording into")
    ap.add_argument("--kind", choices=("rotate", "swing", "walk"), default="swing")
    ap.add_argument("--seconds", type=float, default=6.0)
    a = ap.parse_args(argv)
    cfg = SimConfig(kind=a.kind, seconds=a.seconds, pivot_back_m=0.6 if a.kind == "swing" else 0.0,
                    velocity=(0.0, 0.0, 1.2) if a.kind == "walk" else (0.0, 0.0, 0.0))
    _W, truth = make_recording(a.out, cfg)
    print(f"Simulated {a.kind} recording written to {a.out}")
    print("The simulation's true values, to check the scrubber's Find buttons against:")
    print(f"  camera delay       {truth['cam_latency_s'] + truth['net_floor_s']:.3f} s (about)")
    print(f"  IMU axes S         {truth['imu_axes']}  (the scrubber shows a 24-axes name)")
    print(f"  pivot behind camera {truth['pivot_back_m']} m     velocity {truth['velocity']} m/s (camera axes)")
    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
