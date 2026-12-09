"""
lens_sim.py - makes pretend pictures of the wall squares through a known lens, for testing the lens calibration without a camera.

render_view(lens, layout, R, t)  -> a grey picture of the four wall squares as that lens would show them from that camera position
random_poses(...)                -> camera positions spread the way a person waving the rig in front of the wall would spread them
true_corners(lens, layout, R, t) -> where the corners really land (what a perfect detector would report)

The wall is the plane z = 0 of the layout (metres, x along the top edge of square 0, y down); p_cam = R p_wall + t.
"""
import math

import numpy as np

try:
    import cv2
except ImportError:                                  # pragma: no cover
    cv2 = None

PX_PER_M = 2000                                       # texture resolution: 0.5 mm per texture pixel
WALL_BOX = (-0.45, 1.75, -0.95, 0.55)                 # x0 x1 y0 y1 of the painted wall area, metres


def _marker_image(i, side):
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(d, i, side)
    img = np.zeros((side, side), np.uint8)           # pragma: no cover (OpenCV < 4.7)
    return cv2.aruco.drawMarker(d, i, side, img, 1)


def wall_texture(layout):
    """White wall with each square printed on it, placed by its four layout corners (so a slightly tilted square is tilted)."""
    x0, x1, y0, y1 = WALL_BOX
    W, H = int((x1 - x0) * PX_PER_M), int((y1 - y0) * PX_PER_M)
    tex = np.full((H, W), 235, np.uint8)
    side = 400
    src = np.float32([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]])
    for i, c in layout.items():
        dst = np.float32([[(c[k, 0] - x0) * PX_PER_M, (c[k, 1] - y0) * PX_PER_M] for k in range(4)])
        # the marker's outer black border runs corner-to-corner, which is what the layout holds
        Hm = cv2.getPerspectiveTransform(src, dst)
        m = _marker_image(i, side)
        # leave a white margin of 1/7 of the side: the printed squares have a quiet zone
        warped = cv2.warpPerspective(m, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=235)
        mask = cv2.warpPerspective(np.full((side, side), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST)
        tex[mask > 0] = warped[mask > 0]
    return tex


def render_view(lens, tex, R, t, size, ss=2, noise=2.0, blur=0.6, seed=0):
    """The picture (uint8 grey) of the wall texture from a camera at p_cam = R p_wall + t, seen through lens."""
    w, h = size
    gx, gy = np.meshgrid((np.arange(w * ss) + 0.5) / ss - 0.5, (np.arange(h * ss) + 0.5) / ss - 0.5)
    uv = np.column_stack([gx.ravel(), gy.ravel()])
    rays, ok = lens.unproject(uv)
    Rw = R.T
    org = -Rw @ t
    dirw = rays @ Rw.T                                # ray directions in wall frame (row vectors: R^T applied)
    with np.errstate(divide="ignore", invalid="ignore"):
        s = -org[2] / dirw[:, 2]
    hit = ok & (s > 0) & np.isfinite(s)
    X = org[0] + s * dirw[:, 0]
    Y = org[1] + s * dirw[:, 1]
    x0, x1, y0, y1 = WALL_BOX
    mapx = np.where(hit, (X - x0) * PX_PER_M, -1).reshape(h * ss, w * ss).astype(np.float32)
    mapy = np.where(hit, (Y - y0) * PX_PER_M, -1).reshape(h * ss, w * ss).astype(np.float32)
    out = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=120)
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    rng = np.random.default_rng(seed)
    out += rng.normal(0, noise, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def true_corners(lens, layout, R, t):
    """{id: (4,2) pixels} of every square's corners (perfect, may lie outside the picture), plus a mask of which are in front."""
    out = {}
    for i, c in layout.items():
        pc = c @ R.T + t
        uv, ok = lens.project(pc)
        out[i] = (uv, ok)
    return out


def euler_R(yaw, pitch, roll):
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    return Rz @ Rx @ Ry


def random_poses(n, seed=0, center=(0.65, -0.2), spread=0.75, dist=(0.45, 1.3), ang=(40.0, 35.0, 15.0)):
    """n camera poses (R, t): camera stands 0.45-1.3 m from the wall, wherever a person might hold it, turned up to ~40 deg."""
    rng = np.random.default_rng(seed)
    poses = []
    for _ in range(n):
        d = rng.uniform(*dist)
        cam_w = np.array([center[0] + rng.uniform(-spread, spread), center[1] + rng.uniform(-spread * 0.6, spread * 0.6), -d])
        yaw = math.radians(rng.uniform(-ang[0], ang[0]))
        pitch = math.radians(rng.uniform(-ang[1], ang[1]))
        roll = math.radians(rng.uniform(-ang[2], ang[2]))
        # aim roughly at the middle of the wall, then add the random turn
        aim = np.array([center[0], center[1], 0.0]) - cam_w
        base_yaw = -math.atan2(aim[0], aim[2])
        base_pitch = math.atan2(aim[1], math.hypot(aim[0], aim[2]))
        R = euler_R(base_yaw + yaw * 0.9, base_pitch + pitch * 0.9, roll)
        # p_cam = R (p_wall - cam_w)
        t = -R @ cam_w
        poses.append((R, t))
    return poses
