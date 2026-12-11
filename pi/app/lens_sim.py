"""
lens_sim.py - makes pretend pictures of the wall squares through a known lens, for testing the lens calibration without a camera.

render_view(lens, layout, R, t)  -> a grey picture of the four wall squares as that lens would show them from that camera position
random_poses(...)                -> camera positions spread the way a person waving the rig in front of the wall would spread them
true_corners(lens, layout, R, t) -> where the corners really land (what a perfect detector would report)

The wall is the plane z = 0 of the layout (metres, x along the top edge of square 0, y down); p_cam = R p_wall + t.
"""
import math  # cos, sin and angles

import numpy as np  # numpy: arrays

try:
    import cv2  # OpenCV draws and warps the pictures
except ImportError:                                  # pragma: no cover
    # No OpenCV: the drawing functions below cannot be used.
    cv2 = None

PX_PER_M = 2000                                       # texture resolution: 0.5 mm per texture pixel
WALL_BOX = (-0.45, 1.75, -0.95, 0.55)                 # x0 x1 y0 y1 of the painted wall area, metres


def _marker_image(i, side):
    # The ArUco marker set: 4 x 4 bit markers, 50 of them.
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    # The newer OpenCV call, when there is one.
    if hasattr(cv2.aruco, "generateImageMarker"):
        # Marker number i as a square picture `side` pixels wide.
        return cv2.aruco.generateImageMarker(d, i, side)
    img = np.zeros((side, side), np.uint8)           # pragma: no cover (OpenCV < 4.7)
    # The older call does the same.
    return cv2.aruco.drawMarker(d, i, side, img, 1)


def wall_texture(layout):
    """White wall with each square printed on it, placed by its four layout corners (so a slightly tilted square is tilted)."""
    # The painted wall area, in metres.
    x0, x1, y0, y1 = WALL_BOX
    # The texture's size in pixels.
    W, H = int((x1 - x0) * PX_PER_M), int((y1 - y0) * PX_PER_M)
    # Start with a light, nearly white wall.
    tex = np.full((H, W), 235, np.uint8)
    # Each marker is drawn 400 pixels wide before it is placed.
    side = 400
    # The corners of that marker picture.
    src = np.float32([[0, 0], [side - 1, 0], [side - 1, side - 1], [0, side - 1]])
    # Each square: its number and its four corners on the wall.
    for i, c in layout.items():
        # Where its corners go in the texture, in pixels.
        dst = np.float32([[(c[k, 0] - x0) * PX_PER_M, (c[k, 1] - y0) * PX_PER_M] for k in range(4)])
        # the marker's outer black border runs corner-to-corner, which is what the layout holds
        Hm = cv2.getPerspectiveTransform(src, dst)
        # The marker picture.
        m = _marker_image(i, side)
        # leave a white margin of 1/7 of the side: the printed squares have a quiet zone
        warped = cv2.warpPerspective(m, Hm, (W, H), flags=cv2.INTER_AREA, borderValue=235)
        # A mask of where the warped marker lies.
        mask = cv2.warpPerspective(np.full((side, side), 255, np.uint8), Hm, (W, H), flags=cv2.INTER_NEAREST)
        # Paint the marker onto the wall there.
        tex[mask > 0] = warped[mask > 0]
    return tex


def render_view(lens, tex, R, t, size, ss=2, noise=2.0, blur=0.6, seed=0):
    """The picture (uint8 grey) of the wall texture from a camera at p_cam = R p_wall + t, seen through lens."""
    # The picture's width and height.
    w, h = size
    # The centre of every pixel, on a grid `ss` times finer than the picture.
    gx, gy = np.meshgrid((np.arange(w * ss) + 0.5) / ss - 0.5, (np.arange(h * ss) + 0.5) / ss - 0.5)
    # Those points as a list of (column, row) pairs.
    uv = np.column_stack([gx.ravel(), gy.ravel()])
    # The direction each one looks along through the lens, and whether the lens can see it.
    rays, ok = lens.unproject(uv)
    # The rotation from the camera back to the wall.
    Rw = R.T
    # Where the camera is, in wall coordinates.
    org = -Rw @ t
    dirw = rays @ Rw.T                                # ray directions in wall frame (row vectors: R^T applied)
    # A ray parallel to the wall divides by zero: allow it, it is dealt with below.
    with np.errstate(divide="ignore", invalid="ignore"):
        # How far along each ray the wall plane (z = 0) lies.
        s = -org[2] / dirw[:, 2]
    # The rays that really reach the wall in front of the camera.
    hit = ok & (s > 0) & np.isfinite(s)
    # Where each ray meets the wall: the x...
    X = org[0] + s * dirw[:, 0]
    # ...and the y, in metres.
    Y = org[1] + s * dirw[:, 1]
    # The painted area, to turn metres into texture pixels.
    x0, x1, y0, y1 = WALL_BOX
    # For every sample, the texture column to read (-1 where a ray misses the wall).
    mapx = np.where(hit, (X - x0) * PX_PER_M, -1).reshape(h * ss, w * ss).astype(np.float32)
    # ...and the texture row.
    mapy = np.where(hit, (Y - y0) * PX_PER_M, -1).reshape(h * ss, w * ss).astype(np.float32)
    # Read the wall texture at those places (grey 120 where the rays miss the wall).
    out = cv2.remap(tex, mapx, mapy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=120)
    # Shrink the finer samples to the picture's size, averaging them.
    out = cv2.resize(out, (w, h), interpolation=cv2.INTER_AREA).astype(np.float32)
    # A little blur, like a real lens.
    if blur > 0:
        out = cv2.GaussianBlur(out, (0, 0), blur)
    # Random numbers, the same for the same seed.
    rng = np.random.default_rng(seed)
    # Add camera noise.
    out += rng.normal(0, noise, out.shape)
    # Keep it between 0 and 255 as an 8-bit picture.
    return np.clip(out, 0, 255).astype(np.uint8)


def true_corners(lens, layout, R, t):
    """{id: (4,2) pixels} of every square's corners (perfect, may lie outside the picture), plus a mask of which are in front."""
    out = {}
    # Each square.
    for i, c in layout.items():
        # Its corners in camera coordinates.
        pc = c @ R.T + t
        # Where the lens puts them in the picture, and whether they are in front of the camera.
        uv, ok = lens.project(pc)
        out[i] = (uv, ok)
    return out


def euler_R(yaw, pitch, roll):
    # The cosine and sine of yaw, pitch and roll.
    cy, sy, cp, sp, cr, sr = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch), math.cos(roll), math.sin(roll)
    # The turn about the vertical axis (yaw).
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    # The turn about the sideways axis (pitch).
    Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    # The turn about the viewing axis (roll).
    Rz = np.array([[cr, -sr, 0], [sr, cr, 0], [0, 0, 1]])
    # All three together: yaw first, then pitch, then roll.
    return Rz @ Rx @ Ry


def random_poses(n, seed=0, center=(0.65, -0.2), spread=0.75, dist=(0.45, 1.3), ang=(40.0, 35.0, 15.0)):
    """n camera poses (R, t): camera stands 0.45-1.3 m from the wall, wherever a person might hold it, turned up to ~40 deg."""
    # Random numbers, the same for the same seed.
    rng = np.random.default_rng(seed)
    poses = []
    # One pose each time round.
    for _ in range(n):
        # How far from the wall the camera stands.
        d = rng.uniform(*dist)
        # The camera's place in wall coordinates: scattered about the centre, `d` in front of the wall.
        cam_w = np.array([center[0] + rng.uniform(-spread, spread), center[1] + rng.uniform(-spread * 0.6, spread * 0.6), -d])
        # Random turns in yaw, pitch and roll, within the limits.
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
        # Keep this pose.
        poses.append((R, t))
    return poses
