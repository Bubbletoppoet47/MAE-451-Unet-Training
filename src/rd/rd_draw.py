"""
rd_draw.py - drawing for the scrubber (numpy and OpenCV only, so it can be tested without a window).
"""
import cv2
import numpy as np


def put_text(img, text, org, scale=0.55, color=(255, 255, 255), edge=(0, 0, 0)):
    """Text with a dark edge.  The edge is the same text drawn one pixel to each side, not a thicker stroke: in OpenCV 5 a thicker stroke is
    also a wider string, so the two no longer line up."""
    x, y = org
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            if dx or dy:
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, edge, 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


def colors(values, vmin, vmax, hot_is_low=True):
    """(N,3) uint8 BGR from the turbo colour map.  hot_is_low: the smallest value is red (near = red, as in the depth pictures)."""
    t = np.clip((np.asarray(values, float) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    if hot_is_low:
        t = 1 - t
    return cv2.applyColorMap((255 * t).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


AUTO_NEAR_PCT = 2.0         # the colour range starts at the 2nd percentile of the distances on the picture ...
AUTO_FAR_PCT = 98.0         # ... and ends at the 98th, so one stray return does not squash everything else
AUTO_MIN_SPAN = 0.3         # m; a flat wall at one distance must not be stretched into a rainbow of noise
AUTO_MIN_DOTS = 10
AUTO_TAU_S = 0.3            # how quickly the range follows the pictures when playing: it moves by 63 % of the gap in this many seconds


def auto_range(values, near_pct=AUTO_NEAR_PCT, far_pct=AUTO_FAR_PCT, min_span=AUTO_MIN_SPAN, min_dots=AUTO_MIN_DOTS):
    """(near, far) in the same unit as `values`, from what is on the picture right now; None when there are too few dots to say.
    Nearly the nearest and nearly the furthest dot (see AUTO_*_PCT), at least `min_span` apart."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) < min_dots:
        return None
    lo, hi = (float(x) for x in np.percentile(v, [near_pct, far_pct]))
    if hi - lo < min_span:
        lo = max((lo + hi) / 2.0 - min_span / 2.0, 0.0)
        hi = lo + min_span
    return lo, hi


def blend_range(prev, new, t, tau=AUTO_TAU_S):
    """The range to draw with, given the previous picture's drawn range prev = (t_prev, lo, hi) (or None) and this picture's own `new` =
    (lo, hi) at time t.  It follows by time, not by picture count, so the colours move the same way whether the pictures are 0.07 s
    or 0.7 s apart.  The same picture again (t equal) or a jump of many seconds gives `new` as it is."""
    if prev is None:
        return new
    dt = abs(float(t) - float(prev[0]))
    if dt <= 0.0:
        return new
    a = 1.0 - float(np.exp(-dt / tau))
    return prev[1] + a * (new[0] - prev[1]), prev[2] + a * (new[1] - prev[2])


def draw_legend(img, lo, hi, caption, unit="m", width=220):
    """A colour bar with the two end values written under it, in the bottom left corner of img (in place).  Same colours as the dots."""
    H, W = img.shape[:2]
    w = int(min(width, max(W // 2, 60)))
    x0, y0, bh = 8, H - 34, 10
    cv2.rectangle(img, (x0 - 4, y0 - 20), (x0 + w + 4, H - 4), (24, 24, 24), -1)
    vals = np.linspace(lo, hi, w)
    bar = colors(vals, lo, hi).reshape(1, w, 3)
    img[y0:y0 + bh, x0:x0 + w] = np.repeat(bar, bh, axis=0)
    put_text(img, caption, (x0, y0 - 6), 0.45)
    left = f"{lo:.1f} {unit}"
    right = f"{hi:.1f} {unit}"
    put_text(img, left, (x0, y0 + bh + 13), 0.45)
    (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    put_text(img, right, (x0 + w - tw, y0 + bh + 13), 0.45)


def draw_dots(img, u, v, values, vmin, vmax, radius=1, scale=1.0, ring=False, hot_is_low=True):
    """Draws dots on a copy of img (resized by `scale` first).  Far ones first so near ones end up on top.
    ring=True draws white dots with a dark edge instead of colours (used to show today's dots on top of the new ones)."""
    if scale != 1.0:
        out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    else:
        out = img.copy()
    n = len(u)
    if n == 0:
        return out
    H, W = out.shape[:2]
    order = np.argsort(-np.asarray(values))
    ui = np.clip(np.round(np.asarray(u)[order] * scale).astype(int), 0, W - 1)
    vi = np.clip(np.round(np.asarray(v)[order] * scale).astype(int), 0, H - 1)
    if ring:
        _square(out, ui, vi, radius + 1, np.array([20, 20, 20], np.uint8))
        _square(out, ui, vi, radius, np.array([255, 255, 255], np.uint8))
    else:
        _square(out, ui, vi, radius, colors(np.asarray(values)[order], vmin, vmax, hot_is_low))
    return out


def _square(out, ui, vi, r, col):
    H, W = out.shape[:2]
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            if dx * dx + dy * dy <= r * r + r:
                out[np.clip(vi + dy, 0, H - 1), np.clip(ui + dx, 0, W - 1)] = col


def topdown_image(H, xr=(-4.0, 4.0), zr=(0.0, 8.0), cell=0.05, scale=2, label=""):
    """The counts from rd_backfill.topdown as a picture: far at the top, the camera at the bottom middle, a line every metre."""
    nz, nx = H.shape
    v = np.log1p(H)
    v = v / max(float(v.max()), 1e-9)
    img = cv2.applyColorMap((255 * v).astype(np.uint8), cv2.COLORMAP_INFERNO)
    img[H == 0] = (28, 24, 24)
    img = np.ascontiguousarray(img[::-1])                                  # row 0 was z = 0 (nearest): put it at the bottom
    img = cv2.resize(img, (nx * scale, nz * scale), interpolation=cv2.INTER_NEAREST)
    Hh, Ww = img.shape[:2]
    px_per_m = scale / cell
    for xm in np.arange(np.ceil(xr[0]), xr[1] + 1e-9, 1.0):
        x = int(round((xm - xr[0]) * px_per_m))
        cv2.line(img, (min(x, Ww - 1), 0), (min(x, Ww - 1), Hh - 1), (90, 90, 90) if xm else (150, 150, 150), 1)
    for zm in np.arange(np.ceil(zr[0]), zr[1] + 1e-9, 1.0):
        y = Hh - 1 - int(round((zm - zr[0]) * px_per_m))
        cv2.line(img, (0, max(y, 0)), (Ww - 1, max(y, 0)), (90, 90, 90), 1)
    cx = int(round((0 - xr[0]) * px_per_m))
    cv2.circle(img, (cx, Hh - 1), 5, (255, 255, 255), -1)
    if label:
        put_text(img, label, (6, 18), 0.5)
    return img


def depth_vis(frame, depth_mm, background=0.45, near=0.5, far=6.0):
    """The same picture the Pi's Record data writes into depth_vis/: the photo dimmed, every return a coloured 3x3 dot."""
    img = (frame.astype(np.float32) * background).astype(np.uint8)
    vi, ui = np.nonzero(depth_mm)
    if len(vi):
        z = depth_mm[vi, ui] / 1000.0
        t = np.clip((z - near) / (far - near), 0, 1)
        col = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        order = np.argsort(-z)
        h, w = depth_mm.shape
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                img[np.clip(vi[order] + dy, 0, h - 1), np.clip(ui[order] + dx, 0, w - 1)] = col[order]
    return img
