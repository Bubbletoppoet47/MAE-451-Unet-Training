"""
rd_draw.py - drawing for the scrubber (numpy and OpenCV only, so it can be tested without a window).
"""
import cv2  # OpenCV: drawing text, lines and colour maps
import numpy as np  # numpy: arrays


# Write text with a dark outline so it reads on any picture.
def put_text(img, text, org, scale=0.55, color=(255, 255, 255), edge=(0, 0, 0)):
    """Text with a dark edge.  The edge is the same text drawn one pixel to each side, not a thicker stroke: in OpenCV 5 a thicker stroke is
    also a wider string, so the two no longer line up."""
    # Where the text starts.
    x, y = org
    # Draw the text dark one pixel to each side...
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            # ...but not in the middle...
            if dx or dy:
                # ...so it gets an outline.
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, edge, 1, cv2.LINE_AA)
    # Then the real text, on top, in its own colour.
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


# Turn numbers into colours (turbo colour map).
def colors(values, vmin, vmax, hot_is_low=True):
    """(N,3) uint8 BGR from the turbo colour map.  hot_is_low: the smallest value is red (near = red, as in the depth pictures)."""
    # Scale values to 0 (at vmin) ... 1 (at vmax).
    t = np.clip((np.asarray(values, float) - vmin) / max(vmax - vmin, 1e-9), 0, 1)
    # Near values red, far values blue ...
    if hot_is_low:
        # ... by flipping the scale.
        t = 1 - t
    # One BGR colour per value.
    return cv2.applyColorMap((255 * t).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)


# Settings for the automatic colour range.
AUTO_NEAR_PCT = 2.0         # the colour range starts at the 2nd percentile of the distances on the picture ...
AUTO_FAR_PCT = 98.0         # ... and ends at the 98th, so one stray return does not squash everything else
AUTO_MIN_SPAN = 0.3         # m; a flat wall at one distance must not be stretched into a rainbow of noise
AUTO_MIN_DOTS = 10
AUTO_TAU_S = 0.3            # how quickly the range follows the pictures when playing: it moves by 63 % of the gap in this many seconds


# Pick the near and far ends of the colour scale from the dots on the picture.
def auto_range(values, near_pct=AUTO_NEAR_PCT, far_pct=AUTO_FAR_PCT, min_span=AUTO_MIN_SPAN, min_dots=AUTO_MIN_DOTS):
    """(near, far) in the same unit as `values`, from what is on the picture right now; None when there are too few dots to say.
    Nearly the nearest and nearly the furthest dot (see AUTO_*_PCT), at least `min_span` apart."""
    # The distances as numbers.
    v = np.asarray(values, float)
    # Drop any that are not real numbers.
    v = v[np.isfinite(v)]
    # Too few dots to decide.
    if len(v) < min_dots:
        # Say so.
        return None
    # Near end = the 2nd percentile, far end = the 98th, so one stray dot does not squash the scale.
    lo, hi = (float(x) for x in np.percentile(v, [near_pct, far_pct]))
    # If the dots are almost all at one distance...
    if hi - lo < min_span:
        # ...widen the range around the middle...
        lo = max((lo + hi) / 2.0 - min_span / 2.0, 0.0)
        # ...to the minimum span, so the colours do not become noise.
        hi = lo + min_span
    # The range to use.
    return lo, hi


# Move the colour range smoothly from one picture to the next while playing.
def blend_range(prev, new, t, tau=AUTO_TAU_S):
    """The range to draw with, given the previous picture's drawn range prev = (t_prev, lo, hi) (or None) and this picture's own `new` =
    (lo, hi) at time t.  It follows by time, not by picture count, so the colours move the same way whether the pictures are 0.07 s
    or 0.7 s apart.  The same picture again (t equal) or a jump of many seconds gives `new` as it is."""
    # First picture: use its own range.
    if prev is None:
        # Nothing to blend with.
        return new
    # Time since the previous picture.
    dt = abs(float(t) - float(prev[0]))
    # The same picture again...
    if dt <= 0.0:
        # ...gets its own range.
        return new
    # How far to move toward the new range: more when more time has passed.
    a = 1.0 - float(np.exp(-dt / tau))
    # The blended near and far ends.
    return prev[1] + a * (new[0] - prev[1]), prev[2] + a * (new[1] - prev[2])


# Draw a colour bar with its two end values at the bottom left of the picture.
def draw_legend(img, lo, hi, caption, unit="m", width=220):
    """A colour bar with the two end values written under it, in the bottom left corner of img (in place).  Same colours as the dots."""
    # Picture height and width.
    H, W = img.shape[:2]
    # Bar width, at most half the picture.
    w = int(min(width, max(W // 2, 60)))
    # Bar's left edge, top edge and height.
    x0, y0, bh = 8, H - 34, 10
    # A dark box behind the bar so the text reads.
    cv2.rectangle(img, (x0 - 4, y0 - 20), (x0 + w + 4, H - 4), (24, 24, 24), -1)
    # One value for every pixel across the bar.
    vals = np.linspace(lo, hi, w)
    # Their colours as a one-row picture.
    bar = colors(vals, lo, hi).reshape(1, w, 3)
    # Stretch it to the bar's height and paste it in.
    img[y0:y0 + bh, x0:x0 + w] = np.repeat(bar, bh, axis=0)
    # The caption above the bar.
    put_text(img, caption, (x0, y0 - 6), 0.45)
    # Text for the near end.
    left = f"{lo:.1f} {unit}"
    # Text for the far end.
    right = f"{hi:.1f} {unit}"
    # Near end under the left of the bar.
    put_text(img, left, (x0, y0 + bh + 13), 0.45)
    # Width of the far-end text, so it can line up with the bar's right edge.
    (tw, _), _ = cv2.getTextSize(right, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    # Far end under the right of the bar.
    put_text(img, right, (x0 + w - tw, y0 + bh + 13), 0.45)


# Draw the LiDAR dots on a copy of the picture, coloured by distance.
def draw_dots(img, u, v, values, vmin, vmax, radius=1, scale=1.0, ring=False, hot_is_low=True):
    """Draws dots on a copy of img (resized by `scale` first).  Far ones first so near ones end up on top.
    ring=True draws white dots with a dark edge instead of colours (used to show today's dots on top of the new ones)."""
    # Resize the picture first if asked...
    if scale != 1.0:
        # ...and work on that copy...
        out = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR)
    # ...otherwise...
    else:
        # ...on a plain copy.
        out = img.copy()
    # How many dots.
    n = len(u)
    # No dots.
    if n == 0:
        # Nothing to draw.
        return out
    # Picture size.
    H, W = out.shape[:2]
    # Order the dots far to near, so near ones are drawn last (on top).
    order = np.argsort(-np.asarray(values))
    # Dot x positions in pixels, kept inside the picture.
    ui = np.clip(np.round(np.asarray(u)[order] * scale).astype(int), 0, W - 1)
    # Dot y positions in pixels, kept inside the picture.
    vi = np.clip(np.round(np.asarray(v)[order] * scale).astype(int), 0, H - 1)
    # White dots with a dark edge (used for the old dots on top of the new ones).
    if ring:
        # Dark square slightly larger...
        _square(out, ui, vi, radius + 1, np.array([20, 20, 20], np.uint8))
        # ...with a white square on top.
        _square(out, ui, vi, radius, np.array([255, 255, 255], np.uint8))
    # Normal case: coloured dots.
    else:
        # Colour each dot by its value.
        _square(out, ui, vi, radius, colors(np.asarray(values)[order], vmin, vmax, hot_is_low))
    # The picture with dots.
    return out


# Paint a small square (or disc) of colour at each dot position.
def _square(out, ui, vi, r, col):
    # Picture size.
    H, W = out.shape[:2]
    # Every pixel offset around the dot...
    for dy in range(-r, r + 1):
        # ...in both directions...
        for dx in range(-r, r + 1):
            # ...that lies within the dot's round shape.
            if dx * dx + dy * dy <= r * r + r:
                # Set that pixel to the colour (kept inside the picture).
                out[np.clip(vi + dy, 0, H - 1), np.clip(ui + dx, 0, W - 1)] = col


# Turn the top-down counts into a picture: far at the top, the camera at the bottom middle.
def topdown_image(H, xr=(-4.0, 4.0), zr=(0.0, 8.0), cell=0.05, scale=2, label=""):
    """The counts from rd_backfill.topdown as a picture: far at the top, the camera at the bottom middle, a line every metre."""
    # Number of cells in each direction.
    nz, nx = H.shape
    # Counts on a log scale so quiet cells still show.
    v = np.log1p(H)
    # Scale to 0...1.
    v = v / max(float(v.max()), 1e-9)
    # Colour them (inferno colour map).
    img = cv2.applyColorMap((255 * v).astype(np.uint8), cv2.COLORMAP_INFERNO)
    # Cells with no dots get a dark colour.
    img[H == 0] = (28, 24, 24)
    # Flip it so near (row 0) is at the bottom.
    img = np.ascontiguousarray(img[::-1])                                  # row 0 was z = 0 (nearest): put it at the bottom
    # Enlarge it, without blurring the cells.
    img = cv2.resize(img, (nx * scale, nz * scale), interpolation=cv2.INTER_NEAREST)
    # Size of the finished picture.
    Hh, Ww = img.shape[:2]
    # Pixels per metre.
    px_per_m = scale / cell
    # A vertical line at every metre across.
    for xm in np.arange(np.ceil(xr[0]), xr[1] + 1e-9, 1.0):
        # Its position in pixels.
        x = int(round((xm - xr[0]) * px_per_m))
        # Draw it (brighter for the centre line, x = 0).
        cv2.line(img, (min(x, Ww - 1), 0), (min(x, Ww - 1), Hh - 1), (90, 90, 90) if xm else (150, 150, 150), 1)
    # A horizontal line at every metre of distance.
    for zm in np.arange(np.ceil(zr[0]), zr[1] + 1e-9, 1.0):
        # Its position in pixels, counted from the bottom.
        y = Hh - 1 - int(round((zm - zr[0]) * px_per_m))
        # Draw it.
        cv2.line(img, (0, max(y, 0)), (Ww - 1, max(y, 0)), (90, 90, 90), 1)
    # Where the camera is (x = 0).
    cx = int(round((0 - xr[0]) * px_per_m))
    # Mark the camera with a white dot at the bottom.
    cv2.circle(img, (cx, Hh - 1), 5, (255, 255, 255), -1)
    # Optional caption.
    if label:
        # Write it top left.
        put_text(img, label, (6, 18), 0.5)
    # The finished picture.
    return img


# Make a picture of the camera frame, dimmed, with every LiDAR return as a coloured 3x3 dot.
def depth_vis(frame, depth_mm, background=0.45, near=0.5, far=6.0):
    """The same picture the Pi's Record data writes into depth_vis/: the photo dimmed, every return a coloured 3x3 dot."""
    # Dim the camera picture so the dots stand out.
    img = (frame.astype(np.float32) * background).astype(np.uint8)
    # Row and column of every pixel that has a depth value.
    vi, ui = np.nonzero(depth_mm)
    # Only if there are any.
    if len(vi):
        # Their distances in metres.
        z = depth_mm[vi, ui] / 1000.0
        # Scale to 0 (near) ... 1 (far).
        t = np.clip((z - near) / (far - near), 0, 1)
        # Colour them, near = red.
        col = cv2.applyColorMap((255 * (1 - t)).astype(np.uint8).reshape(-1, 1), cv2.COLORMAP_TURBO).reshape(-1, 3)
        # Far to near, so near ones are drawn last.
        order = np.argsort(-z)
        # Picture size.
        h, w = depth_mm.shape
        # Make each dot 3x3 pixels: every offset up/down...
        for dy in (-1, 0, 1):
            # ...and left/right...
            for dx in (-1, 0, 1):
                # ...gets the colour (kept inside the picture).
                img[np.clip(vi[order] + dy, 0, h - 1), np.clip(ui[order] + dx, 0, w - 1)] = col[order]
    # The finished picture.
    return img
