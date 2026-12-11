"""lidar_distort.py - the changes the LiDAR network's training makes to a training picture as it is loaded (new ones every time a picture is used, so every epoch sees different ones).

No copies are stored, and the held-out pictures and the training-error pictures are never changed.  The changes are, in this order:
  * a vertical shift: the picture and its LiDAR cells move up or down together by a share of the picture's height (the row hint then no longer tells the whole story, which teaches the network
    to look at what the picture shows, such as the horizon).  The rows that come in at the edge repeat the edge row of the picture and have no dots, so they teach nothing;
  * haze: the picture is blended toward a light grey-blue by a random share, like fog or a dirty window (one even wash: it does not grow with distance, as real fog does);
  * the annotator's photometric changes (brightness, contrast, colour, blur, sensor noise, JPEG), the same function, with the same meaning of the same numbers, as the distorted copies
    the Trainer makes for the YOLO types.
A picture is changed with the chance `share`; the others are left as they are.  The mirror image (always half of the pictures) is made by lidar_net.Frames, not here.
No PyTorch here: the Trainer's sample window uses the same functions on a made-up scene (sample_scene, preview), so what it shows is what training does.
"""
import numpy as np  # numpy: arrays and random numbers
from PIL import Image  # Pillow: turns arrays into pictures

# key, label, range key, low limit, high limit, decimals, neutral value (the type "off")
# The kinds of change the Trainer's window lists.
TYPES = [
    ("haze", "Haze (fog)", "haze", 0.0, 0.9, 2, (0.0, 0.0)),
    ("shift", "Vertical shift (share of the height)", "shift", -0.15, 0.15, 3, (0.0, 0.0)),
]
# The starting range of each change.
DEFAULT_RANGES = {"haze": (0.0, 0.4), "shift": (-0.05, 0.05)}
# The share of pictures that are changed unless told otherwise.
DEFAULT_SHARE = 0.6
HAZE_TONE = np.array([0.80, 0.83, 0.88], np.float32)        # the colour haze blends toward (a light grey-blue)
PHOTO_KEYS = ("brightness", "contrast", "saturation", "blur_radius", "noise_sigma", "jpeg_quality")   # the annotator's range keys, as annotator_core.DEFAULT_DISTORTION_RANGES has them
FILLS = (0.0, False, False, 0.0)                              # what a row that comes in at the edge holds in the target grids: ln distance (unused), mask, far, weight


def _pair(v, default, integer=False):
    """(low, high) from a pair that may be a list, in any order; `default` when it is missing or not a pair of numbers."""
    # Read the pair.
    try:
        # The two numbers.
        a, b = float(v[0]), float(v[1])
    # It is not a pair of numbers...
    except (TypeError, ValueError, IndexError, KeyError):
        # ...so use the default.
        a, b = float(default[0]), float(default[1])
    # Put them in order.
    a, b = min(a, b), max(a, b)
    # Whole numbers if asked, otherwise as they are.
    return (int(round(a)), int(round(b))) if integer else (a, b)


def clean(cfg):
    """The settings made safe to use, or None when there is nothing to do (no settings, or a share of 0).
    cfg: {"share": 0..1, "ranges": the annotator's range dictionary (missing keys take its defaults), "haze": (low, high), "shift": (low, high)}."""
    # There are no settings...
    if not cfg:
        # ...so there is nothing to do.
        return None
    # The share of pictures to change.
    share = cfg.get("share", DEFAULT_SHARE)
    # Keep it between 0 and 1.
    try:
        # (cut to that range)
        share = min(1.0, max(0.0, float(share)))
    # It is not a number...
    except (TypeError, ValueError):
        # ...so use the default.
        share = DEFAULT_SHARE
    # A share of 0...
    if share <= 0.0:
        # ...changes nothing.
        return None
    import annotator_core as ac                      # the annotator's app folder is on the path (the job puts its lib_dir there; the Trainer and the tests add it)
    # Start from the annotator's default ranges.
    r = dict(ac.DEFAULT_DISTORTION_RANGES)
    # The ranges that were given.
    given = cfg.get("ranges") or {}
    # Let them replace the defaults.
    for k, v in given.items():
        # (one range)
        r[k] = v
    # Each photo change as an ordered pair (whole numbers for JPEG quality).
    out = {k: _pair(r[k], ac.DEFAULT_DISTORTION_RANGES[k], integer=(k == "jpeg_quality")) for k in PHOTO_KEYS}
    # The chance of blur.
    try:
        # Held between 0 and 1.
        out["blur_chance"] = min(1.0, max(0.0, float(r.get("blur_chance", 0.5))))
    # It is not a number...
    except (TypeError, ValueError):
        # ...so use 0.5.
        out["blur_chance"] = 0.5
    out["haze"] = _pair(cfg.get("haze", given.get("haze")), DEFAULT_RANGES["haze"])           # (clean() of what clean() gave is the same: haze and shift sit in "ranges" there)
    # The same for the shift.
    out["shift"] = _pair(cfg.get("shift", given.get("shift")), DEFAULT_RANGES["shift"])
    # Keep the haze between 0 and 1.
    out["haze"] = (min(1.0, max(0.0, out["haze"][0])), min(1.0, max(0.0, out["haze"][1])))
    # Keep the shift within 45 percent of the height.
    out["shift"] = (max(-0.45, out["shift"][0]), min(0.45, out["shift"][1]))
    # The share and the cleaned ranges.
    return {"share": share, "ranges": out}


def photometric_is_neutral(r):
    """True when the annotator's changes would leave the picture as it is (every type at its no-change value)."""
    # Everything at its no-change value: brightness, contrast and saturation at 1, no blur, no noise and JPEG quality 100.
    return (r["brightness"] == (1.0, 1.0) and r["contrast"] == (1.0, 1.0) and r["saturation"] == (1.0, 1.0) and (r["blur_chance"] <= 0.0 or r["blur_radius"][1] <= 0.0)
            and r["noise_sigma"][1] <= 0.0 and r["jpeg_quality"][0] >= 100)


def shift_rows(k, img, grids=(), fills=FILLS):
    """The picture (3, h, w) and the grids ((h, w) arrays) moved down by k rows (up when k is negative).  The rows that come in repeat the picture's edge row; in a grid they hold the
    value of `fills` at the same place in the list.  -> (img, grids) as new arrays; unchanged when k is 0 or at least the whole height."""
    # Whole rows.
    k = int(k)
    # The picture's height.
    h = img.shape[-2]
    # Nothing to move, or more than the whole picture...
    if k == 0 or abs(k) >= h:
        # ...so give it back as it is.
        return img, tuple(grids)

    # Move one array k rows down (up when k is negative).
    def move(a, fill):
        # Room for the moved array.
        out = np.empty_like(a)
        # Moving down:
        if k > 0:
            # the rows slide down...
            out[..., k:, :] = a[..., :h - k, :]
            # ...and the rows that come in at the top repeat the top row (or hold the fill value).
            out[..., :k, :] = a[..., :1, :] if fill is None else fill
        # Moving up:
        else:
            # the rows slide up...
            out[..., :h + k, :] = a[..., -k:, :]
            # ...and the rows that come in at the bottom repeat the last row (or hold the fill value).
            out[..., h + k:, :] = a[..., -1:, :] if fill is None else fill
        # The moved array.
        return out
    # Move the picture (repeating its edge) and every grid (each with its own fill value).
    return move(img, None), tuple(move(g, f) for g, f in zip(grids, fills))


def haze(img, strength):
    """The picture (3, h, w, 0 to 1) blended toward the haze colour: 0 = as it is, 1 = nothing but the haze colour."""
    # How much haze, 0 to 1.
    s = float(strength)
    # No haze...
    if s <= 0.0:
        # ...so the picture is unchanged.
        return img
    # Blend the picture toward the haze colour.
    return (img * (1.0 - s) + HAZE_TONE[:, None, None] * s).astype(np.float32)


def photometric(img, rng, r):
    """The annotator's brightness, contrast, colour, blur, noise and JPEG changes on a picture (3, h, w, 0 to 1), by the ranges `r` (as clean() gives them)."""
    # Nothing to change...
    if photometric_is_neutral(r):
        # ...so the picture is unchanged.
        return img
    # The annotator's own picture changes.
    import annotator_core as ac
    # The picture as an ordinary 8-bit image.
    pil = Image.fromarray(np.clip(img.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8))
    # Let the annotator's function apply the changes.
    out = ac.distort_image(pil, rng, {**{k: r[k] for k in PHOTO_KEYS}, "blur_chance": r["blur_chance"]})
    # Back to numbers between 0 and 1, channels first.
    return (np.asarray(out, np.float32).transpose(2, 0, 1) / 255.0).astype(np.float32)


def apply(cfg, rng, img, grids=(), always=False):
    """One training picture: img float32 (3, h, w) in 0 to 1, grids = the (h, w) target arrays that move with it (ln distance, mask, far, weight), cfg from clean(), rng a numpy Generator.
    With the chance cfg["share"] (always=True: every time) the picture is changed, else it is returned as it is.  -> (img, grids, rows shifted)."""
    # No settings, or this picture is not chosen (the chance is the share)...
    if cfg is None or not (always or rng.random() < cfg["share"]):
        # ...so it stays as it is.
        return img, tuple(grids), 0
    # The cleaned ranges.
    r = cfg["ranges"]
    # The number of rows shifted so far.
    k = 0
    # A shift is set.
    if r["shift"] != (0.0, 0.0):
        # A random shift as a share of the height, in whole rows.
        k = int(round(rng.uniform(*r["shift"]) * img.shape[-2]))
        # Move the picture and its grids together.
        img, grids = shift_rows(k, img, grids)
    # Haze is set.
    if r["haze"][1] > 0.0:
        # A random strength between the low and high ends.
        img = haze(img, rng.uniform(*r["haze"]))
    # Then the annotator's changes.
    img = photometric(img, rng, r)
    # The picture, its grids and the rows shifted.
    return img, tuple(grids), k


def describe(cfg):
    """The lines the training log gives about what is done to the training pictures (cfg from clean(), or None when distortions are off)."""
    # Distortions are off.
    if cfg is None:
        # Say what is done in that case.
        return ["training pictures: mirrored left-right half of the time, with a small random change of brightness, contrast and colour (built in; distortions are off)"]
    # The cleaned ranges.
    r = cfg["ranges"]
    # One phrase for each change that is on.
    parts = []
    # The vertical shift.
    if r["shift"] != (0.0, 0.0):
        # (its range)
        parts.append(f"vertical shift {100 * r['shift'][0]:+.1f} % to {100 * r['shift'][1]:+.1f} % of the height")
    # Haze.
    if r["haze"][1] > 0.0:
        # (its range)
        parts.append(f"haze {r['haze'][0]:.2f} to {r['haze'][1]:.2f}")
    # Brightness, contrast and colour, when they are not at 1.
    for key, label, fmt in (("brightness", "brightness", ".2f"), ("contrast", "contrast", ".2f"), ("saturation", "colour", ".2f")):
        # (not at 1)
        if r[key] != (1.0, 1.0):
            # (its range)
            parts.append(f"{label} {r[key][0]:{fmt}} to {r[key][1]:{fmt}}")
    # Blur.
    if r["blur_chance"] > 0.0 and r["blur_radius"][1] > 0.0:
        # (its radius and how often)
        parts.append(f"blur radius {r['blur_radius'][0]:.1f} to {r['blur_radius'][1]:.1f} px (on {100 * r['blur_chance']:.0f} % of the changed pictures)")
    # Noise.
    if r["noise_sigma"][1] > 0.0:
        # (its range)
        parts.append(f"noise {r['noise_sigma'][0]:.1f} to {r['noise_sigma'][1]:.1f}")
    # JPEG quality.
    if r["jpeg_quality"][0] < 100:
        # (its range)
        parts.append(f"JPEG quality {r['jpeg_quality'][0]} to {r['jpeg_quality'][1]}")
    # Two lines: how many pictures are changed, and what changes.
    return [f"training pictures: mirrored left-right half of the time; distortions on, {100 * cfg['share']:.0f} % of the pictures are changed, new changes every time a picture is used "
            "(the built-in small colour change is replaced by these)",
            "  changes: " + ("; ".join(parts) if parts else "none ticked, so nothing is changed")]


# ---------------------------------------------------------------- the sample window

def _rgb(text):
    # Drop the # sign.
    t = text.lstrip("#")
    # Read the three hex pairs as numbers (red, green, blue).
    return np.array([int(t[i:i + 2], 16) for i in (0, 2, 4)], np.float32)


def sample_scene(w=320, h=240):
    """A made-up picture for the Trainer's sample window, at the network's size by default: sky, ground, a brick wall, a tree, a red block, a checker patch and thin lines.  It holds the things
    the changes show on (smooth areas for haze and brightness, sharp edges and fine lines for blur, noise and JPEG, a strong colour for colour, a horizon for the vertical shift).
    uint8 (h, w, 3).  Sizes of details follow the width, so the scene looks the same at any size."""
    # Whole pixels.
    w, h = int(w), int(h)
    # A unit that scales every detail with the width.
    u = w / 160.0

    # n units as a number of pixels (at least 1).
    def px(n):
        # (rounded)
        return max(1, int(round(n * u)))
    # The empty picture.
    img = np.zeros((h, w, 3), np.float32)
    # The horizon is half way down.
    hor = int(h * 0.5)
    # A fade from 0 to 1 down the sky.
    t = np.linspace(0.0, 1.0, hor, dtype=np.float32)[:, None, None]
    img[:hor] = _rgb("#9bb8f2") * (1 - t) + _rgb("#cbd3e0") * t                    # the sky
    # A fade down the ground.
    t = np.linspace(0.0, 1.0, h - hor, dtype=np.float32)[:, None, None]
    img[hor:] = _rgb("#b2b8c0") * (1 - t) + _rgb("#808a9c") * t                    # the ground
    x0, x1, y0, y1 = int(w * 0.60), int(w * 0.94), int(h * 0.22), int(h * 0.58)    # a brick wall, its foot on the ground
    # Fill the wall with its brick colour.
    img[y0:y1, x0:x1] = _rgb("#dabe8f")
    # The height and width of a brick, in pixels.
    course, brick = px(6), px(12)
    # One row of bricks at a time.
    for r_, y in enumerate(range(y0, y1, course)):
        # A dark line under the row.
        img[y + course - px(1):y + course, x0:x1] = _rgb("#a7731d")
        # Dark upright lines between the bricks, shifted on every other row.
        for x in range(x0 + (0 if r_ % 2 else course), x1, brick):
            # (one line)
            img[y:y + course, x:x + px(1)] = _rgb("#a7731d")
    tx, ty = int(w * 0.26), int(h * 0.60)                                           # a tree: trunk and crown
    # The trunk.
    img[int(h * 0.38):ty, tx - px(3):tx + px(3)] = _rgb("#9c6914")
    # The row and column number of every pixel.
    yy, xx = np.mgrid[0:h, 0:w]
    # The pixels inside a circle...
    crown = (xx - tx) ** 2 + (yy - int(h * 0.30)) ** 2 < (h * 0.17) ** 2
    # ...are the tree's crown (green).
    img[crown] = _rgb("#2e8b57")
    # A smaller circle, up and to the left...
    hi = (xx - tx + px(6)) ** 2 + (yy - int(h * 0.26)) ** 2 < (h * 0.07) ** 2
    # ...is a lighter patch on the crown.
    img[hi & crown] = _rgb("#9ec5b2")
    img[int(h * 0.62):int(h * 0.76), int(w * 0.42):int(w * 0.54)] = _rgb("#d6453d")  # a red block, for colour
    cx, cy, n, sq = int(w * 0.62), int(h * 0.70), 6, px(4)                          # a checker patch of white and navy squares, for blur, noise and JPEG
    # The squares of the patch, column by column...
    for i in range(n):
        # ...and row by row.
        for j in range(n):
            # White where i + j is even, navy where it is odd.
            img[cy + j * sq:cy + (j + 1) * sq, cx + i * sq:cx + (i + 1) * sq] = _rgb("#ffffff") if (i + j) % 2 == 0 else _rgb("#10204d")
    for k in range(5):                                                              # thin lines, like small print
        # Each line sits a little lower than the one before.
        y = int(h * 0.82) + k * px(3)
        # Draw it, a little different in length each time.
        img[y:y + px(1), int(w * 0.08):int(w * (0.40 + 0.05 * (k % 3)))] = _rgb("#10204d")
    img[hor - px(1):hor + px(1)] = _rgb("#7a869c")                                  # the horizon
    # Round to whole numbers from 0 to 255.
    return np.clip(img + 0.5, 0, 255).astype(np.uint8)


def collapse(cfg, side):
    """cfg (clean()) with every range squeezed to its low ('from') or high ('to') end and a share of 1, so the sample shows what that end does."""
    # Which end of each range: the low one (0) or the high one (1).
    i = 0 if side == "from" else 1
    # A copy of the ranges.
    r = dict(cfg["ranges"])
    # Every change...
    for k in PHOTO_KEYS + ("haze", "shift"):
        # ...takes its value at that end...
        v = r[k][i]
        # ...for both its low and its high value.
        r[k] = (v, v)
    # Blur is always on if its radius is above 0, otherwise off.
    r["blur_chance"] = 1.0 if r["blur_radius"][0] > 0.0 else 0.0
    # Every picture is changed.
    return {"share": 1.0, "ranges": r}


def preview(cfg, which, scene=None, seed=0):
    """The sample picture for the Trainer's window: 'original', 'from' (every setting at its low end), 'to' (at its high end) or 'random' (one draw from the ranges, `seed` picks it).
    cfg is clean()'s answer (None: nothing is changed).  uint8 (h, w, 3), the shape of `scene`."""
    # The made-up scene, unless one was given.
    scene = sample_scene() if scene is None else scene
    # Nothing to change, or the original was asked for...
    if cfg is None or which == "original":
        # ...so give the scene as it is.
        return scene
    # The settings to use: as they are for a random draw, or squeezed to one end.
    c = cfg if which == "random" else collapse(cfg, which)
    # The scene as numbers from 0 to 1, channels first.
    img = scene.astype(np.float32).transpose(2, 0, 1) / 255.0
    # Apply the changes (always), with a random generator made from the seed.
    out, _g, _k = apply(c, np.random.default_rng(int(seed)), img, always=True)
    # Back to a normal picture of whole numbers.
    return np.clip(out.transpose(1, 2, 0) * 255.0 + 0.5, 0, 255).astype(np.uint8)
