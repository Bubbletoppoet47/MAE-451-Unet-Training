"""lidar_model.py - the file a trained LiDAR network is kept in (.oplm).  Standard library only: no PyTorch, no numpy, no Qt, so the Trainer's window can list, import and
export the files, and the tests can write and read them, on a computer that cannot run the network.

A .oplm file is a zip with two members:
    header.json    what the network is and what it was trained on, as text (read without opening the weights, never a pickle)
    weights.pt     the network's state_dict as torch.save wrote it (tensors only; it is read with torch.load(weights_only=True))

The header says  format "opara-lidar-net-v1",  family "lidar_net",  size ("k" Speck, "t" Tiny, "n", "s", "m", "l"),  input [w, h] (what the network is fed: the picture resized to this, plus two coordinate
channels when "coords" is true),  native_size [W, H] (the pictures it was trained on),  range_m and dmin (the answer is held between them: a thing at or beyond range_m is
"range_m or more"),  camera (the recordings' picture size and camera matrix, so a network is only used on the camera it knows),  params,  created,  scores (the keys of every
distance model: dist_median_err, dist_within_20, dist_mae_m, at the held-out dots),  by_range (the same by distance range),  baseline (what plain interpolation scored at the same dots)
and  trained (frames, hold-out, seed, epochs, ... ).
It may also say  head:  null (or missing, as in every file made before the second answer existed) when the network answers with one number per cell, or
{"type": "bins", "bins": n, "softness": s} when it answers with a spread of chances over n distance ranges.  The weights of the two differ only in the last layer, so a file is read with the
head it says; a Trainer that does not know "head" cannot read a bins file (its network has the wrong last layer) and says the file could not be used.
"""
import json  # the header is written as JSON text
import os  # paths and folders
import time  # the creation time
import zipfile  # a .oplm file is a zip

EXT = ".oplm"  # the file extension
FORMAT = "opara-lidar-net-v1"  # the format name written in every header
FAMILY = "lidar_net"  # the network family name
HEADER = "header.json"  # the header's name inside the zip
WEIGHTS = "weights.pt"  # the weights' name inside the zip
SIZES = ("k", "t", "n", "s", "m", "l")  # the network size letters
SIZE_NAMES = {"baseline": "Plain interpolation only (no network, no GPU)", "k": "Speck", "t": "Tiny", "n": "Nano", "s": "Small", "m": "Medium", "l": "Large"}  # what each size is called in the window
KEYS = ("format", "family", "size", "input", "coords", "native_size", "range_m", "dmin", "camera", "params", "created", "scores", "by_range", "baseline", "trained", "head", "id")  # the keys a header can hold


def make_header(size, input_wh, native_wh, range_m, dmin, camera=None, params=None, scores=None, by_range=None, baseline=None, trained=None, coords=True, created=None, head=None):
    """The header of a file (a plain dict that json can write).  head: None = the network answers with one number per cell (every file made before the other answer existed has none);
    {"type": "bins", "bins": n, "softness": s} = it answers with a spread of chances over n distance ranges (lidar_data.clean_head)."""
    # The header: the fixed format and family, the numbers made plain (int, float, bool), and empty values for anything not given.
    return {"format": FORMAT, "family": FAMILY, "size": str(size), "input": [int(input_wh[0]), int(input_wh[1])], "coords": bool(coords),
            "native_size": [int(native_wh[0]), int(native_wh[1])], "range_m": float(range_m), "dmin": float(dmin), "camera": camera, "params": None if params is None else int(params),
            "created": float(created if created is not None else time.time()), "scores": scores or {}, "by_range": by_range or [], "baseline": baseline or [], "trained": trained or {},
            "head": head or None}


def write(path, header, weights_bytes):
    """Writes the file (a temporary file first, so a failure leaves nothing half written).  -> path."""
    # Only a LiDAR network header can be written.
    if header.get("format") != FORMAT:
        # Refuse anything else.
        raise ValueError("not a LiDAR network header")
    # Make the folder if it is missing.
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    # Write to a temporary name first.
    tmp = path + ".part"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_STORED) as z:                  # (weights do not compress)
        # The header as readable text.
        z.writestr(HEADER, json.dumps(header, indent=1))
        # The weights.
        z.writestr(WEIGHTS, weights_bytes)
    # Swap it in as the real file.
    os.replace(tmp, path)
    # Where it went.
    return path


def read_header(path):
    """The header of a .oplm file as a dict (the keys in KEYS), or None when the file is not one.  Never raises, never opens the weights."""
    # Read the file.
    try:
        # Open it as a zip.
        with zipfile.ZipFile(path) as z:
            # What is inside.
            names = z.namelist()
            # Both members must be there.
            if HEADER not in names or WEIGHTS not in names:
                # If not, it is not a network file.
                return None
            # Read the header.
            h = json.loads(z.read(HEADER).decode("utf-8"))
    # Not a zip, or unreadable...
    except (OSError, ValueError, KeyError, zipfile.BadZipFile, UnicodeDecodeError):
        # ...so it is not a network file.
        return None
    # It must be a dictionary of the right format.
    if not isinstance(h, dict) or h.get("format") != FORMAT:
        # If not, it is not a network file.
        return None
    # Check the header.
    try:
        # Keep only the known keys.
        out = {k: h.get(k) for k in KEYS}
        # The input size must be two positive numbers and the range above zero.
        if not (isinstance(h.get("input"), list) and len(h["input"]) == 2 and min(float(v) for v in h["input"]) > 0 and float(h["range_m"]) > 0):
            # Otherwise it is not usable.
            return None
    # A missing or unreadable value...
    except (KeyError, TypeError, ValueError):
        # ...makes it unusable.
        return None
    # A file with no id is named after its file name.
    out["id"] = out.get("id") or os.path.splitext(os.path.basename(path))[0]
    # The header.
    return out


def read_weights(path):
    """The weights of a .oplm file as bytes (for torch.load(io.BytesIO(...), weights_only=True))."""
    # Open the file.
    with zipfile.ZipFile(path) as z:
        # The weights, as bytes.
        return z.read(WEIGHTS)


def describe(h):
    """One line about a network: what it is, how far it sees, how wrong it is at held-out dots."""
    # No header: say nothing.
    if not h:
        # Empty text.
        return ""
    # The scores at held-out dots.
    sc = h.get("scores") or {}
    # The median error.
    err = sc.get("dist_median_err")
    # The output head settings.
    head = h.get("head") or {}
    # One sentence: the size, the picture size, the range and, when known, the number of distance ranges and the error.
    return (f"LiDAR network {SIZE_NAMES.get(h.get('size'), h.get('size'))}, camera picture {h['input'][0]} x {h['input'][1]}, sees up to {h['range_m']:g} m"
            + (f", answers with {head['bins']} distance ranges" if head.get("type") == "bins" and head.get("bins") else "")
            + (f", median error {100 * err:.1f} % at held-out dots" if err is not None else ""))


def camera_text(h):
    """The camera the network was trained on, in words (the picture size and the focal length in pixels when the recording had a matrix)."""
    # The camera information, if there is any.
    cam = (h or {}).get("camera") or {}
    # The picture size: from the camera, else the network's own size.
    size = cam.get("image_size") or (h or {}).get("native_size")
    # The camera matrix.
    k = cam.get("camera_matrix")
    # The size in pixels, and the focal length (the first number of the matrix) when there is a matrix.
    return (f"{size[0]} x {size[1]} pixels" if size else "an unknown picture size") + (f", focal length about {k[0][0]:.0f} pixels" if k else ", camera matrix not recorded")
