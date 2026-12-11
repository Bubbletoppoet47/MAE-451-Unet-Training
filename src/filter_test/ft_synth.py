"""ft_synth.py - made-up recordings for the filter test's own checks (and for "Filter test.bat --selftest"): a flat ground that gets farther towards the horizon, with the LiDAR dots on it.
A share of the pictures is BAD on purpose: their dots are unrelated to what the picture shows (the kind of picture the filter is meant to find).

    make_zip(path, ...)      a dataset zip like the Annotator's (index.json, images/, depth/; stored, not compressed)
    make_project(folder)     the same pictures as an Annotator project folder (manifest.json, images/unannotated, depth)
Both return {"bad": set of the bad pictures' ids, "recordings": {name: pictures}}.
"""
import io  # in-memory files
import json  # writes the index and manifest files
import os  # folders and paths
import zipfile  # writes the dataset zip

import numpy as np  # numpy: arrays and random numbers
from PIL import Image  # Pillow: saves the pictures

# The made-up pictures are 96 pixels wide and 72 high.
W, H = 96, 72


def _picture(rng, horizon, bad):
    """-> (jpeg bytes, depth image uint16 mm, dots)"""
    # The row number of every picture row, as a column.
    v = np.arange(H)[:, None].astype(np.float32)
    # 0 at the horizon and 1 at the bottom of the picture (0 above the horizon).
    ground = np.clip((v - horizon) / (H - horizon), 0.0, 1.0)
    dist = np.where(v > horizon + 1, 14.0 * (1 - 0.9 * ground) ** 2 + 0.6, 0.0)           # metres: far near the horizon, near at the bottom of the picture
    # Brightness: bright at the horizon, darker towards the bottom.
    base = (0.85 - 0.6 * ground) * np.ones((H, W), np.float32)
    # The sky above the horizon is a flat 0.9.
    base[v[:, 0] <= horizon] = 0.9
    # Stripes on the ground, so there is some texture to see.
    stripes = 0.08 * np.sin(v * 1.7 + dist) * (ground > 0)
    # Add the stripes and a little random noise; keep it between 0 and 1.
    img = np.clip(base + stripes + rng.normal(0, 0.02, (H, W)), 0, 1)
    # Make it colour: the same grey with slightly less green and blue.
    rgb = np.stack([img, img * 0.95, img * 0.9], -1)
    # A place in memory to write the JPEG into.
    buf = io.BytesIO()
    # Save the picture as a JPEG.
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, "JPEG", quality=92)
    # The depth picture: all zeros (no dot) to start, in millimetres.
    depth = np.zeros((H, W), np.uint16)
    # The rows of the picture that are ground.
    rows = np.flatnonzero(dist[:, 0] > 0)
    # How many dots: a random number from 220 to 419.
    n = int(rng.integers(220, 420))
    # A random ground row for each dot.
    vv = rng.choice(rows, n)
    # A random column for each dot.
    uu = rng.integers(0, W, n)
    # Each dot's distance: the ground's true distance with 1 percent noise.
    z = dist[vv, 0] * (1 + rng.normal(0, 0.01, n))
    # A bad picture gets random distances instead.
    if bad:
        z = rng.uniform(1.0, 14.0, n)                                                    # dots that have nothing to do with the picture
    # Put the dots into the depth picture (millimetres, kept between 300 and 60000).
    depth[vv, uu] = np.clip(z * 1000, 300, 60000).astype(np.uint16)
    # The JPEG bytes, the depth picture and the number of dots.
    return buf.getvalue(), depth, int(np.count_nonzero(depth))


# Turn a depth picture into PNG bytes.
def _png(depth):
    # A place in memory to write into.
    buf = io.BytesIO()
    # Save it as a PNG.
    Image.fromarray(depth).save(buf, "PNG")
    # The PNG bytes.
    return buf.getvalue()


# Make all the pictures; returns them and the ids of the bad ones.
def make_pictures(seed=0, sizes=(60, 50, 44, 40, 36, 32, 30, 26), bad_share=0.25):
    # Random numbers from the seed: the same seed gives the same pictures.
    rng = np.random.default_rng(seed)
    # The pictures, and the ids of the bad ones.
    out, bad = [], set()
    # One recording at a time; n is its number of pictures.
    for ri, n in enumerate(sizes):
        # A made-up recording name (a date and a time of day).
        name = f"20261201_{100000 + 1000 * ri:06d}"
        # Where the horizon is in this recording (row 21 to 23).
        horizon = float(rng.uniform(21, 23))
        # Each picture of the recording.
        for i in range(int(n)):
            # It is bad with the chance bad_share.
            is_bad = bool(rng.random() < bad_share)
            # Draw the picture and its dots.
            jpg, depth, dots = _picture(rng, horizon, is_bad)
            # A made-up 12-character picture id.
            uid = f"{ri:02x}{i:04x}{int(rng.integers(0, 2 ** 31)):08x}"[:12]
            # Bad picture...
            if is_bad:
                # ...remember its id.
                bad.add(uid)
            # Collect the picture with its data: ids, PNG, dot count, a random sharpness and a time.
            out.append({"uid": uid, "set": name, "sample_index": i + 1, "jpg": jpg, "png": _png(depth), "dots": dots, "sharp": float(rng.uniform(500, 1500)), "time": 1796120271.0 + i})
    # All the pictures and the bad ids.
    return out, bad


# The index entry that describes one picture.
def _entry(p):
    # Fill it in from the picture's data (the owner is a dummy "x").
    return {"uid": p["uid"], "owner_id": "x", "set": p["set"], "source": "gimble", "sample_index": p["sample_index"], "time_unix": p["time"], "width": W, "height": H, "has_depth": True,
            "depth_pixels": p["dots"], "sharpness": p["sharp"], "quarter_turns_cw": 0, "annotated": False}


# Write the dataset zip.
def make_zip(path, seed=0, sizes=(60, 50, 44, 40, 36, 32, 30, 26), bad_share=0.25):
    # Make the pictures.
    pics, bad = make_pictures(seed, sizes, bad_share)
    # Open the zip without compressing.
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        # Each picture...
        for p in pics:
            # ...goes in as a JPEG...
            z.writestr(f"images/{p['uid']}.jpg", p["jpg"])
            # ...with its depth picture.
            z.writestr(f"depth/{p['uid']}.png", p["png"])
        # Add the index that lists every picture.
        z.writestr("index.json", json.dumps({"format": "gimble-folder-v2", "owner": {"id": "x", "name": "t"}, "classes": [], "images": [_entry(p) for p in pics]}))
    # Count the pictures in each recording.
    rec = {}
    # Go through the pictures.
    for p in pics:
        # Add one to this recording's count.
        rec[p["set"]] = rec.get(p["set"], 0) + 1
    # The bad ids and the counts.
    return {"bad": bad, "recordings": rec}


# Write the same pictures as an Annotator project folder.
def make_project(folder, seed=0, sizes=(60, 50, 44, 40, 36, 32, 30, 26), bad_share=0.25):
    # Make the pictures.
    pics, bad = make_pictures(seed, sizes, bad_share)
    # Make the project's folders.
    for sub in ("images/unannotated", "images/annotated", "depth"):
        # Make each folder if it is not there yet.
        os.makedirs(os.path.join(folder, *sub.split("/")), exist_ok=True)
    # The manifest's list of pictures.
    images = {}
    # Each picture...
    for p in pics:
        # ...gets a name in the project.
        key = f"shr_{p['set']}_{p['sample_index']:06d}_{p['uid'][:6]}"
        # Write its JPEG...
        with open(os.path.join(folder, "images", "unannotated", key + ".jpg"), "wb") as f:
            # (the picture's bytes)
            f.write(p["jpg"])
        # ...and its depth PNG.
        with open(os.path.join(folder, "depth", key + ".png"), "wb") as f:
            # (the depth picture's bytes)
            f.write(p["png"])
        # Add its entry, with the extra fields the project uses.
        images[key] = dict(_entry(p), uid=p["uid"], source_name=p["set"], session_id=p["set"], set_name=p["set"])
    # Write the manifest.
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as f:
        # Save the picture list in it.
        json.dump({"version": 1, "format": "openpara-annotator", "images": images}, f)
    # Count the pictures in each recording.
    rec = {}
    # Go through the pictures.
    for p in pics:
        # Add one to this recording's count.
        rec[p["set"]] = rec.get(p["set"], 0) + 1
    # The bad pictures, under their project names.
    bad_keys = {f"shr_{p['set']}_{p['sample_index']:06d}_{p['uid'][:6]}" for p in pics if p["uid"] in bad}
    # The bad names and the counts.
    return {"bad": bad_keys, "recordings": rec}
