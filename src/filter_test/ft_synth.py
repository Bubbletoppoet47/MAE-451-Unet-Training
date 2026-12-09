"""ft_synth.py - made-up recordings for the filter test's own checks (and for "Filter test.bat --selftest"): a flat ground that gets farther towards the horizon, with the LiDAR dots on it.
A share of the pictures is BAD on purpose: their dots are unrelated to what the picture shows (the kind of picture the filter is meant to find).

    make_zip(path, ...)      a dataset zip like the Annotator's (index.json, images/, depth/; stored, not compressed)
    make_project(folder)     the same pictures as an Annotator project folder (manifest.json, images/unannotated, depth)
Both return {"bad": set of the bad pictures' ids, "recordings": {name: pictures}}.
"""
import io
import json
import os
import zipfile

import numpy as np
from PIL import Image

W, H = 96, 72


def _picture(rng, horizon, bad):
    """-> (jpeg bytes, depth image uint16 mm, dots)"""
    v = np.arange(H)[:, None].astype(np.float32)
    ground = np.clip((v - horizon) / (H - horizon), 0.0, 1.0)
    dist = np.where(v > horizon + 1, 14.0 * (1 - 0.9 * ground) ** 2 + 0.6, 0.0)           # metres: far near the horizon, near at the bottom of the picture
    base = (0.85 - 0.6 * ground) * np.ones((H, W), np.float32)
    base[v[:, 0] <= horizon] = 0.9
    stripes = 0.08 * np.sin(v * 1.7 + dist) * (ground > 0)
    img = np.clip(base + stripes + rng.normal(0, 0.02, (H, W)), 0, 1)
    rgb = np.stack([img, img * 0.95, img * 0.9], -1)
    buf = io.BytesIO()
    Image.fromarray((rgb * 255).astype(np.uint8)).save(buf, "JPEG", quality=92)
    depth = np.zeros((H, W), np.uint16)
    rows = np.flatnonzero(dist[:, 0] > 0)
    n = int(rng.integers(220, 420))
    vv = rng.choice(rows, n)
    uu = rng.integers(0, W, n)
    z = dist[vv, 0] * (1 + rng.normal(0, 0.01, n))
    if bad:
        z = rng.uniform(1.0, 14.0, n)                                                    # dots that have nothing to do with the picture
    depth[vv, uu] = np.clip(z * 1000, 300, 60000).astype(np.uint16)
    return buf.getvalue(), depth, int(np.count_nonzero(depth))


def _png(depth):
    buf = io.BytesIO()
    Image.fromarray(depth).save(buf, "PNG")
    return buf.getvalue()


def make_pictures(seed=0, sizes=(60, 50, 44, 40, 36, 32, 30, 26), bad_share=0.25):
    rng = np.random.default_rng(seed)
    out, bad = [], set()
    for ri, n in enumerate(sizes):
        name = f"20261201_{100000 + 1000 * ri:06d}"
        horizon = float(rng.uniform(21, 23))
        for i in range(int(n)):
            is_bad = bool(rng.random() < bad_share)
            jpg, depth, dots = _picture(rng, horizon, is_bad)
            uid = f"{ri:02x}{i:04x}{int(rng.integers(0, 2 ** 31)):08x}"[:12]
            if is_bad:
                bad.add(uid)
            out.append({"uid": uid, "set": name, "sample_index": i + 1, "jpg": jpg, "png": _png(depth), "dots": dots, "sharp": float(rng.uniform(500, 1500)), "time": 1796120271.0 + i})
    return out, bad


def _entry(p):
    return {"uid": p["uid"], "owner_id": "x", "set": p["set"], "source": "gimble", "sample_index": p["sample_index"], "time_unix": p["time"], "width": W, "height": H, "has_depth": True,
            "depth_pixels": p["dots"], "sharpness": p["sharp"], "quarter_turns_cw": 0, "annotated": False}


def make_zip(path, seed=0, sizes=(60, 50, 44, 40, 36, 32, 30, 26), bad_share=0.25):
    pics, bad = make_pictures(seed, sizes, bad_share)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        for p in pics:
            z.writestr(f"images/{p['uid']}.jpg", p["jpg"])
            z.writestr(f"depth/{p['uid']}.png", p["png"])
        z.writestr("index.json", json.dumps({"format": "gimble-folder-v2", "owner": {"id": "x", "name": "t"}, "classes": [], "images": [_entry(p) for p in pics]}))
    rec = {}
    for p in pics:
        rec[p["set"]] = rec.get(p["set"], 0) + 1
    return {"bad": bad, "recordings": rec}


def make_project(folder, seed=0, sizes=(60, 50, 44, 40, 36, 32, 30, 26), bad_share=0.25):
    pics, bad = make_pictures(seed, sizes, bad_share)
    for sub in ("images/unannotated", "images/annotated", "depth"):
        os.makedirs(os.path.join(folder, *sub.split("/")), exist_ok=True)
    images = {}
    for p in pics:
        key = f"shr_{p['set']}_{p['sample_index']:06d}_{p['uid'][:6]}"
        with open(os.path.join(folder, "images", "unannotated", key + ".jpg"), "wb") as f:
            f.write(p["jpg"])
        with open(os.path.join(folder, "depth", key + ".png"), "wb") as f:
            f.write(p["png"])
        images[key] = dict(_entry(p), uid=p["uid"], source_name=p["set"], session_id=p["set"], set_name=p["set"])
    with open(os.path.join(folder, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"version": 1, "format": "openpara-annotator", "images": images}, f)
    rec = {}
    for p in pics:
        rec[p["set"]] = rec.get(p["set"], 0) + 1
    bad_keys = {f"shr_{p['set']}_{p['sample_index']:06d}_{p['uid'][:6]}" for p in pics if p["uid"] in bad}
    return {"bad": bad_keys, "recordings": rec}
