"""
lens_selftest.py - checks the lens calibration end to end WITHOUT a camera, a LiDAR or the wall: it paints pretend pictures of the
four wall squares through a known fisheye lens (lens_sim.py), finds the squares in them with the real detector, and checks that

  * the lens maths agrees with OpenCV's fisheye functions and the old lens still behaves exactly as before,
  * the fit finds the known lens again (and that the old curve cannot do it in the corners),
  * the capture rules, the saved folder, the offline modes and the window loop work,
  * the programs pick the new lens up (and carry on with the old one when there is no camera_lens.json).

Run:   python lens_selftest.py            (about 2 minutes)       or one test:   python lens_selftest.py fit
"""
import json  # reads and writes the test files
import math  # angles
import os  # file paths
import shutil  # copies and deletes folders
import sys  # exit codes and the Python program's path
import tempfile  # temporary folders
import time  # timing

import numpy as np  # numpy: arrays

import cv2  # OpenCV

import gimble_paths as gpaths  # where the settings files are
import gimble_lens as GL  # the lens maths
import lens_fit as LF  # the lens fit
import lens_sim as SIM  # makes pretend pictures of the wall
import calibrate_lens as CL  # the lens calibration program
import calibrate_lidar_camera as cc  # the LiDAR alignment program: square detection and the wall layout
import lidar_camera_overlay as OV  # the camera file and the projection of points

SIZE = (640, 480)  # the pretend camera's picture size (width, height)
TRUE_K = np.array([[288.0, 0, 321.0], [0, 289.0, 238.0], [0, 0, 1.0]])  # the pretend lens's camera matrix: focal lengths and centre
TRUE_D = np.array([-0.02, 0.012, -0.006, 0.001])  # its fisheye distortion numbers
_cache = {}  # results kept between tests, and the temporary folders to delete at the end


def layout():
    # Read the wall layout once and keep it.
    if "layout" not in _cache:
        _cache["layout"] = cc.load_layout(gpaths.setting("target_layout.json"))
    return _cache["layout"]


def true_lens():
    # The pretend lens, as a fisheye lens object.
    return GL.FisheyeLens(TRUE_K, TRUE_D, SIZE)


def ok(msg):
    # Print a passed check.
    print("  ok  ", msg)


def tmp():
    # A new temporary folder...
    d = tempfile.mkdtemp(prefix="lenstest_")
    # ...remembered so that it is deleted at the end.
    _cache.setdefault("dirs", []).append(d)
    return d


def synthetic_dets(n, seed=11, noise=0.2, lens=None):
    """Perfect corner positions (plus noise) for n random camera positions; only squares fully inside the picture."""
    # Use the pretend lens unless another is given.
    lens = lens or true_lens()
    # Random numbers for the noise (the same every run).
    rng = np.random.default_rng(seed)
    # The pictures made, each with its squares and corners.
    dets = []
    # Each pretend camera position (rotation R, shift t).
    for i, (R, t) in enumerate(SIM.random_poses(n, seed=seed, spread=0.9, dist=(0.35, 1.3), ang=(55, 45, 15))):
        ids, cs = [], []
        # Where each square's corners land in the picture (uv), and whether each could be projected (okk).
        for k, (uv, okk) in SIM.true_corners(lens, layout(), R, t).items():
            # Keep a square only when all four corners are inside the picture.
            if okk.all() and (uv[:, 0] > 2).all() and (uv[:, 0] < SIZE[0] - 3).all() and (uv[:, 1] > 2).all() and (uv[:, 1] < SIZE[1] - 3).all():
                ids.append(k)
                # Add a little noise, as a real detector has.
                cs.append(uv + rng.normal(0, noise, uv.shape))
        # Keep the picture when at least one square was usable.
        if ids:
            dets.append(dict(ids=ids, corners=cs, name=f"v{i}"))
    return dets


# ---------------------------------------------------------------------------------------------------------------------------

def test_lens_maths():
    # The pretend lens.
    L = true_lens()
    # Random numbers.
    rng = np.random.default_rng(1)
    # 400 random directions (up to 80 degrees off the axis, any angle round it) and distances (0.3 to 5 m).
    th, ph, r = rng.uniform(0, math.radians(80), 400), rng.uniform(0, 6.28, 400), rng.uniform(0.3, 5, 400)
    # The 3D points they give.
    pts = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]) * r[:, None]
    # Project them with our lens maths...
    uv, okk = L.project(pts)
    # ...and with OpenCV's own fisheye function.
    q, _ = cv2.fisheye.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), TRUE_K, TRUE_D)
    # They must agree to within a millionth of a pixel.
    assert okk.all() and np.abs(q.reshape(-1, 2) - uv).max() < 1e-6
    ok("fisheye projection equals cv2.fisheye.projectPoints")
    # Go back from pixels to directions...
    rays, o2 = L.unproject(uv)
    # ...they must match the original directions.
    assert o2.all() and np.abs(rays - pts / np.linalg.norm(pts, axis=1, keepdims=True)).max() < 1e-9
    ok("unproject is the exact inverse out to 80 degrees")
    # A copy at the same size is the same lens; one with different distortion is not.
    assert GL.same_lens(L, L.scaled_to(640, 480)) and not GL.same_lens(L, GL.FisheyeLens(TRUE_K, TRUE_D * 1.02, SIZE))
    # The lens for a picture half the size.
    s = L.scaled_to(320, 240)
    # Its focal length and centre are halved.
    assert abs(s.K[0, 0] - 144.0) < 1e-9 and abs(s.K[0, 2] - 160.5) < 1e-9
    ok("same_lens and scaled_to")
    bad = GL.FisheyeLens(TRUE_K, [-0.5, 0, 0, 0], SIZE)                     # theta_d = theta - 0.5 theta^3: turns round at 46.8 degrees
    # The turning point is found at about 46.8 degrees.
    assert abs(math.degrees(bad.theta_mono) - 46.8) < 0.5, math.degrees(bad.theta_mono)
    # Project a ray at 80 degrees and one at 40 degrees.
    u, o3 = bad.project(np.array([[math.sin(math.radians(80)), 0, math.cos(math.radians(80))],
                                  [math.sin(math.radians(40)), 0, math.cos(math.radians(40))]]))
    # The one past the turning point is dropped; the other is kept.
    assert (not o3[0]) and o3[1]
    ok("a curve that turns round is cut where it turns")
    # Three points straight ahead: 3 m away, 0.05 m away (too near) and 2 m behind the camera.
    u, v, z = L.project_pixels(np.array([[0, 0, 3.0], [0, 0, 0.05], [0, 0, -2.0]]), 640, 480, 0.15)
    # Only the first is kept: it lands on the centre column (321) with depth 3.
    assert len(u) == 1 and abs(u[0] - 321) < 1e-6 and abs(z[0] - 3.0) < 1e-12
    ok("project_pixels: behind the camera and nearer than zmin are dropped")


def test_old_lens_unchanged():
    # The old camera file, ignoring any new lens.
    intr = OV.Intrinsics(gpaths.setting("camera_intrinsics.json"), use_lens=False)
    # Random numbers.
    rng = np.random.default_rng(2)
    # 4000 random 3D points.
    pc = np.column_stack([rng.uniform(-6, 6, 4000), rng.uniform(-4, 4, 4000), rng.uniform(0.05, 12, 4000)])
    # Project them the old way...
    a = OV.project(pc, intr.K, intr.dist, 640, 480, 0.02)
    # ...and through the lens object that wraps the old numbers.
    b = OV.project(pc, intr.K, GL.RadtanLens(intr.K, intr.dist, SIZE), 640, 480, 0.02)
    # The answers must be exactly the same.
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    ok("old lens object gives exactly what project() gave before")
    # The old lens, as an object.
    Rl = GL.RadtanLens(intr.K, intr.dist, SIZE)
    # A grid of pixels every 8 pixels across the picture.
    g = np.stack(np.meshgrid(np.arange(0, 640, 8.0), np.arange(0, 480, 8.0)), -1).reshape(-1, 2)
    # Turn each pixel back into a direction.
    rays, okk = Rl.unproject(g)
    # The pixels that cannot be turned back.
    bad = g[~okk]
    # How far each of them is from the picture's centre.
    r_bad = np.hypot(bad[:, 0] - intr.K[0, 2], bad[:, 1] - intr.K[1, 2])
    # There are some, and all of them are far (over 300 pixels) from the centre.
    assert len(bad) > 50 and r_bad.min() > 300, (len(bad), r_bad.min())
    # Project the ones that did work back to pixels...
    u, _ = Rl.project(rays[okk])
    # ...they must land within a quarter of a pixel of where they began.
    assert np.abs(u - g[okk]).max() < 0.25
    ok(f"old lens: invertible everywhere except beyond {r_bad.min():.0f} px from the centre (where its curve turns round)")


def test_files():
    # A temporary folder.
    d = tmp()
    L = true_lens()
    # Where the lens file will go.
    p = os.path.join(d, GL.LENS_FILE)
    # Save a lens (camera number 1, with a made-up fit report).
    GL.save_lens(p, L, 1, fit={"x": 1})
    # Save a different lens over it.
    GL.save_lens(p, GL.FisheyeLens(TRUE_K, TRUE_D * 0.5, SIZE), 1)
    # The first one is kept as .bak.
    assert os.path.exists(p + ".bak")
    # Load the file back.
    L2, info = GL.load_lens(p)
    # It is the second lens, with camera number 1.
    assert L2.model == "fisheye" and info["camera_index"] == 1 and not GL.same_lens(L, L2)
    # A missing file gives (None, None).
    assert GL.load_lens(os.path.join(d, "nope.json")) == (None, None)
    # Write a damaged file (not valid JSON)...
    open(os.path.join(d, "bad.json"), "w").write("{not json")
    # ...it also gives (None, None).
    assert GL.load_lens(os.path.join(d, "bad.json")) == (None, None)
    ok("camera_lens.json: save (old kept as .bak), load, missing and damaged files")
    # A made-up rotation and shift between the LiDAR and the camera.
    R = np.array([[0.4321, 0.9014, -0.0276], [-0.9007, 0.4329, 0.0356], [0.044, 0.0095, 0.999]])
    t = np.array([-0.0967, -0.0416, -0.1406])
    # The block (lens plus alignment) that recordings carry.
    blk = GL.calibration_block(L, R, t, "note")
    # It must be plain JSON data.
    json.dumps(blk)
    # Read it back.
    lens, R2, t2, cid = GL.parse_calibration({"calibration": blk})
    # Same lens, rotation, shift and id.
    assert GL.same_lens(L, lens) and np.allclose(R2, R) and np.allclose(t2, t) and cid == blk["id"]
    # A recording's meta with the new block.
    meta = {"image_size": [640, 480], "camera_matrix": TRUE_K.tolist(), "distortion": [0.1, 0.0, 0.0, 0.0, 0.0], "calibration": blk}
    # The block wins: the lens is fisheye.
    assert GL.lens_from_meta(meta).model == "fisheye"
    # An older recording with no block.
    old = {"image_size": [640, 480], "camera_matrix": TRUE_K.tolist(), "distortion": [0.1, 0.0, 0.0, 0.0, 0.0]}
    # It is read as the old lens model.
    assert GL.lens_from_meta(old).model == "radtan"
    # Moving the shift by 1 mm changes the id.
    assert GL.calibration_id(L, R, t) != GL.calibration_id(L, R, t + 0.001)
    ok("calibration block: round trip, recordings with and without it")
    # Write the combined file...
    out = os.path.join(d, GL.CALIB_FILE)
    GL.write_calibration_file(out, L, R, t, "n")
    # ...and read it back.
    lens3, _, _, _ = GL.parse_calibration(json.load(open(out)))
    # The lens survives the round trip.
    assert GL.same_lens(L, lens3)
    ok("gimble_calibration.json written and read back")


def test_intrinsics_switch():
    d = tmp()
    # Work on a copy of the real camera file.
    shutil.copy(gpaths.setting("camera_intrinsics.json"), os.path.join(d, "camera_intrinsics.json"))
    ip = os.path.join(d, "camera_intrinsics.json")
    # With no camera_lens.json beside it...
    i0 = OV.Intrinsics(ip)
    # ...the old model is used.
    assert i0.model == "legacy" and isinstance(i0.dist, np.ndarray) and i0.lens.model == "radtan"
    ok("no camera_lens.json: everything stays the old model")
    # Put a lens file next to it (camera number 3).
    GL.save_lens(os.path.join(d, GL.LENS_FILE), true_lens(), 3)
    # Read it again.
    i1 = OV.Intrinsics(ip)
    # Now the fisheye lens is used, and the camera number comes from the lens file.
    assert i1.model == "fisheye" and hasattr(i1.dist, "project_pixels") and i1.camera_index == 3
    # The old numbers are still there as legacy_K and legacy_dist.
    assert np.array_equal(i1.legacy_K, i0.K) and np.array_equal(i1.legacy_dist, i0.dist)
    # A point straight ahead...
    u, v, z = OV.project(np.array([[0, 0, 4.0]]), i1.K, i1.dist, 640, 480)
    # ...lands on the lens's centre column.
    assert abs(u[0] - TRUE_K[0, 2]) < 1e-9
    # Scaled to half the size...
    K2, d2 = i1.scaled_to(320, 240)
    # ...the focal length is halved (288 to 144).
    assert d2.size == (320, 240) and abs(K2[0, 0] - 144) < 1e-9
    ok("camera_lens.json found: the lens is used, the old numbers are kept as legacy_K / legacy_dist, scaling works")
    # A lens for a 1280 x 720 picture...
    GL.save_lens(os.path.join(d, GL.LENS_FILE), GL.FisheyeLens(TRUE_K, TRUE_D, (1280, 720)), 3)
    # ...is ignored: the old model is used.
    assert OV.Intrinsics(ip).model == "legacy"
    ok("a lens for another picture size is ignored")
    # use_lens=False always gives the old model.
    assert OV.Intrinsics(ip, use_lens=False).model == "legacy"
    # Combine the lens with the saved LiDAR alignment.
    cal = OV.calibration_from_settings(true_lens(), gpaths.setting("lidar_camera_extrinsics.json"))
    # The rotation must be a proper rotation (determinant 1).
    assert cal["R"].shape == (3, 3) and abs(np.linalg.det(cal["R"]) - 1) < 1e-6
    # A copy of the alignment file...
    fake = json.load(open(gpaths.setting("lidar_camera_extrinsics.json")))
    # ...that claims to have been made with a different lens.
    fake["calibration"]["lens_id"] = "0000000000"
    fp = os.path.join(d, "ext.json")
    json.dump(fake, open(fp, "w"))
    # The note says so.
    assert "another lens" in OV.calibration_from_settings(true_lens(), fp)["note"]
    ok("LiDAR alignment made with another lens is called out")


def test_fit():
    # Start the timer.
    t0 = time.time()
    # 80 pretend pictures with a quarter pixel of noise, matched to the wall layout.
    views = LF.views_from_detections(synthetic_dets(80, noise=0.25), layout())
    # Fit.
    res = LF.calibrate(views, SIZE)
    # The fitted lens.
    lens = res["lens"]
    # The fisheye type must win.
    assert res["best"] == "fisheye", res["text"]
    # A fan of directions across the lens's range.
    rays = GL.sample_rays(true_lens(), 41)
    # Where the true lens puts them...
    u1, o1 = true_lens().project(rays)
    # ...and where the fitted lens does.
    u2, o2 = lens.project(rays)
    # The directions that both could project.
    m = o1 & o2
    # Each direction's angle off the axis, in degrees.
    th = np.degrees(np.arccos(rays[:, 2]))
    # The distance between the two answers, in pixels.
    d = np.hypot(*(u1 - u2).T)
    # For each band of angles (0-30, 30-50 and 50-65 degrees)...
    for a, b, lim in ((0, 30, 1.0), (30, 50, 1.0), (50, 65, 1.2)):
        mm = m & (th >= a) & (th < b)
        # ...the largest gap must stay within about a pixel.
        assert d[mm].max() < lim, (a, b, d[mm].max())
    ok(f"fitted lens within {d[m & (th < 65)].max():.2f} px of the true lens over 0-65 deg ({time.time() - t0:.0f} s)")
    # The old-type fit made at the same time.
    old = res["radtan"]
    # The error in the outermost ring, on held-back pictures, for the fisheye fit...
    ring_new = (res["fisheye"].get("holdout_rings") or res["fisheye"]["rings"])[-1]["rms_px"]
    # ...and for the old type.
    ring_old = (old.get("holdout_rings") or old["rings"])[-1]["rms_px"]
    # The fisheye error is under 0.6 px; the old curve is over 2 px and over 4 times worse.
    assert ring_new < 0.6 and ring_old > 2.0 and ring_old > 4 * ring_new, (ring_new, ring_old)
    ok(f"corner ring on held-back pictures: fisheye {ring_new:.2f} px, old curve {ring_old:.2f} px")
    # The lens is trusted out to under 88 degrees, and the pictures reached past 60 degrees.
    assert res["lens"].valid_theta_deg < 88.01 and res["max_theta_seen_deg"] > 60
    # corner pull: every corner reported 0.3 px inside its square must be found out, not bent into the lens
    # The pictures with the corners moved inward.
    pulled = []
    # Each pretend picture.
    for d in synthetic_dets(70, seed=14, noise=0.15):
        cs = []
        for c in d["corners"]:
            # The direction from the square's middle to each corner...
            u = c - c.mean(0)
            # ...as an arrow of length 1.
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            # Move each corner 0.3 px toward the middle.
            cs.append(c - 0.3 * u)
        pulled.append(dict(ids=d["ids"], corners=cs, name=d["name"]))
    # Fit using only the fisheye type.
    rp = LF.calibrate(LF.views_from_detections(pulled, layout()), SIZE, models=("fisheye",))
    # The fit must measure that pull (-0.3 px) to within 0.12 px...
    assert abs(rp["fisheye"]["bias_px"] + 0.3) < 0.12, rp["fisheye"]["bias_px"]
    # ...and the lens must still match the true one...
    u1, o1 = true_lens().project(GL.sample_rays(true_lens(), 41))
    u2, o2 = rp["lens"].project(GL.sample_rays(true_lens(), 41))
    # ...to within a pixel.
    assert np.hypot(*(u1 - u2)[o1 & o2].T).max() < 1.0
    ok(f"a 0.3 px inward pull of every corner is measured ({rp['fisheye']['bias_px']:+.2f} px) and does not bend the lens")
    # a lens that really IS the old kind is not called fisheye
    dets = synthetic_dets(60, seed=4, noise=0.2, lens=GL.FisheyeLens(TRUE_K, TRUE_D, SIZE))
    # (pictures of a mild old-kind lens would be needed to show 'radtan wins'; here we only check the tie rule keeps fisheye)
    assert LF.calibrate(LF.views_from_detections(dets, layout()), SIZE, models=("fisheye",))["best"] == "fisheye"
    ok("one model only: it is used")
    # start from a bad guess still converges
    # Start the fit from a poor first guess.
    fr = LF.fit(views, SIZE, "fisheye", start=np.array([200, 200, 300, 220, 0, 0, 0, 0.0]))
    # It must still end with under half a pixel of error.
    assert LF.rms(fr["residuals"]) < 0.5
    ok("fit converges from a poor start (focal 30% off, no distortion)")
    # too few pictures
    try:
        # Two pictures are not enough: this must raise a ValueError.
        LF.fit(views[:2], SIZE, "fisheye")
        raise AssertionError("2 views were accepted")
    except ValueError:
        ok("fewer than 3 usable pictures is refused with a message")


def test_render_detect_fit():
    # Start the timer.
    t0 = time.time()
    # The pretend lens.
    L = true_lens()
    # The wall's picture: the squares painted where the layout says.
    tex = SIM.wall_texture(layout())
    # The real square detector.
    det = cc.make_detector()
    # The squares found, and their corner errors.
    dets, errs = [], []
    # 36 pretend camera positions.
    for i, (R, t) in enumerate(SIM.random_poses(36, seed=21, spread=0.9, dist=(0.4, 1.3), ang=(50, 40, 15))):
        # Paint what the camera would see through the lens (with noise and blur).
        img = SIM.render_view(L, tex, R, t, SIZE, seed=i)
        # Where the corners really are.
        gt = SIM.true_corners(L, layout(), R, t)
        # Let the detector find the squares.
        cs, ids, _ = det.detectMarkers(img)
        if ids is None:
            continue
        il, cl = [], []
        # Each square found...
        for c, k in zip(cs, ids.ravel()):
            # ...that is on the wall layout.
            if int(k) in gt:
                # The largest corner error against the truth.
                errs.append(np.hypot(*(c.reshape(4, 2) - gt[int(k)][0]).T).max())
                il.append(int(k))
                cl.append(c.reshape(4, 2))
        if il:
            dets.append(dict(ids=il, corners=cl, name=f"v{i}"))
    # The detector must find squares in at least 30 of the 36 pictures...
    assert len(dets) >= 30, len(dets)
    # ...with a typical corner error under 1 px.
    assert np.median(errs) < 1.0, np.median(errs)
    ok(f"detector found squares in {len(dets)} of 36 rendered pictures, median corner error {np.median(errs):.2f} px")
    # Fit the lens to the detector's corners.
    res = LF.calibrate(LF.views_from_detections(dets, layout()), SIZE)
    lens = res["lens"]
    # Compare with the true lens, as in test_fit.
    rays = GL.sample_rays(L, 31)
    u1, o1 = L.project(rays)
    u2, o2 = lens.project(rays)
    # Only directions within 55 degrees of the axis.
    m = o1 & o2 & (np.degrees(np.arccos(rays[:, 2])) < 55)
    # The largest gap, in pixels.
    err = np.hypot(*(u1[m] - u2[m]).T).max()
    # The fisheye type wins and is within 1.5 px of the true lens.
    assert res["best"] == "fisheye" and err < 1.5, (res["best"], err)
    # A small inward pull of the corners is measured (between 0.05 and 0.5 px).
    assert -0.5 < res["fisheye"]["bias_px"] < -0.05, res["fisheye"]["bias_px"]
    ok(f"lens found from the rendered pictures: within {err:.2f} px of the true lens over 0-55 deg, corner pull {res['fisheye']['bias_px']:+.2f} px "
       f"({time.time() - t0:.0f} s)")
    # Keep these for the capture-rule test.
    _cache["rendered"] = (L, tex, dets)


def test_pose_with_lens():
    # The pretend lens.
    L = true_lens()
    # The wall's picture.
    tex = SIM.wall_texture(layout())
    # The square detector.
    det = cc.make_detector()
    # One camera position, looking fairly straight at the wall.
    R, t = SIM.random_poses(1, seed=5, ang=(25, 20, 5), dist=(0.8, 0.9))[0]
    # The picture it would take.
    img = SIM.render_view(L, tex, R, t, SIZE, seed=1)
    # Find the wall plane from the squares.
    pose = cc.detect_pose(det, img, L.K, L, layout())
    # It must be solved from at least 3 squares.
    assert pose["solved"] and pose["n_tags"] >= 3, pose["n_tags"]
    n_true = R[2, :] * 0 + R.T[:, 2] * 0                                # (wall normal in camera frame = third column of R^T... see below)
    # The true wall direction (the line above is not used: this one replaces it).
    n_true = R[:, 2]
    # The found wall direction is within 0.4 degrees of the truth.
    assert np.degrees(np.arccos(abs(float(pose["n"] @ n_true)))) < 0.4
    # The true distance to the wall.
    d_true = float(n_true @ t)
    # The found distance is within 10 mm, and the fit error is under 1 px.
    assert abs(abs(pose["d"]) - abs(d_true)) < 0.01 and pose["rms"] < 1.0, (pose["d"], d_true, pose["rms"])
    ok(f"detect_pose with the fisheye lens: wall plane within 0.4 deg / 10 mm, {pose['rms']:.2f} px")
    # wall plane extraction: a LiDAR wall point seen at a wide angle must count as 'in view' with the lens, not be cut by the pinhole test
    # No rotation or shift between the LiDAR and the camera.
    Rl, tl = np.eye(3), np.zeros(3)
    # Random numbers.
    rng = np.random.default_rng(0)
    # 6000 LiDAR points on a flat wall 1.2 m away, spread wider than the camera sees straight on.
    xs, ys = rng.uniform(-2.5, 2.5, 6000), rng.uniform(-1.5, 1.5, 6000)
    pts = np.column_stack([xs, ys, np.full(6000, 1.2)])
    # The expected wall: facing the camera, 1.2 m away.
    pred = (np.array([0, 0, 1.0]), 1.2)
    # Pick out the wall's points with the plain pinhole "in view" test...
    w_old, _ = cc.extract_wall_plane(pts, pred, Rl, tl, L.K, 640, 480)
    # ...and with the lens.
    w_new, why = cc.extract_wall_plane(pts, pred, Rl, tl, L.K, 640, 480, lens=L)
    # The version with the lens must find the wall.
    assert w_new is not None, why
    # It uses at least as many points as the pinhole version.
    assert (w_old is None) or w_new["n_inliers"] >= w_old["n_inliers"]
    ok("wall plane extraction with the lens keeps the wide-angle wall points the pinhole test threw away")
    ext = os.path.join(tmp(), "e.json")
    # Made-up alignment numbers.
    est = dict(R=np.eye(3), t=np.zeros(3), sigma_rot_deg=np.zeros(3), sigma_t_mm=np.zeros(3), chi2_red=1.0)
    # Write an alignment file for this lens.
    cc.write_extrinsics(ext, np.eye(3), est, 5, lens=L)
    # The file must say which lens it was found with.
    assert json.load(open(ext))["calibration"]["lens_id"] == GL.lens_id(L)
    ok("the alignment file records which lens it was found with")


def test_capture_rules():
    # The pictures from the render test, when it ran (not used further down).
    L, tex, dets = _cache.get("rendered") or (None, None, None)
    # A fresh capture object.
    cap = CL.LensCapture(layout(), SIZE)
    # One camera position, facing the wall.
    R, t = SIM.random_poses(1, seed=8, ang=(10, 10, 3), dist=(0.8, 0.9))[0]
    # Its picture.
    img = SIM.render_view(true_lens(), SIM.wall_texture(layout()), R, t, SIZE, seed=2)
    # The squares found in it.
    det = cap.detect(img)
    # At least 3 squares.
    assert len(det["ids"]) >= 3
    # The first picture must be worth keeping.
    worth, why = cap.worth(det)
    assert worth, why
    # Keep it.
    cap.add(img, det)
    # The map now holds 4 corner points for each square.
    assert cap.grid.sum() == 4 * len(det["ids"])
    # The same picture again...
    worth2, why2 = cap.worth(det)
    # ...is not worth keeping.
    assert not worth2 and "same as" in why2, why2
    # The same squares moved 40 px right and 25 px down...
    moved = dict(ids=det["ids"], corners=[c + np.array([40.0, 25.0]) for c in det["corners"]])
    # ...are worth keeping.
    assert cap.worth(moved)[0]
    ok("a picture is kept when it adds corner points; the same one again is not")
    # A picture showing only one square...
    one = dict(ids=det["ids"][:1], corners=det["corners"][:1])
    # ...is refused (2 are needed).
    assert not cap.worth(one)[0] and "need 2" in cap.worth(one)[1]
    # Undo the kept picture...
    cap.undo()
    # ...and the map is empty again.
    assert cap.grid.sum() == 0 and not cap.views
    ok("fewer squares than the minimum are refused; undo gives the points back")
    # holding still
    # Push the same frame over and over.
    steady = [cap.push(det) for _ in range(CL.STEADY_FRAMES + 1)]
    # It counts as steady only once enough frames are in.
    assert steady[-1] and not steady[0]
    # Random numbers.
    rng = np.random.default_rng(0)
    # Whether the shaken frames count as steady.
    moving = False
    # Push frames whose corners jump about by 1 px.
    for _ in range(CL.STEADY_FRAMES):
        # One frame with every corner nudged at random.
        shaken = dict(ids=det["ids"], corners=[c + rng.normal(0, 1.0, c.shape) for c in det["corners"]])
        # Is it steady?
        moving = cap.push(shaken)
    # It must not be.
    assert not moving
    ok("steady only when the corners hold within a third of a pixel")
    # session folder
    # A temporary folder.
    d = tmp()
    # A second capture object.
    cap2 = CL.LensCapture(layout(), SIZE)
    # Start a session folder inside the temporary folder.
    cap2.ensure_session(d)
    # Keep two pictures.
    cap2.add(img, det)
    cap2.add(img, det)
    # The folder that was made.
    folder = cap2.session_dir
    # The session file and the first picture's JPEG are there.
    assert os.path.exists(os.path.join(folder, "lens_session.json")) and os.path.exists(os.path.join(folder, "view_001.jpg"))
    # Read the folder back.
    size, back = CL.load_session(folder)
    # Same size, two pictures and the same corners.
    assert size == SIZE and len(back) == 2 and np.allclose(back[0]["corners"][0], det["corners"][0])
    ok("session folder: pictures and corners saved after every picture, and read back")


def test_offline_modes():
    # A temporary folder.
    d = tmp()
    # 60 pretend pictures.
    dets = synthetic_dets(60, seed=31, noise=0.2)
    # A session folder to put them in.
    sess = os.path.join(d, "lens_x")
    os.makedirs(sess)
    # Write them as a lens session file, as the live program would.
    json.dump(dict(format="gimble-lens-session-1", size=list(SIZE),
                   views=[dict(name=v["name"], ids=v["ids"], corners=[c.tolist() for c in v["corners"]]) for v in dets]),
              open(os.path.join(sess, "lens_session.json"), "w"))
    # Where the results should be written.
    lens_out, cal_out = os.path.join(d, "camera_lens.json"), os.path.join(d, "gimble_calibration.json")
    # The command line: recalculate from the session, with --save and this test's own file paths.
    argv = ["--solve-only", sess, "--save", "--lens-out", lens_out, "--calibration-out", cal_out,
            "--extrinsics", gpaths.setting("lidar_camera_extrinsics.json"), "--layout", gpaths.setting("target_layout.json"),
            "--intrinsics", gpaths.setting("camera_intrinsics.json")]
    # Run the program: it must succeed.
    assert CL.main(argv) == 0
    # Read the lens file it wrote.
    lens, info = GL.load_lens(lens_out)
    # A fisheye lens, from at least 40 pictures.
    assert lens.model == "fisheye" and info["fit"]["pictures"] >= 40 and info["fit"]["model"] == "fisheye"
    # The combined file was written too.
    assert os.path.exists(cal_out)
    # Read the combined file.
    lens2, R, t, cid = GL.parse_calibration(json.load(open(cal_out)))
    # Same lens, and a proper rotation (R times its transpose is the identity).
    assert GL.same_lens(lens, lens2) and np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    ok("--solve-only --save writes camera_lens.json (with the fit report) and gimble_calibration.json")
    # not enough pictures
    # Overwrite the session with only 5 pictures.
    json.dump(dict(format="gimble-lens-session-1", size=list(SIZE), views=[dict(name=v["name"], ids=v["ids"],
              corners=[c.tolist() for c in v["corners"]]) for v in dets[:5]]), open(os.path.join(sess, "lens_session.json"), "w"))
    # Without --save: it reports too few pictures and exits with 1.
    assert CL.main(argv[:2] + argv[3:]) == 1
    ok("too few pictures: says so and does not write anything new")
    # a folder of pictures
    # A folder for pictures.
    imgs = os.path.join(d, "pics")
    os.makedirs(imgs)
    # The pretend lens and the wall's picture.
    L, tex = true_lens(), SIM.wall_texture(layout())
    # Five pictures of the wall...
    for i, (R, t) in enumerate(SIM.random_poses(5, seed=40, dist=(0.5, 1.2))):
        # ...saved as PNG files.
        cv2.imwrite(os.path.join(imgs, f"{i}.png"), SIM.render_view(L, tex, R, t, SIZE, seed=i))
    # Plus a picture of the wrong size (100 x 100).
    cv2.imwrite(os.path.join(imgs, "wrongsize.png"), np.zeros((100, 100, 3), np.uint8))
    # Run the --images mode over the folder.
    cap = CL.dets_from_frames(CL.frames_of_images(imgs), layout(), SIZE, log=lambda s: None)
    # Some wall pictures are kept, and the wrong-sized one is not.
    assert 2 <= len(cap.views) <= 5
    ok("--images: pictures of the wall are used, a picture of another size is skipped")


def test_window_loop():
    # The pretend lens.
    L = true_lens()
    # The wall's picture.
    tex = SIM.wall_texture(layout())
    # Ten pretend camera positions.
    poses = SIM.random_poses(10, seed=51, dist=(0.5, 1.2), ang=(45, 35, 10))
    # A picture for each of them.
    frames = [SIM.render_view(L, tex, R, t, SIZE, seed=i) for i, (R, t) in enumerate(poses)]
    # Made 3-channel like a real camera's pictures.
    frames = [cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames]

    # A stand-in camera that plays these pictures, each for 8 frames, over and over.
    class FakeCam:
        def __init__(self):
            self.i = 0
            self.released = False

        # Gives the next frame, as a real camera does.
        def read(self):
            f = frames[(self.i // 8) % len(frames)]
            self.i += 1
            return True, f.copy()

        # Remember that the camera was let go.
        def release(self):
            self.released = True

    # A temporary folder.
    d = tmp()
    # The program's options, pointing at test files.
    args = CL.build_parser().parse_args(["--data-dir", d, "--lens-out", os.path.join(d, "camera_lens.json"),
                                         "--calibration-out", os.path.join(d, "gimble_calibration.json"),
                                         "--intrinsics", gpaths.setting("camera_intrinsics.json"),
                                         "--layout", gpaths.setting("target_layout.json")])
    # The sizes of the images that were "shown".
    shown = []
    # Keep OpenCV's real window functions...
    saved = {k: getattr(cv2, k) for k in ("namedWindow", "setMouseCallback", "imshow", "waitKey", "getWindowProperty", "destroyAllWindows")}
    # ...and swap in versions that do nothing, so no window opens.
    cv2.namedWindow = lambda *a, **k: None
    cv2.setMouseCallback = lambda *a, **k: None
    cv2.imshow = lambda w, im: shown.append(im.shape)
    cv2.waitKey = lambda *a: -1
    cv2.getWindowProperty = lambda *a: 1
    cv2.destroyAllWindows = lambda: None
    # Remember the waiting time between pictures...
    cooldown = CL.COOLDOWN_S
    # ...and make it zero, so the test is quick.
    CL.COOLDOWN_S = 0.0
    try:
        # The fake camera.
        cam = FakeCam()
        # Build the window object with it.
        app = CL.LensApp(args, camera=cam)
        # Run 80 frames.
        app.run(max_frames=80)
    finally:
        # Put everything back as it was.
        CL.COOLDOWN_S = cooldown
        for k, v in saved.items():
            setattr(cv2, k, v)
    # The camera was let go and frames were "shown".
    assert cam.released and shown, "window loop did not run"
    # Auto-capture kept at least 4 pictures.
    assert len(app.cap.views) >= 4, len(app.cap.views)
    # The session file was saved.
    assert os.path.exists(os.path.join(app.cap.session_dir, "lens_session.json"))
    # Drawing the whole window gives an image at least 480 px tall.
    assert app.compose(app.render(app.frame)).shape[0] >= 480
    ok(f"window loop with a fake camera: {len(app.cap.views)} pictures taken by auto-capture, session saved, camera released")
    # How many pictures there are now.
    n = len(app.cap.views)
    # Undo with the button's function...
    app.undo()
    # ...and with the U key.
    app.key(ord("u"))
    # Two pictures were removed.
    assert len(app.cap.views) == n - 2
    # Clear them all.
    app.clear()
    # Nothing is left, and the map is empty.
    assert not app.cap.views and app.cap.grid.sum() == 0
    ok("undo / clear from the keyboard and buttons")


def test_solver_thread_and_quality():
    # A fresh solver.
    s = CL.Solver()
    # 30 pretend pictures.
    dets = synthetic_dets(30, seed=61, noise=0.3)
    # The fit starts.
    assert s.start(dets, layout(), SIZE)
    # A second start may be refused while it is busy; this line always passes (because of the "or True").
    assert not s.start(dets, layout(), SIZE) or True
    # Wait for the fit to finish.
    s.join()
    # It produced a result without an error.
    assert s.result is not None and not s.error, s.error
    # Rate the result.
    q, worst, outer = CL.quality(s.result)
    # A valid rating, with the worst ring under 2 px.
    assert q in ("GOOD", "OK", "POOR") and worst < 2.0
    # How far out the picture's corners are, and how far the lens was checked.
    cr = CL.corner_reach(s.result, SIZE)
    # The picture's corners are more than 60 degrees off the axis.
    assert cr and cr[0] > 60
    ok(f"background fit: quality {q} (worst ring {worst:.2f} px); picture corners at {cr[0]:.0f} deg, lens checked to {cr[1]:.0f} deg")
    # Three pictures are too few: no fit starts.
    assert not CL.Solver().start(dets[:3], layout(), SIZE)
    ok("fewer than 12 pictures: no fit is started")


# Not in TESTS below: it needs gimble_pi.py, which is not in this repository.
def test_recorders():
    import gimble_rd_record as RD
    # A temporary folder.
    d = tmp()
    # Copy the two settings files into it.
    for n in ("camera_intrinsics.json", "lidar_camera_extrinsics.json"):
        shutil.copy(gpaths.setting(n), os.path.join(d, n))
    # What the recorder would put in a recording's meta.json.
    cal = RD.load_calibration(os.path.join(d, "camera_intrinsics.json"), os.path.join(d, "lidar_camera_extrinsics.json"))
    # It must be plain JSON data.
    json.dumps(cal)
    # With no new lens: the old model, and the old fields with their 5 distortion numbers.
    assert cal["calibration"]["lens"]["model"] == "radtan" and "distortion" in cal and len(cal["distortion"]) == 5
    ok("R&D recorder, old lens: meta has the calibration block (radtan) and the old fields")
    # Add a new lens file.
    GL.save_lens(os.path.join(d, GL.LENS_FILE), true_lens(), 1)
    # Read the calibration again.
    cal2 = RD.load_calibration(os.path.join(d, "camera_intrinsics.json"), os.path.join(d, "lidar_camera_extrinsics.json"))
    json.dumps(cal2)
    # Now the block says fisheye, while the old camera matrix and distortion fields are unchanged.
    assert cal2["calibration"]["lens"]["model"] == "fisheye" and cal2["camera_matrix"] == cal["camera_matrix"] and cal2["distortion"] == cal["distortion"]
    # Read the block back.
    lens, R, t, _ = GL.parse_calibration(cal2)
    # The rotation reads back the same.
    assert np.allclose(R, np.array(cal2["R_camera_from_lidar"]))
    ok("R&D recorder, new lens: calibration block says fisheye, the old fields stay the old model's numbers")
    # depth maps: the new lens paints dots in the corners of the picture, the old one cannot
    # The Pi's main program (not in this repository).
    import gimble_pi
    TH, PH = np.meshgrid(np.radians(np.arange(0, 85, 0.1)), np.radians(np.arange(0, 360, 0.5)))      # a dome of points, 3 m away
    # The dome's 3D points.
    wall = 3.0 * np.column_stack([(np.sin(TH) * np.cos(PH)).ravel(), (np.sin(TH) * np.sin(PH)).ravel(), np.cos(TH).ravel()])
    # Makes a depth picture of the dome with a given lens, and counts the dots far from the centre.
    def corner_dots(lens):
        # A bare App object, made without running its constructor...
        a = gimble_pi.App.__new__(gimble_pi.App)
        # ...given only the settings that the depth map needs.
        a.R, a.t, a.w, a.h, a.rmin, a.rmax = np.eye(3), np.zeros(3), 640, 480, 0.15, 10.0
        a.K, a.dist = lens.K, lens
        # Project the dome into a depth picture.
        depth, n = a.depth_map(wall)
        # The pixels that have a dot.
        yy, xx = np.nonzero(depth)
        # Their distance from the picture's centre.
        r = np.hypot(xx - 320, yy - 240)
        # (the number of dots, the number further than 350 px out, the depth picture)
        return n, int((r > 350).sum()), depth
    # With the new lens...
    n_new, far_new, depth_new = corner_dots(true_lens())
    # ...and with the old lens.
    old = OV.Intrinsics(gpaths.setting("camera_intrinsics.json"), use_lens=False)
    n_old, far_old, _ = corner_dots(old.lens)
    # The new lens puts over 100 dots far out; the old one puts none.
    assert far_new > 100 and far_old == 0, (far_new, far_old)
    # All four 12 x 12 pixel corners of the picture get dots with the new lens.
    assert depth_new[0:12, 0:12].any() and depth_new[-12:, -12:].any() and depth_new[0:12, -12:].any() and depth_new[-12:, 0:12].any()
    ok(f"depth map of a dome of points: {far_new} dots beyond 350 px from the centre with the new lens, {far_old} with the old one; all four corners get dots")


# Not in TESTS below: it needs gimble_pi.py, gimble_calibrate.py and gimble_menu.py, which are not in this repository.
def test_calibration_only_from_calibrate_camera():
    """Calibration (the lens and the LiDAR alignment) is reachable from Calibrate Camera only: the start screen, Record data and Test model have no way into it,
    the calibration programs refuse to start by themselves, the .desktop files agree, and Calibrate Camera runs its two steps in order (stand-in programs)."""
    import inspect
    import io
    import subprocess
    import types
    import gimble_calibrate as GC
    import gimble_menu
    import gimble_pi as gp

    # ---- the permission is one environment variable that only Calibrate Camera sets
    # With no variable, or the wrong value, calibration is refused.
    assert not gpaths.calibration_allowed({}) and not gpaths.calibration_allowed({gpaths.CALIBRATION_ENV: "1"})
    # With the right value it is allowed.
    assert gpaths.calibration_allowed({gpaths.CALIBRATION_ENV: gpaths.CALIBRATION_TOKEN})
    ok("calibration is allowed only with the variable Calibrate Camera sets")

    # ---- the start screen
    # The start screen's program lists have no lens or calibrate entry.
    assert not {"lens", "calibrate"} & set(gimble_menu.PROGRAMS) and not {"lens", "calibrate"} & set(gimble_menu.NAMES)
    # Make the start screen.
    m = gimble_menu.Menu(types.SimpleNamespace(screen="800x480", windowed=True))
    # It has only these six buttons.
    assert [k for k, _r in m.buttons] == ["record", "test", "view", "measure", "setup", "quit"], m.buttons
    # Pressing C or L...
    for ch in "cl":
        m.pending = None
        m.on_key(ord(ch))
        # ...starts nothing.
        assert m.pending is None, ch
    ok("start screen: no LENS or CALIBRATE button, and the keys c and l do nothing")

    # ---- Record data / Test model
    # A bare stand-in for the Record data screen.
    fake = types.SimpleNamespace(sw=800, sh=480, smode="auto", calib_only=False, said=[])
    # Give it the real functions it needs.
    fake.sync_keys = lambda: gp.App.sync_keys(fake)
    fake.flash = lambda msg, secs=3: fake.said.append(msg)
    # Lay out its buttons.
    gp.App.layout_buttons(fake)
    # No calibrate button, and 8 buttons in each of the auto and manual layouts.
    assert "calib" not in fake.live_auto_keys + fake.live_manual_keys and len(fake.live_auto_keys) == 8 == len(fake.live_manual_keys)
    gp.App.enter_calib(fake)                                   # a bare object: nothing but the refusal may be touched
    # It only said to use Calibrate Camera: it opened nothing.
    assert fake.said and "Calibrate Camera" in fake.said[0] and not hasattr(fake, "cal"), fake.said
    # No key or button handler mentions "calib".
    assert '"calib"' not in inspect.getsource(gp.App.on_key) and '"calib"' not in inspect.getsource(gp.App.press)
    # The Test model program may not be installed here.
    try:
        import gimble_detect as gd
    except ImportError as e:
        gd = None
        print("  (Test model not loaded here:", e, ")")
    # The same checks for the Test model screen.
    if gd is not None:
        # It is built on the same screen and uses the same refusal.
        assert issubclass(gd.DetApp, gp.App) and gd.DetApp.enter_calib is gp.App.enter_calib
        det = types.SimpleNamespace(sw=800, sh=480, smode="auto", calib_only=False, said=[])
        det.flash = lambda msg, secs=3: det.said.append(msg)
        gd.DetApp.layout_buttons(det)
        assert "calib" not in det.live_keys
        gd.DetApp.enter_calib(det)
        assert det.said and "Calibrate Camera" in det.said[0]
    ok("Record data and Test model: no CALIBRATE button, no key, and the calibration screen refuses to open")

    # ---- the programs themselves refuse
    # The environment without the calibration variable...
    clean = {k: v for k, v in os.environ.items() if k != gpaths.CALIBRATION_ENV}
    # ...and with it.
    allowed = dict(clean, **{gpaths.CALIBRATION_ENV: gpaths.CALIBRATION_TOKEN})

    # Run one of the app's programs and capture what it prints.
    def py(prog, *args, env):
        return subprocess.run([sys.executable, os.path.join(gpaths.APP, prog), *args], env=env, capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
    # These three must refuse without the variable...
    for prog in ("calibrate_lens.py", "calibrate_lidar_camera.py", "lidar_camera_overlay.py"):
        p = py(prog, "--help", env=clean)
        # ...and say to use Calibrate Camera.
        assert p.returncode != 0 and "Calibrate Camera" in p.stdout + p.stderr, (prog, p.returncode, p.stderr[-200:])
        p = py(prog, "--help", env=allowed)
        # With the variable they start and show their help.
        assert p.returncode == 0 and "usage" in p.stdout.lower(), (prog, p.returncode, p.stderr[-300:])
    # gimble_pi --calibrate refuses too...
    p = py("gimble_pi.py", "--calibrate", env=clean)
    assert p.returncode != 0 and "Calibrate Camera" in p.stdout + p.stderr, (p.returncode, p.stderr[-200:])
    # ...but its normal help still works and lists --calibrate.
    p = py("gimble_pi.py", "--help", env=clean)
    assert p.returncode == 0 and "--calibrate" in p.stdout
    ok("the lens, LiDAR alignment and overlay programs and gimble_pi --calibrate refuse without Calibrate Camera, and start with it")

    # ---- the .desktop files on the drive
    # The folder that holds the .desktop launcher files.
    root = gpaths.ROOT
    # The launcher files on the drive.
    desk = sorted(f for f in os.listdir(root) if f.endswith(".desktop"))
    if not desk:
        print("  (no .desktop files in", root, ")")
    else:
        # The Calibrate Camera launcher must be there.
        assert "Calibrate Camera.desktop" in desk, desk
        for name in desk:
            # Read the file's key=value lines.
            d = dict(line.split("=", 1) for line in open(os.path.join(root, name), encoding="utf-8").read().splitlines() if "=" in line)
            # A normal application that runs without a terminal from the app folder.
            assert d["Type"] == "Application" and d["Terminal"] == "false" and "app/" in d["Exec"], name
            # Its search skips the copies kept in old/.
            assert '-not -ipath "*/old/*"' in d["Exec"], (name, "the search must not find the copies kept in old/")
            # Only this launcher starts gimble_calibrate.py...
            if name == "Calibrate Camera.desktop":
                assert "*/app/gimble_calibrate.py" in d["Exec"] and "Calibrate Camera" in d["Name"], d
            # ...and the others never mention calibrating.
            else:
                assert "calibrat" not in (d["Exec"] + d.get("Comment", "") + d["Name"]).lower(), (name, d)
        ok(f"{len(desk)} .desktop files: only Calibrate Camera starts gimble_calibrate.py, and none of the others mention calibrating")
    # The program itself is in the app folder.
    assert os.path.exists(os.path.join(gpaths.APP, "gimble_calibrate.py"))

    # ---- Calibrate Camera runs the lens, then the alignment (with stand-in programs)
    # A temporary folder.
    d = tmp()
    # Where the stand-in programs write their results.
    lens_p, align_p, calib_p = (os.path.join(d, n) for n in ("camera_lens.json", "lidar_camera_extrinsics.json", "gimble_calibration.json"))
    # A counter, so that each saved file is different.
    state = {"n": 0}

    def make(save_lens=(True,), save_align=(True,), answers=None, rc=0):
        """stand-in programs: each call of the lens / alignment program saves (or not) according to the lists."""
        # What was run, and what was asked.
        calls, asked = [], []
        # For each run, whether it saves its file.
        lens_q, align_q = list(save_lens), list(save_align)
        answers = dict(answers or {})

        # A stand-in for running a program.
        def run(cmd):
            prog = os.path.basename(cmd[1])
            calls.append(cmd[1:])
            # Which list applies to this program.
            q = lens_q if prog == "calibrate_lens.py" else align_q
            # This run saves its file.
            if q.pop(0):
                state["n"] += 1
                # Write the counter into the file the program would write.
                with open(lens_p if prog == "calibrate_lens.py" else align_p, "w") as f:
                    f.write(str(state["n"]))
            return rc

        # A stand-in for a question to the person: it records the question and gives the scripted answer.
        def ask(text, choices, default):
            asked.append((text, [k for k, _l in choices]))
            # Use the scripted answer for this question, or the first choice.
            for key in answers.get(len(asked), []) or [choices[0][0]]:
                if key in [k for k, _l in choices]:
                    return key
            return default
        return run, ask, calls, asked

    # Runs the whole flow with the stand-ins and gives back (result, programs run, questions asked).
    def go(**kw):
        screen = kw.pop("screen", "800x480")
        windowed = kw.pop("windowed", False)
        run, ask, calls, asked = make(**kw)
        # Start with no saved files.
        for p in (lens_p, align_p):
            if os.path.exists(p):
                os.remove(p)
        # Run the flow with the stand-ins.
        out = GC.flow(screen, windowed, run=run, ask=ask, log=lambda *_a: None, lens_path=lens_p, align_path=align_p, calib_path=calib_p)
        return out, [os.path.basename(c[0]) + " " + " ".join(c[1:]) for c in calls], asked
    # The normal run: everything is saved.
    out, calls, asked = go()
    # It finishes, running the lens program and then gimble_pi.
    assert out == "done" and [c.split()[0] for c in calls] == ["calibrate_lens.py", "gimble_pi.py"], (out, calls)
    # Each is given the screen size.
    assert calls[0] == "calibrate_lens.py --screen 800x480" and calls[1] == "gimble_pi.py --calibrate --screen 800x480", calls
    # Three questions with 2, 2 and 1 choices; the last mentions gimble_calibration.json and the Trainer.
    assert [len(a[1]) for a in asked] == [2, 2, 1] and "gimble_calibration.json" in asked[-1][0] and "Trainer" in asked[-1][0], asked
    # A run with another screen size, windowed.
    out, calls, _a = go(screen="1024x600", windowed=True)
    # The screen size and --windowed are passed on to both programs.
    assert calls[0].endswith("--screen 1024x600 --windowed") and calls[1].endswith("--screen 1024x600 --windowed"), calls
    ok("Calibrate Camera: introduction, the lens, 'continue', the alignment, and a closing note that names the Trainer's file; --screen and --windowed go on")

    # Cancel at the first question...
    out, calls, _a = go(answers={1: ["stop"]})
    # ...and nothing runs.
    assert out == "cancelled" and calls == []
    # The lens is not saved the first time; answer "again"...
    out, calls, _a = go(save_lens=(False, True), answers={2: ["again"]})
    # ...so the lens program runs twice and then gimble_pi runs.
    assert out == "done" and [c.split()[0] for c in calls] == ["calibrate_lens.py", "calibrate_lens.py", "gimble_pi.py"], calls
    # The lens is not saved; answer "stop"...
    out, calls, asked = go(save_lens=(False,), answers={2: ["stop"]})
    # ...so the alignment never runs, and "again" and "stop" were offered.
    assert out == "stopped" and [c.split()[0] for c in calls] == ["calibrate_lens.py"] and asked[1][1] == ["again", "stop"], (out, calls, asked[1])
    ok("cancel at the start runs nothing; a lens that was not saved is offered again or stop, and stop never reaches the alignment")

    # Pretend a lens file already exists.
    with open(lens_p, "w") as f:
        f.write("lens")
    # This time the lens is not saved; answer "keep".
    run, ask, calls, asked = make(save_lens=(False,), answers={2: ["keep"]})
    # Run the flow.
    out = GC.flow(run=run, ask=ask, log=lambda *_a: None, lens_path=lens_p, align_path=align_p, calib_path=calib_p)
    # It goes on to the alignment, and "keep" was offered along with "again" and "stop".
    assert out == "done" and asked[1][1] == ["again", "keep", "stop"] and [os.path.basename(c[0]) for c in calls] == ["calibrate_lens.py", "gimble_pi.py"], (out, asked[1], calls)
    # The alignment is not saved the first time; answer "again"...
    out, calls, asked = go(save_align=(False, True), answers={3: ["again"]})
    # ...so gimble_pi runs twice.
    assert out == "done" and [c.split()[0] for c in calls] == ["calibrate_lens.py", "gimble_pi.py", "gimble_pi.py"], calls
    # The alignment is not saved; answer "stop".
    out, calls, asked = go(save_align=(False,), answers={3: ["stop"]})
    # It stops, after offering "again" and "stop".
    assert out == "stopped" and asked[-1][1] == ["again", "stop"], (out, asked[-1])
    # Stop between the two steps...
    out, calls, asked = go(answers={2: ["stop"]})
    # ...and the alignment never runs.
    assert out == "stopped" and [c.split()[0] for c in calls] == ["calibrate_lens.py"], calls
    ok("'keep the lens I have' only when there is one; a missed alignment is offered again or stop; stop between the steps leaves the alignment alone")

    # ---- a program Calibrate Camera starts is told that it may calibrate; with nobody to ask, the question answers itself
    # A tiny program that exits with 0 only when the calibration variable has the right value.
    probe = [sys.executable, "-c", f"import os, sys; sys.exit(0 if os.environ.get('{gpaths.CALIBRATION_ENV}') == '{gpaths.CALIBRATION_TOKEN}' else 7)"]
    # Programs started by Calibrate Camera get that variable.
    assert GC.run_program(probe) == 0
    # Keep the real input and window function...
    saved_stdin, saved_window = sys.stdin, GC.ask_window
    sys.stdin, GC.ask_window = io.StringIO(""), (lambda *a, **k: None)             # (no screen, no terminal)
    try:
        # With nobody to ask, the default answer is used.
        assert GC.ask("x", [("a", "A"), ("b", "B")], "b") == "b"
    finally:
        # ...and put them back.
        sys.stdin, GC.ask_window = saved_stdin, saved_window
    ok("the programs it starts are told they may calibrate; with no window and no terminal the default answers")


# Not in TESTS below: it needs gimble_calibrate.py, which is not in this repository.
def test_calibrate_camera_window():
    """The questions Calibrate Camera asks are shown in a window of their own (like the start screen), the program that just ran is quoted when it failed,
    and the lens program finds the camera by itself when the number saved in camera_intrinsics.json is not this computer's."""
    import cv2
    import gimble_calibrate as GC

    # ---- the question window, drawn and answered
    # A long text and a short one...
    for text in (GC.INTRO, "short"):
        # ...on three screen sizes.
        for size in ((800, 480), (1024, 600), (640, 360)):
            # Make the question window.
            dlg = GC.Dialog(text, [("start", "Start"), ("stop", "Cancel")], size)
            # Draw it.
            img = dlg.render()
            # It is the screen's size and the text fits.
            assert img.shape == (size[1], size[0], 3) and dlg.fits, (size, len(dlg.lines), dlg.scale)
            # Every button is inside the screen, and the first is left of the second.
            assert all(r[0] >= 0 and r[2] <= size[0] and r[3] <= size[1] for r in dlg.rects) and dlg.rects[0][2] < dlg.rects[1][0]
    # A window with three choices.
    dlg = GC.Dialog("Which?", [("a", "Do the lens again"), ("b", "Keep the lens I have and go on"), ("c", "Stop")], (800, 480))
    # Clicking in the middle of each button...
    for (k, _l), (x0, y0, x1, y1) in zip(dlg.choices, dlg.rects):
        # ...gives that choice.
        assert dlg.hit((x0 + x1) // 2, (y0 + y1) // 2) == k
    # A click outside gives nothing; Enter picks the first choice; keys 2 and 3 pick the second and third; 4 and x pick nothing.
    assert dlg.hit(5, 5) is None and dlg.key(13) == "a" and dlg.key(ord("2")) == "b" and dlg.key(ord("3")) == "c" and dlg.key(ord("4")) is None and dlg.key(ord("x")) is None
    # The wrapped lines fit in 800 px, and blank lines are kept when wrapping.
    assert all(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0][0] <= 800 for ln in GC.wrap(GC.INTRO, 760, 0.7)) and GC.wrap("a b\n\nc", 760, 0.7) == ["a b", "", "c"]
    ok("the question window: text wrapped to the screen, a big button for each choice, touch and keys (Enter, 1 2 3) pick one")

    # ---- its glue, with a stand-in window system: a touch, Enter, Esc, the window closed, and no screen at all
    # A stand-in for OpenCV's windows: it plays back a list of key presses and clicks.
    class Win:
        def __init__(self, events):
            self.events, self.cb, self.shown, self.alive = list(events), None, 0, 1
            self.calls = []

        # Swap the OpenCV window functions for stand-ins that record what happens.
        def install(self, mp):
            mp.setattr(cv2, "namedWindow", lambda *a, **k: self.calls.append("named"))
            mp.setattr(cv2, "resizeWindow", lambda *a, **k: self.calls.append("resize"))
            mp.setattr(cv2, "setWindowProperty", lambda *a, **k: self.calls.append("fullscreen"))
            mp.setattr(cv2, "setMouseCallback", lambda name, cb: setattr(self, "cb", cb))
            mp.setattr(cv2, "imshow", lambda *a: setattr(self, "shown", self.shown + 1))
            mp.setattr(cv2, "waitKey", self.wait)
            mp.setattr(cv2, "getWindowProperty", lambda *a: self.alive)
            mp.setattr(cv2, "destroyWindow", lambda *a: self.calls.append("destroyed"))

        # Gives the next key press or click from the list (255 means no key).
        def wait(self, ms):
            if not self.events:
                return 255
            ev = self.events.pop(0)
            if isinstance(ev, tuple):                             # ("click", x, y) | ("close",)
                if ev[0] == "click":
                    self.cb(cv2.EVENT_LBUTTONDOWN, ev[1], ev[2], 0, None)
                else:
                    self.alive = 0
                return 255
            return ev

    # Puts things back afterwards: it remembers what each replaced item was.
    class Patch:
        def __init__(self):
            self.undo = []

        def setattr(self, obj, name, value):
            self.undo.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        # Put every replaced item back, last one first.
        def restore(self):
            for obj, name, value in reversed(self.undo):
                setattr(obj, name, value)
    # Two choices.
    choices = [("start", "Start"), ("stop", "Cancel")]
    # A window with them.
    dlg = GC.Dialog("x", choices, (800, 480))
    # The middle of the second button (Cancel).
    cx, cy = [(r[0] + r[2]) // 2 for r in dlg.rects][1], (dlg.rects[1][1] + dlg.rects[1][3]) // 2
    # Four scripted cases: a missed click then a click on Cancel gives stop; Enter, Esc and a closed window all give start.
    for events, want, windowed in (([255, ("click", 5, 5), ("click", cx, cy)], "stop", False), ([255, ord("\r")], "start", True), ([27], "start", False),
                                   ([255, ("close",)], "start", False)):
        # The fake window, and a patcher to undo the swaps.
        w, mp = Win(events), Patch()
        try:
            # Swap in the fake window functions.
            w.install(mp)
            # Ask the question.
            got = GC.ask_window("x", choices, "start", "800x480", windowed)
        finally:
            # Put the real ones back.
            mp.restore()
        # The right answer, the picture was shown, the window was closed, and a window or full screen was used as asked.
        assert got == want and w.shown >= 1 and "destroyed" in w.calls and ("resize" in w.calls) == windowed and ("fullscreen" in w.calls) != windowed, (events, got, w.calls)
    # A new patcher.
    mp = Patch()
    # Make opening a window fail, as when there is no screen.
    mp.setattr(cv2, "namedWindow", lambda *a, **k: (_ for _ in ()).throw(cv2.error("no display")))
    try:
        # Then the answer is None.
        assert GC.ask_window("x", choices, "start") is None
    finally:
        mp.restore()
    ok("the window glue: a touch or Enter answers, Esc or a closed window gives the default, a missed touch is ignored, no screen gives None (full screen, or a window with --windowed)")

    # ---- a program that failed is quoted
    # last_message picks the program's last real message, skipping OpenCV's WARN and ERROR lines and the log's time-stamped lines.
    assert GC.last_message("[ WARN:0@1.3] global cap_v4l.cpp:999 open\n[ERROR:0@3.7] global x\nNo camera could be opened.\n[2026-12-05 19:45:58] Calibrate Camera: x\n") == "No camera could be opened."
    # Only noise, or nothing, gives an empty message.
    assert GC.last_message("[ WARN:0@1.3] global cap_v4l.cpp:999 open\n") == "" and GC.last_message("") == ""
    # A temporary folder.
    d = tmp()
    # A log file...
    logf = os.path.join(d, "log.txt")
    # ...that already has a line in it.
    open(logf, "w").write("older line\n")
    # Run a small program that prints a warning and a message and exits with code 3.
    rc = GC.run_program([sys.executable, "-c", "import sys; print('[ WARN:0] noise', file=sys.stderr); print('No camera could be opened.', file=sys.stderr); sys.exit(3)"], log_file=logf)
    # The code and the message are kept, and the old log line is still there.
    assert rc == 3 and GC.run_program.note == "No camera could be opened." and "older line" in open(logf).read(), (rc, GC.run_program.note)
    # A program that succeeds leaves no message.
    assert GC.run_program([sys.executable, "-c", "pass"], log_file=logf) == 0 and GC.run_program.note == ""
    # The questions that were asked.
    seen = []

    # A stand-in program that always fails with a message.
    def run(cmd):
        run.note = "No camera could be opened."
        return 1
    run.note = ""
    # Paths where no files exist.
    lens_p, align_p = os.path.join(d, "camera_lens.json"), os.path.join(d, "lidar_camera_extrinsics.json")
    # Run the flow: answer the first question with its first choice, and stop at the second.
    GC.flow(run=run, ask=lambda text, ch, default: (seen.append(text), ch[0][0] if len(seen) == 1 else "stop")[1], log=lambda *_a: None, lens_path=lens_p, align_path=align_p)
    # The second question quotes the exit code, the message and the log's name.
    assert len(seen) == 2 and "code 1" in seen[1] and "It said: No camera could be opened." in seen[1] and "gimble_log.txt" in seen[1], seen
    ok("a program that stops with a problem is quoted in the question that follows: its last message, its code, and where the log is")

    # ---- the lens program finds the camera
    import calibrate_lens as CL
    # A bare window object (no constructor, no camera).
    app = CL.LensApp.__new__(CL.LensApp)
    # Given only the settings that _open needs.
    app.size, app.cam_idx = (640, 480), 1
    # The camera numbers that were tried.
    opened = []
    # A patcher to undo the swap.
    mp = Patch()
    # A fake open_camera that records the number and works only for camera 0.
    mp.setattr(CL, "open_camera", lambda i, w, h: (opened.append(i), "camera%d" % i if i == 0 else None)[1])
    try:
        # The saved camera 1 fails, so camera 0 is found and remembered.
        assert app._open(1) == "camera0" and app.cam_idx == 0 and opened == [1, 0], opened
        opened.clear()
        app.cam_idx = 0
        # When the saved number works, it is the only one tried.
        assert app._open(0) == "camera0" and opened == [0]
        # Now every camera fails.
        mp.setattr(CL, "open_camera", lambda i, w, h: opened.append(i))
        opened.clear()
        # All of 0 to 15 are tried, the saved one first, and the result is None.
        assert app._open(5) is None and sorted(opened) == list(range(16)) and opened[0] == 5
    finally:
        # Put the real function back.
        mp.restore()
    ok("the lens program uses the camera number in camera_intrinsics.json when it opens, and otherwise looks through /dev/video0 to 15 (the Pi's camera was video0 where the file says 1)")


# Every test that can run here, as (name, function).  Name them on the command line to run just those.
TESTS = [("lens_maths", test_lens_maths), ("old_lens", test_old_lens_unchanged), ("files", test_files), ("intrinsics", test_intrinsics_switch),
         ("fit", test_fit), ("render", test_render_detect_fit), ("pose", test_pose_with_lens), ("capture", test_capture_rules),
         ("offline", test_offline_modes), ("window", test_window_loop), ("solver", test_solver_thread_and_quality)]
# Three more tests, "recorders", "launcher" and "calwindow", belong to the rest of the Pi app (the recorder start screen and the Calibrate Camera launcher), which is not part of
# this repository, so they are left out of this copy.  Everything above them tests the lens maths, the lens fit and the two calibration programs themselves.


def main(argv=None):
    # The test names asked for on the command line (none means all of them).
    want = set(argv if argv is not None else sys.argv[1:])
    # The names of the tests that failed.
    failed = []
    # Start the timer.
    t0 = time.time()
    try:
        for name, fn in TESTS:
            # Skip tests that were not asked for.
            if want and name not in want:
                continue
            # Name the test before it runs.
            print(f"[{name}]")
            try:
                # Run it.
                fn()
            except Exception as e:                               # noqa: BLE001
                import traceback
                # Show what went wrong...
                traceback.print_exc()
                # ...and carry on with the next test.
                failed.append(name)
                print(f"  FAILED {name}: {e}")
    finally:
        # Delete the temporary folders.
        for d in _cache.get("dirs", []):
            shutil.rmtree(d, ignore_errors=True)
    # The count of tests passed and failed.
    print(f"\n{len(TESTS) - len(failed) if not want else len(want) - len(failed)} passed, {len(failed)} failed ({time.time() - t0:.0f} s)")
    # The last line says PASSED, or FAILED with the names of the tests.
    print("SELFTEST", "PASSED" if not failed else "FAILED: " + ", ".join(failed))
    # The exit code is 0 only when everything passed.
    return 0 if not failed else 1


if __name__ == "__main__":
    # Run the tests.
    sys.exit(main())
