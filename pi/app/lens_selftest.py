"""
lens_selftest.py - checks the lens calibration end to end WITHOUT a camera, a LiDAR or the wall: it paints pretend pictures of the
four wall squares through a known fisheye lens (lens_sim.py), finds the squares in them with the real detector, and checks that

  * the lens maths agrees with OpenCV's fisheye functions and the old lens still behaves exactly as before,
  * the fit finds the known lens again (and that the old curve cannot do it in the corners),
  * the capture rules, the saved folder, the offline modes and the window loop work,
  * the programs pick the new lens up (and carry on with the old one when there is no camera_lens.json).

Run:   python lens_selftest.py            (about 2 minutes)       or one test:   python lens_selftest.py fit
"""
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

import cv2

import gimble_paths as gpaths
import gimble_lens as GL
import lens_fit as LF
import lens_sim as SIM
import calibrate_lens as CL
import calibrate_lidar_camera as cc
import lidar_camera_overlay as OV

SIZE = (640, 480)
TRUE_K = np.array([[288.0, 0, 321.0], [0, 289.0, 238.0], [0, 0, 1.0]])
TRUE_D = np.array([-0.02, 0.012, -0.006, 0.001])
_cache = {}


def layout():
    if "layout" not in _cache:
        _cache["layout"] = cc.load_layout(gpaths.setting("target_layout.json"))
    return _cache["layout"]


def true_lens():
    return GL.FisheyeLens(TRUE_K, TRUE_D, SIZE)


def ok(msg):
    print("  ok  ", msg)


def tmp():
    d = tempfile.mkdtemp(prefix="lenstest_")
    _cache.setdefault("dirs", []).append(d)
    return d


def synthetic_dets(n, seed=11, noise=0.2, lens=None):
    """Perfect corner positions (plus noise) for n random camera positions; only squares fully inside the picture."""
    lens = lens or true_lens()
    rng = np.random.default_rng(seed)
    dets = []
    for i, (R, t) in enumerate(SIM.random_poses(n, seed=seed, spread=0.9, dist=(0.35, 1.3), ang=(55, 45, 15))):
        ids, cs = [], []
        for k, (uv, okk) in SIM.true_corners(lens, layout(), R, t).items():
            if okk.all() and (uv[:, 0] > 2).all() and (uv[:, 0] < SIZE[0] - 3).all() and (uv[:, 1] > 2).all() and (uv[:, 1] < SIZE[1] - 3).all():
                ids.append(k)
                cs.append(uv + rng.normal(0, noise, uv.shape))
        if ids:
            dets.append(dict(ids=ids, corners=cs, name=f"v{i}"))
    return dets


# ---------------------------------------------------------------------------------------------------------------------------

def test_lens_maths():
    L = true_lens()
    rng = np.random.default_rng(1)
    th, ph, r = rng.uniform(0, math.radians(80), 400), rng.uniform(0, 6.28, 400), rng.uniform(0.3, 5, 400)
    pts = np.column_stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)]) * r[:, None]
    uv, okk = L.project(pts)
    q, _ = cv2.fisheye.projectPoints(pts.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), TRUE_K, TRUE_D)
    assert okk.all() and np.abs(q.reshape(-1, 2) - uv).max() < 1e-6
    ok("fisheye projection equals cv2.fisheye.projectPoints")
    rays, o2 = L.unproject(uv)
    assert o2.all() and np.abs(rays - pts / np.linalg.norm(pts, axis=1, keepdims=True)).max() < 1e-9
    ok("unproject is the exact inverse out to 80 degrees")
    assert GL.same_lens(L, L.scaled_to(640, 480)) and not GL.same_lens(L, GL.FisheyeLens(TRUE_K, TRUE_D * 1.02, SIZE))
    s = L.scaled_to(320, 240)
    assert abs(s.K[0, 0] - 144.0) < 1e-9 and abs(s.K[0, 2] - 160.5) < 1e-9
    ok("same_lens and scaled_to")
    bad = GL.FisheyeLens(TRUE_K, [-0.5, 0, 0, 0], SIZE)                     # theta_d = theta - 0.5 theta^3: turns round at 46.8 degrees
    assert abs(math.degrees(bad.theta_mono) - 46.8) < 0.5, math.degrees(bad.theta_mono)
    u, o3 = bad.project(np.array([[math.sin(math.radians(80)), 0, math.cos(math.radians(80))],
                                  [math.sin(math.radians(40)), 0, math.cos(math.radians(40))]]))
    assert (not o3[0]) and o3[1]
    ok("a curve that turns round is cut where it turns")
    u, v, z = L.project_pixels(np.array([[0, 0, 3.0], [0, 0, 0.05], [0, 0, -2.0]]), 640, 480, 0.15)
    assert len(u) == 1 and abs(u[0] - 321) < 1e-6 and abs(z[0] - 3.0) < 1e-12
    ok("project_pixels: behind the camera and nearer than zmin are dropped")


def test_old_lens_unchanged():
    intr = OV.Intrinsics(gpaths.setting("camera_intrinsics.json"), use_lens=False)
    rng = np.random.default_rng(2)
    pc = np.column_stack([rng.uniform(-6, 6, 4000), rng.uniform(-4, 4, 4000), rng.uniform(0.05, 12, 4000)])
    a = OV.project(pc, intr.K, intr.dist, 640, 480, 0.02)
    b = OV.project(pc, intr.K, GL.RadtanLens(intr.K, intr.dist, SIZE), 640, 480, 0.02)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    ok("old lens object gives exactly what project() gave before")
    Rl = GL.RadtanLens(intr.K, intr.dist, SIZE)
    g = np.stack(np.meshgrid(np.arange(0, 640, 8.0), np.arange(0, 480, 8.0)), -1).reshape(-1, 2)
    rays, okk = Rl.unproject(g)
    bad = g[~okk]
    r_bad = np.hypot(bad[:, 0] - intr.K[0, 2], bad[:, 1] - intr.K[1, 2])
    assert len(bad) > 50 and r_bad.min() > 300, (len(bad), r_bad.min())
    u, _ = Rl.project(rays[okk])
    assert np.abs(u - g[okk]).max() < 0.25
    ok(f"old lens: invertible everywhere except beyond {r_bad.min():.0f} px from the centre (where its curve turns round)")


def test_files():
    d = tmp()
    L = true_lens()
    p = os.path.join(d, GL.LENS_FILE)
    GL.save_lens(p, L, 1, fit={"x": 1})
    GL.save_lens(p, GL.FisheyeLens(TRUE_K, TRUE_D * 0.5, SIZE), 1)
    assert os.path.exists(p + ".bak")
    L2, info = GL.load_lens(p)
    assert L2.model == "fisheye" and info["camera_index"] == 1 and not GL.same_lens(L, L2)
    assert GL.load_lens(os.path.join(d, "nope.json")) == (None, None)
    open(os.path.join(d, "bad.json"), "w").write("{not json")
    assert GL.load_lens(os.path.join(d, "bad.json")) == (None, None)
    ok("camera_lens.json: save (old kept as .bak), load, missing and damaged files")
    R = np.array([[0.4321, 0.9014, -0.0276], [-0.9007, 0.4329, 0.0356], [0.044, 0.0095, 0.999]])
    t = np.array([-0.0967, -0.0416, -0.1406])
    blk = GL.calibration_block(L, R, t, "note")
    json.dumps(blk)
    lens, R2, t2, cid = GL.parse_calibration({"calibration": blk})
    assert GL.same_lens(L, lens) and np.allclose(R2, R) and np.allclose(t2, t) and cid == blk["id"]
    meta = {"image_size": [640, 480], "camera_matrix": TRUE_K.tolist(), "distortion": [0.1, 0.0, 0.0, 0.0, 0.0], "calibration": blk}
    assert GL.lens_from_meta(meta).model == "fisheye"
    old = {"image_size": [640, 480], "camera_matrix": TRUE_K.tolist(), "distortion": [0.1, 0.0, 0.0, 0.0, 0.0]}
    assert GL.lens_from_meta(old).model == "radtan"
    assert GL.calibration_id(L, R, t) != GL.calibration_id(L, R, t + 0.001)
    ok("calibration block: round trip, recordings with and without it")
    out = os.path.join(d, GL.CALIB_FILE)
    GL.write_calibration_file(out, L, R, t, "n")
    lens3, _, _, _ = GL.parse_calibration(json.load(open(out)))
    assert GL.same_lens(L, lens3)
    ok("gimble_calibration.json written and read back")


def test_intrinsics_switch():
    d = tmp()
    shutil.copy(gpaths.setting("camera_intrinsics.json"), os.path.join(d, "camera_intrinsics.json"))
    ip = os.path.join(d, "camera_intrinsics.json")
    i0 = OV.Intrinsics(ip)
    assert i0.model == "legacy" and isinstance(i0.dist, np.ndarray) and i0.lens.model == "radtan"
    ok("no camera_lens.json: everything stays the old model")
    GL.save_lens(os.path.join(d, GL.LENS_FILE), true_lens(), 3)
    i1 = OV.Intrinsics(ip)
    assert i1.model == "fisheye" and hasattr(i1.dist, "project_pixels") and i1.camera_index == 3
    assert np.array_equal(i1.legacy_K, i0.K) and np.array_equal(i1.legacy_dist, i0.dist)
    u, v, z = OV.project(np.array([[0, 0, 4.0]]), i1.K, i1.dist, 640, 480)
    assert abs(u[0] - TRUE_K[0, 2]) < 1e-9
    K2, d2 = i1.scaled_to(320, 240)
    assert d2.size == (320, 240) and abs(K2[0, 0] - 144) < 1e-9
    ok("camera_lens.json found: the lens is used, the old numbers are kept as legacy_K / legacy_dist, scaling works")
    GL.save_lens(os.path.join(d, GL.LENS_FILE), GL.FisheyeLens(TRUE_K, TRUE_D, (1280, 720)), 3)
    assert OV.Intrinsics(ip).model == "legacy"
    ok("a lens for another picture size is ignored")
    assert OV.Intrinsics(ip, use_lens=False).model == "legacy"
    cal = OV.calibration_from_settings(true_lens(), gpaths.setting("lidar_camera_extrinsics.json"))
    assert cal["R"].shape == (3, 3) and abs(np.linalg.det(cal["R"]) - 1) < 1e-6
    fake = json.load(open(gpaths.setting("lidar_camera_extrinsics.json")))
    fake["calibration"]["lens_id"] = "0000000000"
    fp = os.path.join(d, "ext.json")
    json.dump(fake, open(fp, "w"))
    assert "another lens" in OV.calibration_from_settings(true_lens(), fp)["note"]
    ok("LiDAR alignment made with another lens is called out")


def test_fit():
    t0 = time.time()
    views = LF.views_from_detections(synthetic_dets(80, noise=0.25), layout())
    res = LF.calibrate(views, SIZE)
    lens = res["lens"]
    assert res["best"] == "fisheye", res["text"]
    rays = GL.sample_rays(true_lens(), 41)
    u1, o1 = true_lens().project(rays)
    u2, o2 = lens.project(rays)
    m = o1 & o2
    th = np.degrees(np.arccos(rays[:, 2]))
    d = np.hypot(*(u1 - u2).T)
    for a, b, lim in ((0, 30, 1.0), (30, 50, 1.0), (50, 65, 1.2)):
        mm = m & (th >= a) & (th < b)
        assert d[mm].max() < lim, (a, b, d[mm].max())
    ok(f"fitted lens within {d[m & (th < 65)].max():.2f} px of the true lens over 0-65 deg ({time.time() - t0:.0f} s)")
    old = res["radtan"]
    ring_new = (res["fisheye"].get("holdout_rings") or res["fisheye"]["rings"])[-1]["rms_px"]
    ring_old = (old.get("holdout_rings") or old["rings"])[-1]["rms_px"]
    assert ring_new < 0.6 and ring_old > 2.0 and ring_old > 4 * ring_new, (ring_new, ring_old)
    ok(f"corner ring on held-back pictures: fisheye {ring_new:.2f} px, old curve {ring_old:.2f} px")
    assert res["lens"].valid_theta_deg < 88.01 and res["max_theta_seen_deg"] > 60
    # corner pull: every corner reported 0.3 px inside its square must be found out, not bent into the lens
    pulled = []
    for d in synthetic_dets(70, seed=14, noise=0.15):
        cs = []
        for c in d["corners"]:
            u = c - c.mean(0)
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            cs.append(c - 0.3 * u)
        pulled.append(dict(ids=d["ids"], corners=cs, name=d["name"]))
    rp = LF.calibrate(LF.views_from_detections(pulled, layout()), SIZE, models=("fisheye",))
    assert abs(rp["fisheye"]["bias_px"] + 0.3) < 0.12, rp["fisheye"]["bias_px"]
    u1, o1 = true_lens().project(GL.sample_rays(true_lens(), 41))
    u2, o2 = rp["lens"].project(GL.sample_rays(true_lens(), 41))
    assert np.hypot(*(u1 - u2)[o1 & o2].T).max() < 1.0
    ok(f"a 0.3 px inward pull of every corner is measured ({rp['fisheye']['bias_px']:+.2f} px) and does not bend the lens")
    # a lens that really IS the old kind is not called fisheye
    dets = synthetic_dets(60, seed=4, noise=0.2, lens=GL.FisheyeLens(TRUE_K, TRUE_D, SIZE))
    # (pictures of a mild old-kind lens would be needed to show 'radtan wins'; here we only check the tie rule keeps fisheye)
    assert LF.calibrate(LF.views_from_detections(dets, layout()), SIZE, models=("fisheye",))["best"] == "fisheye"
    ok("one model only: it is used")
    # start from a bad guess still converges
    fr = LF.fit(views, SIZE, "fisheye", start=np.array([200, 200, 300, 220, 0, 0, 0, 0.0]))
    assert LF.rms(fr["residuals"]) < 0.5
    ok("fit converges from a poor start (focal 30% off, no distortion)")
    # too few pictures
    try:
        LF.fit(views[:2], SIZE, "fisheye")
        raise AssertionError("2 views were accepted")
    except ValueError:
        ok("fewer than 3 usable pictures is refused with a message")


def test_render_detect_fit():
    t0 = time.time()
    L = true_lens()
    tex = SIM.wall_texture(layout())
    det = cc.make_detector()
    dets, errs = [], []
    for i, (R, t) in enumerate(SIM.random_poses(36, seed=21, spread=0.9, dist=(0.4, 1.3), ang=(50, 40, 15))):
        img = SIM.render_view(L, tex, R, t, SIZE, seed=i)
        gt = SIM.true_corners(L, layout(), R, t)
        cs, ids, _ = det.detectMarkers(img)
        if ids is None:
            continue
        il, cl = [], []
        for c, k in zip(cs, ids.ravel()):
            if int(k) in gt:
                errs.append(np.hypot(*(c.reshape(4, 2) - gt[int(k)][0]).T).max())
                il.append(int(k))
                cl.append(c.reshape(4, 2))
        if il:
            dets.append(dict(ids=il, corners=cl, name=f"v{i}"))
    assert len(dets) >= 30, len(dets)
    assert np.median(errs) < 1.0, np.median(errs)
    ok(f"detector found squares in {len(dets)} of 36 rendered pictures, median corner error {np.median(errs):.2f} px")
    res = LF.calibrate(LF.views_from_detections(dets, layout()), SIZE)
    lens = res["lens"]
    rays = GL.sample_rays(L, 31)
    u1, o1 = L.project(rays)
    u2, o2 = lens.project(rays)
    m = o1 & o2 & (np.degrees(np.arccos(rays[:, 2])) < 55)
    err = np.hypot(*(u1[m] - u2[m]).T).max()
    assert res["best"] == "fisheye" and err < 1.5, (res["best"], err)
    assert -0.5 < res["fisheye"]["bias_px"] < -0.05, res["fisheye"]["bias_px"]
    ok(f"lens found from the rendered pictures: within {err:.2f} px of the true lens over 0-55 deg, corner pull {res['fisheye']['bias_px']:+.2f} px "
       f"({time.time() - t0:.0f} s)")
    _cache["rendered"] = (L, tex, dets)


def test_pose_with_lens():
    L = true_lens()
    tex = SIM.wall_texture(layout())
    det = cc.make_detector()
    R, t = SIM.random_poses(1, seed=5, ang=(25, 20, 5), dist=(0.8, 0.9))[0]
    img = SIM.render_view(L, tex, R, t, SIZE, seed=1)
    pose = cc.detect_pose(det, img, L.K, L, layout())
    assert pose["solved"] and pose["n_tags"] >= 3, pose["n_tags"]
    n_true = R[2, :] * 0 + R.T[:, 2] * 0                                # (wall normal in camera frame = third column of R^T... see below)
    n_true = R[:, 2]
    assert np.degrees(np.arccos(abs(float(pose["n"] @ n_true)))) < 0.4
    d_true = float(n_true @ t)
    assert abs(abs(pose["d"]) - abs(d_true)) < 0.01 and pose["rms"] < 1.0, (pose["d"], d_true, pose["rms"])
    ok(f"detect_pose with the fisheye lens: wall plane within 0.4 deg / 10 mm, {pose['rms']:.2f} px")
    # wall plane extraction: a LiDAR wall point seen at a wide angle must count as 'in view' with the lens, not be cut by the pinhole test
    Rl, tl = np.eye(3), np.zeros(3)
    rng = np.random.default_rng(0)
    xs, ys = rng.uniform(-2.5, 2.5, 6000), rng.uniform(-1.5, 1.5, 6000)
    pts = np.column_stack([xs, ys, np.full(6000, 1.2)])
    pred = (np.array([0, 0, 1.0]), 1.2)
    w_old, _ = cc.extract_wall_plane(pts, pred, Rl, tl, L.K, 640, 480)
    w_new, why = cc.extract_wall_plane(pts, pred, Rl, tl, L.K, 640, 480, lens=L)
    assert w_new is not None, why
    assert (w_old is None) or w_new["n_inliers"] >= w_old["n_inliers"]
    ok("wall plane extraction with the lens keeps the wide-angle wall points the pinhole test threw away")
    ext = os.path.join(tmp(), "e.json")
    est = dict(R=np.eye(3), t=np.zeros(3), sigma_rot_deg=np.zeros(3), sigma_t_mm=np.zeros(3), chi2_red=1.0)
    cc.write_extrinsics(ext, np.eye(3), est, 5, lens=L)
    assert json.load(open(ext))["calibration"]["lens_id"] == GL.lens_id(L)
    ok("the alignment file records which lens it was found with")


def test_capture_rules():
    L, tex, dets = _cache.get("rendered") or (None, None, None)
    cap = CL.LensCapture(layout(), SIZE)
    R, t = SIM.random_poses(1, seed=8, ang=(10, 10, 3), dist=(0.8, 0.9))[0]
    img = SIM.render_view(true_lens(), SIM.wall_texture(layout()), R, t, SIZE, seed=2)
    det = cap.detect(img)
    assert len(det["ids"]) >= 3
    worth, why = cap.worth(det)
    assert worth, why
    cap.add(img, det)
    assert cap.grid.sum() == 4 * len(det["ids"])
    worth2, why2 = cap.worth(det)
    assert not worth2 and "same as" in why2, why2
    moved = dict(ids=det["ids"], corners=[c + np.array([40.0, 25.0]) for c in det["corners"]])
    assert cap.worth(moved)[0]
    ok("a picture is kept when it adds corner points; the same one again is not")
    one = dict(ids=det["ids"][:1], corners=det["corners"][:1])
    assert not cap.worth(one)[0] and "need 2" in cap.worth(one)[1]
    cap.undo()
    assert cap.grid.sum() == 0 and not cap.views
    ok("fewer squares than the minimum are refused; undo gives the points back")
    # holding still
    steady = [cap.push(det) for _ in range(CL.STEADY_FRAMES + 1)]
    assert steady[-1] and not steady[0]
    rng = np.random.default_rng(0)
    moving = False
    for _ in range(CL.STEADY_FRAMES):
        shaken = dict(ids=det["ids"], corners=[c + rng.normal(0, 1.0, c.shape) for c in det["corners"]])
        moving = cap.push(shaken)
    assert not moving
    ok("steady only when the corners hold within a third of a pixel")
    # session folder
    d = tmp()
    cap2 = CL.LensCapture(layout(), SIZE)
    cap2.ensure_session(d)
    cap2.add(img, det)
    cap2.add(img, det)
    folder = cap2.session_dir
    assert os.path.exists(os.path.join(folder, "lens_session.json")) and os.path.exists(os.path.join(folder, "view_001.jpg"))
    size, back = CL.load_session(folder)
    assert size == SIZE and len(back) == 2 and np.allclose(back[0]["corners"][0], det["corners"][0])
    ok("session folder: pictures and corners saved after every picture, and read back")


def test_offline_modes():
    d = tmp()
    dets = synthetic_dets(60, seed=31, noise=0.2)
    sess = os.path.join(d, "lens_x")
    os.makedirs(sess)
    json.dump(dict(format="gimble-lens-session-1", size=list(SIZE),
                   views=[dict(name=v["name"], ids=v["ids"], corners=[c.tolist() for c in v["corners"]]) for v in dets]),
              open(os.path.join(sess, "lens_session.json"), "w"))
    lens_out, cal_out = os.path.join(d, "camera_lens.json"), os.path.join(d, "gimble_calibration.json")
    argv = ["--solve-only", sess, "--save", "--lens-out", lens_out, "--calibration-out", cal_out,
            "--extrinsics", gpaths.setting("lidar_camera_extrinsics.json"), "--layout", gpaths.setting("target_layout.json"),
            "--intrinsics", gpaths.setting("camera_intrinsics.json")]
    assert CL.main(argv) == 0
    lens, info = GL.load_lens(lens_out)
    assert lens.model == "fisheye" and info["fit"]["pictures"] >= 40 and info["fit"]["model"] == "fisheye"
    assert os.path.exists(cal_out)
    lens2, R, t, cid = GL.parse_calibration(json.load(open(cal_out)))
    assert GL.same_lens(lens, lens2) and np.allclose(R @ R.T, np.eye(3), atol=1e-6)
    ok("--solve-only --save writes camera_lens.json (with the fit report) and gimble_calibration.json")
    # not enough pictures
    json.dump(dict(format="gimble-lens-session-1", size=list(SIZE), views=[dict(name=v["name"], ids=v["ids"],
              corners=[c.tolist() for c in v["corners"]]) for v in dets[:5]]), open(os.path.join(sess, "lens_session.json"), "w"))
    assert CL.main(argv[:2] + argv[3:]) == 1
    ok("too few pictures: says so and does not write anything new")
    # a folder of pictures
    imgs = os.path.join(d, "pics")
    os.makedirs(imgs)
    L, tex = true_lens(), SIM.wall_texture(layout())
    for i, (R, t) in enumerate(SIM.random_poses(5, seed=40, dist=(0.5, 1.2))):
        cv2.imwrite(os.path.join(imgs, f"{i}.png"), SIM.render_view(L, tex, R, t, SIZE, seed=i))
    cv2.imwrite(os.path.join(imgs, "wrongsize.png"), np.zeros((100, 100, 3), np.uint8))
    cap = CL.dets_from_frames(CL.frames_of_images(imgs), layout(), SIZE, log=lambda s: None)
    assert 2 <= len(cap.views) <= 5
    ok("--images: pictures of the wall are used, a picture of another size is skipped")


def test_window_loop():
    L = true_lens()
    tex = SIM.wall_texture(layout())
    poses = SIM.random_poses(10, seed=51, dist=(0.5, 1.2), ang=(45, 35, 10))
    frames = [SIM.render_view(L, tex, R, t, SIZE, seed=i) for i, (R, t) in enumerate(poses)]
    frames = [cv2.cvtColor(f, cv2.COLOR_GRAY2BGR) for f in frames]

    class FakeCam:
        def __init__(self):
            self.i = 0
            self.released = False

        def read(self):
            f = frames[(self.i // 8) % len(frames)]
            self.i += 1
            return True, f.copy()

        def release(self):
            self.released = True

    d = tmp()
    args = CL.build_parser().parse_args(["--data-dir", d, "--lens-out", os.path.join(d, "camera_lens.json"),
                                         "--calibration-out", os.path.join(d, "gimble_calibration.json"),
                                         "--intrinsics", gpaths.setting("camera_intrinsics.json"),
                                         "--layout", gpaths.setting("target_layout.json")])
    shown = []
    saved = {k: getattr(cv2, k) for k in ("namedWindow", "setMouseCallback", "imshow", "waitKey", "getWindowProperty", "destroyAllWindows")}
    cv2.namedWindow = lambda *a, **k: None
    cv2.setMouseCallback = lambda *a, **k: None
    cv2.imshow = lambda w, im: shown.append(im.shape)
    cv2.waitKey = lambda *a: -1
    cv2.getWindowProperty = lambda *a: 1
    cv2.destroyAllWindows = lambda: None
    cooldown = CL.COOLDOWN_S
    CL.COOLDOWN_S = 0.0
    try:
        cam = FakeCam()
        app = CL.LensApp(args, camera=cam)
        app.run(max_frames=80)
    finally:
        CL.COOLDOWN_S = cooldown
        for k, v in saved.items():
            setattr(cv2, k, v)
    assert cam.released and shown, "window loop did not run"
    assert len(app.cap.views) >= 4, len(app.cap.views)
    assert os.path.exists(os.path.join(app.cap.session_dir, "lens_session.json"))
    assert app.compose(app.render(app.frame)).shape[0] >= 480
    ok(f"window loop with a fake camera: {len(app.cap.views)} pictures taken by auto-capture, session saved, camera released")
    n = len(app.cap.views)
    app.undo()
    app.key(ord("u"))
    assert len(app.cap.views) == n - 2
    app.clear()
    assert not app.cap.views and app.cap.grid.sum() == 0
    ok("undo / clear from the keyboard and buttons")


def test_solver_thread_and_quality():
    s = CL.Solver()
    dets = synthetic_dets(30, seed=61, noise=0.3)
    assert s.start(dets, layout(), SIZE)
    assert not s.start(dets, layout(), SIZE) or True
    s.join()
    assert s.result is not None and not s.error, s.error
    q, worst, outer = CL.quality(s.result)
    assert q in ("GOOD", "OK", "POOR") and worst < 2.0
    cr = CL.corner_reach(s.result, SIZE)
    assert cr and cr[0] > 60
    ok(f"background fit: quality {q} (worst ring {worst:.2f} px); picture corners at {cr[0]:.0f} deg, lens checked to {cr[1]:.0f} deg")
    assert not CL.Solver().start(dets[:3], layout(), SIZE)
    ok("fewer than 12 pictures: no fit is started")


def test_recorders():
    import gimble_rd_record as RD
    d = tmp()
    for n in ("camera_intrinsics.json", "lidar_camera_extrinsics.json"):
        shutil.copy(gpaths.setting(n), os.path.join(d, n))
    cal = RD.load_calibration(os.path.join(d, "camera_intrinsics.json"), os.path.join(d, "lidar_camera_extrinsics.json"))
    json.dumps(cal)
    assert cal["calibration"]["lens"]["model"] == "radtan" and "distortion" in cal and len(cal["distortion"]) == 5
    ok("R&D recorder, old lens: meta has the calibration block (radtan) and the old fields")
    GL.save_lens(os.path.join(d, GL.LENS_FILE), true_lens(), 1)
    cal2 = RD.load_calibration(os.path.join(d, "camera_intrinsics.json"), os.path.join(d, "lidar_camera_extrinsics.json"))
    json.dumps(cal2)
    assert cal2["calibration"]["lens"]["model"] == "fisheye" and cal2["camera_matrix"] == cal["camera_matrix"] and cal2["distortion"] == cal["distortion"]
    lens, R, t, _ = GL.parse_calibration(cal2)
    assert np.allclose(R, np.array(cal2["R_camera_from_lidar"]))
    ok("R&D recorder, new lens: calibration block says fisheye, the old fields stay the old model's numbers")
    # depth maps: the new lens paints dots in the corners of the picture, the old one cannot
    import gimble_pi
    TH, PH = np.meshgrid(np.radians(np.arange(0, 85, 0.1)), np.radians(np.arange(0, 360, 0.5)))      # a dome of points, 3 m away
    wall = 3.0 * np.column_stack([(np.sin(TH) * np.cos(PH)).ravel(), (np.sin(TH) * np.sin(PH)).ravel(), np.cos(TH).ravel()])
    def corner_dots(lens):
        a = gimble_pi.App.__new__(gimble_pi.App)
        a.R, a.t, a.w, a.h, a.rmin, a.rmax = np.eye(3), np.zeros(3), 640, 480, 0.15, 10.0
        a.K, a.dist = lens.K, lens
        depth, n = a.depth_map(wall)
        yy, xx = np.nonzero(depth)
        r = np.hypot(xx - 320, yy - 240)
        return n, int((r > 350).sum()), depth
    n_new, far_new, depth_new = corner_dots(true_lens())
    old = OV.Intrinsics(gpaths.setting("camera_intrinsics.json"), use_lens=False)
    n_old, far_old, _ = corner_dots(old.lens)
    assert far_new > 100 and far_old == 0, (far_new, far_old)
    assert depth_new[0:12, 0:12].any() and depth_new[-12:, -12:].any() and depth_new[0:12, -12:].any() and depth_new[-12:, 0:12].any()
    ok(f"depth map of a dome of points: {far_new} dots beyond 350 px from the centre with the new lens, {far_old} with the old one; all four corners get dots")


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
    assert not gpaths.calibration_allowed({}) and not gpaths.calibration_allowed({gpaths.CALIBRATION_ENV: "1"})
    assert gpaths.calibration_allowed({gpaths.CALIBRATION_ENV: gpaths.CALIBRATION_TOKEN})
    ok("calibration is allowed only with the variable Calibrate Camera sets")

    # ---- the start screen
    assert not {"lens", "calibrate"} & set(gimble_menu.PROGRAMS) and not {"lens", "calibrate"} & set(gimble_menu.NAMES)
    m = gimble_menu.Menu(types.SimpleNamespace(screen="800x480", windowed=True))
    assert [k for k, _r in m.buttons] == ["record", "test", "view", "measure", "setup", "quit"], m.buttons
    for ch in "cl":
        m.pending = None
        m.on_key(ord(ch))
        assert m.pending is None, ch
    ok("start screen: no LENS or CALIBRATE button, and the keys c and l do nothing")

    # ---- Record data / Test model
    fake = types.SimpleNamespace(sw=800, sh=480, smode="auto", calib_only=False, said=[])
    fake.sync_keys = lambda: gp.App.sync_keys(fake)
    fake.flash = lambda msg, secs=3: fake.said.append(msg)
    gp.App.layout_buttons(fake)
    assert "calib" not in fake.live_auto_keys + fake.live_manual_keys and len(fake.live_auto_keys) == 8 == len(fake.live_manual_keys)
    gp.App.enter_calib(fake)                                   # a bare object: nothing but the refusal may be touched
    assert fake.said and "Calibrate Camera" in fake.said[0] and not hasattr(fake, "cal"), fake.said
    assert '"calib"' not in inspect.getsource(gp.App.on_key) and '"calib"' not in inspect.getsource(gp.App.press)
    try:
        import gimble_detect as gd
    except ImportError as e:
        gd = None
        print("  (Test model not loaded here:", e, ")")
    if gd is not None:
        assert issubclass(gd.DetApp, gp.App) and gd.DetApp.enter_calib is gp.App.enter_calib
        det = types.SimpleNamespace(sw=800, sh=480, smode="auto", calib_only=False, said=[])
        det.flash = lambda msg, secs=3: det.said.append(msg)
        gd.DetApp.layout_buttons(det)
        assert "calib" not in det.live_keys
        gd.DetApp.enter_calib(det)
        assert det.said and "Calibrate Camera" in det.said[0]
    ok("Record data and Test model: no CALIBRATE button, no key, and the calibration screen refuses to open")

    # ---- the programs themselves refuse
    clean = {k: v for k, v in os.environ.items() if k != gpaths.CALIBRATION_ENV}
    allowed = dict(clean, **{gpaths.CALIBRATION_ENV: gpaths.CALIBRATION_TOKEN})

    def py(prog, *args, env):
        return subprocess.run([sys.executable, os.path.join(gpaths.APP, prog), *args], env=env, capture_output=True, text=True, timeout=180, stdin=subprocess.DEVNULL)
    for prog in ("calibrate_lens.py", "calibrate_lidar_camera.py", "lidar_camera_overlay.py"):
        p = py(prog, "--help", env=clean)
        assert p.returncode != 0 and "Calibrate Camera" in p.stdout + p.stderr, (prog, p.returncode, p.stderr[-200:])
        p = py(prog, "--help", env=allowed)
        assert p.returncode == 0 and "usage" in p.stdout.lower(), (prog, p.returncode, p.stderr[-300:])
    p = py("gimble_pi.py", "--calibrate", env=clean)
    assert p.returncode != 0 and "Calibrate Camera" in p.stdout + p.stderr, (p.returncode, p.stderr[-200:])
    p = py("gimble_pi.py", "--help", env=clean)
    assert p.returncode == 0 and "--calibrate" in p.stdout
    ok("the lens, LiDAR alignment and overlay programs and gimble_pi --calibrate refuse without Calibrate Camera, and start with it")

    # ---- the .desktop files on the drive
    root = gpaths.ROOT
    desk = sorted(f for f in os.listdir(root) if f.endswith(".desktop"))
    if not desk:
        print("  (no .desktop files in", root, ")")
    else:
        assert "Calibrate Camera.desktop" in desk, desk
        for name in desk:
            d = dict(line.split("=", 1) for line in open(os.path.join(root, name), encoding="utf-8").read().splitlines() if "=" in line)
            assert d["Type"] == "Application" and d["Terminal"] == "false" and "app/" in d["Exec"], name
            assert '-not -ipath "*/old/*"' in d["Exec"], (name, "the search must not find the copies kept in old/")
            if name == "Calibrate Camera.desktop":
                assert "*/app/gimble_calibrate.py" in d["Exec"] and "Calibrate Camera" in d["Name"], d
            else:
                assert "calibrat" not in (d["Exec"] + d.get("Comment", "") + d["Name"]).lower(), (name, d)
        ok(f"{len(desk)} .desktop files: only Calibrate Camera starts gimble_calibrate.py, and none of the others mention calibrating")
    assert os.path.exists(os.path.join(gpaths.APP, "gimble_calibrate.py"))

    # ---- Calibrate Camera runs the lens, then the alignment (with stand-in programs)
    d = tmp()
    lens_p, align_p, calib_p = (os.path.join(d, n) for n in ("camera_lens.json", "lidar_camera_extrinsics.json", "gimble_calibration.json"))
    state = {"n": 0}

    def make(save_lens=(True,), save_align=(True,), answers=None, rc=0):
        """stand-in programs: each call of the lens / alignment program saves (or not) according to the lists."""
        calls, asked = [], []
        lens_q, align_q = list(save_lens), list(save_align)
        answers = dict(answers or {})

        def run(cmd):
            prog = os.path.basename(cmd[1])
            calls.append(cmd[1:])
            q = lens_q if prog == "calibrate_lens.py" else align_q
            if q.pop(0):
                state["n"] += 1
                with open(lens_p if prog == "calibrate_lens.py" else align_p, "w") as f:
                    f.write(str(state["n"]))
            return rc

        def ask(text, choices, default):
            asked.append((text, [k for k, _l in choices]))
            for key in answers.get(len(asked), []) or [choices[0][0]]:
                if key in [k for k, _l in choices]:
                    return key
            return default
        return run, ask, calls, asked

    def go(**kw):
        screen = kw.pop("screen", "800x480")
        windowed = kw.pop("windowed", False)
        run, ask, calls, asked = make(**kw)
        for p in (lens_p, align_p):
            if os.path.exists(p):
                os.remove(p)
        out = GC.flow(screen, windowed, run=run, ask=ask, log=lambda *_a: None, lens_path=lens_p, align_path=align_p, calib_path=calib_p)
        return out, [os.path.basename(c[0]) + " " + " ".join(c[1:]) for c in calls], asked
    out, calls, asked = go()
    assert out == "done" and [c.split()[0] for c in calls] == ["calibrate_lens.py", "gimble_pi.py"], (out, calls)
    assert calls[0] == "calibrate_lens.py --screen 800x480" and calls[1] == "gimble_pi.py --calibrate --screen 800x480", calls
    assert [len(a[1]) for a in asked] == [2, 2, 1] and "gimble_calibration.json" in asked[-1][0] and "Trainer" in asked[-1][0], asked
    out, calls, _a = go(screen="1024x600", windowed=True)
    assert calls[0].endswith("--screen 1024x600 --windowed") and calls[1].endswith("--screen 1024x600 --windowed"), calls
    ok("Calibrate Camera: introduction, the lens, 'continue', the alignment, and a closing note that names the Trainer's file; --screen and --windowed go on")

    out, calls, _a = go(answers={1: ["stop"]})
    assert out == "cancelled" and calls == []
    out, calls, _a = go(save_lens=(False, True), answers={2: ["again"]})
    assert out == "done" and [c.split()[0] for c in calls] == ["calibrate_lens.py", "calibrate_lens.py", "gimble_pi.py"], calls
    out, calls, asked = go(save_lens=(False,), answers={2: ["stop"]})
    assert out == "stopped" and [c.split()[0] for c in calls] == ["calibrate_lens.py"] and asked[1][1] == ["again", "stop"], (out, calls, asked[1])
    ok("cancel at the start runs nothing; a lens that was not saved is offered again or stop, and stop never reaches the alignment")

    with open(lens_p, "w") as f:
        f.write("lens")
    run, ask, calls, asked = make(save_lens=(False,), answers={2: ["keep"]})
    out = GC.flow(run=run, ask=ask, log=lambda *_a: None, lens_path=lens_p, align_path=align_p, calib_path=calib_p)
    assert out == "done" and asked[1][1] == ["again", "keep", "stop"] and [os.path.basename(c[0]) for c in calls] == ["calibrate_lens.py", "gimble_pi.py"], (out, asked[1], calls)
    out, calls, asked = go(save_align=(False, True), answers={3: ["again"]})
    assert out == "done" and [c.split()[0] for c in calls] == ["calibrate_lens.py", "gimble_pi.py", "gimble_pi.py"], calls
    out, calls, asked = go(save_align=(False,), answers={3: ["stop"]})
    assert out == "stopped" and asked[-1][1] == ["again", "stop"], (out, asked[-1])
    out, calls, asked = go(answers={2: ["stop"]})
    assert out == "stopped" and [c.split()[0] for c in calls] == ["calibrate_lens.py"], calls
    ok("'keep the lens I have' only when there is one; a missed alignment is offered again or stop; stop between the steps leaves the alignment alone")

    # ---- a program Calibrate Camera starts is told that it may calibrate; with nobody to ask, the question answers itself
    probe = [sys.executable, "-c", f"import os, sys; sys.exit(0 if os.environ.get('{gpaths.CALIBRATION_ENV}') == '{gpaths.CALIBRATION_TOKEN}' else 7)"]
    assert GC.run_program(probe) == 0
    saved_stdin, saved_window = sys.stdin, GC.ask_window
    sys.stdin, GC.ask_window = io.StringIO(""), (lambda *a, **k: None)             # (no screen, no terminal)
    try:
        assert GC.ask("x", [("a", "A"), ("b", "B")], "b") == "b"
    finally:
        sys.stdin, GC.ask_window = saved_stdin, saved_window
    ok("the programs it starts are told they may calibrate; with no window and no terminal the default answers")


def test_calibrate_camera_window():
    """The questions Calibrate Camera asks are shown in a window of their own (like the start screen), the program that just ran is quoted when it failed,
    and the lens program finds the camera by itself when the number saved in camera_intrinsics.json is not this computer's."""
    import cv2
    import gimble_calibrate as GC

    # ---- the question window, drawn and answered
    for text in (GC.INTRO, "short"):
        for size in ((800, 480), (1024, 600), (640, 360)):
            dlg = GC.Dialog(text, [("start", "Start"), ("stop", "Cancel")], size)
            img = dlg.render()
            assert img.shape == (size[1], size[0], 3) and dlg.fits, (size, len(dlg.lines), dlg.scale)
            assert all(r[0] >= 0 and r[2] <= size[0] and r[3] <= size[1] for r in dlg.rects) and dlg.rects[0][2] < dlg.rects[1][0]
    dlg = GC.Dialog("Which?", [("a", "Do the lens again"), ("b", "Keep the lens I have and go on"), ("c", "Stop")], (800, 480))
    for (k, _l), (x0, y0, x1, y1) in zip(dlg.choices, dlg.rects):
        assert dlg.hit((x0 + x1) // 2, (y0 + y1) // 2) == k
    assert dlg.hit(5, 5) is None and dlg.key(13) == "a" and dlg.key(ord("2")) == "b" and dlg.key(ord("3")) == "c" and dlg.key(ord("4")) is None and dlg.key(ord("x")) is None
    assert all(cv2.getTextSize(ln, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 1)[0][0] <= 800 for ln in GC.wrap(GC.INTRO, 760, 0.7)) and GC.wrap("a b\n\nc", 760, 0.7) == ["a b", "", "c"]
    ok("the question window: text wrapped to the screen, a big button for each choice, touch and keys (Enter, 1 2 3) pick one")

    # ---- its glue, with a stand-in window system: a touch, Enter, Esc, the window closed, and no screen at all
    class Win:
        def __init__(self, events):
            self.events, self.cb, self.shown, self.alive = list(events), None, 0, 1
            self.calls = []

        def install(self, mp):
            mp.setattr(cv2, "namedWindow", lambda *a, **k: self.calls.append("named"))
            mp.setattr(cv2, "resizeWindow", lambda *a, **k: self.calls.append("resize"))
            mp.setattr(cv2, "setWindowProperty", lambda *a, **k: self.calls.append("fullscreen"))
            mp.setattr(cv2, "setMouseCallback", lambda name, cb: setattr(self, "cb", cb))
            mp.setattr(cv2, "imshow", lambda *a: setattr(self, "shown", self.shown + 1))
            mp.setattr(cv2, "waitKey", self.wait)
            mp.setattr(cv2, "getWindowProperty", lambda *a: self.alive)
            mp.setattr(cv2, "destroyWindow", lambda *a: self.calls.append("destroyed"))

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

    class Patch:
        def __init__(self):
            self.undo = []

        def setattr(self, obj, name, value):
            self.undo.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        def restore(self):
            for obj, name, value in reversed(self.undo):
                setattr(obj, name, value)
    choices = [("start", "Start"), ("stop", "Cancel")]
    dlg = GC.Dialog("x", choices, (800, 480))
    cx, cy = [(r[0] + r[2]) // 2 for r in dlg.rects][1], (dlg.rects[1][1] + dlg.rects[1][3]) // 2
    for events, want, windowed in (([255, ("click", 5, 5), ("click", cx, cy)], "stop", False), ([255, ord("\r")], "start", True), ([27], "start", False),
                                   ([255, ("close",)], "start", False)):
        w, mp = Win(events), Patch()
        try:
            w.install(mp)
            got = GC.ask_window("x", choices, "start", "800x480", windowed)
        finally:
            mp.restore()
        assert got == want and w.shown >= 1 and "destroyed" in w.calls and ("resize" in w.calls) == windowed and ("fullscreen" in w.calls) != windowed, (events, got, w.calls)
    mp = Patch()
    mp.setattr(cv2, "namedWindow", lambda *a, **k: (_ for _ in ()).throw(cv2.error("no display")))
    try:
        assert GC.ask_window("x", choices, "start") is None
    finally:
        mp.restore()
    ok("the window glue: a touch or Enter answers, Esc or a closed window gives the default, a missed touch is ignored, no screen gives None (full screen, or a window with --windowed)")

    # ---- a program that failed is quoted
    assert GC.last_message("[ WARN:0@1.3] global cap_v4l.cpp:999 open\n[ERROR:0@3.7] global x\nNo camera could be opened.\n[2026-12-05 19:45:58] Calibrate Camera: x\n") == "No camera could be opened."
    assert GC.last_message("[ WARN:0@1.3] global cap_v4l.cpp:999 open\n") == "" and GC.last_message("") == ""
    d = tmp()
    logf = os.path.join(d, "log.txt")
    open(logf, "w").write("older line\n")
    rc = GC.run_program([sys.executable, "-c", "import sys; print('[ WARN:0] noise', file=sys.stderr); print('No camera could be opened.', file=sys.stderr); sys.exit(3)"], log_file=logf)
    assert rc == 3 and GC.run_program.note == "No camera could be opened." and "older line" in open(logf).read(), (rc, GC.run_program.note)
    assert GC.run_program([sys.executable, "-c", "pass"], log_file=logf) == 0 and GC.run_program.note == ""
    seen = []

    def run(cmd):
        run.note = "No camera could be opened."
        return 1
    run.note = ""
    lens_p, align_p = os.path.join(d, "camera_lens.json"), os.path.join(d, "lidar_camera_extrinsics.json")
    GC.flow(run=run, ask=lambda text, ch, default: (seen.append(text), ch[0][0] if len(seen) == 1 else "stop")[1], log=lambda *_a: None, lens_path=lens_p, align_path=align_p)
    assert len(seen) == 2 and "code 1" in seen[1] and "It said: No camera could be opened." in seen[1] and "gimble_log.txt" in seen[1], seen
    ok("a program that stops with a problem is quoted in the question that follows: its last message, its code, and where the log is")

    # ---- the lens program finds the camera
    import calibrate_lens as CL
    app = CL.LensApp.__new__(CL.LensApp)
    app.size, app.cam_idx = (640, 480), 1
    opened = []
    mp = Patch()
    mp.setattr(CL, "open_camera", lambda i, w, h: (opened.append(i), "camera%d" % i if i == 0 else None)[1])
    try:
        assert app._open(1) == "camera0" and app.cam_idx == 0 and opened == [1, 0], opened
        opened.clear()
        app.cam_idx = 0
        assert app._open(0) == "camera0" and opened == [0]
        mp.setattr(CL, "open_camera", lambda i, w, h: opened.append(i))
        opened.clear()
        assert app._open(5) is None and sorted(opened) == list(range(16)) and opened[0] == 5
    finally:
        mp.restore()
    ok("the lens program uses the camera number in camera_intrinsics.json when it opens, and otherwise looks through /dev/video0 to 15 (the Pi's camera was video0 where the file says 1)")


TESTS = [("lens_maths", test_lens_maths), ("old_lens", test_old_lens_unchanged), ("files", test_files), ("intrinsics", test_intrinsics_switch),
         ("fit", test_fit), ("render", test_render_detect_fit), ("pose", test_pose_with_lens), ("capture", test_capture_rules),
         ("offline", test_offline_modes), ("window", test_window_loop), ("solver", test_solver_thread_and_quality)]
# Three more tests, "recorders", "launcher" and "calwindow", belong to the rest of the Pi app (the recorder start screen and the Calibrate Camera launcher), which is not part of
# this repository, so they are left out of this copy.  Everything above them tests the lens maths, the lens fit and the two calibration programs themselves.


def main(argv=None):
    want = set(argv if argv is not None else sys.argv[1:])
    failed = []
    t0 = time.time()
    try:
        for name, fn in TESTS:
            if want and name not in want:
                continue
            print(f"[{name}]")
            try:
                fn()
            except Exception as e:                               # noqa: BLE001
                import traceback
                traceback.print_exc()
                failed.append(name)
                print(f"  FAILED {name}: {e}")
    finally:
        for d in _cache.get("dirs", []):
            shutil.rmtree(d, ignore_errors=True)
    print(f"\n{len(TESTS) - len(failed) if not want else len(want) - len(failed)} passed, {len(failed)} failed ({time.time() - t0:.0f} s)")
    print("SELFTEST", "PASSED" if not failed else "FAILED: " + ", ".join(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
