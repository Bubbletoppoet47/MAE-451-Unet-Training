"""
measure_targets.py

Measure how your four printed ArUco squares sit on the wall, from one ordinary
phone photo (JPG/PNG). You mark the corners of each black square by hand, tell
the tool the real edge length of the squares (measure one with a ruler), and it
works out the distances between the squares - correcting for the camera angle.

How it gets real-world lengths from a photo
-------------------------------------------
Everything lies on one flat wall, so image and wall are related by a
perspective transform (a homography). A square of known edge length whose four
corners you've marked pins that transform down exactly. If you tick several
squares as "reference", they are all fitted together (least squares), which
averages out corner-placement error and is noticeably more accurate than using
one square - so tick all four unless one looks bad.

Workflow
--------
  1. Open image...        (file browser)
  2. Type the square edge length (measure a printed square with a ruler) and
     pick in or cm.
  3. For each ID: press "Place", then click its corners in this order:
         top-left, top-right, bottom-right, bottom-left
     "Top" means the side where the TOP arrow printed on the page points.
     Drag any corner handle afterwards to fine-tune. Zoom in first!
  4. Tick the lines you want measured (top-left corner to top-left corner).
  5. Calculate - review lengths (tick in and/or cm). Shows fit quality.
  6. Save - writes target_layout.json (and an annotated PNG) next to the image.

Mouse / keys
------------
  wheel or + / -    zoom (around the cursor)        F   fit to window
  left-drag         move a corner handle (or pan if you grab empty space)
  right/middle-drag pan          arrow keys  pan          Esc  cancel placing

Needs: numpy, pillow, scipy (scipy optional, only for multi-square fit), opencv-python
    pip install numpy pillow scipy opencv-python
"""
import json  # reads and writes the layout and corner files
import math  # angles
import os  # file names
import sys  # the photo named on the command line

import numpy as np  # numpy: arrays

MM_PER_IN = 25.4  # millimetres in an inch
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]  # every pair of squares that can be measured between
CORNER_NAMES = ["top-left", "top-right", "bottom-right", "bottom-left"]  # the order the corners are clicked in
ID_COLORS = ["#ff5050", "#40c040", "#4090ff", "#ffb000"]  # one colour for each square


# ---------------------------------------------------------------------------
# Geometry (no GUI - unit-testable)
# ---------------------------------------------------------------------------


def apply_h(H, pts):
    # N points, each with two numbers.
    pts = np.asarray(pts, float).reshape(-1, 2)
    # Add a 1 to each point and multiply by the transform.
    p = np.hstack([pts, np.ones((len(pts), 1))]) @ H.T
    # Divide by the last number to get back to two coordinates.
    return p[:, :2] / p[:, 2:3]


def square_corners(s):
    # The corners of a square of side s: top-left, top-right, bottom-right, bottom-left.
    return np.array([[0, 0], [s, 0], [s, s], [0, s]], float)


def rigid_fit(src, dst):
    """Rotation+translation mapping src -> dst (2D Procrustes, no scale)."""
    # The centre of each set of points.
    cs, cd = src.mean(0), dst.mean(0)
    # The best turn between them, found with a singular value decomposition.
    U, _, Vt = np.linalg.svd((src - cs).T @ (dst - cd))
    # The rotation.
    R = Vt.T @ U.T
    # That came out as a mirror image: flip it back into a true rotation.
    if np.linalg.det(R) < 0:
        Vt[-1] *= -1
        R = Vt.T @ U.T
    # The rotation, and the shift that lines up the centres.
    return R, cd - R @ cs


def fit_wall_transform(ref_corners_px, s_mm):
    """
    ref_corners_px: {id: (4,2) image corners TL,TR,BR,BL} for the reference squares.
    Returns dict with:
      G       wall(mm) -> image(px) homography
      Ginv    image -> wall
      frame_id  first reference id (its top-left is the wall origin, its top edge is +x)
      rms_px  reprojection error over reference corners
    """
    # OpenCV makes the perspective transform.
    import cv2
    # The reference squares' numbers, in order.
    ids = sorted(ref_corners_px)
    # None were chosen: stop.
    if not ids:
        raise ValueError("no reference squares selected")
    # A real square of side s_mm, in millimetres.
    q = square_corners(s_mm)
    # The first reference square's corners in the photo.
    c0 = np.asarray(ref_corners_px[ids[0]], float)
    # The transform from the real square to the photo, worked out from that square alone.
    G0 = cv2.getPerspectiveTransform(q.astype(np.float32), c0.astype(np.float32))
    # Scale it so the bottom-right number is 1.
    G0 = G0 / G0[2, 2]
    # One reference square: that transform is the answer.
    if len(ids) == 1:
        G = G0
        # The only square sits at the origin, not turned.
        poses = {ids[0]: (0.0, 0.0, 0.0)}
    else:
        try:
            # The solver that fits all the squares together.
            from scipy.optimize import least_squares
        except ImportError:
            # scipy is missing: say so...
            print("[warn] scipy not installed - using only the first reference square. "
                  "pip install scipy for the multi-square fit.")
            # ...and use only the first square.
            return fit_wall_transform({ids[0]: ref_corners_px[ids[0]]}, s_mm)
        # The transform back from the photo to the wall.
        Ginv0 = np.linalg.inv(G0)
        # Start guesses for each other square: shift across, shift down, and turn.
        p0 = []
        # Each of the other reference squares.
        for k in ids[1:]:
            # Its corners on the wall, as the first square's transform sees them.
            w = apply_h(Ginv0, ref_corners_px[k])
            # The turn and shift that move a perfect square onto them.
            R, t = rigid_fit(q, w)
            # Keep the shift and the turn angle.
            p0 += [t[0], t[1], math.atan2(R[1, 0], R[0, 0])]

        # Split the unknowns into the transform (8 numbers, the 9th is 1) and the squares' shifts and turns.
        def unpack(x):
            H = np.append(x[:8], 1.0).reshape(3, 3)
            return H, x[8:]

        # The error of every reference corner for a guess x.
        def resid(x):
            H, p = unpack(x)
            out = []
            # Each reference square.
            for n, k in enumerate(ids):
                # The first one sits at the origin.
                if n == 0:
                    w = q
                else:
                    # The others: their shift and turn.
                    tx, ty, th = p[3 * (n - 1): 3 * n]
                    # The cosine and sine of the turn.
                    c, s_ = math.cos(th), math.sin(th)
                    # A perfect square, turned and shifted.
                    w = q @ np.array([[c, s_], [-s_, c]]) + [tx, ty]
                # Where the guess puts its corners in the photo, minus where they were clicked.
                out.append((apply_h(H, w) - np.asarray(ref_corners_px[k], float)).ravel())
            # All the errors in one list.
            return np.concatenate(out)

        # The start guess: the first transform and the other squares' shifts and turns.
        x0 = np.concatenate([G0.ravel()[:8], p0])
        # Adjust everything to make the errors as small as possible (Levenberg-Marquardt).
        sol = least_squares(resid, x0, x_scale="jac", method="lm")
        # The fitted transform and the squares' shifts and turns.
        G, p = unpack(sol.x)
        # The first square is at the origin...
        poses = {ids[0]: (0.0, 0.0, 0.0)}
        # ...and the others are at their fitted shifts and turns.
        for n, k in enumerate(ids[1:]):
            poses[k] = tuple(p[3 * n: 3 * n + 3])
    # The error at each reference corner, collected below.
    r = []
    # Each reference square.
    for k in ids:
        tx, ty, th = poses[k]
        c, s_ = math.cos(th), math.sin(th)
        # Its corners on the wall.
        w = q @ np.array([[c, s_], [-s_, c]]) + [tx, ty]
        # The difference between where they land in the photo and where they were clicked.
        r.append((apply_h(G, w) - np.asarray(ref_corners_px[k], float)).ravel())
    # The root-mean-square error, in pixels.
    rms = float(np.sqrt(np.mean(np.concatenate(r) ** 2)))
    # The transform, its inverse, the first square's number, the error and the squares' poses.
    return dict(G=G, Ginv=np.linalg.inv(G), frame_id=ids[0], rms_px=rms, poses=poses)


def measure(corners_px, ref_ids, s_mm, pairs):
    """Full calculation. corners_px: {id: (4,2)} for every placed square."""
    # Fit the wall transform to the reference squares.
    fit = fit_wall_transform({k: corners_px[k] for k in ref_ids}, s_mm)
    # Every square's corners on the wall, in millimetres.
    wall = {k: apply_h(fit["Ginv"], c) for k, c in corners_px.items()}
    # The four edge lengths of each square.
    sides = {}
    for k, w in wall.items():
        # The distance from each corner to the next.
        sides[k] = [float(np.linalg.norm(w[(i + 1) % 4] - w[i])) for i in range(4)]
    # The distance between top-left corners, for each chosen pair.
    dists = {}
    for a, b in pairs:
        # Only when both squares were placed.
        if a in wall and b in wall:
            dists[(a, b)] = float(np.linalg.norm(wall[a][0] - wall[b][0]))
    # How far each square is turned on the wall.
    rot = {}
    for k, w in wall.items():
        # The square's top edge.
        e = w[1] - w[0]
        # Its angle, in degrees.
        rot[k] = math.degrees(math.atan2(e[1], e[0]))
    return dict(fit=fit, wall=wall, sides=sides, dists=dists, rot_deg=rot)


# ---------------------------------------------------------------------------
# GUI
# ---------------------------------------------------------------------------


def run_gui(image_path=None, mainloop=True):
    # The window toolkit.
    import tkinter as tk
    # File pickers, message boxes and the themed widgets.
    from tkinter import filedialog, messagebox, ttk

    # Pillow: opening, cropping and drawing pictures.
    from PIL import Image, ImageDraw, ImageOps, ImageTk

    # Allow very large photos.
    Image.MAX_IMAGE_PIXELS = None

    # The whole window.
    class App:
        def __init__(self, root):
            self.root = root
            # The window's title and size.
            root.title("Measure ArUco targets from a photo")
            root.geometry("1400x860")
            # The photo at full size, once it is loaded.
            self.img = None
            # A smaller copy, for fast drawing when zoomed out.
            self.small = None
            # How much smaller that copy is.
            self.small_f = 1.0
            # The photo's file.
            self.path = None
            self.z = 1.0                     # screen px per image px
            self.ox = self.oy = 0.0          # image coords at canvas top-left
            self.pts = {i: [] for i in range(4)}   # image px, TL,TR,BR,BL
            self.placing = None              # (id, n_done)
            self.drag = None                 # ("pt", id, idx) | ("pan", x, y, ox, oy)
            # The picture drawn on the canvas (kept so it is not thrown away).
            self.photo = None
            # The result of the last calculation.
            self.calc = None
            # Make the buttons and the canvas.
            self._build()
            # The keys: + zooms in, - zooms out, F fits the photo, Esc cancels placing.
            root.bind("<plus>", lambda e: self.zoom_by(1.25))
            root.bind("<equal>", lambda e: self.zoom_by(1.25))
            root.bind("<KP_Add>", lambda e: self.zoom_by(1.25))
            root.bind("<minus>", lambda e: self.zoom_by(0.8))
            root.bind("<KP_Subtract>", lambda e: self.zoom_by(0.8))
            root.bind("<underscore>", lambda e: self.zoom_by(0.8))
            root.bind("<f>", lambda e: self.fit())
            root.bind("<F>", lambda e: self.fit())
            root.bind("<Escape>", lambda e: self.cancel_place())
            # The arrow keys pan by 60 pixels.
            for key, dx, dy in (("<Left>", -60, 0), ("<Right>", 60, 0), ("<Up>", 0, -60), ("<Down>", 0, 60)):
                root.bind(key, lambda e, dx=dx, dy=dy: self.pan_px(dx, dy))
            # A photo was named on the command line: load it just after the window opens.
            if image_path:
                root.after(100, lambda: self.load(image_path))

        # ---- layout ----
        def _build(self):
            root = self.root
            # The panel on the right with the controls.
            side = ttk.Frame(root, padding=8)
            side.pack(side="right", fill="y")
            # The big drawing area on the left, where the photo is shown.
            self.canvas = tk.Canvas(root, bg="#202020", highlightthickness=0, cursor="arrow")
            self.canvas.pack(side="left", fill="both", expand=True)
            # Mouse events: resizing redraws, the left button places and drags, the other buttons pan, the wheel zooms.
            self.canvas.bind("<Configure>", lambda e: self.redraw())
            self.canvas.bind("<ButtonPress-1>", self.on_down)
            self.canvas.bind("<B1-Motion>", self.on_move)
            self.canvas.bind("<ButtonRelease-1>", self.on_up)
            for b in (2, 3):
                self.canvas.bind(f"<ButtonPress-{b}>", self.pan_start)
                self.canvas.bind(f"<B{b}-Motion>", self.pan_move)
            self.canvas.bind("<MouseWheel>", self.on_wheel)
            self.canvas.bind("<Button-4>", lambda e: self.zoom_by(1.25, e.x, e.y))
            self.canvas.bind("<Button-5>", lambda e: self.zoom_by(0.8, e.x, e.y))

            # The button that chooses a photo, and the label that names it.
            ttk.Button(side, text="Open image...", command=self.open_dialog).pack(fill="x")
            self.lbl_file = ttk.Label(side, text="(no image)", wraplength=300)
            self.lbl_file.pack(fill="x", pady=(2, 8))

            # The box for the real edge length of a square, and its unit.
            f = ttk.LabelFrame(side, text="Square edge length (real, measured)", padding=6)
            f.pack(fill="x")
            # The typed number (7.0 to start with).
            self.edge_var = tk.StringVar(value="7.0")
            ttk.Entry(f, textvariable=self.edge_var, width=9).pack(side="left")
            # Inches or centimetres (inches to start with).
            self.edge_unit = tk.StringVar(value="in")
            ttk.Radiobutton(f, text="in", variable=self.edge_unit, value="in").pack(side="left", padx=6)
            ttk.Radiobutton(f, text="cm", variable=self.edge_unit, value="cm").pack(side="left")

            # A row for each of the four squares: its colour, a "ref" box, Place, Clear and a count of corners placed.
            f = ttk.LabelFrame(side, text="ID squares  (corners: TL, TR, BR, BL)", padding=6)
            f.pack(fill="x", pady=8)
            # The "ref" tick boxes and the count labels.
            self.ref_vars, self.status_lbls = [], []
            for i in range(4):
                row = ttk.Frame(f)
                row.pack(fill="x", pady=1)
                tk.Label(row, text=f" ID {i} ", bg=ID_COLORS[i], fg="black", width=6).pack(side="left")
                # Every square starts as a reference.
                v = tk.BooleanVar(value=True)
                self.ref_vars.append(v)
                ttk.Checkbutton(row, text="ref", variable=v).pack(side="left", padx=2)
                ttk.Button(row, text="Place", width=6, command=lambda i=i: self.start_place(i)).pack(side="left")
                ttk.Button(row, text="Clear", width=6, command=lambda i=i: self.clear_id(i)).pack(side="left", padx=2)
                lb = ttk.Label(row, text="0/4")
                lb.pack(side="left", padx=4)
                self.status_lbls.append(lb)
            # A note under the rows.
            ttk.Label(f, text="ref = use this square to set scale & angle", foreground="#777").pack(anchor="w")

            # Tick boxes for the lines to measure, two to a row.
            f = ttk.LabelFrame(side, text="Lines (top-left to top-left)", padding=6)
            f.pack(fill="x")
            self.pair_vars = {}
            for n, (a, b) in enumerate(PAIRS):
                v = tk.BooleanVar(value=True)
                self.pair_vars[(a, b)] = v
                ttk.Checkbutton(f, text=f"ID {a} to ID {b}", variable=v, command=self.redraw).grid(
                    row=n // 2, column=n % 2, sticky="w", padx=4)

            # Tick boxes for showing inches, centimetres or both.
            f = ttk.LabelFrame(side, text="Show results in", padding=6)
            f.pack(fill="x", pady=8)
            self.show_in = tk.BooleanVar(value=True)
            self.show_cm = tk.BooleanVar(value=True)
            ttk.Checkbutton(f, text="inches", variable=self.show_in, command=self.show_results).pack(side="left")
            ttk.Checkbutton(f, text="cm", variable=self.show_cm, command=self.show_results).pack(side="left", padx=10)

            # The Calculate and Save buttons (Save stays off until there is something to save).
            row = ttk.Frame(side)
            row.pack(fill="x")
            ttk.Button(row, text="Calculate", command=self.calculate).pack(side="left", expand=True, fill="x")
            self.btn_save = ttk.Button(row, text="Save...", command=self.save, state="disabled")
            self.btn_save.pack(side="left", expand=True, fill="x", padx=(6, 0))

            # The zoom buttons and the zoom level.
            row = ttk.Frame(side)
            row.pack(fill="x", pady=6)
            ttk.Button(row, text="-", width=4, command=lambda: self.zoom_by(0.8)).pack(side="left")
            ttk.Button(row, text="+", width=4, command=lambda: self.zoom_by(1.25)).pack(side="left", padx=4)
            ttk.Button(row, text="Fit", width=5, command=self.fit).pack(side="left")
            self.lbl_zoom = ttk.Label(row, text="")
            self.lbl_zoom.pack(side="left", padx=8)

            # The text box that shows the results, with a scrollbar.
            box = ttk.Frame(side)
            box.pack(fill="both", expand=True)
            sb = ttk.Scrollbar(box, orient="vertical")
            self.txt = tk.Text(box, width=44, height=14, font=("Consolas", 9), state="disabled",
                               bg="#f4f4f4", yscrollcommand=sb.set)
            sb.config(command=self.txt.yview)
            sb.pack(side="right", fill="y")
            self.txt.pack(side="left", fill="both", expand=True)
            # The line of advice at the bottom.
            self.status = ttk.Label(side, text="Open an image to begin.", wraplength=320, foreground="#0050a0")
            self.status.pack(fill="x", pady=(6, 0))

        # ---- image & view ----
        def open_dialog(self):
            # Ask which photo to open.
            p = filedialog.askopenfilename(
                title="Choose the photo",
                filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.tif *.tiff"), ("All files", "*.*")])
            # It was not cancelled.
            if p:
                self.load(p)

        def load(self, path):
            try:
                # Open the photo...
                im = Image.open(path)
                # ...turn it the way the camera meant it to be seen, and use plain colour.
                im = ImageOps.exif_transpose(im).convert("RGB")
            except Exception as e:   # noqa: BLE001
                # Say why it could not be opened.
                messagebox.showerror("Can't open image", str(e))
                return
            # Keep the photo and its file.
            self.img, self.path = im, path
            # A smaller copy is made when the photo is over 2400 pixels.
            f = min(1.0, 2400.0 / max(im.size))
            self.small_f = f
            # The smaller copy (or the photo itself when it is small enough).
            self.small = im.resize((max(1, int(im.width * f)), max(1, int(im.height * f))), Image.LANCZOS) \
                if f < 1.0 else im
            # No corners placed yet.
            self.pts = {i: [] for i in range(4)}
            # No results yet.
            self.calc = None
            # Nothing to save yet.
            self.btn_save.config(state="disabled")
            # Show the file name and size.
            self.lbl_file.config(text=os.path.basename(path) + f"  ({im.width}x{im.height})")
            # The file that may hold corners saved earlier for this photo.
            side = self.sidecar()
            # There is one: load it.
            if os.path.exists(side):
                try:
                    with open(side) as fh:
                        d = json.load(fh)
                    # The saved corners of each square.
                    for k, v in d.get("points_px", {}).items():
                        self.pts[int(k)] = [tuple(p) for p in v]
                    # The saved edge length and unit.
                    if "edge_length" in d:
                        self.edge_var.set(str(d["edge_length"]))
                        self.edge_unit.set(d.get("edge_unit", "in"))
                    # Tell the person.
                    self.set_status("Loaded saved corner positions for this photo.")
                except (OSError, ValueError):
                    # A damaged file: carry on without it.
                    pass
            else:
                # No saved file: tell the person where to start.
                self.set_status("Zoom in, press Place for ID 0, then click its 4 corners: TL, TR, BR, BL.")
            # Update the 0/4 counts.
            self.refresh_counts()
            # Let the window settle so its size is known...
            self.root.update_idletasks()
            # ...then fit the photo to it.
            self.fit()

        def sidecar(self):
            # The photo's name with _targets_points.json in place of its ending.
            return os.path.splitext(self.path)[0] + "_targets_points.json"

        def fit(self):
            # There is no photo yet.
            if self.img is None:
                return
            # The canvas's width and height (at least 50).
            cw, ch = max(self.canvas.winfo_width(), 50), max(self.canvas.winfo_height(), 50)
            # The zoom that makes the whole photo fit.
            self.z = min(cw / self.img.width, ch / self.img.height)
            # Centre it across...
            self.ox = -(cw / self.z - self.img.width) / 2
            # ...and down.
            self.oy = -(ch / self.z - self.img.height) / 2
            self.redraw()

        def to_img(self, x, y):
            # A screen position to a photo position.
            return self.ox + x / self.z, self.oy + y / self.z

        def to_scr(self, X, Y):
            # A photo position to a screen position.
            return (X - self.ox) * self.z, (Y - self.oy) * self.z

        def zoom_by(self, k, x=None, y=None):
            if self.img is None:
                return
            # The canvas size.
            cw, ch = self.canvas.winfo_width(), self.canvas.winfo_height()
            # No point given: zoom about the middle.
            if x is None:
                x, y = cw / 2, ch / 2
            # The photo point under that screen point.
            X, Y = self.to_img(x, y)
            # Zoom by k, between 2 % and 4000 %.
            self.z = float(np.clip(self.z * k, 0.02, 40.0))
            # Shift the view so the same photo point stays under the cursor.
            self.ox, self.oy = X - x / self.z, Y - y / self.z
            self.redraw()

        def on_wheel(self, e):
            # The wheel up zooms in, down zooms out, about the cursor.
            self.zoom_by(1.25 if e.delta > 0 else 0.8, e.x, e.y)

        def pan_px(self, dx, dy):
            # Move the view by that many screen pixels across...
            self.ox += dx / self.z
            # ...and down.
            self.oy += dy / self.z
            self.redraw()

        def pan_start(self, e):
            # Remember where the pan began.
            self.drag = ("pan", e.x, e.y, self.ox, self.oy)

        def pan_move(self, e):
            # Only while a pan is under way.
            if self.drag and self.drag[0] == "pan":
                # Where it began.
                _, x0, y0, ox0, oy0 = self.drag
                # Move the view by how far the mouse has gone, the opposite way.
                self.ox = ox0 - (e.x - x0) / self.z
                self.oy = oy0 - (e.y - y0) / self.z
                self.redraw()

        # ---- drawing ----
        def redraw(self):
            c = self.canvas
            # Clear the canvas.
            c.delete("all")
            # There is no photo: show a hint.
            if self.img is None:
                c.create_text(20, 20, anchor="nw", fill="#aaa",
                              text="Click 'Open image...' to choose your phone photo.")
                return
            # The canvas size.
            cw, ch = c.winfo_width(), c.winfo_height()
            # The part of the photo the canvas shows: top-left...
            x0, y0 = self.to_img(0, 0)
            # ...and bottom-right.
            x1, y1 = self.to_img(cw, ch)
            # Cut that part down to the photo's edges.
            X0, Y0 = max(0.0, x0), max(0.0, y0)
            X1, Y1 = min(float(self.img.width), x1), min(float(self.img.height), y1)
            # Some of the photo is in view.
            if X1 > X0 and Y1 > Y0:
                # Use the smaller copy when zoomed out, the full photo when zoomed in.
                src, f = (self.small, self.small_f) if self.z <= self.small_f else (self.img, 1.0)
                # Cut out the part that is in view.
                crop = src.crop((int(X0 * f), int(Y0 * f), math.ceil(X1 * f), math.ceil(Y1 * f)))
                # Its exact top-left and bottom-right in the photo, rounded to whole pixels of the copy.
                cx0, cy0 = int(X0 * f) / f, int(Y0 * f) / f
                cx1, cy1 = math.ceil(X1 * f) / f, math.ceil(Y1 * f) / f
                # The size it will have on the screen.
                sw, sh = max(1, round((cx1 - cx0) * self.z)), max(1, round((cy1 - cy0) * self.z))
                # Show hard pixels when zoomed in a lot, smooth ones when not.
                res = Image.NEAREST if self.z > 3 else Image.BILINEAR
                # Resize it into a picture Tk can draw (kept so it stays alive).
                self.photo = ImageTk.PhotoImage(crop.resize((sw, sh), res))
                # Where it goes on the screen.
                sx, sy = self.to_scr(cx0, cy0)
                # Draw it.
                c.create_image(sx, sy, image=self.photo, anchor="nw")
            # squares
            for i in range(4):
                # The corners placed for this square.
                p = self.pts[i]
                # Its colour.
                col = ID_COLORS[i]
                # The corners in screen positions.
                sp = [self.to_scr(*q) for q in p]
                # Two or more: draw the outline.
                if len(sp) >= 2:
                    # Close the outline when all four are placed.
                    poly = sp + ([sp[0]] if len(sp) == 4 else [])
                    c.create_line(*[v for q in poly for v in q], fill=col, width=2)
                # Mark each corner: a circle (bigger for the first), a cross and a label.
                for k, (sx, sy) in enumerate(sp):
                    r = 6 if k else 8
                    c.create_oval(sx - r, sy - r, sx + r, sy + r, outline=col, width=2)
                    c.create_line(sx - 12, sy, sx + 12, sy, fill=col)
                    c.create_line(sx, sy - 12, sx, sy + 12, fill=col)
                    c.create_text(sx + 12, sy - 12, text=f"{i}{['TL','TR','BR','BL'][k]}", fill=col,
                                  anchor="sw", font=("Segoe UI", 9, "bold"))
            # measurement lines
            for (a, b), v in self.pair_vars.items():
                # Only ticked pairs whose squares both have corners placed.
                if v.get() and self.pts[a] and self.pts[b]:
                    # The two top-left corners on the screen.
                    (ax, ay), (bx, by) = self.to_scr(*self.pts[a][0]), self.to_scr(*self.pts[b][0])
                    # A dashed line between them.
                    c.create_line(ax, ay, bx, by, fill="#00e5ff", width=2, dash=(6, 3))
                    # Its label: the two numbers...
                    txt = f"{a}-{b}"
                    # ...and the length, once it has been calculated.
                    if self.calc and (a, b) in self.calc["dists"]:
                        txt += "  " + self.fmt_len(self.calc["dists"][(a, b)])
                    # Draw the label in the middle of the line.
                    c.create_text((ax + bx) / 2, (ay + by) / 2 - 8, text=txt, fill="#00e5ff",
                                  font=("Segoe UI", 10, "bold"))
            # Show the zoom level.
            self.lbl_zoom.config(text=f"{self.z * 100:.0f}%")

        # ---- placing / dragging ----
        def start_place(self, i):
            if self.img is None:
                self.set_status("Open an image first.")
                return
            # Start this square's corners afresh.
            self.pts[i] = []
            # Now placing square i, with no corners done.
            self.placing = (i, 0)
            # A crosshair cursor.
            self.canvas.config(cursor="crosshair")
            # Ask for the first corner.
            self.set_status(f"ID {i}: click the {CORNER_NAMES[0].upper()} corner (zoom in with + / wheel first).")
            self.refresh_counts()
            self.redraw()

        def cancel_place(self):
            # Stop placing.
            self.placing = None
            self.canvas.config(cursor="arrow")
            self.set_status("Placement cancelled.")

        def clear_id(self, i):
            # Forget its corners.
            self.pts[i] = []
            # Cancel the placing if it was this square.
            if self.placing and self.placing[0] == i:
                self.cancel_place()
            # The old results no longer hold.
            self.calc = None
            self.refresh_counts()
            self.redraw()

        def hit(self, x, y):
            # The nearest corner within 12 screen pixels.
            best, bd = None, 12.0
            for i in range(4):
                for k, q in enumerate(self.pts[i]):
                    sx, sy = self.to_scr(*q)
                    # How far the corner is from the click.
                    d = math.hypot(sx - x, sy - y)
                    # Closer than the best so far.
                    if d < bd:
                        best, bd = (i, k), d
            # (square number, corner number), or None.
            return best

        def on_down(self, e):
            if self.img is None:
                return
            # Placing corners: this click is the next one.
            if self.placing:
                # The square, and how many of its corners are done.
                i, n = self.placing
                # Add the click, as a photo position.
                self.pts[i].append(self.to_img(e.x, e.y))
                n += 1
                # All four placed: finished.
                if n >= 4:
                    self.placing = None
                    self.canvas.config(cursor="arrow")
                    self.set_status(f"ID {i} placed. Drag corners to fine-tune, or Place the next ID.")
                else:
                    # Not finished: wait for the next corner.
                    self.placing = (i, n)
                    self.set_status(f"ID {i}: click the {CORNER_NAMES[n].upper()} corner.")
                # The old results no longer hold.
                self.calc = None
                self.refresh_counts()
                self.redraw()
                return
            # Not placing: did the click land on a corner?
            h = self.hit(e.x, e.y)
            if h:
                # Yes: start dragging that corner.
                self.drag = ("pt", h[0], h[1])
            else:
                # No: start panning.
                self.drag = ("pan", e.x, e.y, self.ox, self.oy)

        def on_move(self, e):
            if not self.drag:
                return
            # Dragging a corner: move it to the mouse.
            if self.drag[0] == "pt":
                _, i, k = self.drag
                self.pts[i][k] = self.to_img(e.x, e.y)
                self.calc = None
                self.redraw()
            else:
                # Panning.
                self.pan_move(e)

        def on_up(self, e):
            # The drag is over.
            self.drag = None

        def refresh_counts(self):
            for i in range(4):
                # Show how many of the 4 corners are placed.
                self.status_lbls[i].config(text=f"{len(self.pts[i])}/4")

        def set_status(self, s):
            # Show the message.
            self.status.config(text=s)

        # ---- calculation ----
        def edge_mm(self):
            try:
                # The typed number.
                v = float(self.edge_var.get())
            except ValueError:
                # It is not a number.
                return None
            # Zero or negative is not allowed.
            if v <= 0:
                return None
            # Convert to millimetres.
            return v * MM_PER_IN if self.edge_unit.get() == "in" else v * 10.0

        def calculate(self):
            # The edge length in millimetres.
            s = self.edge_mm()
            # Missing or not valid: ask for it.
            if s is None:
                messagebox.showwarning("Edge length", "Type the real square edge length (a positive number).")
                return
            # The squares that have all four corners placed.
            placed = {i: np.array(self.pts[i], float) for i in range(4) if len(self.pts[i]) == 4}
            # Those ticked as references.
            refs = [i for i in placed if self.ref_vars[i].get()]
            # No reference square: ask for one.
            if not refs:
                messagebox.showwarning("Reference", "Place at least one ID square and tick its 'ref' box.")
                return
            # The ticked pairs to measure.
            pairs = [p for p, v in self.pair_vars.items() if v.get()]
            # Do the calculation.
            self.calc = measure(placed, refs, s, pairs)
            # Keep the edge length and the reference list with the result.
            self.calc["s_mm"] = s
            self.calc["refs"] = refs
            # There is something to save now.
            self.btn_save.config(state="normal")
            self.show_results()
            self.redraw()

        def fmt_len(self, mm):
            parts = []
            # Inches, if ticked.
            if self.show_in.get():
                parts.append(f"{mm / MM_PER_IN:.3f} in")
            # Centimetres, if ticked.
            if self.show_cm.get():
                parts.append(f"{mm / 10:.2f} cm")
            # Both joined with a slash; millimetres when neither is ticked.
            return "  /  ".join(parts) if parts else f"{mm:.1f} mm"

        def show_results(self):
            # The results box.
            t = self.txt
            # Unlock it so the text can change...
            t.config(state="normal")
            # ...clear it...
            t.delete("1.0", "end")
            # Nothing has been calculated yet.
            if self.calc is None:
                t.insert("end", "Press Calculate to see lengths.")
            else:
                c = self.calc
                s = c["s_mm"]
                # The reference edge length.
                t.insert("end", f"Reference edge: {self.fmt_len(s)}\n")
                # The squares used and the fit error.
                t.insert("end", f"Refs used: {', '.join(map(str, c['refs']))}   "
                                f"fit error: {c['fit']['rms_px']:.2f} px\n")
                # Where the wall's origin is.
                t.insert("end", f"Wall origin: ID {c['fit']['frame_id']} top-left\n\n")
                # The distance for each chosen pair.
                t.insert("end", "Distances (top-left corners):\n")
                for (a, b), d in c["dists"].items():
                    t.insert("end", f"  ID {a}-{b}:  {self.fmt_len(d)}\n")
                # Each square's four measured edges, in the units that are ticked.
                t.insert("end", "\nSquare edge lengths measured\n(TOP, RIGHT, BOTTOM, LEFT):\n")
                for k in sorted(c["sides"]):
                    sd = c["sides"][k]
                    # Mark the reference squares.
                    tag = "ref" if k in c["refs"] else "   "
                    if self.show_in.get():
                        t.insert("end", f"  ID {k} {tag}: " + "  ".join(f"{x / MM_PER_IN:.3f}" for x in sd) + "  in\n")
                    if self.show_cm.get():
                        t.insert("end", f"  ID {k} {tag}: " + "  ".join(f"{x / 10:.2f}" for x in sd) + "  cm\n")
                # The edge furthest from the reference length, as a share of it.
                worst = max(abs(x - s) / s for sd in c["sides"].values() for x in sd)
                t.insert("end", f"\nWorst edge vs reference: {worst * 100:.2f}%\n")
                # How far each square is turned compared with the origin square.
                t.insert("end", "\nRotation vs ID %d (deg):\n" % c["fit"]["frame_id"])
                # The origin square's turn.
                r0 = c["rot_deg"][c["fit"]["frame_id"]]
                for k in sorted(c["rot_deg"]):
                    t.insert("end", f"  ID {k}: {c['rot_deg'][k] - r0:+.2f}\n")
                # Warn when only one reference square was used.
                if len(c["refs"]) == 1:
                    t.insert("end", "\n! Only ONE reference square: perspective is\n  extrapolated from a small target, so distances\n  can be off by 1-2%. Tick 'ref' on all four.\n")
                # Warn about large errors (over 3 pixels, or an edge more than 3 % out).
                if c["fit"]["rms_px"] > 3 or worst > 0.03:
                    t.insert("end", "\n! Large errors - re-check corner positions\n  (zoom in) or untick a bad 'ref'.\n")
            # Lock the box again.
            t.config(state="disabled")

        # ---- save ----
        def save(self):
            # Nothing to save.
            if self.calc is None or self.path is None:
                return
            c = self.calc
            # Offer target_layout.json next to the photo.
            default = os.path.join(os.path.dirname(self.path), "target_layout.json")
            # Ask where to save it.
            out = filedialog.asksaveasfilename(title="Save layout", initialfile="target_layout.json",
                                               initialdir=os.path.dirname(default),
                                               defaultextension=".json",
                                               filetypes=[("JSON", "*.json")])
            # It was cancelled.
            if not out:
                return
            # What goes in the layout file: the photo, the wall frame, the edge length, the fit error, each square's corners and edges, the distances and the clicked points.
            data = dict(
                image=os.path.basename(self.path),
                wall_frame="millimetres; origin = top-left corner of ID %d; +x along that square's top edge; +y down"
                           % c["fit"]["frame_id"],
                square_edge_mm=c["s_mm"],
                reference_ids=c["refs"],
                fit_rms_px=c["fit"]["rms_px"],
                tags={str(k): dict(corners_mm=w.tolist(), edge_lengths_mm=c["sides"][k],
                                   rotation_vs_frame_deg=c["rot_deg"][k] - c["rot_deg"][c["fit"]["frame_id"]])
                      for k, w in c["wall"].items()},
                distances_mm={f"{a}-{b}": d for (a, b), d in c["dists"].items()},
                distances_in={f"{a}-{b}": d / MM_PER_IN for (a, b), d in c["dists"].items()},
                points_px={str(k): [list(p) for p in v] for k, v in self.pts.items() if v},
                edge_length=self.edge_var.get(), edge_unit=self.edge_unit.get(),
            )
            # Write the layout file.
            with open(out, "w") as f:
                json.dump(data, f, indent=2)
            # Write the clicked corners beside the photo, so they load next time.
            with open(self.sidecar(), "w") as f:
                json.dump(dict(points_px=data["points_px"], edge_length=data["edge_length"],
                               edge_unit=data["edge_unit"]), f, indent=2)
            # Also save a picture with the results drawn on it.
            png = os.path.splitext(out)[0] + "_annotated.png"
            self.annotated(png)
            # Tell the person what was saved.
            self.set_status(f"Saved {os.path.basename(out)} and {os.path.basename(png)}")

        def annotated(self, path):
            # Draw on a copy of the photo.
            im = self.img.copy()
            # The drawing tool.
            d = ImageDraw.Draw(im)
            # The line width: thicker for bigger photos.
            w = max(2, im.width // 700)
            for i in range(4):
                p = self.pts[i]
                # Squares with all four corners get an outline and a label.
                if len(p) == 4:
                    d.line(p + [p[0]], fill=ID_COLORS[i], width=w)
                    d.text((p[0][0] + 8, p[0][1] - 18), f"ID {i}", fill=ID_COLORS[i])
            # The ticked lines between squares.
            for (a, b), v in self.pair_vars.items():
                # Only where both squares are placed.
                if v.get() and len(self.pts[a]) == 4 and len(self.pts[b]) == 4:
                    # The two top-left corners.
                    pa, pb = self.pts[a][0], self.pts[b][0]
                    d.line([pa, pb], fill="#00e5ff", width=w)
                    # Write the length too, once it has been calculated.
                    if self.calc and (a, b) in self.calc["dists"]:
                        d.text(((pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2 - 14),
                               f"{a}-{b}: {self.calc['dists'][(a, b)] / MM_PER_IN:.2f} in", fill="#00e5ff")
            # Save the picture.
            im.save(path)

    # Open the window.
    root = tk.Tk()
    # Build the program inside it.
    app = App(root)
    # Unless told not to, run until the window is closed.
    if mainloop:
        root.mainloop()
    return root, app


# Run when the file is started directly.
if __name__ == "__main__":
    # Open the photo named on the command line, if there is one.
    run_gui(sys.argv[1] if len(sys.argv) > 1 else None)
