# The rig and how it was calibrated

This page describes the recording rig and the calibration of its camera lens and of the LiDAR-to-camera alignment. The report's Section 3 (Data and Rig, with 3.2 Lens and calibration) is the short version of this page. There are no pictures or recordings in this repository, so nothing here can be tried on our data; the programs are here so the method can be read, checked and used on another rig.

## The rig

| Part | What we used |
|---|---|
| Computer | Raspberry Pi 5, which only records (nothing is calculated on it) |
| Camera | A USB global-shutter camera with a fisheye lens, about $80 from Amazon. Pictures are 640 x 480. We did not record its maker or model, so none is given here. |
| LiDAR | Unitree L2 (about $419 when we checked), connected by Ethernet |
| Rate | 8 pictures per second. Every LiDAR packet and every IMU packet is saved as it arrives. |
| How it was moved | Held by hand and walked very slowly at a steady pace |
| Recorded places | 74 recordings around the ASU campus, Tempe Town Lake and in neighborhoods (mostly streets), with a lot of Tempe greenery, outdoor seating and busy outdoor spaces. None is on a beach, and we make no claim about beach performance. |

The camera sits about 16 cm from the center of the LiDAR. The recorder is in `pi/` (see `pi/README.md`); the dots are put on the pictures later, on the PC (`src/`, step 4 of the main README).

## The lens

A fisheye lens bends straight lines more and more toward the corners of the picture, so a plain pinhole model does not fit it. The calibrated model is the Kannala-Brandt fisheye model (the one in OpenCV's `cv2.fisheye`):

```
theta_d = theta * (1 + k1*theta^2 + k2*theta^4 + k3*theta^6 + k4*theta^8)
```

A ray at the angle `theta` from the optical axis lands at the distance `f * theta_d` from the picture center, along the direction of the ray. The file `pi/settings/camera_lens.json` has the result for our camera:

| | |
|---|---|
| Focal length fx, fy | 241.4, 240.6 pixels |
| Center | (295.6, 216.5) pixels |
| k1, k2, k3, k4 | 0.2188, 0.5440, -0.5401, 0.2038 |
| Valid out to | 64 degrees from the axis (the widest angle seen in the calibration pictures was 61) |
| Fitted on | 29 pictures of the wall target |
| Error | 0.324 pixels on those pictures, 0.328 pixels on pictures held back from the fit |

The older lens, `pi/settings/camera_intrinsics.json`, was measured with a checkerboard held in the middle of the picture. It is a radial-and-tangential model and is right only out to about 56 degrees from the axis; further out, LiDAR dots went missing or landed off the objects in the corners of the picture. On the same held-back pictures its error was 0.346 and 0.351 pixels when it was fitted the same way as the fisheye model. The older file is kept because the programs read the camera number from it and fall back to it when `camera_lens.json` is missing.

## The target

Four ArUco squares (4 x 4 pattern, IDs 0 to 3), each on its own printed page, are taped flat to a wall. The pages say that the black square is 7.00 in on a side; we measured the printed squares at 6.81 in (173.04 mm) and used that. The squares are at the corners of a rectangle about 1.12 m wide and 0.55 m high.

`measure_targets.py` works out the distances between the squares from one ordinary photograph of the wall. You mark the corners of each black square by hand and give the real edge length. Everything lies on one flat wall, so the photograph and the wall are related by a perspective transform, and squares of known size fix that transform; all four squares are fitted together by least squares. The fit to our four squares has an error of 1.6 pixels in the photograph. The result is `pi/settings/target_layout.json` (corner positions in millimetres, origin at the top-left corner of square 0).

## Step 1: the lens (`calibrate_lens.py`)

1. Hold the rig 0.4 to 1.3 m from the wall and move it so that the squares pass through every part of the picture, above all the corners and edges. Tilt it 20 to 40 degrees left, right, up and down between pictures. At least 2 squares must be in view.
2. The program finds the corners of the squares in each picture (automatic capture takes a picture when the squares hold still and show something new). From 12 pictures on, it fits the lens after every few new pictures and reports the error ring by ring from the center to the corners.
3. The fit (`lens_fit.py`) is a bundle adjustment: the lens (focal lengths, center, the four bend numbers) and the position of the camera in each picture are found together, so that the real corners on the wall, seen through the lens, land on the corners found in the picture. It uses scipy's robust least squares. It also estimates how far the corner detector pulls corners inward (one number), because left alone that bends the lens.
4. Both lens types, fisheye and the older radial-and-tangential type, are fitted. Every fifth picture is held back, and the models are compared on those pictures, split into three rings from the center to the corners (the center ring alone flatters every model). The model that is better in the outer ring is used.
5. Saving writes `settings/camera_lens.json` (the old file is kept as `.bak`) and `settings/gimble_calibration.json`.

Every picture and the corners found in it are kept in `calibration_data/lens_<time>/`, so the result can be recalculated without the camera.

## Step 2: the LiDAR alignment (`calibrate_lidar_camera.py`)

The alignment depends on the lens, so it is done after step 1.

1. The camera sees the four squares. Because their real positions on the wall are known, the camera can compute where the wall is relative to itself, as a plane (a direction and a distance).
2. The LiDAR sees the same wall as hundreds of points, and a plane fitted to them gives the wall in the LiDAR's own coordinates. The old alignment file (a rough one, a few degrees off, is enough) is used to pick out the wall points.
3. Each still capture gives one such pair of planes. Captures from different angles (10 to 20 degrees of yaw and pitch, different distances, at least 3 squares in view) give different pairs. The one rigid transform (a rotation and an offset) that makes all of them agree is the LiDAR-to-camera calibration.
4. From 6 views on, the solver runs after every capture and reports the uncertainty of each number. Our result, from 22 views: rotation uncertainty 0.28, 0.28 and 0.63 degrees, offset uncertainty 8.5, 9.9 and 3.6 mm, reduced chi-square 1.2. It is saved to `settings/lidar_camera_extrinsics.json`.

Facing a flat wall, distance along the viewing direction cannot be told apart from a constant range offset of the LiDAR. That does not matter for putting dots on the picture.

The LiDAR and the camera do not trigger each other. The time between a picture and the LiDAR points is handled when the dots are put on the pictures (report Section 3.4), not here.

## How to run the programs

The calibration programs were written to be started only from the Calibrate Camera launcher of our Pi app, which sets an environment variable. That launcher is not part of this repository, so set the variable yourself:

```
cd pi/app
GIMBLE_CALIBRATION=launcher python calibrate_lens.py                 # step 1, live camera
GIMBLE_CALIBRATION=launcher python calibrate_lens.py --images <folder> --size 640x480 --save
GIMBLE_CALIBRATION=launcher python calibrate_lens.py --solve-only ../calibration_data/lens_<time> --save
GIMBLE_CALIBRATION=launcher python calibrate_lidar_camera.py         # step 2, live camera and LiDAR
GIMBLE_CALIBRATION=launcher python calibrate_lidar_camera.py --solve-only ../calibration_data/<session> --save
python measure_targets.py                                            # the target layout, from one photograph
```

On Windows, set the variable first (`set GIMBLE_CALIBRATION=launcher`). The programs need numpy, scipy and opencv-python (with ArUco); the live windows are OpenCV windows, and `measure_targets.py` also needs tkinter and Pillow.

For another rig, `target_layout.json` must be made again (your printed squares, your wall), and `camera_lens.json` and `lidar_camera_extrinsics.json` will be different: they are valid only for our camera and our mounting.

## Which calibration is in which recording

A recording uses the newest calibration that is on the drive when it is started: a new calibration replaces the files in `settings/` and keeps the old ones as `.bak`. The recording's `meta.json` stores the numbers it used, and the dots are put on its pictures with those numbers. The numbers on this page are from the latest calibration, whose files carry the date stamp 2026-12-06 (the clock of the computer that saved them); the recordings of 1 to 3 December 2026 used the newest calibration that was on the drive when each was started.

## What was tested

- `python calib_selftest.py` (in `pi/app`) makes a made-up wall, camera and LiDAR, runs the alignment solver on them and checks that the known rotation and offset come back. It passed here (rotation error 0.20 degrees, offset error 2.7 mm on made-up data).
- `python lens_selftest.py` (in `pi/app`) tests the lens maths against OpenCV, the lens fit on simulated corners (within 0.70 pixels of the true lens over 0 to 65 degrees; a 0.3 pixel inward pull of every corner is measured and does not bend the lens), the detection of squares in rendered pictures, the saving and reading of the files, and the offline modes. All 11 tests passed here. The three tests of the rest of our Pi app (the recorder start screen and the launcher) are not in this copy.
- Both ran on a Linux computer without a camera, a screen or a LiDAR, with made-up data and OpenCV 5.0.0.

What was **not** tested here: the programs with a real camera, a real LiDAR or the Raspberry Pi (the numbers above are from our real calibration session, which ran on the Pi); `measure_targets.py` (its window needs someone to click the corners); and the live capture windows.
