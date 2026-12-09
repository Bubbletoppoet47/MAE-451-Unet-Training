# Camera-only distance from LiDAR-labelled pictures

Code for the final project report: a small encoder-decoder network that tells how far away things are from **one camera picture**, trained on pictures whose distance labels are the dots of a LiDAR that was recorded at the same time. The aim is a trash-collection robot that does not need to carry a LiDAR (they are expensive) once the network has been trained.

Report: *Learning Distance from One Camera Picture, Trained on LiDAR Dots: a U-Net and a Test of Training on Filtered Pictures*, final project report, December 2026 (the team's names are in the report).

This repository holds the **code and the settings**, and in `report_data\` the small result files (numbers only) that the report's tables and charts were made from. It holds no recordings, no pictures, no LiDAR data and no trained model. Every step below can be tried on made-up data first (a simulated room), so the whole chain runs without any of ours.

## The chain

```
Raspberry Pi + camera + LiDAR            PC
  Record RD data  ──►  recordings\  ──►  4 Export  ──►  sessions\  ──►  5 Dataset  ──►  datasets\dataset.zip
  (step 2 puts it                         (moves each LiDAR dot                                 │
   on the thumb drive)                     to the picture's moment)            ┌────────────────┼─────────────────┐
                                                                               ▼                ▼                 ▼
                                                                       6 Filter test      7 Train model      8 Test model
                                                                       (which pictures    (dataset in,       (model + pictures,
                                                                        are good?)         model out)         videos, dataset)
                                                                               │                │
                                                                               └── good pictures ┘  (7 --only-good)
                                                                       9 Report charts (from two Filter test runs)
```

Every step is a `.bat` file you can double-click, and a Python program behind it with `--help`.

| Step | File | What it does | Makes |
|---|---|---|---|
| 1 | `1 Setup.bat` | Makes a Python environment in `.venv` and installs PyTorch (NVIDIA build when `nvidia-smi` answers, else CPU) and the other packages. Once. | `.venv\` |
| 2 | `2 Copy recorder to the thumb drive.bat` | Puts the Pi's recording program on the thumb drive. | `<drive>:\Gimble_Pi\` |
| 3 | `3 Make made-up recordings.bat` | Makes 8 small simulated recordings in the recorder's own format. **Not real data.** | `recordings\` |
| 4 | `4 Export recordings.bat` | Raw recording → session folder: finds the settings that move every LiDAR dot to the moment of its picture, then writes pictures, 16-bit depth pictures (mm, 0 = no dot) and LiDAR points. | `sessions\` |
| 5 | `5 Make dataset.bat` | Session folders → one zip (`index.json`, `images\`, `depth\`), the layout the next steps read without unpacking. | `datasets\dataset.zip` |
| 6 | `6 Filter test.bat` (window) or `6b Filter test (no window).bat` | Trains small networks on whole recordings, grades each picture with a network that never saw its recording, keeps the pictures at or under a maximum error, and checks whether training on those beats training on random pictures. | `results\<date>_max<error>\` |
| 7 | `7 Train model.bat` | Dataset zip in, distance model out. Whole recordings are held out to pick the best epoch. | `models\speck.oplm` |
| 8 | `8 Test model.bat` | Loads the newest model and tests it on pictures, videos, a recording's own pictures, or the dataset (scored against the LiDAR dots). | `tests_output\` |
| 9 | `9 Make report charts.bat` | The report's nine charts and the data behind them (CSV and a MATLAB loader), from two Filter test runs. | `chart_output\` |
| – | `Run checks.bat` | Runs steps 3 to 8 on made-up data in a temporary folder and says which worked. | |

## Try it with no data (about 10 minutes on a CPU, plus the downloads of step 1)

1. Run `1 Setup.bat` (needs Python 3.10 to 3.13 from python.org and an internet connection).
2. Run `3`, `4`, `5` in order.
3. Run `6b Filter test (no window).bat --small` (about 3 minutes; `--small` is the setting for a few hundred pictures).
4. Run `7 Train model.bat --epochs 5 --width 96`, then `8 Test model.bat`.

The network learns nothing useful from a simulated room, and it is not meant to: this only shows the steps work together. `Run checks.bat` does all of it and checks each step's files.

## With real data

1. Step 2, then record on the Pi: double-click **Gimble - Record RD data** (see `pi\README.md`). A recording is a folder in `rd_dataset\` on the thumb drive with `frames\` (camera pictures), `frames.csv`, `udp.bin` (every LiDAR and IMU packet, with the Pi's clock), and `meta.json` (camera and LiDAR calibration).
2. Copy the recordings into `recordings\`, then steps 4 and 5.
3. Step 6 twice on the same dataset: `6b Filter test (no window).bat --max-error 15` and `--max-error 26`. The report's two runs took about 4 hours (15 %) and 6½ hours (26 %) on our laptop's NVIDIA GeForce RTX 4060 Laptop GPU (the Trainer's diagnostics in `report_data\trainer_diagnostics\` say `cuda, PyTorch 2.6.0+cu124`); without a GPU a real run is not realistic.
4. Step 7, with or without `--only-good results\<run>`; step 8 on pictures and videos from the same camera.

## The settings and what is fixed

| What | Value | Where |
|---|---|---|
| Network | Speck: encoder-decoder U-Net, 78,628 parameters, from scratch | `src\filter_test\trainer_code\lidar_net.py` |
| Input | camera picture 320 wide, plus two channels that say where in the picture each pixel is | |
| Output | 64 distance ranges in equal steps of ln distance from 0.3 m up to the range (10 m for our data, chosen from the dots); the distance is the median of the chances | |
| Loss | cross-entropy against a bell 0.1 wide (in ln distance) around the LiDAR distance, only at pixels that hold a dot, weighted by how much each cell can be trusted | |
| Training | 50 epochs, batch 8, learning rate 0.002, OneCycle schedule, AdamW with weight decay 0.05; each training picture is mirrored half of the time and given a small random change of brightness, contrast and colour | `train_model.py`, `ft_core.py` DEFAULTS |
| Filter test | 15 % of the pictures (whole recordings) kept as a test group; the rest in 5 folds of whole recordings; 2 rounds; 3 repeats; 3,000 training and 400 validation pictures per network; seed 1 | `src\filter_test\ft_core.py` |
| Camera and LiDAR | USB camera 640 × 480, Unitree L2 LiDAR, Raspberry Pi 5 | `pi\`, `src\rd\`, `docs\rig_and_calibration.md` |

`src\filter_test\trainer_code\` is a copy of the network code of the Trainer (version 0.22.1) so the numbers do not depend on whichever version is installed; the only change is that a picture can be read straight out of a zip (`zipsrc.py`).

## What was and was not tested

Tested (on made-up data, on a Linux computer, with Python 3.13 and PyTorch 2.5.1 running on a CPU): each Python program, and the chain from step 3 to step 8, by `tests\run_checks.py`. The last run, on 8 December 2026, passed all 13 checks (about 4 minutes). The charts script was also run on the report's own two Filter test runs and gives the same files as the ones used in the report. It reads each run's `pictures.csv` (one row per picture), which is not in this repository, so step 9 cannot be re-run from here alone; the files it wrote are in `report_data\figure_data\`.

**Not tested:**
- The `.bat` files were not run on Windows by me. They only start the Python programs; the Python behind each one was run. If a `.bat` fails, run the Python line inside it by hand (every one is a single `.venv\Scripts\python.exe src\...` line).
- `1 Setup.bat` (the PyTorch download, the NVIDIA choice) was not run.
- The Pi recorder (`pi\`), `setup_pi.sh` and the phone page were not run for this repository; they are the programs that recorded our data, copied here. `setup_pi.sh` is a shortened version of the one we used.
- The calibration programs (`pi\app\calibrate_lens.py`, `calibrate_lidar_camera.py`, `lens_fit.py`, `measure_targets.py`) were self-tested on made-up data (`calib_selftest.py` and `lens_selftest.py` in `pi\app\`, 8 December 2026, no camera or LiDAR); they were not run on a real camera or LiDAR for this repository, and `measure_targets.py` (a window you click in) was not run. Each recording uses the newest calibration on the drive when it is started and stores it in its `meta.json` (see `docs\rig_and_calibration.md`).
- The settings found from a made-up recording are the simulation's, not a real rig's. `src\rd\rd_settings.json` is the last settings file saved by the scrubber on our PC; it is the default for `--settings` and may not be the one used for every recording.
- A network trained on made-up pictures is useless on real ones.

## Folders

```
1 Setup.bat ... 9 Make report charts.bat, Run checks.bat      the steps
README.md, requirements.txt
pi\                    the Raspberry Pi recorder (app\, the launcher, our camera calibration and the programs that made it; copied to the drive by step 2)
docs\rig_and_calibration.md   the rig, the lens model and numbers, the wall target, and how the lens and the LiDAR alignment were calibrated
src\
  make_made_up_recordings.py   export_session.py   make_dataset.py   train_model.py   test_model.py   filter_test_cli.py   check_setup.py
  rd\                  recording tools: read a raw recording, correct the LiDAR for the rig's motion, write a session; the simulator
  filter_test\         the Filter test (window and engine) and the Trainer's network code
report_figures\        make_figures.py and the MATLAB loader for the data behind each chart
report_data\           the numbers behind the report's tables and charts (see report_data\README.md)
tests\run_checks.py    the check
```

Made by the steps and left out of the repository: `recordings\`, `sessions\`, `datasets\`, `models\`, `results\`, `work\`, `tests_output\`, `chart_output\`, `.venv\`.

## Report and references

The report has the full reference list.

## License

GNU General Public License v3.0 (see `LICENSE`).
