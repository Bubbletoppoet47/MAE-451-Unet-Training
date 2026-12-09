# The Raspberry Pi recorder

What recorded our data: a Raspberry Pi 5 with a USB camera and a Unitree L2 LiDAR (Ethernet, fixed address 192.168.1.2 on the Pi, the LiDAR at 192.168.1.62).

**What it saves** (nothing is calculated on the Pi): the camera's raw pictures with the Pi's clock, every LiDAR packet and every IMU packet as it arrived (`udp.bin`), and the calibration it was started with (`meta.json`). All the work of putting the LiDAR dots on the pictures is done later, on the PC, in step 4.

## Put it on the thumb drive

On the PC run `2 Copy recorder to the thumb drive.bat`. It makes `<drive>:\Gimble_Pi\` with `app\` (the programs), `Record RD data.desktop` (the launcher) and `settings\` (the camera lens and the LiDAR-to-camera calibration, only if the drive has none: a calibration already on the drive is never replaced).

## Set up the Pi (once)

Plug the drive into the Pi, join Wi-Fi (the Ethernet port is for the LiDAR), open a terminal and run

```
bash /media/<user>/<drive>/Gimble_Pi/app/setup_pi.sh
```

It installs OpenCV, numpy and `v4l-utils` and gives the Ethernet port the fixed address 192.168.1.2. The drive's path differs by Pi; `find /media -name setup_pi.sh` finds it.

## Record

Double-click **Gimble - Record RD data** (choose Execute if asked). Press **REC**, move the rig, press **STOP**, and pull the drive only when the green line says **SAFE TO REMOVE THE DRIVE**. The pictures per second are chosen with the PICS/S button (8 by default; LiDAR and IMU packets are always all saved). The recorder can also be started and stopped from a phone (button PHONE: a QR code, plain HTTP on your own Wi-Fi or hotspot only).

Each recording is a folder `rd_dataset\<date>_<time>\` on the drive. Copy it to `recordings\` on the PC.

## Calibration

`settings\camera_lens.json` and `settings\lidar_camera_extrinsics.json` are the calibration of **our** rig: the lens model of our camera and where our camera sits relative to our LiDAR. They are not valid for another camera or another mounting. The programs that make them (a printed target on a wall, a lens fit, a LiDAR alignment) are not part of this repository.

## Not tested for this repository

Copied from the programs that recorded our data and not run again here: the recorder, `setup_pi.sh` (a shortened version of ours), the phone page, and the launcher.
