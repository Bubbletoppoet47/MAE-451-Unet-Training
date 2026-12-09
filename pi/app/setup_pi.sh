#!/bin/bash
# One-time setup of a Raspberry Pi 5 (64-bit Raspberry Pi OS) for the R&D recorder.  On the Pi, in a terminal:   bash app/setup_pi.sh
# Needs internet for the package install: use Wi-Fi, because the Ethernet port is reserved for the LiDAR.
set -e
echo "== Installing packages =="
sudo apt update
sudo apt install -y python3-opencv python3-numpy v4l-utils

echo "== LiDAR network (Ethernet port -> 192.168.1.2) =="
# The Unitree L2 is at 192.168.1.62 and streams to 192.168.1.2:6201.  This adds a wired profile with that fixed address; it does not touch Wi-Fi.
sudo nmcli connection delete lidar 2>/dev/null || true
sudo nmcli connection add type ethernet ifname eth0 con-name lidar ipv4.method manual ipv4.addresses 192.168.1.2/24 ipv6.method ignore
sudo nmcli connection up lidar || echo "(It comes up when the LiDAR cable is plugged in.)"

echo "== Checking =="
python3 - <<'PY'
import cv2, numpy
print("OpenCV", cv2.__version__, "| numpy", numpy.__version__)
print("QR code encoder for the phone page:", hasattr(cv2, "QRCodeEncoder"))
PY
echo "Done.  Double-click 'Gimble - Record RD data' on the drive (choose Execute if asked)."
