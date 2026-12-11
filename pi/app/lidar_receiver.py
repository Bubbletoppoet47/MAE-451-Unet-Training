"""
lidar_receiver.py - lightweight background receiver for the Unitree L2 UDP stream.

Same idea as the LidarReceiver in lidar_live_viewer.py, but with no matplotlib
(so it installs cleanly on a Raspberry Pi) and with a few extras used by the Pi app:
  * keeps the last few seconds of points, each packet stamped with its arrival time
  * snapshot(window=None, t_end=None) returns the points from [t_end - window, t_end]
"""
import socket  # the UDP network socket
import threading  # the background thread and its lock
import time  # arrival times
from collections import deque  # a queue that old chunks can be dropped from

import numpy as np  # numpy: arrays

# The packet layout constants and the parser come from lidar_udp_reader.
from lidar_udp_reader import (
    FRAME_HEADER_MAGIC, FRAME_HEADER_SIZE, FRAME_TAIL_SIZE, LIDAR_IMU_DATA_PACKET_TYPE,
    LIDAR_POINT_DATA_PACKET_TYPE, POINT_DATA_SIZE, _HEADER_FMT, parse_point_cloud,
)


class LidarReceiver:
    def __init__(self, local_ip="0.0.0.0", local_port=6201, window_seconds=0.5, keep_seconds=4.0):
        # The default length of a snapshot.
        self.window_seconds = window_seconds
        # How long points are kept.
        self.keep_seconds = keep_seconds
        # A UDP socket.
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        # A 4 MB receive buffer, so a burst of packets is not lost.
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4 * 1024 * 1024)
        # Listen on this address and port.
        self._sock.bind((local_ip, local_port))
        # Wake up every half second, so the thread can notice it was stopped.
        self._sock.settimeout(0.5)
        # Protects the chunks, which several threads use.
        self._lock = threading.Lock()
        self._chunks = deque()          # (t_recv, (M,4) array)
        # True while the thread should keep going.
        self._running = False
        # The background thread.
        self._thread = None
        # Packets accepted so far.
        self.packets_received = 0
        # Points accepted so far.
        self.points_received = 0
        # When the last packet arrived (0 when none has).
        self.last_packet_time = 0.0

    def start(self):
        # The thread may run.
        self._running = True
        # A background thread (daemon: it does not keep the program alive).
        self._thread = threading.Thread(target=self._run, daemon=True)
        # Start listening.
        self._thread.start()

    def stop(self):
        # Tell the thread to finish.
        self._running = False
        if self._thread:
            # Wait up to a second for it to end.
            self._thread.join(timeout=1.0)
        # Close the socket.
        self._sock.close()

    def _run(self):
        # Until it is stopped.
        while self._running:
            try:
                # Wait for one packet.
                packet, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                # Nothing arrived in time: check whether to stop, then wait again.
                continue
            except OSError:
                # The socket was closed: end.
                break
            # Too short to be a LiDAR frame: ignore it.
            if len(packet) < FRAME_HEADER_SIZE + FRAME_TAIL_SIZE:
                continue
            # Read the start of the header (the marker and the packet type are used).
            magic, ptype, _ = _HEADER_FMT.unpack_from(packet, 0)
            # Not a point-data packet: ignore it.
            if magic != FRAME_HEADER_MAGIC or ptype != LIDAR_POINT_DATA_PACKET_TYPE:
                continue
            # The part between the header and the tail.
            body = packet[FRAME_HEADER_SIZE:-FRAME_TAIL_SIZE]
            # Not enough for the point data: ignore it.
            if len(body) < POINT_DATA_SIZE:
                continue
            # Turn it into an array of points (x, y, z, intensity).
            pts = parse_point_cloud(body)
            # Stamp the packet with its arrival time.
            now = time.time()
            # Change the chunks one thread at a time.
            with self._lock:
                # Keep it with its time.
                self._chunks.append((now, pts))
                # Anything older than this is dropped.
                cutoff = now - self.keep_seconds
                # While the oldest chunk is too old...
                while self._chunks and self._chunks[0][0] < cutoff:
                    # ...drop it.
                    self._chunks.popleft()
            # Update the counts...
            self.packets_received += 1
            self.points_received += len(pts)
            # ...and when the last packet arrived.
            self.last_packet_time = now

    def snapshot(self, window=None, t_end=None):
        """(N,4) [x,y,z,intensity] array of points received in [t_end-window, t_end]."""
        # The window length: the one given, else the default.
        w = self.window_seconds if window is None else window
        # The end of the window: the time given, else now.
        t1 = time.time() if t_end is None else t_end
        # Read the chunks one thread at a time.
        with self._lock:
            # The chunks that arrived inside the window.
            arrays = [a for t, a in self._chunks if t1 - w <= t <= t1]
        # All their points in one array, or an empty (0, 4) array.
        return np.concatenate(arrays, axis=0) if arrays else np.empty((0, 4))

    def chunks_after(self, t_after):
        """[(t_recv, (M,4) array), ...] for every packet that arrived after t_after, oldest first.
        MANUAL mode uses this to pile up points for as long as the person holds still."""
        with self._lock:
            # A copy of the chunks that arrived after t_after.
            return [(t, a) for t, a in self._chunks if t > t_after]

    def alive(self, within=1.0):
        # True when a packet arrived within the last `within` seconds.
        return (time.time() - self.last_packet_time) < within
