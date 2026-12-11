"""
rd_phone.py - start, stop and watch the R&D recorder from a phone's web browser (used by gimble_rd_record.py).

What it is: a small web server (Python's standard library only, nothing to install) that runs in its own thread inside the recorder.
The phone and the Pi must be on the same network (the phone's hotspot, or the same Wi-Fi).  The Pi's screen has a PHONE button that shows
a QR code; the code holds the address and a key:  http://<address>:8088/?k=<key>.  Scan it and the page opens.

What it can do: START, STOP (the page asks for a one second hold), set the pictures per second, and show the same numbers as the Pi's
screen: state, time, pictures saved, camera / LiDAR / IMU rates, packets lost, what waits to be saved, drive space, the warnings, and
whether it is SAFE TO PULL the drive.  And a PREVIEW to line up the shot: a small, rough still of the camera's newest picture (320 pixels
wide, JPEG) that the page fetches about 5 times a second while the recorder is ready and 2 a second while recording.  It is not video and
has no LiDAR dots.  The page has a switch to turn it off (also while recording).

What it is not: secure.  The page is plain HTTP, and the key travels in the clear on that network; it only stops somebody on the same Wi-Fi
who has not seen the Pi's screen from pressing STOP in the middle of a recording.  The key is made once and kept in settings/rd_phone_key.txt
(delete that file to get a new one).

How it stays out of the recording's way:
  - the web thread never touches the recorder.  The screen loop calls PhoneLink.service(rec) about 30 times a second: it runs the commands
    that arrived (the same rec.start() / rec.stop() / rec.set_rate() the buttons use, so every check still applies) and publishes a
    snapshot of rec.phone_status() a few times a second; the web thread only hands out that snapshot.
  - a command that waited more than 5 s (the screen loop was busy) is dropped, never run late.  START while recording and STOP while
    not recording do nothing, so a double tap cannot start two recordings.
  - no network, a port in use or a phone that goes away changes nothing about the recording.
  - the preview is made by the screen loop too (a resize and a JPEG of one small picture, a few milliseconds), and only while a phone has
    asked for one in the last 3 s and the recorder says it may (rec.phone_status()["preview_hz"]: 5 when ready, 2 while recording, 1 when
    the drive is falling behind, 0 while saving or when it is far behind).  Nobody looking, no preview made.  The web thread only hands
    out the last JPEG.
"""
import http.server  # the web server
import json  # the messages between the page and the Pi
import math  # math.isfinite checks a number is a real number
import os  # folders and file moves
import queue  # commands wait here for the screen loop
import re  # reading the output of `ip` and checking the key's shape
import secrets  # makes and compares the key
import socket  # finds the Pi's own address
import subprocess  # runs the `ip` command
import threading  # the web server runs in its own thread
import time  # clocks and delays
import urllib.parse  # splits a web address into its parts

try:
    import cv2  # makes the preview JPEG and the QR code
except ImportError:             # the recorder needs OpenCV anyway; the tests of this file's other parts do not
    cv2 = None

DEFAULT_PORT = 8088  # the web port tried first
PORT_TRIES = 6                  # the first free port from DEFAULT_PORT on
KEY_FILE = "rd_phone_key.txt"  # the file the key is kept in
MAX_RATE = 30                   # pictures per second the page can ask for (0 = every picture)
COMMAND_MAX_AGE_S = 5.0  # a command older than this many seconds is dropped
SNAPSHOT_EVERY_S = 0.25  # how often the status is refreshed, in seconds
STALE_AFTER_S = 3.0             # the page says the recorder is not answering when the snapshot is older than this
MAX_BODY = 2048  # the biggest message accepted, in bytes
PREVIEW_WIDTH = 320             # pixels wide (a picture that is narrower is not enlarged)
PREVIEW_QUALITY = 50            # JPEG quality: about 12 KB for 320 x 240
PREVIEW_IDLE_S = 3.0            # no preview is made when no phone has asked for one in this long


def make_preview(frame, width=PREVIEW_WIDTH, quality=PREVIEW_QUALITY):
    """A camera picture (BGR array) as the small JPEG the phone page shows: `width` pixels wide with the same shape, or None when it cannot
    be made (no OpenCV, no picture, an odd array)."""
    # Give up (None) when there is no OpenCV or no usable picture.
    if cv2 is None or frame is None or getattr(frame, "ndim", 0) not in (2, 3):
        return None
    # The picture's height and width.
    h, w = frame.shape[:2]
    # An empty picture: give up.
    if w <= 0 or h <= 0:
        return None
    # Shrink it only when it is wider than the preview...
    if w > width:
        # ...keeping its shape (INTER_AREA is the usual way to shrink well).
        frame = cv2.resize(frame, (width, max(1, int(round(h * width / w)))), interpolation=cv2.INTER_AREA)
    # Make a JPEG at the chosen quality.
    ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    # The JPEG as bytes, or None if that failed.
    return buf.tobytes() if ok else None


# ---------------------------------------------------------------------------------------------------------------------------
# The key, the address, the QR code
# ---------------------------------------------------------------------------------------------------------------------------

_KEY_OK = re.compile(r"^[A-Za-z0-9_-]{8,64}$")  # a key is 8 to 64 letters, digits, - or _


def load_key(path):
    """The key kept in `path`; made and written the first time (or when the file holds nonsense).  Where it cannot be written the key
    still works for this run and is new the next time."""
    try:
        # Read the key saved in the file.
        with open(path, encoding="utf-8") as f:
            k = f.read().strip()
        # Use it if it looks like a key.
        if _KEY_OK.match(k):
            return k
    # No file, or it cannot be read: make a new key below.
    except OSError:
        pass
    # A new random key (12 characters).
    k = secrets.token_urlsafe(9)
    try:
        # Make the folder if it is not there.
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        # Write to a temporary file first...
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            f.write(k + "\n")
        # ...then swap it in, so a half-written key file is never left behind.
        os.replace(tmp, path)
    # Cannot write: the key still works for this run.
    except OSError:
        pass
    return k


def parse_ip_addr(text):
    """The output of `ip -4 -o addr show` -> [(interface, address)]."""
    out = []
    # Each line of the output.
    for line in text.splitlines():
        # Pick out the interface name and its IPv4 address.
        m = re.match(r"\s*\d+:\s+(\S+)\s+inet\s+(\d+\.\d+\.\d+\.\d+)", line)
        if m:
            # Keep (interface, address).
            out.append((m.group(1), m.group(2)))
    return out


def choose_address(pairs):
    """The address the phone can reach: the Wi-Fi one (wlan0 ...) when there is one, so the wired link to the LiDAR is not picked;
    loopback and link-local addresses never.  None when there is none."""
    # Drop loopback (127.) and link-local (169.254.) addresses.
    pairs = [(i, a) for i, a in pairs if not a.startswith("127.") and not a.startswith("169.254.")]
    # Prefer a Wi-Fi interface (names starting wl)...
    for i, a in pairs:
        if i.startswith("wl"):
            return a
    # ...otherwise the first one left, or None.
    return pairs[0][1] if pairs else None


def local_address():
    """The Pi's address on the network the phone is on, or None when it is on no network."""
    try:
        # Ask the system for its IPv4 addresses with the `ip` command.
        r = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, timeout=2)
        # Pick the one the phone can reach.
        a = choose_address(parse_ip_addr(r.stdout))
        if a:
            return a
    except (OSError, subprocess.SubprocessError):
        pass
    try:                        # no `ip` command: the address the system would use to reach another network (nothing is sent)
        # A UDP socket.
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Connecting a UDP socket only picks a route; nothing is sent.
            s.connect(("10.255.255.255", 9))
            # The address the system chose for that route.
            a = s.getsockname()[0]
        finally:
            # Always close the socket.
            s.close()
        # Use it unless it is loopback or 0.x.
        return a if a and not a.startswith("127.") and not a.startswith("0.") else None
    # No network at all.
    except OSError:
        return None


def phone_url(address, port, key):
    # The web address the QR code holds.
    return f"http://{address}:{port}/?k={key}"


def qr_modules(text):
    """The QR code of `text` as a boolean array (True = dark squares, one element a square, with its light border), or None when this
    OpenCV cannot make one (the screen then shows the address as text)."""
    # No OpenCV: no QR code.
    if cv2 is None:
        return None
    try:
        # Draw the QR code as a picture.
        img = cv2.QRCodeEncoder.create().encode(text)
    except Exception:           # noqa: BLE001  (an old OpenCV has no encoder; anything else is no reason to stop the recorder)
        return None
    # Make sure it is a real 2D picture.
    if img is None or getattr(img, "ndim", 0) != 2 or img.size == 0:
        return None
    # Dark squares become True.
    return img < 128


# ---------------------------------------------------------------------------------------------------------------------------
# The web server
# ---------------------------------------------------------------------------------------------------------------------------

# The web server: a new thread for each request.
class _Server(http.server.ThreadingHTTPServer):
    # Request threads end when the program ends.
    daemon_threads = True
    # A restarted recorder can use the same port again at once.
    allow_reuse_address = True
    # Set to the PhoneLink once the server is made.
    link = None

    def handle_error(self, request, client_address):        # a phone that goes away mid-request is normal: no traceback
        pass


# Answers one web request.
class _Handler(http.server.BaseHTTPRequestHandler):
    server_version = "GimbleRD"
    protocol_version = "HTTP/1.0"       # one request per connection: nothing is left hanging when the phone goes away
    # Seconds to wait on a silent phone.
    timeout = 5

    # Keep the console quiet: no line for each request.
    def log_message(self, *_a):
        pass

    def _send(self, code, body, ctype="application/json", headers=None):
        # Turn the reply into bytes: a dict or list becomes JSON, a string becomes UTF-8.
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode("utf-8")
        elif isinstance(body, str):
            body = body.encode("utf-8")
        # Send the status code...
        self.send_response(code)
        # ...what kind of reply it is (text gets a UTF-8 note)...
        self.send_header("Content-Type", ctype + ("; charset=utf-8" if ctype.startswith("text/") else ""))
        # ...how many bytes follow...
        self.send_header("Content-Length", str(len(body)))
        # ...and tell the browser not to keep a copy.
        self.send_header("Cache-Control", "no-store")
        # Any extra headers.
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        # End of the headers...
        self.end_headers()
        # ...then the reply itself.
        self.wfile.write(body)

    def _deny(self):
        time.sleep(0.5)             # a wrong key costs a guesser half a second a try
        # Reply 403 (not allowed).
        self._send(403, {"error": "key"})

    def do_GET(self):
        # The PhoneLink that owns this server.
        link = self.server.link
        # Split the address into its path and query.
        u = urllib.parse.urlsplit(self.path)
        # The page itself (no key needed to load it).
        if u.path == "/":
            self._send(200, PAGE, "text/html")
        # The status the page asks for about once a second.
        elif u.path == "/api/status":
            # The key from the address.
            k = urllib.parse.parse_qs(u.query).get("k", [""])[0]
            # A wrong key is refused.
            if not link.key_ok(k):
                return self._deny()
            # Note that the phone was just heard from.
            link.last_seen = time.monotonic()
            # Send the latest status.
            self._send(200, link.snapshot())
        # The preview picture.
        elif u.path == "/api/frame":
            # The parts of the address after the ?.
            q = urllib.parse.parse_qs(u.query)
            # Check the key.
            if not link.key_ok(q.get("k", [""])[0]):
                return self._deny()
            # Note that the phone is here and wants a preview.
            link.last_seen = link.preview_asked = time.monotonic()
            try:
                have = int(q.get("s", ["0"])[0])        # the number of the picture the page already shows
            except ValueError:
                have = 0
            # The newest preview as (number, JPEG), or None.
            got = link.preview()
            # Nothing newer than the picture the page already shows...
            if got is None or got[0] == have:
                self._send(204, b"", "image/jpeg")       # nothing newer: the page asks again
            else:
                # Otherwise send the picture, with its number in a header.
                self._send(200, got[1], "image/jpeg", {"X-Seq": str(got[0])})
        # Browsers ask for a tab icon: say there is none.
        elif u.path == "/favicon.ico":
            self._send(204, b"", "image/x-icon")
        else:
            # Anything else is not found.
            self._send(404, {"error": "not found"})

    def do_POST(self):
        # The PhoneLink that owns this server.
        link = self.server.link
        u = urllib.parse.urlsplit(self.path)
        # Only one address takes commands.
        if u.path != "/api/cmd":
            return self._send(404, {"error": "not found"})
        try:
            # How many bytes the message has.
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        # Too big or unreadable: refuse.
        if n < 0 or n > MAX_BODY:
            return self._send(413, {"error": "body"})
        try:
            # Read the message as JSON.
            body = json.loads(self.rfile.read(n).decode("utf-8")) if n else {}
        except (ValueError, UnicodeDecodeError):
            return self._send(400, {"error": "json"})
        # It must be a JSON object.
        if not isinstance(body, dict):
            return self._send(400, {"error": "json"})
        # The key travels inside the message.
        if not link.key_ok(body.get("k", "")):
            return self._deny()
        # Note that the phone was just heard from.
        link.last_seen = time.monotonic()
        # Check the command and queue it.
        ok, why = link.submit(body.get("cmd"), body.get("value"))
        # Say whether it was accepted, and why not if it was not.
        self._send(200 if ok else 400, {"ok": ok, "error": why})


class PhoneLink:
    """The phone control: a web server in its own thread (start / stop), and service(rec) for the recorder's screen loop to call."""

    def __init__(self, key, port=DEFAULT_PORT, host="0.0.0.0", log=print):
        # The key, and where the web server should listen (0.0.0.0 means every network).
        self.key = key
        self.want_port = port
        self.host = host
        self.log = log  # where messages are printed
        self.port = None            # the port it really got (None: not running)
        self.error = ""
        self.last_seen = 0.0        # time.monotonic() of the last request that had the right key
        # The web server and its thread, once started.
        self._server = None
        self._thread = None
        # Commands from the phone wait here for the screen loop.
        self._cmds = queue.Queue()
        # The newest status, and the time it was taken.
        self._snap = None
        self._snap_t = 0.0
        # The Pi's address, and when it was last looked up.
        self._addr = None
        self._addr_t = -1e9
        self.preview_asked = -1e9   # time.monotonic() of the last request for a preview picture (web thread writes, screen loop reads)
        self.previews_made = 0  # how many previews have been made
        self._prev = None           # (number, JPEG bytes) of the newest preview: replaced as a whole, so the web thread never sees half of one
        self._prev_n = 0  # the number of the newest preview
        self._prev_src = None       # the camera time of the picture the newest preview was made from
        self._prev_t = -1e9  # when the last preview was made
        self._prev_on = False  # whether a phone was asking last time (used for the log)
        self._prev_err_t = -1e9  # when a preview failure was last logged

    # ---- the web thread
    def start(self):
        # The ports to try: port 0 means any free one; otherwise the wanted port and the next few.
        ports = [0] if self.want_port == 0 else range(self.want_port, self.want_port + PORT_TRIES)
        for p in ports:
            try:
                # Try to open the port.
                srv = _Server((self.host, p), _Handler)
            except OSError as e:
                # Remember why it failed and try the next port.
                self.error = f"port {p}: {e}"
                continue
            # Let the request handlers reach this PhoneLink.
            srv.link = self
            self._server = srv
            # The port it really got.
            self.port = srv.server_address[1]
            self.error = ""
            # Serve requests in a background thread.
            self._thread = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.2}, daemon=True, name="phone-web")
            self._thread.start()
            # Running.
            return True
        # None of the ports could be opened.
        return False

    def stop(self):
        # Take the server out of use first...
        srv, self._server = self._server, None
        self.port = None
        if srv is not None:
            try:
                # ...then stop serving and close the port.
                srv.shutdown()
                srv.server_close()
            except OSError:
                pass

    def key_ok(self, k):
        # True only for a text key equal to the real one (compared in a way that takes the same time however many letters match).
        return isinstance(k, str) and secrets.compare_digest(k.encode("utf-8", "replace"), self.key.encode("utf-8"))

    def submit(self, cmd, value=None):
        """Called by the web thread: checks a command and queues it for the screen loop.  -> (accepted, why not)."""
        # Start and stop need no value.
        if cmd in ("start", "stop"):
            pass
        # Rate needs a number from 0 to MAX_RATE.
        elif cmd == "rate":
            # Refuse anything that is not a finite number in range (True and False do not count as numbers).
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0 or value > MAX_RATE:
                return False, "rate"
        else:
            # Any other command is refused.
            return False, "command"
        # Too many waiting: refuse.
        if self._cmds.qsize() >= 20:
            return False, "busy"
        # Queue it with the time it arrived.
        self._cmds.put((time.monotonic(), cmd, value))
        return True, ""

    def snapshot(self):
        """What the page polls: the latest status from the screen loop, with its age."""
        s = self._snap
        # No status yet.
        if s is None:
            return {"state": "starting", "age": None}
        # Copy it so the original is not changed...
        d = dict(s)
        # ...and add how old it is, in seconds.
        d["age"] = round(time.monotonic() - self._snap_t, 2)
        return d

    def preview(self):
        """The newest preview as (number, JPEG bytes), or None (none made yet, or none allowed just now)."""
        return self._prev

    # ---- the screen loop's side
    def service(self, rec, t=None):
        """Runs the commands that arrived and publishes the status.  Call it from the thread that owns the recorder."""
        # The time now (a test can pass its own).
        t = time.monotonic() if t is None else t
        # Whether any command ran.
        ran = False
        # Run every command that is waiting.
        while True:
            try:
                # Take the next one without waiting.
                t_cmd, cmd, value = self._cmds.get_nowait()
            except queue.Empty:
                break
            # Too old: drop it rather than run it late.
            if t - t_cmd > COMMAND_MAX_AGE_S:
                self.log(f"Phone: dropped a {cmd} command that waited {t - t_cmd:.0f} s")
                continue
            # Run it on the recorder.
            self._run(rec, cmd, value)
            ran = True
        # Refresh the status after a command, and otherwise every SNAPSHOT_EVERY_S.
        if ran or t - self._snap_t >= SNAPSHOT_EVERY_S:
            try:
                # Ask the recorder for its status.
                snap = rec.phone_status()
            except Exception as e:      # noqa: BLE001  (the phone page must never stop the recorder: the old snapshot goes stale and the page says so)
                self.log(f"Phone: could not read the status: {e}")
            else:
                # Publish it.
                self._snap, self._snap_t = snap, t
        try:
            # Make a new preview picture if one is due.
            self._preview(rec, t)
        except Exception as e:          # noqa: BLE001  (a preview that fails is a missing picture on the phone, never a problem for the recorder)
            # Log a failure at most every 30 seconds.
            if t - self._prev_err_t > 30.0:
                self._prev_err_t = t
                self.log(f"Phone: could not make the preview: {e}")

    def _preview(self, rec, t):
        """Makes the next preview picture when a phone is asking for them, the recorder allows it and a new camera picture is there."""
        # True when a phone asked for a preview recently.
        asked = t - self.preview_asked <= PREVIEW_IDLE_S
        # Log it when that changes.
        if asked != self._prev_on:
            self._prev_on = asked
            self.log("Phone: preview on" if asked else "Phone: preview off (no phone is asking)")
        if not asked:
            self._prev = None                       # nobody is looking: the next phone must not be shown an old picture as if it were live
            return
        # The recorder's latest status says how many previews a second are allowed.
        snap = self._snap
        # Previews per second allowed (0 if unknown).
        hz = snap.get("preview_hz", 0) if snap else 0
        # Not a usable positive number: no preview.
        if not isinstance(hz, (int, float)) or isinstance(hz, bool) or not hz > 0:
            self._prev = None                       # not allowed now (saving, no camera, drive far behind): the page says why from the status
            return
        # Too soon since the last preview.
        if t - self._prev_t < 1.0 / hz:
            return
        # The camera's newest picture as (camera time, picture), or None.
        got = rec.preview_frame()
        if got is None or got[0] == self._prev_src:
            return                                  # no picture, or no new one since the last preview
        # Shrink it to a small JPEG.
        jpg = make_preview(got[1])
        if jpg is None:
            return
        # Number the new preview...
        self._prev_n += 1
        # ...and publish it (the old one is replaced as a whole).
        self._prev = (self._prev_n, jpg)
        # Remember which camera picture it came from, and when.
        self._prev_src, self._prev_t = got[0], t
        self.previews_made += 1

    def _run(self, rec, cmd, value):
        try:
            if cmd == "start":
                # Start only when not already recording (a double tap does nothing).
                if not rec.recording:
                    self.log("Phone: START")
                    rec.start()
            elif cmd == "stop":
                # Stop only while recording.
                if rec.recording:
                    self.log("Phone: STOP")
                    # Do not wait here: the last items are saved in the background.
                    rec.stop(wait=False)
            elif cmd == "rate":
                self.log(f"Phone: pictures per second {value:g}")
                # Change the pictures per second.
                rec.set_rate(float(value))
        except Exception as e:          # noqa: BLE001
            self.log(f"Phone: {cmd} failed: {e}")

    # ---- for the Pi's screen
    def connected(self):
        # True when the phone was heard from in the last 4 seconds.
        return self.last_seen > 0 and time.monotonic() - self.last_seen < 4.0

    def address(self):
        """The Pi's address now (looked up at most every 5 s)."""
        t = time.monotonic()
        # Look it up again only every 5 seconds.
        if t - self._addr_t > 5.0:
            self._addr, self._addr_t = local_address(), t
        return self._addr

    def url(self):
        a = self.address()
        # The address for the QR code, or None when there is no network or the server is not running.
        return phone_url(a, self.port, self.key) if a and self.port else None


# ---------------------------------------------------------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------------------------------------------------------

# The phone's web page: HTML, CSS and JavaScript in one text, sent as it is.  Its JavaScript asks for the status about once a second and for a preview picture a few times a second.
PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<meta name="theme-color" content="#efefef">
<title>Gimble R&amp;D recorder</title>
<style>
*{box-sizing:border-box}
[hidden]{display:none!important}
html,body{margin:0;background:#efefef;color:#1b1f2a;font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;-webkit-text-size-adjust:100%}
body{max-width:460px;margin:0 auto;padding:12px;display:flex;flex-direction:column;gap:12px;min-height:100vh}
.hd{display:flex;align-items:center;justify-content:space-between}
.pill{background:#b83280;color:#fff;font-weight:600;font-size:12px;border-radius:11px;padding:2px 10px}
.cn{display:flex;align-items:center;gap:6px;font-size:12px;color:#2b2f3a}
.dot{width:8px;height:8px;border-radius:4px;background:#8a8a8a}
.dot.ok{background:#1d8a55}.dot.bad{background:#c82828}.dot.mid{background:#b7791f}
.bn{border:1px solid;border-radius:4px;padding:10px 12px}
.bn b{display:block;font-size:20px;font-weight:600;line-height:1.2}
.bn span{display:block;font-size:13px;color:#2b2f3a;margin-top:3px;line-height:1.3}
.bn.ready{background:#e6f0fc;border-color:#1a56c4}
.bn.rec{background:#fdecea;border-color:#c82828}
.bn.warn{background:#fdf3dc;border-color:#b7791f}
.bn.safe{background:#e7f5ee;border-color:#1d8a55}
.warn2{border:1px solid #b7791f;background:#fdf3dc;border-radius:4px;padding:8px 12px;font-size:13px;line-height:1.35}
.bt{height:68px;border-radius:4px;display:flex;flex-direction:column;align-items:center;justify-content:center;color:#fff;position:relative;overflow:hidden;border:1px solid rgba(0,0,0,.25);font-family:inherit;width:100%;touch-action:none;user-select:none;-webkit-user-select:none;-webkit-touch-callout:none}
.bt b{font-size:26px;font-weight:600;line-height:1;position:relative}
.bt i{font-style:normal;font-size:12px;margin-top:5px;position:relative}
.bt.go{background:#3c8c3c}.bt.stop{background:#c82828}.bt.off{background:#d4d4d4;color:#6b6b6b}
.fill{position:absolute;left:0;top:0;bottom:0;width:0;background:rgba(0,0,0,.3)}
.gb{background:#f6f6f6;border:1px solid #c9c9c9;border-radius:3px;padding:16px 10px 10px;position:relative}
.gt{position:absolute;top:-8px;left:8px;background:#efefef;padding:0 4px;font-size:12px;font-weight:600;color:#2b2f3a}
.stp{display:flex;align-items:center;justify-content:center;gap:8px}
.sb{width:48px;height:48px;border:1px solid #b5b5b5;background:#f4f4f4;border-radius:3px;font-size:24px;color:#10204d;font-family:inherit;padding:0}
.sb:disabled{color:#a0a0a0}
.nb{width:92px;height:48px;border:1px solid #6aa0e0;background:#fff;border-radius:3px;display:flex;align-items:center;justify-content:center;font-size:22px;font-weight:600}
.rw{display:flex;justify-content:space-between;gap:10px;padding:5px 0;border-bottom:1px solid #e3e3e3;font-size:14px}
.rw:last-child{border-bottom:0}
.rw span:first-child{color:#4b5160}
.rw span:last-child{font-weight:500;text-align:right}
.ms{margin-top:auto;font-size:12.5px;color:#4b5160;line-height:1.3;border-top:1px solid #c9c9c9;padding-top:8px;min-height:30px}
.pvw{display:flex;flex-direction:column;gap:6px}
.pv{position:relative;width:100%;aspect-ratio:4/3;border-radius:4px;overflow:hidden;background:#1e1e1e;border:1px solid rgba(0,0,0,.35)}
.pv img{position:absolute;left:0;top:0;width:100%;height:100%;object-fit:contain;display:block}
.pv #grid{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}
.pv svg{display:block;width:100%;height:100%}
.tag{position:absolute;top:6px;font-size:11px;font-weight:600;color:#fff;background:rgba(0,0,0,.58);border-radius:9px;padding:2px 8px;display:flex;align-items:center;gap:5px}
.tag.l{left:6px}.tag.r{right:6px}
.tag i{width:8px;height:8px;border-radius:4px;background:#e03030;display:block}
.pmsg{position:absolute;left:0;top:0;width:100%;height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:6px;background:#d9d9d9;color:#4b5160;text-align:center;padding:0 24px}
.pmsg b{font-size:15px;color:#2b2f3a;font-weight:600}
.pmsg span{font-size:12px;line-height:1.35}
.tr{display:flex;gap:6px}
.tg{flex:1;height:34px;border:1px solid #b5b5b5;background:#f4f4f4;border-radius:3px;font-size:13px;color:#2b2f3a;font-family:inherit;padding:0}
.tg.on{background:#e6f0fc;border-color:#1a56c4;color:#1a56c4;font-weight:600}
.tg:disabled{color:#9a9a9a;background:#ececec;border-color:#d0d0d0}
.pnote{font-size:12px;color:#8a5a12;line-height:1.3}
</style>
</head>
<body>
<div class="hd"><span class="pill">Gimble R&amp;D</span><span class="cn"><span class="dot" id="dot"></span><span id="conn">Connecting</span></span></div>
<div class="pvw" id="pvw">
<div class="pv" id="pv">
<img id="pimg" alt="Camera preview" hidden>
<div id="grid" hidden><svg viewBox="0 0 300 225" preserveAspectRatio="none"><path d="M100 0V225M200 0V225M0 75H300M0 150H300" stroke="rgba(255,255,255,.65)" stroke-width="1" fill="none" vector-effect="non-scaling-stroke"/></svg></div>
<div class="pmsg" id="pmsg"><b id="pmt">Waiting for the camera...</b><span id="pms"></span></div>
<span class="tag l" id="tagl" hidden></span><span class="tag r" id="tagr" hidden></span>
</div>
<div class="tr"><button class="tg on" id="tgp" type="button" aria-pressed="true">Preview: on</button><button class="tg" id="tgg" type="button" aria-pressed="false">Grid</button></div>
<div class="pnote" id="pnote" hidden></div>
</div>
<div class="bn ready" id="bn"><b id="bt">Connecting...</b><span id="bs"></span></div>
<div class="warn2" id="warn" hidden></div>
<button class="bt off" id="btn" type="button" disabled><div class="fill" id="fill"></div><b id="bl">REC</b><i id="bi"></i></button>
<div class="gb"><div class="gt">Pictures per second</div>
<div class="stp"><button class="sb" id="minus" type="button" aria-label="Fewer pictures per second" disabled>&minus;</button><div class="nb" id="rate">-</div><button class="sb" id="plus" type="button" aria-label="More pictures per second" disabled>+</button></div></div>
<div class="gb"><div class="gt">Status</div><div id="rows"></div></div>
<div class="ms" id="msg"></div>
<script>
(function () {
  "use strict";
  var KEY = new URLSearchParams(location.search).get("k") || "";
  var HOLD_MS = 1000, MAX_RATE = 30;
  var st = null, lastOk = 0, busy = false, badKey = false, mode = "none";
  var shownRate = null, rateUntil = 0, holdT0 = 0, holdTimer = null;
  var $ = function (id) { return document.getElementById(id); };

  function gb(x) { return (x / 1e9).toFixed(1) + " GB"; }
  function hz(x) { return (Math.round(x * 10) / 10) + " / s"; }
  function clock(s) { s = Math.floor(s); return Math.floor(s / 60) + ":" + ("0" + (s % 60)).slice(-2); }
  function showRate(r) { $("rate").textContent = r === 0 ? "All" : String(Math.round(r * 10) / 10); }

  function view() {
    var now = Date.now();
    if (!KEY) return "nokey";
    if (badKey) return "badkey";
    if (!st || !lastOk || st.state === "starting") return "wait";
    if (now - lastOk > 4000) return "lost";
    if (st.age === null || st.age > 3) return "stale";
    return st.state;
  }

  function render() {
    var v = view(), last = st && st.last, b = ["", "", "ready"], btn = ["off", "REC", ""], rows = [], live = (v === "ready" || v === "recording" || v === "saving" || v === "safe");
    if (v === "nokey") { b = ["Scan the QR code", "Open this page by scanning the code on the Pi's screen (PHONE button).", "warn"]; }
    else if (v === "badkey") { b = ["Wrong key", "The key in this link is not the Pi's. Scan the code on the Pi's screen again.", "warn"]; }
    else if (v === "wait") { b = ["Connecting...", "", "ready"]; }
    else if (v === "lost") { b = ["No connection", "The recorder carries on. Check that the phone and the Pi are on the same network.", "warn"]; }
    else if (v === "stale") { b = ["The recorder is not answering", "Look at the Pi's screen.", "warn"]; }
    else if (v === "ready" && st.can_start) { b = ["Ready", "Camera and LiDAR are both sending.", "ready"]; btn = ["go", "REC", ""]; }
    else if (v === "ready") { b = ["Not ready", st.problems.join(". ") + ".", "warn"]; btn = ["off", "REC", "needs the camera and the LiDAR"]; }
    else if (v === "recording") { b = ["Recording " + clock(st.seconds), st.name || "", "rec"]; btn = ["stop", "STOP", "hold for a second"]; }
    else if (v === "saving") { b = ["Saving", st.saving_phase === "syncing" ? "Writing to the drive. Do not pull it yet." : "Do not pull the drive yet. " + st.saving_left + " items left.", "warn"]; btn = ["off", "Saving...", ""]; }
    else if (v === "safe") { b = ["Safe to pull the drive", "Everything is on the drive.", "safe"]; btn = ["go", "REC", "start a new recording"]; }

    $("bn").className = "bn " + b[2]; $("bt").textContent = b[0]; $("bs").textContent = b[1];
    mode = btn[0] === "go" ? "start" : (btn[0] === "stop" ? "stop" : "none");
    if (holdTimer === null || mode !== "stop") { $("btn").className = "bt " + btn[0]; $("bl").textContent = btn[1]; $("bi").textContent = btn[2]; }
    $("btn").disabled = (mode === "none");

    var dot = $("dot"), conn = $("conn");
    if (v === "lost" || v === "badkey" || v === "nokey") { dot.className = "dot bad"; conn.textContent = v === "lost" ? "No connection" : "Not linked"; }
    else if (v === "stale") { dot.className = "dot mid"; conn.textContent = "Recorder not answering"; }
    else if (v === "wait") { dot.className = "dot"; conn.textContent = "Connecting"; }
    else { dot.className = "dot ok"; conn.textContent = "Connected"; }

    if (st && live) {
      if (v === "recording") {
        rows = [["Pictures saved", st.frames + " of " + st.seen], ["Camera", hz(st.cam_hz)], ["LiDAR", hz(st.pt_hz) + " · lost " + st.lost_pt],
                ["IMU", hz(st.imu_hz) + " · lost " + st.lost_imu], ["Written / waiting", Math.round(st.mb) + " MB / " + st.queue], ["Drive free", gb(st.free)]];
      } else if (v === "saving") {
        rows = [["Items left to save", String(st.saving_left)], ["Drive free", gb(st.free)]];
      } else if (v === "safe" && last) {
        rows = [["Last recording", last.name], ["Pictures saved", String(last.pictures)], ["Packets saved", String(last.packets)], ["Drive free", gb(st.free)]];
      } else {
        rows = [["Camera", st.camera_ok ? hz(st.cam_hz) : "none"], ["LiDAR", st.lidar_ok ? hz(st.pt_hz) : "none"], ["IMU", hz(st.imu_hz)], ["Drive free", gb(st.free)]];
      }
    }
    var box = $("rows"); box.textContent = "";
    rows.forEach(function (r) {
      var d = document.createElement("div"), a = document.createElement("span"), c = document.createElement("span");
      d.className = "rw"; a.textContent = r[0]; c.textContent = r[1]; d.appendChild(a); d.appendChild(c); box.appendChild(d);
    });

    var w = $("warn");
    if (st && live && st.warnings && st.warnings.length) { w.textContent = st.warnings.join(". "); w.hidden = false; } else { w.hidden = true; }

    var msg = st && live ? (st.msg || (v === "safe" && last ? "Saved " + last.pictures + " pictures and " + last.packets + " packets to " + last.name : "")) : "";
    $("msg").textContent = msg;

    if (st && live) { if (Date.now() >= rateUntil) showRate(st.rate); }
    $("minus").disabled = $("plus").disabled = !live;
    renderPreview(v, live);
  }

  // ---- the preview: a small still of the camera's newest picture, asked for again and again (not video).  On when the page opens.
  var pv = { on: true, grid: false, seq: 0, busy: false, url: null, at: 0, timer: null, ctl: null };
  try { pv.grid = window.localStorage.getItem("gimbleGrid") === "1"; } catch (e) { }

  function previewHz() { return (st && typeof st.preview_hz === "number" && st.preview_hz > 0) ? st.preview_hz : 0; }

  function renderPreview(v, live) {
    var hz = previewHz(), t = "", s = "", img = false, why = st && live && st.preview_why ? st.preview_why : "";
    if (v === "nokey" || v === "badkey") { $("pvw").hidden = true; return; }
    $("pvw").hidden = false;
    if (!pv.on) { t = "Preview is off"; s = "Switch it on to line up the shot. Recording does not need it."; }
    else if (!live) { t = "No preview"; s = "Not connected to the recorder."; }
    else if (!hz) { t = why || "No preview"; s = "It comes back by itself."; }
    else if (!pv.at || Date.now() - pv.at > 3000) { t = "Waiting for the camera..."; s = ""; }
    else { img = true; }
    $("pimg").hidden = !img;
    $("pmsg").hidden = img;
    $("pmt").textContent = t; $("pms").textContent = s;
    $("grid").hidden = !(pv.grid && img);
    var l = $("tagl"), r = $("tagr");
    l.hidden = r.hidden = !img;
    if (img) {
      l.textContent = "";
      if (v === "recording") { var dot = document.createElement("i"); l.appendChild(dot); l.appendChild(document.createTextNode("REC " + clock(st.seconds))); }
      else { l.appendChild(document.createTextNode("Preview")); }
      r.textContent = (Math.round(hz * 10) / 10) + " / s";
    }
    var note = $("pnote");
    if (pv.on && live && hz && why) { note.textContent = why; note.hidden = false; } else { note.hidden = true; }
    var tp = $("tgp");
    tp.textContent = pv.on ? "Preview: on" : "Preview: off";
    tp.className = "tg" + (pv.on ? " on" : "");
    tp.setAttribute("aria-pressed", pv.on ? "true" : "false");
    var tg = $("tgg");
    tg.className = "tg" + (pv.grid && pv.on ? " on" : "");
    tg.setAttribute("aria-pressed", pv.grid ? "true" : "false");
    tg.disabled = !pv.on;
  }

  function pvNext(ms) { clearTimeout(pv.timer); pv.timer = setTimeout(pvTick, ms); }

  function pvTick() {
    var hz = previewHz(), v = view(), live = (v === "ready" || v === "recording" || v === "saving" || v === "safe");
    if (pv.busy) { pvNext(200); return; }
    if (!pv.on || document.hidden || !KEY || !live || !hz) { pvNext(400); return; }
    pv.busy = true;
    var t0 = Date.now();
    pv.ctl = ("AbortController" in window) ? new AbortController() : null;
    var to = setTimeout(function () { if (pv.ctl) { pv.ctl.abort(); } }, 3000);
    fetch("api/frame?k=" + encodeURIComponent(KEY) + "&s=" + pv.seq, { cache: "no-store", signal: pv.ctl ? pv.ctl.signal : undefined })
      .then(function (r) {
        if (r.status === 403) { badKey = true; throw new Error("key"); }
        if (r.status !== 200) { return null; }
        var n = parseInt(r.headers.get("X-Seq"), 10);
        return r.blob().then(function (b) { return { b: b, n: n }; });
      })
      .then(function (got) {
        if (!got || !pv.on) { return; }
        var u = URL.createObjectURL(got.b);
        $("pimg").src = u;
        if (pv.url) { URL.revokeObjectURL(pv.url); }
        pv.url = u; pv.seq = isNaN(got.n) ? pv.seq : got.n; pv.at = Date.now();
        renderPreview(view(), true);
      })
      .catch(function () { })
      .then(function () {
        clearTimeout(to); pv.busy = false;
        // ask twice as often as pictures are made, so one is never more than half a period late
        pvNext(Math.max(50, Math.min(2000, 500 / (previewHz() || 1) - (Date.now() - t0))));
      });
  }

  $("tgp").addEventListener("click", function () {
    pv.on = !pv.on;
    if (!pv.on) { if (pv.ctl) { pv.ctl.abort(); } pv.at = 0; }
    render(); pvNext(0);
  });
  $("tgg").addEventListener("click", function () {
    pv.grid = !pv.grid;
    try { window.localStorage.setItem("gimbleGrid", pv.grid ? "1" : "0"); } catch (e) { }
    render();
  });

  function send(cmd, value) {
    var body = JSON.stringify({ k: KEY, cmd: cmd, value: value });
    return fetch("api/cmd", { method: "POST", body: body, headers: { "Content-Type": "application/json" }, cache: "no-store" })
      .then(function (r) { if (r.status === 403) { badKey = true; } return r.ok; })
      .catch(function () { return false; })
      .then(function (ok) { setTimeout(poll, 400); return ok; });
  }

  function poll() {
    if (busy || !KEY) { render(); return; }
    busy = true;
    var ctl = ("AbortController" in window) ? new AbortController() : null;
    var to = setTimeout(function () { if (ctl) { ctl.abort(); } }, 3000);
    fetch("api/status?k=" + encodeURIComponent(KEY), { cache: "no-store", signal: ctl ? ctl.signal : undefined })
      .then(function (r) { if (r.status === 403) { badKey = true; throw new Error("key"); } if (!r.ok) { throw new Error("http"); } return r.json(); })
      .then(function (j) { st = j; lastOk = Date.now(); badKey = false; })
      .catch(function () { })
      .then(function () { clearTimeout(to); busy = false; render(); });
  }

  function stepRate(d) {
    if (!st) { return; }
    var cur = (shownRate !== null && Date.now() < rateUntil) ? shownRate : st.rate;
    var n = Math.max(0, Math.min(MAX_RATE, Math.round(cur) + d));
    if (n === cur) { return; }
    shownRate = n; rateUntil = Date.now() + 2500; showRate(n);
    send("rate", n);
  }
  $("minus").addEventListener("click", function () { stepRate(-1); });
  $("plus").addEventListener("click", function () { stepRate(1); });

  function endHold() {
    if (holdTimer !== null) { clearInterval(holdTimer); holdTimer = null; }
    $("fill").style.width = "0";
  }
  var btn = $("btn");
  btn.addEventListener("click", function () { if (mode === "start") { send("start"); } });
  btn.addEventListener("pointerdown", function (e) {
    if (mode !== "stop") { return; }
    e.preventDefault(); endHold(); holdT0 = Date.now();
    holdTimer = setInterval(function () {
      var p = (Date.now() - holdT0) / HOLD_MS;
      $("fill").style.width = Math.min(100, p * 100) + "%";
      if (p >= 1) { endHold(); send("stop"); }
    }, 30);
  });
  ["pointerup", "pointercancel", "pointerleave"].forEach(function (n) { btn.addEventListener(n, endHold); });
  btn.addEventListener("contextmenu", function (e) { e.preventDefault(); });

  document.addEventListener("visibilitychange", function () { if (!document.hidden) { poll(); } });
  setInterval(poll, 1000);
  poll();
  pvNext(300);
})();
</script>
</body>
</html>
"""
