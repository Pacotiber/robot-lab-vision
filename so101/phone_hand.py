#!/usr/bin/env python
"""
Robot Lab -> SO-101 with an iPhone: the HandCam app (iPhoneApp/) runs MediaPipe on the phone camera and sends the
hand landmarks to this program, which turns them into exactly the packets of the Vision Pro app for
so101_bridge.py (unchanged), and serves a dashboard with the phone video and the tracking.

The phone lies flat, cameras toward the ceiling, the hand above it.

Same algorithms as the Vision Pro app, imported from stereo_hand.py: palm frame (x toward the fingers, z toward
the index side), pinch hysteresis (closed under 25 mm, open over 35 mm), workshop frame (x forward, y left, z up),
0.2 s hold, Pause / Recaler / Départ. The bridge still does the clutch, the IK and the safety.

How the 3D comes out of one camera:
- MediaPipe gives, for each hand, 21 pixel landmarks and a metric 3D hand ("world landmarks", camera axes, centred
  on the hand). The palm orientation comes from that 3D hand, so it does not depend on pixel noise.
- Where the hand is: the translation that makes the 3D hand project onto the pixel landmarks (least squares).
- MediaPipe's hand has an average size: a bigger hand would look farther. When the phone sends depth (the dual
  wide camera, i.e. the two rear cameras, or the front TrueDepth camera), the first second of tracking measures
  that size ratio once; otherwise motions are just scaled by it, which the bridge's clutch tolerates.

    python so101_bridge.py --dry-run          (or --port COM8) in a first terminal
    python phone_hand.py                      then open http://127.0.0.1:8090
    on the phone: HandCam, type the PC address shown here, put the phone down cameras up.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import struct
import threading
import time
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

from stereo_hand import (BONES, DEFAULT_UDP_PORT, HOLD_TIME, INDEX_TIP, PALM, THUMB_TIP, OneEuro, PinchFilter, Session,
                         palm_frame, tilt_and_roll)

PHONE_PROTOCOL = 1
PHONE_UDP_PORT = 8766  # landmarks from the phone
PHONE_VIDEO_PORT = 8767  # JPEG frames from the phone (TCP)
WEB_PORT = 8090
MOUNT_FILE = Path(__file__).with_name(".phone_mount.json")  # remembers "forward" between runs
SCALE_FRAMES = 30  # frames with depth used to measure the hand size, once


# --------------------------------------------------------------------------------------------------------
# Messages from the phone
# --------------------------------------------------------------------------------------------------------
@dataclass
class PhoneHand:
    label: str  # MediaPipe's handedness label, "Left" / "Right"
    score: float
    uv: np.ndarray  # 21 x 2 pixels
    world: np.ndarray  # 21 x 3 metres, camera axes, around the hand centre
    depth: np.ndarray  # 21 depths in metres (nan where the phone had none)


@dataclass
class PhoneFrame:
    seq: int
    t: float
    size: tuple[int, int]
    k: np.ndarray  # 3 x 3 intrinsics for this frame size
    camera: str
    accuracy: str | None  # "absolute" / "relative" depth, None without depth
    hands: list[PhoneHand]


def parse_phone(data: bytes) -> PhoneFrame | None:
    """One datagram from HandCam (Sources/Messages.swift). Anything malformed gives None."""
    try:
        msg = json.loads(data)
        if msg.get("v") != PHONE_PROTOCOL:
            return None
        fx, fy, cx, cy = (float(v) for v in msg["K"])
        k = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
        if not (np.isfinite(k).all() and fx > 0 and fy > 0):
            return None
        hands = []
        for h in msg.get("hands", []):
            uv, world = np.array(h["uv"], float), np.array(h["world"], float)
            depth = np.array([np.nan if d is None else d for d in h.get("depth") or [None] * 21], float)
            if uv.shape != (21, 2) or world.shape != (21, 3) or depth.shape != (21,):
                continue
            if not (np.isfinite(uv).all() and np.isfinite(world).all()):
                continue
            hands.append(PhoneHand(str(h.get("label", "")), float(h.get("score", 0)), uv, world, depth))
        size = (int(msg["w"]), int(msg["h"]))
        return PhoneFrame(int(msg.get("seq", 0)), float(msg.get("t", 0)), size, k, str(msg.get("camera", "")),
                          msg.get("accuracy"), hands)
    except (ValueError, KeyError, TypeError):
        return None


def read_video_frames(sock: socket.socket):
    """JPEG frames from the phone's TCP stream: [length u32 big endian][seq u32][JPEG], forever."""
    buffer = b""
    while True:
        while len(buffer) < 8:
            chunk = sock.recv(65536)
            if not chunk:
                return
            buffer += chunk
        length, seq = struct.unpack(">II", buffer[:8])
        if length > 5_000_000:
            raise ValueError("trame vidéo invalide")
        while len(buffer) < 8 + length:
            chunk = sock.recv(65536)
            if not chunk:
                return
            buffer += chunk
        yield seq, buffer[8:8 + length]
        buffer = buffer[8 + length:]


# --------------------------------------------------------------------------------------------------------
# One camera -> palm pose
# --------------------------------------------------------------------------------------------------------
def solve_translation(world: np.ndarray, uv: np.ndarray, k: np.ndarray) -> tuple[np.ndarray, float]:
    """Translation t such that the 3D hand `world + t` projects onto the pixels `uv` (linear least squares).

    The hand keeps MediaPipe's own orientation (its world landmarks are in camera axes), so a palm seen face-on
    cannot flip between two mirror poses as a full pose solver could. Returns t and the median reprojection error.
    """
    fx, fy, cx, cy = k[0, 0], k[1, 1], k[0, 2], k[1, 2]
    du, dv = uv[:, 0] - cx, uv[:, 1] - cy
    n = len(world)
    a = np.zeros((2 * n, 3))
    b = np.zeros(2 * n)
    # fx (X + tx) = du (Z + tz)  and  fy (Y + ty) = dv (Z + tz)
    a[:n, 0], a[:n, 2], b[:n] = fx, -du, du * world[:, 2] - fx * world[:, 0]
    a[n:, 1], a[n:, 2], b[n:] = fy, -dv, dv * world[:, 2] - fy * world[:, 1]
    t = np.linalg.lstsq(a, b, rcond=None)[0]
    cam = world + t
    if (cam[:, 2] <= 0).any():
        return t, float("inf")
    proj = np.column_stack([fx * cam[:, 0] / cam[:, 2] + cx, fy * cam[:, 1] / cam[:, 2] + cy])
    return t, float(np.median(np.linalg.norm(proj - uv, axis=1)))


def rot_z(angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


@dataclass
class PhoneSample:
    position: np.ndarray  # palm centre, workshop frame (m)
    rotation: np.ndarray  # palm frame, workshop frame
    grip: float | None
    closed: bool | None
    time: float
    error: float  # median reprojection error (px)
    points: np.ndarray  # 21 joints, workshop frame (m)
    ready: bool  # False while the hand size is being measured: the arm must not follow yet


class PhoneHandTracker:
    """The phone lies flat, lens up: camera z = up. "Forward" is a turn about the vertical (yaw), set once."""

    def __init__(self, hand: str = "right", swap_hands: bool = False, yaw: float = 0.0, use_depth: bool = True,
                 smoothing: bool = True, max_error: float = 15.0, scale: float | None = None):
        self.hand, self.swap_hands, self.yaw = hand, swap_hands, yaw
        self.use_depth, self.smoothing, self.max_error = use_depth, smoothing, max_error
        self.fixed_scale = scale
        self.position_filter = OneEuro(min_cutoff=1.5, beta=8.0)
        self.axis_filters = (OneEuro(min_cutoff=1.5, beta=0.6), OneEuro(min_cutoff=1.5, beta=0.6))
        self.pinch_filter = PinchFilter()
        self.last: PhoneSample | None = None
        self.reason = "pas encore de données du téléphone"
        self.chosen: PhoneHand | None = None
        self.measure_scale()

    # -- settings that change the geometry --
    @property
    def mount(self) -> np.ndarray:
        """Camera -> workshop. Lens up: camera x, y, z = forward, left, up when yaw = 0."""
        return rot_z(self.yaw)

    def measure_scale(self) -> None:
        """Measure the hand size again from the depth (or keep MediaPipe's when there is none)."""
        self.scale = self.fixed_scale
        self._ratios: list[float] = []
        self._scale_frames = 0
        self._reset_filters()

    def set_forward(self, sample: PhoneSample) -> float:
        """The fingers of `sample` point forward from now on. Returns the new yaw (rad)."""
        x = sample.rotation[:, 0]
        if math.hypot(x[0], x[1]) < 0.3:
            raise ValueError("doigts trop verticaux : tends la main à plat, doigts vers l'avant")
        self.yaw -= math.atan2(x[1], x[0])
        self.yaw = (self.yaw + math.pi) % (2 * math.pi) - math.pi
        self._reset_filters()
        self.last = None
        return self.yaw

    def side_of(self, label: str) -> str:
        """MediaPipe names hands as in a selfie (mirrored image); a phone camera image is not mirrored."""
        side = "left" if label.lower() == "right" else "right"
        if self.swap_hands:
            side = "left" if side == "right" else "right"
        return side

    def _reset_filters(self) -> None:
        self.position_filter.reset()
        for f in self.axis_filters:
            f.reset()

    # -- tracking --
    def update(self, frame: PhoneFrame | None, now: float) -> PhoneSample | None:
        fresh = self._measure(frame, now) if frame is not None else None
        if fresh is not None:
            self.last = fresh
        if self.last is not None and now - self.last.time < HOLD_TIME:
            return self.last
        if self.last is not None:
            self.last = None
            self._reset_filters()
        return None

    def _measure(self, frame: PhoneFrame, now: float) -> PhoneSample | None:
        mine = [h for h in frame.hands if self.hand == "any" or self.side_of(h.label) == self.hand]
        hand = max(mine, key=lambda h: h.score, default=None)
        self.chosen = hand
        if hand is None:
            self.reason = "main absente" if not frame.hands else "ce n'est pas la main qui pilote"
            return None
        t, error = solve_translation(hand.world, hand.uv, frame.k)
        if not error <= self.max_error:
            self.reason = f"main incohérente ({error:.0f} px)"
            return None
        cam = hand.world + t
        distance = float(np.median(cam[:, 2]))
        if not 0.03 <= distance <= 2.0:
            self.reason = f"main hors de portée ({distance:.2f} m)"
            return None
        if self.scale is None:
            self._learn_scale(hand, cam)
        scale = self.scale if self.scale is not None else 1.0
        points = (scale * cam) @ self.mount.T
        frame_ = palm_frame(points)
        if frame_ is None:
            self.reason = "paume mal vue"
            return None
        origin, rot = frame_
        self.pinch_filter.update(scale * float(np.linalg.norm(hand.world[THUMB_TIP] - hand.world[INDEX_TIP])), now)
        if self.smoothing:
            origin = self.position_filter(origin, now)
            x = self.axis_filters[0](rot[:, 0], now)
            z = self.axis_filters[1](rot[:, 2], now)
            x = x / np.linalg.norm(x)
            z = z - (z @ x) * x
            z = z / np.linalg.norm(z)
            rot = np.column_stack([x, np.cross(z, x), z])
        ready = self.scale is not None
        self.reason = "" if ready else "mesure de la taille de la main…"
        return PhoneSample(origin, rot, self.pinch_filter.grip, self.pinch_filter.closed, now, error, points, ready)

    def _learn_scale(self, hand: PhoneHand, cam: np.ndarray) -> None:
        """Depth seen by the phone / depth of MediaPipe's average hand, over the palm, for SCALE_FRAMES frames."""
        self._scale_frames += 1
        if self.use_depth:
            depth = hand.depth[list(PALM)]
            ok = np.isfinite(depth) & (depth > 0.03) & (depth < 3)
            if ok.sum() >= 3:
                self._ratios.append(float(np.median(depth[ok] / cam[list(PALM), 2][ok])))
        if self._scale_frames >= SCALE_FRAMES:
            if len(self._ratios) >= SCALE_FRAMES // 2:
                self.scale = float(np.clip(np.median(self._ratios), 0.5, 2.0))
            else:
                self.scale = 1.0  # no usable depth: MediaPipe's average hand
            self._reset_filters()


# --------------------------------------------------------------------------------------------------------
# The running program: phone -> tracker -> bridge, and the dashboard
# --------------------------------------------------------------------------------------------------------
class App:
    def __init__(self, args):
        self.args = args
        saved = json.loads(MOUNT_FILE.read_text()) if MOUNT_FILE.exists() else {}
        yaw = math.radians(args.yaw) if args.yaw is not None else float(saved.get("yaw", 0.0))
        self.tracker = PhoneHandTracker(args.hand, args.swap_hands, yaw, not args.no_depth,
                                        not args.no_smoothing, scale=args.hand_scale)
        side = "right" if args.hand == "any" else args.hand
        self.session = Session(side)
        self.lock = threading.Lock()
        self.frame: PhoneFrame | None = None
        self.frame_time = 0.0
        self.phone_address = None
        self.phone_fps = 0.0
        self.sample: PhoneSample | None = None
        self.reply = ""
        self.reply_time = 0.0
        self.jpeg: bytes | None = None
        self.jpeg_seq = 0
        self.video_ready = threading.Condition()
        self.video_connected = False
        self.notice = ""
        self.want_forward = False
        self.running = True

    # -- network threads --
    def phone_loop(self, sock: socket.socket) -> None:
        count, since = 0, time.monotonic()
        while self.running:
            try:
                data, address = sock.recvfrom(65536)
            except socket.timeout:
                continue
            except OSError:
                if not self.running:
                    return
                continue
            frame = parse_phone(data)
            if frame is None:
                continue
            now = time.monotonic()
            count += 1
            with self.lock:
                self.frame, self.frame_time, self.phone_address = frame, now, address[0]
                if now - since >= 1.0:
                    self.phone_fps, count, since = count / (now - since), 0, now

    def video_loop(self, server: socket.socket) -> None:
        while self.running:
            try:
                conn, _ = server.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            conn.settimeout(5.0)
            self.video_connected = True
            try:
                for seq, jpeg in read_video_frames(conn):
                    with self.video_ready:
                        self.jpeg, self.jpeg_seq = jpeg, seq
                        self.video_ready.notify_all()
            except (OSError, ValueError):
                pass
            finally:
                self.video_connected = False
                conn.close()

    def control_loop(self, bridge: socket.socket) -> None:
        """60 Hz: newest phone frame -> tracker -> packet for the bridge (also when nothing new: 'no hand')."""
        target = (self.args.bridge_host, self.args.bridge_port)
        last_seq = None
        while self.running:
            time.sleep(1 / 120)
            now = time.monotonic()
            with self.lock:
                frame = self.frame if self.frame is not None and self.frame.seq != last_seq else None
                if frame is not None:
                    last_seq = frame.seq
                if self.frame is not None and now - self.frame_time > 0.5:
                    self.tracker.reason = "le téléphone n'envoie plus rien"
                sample = self.tracker.update(frame, now)
                if self.want_forward and sample is not None and sample.ready:
                    self.want_forward = False
                    try:
                        yaw = self.tracker.set_forward(sample)
                        MOUNT_FILE.write_text(json.dumps({"yaw": yaw}))
                        self.session.recenter()  # the frame turned: the bridge must take a new reference
                        self.notice = f"avant enregistré ({math.degrees(yaw):.0f}°)"
                    except ValueError as e:
                        self.notice = str(e)
                    sample = None
                self.sample = sample
                packet = self.session.packet(sample if sample is not None and sample.ready else None, now)
            try:
                bridge.sendto(packet, target)
            except OSError:
                pass
            try:
                while True:
                    msg = json.loads(bridge.recv(2048))
                    self.reply = f"{msg.get('state', '?')} {msg.get('msg', '')}".strip()
                    self.reply_time = now
            except (BlockingIOError, ConnectionResetError, ValueError, OSError):
                pass

    # -- dashboard --
    def state(self) -> dict:
        now = time.monotonic()
        with self.lock:
            frame, sample, tracker, session = self.frame, self.sample, self.tracker, self.session
            hands = []
            if frame is not None and now - self.frame_time < 0.5:
                for h in frame.hands:
                    side = tracker.side_of(h.label)
                    hands.append({"side": side, "score": round(h.score, 2), "chosen": h is tracker.chosen,
                                  "uv": np.round(h.uv, 1).tolist()})
            out = {
                "phone": {
                    "address": self.phone_address, "fps": round(self.phone_fps, 1),
                    "age": None if frame is None else round(now - self.frame_time, 2),
                    "camera": frame.camera if frame else None, "depth": frame.accuracy if frame else None,
                    "size": list(frame.size) if frame else None, "video": self.video_connected,
                },
                "hands": hands, "bones": BONES,
                "status": session.status() or ("suivi" if sample is not None and sample.ready else tracker.reason),
                "notice": self.notice,
                "bridge": self.reply if now - self.reply_time < 1.0 else "",
                "paused": session.paused, "hand": tracker.hand, "swap": tracker.swap_hands,
                "yaw": round(math.degrees(tracker.yaw), 1),
                "scale": None if tracker.scale is None else round(tracker.scale, 3),
                "sample": None,
            }
            if sample is not None:
                tilt, roll = tilt_and_roll(sample.rotation)
                out["sample"] = {
                    "position": np.round(sample.position, 4).tolist(),
                    "axes": np.round(sample.rotation.T, 4).tolist(),
                    "points": np.round(sample.points - sample.position, 4).tolist(),
                    "tilt": round(tilt, 1), "roll": round(roll, 1),
                    "grip": None if sample.grip is None else round(sample.grip, 2), "closed": sample.closed,
                    "error": round(sample.error, 1), "ready": sample.ready,
                }
        return out

    def action(self, name: str) -> None:
        now = time.monotonic()
        with self.lock:
            self.notice = ""
            if name == "pause":
                self.session.toggle_pause()
            elif name == "recenter":
                self.session.recenter()
            elif name == "home":
                self.session.go_home(now)
            elif name == "forward":
                self.want_forward = True
                self.notice = "tends la main à plat, doigts vers l'avant…"
            elif name == "scale":
                self.tracker.measure_scale()
                self.session.recenter()
            elif name == "swap":
                self.tracker.swap_hands = not self.tracker.swap_hands
                self.session.recenter()
            elif name in ("left", "right"):
                self.tracker.hand = name
                self.session.side = name
                self.session.recenter()
                if self.args.hand != name:
                    self.notice = f"le pont doit être lancé avec --hand {name}"
            else:
                raise ValueError(name)


class Handler(BaseHTTPRequestHandler):
    app: App = None  # set by main()

    def log_message(self, *args):
        pass

    def _send(self, body: bytes, kind: str, code: int = 200) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(DASHBOARD.encode(), "text/html; charset=utf-8")
        elif self.path == "/state":
            self._send(json.dumps(self.app.state()).encode(), "application/json")
        elif self.path.startswith("/video.mjpg"):
            self._stream()
        else:
            self._send(b"not found", "text/plain", 404)

    def do_POST(self):
        name = self.path.rsplit("/", 1)[-1]
        try:
            self.app.action(name)
            self._send(b"{}", "application/json")
        except ValueError:
            self._send(b"unknown action", "text/plain", 404)

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        app, seq = self.app, -1
        try:
            while app.running:
                with app.video_ready:
                    app.video_ready.wait_for(lambda: app.jpeg_seq != seq or not app.running, timeout=1.0)
                    jpeg, new = app.jpeg, app.jpeg_seq
                if jpeg is None or new == seq:
                    continue
                seq = new
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nX-Seq: " + str(seq).encode() +
                                 b"\r\nContent-Length: " + str(len(jpeg)).encode() + b"\r\n\r\n" + jpeg + b"\r\n")
        except (ConnectionError, OSError):
            pass


def local_addresses() -> list[str]:
    found = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("192.0.2.1", 9))  # no packet is sent: only picks the interface of the default route
        found.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        found.update(a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET))
    except OSError:
        pass
    return sorted(a for a in found if not a.startswith("127."))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--bridge-host", default="127.0.0.1", help="PC qui fait tourner so101_bridge.py")
    parser.add_argument("--bridge-port", type=int, default=DEFAULT_UDP_PORT)
    parser.add_argument("--phone-port", type=int, default=PHONE_UDP_PORT, help="port UDP des points (téléphone)")
    parser.add_argument("--video-port", type=int, default=PHONE_VIDEO_PORT, help="port TCP de la vidéo (téléphone)")
    parser.add_argument("--web-port", type=int, default=WEB_PORT)
    parser.add_argument("--web-host", default="127.0.0.1", help="0.0.0.0 pour ouvrir le tableau de bord ailleurs")
    parser.add_argument("--hand", choices=["right", "left", "any"], default="right")
    parser.add_argument("--swap-hands", action="store_true", help="MediaPipe confond gauche et droite")
    parser.add_argument("--yaw", type=float, default=None,
                        help="degrés : où est l'avant pour le téléphone (sinon, le bouton « Calibrer l'avant »)")
    parser.add_argument("--no-depth", action="store_true", help="ignorer la profondeur envoyée par le téléphone")
    parser.add_argument("--hand-scale", type=float, default=None, help="taille de ta main / main moyenne de MediaPipe")
    parser.add_argument("--no-smoothing", action="store_true")
    args = parser.parse_args()

    app = App(args)
    phone = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    phone.bind(("0.0.0.0", args.phone_port))
    phone.settimeout(0.5)
    video = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    video.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    video.bind(("0.0.0.0", args.video_port))
    video.listen(1)
    video.settimeout(0.5)
    bridge = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    bridge.setblocking(False)
    Handler.app = app
    web = ThreadingHTTPServer((args.web_host, args.web_port), Handler)
    web.daemon_threads = True
    threads = [threading.Thread(target=app.phone_loop, args=(phone,), daemon=True),
               threading.Thread(target=app.video_loop, args=(video,), daemon=True),
               threading.Thread(target=app.control_loop, args=(bridge,), daemon=True),
               threading.Thread(target=web.serve_forever, daemon=True)]
    for t in threads:
        t.start()
    addresses = ", ".join(local_addresses()) or "(introuvable : ipconfig)"
    print(f"Adresse à taper dans HandCam : {addresses}  (ports {args.phone_port} et {args.video_port})")
    print(f"Tableau de bord : http://127.0.0.1:{args.web_port}   ·   pont : {args.bridge_host}:{args.bridge_port}")
    print("Ctrl+C pour arrêter.")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        with app.lock:
            app.session.paused = True
            packet = app.session.packet(None, time.monotonic())
        try:
            bridge.sendto(packet, (args.bridge_host, args.bridge_port))  # the arm holds at once
        except OSError:
            pass
        app.running = False
        with app.video_ready:
            app.video_ready.notify_all()
        web.shutdown()
        for s in (phone, video, bridge):
            s.close()


DASHBOARD = r"""<!doctype html>
<html lang="fr"><head><meta charset="utf-8"><title>SO-101 · iPhone</title>
<style>
 :root { color-scheme: light dark; --bg:#f5f5f4; --card:#fff; --ink:#1c1917; --mute:#78716c; --ok:#15803d; --warn:#b45309; --bad:#b91c1c; --line:#e7e5e4; }
 @media (prefers-color-scheme: dark) { :root { --bg:#1c1917; --card:#292524; --ink:#f5f5f4; --mute:#a8a29e; --line:#44403c; } }
 body { margin:0; font:14px/1.4 system-ui, sans-serif; background:var(--bg); color:var(--ink); }
 header { display:flex; align-items:center; gap:12px; padding:10px 16px; border-bottom:1px solid var(--line); flex-wrap:wrap; }
 header h1 { font-size:16px; margin:0 8px 0 0; }
 button { font:inherit; padding:6px 12px; border-radius:8px; border:1px solid var(--line); background:var(--card); color:var(--ink); cursor:pointer; }
 button.on { background:#b91c1c; color:#fff; border-color:#b91c1c; }
 main { display:grid; grid-template-columns: minmax(0,3fr) minmax(0,2fr); gap:16px; padding:16px; }
 .card { background:var(--card); border:1px solid var(--line); border-radius:12px; padding:12px; }
 .video { position:relative; background:#000; border-radius:8px; overflow:hidden; }
 .video img, .video canvas { display:block; width:100%; }
 .video canvas { position:absolute; inset:0; height:100%; }
 #view3d { width:100%; aspect-ratio: 4/3; display:block; cursor:grab; border-radius:8px; background:var(--bg); }
 dl { display:grid; grid-template-columns:auto 1fr; gap:4px 12px; margin:8px 0 0; }
 dt { color:var(--mute); } dd { margin:0; font-variant-numeric: tabular-nums; }
 .bar { height:10px; background:var(--line); border-radius:5px; overflow:hidden; } .bar > div { height:100%; background:var(--ok); }
 #status { font-weight:600; } .mute { color:var(--mute); font-size:12px; }
 @media (max-width: 900px) { main { grid-template-columns: 1fr; } }
</style></head><body>
<header><h1>SO-101 · iPhone</h1>
 <button id="pause" onclick="act('pause')">Pause</button>
 <button onclick="act('recenter')">Recaler</button>
 <button onclick="act('home')">Départ</button>
 <button onclick="act('forward')">Calibrer l'avant</button>
 <button onclick="act('scale')">Mesurer la main</button>
 <button onclick="act('swap')">Inverser gauche/droite</button>
 <span id="status"></span><span id="notice" class="mute"></span>
</header>
<main>
 <section class="card">
  <div class="video"><img id="video" src="/video.mjpg" alt=""><canvas id="overlay"></canvas></div>
  <dl id="phone"></dl>
 </section>
 <section class="card">
  <canvas id="view3d" width="640" height="480"></canvas>
  <div class="mute">Repère atelier : x avant (rouge), y gauche (vert), z haut (bleu). Fais glisser pour tourner.</div>
  <dl id="hand"></dl>
  <div style="margin-top:8px">Pince <span id="gripText"></span><div class="bar"><div id="grip" style="width:0"></div></div></div>
 </section>
</main>
<script>
let state = null, yaw = -0.6, pitch = 0.5;
const $ = id => document.getElementById(id);
async function act(name) { await fetch('/action/' + name, {method: 'POST'}); }
function row(k, v) { return `<dt>${k}</dt><dd>${v ?? '–'}</dd>`; }
function drawOverlay() {
  const c = $('overlay'), img = $('video'), ctx = c.getContext('2d');
  c.width = img.clientWidth; c.height = img.clientHeight; ctx.clearRect(0, 0, c.width, c.height);
  if (!state || !state.phone.size) return;
  const sx = c.width / state.phone.size[0], sy = c.height / state.phone.size[1];
  for (const h of state.hands) {
    ctx.strokeStyle = h.chosen ? '#22c55e' : '#a8a29e'; ctx.lineWidth = 3;
    for (const [i, j] of state.bones) { ctx.beginPath(); ctx.moveTo(h.uv[i][0]*sx, h.uv[i][1]*sy); ctx.lineTo(h.uv[j][0]*sx, h.uv[j][1]*sy); ctx.stroke(); }
    for (const [k, p] of h.uv.entries()) { ctx.fillStyle = (k === 4 || k === 8) ? '#f97316' : '#fff'; ctx.beginPath(); ctx.arc(p[0]*sx, p[1]*sy, 4, 0, 7); ctx.fill(); }
    ctx.fillStyle = '#fff'; ctx.font = '14px system-ui'; ctx.fillText(`${h.side} ${h.score}`, h.uv[0][0]*sx + 6, h.uv[0][1]*sy + 18);
  }
}
function project(p, w, h) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
  const x = p[0]*cy - p[1]*sy, y = p[0]*sy + p[1]*cy, z = p[2];      // turn about the vertical
  const depth = x*cp + z*sp, up = -x*sp + z*cp;                        // then tip toward the viewer
  const s = Math.min(w, h) * 2.2;
  return [w/2 - y*s, h*0.6 - up*s, depth];
}
function draw3d() {
  const c = $('view3d'), ctx = c.getContext('2d'), w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = getComputedStyle(document.body).getPropertyValue('--line'); ctx.lineWidth = 1;
  for (let i = -3; i <= 3; i++) for (const [a, b] of [[[i*0.05,-0.15,-0.08],[i*0.05,0.15,-0.08]], [[-0.15,i*0.05,-0.08],[0.15,i*0.05,-0.08]]]) {
    const p = project(a, w, h), q = project(b, w, h); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
  const s = state && state.sample; if (!s) return;
  ctx.lineWidth = 3; ctx.strokeStyle = s.ready ? '#22c55e' : '#a8a29e';
  for (const [i, j] of state.bones) { const p = project(s.points[i], w, h), q = project(s.points[j], w, h); ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(q[0], q[1]); ctx.stroke(); }
  const o = project([0,0,0], w, h);
  for (const [k, col] of [[0,'#dc2626'],[1,'#16a34a'],[2,'#2563eb']]) { const a = s.axes[k], e = project([a[0]*0.07, a[1]*0.07, a[2]*0.07], w, h);
    ctx.strokeStyle = col; ctx.lineWidth = 4; ctx.beginPath(); ctx.moveTo(o[0], o[1]); ctx.lineTo(e[0], e[1]); ctx.stroke(); }
}
function render() {
  if (!state) return;
  const p = state.phone, s = state.sample;
  $('status').textContent = state.paused ? 'PAUSE' : state.status;
  $('status').style.color = state.paused ? 'var(--bad)' : (s && s.ready ? 'var(--ok)' : 'var(--warn)');
  $('notice').textContent = state.notice; $('pause').classList.toggle('on', state.paused);
  $('phone').innerHTML = row('Téléphone', p.address ? `${p.address} · ${p.fps} im/s · il y a ${p.age} s` : 'pas encore connecté')
    + row('Caméra', p.camera ? `${p.camera} · ${p.size.join('×')} · profondeur ${p.depth ?? 'aucune'}` : null)
    + row('Vidéo', p.video ? 'reçue' : 'pas de flux') + row('Pont', state.bridge || 'pas de réponse');
  $('hand').innerHTML = row('Main', `${state.hand}${state.swap ? ' (gauche/droite inversées)' : ''}`)
    + row('Doigts', s ? `${s.tilt}° vers le bas, roulis ${s.roll}°` : null)
    + row('Paume', s ? s.position.map(v => (v*100).toFixed(1)).join(' / ') + ' cm' : null)
    + row('Erreur', s ? `${s.error} px` : null)
    + row('Taille de main', state.scale === null ? 'en mesure…' : `× ${state.scale}`)
    + row('Avant', `${state.yaw}°`);
  const g = s && s.grip !== null ? s.grip : null;
  $('grip').style.width = g === null ? '0' : `${g*100}%`; $('grip').style.background = s && s.closed ? 'var(--bad)' : 'var(--ok)';
  $('gripText').textContent = g === null ? '' : (s.closed ? 'fermée' : `ouverte ${Math.round(g*100)} %`);
  drawOverlay(); draw3d();
}
async function poll() { try { state = await (await fetch('/state')).json(); render(); } catch (e) {} setTimeout(poll, 50); }
let drag = null;
$('view3d').onpointerdown = e => { drag = [e.clientX, e.clientY]; };
window.onpointerup = () => { drag = null; };
window.onpointermove = e => { if (!drag) return; yaw += (e.clientX - drag[0]) * 0.01; pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY - drag[1]) * 0.01)); drag = [e.clientX, e.clientY]; };
$('video').onerror = () => setTimeout(() => { $('video').src = '/video.mjpg?' + Date.now(); }, 1000);
poll();
</script></body></html>
"""


if __name__ == "__main__":
    main()
