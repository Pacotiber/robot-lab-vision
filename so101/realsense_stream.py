#!/usr/bin/env python
"""
Raw video of an Intel RealSense D4xx on the local network, for the Vision Pro (or any browser).

No hand tracking and no drawing on the images: what the camera sees, as it sees it.

    http://<PC>:8091/               page that shows both streams (to check from a browser)
    http://<PC>:8091/video.mjpg     colour, MJPEG (multipart/x-mixed-replace, one JPEG per part)
    http://<PC>:8091/depth.mjpg     depth, false colours (near = red, far = blue), MJPEG
    http://<PC>:8091/color.jpg      the latest colour image
    http://<PC>:8091/depth.png      the latest depth image, 16-bit PNG, millimetres (0 = unknown)
    http://<PC>:8091/info           JSON: sizes, frame rate, intrinsics, frame number

Each MJPEG part carries "X-Seq" (frame number) and "X-Time" (seconds, clock of this PC) headers.

so101_bridge.py starts it when asked (`--camera`, or "o" to its question at start). It needs pyrealsense2, which is
in so101\\.venv-stereo (see README); alone:

    .venv-stereo\\Scripts\\python.exe realsense_stream.py [--port 8091] [--quality 80]

Only one program can use the camera: not together with phone_hand.py --source realsense.
Anyone on the local network can watch the stream while it runs.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np

DEFAULT_PORT = 8091
RETRY = 2.0  # s between two attempts to open the camera
# (colour w, h, fps), (depth w, h, fps), best first: 848x480 is the depth resolution Intel recommends for the D435,
# over USB 2 only the 640x480 / 15 fps pair goes through.
MODES = [((640, 480, 30), (848, 480, 30)), ((640, 480, 30), (640, 480, 30)), ((640, 480, 15), (640, 480, 15))]


class Frames:
    """The latest images, shared between the camera thread and the HTTP clients. Each image is compressed once,
    when the first client asks for it, whatever the number of clients."""

    def __init__(self, quality: int = 80):
        self.quality = quality
        self.ready = threading.Condition()
        self.seq = 0
        self.time = 0.0
        self.color: np.ndarray | None = None  # BGR, uint8
        self.depth: np.ndarray | None = None  # uint16, millimetres
        self.info: dict = {"camera": None, "status": "démarrage de la caméra…"}
        self._cache: dict[str, tuple[int, bytes]] = {}
        self.running = True

    def publish(self, color: np.ndarray, depth: np.ndarray | None, now: float | None = None) -> None:
        with self.ready:
            self.color, self.depth = color, depth
            self.seq += 1
            self.time = time.time() if now is None else now
            self.ready.notify_all()

    def set_status(self, text: str, **info) -> None:
        with self.ready:
            self.info = {**self.info, **info, "status": text}

    def encoded(self, kind: str) -> tuple[int, float, bytes | None]:
        """(frame number, time, image) of the latest frame: kind = color.jpg, depth.jpg or depth.png."""
        import cv2

        with self.ready:
            seq, stamp, color, depth = self.seq, self.time, self.color, self.depth
            cached = self._cache.get(kind)
        if cached is not None and cached[0] == seq:
            return seq, stamp, cached[1]
        if kind == "color.jpg":
            image = None if color is None else cv2.imencode(".jpg", color, [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1]
        elif kind == "depth.png":
            image = None if depth is None else cv2.imencode(".png", depth)[1]
        elif kind == "depth.jpg":
            image = None if depth is None else cv2.imencode(".jpg", false_colours(depth),
                                                            [cv2.IMWRITE_JPEG_QUALITY, self.quality])[1]
        else:
            raise ValueError(kind)
        data = None if image is None else image.tobytes()
        if data is not None:
            with self.ready:
                self._cache[kind] = (seq, data)
        return seq, stamp, data

    def wait(self, seq: int, timeout: float = 1.0) -> int:
        """Block until a frame newer than `seq` arrives (or timeout); returns the latest frame number."""
        with self.ready:
            self.ready.wait_for(lambda: self.seq != seq or not self.running, timeout=timeout)
            return self.seq


def false_colours(depth_mm: np.ndarray, near: float = 200, far: float = 2000) -> np.ndarray:
    """Depth in millimetres -> BGR image: near = red, far = blue, unknown = black."""
    import cv2

    scaled = np.clip((far - depth_mm.astype(np.float32)) / (far - near), 0, 1)
    image = cv2.applyColorMap((scaled * 255).astype(np.uint8), cv2.COLORMAP_JET)
    image[depth_mm == 0] = 0
    return image


class RealSense:
    """Colour and depth of the first RealSense found, raw: the depth is not aligned on the colour image."""

    def __init__(self):
        import pyrealsense2 as rs

        devices = rs.context().query_devices()
        if len(devices) == 0:
            raise RuntimeError("aucune RealSense branchée")
        device = devices[0]
        self.name = device.get_info(rs.camera_info.name)
        self.usb = device.get_info(rs.camera_info.usb_type_descriptor) \
            if device.supports(rs.camera_info.usb_type_descriptor) else "?"
        self.pipeline = rs.pipeline()
        profile, error = None, None
        for (cw, ch, cf), (dw, dh, df) in MODES:
            config = rs.config()
            config.enable_stream(rs.stream.color, cw, ch, rs.format.bgr8, cf)
            config.enable_stream(rs.stream.depth, dw, dh, rs.format.z16, df)
            try:
                profile = self.pipeline.start(config)
                self.fps = min(cf, df)
                break
            except RuntimeError as e:
                error = e
        if profile is None:
            raise RuntimeError(f"aucun mode accepté par la caméra ({error})")
        self.to_mm = profile.get_device().first_depth_sensor().get_depth_scale() * 1000

        def intrinsics(stream):
            i = profile.get_stream(stream).as_video_stream_profile().get_intrinsics()
            return {"size": [i.width, i.height], "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy}

        self.info = {"camera": self.name, "usb": self.usb, "fps": self.fps,
                     "color": intrinsics(rs.stream.color), "depth": intrinsics(rs.stream.depth)}

    def read(self, timeout_ms: int = 1000) -> tuple[np.ndarray, np.ndarray] | None:
        try:
            frames = self.pipeline.wait_for_frames(timeout_ms)
        except RuntimeError:
            return None
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if not color:
            return None
        bgr = np.asanyarray(color.get_data()).copy()
        mm = None
        if depth:
            raw = np.asanyarray(depth.get_data())
            mm = raw.copy() if abs(self.to_mm - 1) < 1e-6 else np.round(raw * self.to_mm).astype(np.uint16)
        return bgr, mm

    def close(self) -> None:
        try:
            self.pipeline.stop()
        except Exception:
            pass


def camera_loop(frames: Frames, say=print) -> None:
    """Open the camera, publish every frame; when it is missing or stops sending, try again every RETRY s."""
    try:
        import pyrealsense2  # noqa: F401
    except ImportError:
        frames.set_status("pyrealsense2 manque : lance avec so101\\.venv-stereo (voir README)")
        say("Vidéo RealSense : pyrealsense2 manque (environnement so101\\.venv-stereo, voir README).")
        return
    said = None
    while frames.running:
        try:
            camera = RealSense()
        except RuntimeError as e:
            text = f"RealSense indisponible : {e} · nouvel essai toutes les {RETRY:.0f} s"
            frames.set_status(text)
            if text != said:
                say("Vidéo :", text)
                said = text
            time.sleep(RETRY)
            continue
        said = None
        frames.set_status("en direct", **camera.info)
        say(f"Vidéo : {camera.name} (USB {camera.usb}), {camera.info['color']['size'][0]}×"
            f"{camera.info['color']['size'][1]} à {camera.fps} im/s.")
        silent_since = time.monotonic()
        try:
            while frames.running:
                got = camera.read()
                if got is None:
                    if time.monotonic() - silent_since > 3.0:
                        frames.set_status("la RealSense ne répond plus · nouvel essai")
                        say("Vidéo : la RealSense ne répond plus, nouvel essai.")
                        break
                    continue
                silent_since = time.monotonic()
                frames.publish(*got)
        finally:
            camera.close()


PAGE = """<!doctype html><meta charset="utf-8"><title>RealSense</title>
<style>body{background:#111;color:#ddd;font:14px system-ui;margin:16px}img{max-width:49%;background:#000}</style>
<p id="s">…</p><img src="/video.mjpg"> <img src="/depth.mjpg">
<script>setInterval(async()=>{const i=await (await fetch('/info')).json();
document.getElementById('s').textContent=(i.camera||'RealSense')+' · '+i.status+' · image '+i.seq},1000)</script>"""


class Handler(BaseHTTPRequestHandler):
    frames: Frames = None  # set by serve()

    def log_message(self, *args):
        pass

    def _send(self, body: bytes, kind: str, code: int = 200, headers: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split("?")[0]
        f = self.frames
        try:
            if path == "/":
                self._send(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/info":
                with f.ready:
                    info = {**f.info, "seq": f.seq, "time": f.time}
                self._send(json.dumps(info).encode(), "application/json")
            elif path in ("/video.mjpg", "/depth.mjpg"):
                self._stream("color.jpg" if path == "/video.mjpg" else "depth.jpg")
            elif path in ("/color.jpg", "/depth.png"):
                seq, stamp, data = f.encoded(path[1:])
                if data is None:
                    self._send(f.info["status"].encode(), "text/plain; charset=utf-8", 503)
                else:
                    self._send(data, "image/jpeg" if path.endswith("jpg") else "image/png",
                               headers={"X-Seq": str(seq), "X-Time": f"{stamp:.3f}"})
            else:
                self._send(b"not found", "text/plain", 404)
        except (ConnectionError, OSError):
            pass

    def _stream(self, kind: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        f, seq = self.frames, -1
        while f.running:
            latest = f.wait(seq)
            if latest == seq:
                continue
            new, stamp, data = f.encoded(kind)
            seq = new
            if data is None:
                continue
            self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nX-Seq: " + str(new).encode() +
                             f"\r\nX-Time: {stamp:.3f}".encode() +
                             b"\r\nContent-Length: " + str(len(data)).encode() + b"\r\n\r\n" + data + b"\r\n")
            self.wfile.flush()


def serve(frames: Frames, port: int = DEFAULT_PORT, host: str = "0.0.0.0") -> ThreadingHTTPServer:
    """HTTP server in a background thread (stop it with .shutdown())."""
    handler = type("BoundHandler", (Handler,), {"frames": frames})
    server = ThreadingHTTPServer((host, port), handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main() -> None:
    import sys

    from so101_bridge import local_addresses

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port HTTP (défaut 8091)")
    parser.add_argument("--quality", type=int, default=80, help="qualité JPEG, 1 à 100")
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")
    frames = Frames(min(100, max(1, args.quality)))
    try:
        server = serve(frames, args.port)
    except OSError:
        print(f"Vidéo : le port {args.port} est déjà pris (un autre flux tourne sans doute encore).", flush=True)
        raise SystemExit(1)
    addresses = local_addresses() or ["127.0.0.1"]
    print("Vidéo brute de la RealSense : " + "  ou  ".join(f"http://{a}:{args.port}/video.mjpg" for a in addresses),
          flush=True)
    try:
        camera_loop(frames, say=lambda *a: print(*a, flush=True))
        while frames.running:  # no pyrealsense2: keep answering /info with the reason
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        frames.running = False
        server.shutdown()


if __name__ == "__main__":
    main()
