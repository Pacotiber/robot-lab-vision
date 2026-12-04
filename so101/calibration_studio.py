#!/usr/bin/env python
"""
Calibration Studio: web UI to calibrate SO-101 leader/follower arms joint by joint (3-point: home, end A, end B).

Produces the exact same calibration as `lerobot-calibrate` (homing offset centred on the "home" pose, min/max
position limits), writes it to the motors and saves it where LeRobot looks for it:
~/.cache/huggingface/lerobot/calibration/robots/so101_follower/<id>.json. That is the file so101_bridge.py loads
for the same --id (default "follower"), so after saving here, run  so101_bridge.py --align  again.

For the Vision Pro teleoperation, take Home with the arm in the square pose (so101_equerre.png): it is the zero of
the bridge's model, so the alignment then only has to find the directions.

Usage (LeRobot 0.4.x environment, see the README):
    python calibration_studio.py
    then open http://127.0.0.1:8086 ; the "Pilotage" tab moves each joint inside the saved calibration.
"""

import argparse
import json
import logging
import shutil
import signal
import sys
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from serial.tools import list_ports

from lerobot.motors import MotorCalibration
from lerobot.robots.so101_follower import SO101Follower, SO101FollowerConfig
from lerobot.teleoperators.so101_leader import SO101Leader, SO101LeaderConfig

HOLD_TORQUE_LIMIT = 300  # 30 % of max torque for the joints held in place
MIN_SPAN = 50  # ticks; below this a range is certainly a mistake
WARN_SPAN = 400  # ticks (~35 deg); below this the UI warns the range looks small
RESOLUTION = 4096
CAPTURES_FILE = Path(__file__).with_name(".calibration_studio_captures.json")  # survives a crash or restart
DEG_PER_TICK = 360 / (RESOLUTION - 1)  # same conversion as LeRobot's MotorNormMode.DEGREES
DRIVE_ACCEL = 30  # x100 steps/s^2: smooth starts and stops in the Pilotage tab
DRIVE_END_MARGIN_DEG = 4.0  # Pilotage stops this far before each calibrated end
FLIP_FILE = Path(__file__).with_name(".pilotage_sens.json")  # joints whose degrees are counted the other way round
DEFAULT_FLIPS = []  # joints whose Pilotage degrees start inverted; the "Inverser le sens" box changes it per arm
SQUARE_POSE_IMAGE = Path(__file__).with_name("so101_equerre.png")
DRIVE_SPEEDS = {"lente": 300, "normale": 800, "rapide": 1600}  # Goal_Velocity, steps/s (~26, 70, 140 deg/s)
# Position gain in the Pilotage tab. LeRobot uses 16 for teleoperation; the motor's effort is P x error, so with 16
# a joint lifting the arm against gravity needs an error of 15-20 deg before it moves at all. 32 is the factory value.
DRIVE_P = 32
LOAD_WARN = 70  # % of max torque: above this the card turns red (the overload protection trips at 80 %)
RX_ERRORS = {0: "tension", 2: "température", 3: "courant", 5: "surcharge"}  # error byte of a Feetech reply

logging.basicConfig(level=logging.WARNING)


class ApiError(Exception):
    pass


class Studio:
    """Owns the serial bus. The HTTP server is single-threaded, so calls are naturally serialised."""

    def __init__(self):
        self.device = None
        self.arm = None
        self.hold = True
        self.focus = None
        self.held = set()
        self.max_torque = {}
        self.captures = {}
        self.driven = {}  # Pilotage tab: joint -> last commanded raw goal, for the joints under torque
        self.flipped = set()  # Pilotage tab: joints whose degrees count the other way round
        self.alarms = {}  # joint -> last alarm reported by the motor (surcharge...)
        self.drive_ready = False

    # ---------- helpers ----------
    def _raw_read(self, m, addr, size):
        """Read one register even if the motor flags an error (LeRobot raises on any error bit).
        Returns (value, error_byte), or (None, 0) if the motor does not answer."""
        ph, port, motor_id = self.bus.packet_handler, self.bus.port_handler, self.bus.motors[m].id
        fn = ph.read1ByteTxRx if size == 1 else ph.read2ByteTxRx
        value, comm, error = fn(port, motor_id, addr)
        return (value, error) if comm == 0 else (None, 0)

    def _write(self, reg, m, value):
        """bus.write that survives a motor in protection: the motor still executes the instruction, it only reports
        its alarm in the reply. The register is read back to make sure, and an alarm left on is explained."""
        try:
            self.bus.write(reg, m, value, normalize=False, num_retry=3)
        except RuntimeError as e:
            if "RxPacketError" not in str(e):
                raise
            addr, size = self.bus.model_ctrl_table[self.bus.motors[m].model][reg]
            back, error = self._raw_read(m, addr, size)
            alarm = ", ".join(n for b, n in RX_ERRORS.items() if error & (1 << b)) or "erreur"
            if back != value:
                raise ApiError(
                    f"{m} (ID {self.bus.motors[m].id}) est en protection ({alarm}) et refuse les ordres. "
                    "Soutiens le bras, coupe le 5 V 3 secondes puis reconnecte."
                ) from e
            self.alarms[m] = alarm
    @property
    def bus(self):
        if self.device is None:
            raise ApiError("Aucun bras connecté.")
        return self.device.bus

    @property
    def motors(self):
        return list(self.bus.motors)

    def _check_joint(self, joint):
        if joint not in self.bus.motors:
            raise ApiError(f"Articulation inconnue : {joint}")

    def _release(self, motors):
        for m in motors:
            self._write("Torque_Enable", m, 0)
            self._write("Torque_Limit", m, self.max_torque[m])
            self.held.discard(m)
            self.driven.pop(m, None)

    def _hold_in_place(self, m):
        pos = self.bus.read("Present_Position", m, normalize=False, num_retry=3)
        self.bus.write("Goal_Position", m, pos, normalize=False, num_retry=3)
        self.bus.write("Torque_Limit", m, HOLD_TORQUE_LIMIT, normalize=False, num_retry=3)
        self.bus.enable_torque(m, num_retry=3)
        self.held.add(m)

    def _apply_focus(self):
        """Focused joint free; others held (if hold is on) or free."""
        for m in self.motors:
            want_held = self.hold and self.focus is not None and m != self.focus
            if want_held and m not in self.held:
                self._hold_in_place(m)
            elif not want_held:
                self._release([m])

    def _require_free(self, joint):
        if joint in self.held:
            raise ApiError(f"'{joint}' est bloquée. Sélectionne-la d'abord.")

    # ---------- API ----------
    def ports(self, _):
        return [{"device": p.device, "description": p.description} for p in list_ports.comports()]

    def connect(self, body):
        if self.device is not None:
            self.disconnect({})
        arm, port, id_ = body.get("arm"), body.get("port"), (body.get("id") or "").strip()
        if arm not in ("follower", "leader") or not port or not id_:
            raise ApiError("Choisis le bras, le port et un identifiant.")

        if arm == "follower":
            device = SO101Follower(SO101FollowerConfig(port=port, id=id_))
        else:
            device = SO101Leader(SO101LeaderConfig(port=port, id=id_))
        try:
            device.bus.connect()  # handshake: checks the 6 motors answer
        except Exception as e:
            try:  # a failed handshake leaves the port open: close it, or every later attempt fails too
                device.bus.port_handler.closePort()
            except Exception:
                pass
            raise ApiError(f"Connexion impossible sur {port} : {e}") from e

        self.device, self.arm = device, arm
        self.focus, self.held, self.captures = None, set(), {m: {} for m in device.bus.motors}
        self.driven, self.drive_ready = {}, False
        bus = device.bus
        for m in bus.motors:
            self.max_torque[m] = bus.read("Max_Torque_Limit", m, normalize=False, num_retry=3)
        bus.disable_torque(num_retry=3)
        for m in bus.motors:
            bus.write("Operating_Mode", m, 0, num_retry=3)  # position mode
        self._load_flips()
        restored = self._restore_captures()
        return self.state({}) | {"existing_file": device.calibration_fpath.is_file(), "restored": restored}

    def disconnect(self, _):
        if self.device is not None:
            try:
                self._release(self.motors)
            finally:
                self.device.bus.port_handler.closePort()
                self.device = None
        return {"connected": False}

    def _read_positions(self):
        """Read all positions; if the group read fails, read motor by motor so one silent motor is named, not fatal."""
        try:
            return self.bus.sync_read("Present_Position", normalize=False, num_retry=2), []
        except ConnectionError:
            pos, missing = {}, []
            for m in self.motors:
                try:
                    pos[m] = self.bus.read("Present_Position", m, normalize=False, num_retry=2)
                except ConnectionError:
                    pos[m] = None
                    missing.append(m)
            return pos, missing

    def _save_captures(self):
        data = {"arm": self.arm, "id": self.device.id, "captures": self.captures}
        CAPTURES_FILE.write_text(json.dumps(data, indent=1))

    def _restore_captures(self):
        """Reload the captures of an interrupted session (same arm and id). Home offsets are read back from the
        motors, which already hold them since the Home capture."""
        if not CAPTURES_FILE.is_file():
            return []
        data = json.loads(CAPTURES_FILE.read_text())
        if data.get("arm") != self.arm or data.get("id") != self.device.id:
            return []
        restored = []
        for m, c in data.get("captures", {}).items():
            if m not in self.captures or "home" not in c:
                continue
            offset = self.bus.read("Homing_Offset", m, normalize=False, num_retry=3)
            self.captures[m] = {"home": offset} | {k: c[k] for k in ("a", "b") if c.get(k) is not None}
            restored.append(m)
        return restored

    # ---------- Pilotage (moves in degrees, inside the saved calibration) ----------
    def _cal(self, m):
        return (self.device.calibration or {}).get(m)

    def _sign(self, m):
        return -1 if m in self.flipped else 1

    def _to_deg(self, m, raw):
        cal = self._cal(m)
        return self._sign(m) * (raw - (cal.range_min + cal.range_max) / 2) * DEG_PER_TICK

    def _load_flips(self):
        data = json.loads(FLIP_FILE.read_text()) if FLIP_FILE.is_file() else {}
        key = f"{self.arm}/{self.device.id}"
        default = DEFAULT_FLIPS if self.arm == "follower" else []
        self.flipped = set(data.get(key, default)) & set(self.motors)

    def drive_flip(self, body):
        joint = body.get("joint")
        self._check_joint(joint)
        self.flipped ^= {joint}
        data = json.loads(FLIP_FILE.read_text()) if FLIP_FILE.is_file() else {}
        data[f"{self.arm}/{self.device.id}"] = sorted(self.flipped)
        FLIP_FILE.write_text(json.dumps(data, indent=1))
        return self.state({})

    def _drive_info(self, m, raw):
        cal = self._cal(m)
        if cal is None:
            return {}
        ends = sorted([self._to_deg(m, cal.range_min), self._to_deg(m, cal.range_max)])
        info = {"min_deg": round(ends[0], 1), "max_deg": round(ends[1], 1), "flipped": m in self.flipped}
        if raw is not None:
            info["deg"] = round(self._to_deg(m, raw), 1)
        if m in self.driven:
            info["goal_deg"] = round(self._to_deg(m, self.driven[m]), 1)
            load, error = self._raw_read(m, 60, 2)  # Present_Load, 0.1 % of max torque, bit 10 = direction
            if load is not None:
                info["load"] = round((load & 0x3FF) / 10)
                if error:
                    self.alarms[m] = ", ".join(n for b, n in RX_ERRORS.items() if error & (1 << b)) or "erreur"
                else:
                    self.alarms.pop(m, None)
        if m in self.alarms:
            info["alarm"] = self.alarms[m]
        return info

    def _drive_prepare(self):
        cal = self.device.calibration or {}
        if set(cal) != set(self.motors):
            raise ApiError("Pas de calibration enregistrée pour ce bras : termine l'onglet Calibration et clique Enregistrer.")
        if self.drive_ready:
            return
        if not self.bus.is_calibrated:
            raise ApiError(
                "Les moteurs ne correspondent plus au fichier de calibration (un Home a été capturé sans enregistrer ?). "
                "Termine la calibration et enregistre-la avant de piloter."
            )
        self.focus = None
        self._release(self.motors)  # drop the Calibration-tab holds before changing the motor settings
        # Same settings as SO101Follower.configure() (PID, gripper protections), but WITHOUT its final torque
        # re-enable: that would make every joint jump to whatever old goal it still holds.
        self.bus.disable_torque(num_retry=3)
        self.bus.configure_motors()
        for m in self.motors:
            self.bus.write("Operating_Mode", m, 0, num_retry=3)
            self.bus.write("P_Coefficient", m, 16 if m == "gripper" else DRIVE_P, num_retry=3)
            self.bus.write("I_Coefficient", m, 0, num_retry=3)
            self.bus.write("D_Coefficient", m, 32, num_retry=3)
            if m == "gripper":
                self.bus.write("Max_Torque_Limit", m, 500, num_retry=3)
                self.bus.write("Protection_Current", m, 250, num_retry=3)
                self.bus.write("Overload_Torque", m, 25, num_retry=3)
            self.bus.write("Acceleration", m, DRIVE_ACCEL, num_retry=3)
            self.max_torque[m] = self.bus.read("Max_Torque_Limit", m, normalize=False, num_retry=3)
        self.drive_ready = True

    def _present(self, m):
        present, _ = self._raw_read(m, 56, 2)  # Present_Position, sign-magnitude on bit 15
        if present is None:
            raise ApiError(f"{m} ne répond pas.")
        return -(present & 0x7FFF) if present & 0x8000 else present

    def _check_inside(self, m, present):
        """The motors clamp every goal to the calibrated limits (Min/Max_Position_Limit). Holding a joint that sits
        outside them would make it jump to the nearest limit instead of staying where it is."""
        cal = self._cal(m)
        tolerance = 30  # ticks (~2.6 deg): a joint resting on its stop can read slightly past it
        if cal.range_min - tolerance <= present <= cal.range_max + tolerance:
            return None
        return (
            f"{m} est hors de sa plage calibrée (position {present}, plage {cal.range_min}…{cal.range_max}) : "
            "le moteur sauterait jusqu'à la butée. La calibration ne couvre pas cette pose : refais Home + butées."
        )

    def _drive_enable(self, m):
        """Torque on without any jump: the goal is set to where the joint already is."""
        present = self._present(m)
        problem = self._check_inside(m, present)
        if problem:
            raise ApiError(problem)
        self._write("Goal_Position", m, present)
        self._write("Torque_Limit", m, self.max_torque[m])
        self._write("Torque_Enable", m, 1)
        self.held.discard(m)
        self.driven[m] = present

    def drive_move(self, body):
        joint = body.get("joint")
        self._check_joint(joint)
        self._drive_prepare()
        if joint not in self.driven:
            self._drive_enable(joint)
        cal = self._cal(joint)
        mid = (cal.range_min + cal.range_max) / 2
        if body.get("target") is not None:
            target_deg = float(body["target"])
        else:  # relative move, from the last goal so quick repeated clicks add up exactly
            target_deg = self._to_deg(joint, self.driven[joint]) + float(body.get("delta", 0))
        raw = round(mid + self._sign(joint) * target_deg / DEG_PER_TICK)
        # The calibrated ends are usually the mechanical stops: pushing on them stalls the motor into overload.
        margin = round(DRIVE_END_MARGIN_DEG / DEG_PER_TICK)
        goal = min(max(raw, cal.range_min + margin), cal.range_max - margin)
        speed = DRIVE_SPEEDS.get(body.get("speed"), DRIVE_SPEEDS["normale"])
        self._write("Goal_Velocity", joint, speed)
        self._write("Goal_Position", joint, goal)
        self.driven[joint] = goal
        return self.state({}) | {"clamped": goal != raw, "joint": joint, "goal_deg": round(self._to_deg(joint, goal), 1)}

    def drive_hold(self, _):
        self._drive_prepare()
        todo = [m for m in self.motors if m not in self.driven]
        problems = [p for m in todo if (p := self._check_inside(m, self._present(m)))]
        if problems:  # check every joint first: no half-held arm
            raise ApiError(" ".join(problems))
        for m in todo:
            self._drive_enable(m)
        return self.state({})

    def drive_release(self, body):
        joint = body.get("joint")
        if joint is not None:
            self._check_joint(joint)
        self._release([joint] if joint else self.motors)
        return self.state({})

    def state(self, _):
        if self.device is None:
            return {"connected": False}
        pos, missing = self._read_positions()
        joints = []
        for m in self.motors:
            c = self.captures[m]
            lo_hi = sorted([c["a"], c["b"]]) if "a" in c and "b" in c else None
            joints.append(
                {
                    "name": m,
                    "id": self.bus.motors[m].id,
                    "pos": pos[m],
                    "held": m in self.held,
                    "home": c.get("home"),
                    "a": c.get("a"),
                    "b": c.get("b"),
                    "span": (lo_hi[1] - lo_hi[0]) if lo_hi else None,
                    "driven": m in self.driven,
                }
                | self._drive_info(m, pos[m])
            )
        return {
            "connected": True,
            "arm": self.arm,
            "id": self.device.id,
            "port": self.device.bus.port,
            "hold": self.hold,
            "focus": self.focus,
            "file": str(self.device.calibration_fpath),
            "joints": joints,
            "missing": missing,
            "calibrated": set(self.device.calibration or {}) == set(self.motors),
        }

    def select(self, body):
        joint = body.get("joint")
        if joint is not None:
            self._check_joint(joint)
        self.focus = joint
        self._apply_focus()
        return self.state({})

    def set_hold(self, body):
        self.hold = bool(body.get("hold"))
        self._apply_focus()
        return self.state({})

    def release_all(self, _):
        self.focus = None
        self._release(self.motors)
        return self.state({})

    def capture(self, body):
        joint, kind = body.get("joint"), body.get("kind")
        self._check_joint(joint)
        if kind not in ("home", "a", "b"):
            raise ApiError("Type de capture inconnu.")
        self._require_free(joint)

        if kind == "home":
            # Same as lerobot-calibrate: reset this motor, then offset so the current pose reads half a turn.
            self.drive_ready = False  # the motors no longer match the saved file until the next save
            offset = self.bus.set_half_turn_homings(joint)[joint]
            self.captures[joint] = {"home": offset}  # endpoints were in the old frame: invalidate them
        else:
            if "home" not in self.captures[joint]:
                raise ApiError("Capture d'abord la position Home de cette articulation.")
            self.captures[joint][kind] = self.bus.read("Present_Position", joint, normalize=False, num_retry=3)
        self._save_captures()
        return self.state({})

    def home_all(self, _):
        self.focus = None
        self._release(self.motors)
        self.drive_ready = False
        offsets = self.bus.set_half_turn_homings()
        self.captures = {m: {"home": offsets[m]} for m in self.motors}
        self._save_captures()
        return self.state({})

    def save(self, _):
        problems, calibration = [], {}
        for m in self.motors:
            c = self.captures[m]
            if not {"home", "a", "b"} <= c.keys():
                problems.append(f"{m} : capture incomplète")
                continue
            lo, hi = sorted([c["a"], c["b"]])
            if hi - lo < MIN_SPAN:
                problems.append(f"{m} : amplitude de {hi - lo} pas, beaucoup trop faible")
            if lo < 0 or hi > RESOLUTION - 1:
                problems.append(f"{m} : butée hors plage ({lo}..{hi}), refais Home plus au milieu")
            calibration[m] = MotorCalibration(
                id=self.bus.motors[m].id, drive_mode=0, homing_offset=c["home"], range_min=lo, range_max=hi
            )
        if problems:
            raise ApiError("Impossible d'enregistrer :\n- " + "\n- ".join(problems))

        self.focus = None
        self._release(self.motors)
        fpath = self.device.calibration_fpath
        backup = None
        if fpath.is_file():
            backup = fpath.with_suffix(".json.bak")
            shutil.copy2(fpath, backup)
        for m, c in calibration.items():  # = bus.write_calibration, with retries: an EEPROM reply is sometimes lost
            self.bus.write("Homing_Offset", m, c.homing_offset, num_retry=3)
            self.bus.write("Min_Position_Limit", m, c.range_min, num_retry=3)
            self.bus.write("Max_Position_Limit", m, c.range_max, num_retry=3)
        self.bus.calibration = calibration
        self.device.calibration = calibration
        self.device._save_calibration()
        CAPTURES_FILE.unlink(missing_ok=True)  # session finished: nothing left to resume
        self.drive_ready = False  # re-check against the new file before the next move
        if not self.bus.is_calibrated:
            raise ApiError("Fichier enregistré, mais les moteurs ne renvoient pas les mêmes valeurs. Réessaie.")
        return self.state({}) | {"saved": str(fpath), "backup": str(backup) if backup else None}


STUDIO = Studio()
ROUTES = {
    ("GET", "/api/ports"): STUDIO.ports,
    ("GET", "/api/state"): STUDIO.state,
    ("POST", "/api/connect"): STUDIO.connect,
    ("POST", "/api/disconnect"): STUDIO.disconnect,
    ("POST", "/api/select"): STUDIO.select,
    ("POST", "/api/hold"): STUDIO.set_hold,
    ("POST", "/api/release_all"): STUDIO.release_all,
    ("POST", "/api/capture"): STUDIO.capture,
    ("POST", "/api/home_all"): STUDIO.home_all,
    ("POST", "/api/save"): STUDIO.save,
    ("POST", "/api/drive_move"): STUDIO.drive_move,
    ("POST", "/api/drive_hold"): STUDIO.drive_hold,
    ("POST", "/api/drive_release"): STUDIO.drive_release,
    ("POST", "/api/drive_flip"): STUDIO.drive_flip,
}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, payload, content_type="application/json"):
        if isinstance(payload, bytes):
            data = payload
        else:
            data = payload.encode() if isinstance(payload, str) else json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", content_type if isinstance(payload, bytes) else f"{content_type}; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def _dispatch(self, method):
        if method == "GET" and self.path in ("/", "/index.html"):
            return self._send(200, PAGE, "text/html")
        if method == "GET" and self.path == "/equerre.png" and SQUARE_POSE_IMAGE.is_file():
            return self._send(200, SQUARE_POSE_IMAGE.read_bytes(), "image/png")
        route = ROUTES.get((method, self.path.split("?")[0]))
        if route is None:
            return self._send(404, {"error": "not found"})
        body = {}
        if method == "POST":
            length = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(length) or b"{}")
        try:
            self._send(200, route(body))
        except ApiError as e:
            self._send(400, {"error": str(e)})
        except Exception as e:
            traceback.print_exc()
            self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def do_GET(self):
        self._dispatch("GET")

    def do_POST(self):
        self._dispatch("POST")


PAGE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Calibration Studio</title>
<style>
  :root {
    --bg: #f6f7f9; --panel: #ffffff; --text: #1d2330; --muted: #677084; --line: #dde1e8;
    --accent: #2f6fde; --accent-soft: #e7effc; --ok: #1f8a4c; --ok-soft: #e4f4ea;
    --warn: #b26b00; --warn-soft: #fbf0dc; --bad: #c23b3b; --bad-soft: #fbe6e6;
    --held: #8a94a6; --track: #e9ecf1;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #12151b; --panel: #1b1f27; --text: #e6e9ef; --muted: #98a1b3; --line: #2c323d;
      --accent: #6b9cff; --accent-soft: #1f2b44; --ok: #4cc27f; --ok-soft: #173325;
      --warn: #e2a33c; --warn-soft: #3a2d15; --bad: #ff7b7b; --bad-soft: #3d1c1c;
      --held: #6c7487; --track: #262b35;
    }
  }
  * { box-sizing: border-box; }
  body { margin: 0; background: var(--bg); color: var(--text);
         font: 15px/1.45 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif; }
  main { max-width: 1080px; margin: 0 auto; padding: 24px 16px 64px; }
  h1 { font-size: 22px; margin: 0 0 4px; }
  .sub { color: var(--muted); margin: 0 0 20px; }
  .panel { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 16px; margin-bottom: 16px; }
  .row { display: flex; flex-wrap: wrap; gap: 12px; align-items: end; }
  label { display: flex; flex-direction: column; gap: 4px; font-size: 13px; color: var(--muted); }
  select, input[type=text] { font: inherit; color: var(--text); background: var(--bg); border: 1px solid var(--line);
         border-radius: 6px; padding: 7px 9px; min-width: 150px; }
  button { font: inherit; font-weight: 600; border: 1px solid var(--line); background: var(--panel); color: var(--text);
           border-radius: 6px; padding: 7px 12px; cursor: pointer; }
  button:hover:not(:disabled) { border-color: var(--accent); }
  button:disabled { opacity: .45; cursor: not-allowed; }
  button.primary { background: var(--accent); border-color: var(--accent); color: #fff; }
  button.save { background: var(--ok); border-color: var(--ok); color: #fff; }
  .toolbar { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .toolbar .spacer { flex: 1; }
  .switch { display: inline-flex; align-items: center; gap: 6px; font-size: 14px; color: var(--text); flex-direction: row; }
  .steps { margin: 0; padding-left: 20px; color: var(--muted); font-size: 14px; }
  .steps b { color: var(--text); }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 12px; }
  .joint { background: var(--panel); border: 1px solid var(--line); border-radius: 10px; padding: 14px; cursor: pointer; }
  .joint.focus { border-color: var(--accent); box-shadow: 0 0 0 2px var(--accent-soft); }
  .joint.held { opacity: .72; }
  .jhead { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
  .jname { font-weight: 700; }
  .jid { color: var(--muted); font-size: 13px; }
  .badge { font-size: 12px; font-weight: 600; padding: 2px 8px; border-radius: 999px; white-space: nowrap; }
  .b-free { background: var(--accent-soft); color: var(--accent); }
  .b-held { background: var(--track); color: var(--held); }
  .pos { font-variant-numeric: tabular-nums; font-size: 28px; font-weight: 700; margin: 6px 0 2px; }
  .track { position: relative; height: 22px; background: var(--track); border-radius: 6px; margin: 8px 0 10px; overflow: hidden; }
  .range { position: absolute; top: 0; bottom: 0; background: var(--ok-soft); border-left: 2px solid var(--ok); border-right: 2px solid var(--ok); }
  .mark { position: absolute; top: 0; bottom: 0; width: 2px; }
  .mark.home { background: var(--warn); }
  .mark.cur { background: var(--accent); width: 3px; }
  .vals { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; font-size: 13px; color: var(--muted); margin-bottom: 10px; }
  .vals b { display: block; color: var(--text); font-variant-numeric: tabular-nums; font-size: 15px; }
  .btns { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
  .btns button { padding: 7px 4px; font-size: 13px; }
  .note { font-size: 13px; margin-top: 8px; padding: 6px 8px; border-radius: 6px; }
  .note.warn { background: var(--warn-soft); color: var(--warn); }
  .note.ok { background: var(--ok-soft); color: var(--ok); }
  #msg { white-space: pre-line; display: none; }
  #msg.show { display: block; }
  #msg.err { background: var(--bad-soft); color: var(--bad); border-color: transparent; }
  #msg.okk { background: var(--ok-soft); color: var(--ok); border-color: transparent; }
  .hidden { display: none !important; }
  .warnbox { background: var(--warn-soft); color: var(--warn); border-radius: 8px; padding: 10px 12px; font-size: 14px; margin-top: 12px; }
  .tabs { display: flex; gap: 6px; margin-bottom: 16px; }
  .tab.active { background: var(--accent); border-color: var(--accent); color: #fff; }
  input[type=number] { font: inherit; color: var(--text); background: var(--bg); border: 1px solid var(--line);
         border-radius: 6px; padding: 7px 9px; width: 90px; }
  .inline { flex-direction: row; align-items: center; gap: 6px; font-size: 14px; color: var(--text); }
  .b-drive { background: var(--ok-soft); color: var(--ok); }
  .mark.goal { background: var(--ok); width: 3px; }
  .djoint { cursor: default; }
  .dbtns { display: grid; grid-template-columns: 1fr 1fr 1fr; gap: 6px; }
  .goto { display: flex; gap: 6px; margin-top: 6px; }
  .goto input { flex: 1; width: auto; }
</style>
</head>
<body>
<main>
  <h1>Calibration Studio</h1>
  <p class="sub">Calibration articulation par articulation des bras SO-101 (leader et follower), compatible LeRobot.</p>

  <section class="panel" id="connectPanel">
    <div class="row">
      <label>Bras
        <select id="arm">
          <option value="follower">Follower (bras motorisé)</option>
          <option value="leader">Leader (bras manipulé)</option>
        </select>
      </label>
      <label>Port <select id="port"></select></label>
      <label>Identifiant <input type="text" id="devid" value="follower"></label>
      <button id="refresh" title="Rafraîchir la liste des ports">↻</button>
      <button class="primary" id="connectBtn">Connecter</button>
      <button id="disconnectBtn" class="hidden">Déconnecter</button>
    </div>
    <div class="warnbox" id="followerWarn">Follower : quand une articulation est libérée, elle tombe sous son propre poids. Garde une main sous le bras.</div>
  </section>

  <section class="panel" id="msg"></section>

  <section id="work" class="hidden">
    <div class="tabs">
      <button class="tab active" data-tab="tabCalib">Calibration</button>
      <button class="tab" data-tab="tabDrive">Pilotage</button>
    </div>
    <div id="tabDrive" class="hidden">
      <div class="panel toolbar">
        <label class="inline">Pas <input type="number" id="step" value="10" min="0.5" max="180" step="0.5"> °</label>
        <label class="inline">Vitesse
          <select id="speed"><option value="lente">Lente</option><option value="normale" selected>Normale</option><option value="rapide">Rapide</option></select>
        </label>
        <span class="spacer"></span>
        <button id="driveHold">Tenir tout le bras</button>
        <button id="driveRelease">Tout relâcher</button>
      </div>
      <div class="warnbox" id="driveInfo">Les angles suivent la calibration enregistrée : 0° = milieu de la plage calibrée, et chaque mouvement
        est limité aux deux butées. Une articulation prend son couple au premier mouvement, sans à-coup. « Relâcher » la rend libre :
        garde une main sous le bras.</div>
      <div class="warnbox hidden" id="driveNoCal">Pas encore de calibration enregistrée pour ce bras : termine l'onglet Calibration puis clique Enregistrer.</div>
      <p></p>
      <div class="grid" id="dgrid"></div>
    </div>
    <div id="tabCalib">
    <div class="panel">
      <ol class="steps">
        <li><b>Clique sur une articulation</b> : elle devient libre, les autres sont tenues à 30 % du couple.</li>
        <li>Mets-la dans sa position de la <b>pose en équerre</b> (image ci-dessous, c'est le milieu de sa course), puis <b>Home</b>.</li>
        <li>Amène-la à <b>une butée</b>, puis <b>Butée A</b> ; à <b>l'autre butée</b>, puis <b>Butée B</b>.</li>
        <li>Quand les 6 sont vertes, <b>Enregistrer</b>. Le fichier enregistré est celui qu'utilise la téléopération
          (<code>so101_bridge.py</code>, même identifiant) : relance ensuite <code>so101_bridge.py --align</code>.</li>
      </ol>
      <details><summary>Pose en équerre</summary>
        <p>Premier segment <b>vertical</b>, avant-bras <b>horizontal</b> vers l'avant, pince <b>dans l'axe</b>, à plat
          (mâchoire mobile en haut) et à moitié ouverte, le tout pointant droit devant la base.</p>
        <img src="/equerre.png" alt="Pose en équerre" style="max-width:100%;border-radius:8px">
      </details>
    </div>
    <div class="panel toolbar">
      <label class="switch"><input type="checkbox" id="hold" checked> Tenir les autres articulations</label>
      <button id="homeAll" title="Le bras entier en équerre : premier segment vertical, avant-bras horizontal vers l'avant, pince dans l'axe et à plat, à moitié ouverte">Home pour tout (bras en équerre)</button>
      <button id="releaseAll">Tout libérer</button>
      <span class="spacer"></span>
      <span id="progress" class="jid"></span>
      <button class="save" id="saveBtn">Enregistrer la calibration</button>
    </div>
    <div class="grid" id="grid"></div>
    </div>
    <p class="jid" id="fileInfo"></p>
  </section>
</main>

<script>
const $ = (id) => document.getElementById(id);
const RES = 4096, WARN_SPAN = __WARN_SPAN__;
let state = { connected: false }, polling = null, busy = false, lastMissing = "";

async function api(path, body) {
  const opts = body === undefined ? {} : { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) };
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
function say(text, kind) {
  const m = $("msg");
  m.textContent = text; m.className = "panel show " + (kind === "ok" ? "okk" : kind === "err" ? "err" : "");
  if (!text) m.className = "panel";
}
async function act(fn) {
  if (busy) return;
  busy = true;
  try { const s = await fn(); if (s && s.joints) render(s); return s; }
  catch (e) { say(e.message, "err"); }
  finally { busy = false; }
}

async function loadPorts() {
  const ports = await api("/api/ports");
  const sel = $("port"), prev = sel.value;
  sel.innerHTML = ports.length ? "" : "<option value=''>aucun port détecté</option>";
  for (const p of ports) sel.add(new Option(`${p.device}  ·  ${p.description}`, p.device));
  if (ports.some(p => p.device === prev)) sel.value = prev;
}
$("refresh").onclick = loadPorts;
$("arm").onchange = () => {
  $("devid").value = $("arm").value;
  $("followerWarn").classList.toggle("hidden", $("arm").value !== "follower");
};

$("connectBtn").onclick = () => act(async () => {
  say("Connexion…");
  const s = await api("/api/connect", { arm: $("arm").value, port: $("port").value, id: $("devid").value });
  say((s.existing_file ? "Connecté. Une calibration existe déjà pour cet identifiant : elle sera sauvegardée en .bak avant d'être remplacée." : "Connecté.")
      + (s.restored && s.restored.length ? `\nReprise de la session interrompue : ${s.restored.join(", ")}.` : ""), "ok");
  startPolling(); return s;
});
$("disconnectBtn").onclick = () => act(async () => { stopPolling(); const s = await api("/api/disconnect", {}); render(s); say("Déconnecté, couple coupé partout."); return s; });
$("hold").onchange = () => act(() => api("/api/hold", { hold: $("hold").checked }));
$("releaseAll").onclick = () => act(() => api("/api/release_all", {}));
$("homeAll").onclick = () => {
  if (!confirm("Toutes les articulations sont au milieu de leur course ?\n(Les butées déjà capturées seront effacées.)")) return;
  act(() => api("/api/home_all", {}));
};
$("saveBtn").onclick = () => act(async () => {
  const s = await api("/api/save", {});
  say(`Calibration enregistrée et écrite dans les moteurs :\n${s.saved}` + (s.backup ? `\nAncienne version : ${s.backup}` : "")
      + "\nC'est ce fichier qu'utilise la téléopération : relance  so101_bridge.py --align  (déconnecte d'abord le bras ici).", "ok");
  return s;
});

// ---------- Pilotage tab ----------
for (const t of document.querySelectorAll(".tab")) {
  t.onclick = () => {
    for (const o of document.querySelectorAll(".tab")) {
      o.classList.toggle("active", o === t);
      $(o.dataset.tab).classList.toggle("hidden", o !== t);
    }
  };
}
$("driveHold").onclick = () => act(() => api("/api/drive_hold", {}));
$("driveRelease").onclick = () => act(() => api("/api/drive_release", {}));
function driveMove(joint, body) {
  return act(async () => {
    const s = await api("/api/drive_move", { joint, speed: $("speed").value, ...body });
    if (s.clamped) say(`${joint} : limité à la butée calibrée (${s.goal_deg}°).`);
    else say("");
    return s;
  });
}
const LOAD_WARN = __LOAD_WARN__;
function fmtDeg(v) { return v == null ? "–" : (v > 0 ? "+" : "") + v.toFixed(1) + "°"; }
function dskeleton(j) {
  return `
  <div class="joint djoint" data-joint="${j.name}">
    <div class="jhead">
      <span><span class="jname">${j.name}</span> <span class="jid">ID ${j.id}</span></span>
      <span class="badge" data-f="badge"></span>
    </div>
    <div class="pos" data-f="deg"></div>
    <div class="jid" data-f="range"></div>
    <div class="jid" data-f="load"></div>
    <div class="track">
      <div class="mark goal" data-f="goal"></div>
      <div class="mark cur" data-f="cur"></div>
    </div>
    <div class="dbtns">
      <button data-act="minus"></button>
      <button data-act="plus"></button>
      <button data-act="release">Relâcher</button>
    </div>
    <div class="goto">
      <label class="switch"><input type="checkbox" data-act="flip"> Inverser le sens</label>
    </div>
    <div class="goto">
      <input type="number" step="0.5" data-f="target" placeholder="angle cible (°)">
      <button data-act="go">Aller</button>
    </div>
  </div>`;
}
function dupdate(el, j) {
  const f = (name) => el.querySelector(`[data-f="${name}"]`);
  const span = (j.max_deg ?? 0) - (j.min_deg ?? 0) || 1;
  const p = (v) => Math.max(0, Math.min(100, ((v - j.min_deg) / span) * 100));
  f("badge").className = "badge " + (j.driven ? "b-drive" : "b-free");
  f("badge").textContent = j.driven ? "pilotée" : "libre";
  f("deg").textContent = j.pos == null ? "ne répond pas" : fmtDeg(j.deg);
  f("range").textContent = j.min_deg == null ? "pas de calibration" : `plage ${fmtDeg(j.min_deg)} … ${fmtDeg(j.max_deg)}`;
  el.querySelector('[data-act="flip"]').checked = !!j.flipped;
  f("cur").style.display = j.deg == null ? "none" : "";
  if (j.deg != null) f("cur").style.left = p(j.deg) + "%";
  f("goal").style.display = j.goal_deg == null ? "none" : "";
  if (j.goal_deg != null) f("goal").style.left = p(j.goal_deg) + "%";
  const step = parseFloat($("step").value) || 0;
  el.querySelector('[data-act="minus"]').textContent = `−${step}°`;
  el.querySelector('[data-act="plus"]').textContent = `+${step}°`;
  el.querySelector('[data-act="release"]').disabled = !j.driven;
  const load = f("load");
  load.textContent = j.alarm ? `⚠ ${j.alarm} : le moteur limite son couple` : j.load == null ? "" : `effort ${j.load} %`;
  load.style.color = j.alarm || (j.load ?? 0) >= LOAD_WARN ? "var(--bad)" : "";
  load.style.fontWeight = j.alarm ? "600" : "";
}
$("dgrid").addEventListener("click", (ev) => {
  const btn = ev.target.closest("button[data-act]");
  if (!btn) return;
  const el = ev.target.closest(".joint"), joint = el.dataset.joint;
  const step = parseFloat($("step").value);
  if ((btn.dataset.act === "minus" || btn.dataset.act === "plus") && !(step > 0)) return say("Choisis un pas en degrés supérieur à 0.", "err");
  if (btn.dataset.act === "minus") driveMove(joint, { delta: -step });
  else if (btn.dataset.act === "plus") driveMove(joint, { delta: step });
  else if (btn.dataset.act === "release") act(() => api("/api/drive_release", { joint }));
  else if (btn.dataset.act === "go") {
    const v = parseFloat(el.querySelector('[data-f="target"]').value);
    if (Number.isNaN(v)) return say("Entre un angle cible en degrés.", "err");
    driveMove(joint, { target: v });
  }
});
$("dgrid").addEventListener("change", (ev) => {
  const box = ev.target.closest('input[data-act="flip"]');
  if (!box) return;
  act(() => api("/api/drive_flip", { joint: box.closest(".joint").dataset.joint }));
});
function renderDrive(s) {
  $("driveNoCal").classList.toggle("hidden", !!s.calibrated);
  $("driveInfo").classList.toggle("hidden", !s.calibrated);
  const grid = $("dgrid");
  if (grid.dataset.key !== s.arm + s.port + s.id) {
    grid.innerHTML = s.joints.map(dskeleton).join("");
    grid.dataset.key = s.arm + s.port + s.id;
  }
  for (const j of s.joints) dupdate(grid.querySelector(`[data-joint="${j.name}"]`), j);
}

function startPolling() {
  stopPolling();
  const tick = async () => {
    if (!busy) { try { render(await api("/api/state")); } catch (e) {} }
    polling = setTimeout(tick, 150);
  };
  polling = setTimeout(tick, 0);
}
function stopPolling() { if (polling) clearTimeout(polling); polling = null; }

function pct(v) { return Math.max(0, Math.min(100, (v / (RES - 1)) * 100)); }

// Cards are built once and then updated in place, so clicks are never lost to a re-render.
function skeleton(j) {
  return `
  <div class="joint" data-joint="${j.name}">
    <div class="jhead">
      <span><span class="jname">${j.name}</span> <span class="jid">ID ${j.id}</span></span>
      <span class="badge" data-f="badge"></span>
    </div>
    <div class="pos" data-f="pos"></div>
    <div class="track">
      <div class="range" data-f="range"></div>
      <div class="mark home" data-f="home" style="left:${pct(2047)}%"></div>
      <div class="mark cur" data-f="cur"></div>
    </div>
    <div class="vals">
      <span>Home<b data-f="vhome"></b></span>
      <span>Butée A<b data-f="va"></b></span>
      <span>Butée B<b data-f="vb"></b></span>
    </div>
    <div class="btns">
      <button data-cap="home">Home</button>
      <button data-cap="a">Butée A</button>
      <button data-cap="b">Butée B</button>
    </div>
    <div class="note" data-f="note"></div>
  </div>`;
}

function update(el, j) {
  const f = (name) => el.querySelector(`[data-f="${name}"]`);
  const free = !j.held, homeSet = j.home != null, done = homeSet && j.span != null;
  el.classList.toggle("focus", state.focus === j.name);
  el.classList.toggle("held", j.held);
  f("badge").className = "badge " + (free ? "b-free" : "b-held");
  f("badge").textContent = free ? "libre" : "tenue";
  f("pos").textContent = j.pos ?? "ne répond pas";
  f("cur").style.display = j.pos == null ? "none" : "";
  if (j.pos != null) f("cur").style.left = pct(j.pos) + "%";
  f("home").style.display = homeSet ? "" : "none";
  const r = f("range");
  if (j.a != null && j.b != null) {
    const lo = Math.min(j.a, j.b), hi = Math.max(j.a, j.b);
    r.style.display = ""; r.style.left = pct(lo) + "%"; r.style.width = (pct(hi) - pct(lo)) + "%";
  } else r.style.display = "none";
  f("vhome").textContent = homeSet ? "✓" : "–";
  f("va").textContent = j.a ?? "–";
  f("vb").textContent = j.b ?? "–";
  el.querySelector('[data-cap="home"]').disabled = !free;
  el.querySelector('[data-cap="a"]').disabled = !(free && homeSet);
  el.querySelector('[data-cap="b"]').disabled = !(free && homeSet);
  const n = f("note");
  if (done && j.span < WARN_SPAN) { n.className = "note warn"; n.textContent = `Amplitude faible (${j.span} pas). As-tu bien atteint les deux butées ?`; }
  else if (done) { n.className = "note ok"; n.textContent = `OK · amplitude ${j.span} pas`; }
  else { n.className = "note hidden"; }
}

function render(s) {
  state = s;
  const on = !!s.connected;
  $("work").classList.toggle("hidden", !on);
  $("connectBtn").classList.toggle("hidden", on);
  $("disconnectBtn").classList.toggle("hidden", !on);
  for (const id of ["arm", "port", "devid", "refresh"]) $(id).disabled = on;
  if (!on) return;
  $("hold").checked = s.hold;
  const grid = $("grid");
  if (grid.dataset.key !== s.arm + s.port + s.id) {
    grid.innerHTML = s.joints.map(skeleton).join("");
    grid.dataset.key = s.arm + s.port + s.id;
  }
  for (const j of s.joints) update(grid.querySelector(`[data-joint="${j.name}"]`), j);
  renderDrive(s);
  const miss = (s.missing || []).join(", ");
  if (miss !== lastMissing) {
    if (miss) say(`Ne répond plus : ${miss}. Vérifie son câble (il bouge peut-être avec l'articulation). Tes captures sont gardées.`, "err");
    else if (lastMissing) say("Tous les moteurs répondent de nouveau.", "ok");
    lastMissing = miss;
  }
  const n = s.joints.filter(j => j.home != null && j.span != null && j.span >= __MIN_SPAN__).length;
  $("progress").textContent = `${n} / ${s.joints.length} articulations prêtes`;
  $("saveBtn").disabled = n !== s.joints.length;
  $("fileInfo").textContent = `${s.arm} « ${s.id} » sur ${s.port} · fichier : ${s.file}`;
}

$("grid").addEventListener("click", (ev) => {
  const cardEl = ev.target.closest(".joint");
  if (!cardEl) return;
  const joint = cardEl.dataset.joint;
  const cap = ev.target.closest("button")?.dataset.cap;
  if (cap) {
    if (cap === "home" && state.joints.find(j => j.name === joint).a != null &&
        !confirm("Refaire Home efface les butées de cette articulation. Continuer ?")) return;
    act(() => api("/api/capture", { joint, kind: cap }));
  } else if (state.focus !== joint) {
    act(() => api("/api/select", { joint }));
  }
});

loadPorts().then(() => api("/api/state")).then(s => { render(s); if (s.connected) startPolling(); });
</script>
</body>
</html>
""".replace("__LOAD_WARN__", str(LOAD_WARN)).replace("__WARN_SPAN__", str(WARN_SPAN)).replace("__MIN_SPAN__", str(MIN_SPAN))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port-web", type=int, default=8086)
    args = parser.parse_args()
    sys.stdout.reconfigure(errors="replace")

    server = HTTPServer(("127.0.0.1", args.port_web), Handler)

    def shutdown(*_):
        print("\nArrêt : couple coupé sur tous les moteurs.")
        try:
            STUDIO.disconnect({})
        finally:
            sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    print(f"Calibration Studio : ouvre http://127.0.0.1:{args.port_web}  (Ctrl+C pour arrêter)")
    server.serve_forever()


if __name__ == "__main__":
    main()
