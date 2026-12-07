#!/usr/bin/env python
"""
Stand-in for the Vision Pro app: sends the same UDP packets as Robot Lab, so the SO-101 bridge can be
tried without the headset.

    python fake_vision.py                     drive a fake right hand from the keyboard
    python fake_vision.py --pattern circle    the hand draws a slow 10 cm circle and pinches now and then
    python fake_vision.py --host 192.168.1.20 send to another PC

Keyboard (Windows, macOS, Linux): Z/S forward/back, Q/D left/right, R/F up/down, I/K tilt the wrist, J/L roll it,
space = pinch / open, H = "Départ" (start pose), C = "Recaler" (new reference), P = pause, X = quit.
"""

from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time

PROTOCOL_VERSION = 1


def quaternion(pitch: float, roll: float) -> list[float]:
    """Palm frame as (x, y, z, w): roll about x (fingers), then pitch about y (left); positive pitch = fingers down.

    (0, 0) is a handshake hand: fingers forward, index side up, which the bridge maps to the gripper at rest.
    """
    cp, sp, cr, sr = math.cos(pitch / 2), math.sin(pitch / 2), math.cos(roll / 2), math.sin(roll / 2)
    # q = q_pitch(y) * q_roll(x)
    return [cp * sr, sp * cr, -sp * sr, cp * cr]


def make_packet(seq: int, epoch: int, side: str, position, pitch: float, roll: float, grip: float,
                active: bool = True, home: bool = False, scale: float = 1.0) -> bytes:
    """Exactly the JSON written by RealRobotLink.send in VisionApp/RobotLabModel.swift."""
    hand = {"side": side, "active": active}
    if active:
        hand.update({"p": [round(v, 5) for v in position], "q": [round(v, 6) for v in quaternion(pitch, roll)],
                     "grip": round(grip, 3), "closed": grip < 0.1})
    other = {"side": "left" if side == "right" else "right", "active": False}
    msg = {"v": PROTOCOL_VERSION, "seq": seq, "t": round(time.time(), 3), "epoch": epoch, "home": home,
           "scale": scale, "hands": [other, hand] if side == "right" else [hand, other]}
    return json.dumps(msg).encode()


class PosixKeys:
    """msvcrt.kbhit / getwch for macOS and Linux: the terminal sends each key at once, without Enter."""

    def __enter__(self):
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __exit__(self, *exc):
        import termios
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)

    def kbhit(self) -> bool:
        import select
        return bool(select.select([sys.stdin], [], [], 0)[0])

    def getwch(self) -> str:
        return sys.stdin.read(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--side", choices=["right", "left"], default="right")
    parser.add_argument("--pattern", choices=["keyboard", "circle"], default="keyboard")
    parser.add_argument("--seconds", type=float, default=0, help="stop after this time (0 = never)")
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setblocking(False)
    target = (args.host, args.port)
    # A palm somewhere in front of the user, fingers forward and 45° down, thumb side up: with the bridge's
    # absolute orientation this is exactly the gripper of the start pose, so the wrist does not turn at start.
    position, pitch, roll, grip = [0.30, -0.20, 1.00], math.radians(45), 0.0, 1.0
    epoch, seq, paused, home_until = 1, 0, False, 0.0
    keyboard, posix_keys = None, None
    if args.pattern == "keyboard":
        try:
            import msvcrt as keyboard  # Windows
        except ImportError:
            if not sys.stdin.isatty():
                sys.exit("Le mode clavier a besoin d'un terminal : utilise --pattern circle.")
            keyboard = posix_keys = PosixKeys().__enter__()
        print(__doc__)
    print(f"Envoi vers {args.host}:{args.port} (main {args.side}). Ctrl+C pour arrêter.")
    start = last_print = time.time()
    reply = ""
    try:
        while True:
            now = time.time()
            t = now - start
            if args.seconds and t > args.seconds:
                break
            if keyboard:
                while keyboard.kbhit():
                    key = keyboard.getwch().lower()
                    step = 0.01
                    if key == "z": position[0] += step
                    elif key == "s": position[0] -= step
                    elif key == "q": position[1] += step
                    elif key == "d": position[1] -= step
                    elif key == "r": position[2] += step
                    elif key == "f": position[2] -= step
                    elif key == "i": pitch -= math.radians(5)
                    elif key == "k": pitch += math.radians(5)
                    elif key == "j": roll -= math.radians(5)
                    elif key == "l": roll += math.radians(5)
                    elif key == " ": grip = 0.0 if grip > 0.5 else 1.0
                    elif key == "c": epoch += 1
                    elif key == "p": paused, epoch = not paused, epoch + 1
                    elif key == "h": home_until, epoch = now + 1.0, epoch + 1
                    elif key == "x": raise KeyboardInterrupt
                sent = position
            else:
                a = 2 * math.pi * t / 8  # one turn every 8 s, radius 5 cm, in the vertical plane facing the user
                sent = [position[0], position[1] + 0.05 * math.cos(a) - 0.05, position[2] + 0.05 * math.sin(a)]
                grip = 0.0 if (t % 6) > 4.5 else 1.0
            seq += 1
            home = now < home_until
            sock.sendto(make_packet(seq, epoch, args.side, sent, pitch, roll, grip, active=not paused and not home, home=home), target)
            try:
                while True:
                    answer = json.loads(sock.recvfrom(2048)[0])
                    reply = f"{answer.get('state', '?')} {answer.get('msg', '')}"
            except (BlockingIOError, OSError, ValueError):
                pass
            if now - last_print > 1.0:
                last_print = now
                print(f"main x={sent[0]:.2f} y={sent[1]:.2f} z={sent[2]:.2f} pince {'fermée' if grip < 0.5 else 'ouverte'}"
                      f"{' · PAUSE' if paused else ''} · pont : {reply.strip() or 'pas de réponse'}", flush=True)
                reply = ""
            time.sleep(1 / 60)
    except KeyboardInterrupt:
        pass
    finally:
        if posix_keys is not None:
            posix_keys.__exit__(None, None, None)
    print("Arrêt de l'envoi.")


if __name__ == "__main__":
    main()
