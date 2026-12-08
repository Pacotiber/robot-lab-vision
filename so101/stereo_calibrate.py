#!/usr/bin/env python
"""
Calibrates the stereo camera used by stereo_hand.py, with a printed chessboard. Once per camera, and again if
the two lenses move relative to each other.

    python stereo_calibrate.py                             one stereo camera, both images side by side
    python stereo_calibrate.py --left 1 --right 2          two separate cameras
    python stereo_calibrate.py --board 9x6 --square 25     inner corners, and the side of a square in mm

Print a chessboard (9 x 6 inner corners = 10 x 7 squares), glue it flat on cardboard and measure a square
with a ruler: the scale of every distance depends on --square. Show it to the camera at different distances
(30 to 80 cm) and angles, filling the whole image; space keeps a view when both cameras see the board.
After about 20 views, press C to compute. The result goes to stereo_calib.npz next to this program.

Keys: space = keep this view, C = compute and save, Q or Esc = quit.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from stereo_hand import DEFAULT_CALIB, StereoSource


def find_corners(gray: np.ndarray, board: tuple[int, int]) -> np.ndarray | None:
    flags = cv2.CALIB_CB_ADAPTIVE_THRESH + cv2.CALIB_CB_NORMALIZE_IMAGE + cv2.CALIB_CB_FAST_CHECK
    found, corners = cv2.findChessboardCorners(gray, board, flags)
    if not found:
        return None
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-3)
    return cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)


def calibrate(object_points, left_points, right_points, size):
    """Each camera alone, then the pair with fixed intrinsics. Returns the saved dictionary and the errors."""
    rms1, k1, d1, _, _ = cv2.calibrateCamera(object_points, left_points, size, None, None)
    rms2, k2, d2, _, _ = cv2.calibrateCamera(object_points, right_points, size, None, None)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-6)
    rms, k1, d1, k2, d2, r, t, _, _ = cv2.stereoCalibrate(
        object_points, left_points, right_points, k1, d1, k2, d2, size, criteria=criteria,
        flags=cv2.CALIB_FIX_INTRINSIC)
    data = {"K1": k1, "D1": d1, "K2": k2, "D2": d2, "R": r, "T": t, "size": np.array(size), "rms": rms}
    return data, (rms1, rms2, rms)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--left", type=int, default=0)
    parser.add_argument("--right", type=int, default=None)
    parser.add_argument("--width", type=int, default=2560)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--api", choices=list(StereoSource.APIS), default="auto")
    parser.add_argument("--swap-views", action="store_true")
    parser.add_argument("--board", default="9x6", help="coins intérieurs, colonnes x lignes")
    parser.add_argument("--square", type=float, default=25.0, help="côté d'une case en mm, mesuré à la règle")
    parser.add_argument("--out", type=Path, default=DEFAULT_CALIB)
    args = parser.parse_args()

    cols, rows = (int(v) for v in args.board.lower().split("x"))
    board = (cols, rows)
    grid = np.zeros((cols * rows, 3), np.float32)
    grid[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * args.square / 1000  # metres
    source = StereoSource(args.left, args.right, args.width, args.height, args.fps, args.api, args.swap_views)
    objects, lefts, rights, size = [], [], [], None
    try:
        while True:
            pair = source.read()
            if pair is None:
                continue
            grays = [cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) for img in pair]
            size = grays[0].shape[::-1]
            corners = [find_corners(g, board) for g in grays]
            views = []
            for img, c in zip(pair, corners):
                view = img.copy()
                if c is not None:
                    cv2.drawChessboardCorners(view, board, c, True)
                views.append(view)
            both = np.hstack(views)
            ready = all(c is not None for c in corners)
            text = f"{len(objects)} vues  |  {'ESPACE pour garder' if ready else 'damier pas vu par les deux'}  |  C = calculer"
            cv2.putText(both, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
            cv2.putText(both, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0) if ready else (0, 0, 255), 2)
            scale = 1280 / both.shape[1]
            cv2.imshow("Calibration stéréo", cv2.resize(both, None, fx=scale, fy=scale) if scale < 1 else both)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                return
            if key == ord(" ") and ready:
                objects.append(grid)
                lefts.append(corners[0])
                rights.append(corners[1])
            if key == ord("c"):
                if len(objects) < 10:
                    print(f"Seulement {len(objects)} vues : il en faut au moins 10, idéalement 20 ou plus.")
                    continue
                data, (rms1, rms2, rms) = calibrate(objects, lefts, rights, size)
                np.savez(args.out, **data)
                print(f"Erreur gauche {rms1:.2f} px, droite {rms2:.2f} px, stéréo {rms:.2f} px")
                print(f"Base entre les caméras : {np.linalg.norm(data['T']) * 100:.1f} cm -> {args.out}")
                if rms > 1.0:
                    print("Erreur stéréo élevée : refais des vues plus variées, damier bien plat, sans flou.")
                return
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
