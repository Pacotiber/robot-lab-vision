"""
Kinematics of the SO-101 arm (5 joints + gripper), numpy only.

The chain comes from `Simulation/SO101/so101_new_calib.xml` of the SO-ARM100 repository
(The Robot Studio, Apache-2.0): each joint zero is the middle of its range. At zero the upper arm is
vertical, the forearm horizontal and the gripper points straight ahead.

Frame: base on the table, x forward, y left, z up, metres and radians.
Tool frame at the gripper tip: column 0 = approach direction (out of the gripper),
column 2 = direction in which the jaw opens.
"""

from __future__ import annotations

import numpy as np

ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
GRIPPER = "gripper"
ALL_JOINTS = ARM_JOINTS + [GRIPPER]

# name, position and quaternion (w, x, y, z) of the body in its parent, joint range. Every hinge turns about local z.
_CHAIN = [
    ("shoulder_pan", (0.0388353, -8.97657e-09, 0.0624), (3.56167e-16, 1.22818e-15, -1, -4.14635e-16), (-1.9198621771937616, 1.9198621771937634)),
    ("shoulder_lift", (-0.0303992, -0.0182778, -0.0542), (0.5, -0.5, -0.5, -0.5), (-1.7453292519943224, 1.7453292519943366)),
    ("elbow_flex", (-0.11257, -0.028, 0.0), (0.707107, 0, 0, 0.707107), (-1.69, 1.69)),
    ("wrist_flex", (-0.1349, 0.0052, 0.0), (0.707107, 0, 0, -0.707107), (-1.6580628494556928, 1.6580627293335335)),
    ("wrist_roll", (0.0, -0.0611, 0.0181), (0.0172091, -0.0172091, 0.706897, 0.706897), (-2.7438472969992493, 2.841206309382605)),
]
_TCP = ((-0.0079, -0.000218121, -0.0981274), (0.707107, 0, 0.707107, 0))  # site "gripperframe", in the gripper body
GRIPPER_RANGE = (-0.17453297762778586, 1.7453291995659765)  # jaw joint: closed .. open

LIMITS = np.array([c[3] for c in _CHAIN])  # (5, 2) radians


def quat_to_matrix(q) -> np.ndarray:
    """(w, x, y, z) -> 3x3 rotation."""
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _transform(pos, quat) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = quat_to_matrix(quat)
    m[:3, 3] = pos
    return m


_BODY = [_transform(pos, quat) for _, pos, quat, _ in _CHAIN]
_TCP_M = _transform(*_TCP)


def _rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    m = np.eye(4)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = c, -s, s, c
    return m


def forward(q) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Joint angles (5) -> tool position (3), tool rotation (3x3), joint origins (5x3), joint axes (5x3)."""
    m = np.eye(4)
    origins, axes = np.empty((5, 3)), np.empty((5, 3))
    for i in range(5):
        m = m @ _BODY[i]
        origins[i], axes[i] = m[:3, 3], m[:3, 2]
        m = m @ _rot_z(q[i])
    m = m @ _TCP_M
    return m[:3, 3].copy(), m[:3, :3].copy(), origins, axes


# Conservative box sections of the SO-101 follower meshes, measured in the
# gripperframe of so101_new_calib.xml (The Robot Studio, Apache-2.0), millimetres.
# Keeping separate sections avoids treating the wide servo housing as the thin tip.
_FIXED = np.array([[-100, -28, -28, -58, 25, 39], [-58, -15, -28, -35, 15, -5],
                   [-35, -9, -20, -15, 9, -3], [-15, -8, -13, 7, 8, 0]], float) / 1000
_MOVING = np.array([[-85, -24, 15, -58, 25, 39], [-58, -22, 12, -35, 22, 34],
                    [-35, -9, 7, -15, 9, 27], [-15, -7, 1, 5, 8, 19]], float) / 1000
_JAW_PIVOT = np.array([-0.0747274, 0.0190181, 0.0281])
_MOVING_LOCAL = _MOVING - np.tile(_JAW_PIVOT, 2)


def jaw_bottom(rotation: np.ndarray, opening: float) -> float:
    """Minimum modelled height of the tool relative to its fixed fingertip, metres."""
    up = rotation[2]
    angle = opening * (GRIPPER_RANGE[1] - GRIPPER_RANGE[0])
    c, s = np.cos(angle), np.sin(angle)
    local_up = np.array([c * up[0] + s * up[2], up[1], -s * up[0] + c * up[2]])
    def low(boxes, axis):
        return np.min(np.where(axis >= 0, boxes[:, :3], boxes[:, 3:]) @ axis)
    return float(min(low(_FIXED, up), _JAW_PIVOT @ up + low(_MOVING_LOCAL, local_up)))


def _signed_angle(a: np.ndarray, b: np.ndarray, axis: np.ndarray) -> float:
    return float(np.arctan2(axis @ np.cross(a, b), a @ b))


def _clip_norm(v: np.ndarray, limit: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v * (limit / n) if n > limit else v


def orientation_error(rot: np.ndarray, axes: np.ndarray, target: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
    """What a 5-joint arm can follow of a full target orientation.

    The arm can pitch its gripper inside its own vertical plane and roll it about the approach direction;
    it cannot yaw the gripper out of that plane (only the base turns). Returns the pitch and roll errors
    (radians) and the two axes they are measured about.
    """
    approach, opening = rot[:, 0], rot[:, 2]
    normal = axes[1]  # shoulder_lift axis = normal of the arm plane
    pitch = 0.0
    want = target[:, 0] - (target[:, 0] @ normal) * normal
    if np.linalg.norm(want) > 0.2:  # otherwise the target points sideways: nothing to follow
        pitch = _signed_angle(approach, want / np.linalg.norm(want), normal)
    roll = 0.0
    want = target[:, 2] - (target[:, 2] @ approach) * approach
    if np.linalg.norm(want) > 0.2:
        roll = _signed_angle(opening, want / np.linalg.norm(want), approach)
    return pitch, roll, normal, approach


def _damped_pinv(jac: np.ndarray, damping: float) -> np.ndarray:
    return jac.T @ np.linalg.inv(jac @ jac.T + damping**2 * np.eye(jac.shape[0]))


def _step(jac_pos, e_pos, jac_rot, e_rot, free, damping):
    """One prioritised step: position first, orientation only with what is left (joints not in `free` stay)."""
    j1 = jac_pos * free
    dq = _damped_pinv(j1, damping) @ e_pos
    if jac_rot is not None:
        # Exact projector on the motions that leave the tool position unchanged, among the free joints.
        # (With the damped inverse instead, the orientation task leaks into the position and stalls it.)
        null = (np.eye(5) - np.linalg.pinv(j1, rcond=1e-3) @ j1) * np.outer(free, free)
        j2 = jac_rot @ null
        dq = dq + null @ (_damped_pinv(j2, 4 * damping) @ (e_rot - jac_rot @ dq))
    return dq * free


def inverse(
    q_start,
    position,
    orientation: np.ndarray | None = None,
    limits: np.ndarray = LIMITS,
    iterations: int = 30,
    damping: float = 0.01,
    wrist_flex: float | None = None,
) -> tuple[np.ndarray, float, float]:
    """Inverse kinematics, started from `q_start` so the solution stays continuous from one call to the next.

    The tool position has priority: the orientation is followed only as far as it does not move the tool
    away from `position`. Returns the joint angles (always inside `limits`), the remaining position error
    (m) and the remaining orientation error (rad). An unreachable target gives the closest pose the solver
    finds, never NaN. With wrist_flex, the secondary task matches joint 4 instead of world pitch,
    and still matches roll. Position and calibrated limits retain priority.
    """
    q = np.clip(np.asarray(q_start, float), limits[:, 0], limits[:, 1])
    position = np.asarray(position, float)
    for _ in range(iterations):
        p, rot, origins, axes = forward(q)
        e_pos = position - p
        jac_pos = np.cross(axes, p - origins).T
        jac_rot = e_rot = None
        pitch = roll = 0.0
        if orientation is not None:
            pitch, roll, normal, approach = orientation_error(rot, axes, orientation)
            jac_rot = np.stack([axes @ normal, axes @ approach])
            if wrist_flex is not None:
                pitch = wrist_flex - q[3]
                jac_rot[0] = [0, 0, 0, 1, 0]
            e_rot = np.clip([pitch, roll], -0.4, 0.4)
        if np.linalg.norm(e_pos) < 2e-4 and abs(pitch) < 2e-3 and abs(roll) < 2e-3:
            break
        e_pos = _clip_norm(e_pos, 0.04)
        free = np.ones(5)
        dq = _step(jac_pos, e_pos, jac_rot, e_rot, free, damping)
        # A joint pushed against its limit cannot help: solve again with the other joints.
        blocked = ((q <= limits[:, 0] + 1e-9) & (dq < 0)) | ((q >= limits[:, 1] - 1e-9) & (dq > 0))
        if blocked.any():
            free = (~blocked).astype(float)
            dq = _step(jac_pos, e_pos, jac_rot, e_rot, free, damping)
        q = np.clip(q + np.clip(dq, -0.2, 0.2), limits[:, 0], limits[:, 1])
    p, rot, _, axes = forward(q)
    rot_error = 0.0
    if orientation is not None:
        pitch, roll, _, _ = orientation_error(rot, axes, orientation)
        rot_error = float(np.hypot(pitch if wrist_flex is None else wrist_flex - q[3], roll))
    return q, float(np.linalg.norm(position - p)), rot_error


def rotation_from_euler_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    cy, sy, cp, sp, cr, sr = np.cos(yaw), np.sin(yaw), np.cos(pitch), np.sin(pitch), np.cos(roll), np.sin(roll)
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    return rz @ ry @ rx


# Start pose for teleoperation: gripper tip 22 cm in front of the axis the base turns about, 14 cm above the
# table, tilted 45 degrees down. From there, on the spot, the gripper can tilt from 15 to 75 degrees down and
# roll 80 degrees either way; the tip can come back 8 cm toward the base, reach 12 cm further, go down to the
# table or 10 cm up; and no joint is closer than 35 degrees to a stop (test_start_pose_leaves_room_around_it).
# Found once with `inverse` and kept as numbers so the arm always goes to the same pose.
READY = np.radians([0.0, -38.0, 25.0, 58.0, 3.0])

PAN_AXIS_XY = np.array([0.0388353, 0.0])  # the base turns about this vertical line
# The shoulder_lift axis, in the vertical plane of the arm: distance from the pan axis and height (m).
SHOULDER = (float(forward(np.zeros(5))[2][1][0] - PAN_AXIS_XY[0]), float(forward(np.zeros(5))[2][1][2]))
