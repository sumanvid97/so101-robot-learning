"""SO-101 forward and inverse kinematics from the URDF, numpy only.

Joint values are LeRobot's calibrated degrees (`observation.state` / `action`, names shoulder_pan,
shoulder_lift, elbow_flex, wrist_flex, wrist_roll); `to_urdf` maps them to URDF radians with a
per-joint sign and offset (SIGN / OFFSET_DEG below; checked against the data, see PROGRESS.md).
The gripper point (TCP) is the URDF's `gripper_frame_link`; all positions are in base_link
coordinates, metres.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
URDF = HERE.parent / "models/so101/so101_new_calib.urdf"
ARM = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"]
SIGN = np.ones(5)        # LeRobot degrees -> URDF radians: sign per joint
OFFSET_DEG = np.zeros(5)  # and offset (degrees, added after the sign)


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _axis_angle(a, t):
    a = a / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K


class SO101:
    def __init__(self, urdf=URDF, tip="gripper_frame_link"):
        root = ET.parse(urdf).getroot()
        joints = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            a = j.find("axis")
            T = np.eye(4)
            T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy").split()])
            T[:3, 3] = [float(v) for v in o.get("xyz").split()]
            joints[j.find("child").get("link")] = dict(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"), T=T,
                axis=np.array([float(v) for v in a.get("xyz").split()]) if a is not None else None)
        chain, link = [], tip
        while link in joints:                       # walk from the tip back to base_link
            chain.append(joints[link])
            link = joints[link]["parent"]
        self.chain = chain[::-1]
        self.base = link

    def to_urdf(self, q_deg):
        return np.radians(SIGN * np.asarray(q_deg, float)[..., :5] + OFFSET_DEG)

    def fk(self, q_deg, all_links=False):
        """q_deg: 5 (or 6) LeRobot joint values. Returns the 4x4 TCP pose (or every joint frame)."""
        q = dict(zip(ARM, self.to_urdf(q_deg)))
        T, frames = np.eye(4), []
        for j in self.chain:
            T = T @ j["T"]
            if j["type"] == "revolute":
                R = np.eye(4)
                R[:3, :3] = _axis_angle(j["axis"], q[j["name"]])
                T = T @ R
            frames.append(T.copy())
        return frames if all_links else T

    def tcp(self, q_deg):
        return self.fk(q_deg)[:3, 3]

    def ik(self, target_pos, q0_deg, target_z_axis=None, roll_deg=None, w_dir=0.05, iters=60,
           limits_deg=None):
        """Damped least squares over the 5 arm joints (degrees). Position in metres; optional
        gripper approach direction (unit vector, weighted w_dir metres per unit) and fixed wrist_roll."""
        q = np.array(q0_deg, float)[:5].copy()
        free = [0, 1, 2, 3] if roll_deg is not None else [0, 1, 2, 3, 4]
        if roll_deg is not None:
            q[4] = roll_deg

        def resid(qq):
            T = self.fk(qq)
            r = [T[:3, 3] - target_pos]
            if target_z_axis is not None:
                r.append(w_dir * (T[:3, 2] - target_z_axis))
            return np.concatenate(r)

        lam = 1e-3
        for _ in range(iters):
            r = resid(q)
            J = np.zeros((len(r), len(free)))
            for k, i in enumerate(free):
                dq = q.copy()
                dq[i] += 0.1
                J[:, k] = (resid(dq) - r) / 0.1
            JtJ = J.T @ J                                # damping relative to JtJ: in m/deg its entries are ~1e-5
            step = np.linalg.solve(JtJ + lam * np.trace(JtJ) / len(free) * np.eye(len(free)), -J.T @ r)
            q[free] += step
            if limits_deg is not None:
                q = np.clip(q, limits_deg[0], limits_deg[1])
            if np.linalg.norm(step) < 1e-3:
                break
        return q, float(np.linalg.norm(resid(q)[:3]))
