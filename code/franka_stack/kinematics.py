"""Pure geometric inverse kinematics for the official Franka Panda.

The implementation follows He & Liu's analytical construction. Joint 7 is the
redundant parameter; it is sampled, while every solution for a fixed q7 is
computed algebraically. No Jacobian, nonlinear optimizer, or iteration is used.
The Apache-2.0 C++ reference is under ``third_party/franka_analytical_ik``.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np


class IKError(RuntimeError):
    """Raised when no joint-limit-respecting analytical branch exists."""


def rotx(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))


def _transform(rotation: np.ndarray, position: Iterable[float]) -> np.ndarray:
    result = np.eye(4)
    result[:3, :3] = rotation
    result[:3, 3] = position
    return result


def _safe_acos(value: float) -> float | None:
    if value < -1.0 - 1e-10 or value > 1.0 + 1e-10:
        return None
    return math.acos(float(np.clip(value, -1.0, 1.0)))


def _safe_asin(value: float) -> float | None:
    if value < -1.0 - 1e-10 or value > 1.0 + 1e-10:
        return None
    return math.asin(float(np.clip(value, -1.0, 1.0)))


@dataclass(frozen=True)
class FKResult:
    tool_position: np.ndarray
    tool_rotation: np.ndarray
    elbow_position: np.ndarray
    wrist_position: np.ndarray


class GeometricIK:
    """Analytical Panda IK with an outer search over redundant joint q7."""

    LIMITS = np.array(
        (
            (-2.8973, 2.8973),
            (-1.7628, 1.7628),
            (-2.8973, 2.8973),
            (-3.0718, -0.0698),
            (-2.8973, 2.8973),
            (-0.0175, 3.7525),
            (-2.8973, 2.8973),
        ), dtype=float,
    )
    D1, D3, D5, D7E = 0.3330, 0.3160, 0.3840, 0.2104
    A4, A7 = 0.0825, 0.0880
    L24 = math.sqrt(A4 * A4 + D3 * D3)
    L46 = math.sqrt(A4 * A4 + D5 * D5)
    THETA_H46 = math.atan2(D5, A4)
    THETA_342 = math.atan2(D3, A4)
    THETA_46H = math.atan2(A4, D5)

    def __init__(self, redundant_samples: int = 241, swivel_samples: int | None = None):
        if swivel_samples is not None:  # Compatibility spelling from v1.
            redundant_samples = swivel_samples
        if redundant_samples < 8:
            raise ValueError("redundant_samples must be at least 8")
        self.redundant_samples = redundant_samples

    @staticmethod
    def top_down_rotation(yaw: float = 0.0) -> np.ndarray:
        """Panda hand +Z points down and its fingers close along hand Y."""
        return rotz(yaw) @ rotx(math.pi)
    
    '''
    #ToDo 1: Complete Function forward(self, q: Iterable[float]) -> FKResult
    The forward function computes the forward kinematics for the Panda robot given joint angles q. The function should return an FKResult object containing the tool position, tool rotation, elbow position, and wrist position based on the provided joint angles.
    Before you complete a function, remove the `raise` line left below it.
    '''
    def forward(self, q: Iterable[float]) -> FKResult:
        """Panda forward kinematics.

        Returns the tool (TCP) pose and two intermediate origins:
        - ``elbow_position``: origin of the joint-4 frame;
        - ``wrist_position``: origin of the joint-7 frame.

        The hand frame follows ``panda.xml`` (``pos="0 0 0.107"``,
        ``quat`` = -45 deg about Z); the TCP is ``hand + R_hand @ [0, 0, 0.1034]``.
        ``q`` must contain exactly seven angles, otherwise raise ``ValueError``.
        """
        try:
            angles = np.asarray(tuple(q), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("q must contain seven finite joint angles") from exc
        if angles.shape != (7,) or not np.isfinite(angles).all():
            raise ValueError("q must contain seven finite joint angles")

        half_pi = math.pi / 2.0
        # Fixed parent-frame offsets and X twists from the Panda XML body tree.
        # ((offset_x, offset_y, offset_z), twist)
        joint_frames = (
            ((0.0, 0.0, self.D1), 0.0),
            ((0.0, 0.0, 0.0), -half_pi),
            ((0.0, -self.D3, 0.0), half_pi),
            ((self.A4, 0.0, 0.0), half_pi),
            ((-self.A4, self.D5, 0.0), -half_pi),
            ((0.0, 0.0, 0.0), half_pi),
            ((self.A7, 0.0, 0.0), half_pi),
        )
        transform = np.eye(4)
        for joint_index, ((offset, twist), angle) in enumerate(zip(joint_frames, angles), start=1):
            # The revolute angle acts about the local Z axis after the fixed twist.
            transform = transform @ _transform(rotx(twist) @ rotz(angle), offset)
            if joint_index == 4:
                elbow_position = transform[:3, 3].copy()

        wrist_position = transform[:3, 3].copy()
        # The hand and tool offsets add along the same Z axis (0.107 + 0.1034 m).
        tool = transform @ _transform(rotz(-math.pi / 4.0), (0.0, 0.0, self.D7E))
        return FKResult(tool[:3, 3].copy(), tool[:3, :3].copy(), elbow_position, wrist_position)
        
        
    '''
    #ToDo 2: Complete Function solve(self, tool_position: Iterable[float], tool_rotation: np.ndarray,
              seed: Iterable[float] | None = None) -> np.ndarray
    The solve function computes the inverse kinematics for the Panda robot given a target tool position and rotation. The function should return an array of joint angles that achieve the target configuration.
    Before you complete a function, remove the `raise` line left below it.
    '''
    def solve(self, tool_position: Iterable[float], tool_rotation: np.ndarray,
              seed: Iterable[float] | None = None) -> np.ndarray:
        """Panda analytical inverse kinematics.

        Samples the redundant joint q7 (``self.redundant_samples`` values),
        solves q1..q6 in closed form for each q7, keeps the candidates that
        reproduce the target pose through ``self.forward``, then returns the
        candidate with the smallest normalized joint distance from ``seed``
        plus a joint-limit penalty.

        ``seed`` is a reference joint configuration, not a random seed. When it
        is ``None``, a neutral configuration such as
        ``(0, 0, 0, -1.55, 0, 1.55, -0.75)`` is used.

        Raise ``ValueError`` if ``tool_position`` is not 3D or ``tool_rotation``
        is not a proper 3x3 rotation matrix, and ``IKError`` if no
        joint-limit-respecting branch exists.
        """
        try:
            position = np.asarray(tuple(tool_position), dtype=float)
            rotation = np.asarray(tool_rotation, dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("tool pose must contain a 3D position and a 3x3 rotation") from exc
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("tool_position must contain three finite coordinates")
        pose_tolerance = 1e-6
        if (
            rotation.shape != (3, 3)
            or not np.isfinite(rotation).all()
            or not np.allclose(rotation.T @ rotation, np.eye(3), rtol=0.0, atol=pose_tolerance)
            or not math.isclose(float(np.linalg.det(rotation)), 1.0, rel_tol=0.0, abs_tol=pose_tolerance)
        ):
            raise ValueError("tool_rotation must be a proper 3x3 rotation matrix")

        default_reference = (0.0, 0.0, 0.0, -1.55, 0.0, 1.55, -0.75)
        try:
            reference = np.asarray(default_reference if seed is None else tuple(seed), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("seed must contain seven finite joint angles") from exc
        if reference.shape != (7,) or not np.isfinite(reference).all():
            raise ValueError("seed must contain seven finite joint angles")

        lower, upper = self.LIMITS.T
        span = upper - lower
        center = (lower + upper) / 2.0
        # Sample the interior because the analytical branches enforce strict limits.
        q7_values = np.linspace(lower[6], upper[6], self.redundant_samples + 2)[1:-1]
        if lower[6] < reference[6] < upper[6]:
            q7_values = np.append(q7_values, reference[6])

        best_score = math.inf
        best_candidate = None
        for q7 in q7_values:
            for candidate in self._solve_fixed_q7(position, rotation, q7, reference):
                distance = np.linalg.norm((candidate - reference) / span) ** 2
                # The penalty rises near a limit while leaving mid-range choices close to the seed.
                limit_penalty = 0.01 * np.sum((2.0 * (candidate - center) / span) ** 8)
                score = distance + limit_penalty
                if score >= best_score:
                    continue

                pose = self.forward(candidate)
                if (
                    np.linalg.norm(pose.tool_position - position) <= pose_tolerance
                    and np.allclose(pose.tool_rotation, rotation, rtol=0.0, atol=pose_tolerance)
                ):
                    best_candidate = candidate
                    best_score = score

        if best_candidate is None:
            raise IKError(f"No analytical solution within joint limits for target {position.tolist()}")
        return best_candidate

    def _solve_fixed_q7(self, position: np.ndarray, rotation: np.ndarray,
                        q7: float, seed: np.ndarray) -> list[np.ndarray]:
        """Return up to four algebraic branches associated with one q7."""
        p7 = position - self.D7E * rotation[:, 2]
        x_ee_6 = np.array((math.cos(q7 - math.pi / 4.0), -math.sin(q7 - math.pi / 4.0), 0.0))
        x6 = rotation @ x_ee_6
        x6 /= np.linalg.norm(x6)
        p6 = p7 - self.A7 * x6
        p2 = np.array((0.0, 0.0, self.D1))
        v26 = p6 - p2
        l26 = float(np.linalg.norm(v26))
        if l26 < 1e-10 or self.L24 + self.L46 < l26 or self.L24 + l26 < self.L46 or l26 + self.L46 < self.L24:
            return []

        theta246 = _safe_acos((self.L24**2 + self.L46**2 - l26**2) / (2.0 * self.L24 * self.L46))
        if theta246 is None:
            return []
        q4 = theta246 + self.THETA_H46 + self.THETA_342 - 2.0 * math.pi
        if not self.LIMITS[3, 0] < q4 < self.LIMITS[3, 1]:
            return []
        theta462 = _safe_acos((l26**2 + self.L46**2 - self.L24**2) / (2.0 * l26 * self.L46))
        if theta462 is None:
            return []
        theta26h = self.THETA_46H + theta462
        d26 = -l26 * math.cos(theta26h)

        z6_raw = np.cross(rotation[:, 2], x6)
        if np.linalg.norm(z6_raw) < 1e-10:
            return []
        z6 = z6_raw / np.linalg.norm(z6_raw)
        y6 = np.cross(z6, x6)
        y6 /= np.linalg.norm(y6)
        r6 = np.column_stack((x6, y6, z6))
        v6_62 = r6.T @ (-v26)
        denominator = math.hypot(v6_62[0], v6_62[1])
        theta6 = _safe_asin(d26 / denominator) if denominator > 1e-10 else None
        if theta6 is None:
            return []
        phi6 = math.atan2(v6_62[1], v6_62[0])
        q6_values = (math.pi - theta6 - phi6, theta6 - phi6)

        theta_p26 = 1.5 * math.pi - theta462 - theta246 - self.THETA_342
        theta_p = math.pi - theta_p26 - theta26h
        if abs(math.sin(theta_p)) < 1e-10:
            return []
        lp6 = l26 * math.sin(theta_p26) / math.sin(theta_p)
        solutions: list[np.ndarray] = []
        for q6_raw in q6_values:
            q6 = q6_raw
            if q6 <= self.LIMITS[5, 0]:
                q6 += 2.0 * math.pi
            elif q6 >= self.LIMITS[5, 1]:
                q6 -= 2.0 * math.pi
            if not self.LIMITS[5, 0] < q6 < self.LIMITS[5, 1]:
                continue
            z5 = r6 @ np.array((math.sin(q6), math.cos(q6), 0.0))
            v2p = p6 - lp6 * z5 - p2
            l2p = float(np.linalg.norm(v2p))
            if l2p < 1e-10:
                continue
            ratio = v2p[2] / l2p
            if abs(ratio) > 0.999:
                q1_pairs = ((seed[0], 0.0), (seed[0], 0.0))
            else:
                q2_positive = _safe_acos(ratio)
                if q2_positive is None:
                    continue
                q1_positive = math.atan2(v2p[1], v2p[0])
                q1_negative = q1_positive + math.pi if q1_positive < 0.0 else q1_positive - math.pi
                q1_pairs = ((q1_positive, q2_positive), (q1_negative, -q2_positive))

            for q1, q2 in q1_pairs:
                if not (self.LIMITS[0, 0] < q1 < self.LIMITS[0, 1] and self.LIMITS[1, 0] < q2 < self.LIMITS[1, 1]):
                    continue
                z3 = v2p / l2p
                y3_raw = -np.cross(v26, v2p)
                if np.linalg.norm(y3_raw) < 1e-10:
                    continue
                y3 = y3_raw / np.linalg.norm(y3_raw)
                x3 = np.cross(y3, z3)
                r1 = rotz(q1)
                c2, s2 = math.cos(q2), math.sin(q2)
                r12 = np.array(((c2, -s2, 0.0), (0.0, 0.0, 1.0), (-s2, -c2, 0.0)))
                x2_3 = (r1 @ r12).T @ x3
                q3 = math.atan2(x2_3[2], x2_3[0])
                if not self.LIMITS[2, 0] < q3 < self.LIMITS[2, 1]:
                    continue
                vh4 = p2 + self.D3 * z3 + self.A4 * x3 - p6 + self.D5 * z5
                c6, s6 = math.cos(q6), math.sin(q6)
                r56 = np.array(((c6, -s6, 0.0), (0.0, 0.0, -1.0), (s6, c6, 0.0)))
                r5 = r6 @ r56.T
                v5_h4 = r5.T @ vh4
                q5 = -math.atan2(v5_h4[1], v5_h4[0])
                q = np.array((q1, q2, q3, q4, q5, q6, q7))
                if self.within_limits(q, tolerance=-1e-10):
                    solutions.append(q)
        return solutions

    @classmethod
    def within_limits(cls, q: np.ndarray, tolerance: float = 1e-8) -> bool:
        return bool(np.all(q >= cls.LIMITS[:, 0] - tolerance)
                    and np.all(q <= cls.LIMITS[:, 1] + tolerance))
