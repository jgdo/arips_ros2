"""Analytical 4-DOF SCARA inverse kinematics and elbow-configuration selection.

Parses the kinematic chain from a URDF XML string (one vertical prismatic slider plus three
vertical revolute joints) and returns all joint-limit-valid elbow branches (+1 for elbow >= 0,
-1 for elbow <= 0) for a target tool pose.
"""

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


def _wrap_pi(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _rpy_to_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ], dtype=np.float64)


def _make_transform(xyz, rpy):
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _rpy_to_matrix(*rpy)
    transform[:3, 3] = xyz
    return transform


def _rot_axis_angle(axis, angle):
    axis = np.asarray(axis, dtype=np.float64)
    norm = np.linalg.norm(axis)
    if norm == 0.0:
        raise ValueError('zero joint axis')
    x, y, z = axis / norm
    c, s = math.cos(angle), math.sin(angle)
    t = 1.0 - c
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = np.array([
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c],
    ], dtype=np.float64)
    return transform


def _parse_vec(text, default):
    if not text:
        return np.array(default, dtype=np.float64)
    return np.array([float(v) for v in text.split()], dtype=np.float64)


def _fit_revolute_limit(angle, limits, tol=1e-6):
    """Return an equivalent angle (mod 2*pi) inside limits, closest to 0, or None."""
    lo, hi = limits
    candidates = []
    for k in (0, -1, 1):
        val = angle + 2.0 * math.pi * k
        if lo - tol <= val <= hi + tol:
            candidates.append(max(lo, min(hi, val)))
    if not candidates:
        return None
    return min(candidates, key=abs)


def _fit_linear_limit(value, limits, tol=1e-6):
    lo, hi = limits
    if lo - tol <= value <= hi + tol:
        return max(lo, min(hi, value))
    return None


def elbow_sign_of(position):
    """Return +1 for elbow position >= 0, -1 for elbow position < 0."""
    return 1 if position >= 0.0 else -1


@dataclass
class StereoPlan:
    elbow_sign: int  # +1 (elbow >= 0) or -1 (elbow <= 0), shared by both stereo poses
    flipped: bool  # True if elbow_sign differs from the starting configuration
    offset: float  # signed offset along tool y chosen for the first stereo pose
    first_xyz: np.ndarray
    first_joints: dict
    second_joints: dict
    second_xyz: object = None  # effective pre-grasp xyz actually used
    height_lowered: bool = False  # second_xyz is lower than the requested pre-grasp
    requested_second_xyz: object = None  # pre-grasp xyz originally requested


def select_stereo_plan(first_candidates, second_branches, start_sign):
    """Pick a pair of IK solutions for the two stereo poses sharing the same elbow branch.

    first_candidates: sequence of (offset, first_xyz, branches_dict) in preference order.
    second_branches: {elbow_sign: joints} for the second stereo pose (pre-grasp).
    start_sign: starting elbow sign (+1 or -1).

    Tries start_sign first (across all offset candidates) so the arm keeps its starting
    configuration whenever possible. Falls back to -start_sign only if no valid stereo pair
    exists in start_sign, so any elbow flip happens strictly before the first stereo pose.
    Returns None if no common elbow configuration reaches both poses.
    """
    for sign in (start_sign, -start_sign):
        if sign not in second_branches:
            continue
        for offset, first_xyz, first_branches in first_candidates:
            if sign in first_branches:
                return StereoPlan(
                    elbow_sign=sign,
                    flipped=(sign != start_sign),
                    offset=offset,
                    first_xyz=np.asarray(first_xyz, dtype=np.float64),
                    first_joints=first_branches[sign],
                    second_joints=second_branches[sign],
                )
    return None


def select_common_branch(branch_dicts, start_sign):
    """Pick a single elbow sign present in all branch_dicts, preferring start_sign.

    Returns (elbow_sign, [d[elbow_sign] for d in branch_dicts]) or None.
    """
    if not branch_dicts:
        return None
    for sign in (start_sign, -start_sign):
        if all(sign in branches for branches in branch_dicts):
            return sign, [branches[sign] for branches in branch_dicts]
    return None


class ScaraKinematics:
    """Exact analytical kinematics for a 4-DOF vertical SCARA arm (prismatic Z + 3 revolute Z)."""

    def __init__(self, joint_names, transforms, axes, limits):
        self.joint_names = tuple(joint_names)  # (slider, j2, j3, j4)
        self.slider_joint, self.shoulder_joint, self.elbow_joint, self.wrist_joint = (
            self.joint_names)
        self._transforms = tuple(transforms)  # (T0, T1, T2, T3, T4)
        self._axes = tuple(np.asarray(a, dtype=np.float64) for a in axes)
        self.limits = dict(limits)

        t0, t1, t2, t3, t4 = self._transforms
        a_s, a_2, a_3, a_4 = self._axes

        u_s = t0[:3, :3] @ a_s
        if abs(abs(u_s[2]) - 1.0) > 1e-3:
            raise ValueError(f'Slider axis {u_s} is not vertical')
        self._u_s_z = float(u_s[2])

        r01 = t0[:3, :3] @ t1[:3, :3]
        r012 = r01 @ t2[:3, :3]
        r0123 = r012 @ t3[:3, :3]
        for label, rot in (('T0*T1', r01), ('T0*T1*T2', r012), ('T0*T1*T2*T3', r0123)):
            if abs(abs(rot[2, 2]) - 1.0) > 1e-3:
                raise ValueError(f'Intermediate rotation {label} tilts Z axis')

        u2 = r01 @ a_2
        u3 = r012 @ a_3
        u4 = r0123 @ a_4
        for name, u in ((self.shoulder_joint, u2), (self.elbow_joint, u3), (self.wrist_joint, u4)):
            if abs(abs(u[2]) - 1.0) > 1e-3:
                raise ValueError(f'Revolute joint {name} axis {u} is not vertical')
        self._s2 = 1.0 if u2[2] > 0.0 else -1.0
        self._s3 = 1.0 if u3[2] > 0.0 else -1.0
        self._s4 = 1.0 if u4[2] > 0.0 else -1.0

        t01 = t0 @ t1
        self._p_j2_zero = t01[:3, 3].copy()
        v1_world = r01 @ t2[:3, 3]
        v2_world = r012 @ t3[:3, 3]
        self._z_j4_zero = float(self._p_j2_zero[2] + v1_world[2] + v2_world[2])

        self._w1 = v1_world[:2].copy()
        self._w2 = v2_world[:2].copy()
        self._l1 = float(np.linalg.norm(self._w1))
        self._l2 = float(np.linalg.norm(self._w2))
        if self._l1 < 1e-6 or self._l2 < 1e-6:
            raise ValueError(f'Degenerate SCARA link lengths L1={self._l1}, L2={self._l2}')
        self._psi1 = math.atan2(self._w1[1], self._w1[0])
        self._psi2 = math.atan2(self._w2[1], self._w2[0])
        self._delta_psi = _wrap_pi(self._psi2 - self._psi1)

        self._r_j4_zero = r0123.copy()
        self._t4_inv = np.linalg.inv(t4)

    @property
    def elbow_limits(self):
        return self.limits[self.elbow_joint]

    @classmethod
    def from_urdf(cls, urdf_xml, base_frame, tool_frame, arm_joints, limit_overrides=None):
        """Parse a 4-DOF vertical SCARA chain from URDF XML.

        limit_overrides: optional {joint_name: (min_pos, max_pos)}; intersected with URDF limits
            so the stricter limit always applies.
        """
        root = ET.fromstring(urdf_xml)
        by_child = {}
        for joint in root.findall('joint'):
            child_el = joint.find('child')
            parent_el = joint.find('parent')
            if child_el is None or parent_el is None:
                continue
            by_child[child_el.get('link')] = joint

        chain = []
        link = tool_frame
        visited = set()
        while link != base_frame:
            if link in visited or link not in by_child:
                raise ValueError(f'No URDF chain from "{base_frame}" to "{tool_frame}"')
            visited.add(link)
            joint = by_child[link]
            chain.append(joint)
            link = joint.find('parent').get('link')
        chain.reverse()

        arm_set = set(arm_joints)
        transforms = []
        axes = []
        names = []
        limits = {}
        types = []
        accum = np.eye(4, dtype=np.float64)

        for joint in chain:
            origin = joint.find('origin')
            xyz = _parse_vec(origin.get('xyz') if origin is not None else None, (0.0, 0.0, 0.0))
            rpy = _parse_vec(origin.get('rpy') if origin is not None else None, (0.0, 0.0, 0.0))
            accum = accum @ _make_transform(xyz, rpy)

            jtype = joint.get('type')
            jname = joint.get('name')
            if jtype == 'fixed':
                continue
            if jname not in arm_set:
                raise ValueError(f'Unexpected movable joint "{jname}" in chain')

            axis_el = joint.find('axis')
            axis = _parse_vec(axis_el.get('xyz') if axis_el is not None else None, (1.0, 0.0, 0.0))
            axis = axis / np.linalg.norm(axis)

            limit_el = joint.find('limit')
            if limit_el is not None and limit_el.get('lower') is not None:
                lo = float(limit_el.get('lower'))
                hi = float(limit_el.get('upper'))
            else:
                lo, hi = -math.pi, math.pi
            if limit_overrides and jname in limit_overrides:
                o_lo, o_hi = limit_overrides[jname]
                lo = max(lo, float(o_lo))
                hi = min(hi, float(o_hi))
            if lo > hi:
                raise ValueError(f'Empty joint limits for "{jname}": [{lo}, {hi}]')

            transforms.append(accum)
            accum = np.eye(4, dtype=np.float64)
            axes.append(axis)
            names.append(jname)
            limits[jname] = (lo, hi)
            types.append(jtype)

        transforms.append(accum)

        if len(names) != 4 or set(names) != arm_set:
            raise ValueError(
                f'Expected 4 arm joints {list(arm_joints)}, found {names} in URDF chain')
        if types != ['prismatic', 'revolute', 'revolute', 'revolute']:
            raise ValueError(f'Expected SCARA joint types [prismatic, 3x revolute], got {types}')

        return cls(names, transforms, axes, limits)

    def fk(self, joints):
        """Forward kinematics: return (xyz, rotation_3x3) of tool_frame in base_frame."""
        t0, t1, t2, t3, t4 = self._transforms
        a_s, a_2, a_3, a_4 = self._axes
        q_s = float(joints[self.slider_joint])
        q_2 = float(joints[self.shoulder_joint])
        q_3 = float(joints[self.elbow_joint])
        q_4 = float(joints[self.wrist_joint])

        trans_s = np.eye(4, dtype=np.float64)
        trans_s[:3, 3] = a_s * q_s
        pose = (
            t0 @ trans_s
            @ t1 @ _rot_axis_angle(a_2, q_2)
            @ t2 @ _rot_axis_angle(a_3, q_3)
            @ t3 @ _rot_axis_angle(a_4, q_4)
            @ t4
        )
        return pose[:3, 3].copy(), pose[:3, :3].copy()

    @property
    def slider_limits(self):
        return self.limits[self.slider_joint]

    def required_slider(self, xyz, rotation, orientation_tol=1e-2):
        """Raw (unclamped) slider joint value a tool pose needs, or None.

        For this vertical SCARA the tool height only moves the prismatic
        slider; x, y and yaw do not affect it. Returns None if the tool
        orientation cannot be achieved at all.
        """
        target = np.eye(4, dtype=np.float64)
        target[:3, :3] = np.asarray(rotation, dtype=np.float64)
        target[:3, 3] = np.asarray(xyz, dtype=np.float64)
        t_j4 = target @ self._t4_inv
        r_delta = t_j4[:3, :3] @ self._r_j4_zero.T
        if abs(r_delta[2, 2] - 1.0) > orientation_tol:
            return None
        return float((t_j4[2, 3] - self._z_j4_zero) / self._u_s_z)

    def solve_all(self, xyz, rotation, orientation_tol=1e-2):
        """Return {elbow_sign: {joint: value}} for all joint-limit-valid elbow branches.

        elbow_sign is +1 for elbow_joint >= 0 and -1 for elbow_joint <= 0. When the arm is
        fully straight (elbow_joint == 0), the single solution is valid for both signs.
        """
        target = np.eye(4, dtype=np.float64)
        target[:3, :3] = np.asarray(rotation, dtype=np.float64)
        target[:3, 3] = np.asarray(xyz, dtype=np.float64)

        t_j4 = target @ self._t4_inv
        r_j4 = t_j4[:3, :3]
        p_j4 = t_j4[:3, 3]

        r_delta = r_j4 @ self._r_j4_zero.T
        if abs(r_delta[2, 2] - 1.0) > orientation_tol:
            return {}
        theta_total = math.atan2(r_delta[1, 0], r_delta[0, 0])

        q_s = _fit_linear_limit(
            (p_j4[2] - self._z_j4_zero) / self._u_s_z,
            self.limits[self.slider_joint],
        )
        if q_s is None:
            return {}

        dx = float(p_j4[0] - self._p_j2_zero[0])
        dy = float(p_j4[1] - self._p_j2_zero[1])
        r2 = dx * dx + dy * dy
        if r2 < 1e-12:
            return {}
        cos_gamma = (r2 - self._l1 * self._l1 - self._l2 * self._l2) / (2.0 * self._l1 * self._l2)
        if abs(cos_gamma) > 1.0 + 1e-5:
            return {}
        gamma_abs = math.acos(max(-1.0, min(1.0, cos_gamma)))
        alpha = math.atan2(dy, dx)

        gammas = (0.0,) if gamma_abs < 1e-7 else (gamma_abs, -gamma_abs)
        solutions = {}
        for gamma in gammas:
            q3_raw = _wrap_pi(self._s3 * (gamma - self._delta_psi))
            q3 = _fit_revolute_limit(q3_raw, self.limits[self.elbow_joint])
            if q3 is None:
                continue

            beta = math.atan2(self._l2 * math.sin(gamma), self._l1 + self._l2 * math.cos(gamma))
            q2_raw = _wrap_pi(self._s2 * (alpha - beta - self._psi1))
            q2 = _fit_revolute_limit(q2_raw, self.limits[self.shoulder_joint])
            if q2 is None:
                continue

            q4_raw = _wrap_pi(self._s4 * (theta_total - self._s2 * q2 - self._s3 * q3))
            q4 = _fit_revolute_limit(q4_raw, self.limits[self.wrist_joint])
            if q4 is None:
                continue

            sol = {
                self.slider_joint: q_s,
                self.shoulder_joint: q2,
                self.elbow_joint: q3,
                self.wrist_joint: q4,
            }
            if abs(q3) <= 1e-6:
                solutions[1] = sol
                solutions[-1] = dict(sol)
            else:
                solutions[elbow_sign_of(q3)] = sol

        return solutions
