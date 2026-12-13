"""Vision-guided Galbot chamber opening and disk extraction."""

import argparse
from collections import deque
from dataclasses import dataclass
from itertools import count
import os
from pathlib import Path
import json

import cv2
import grpc
import numpy as np
from scipy.spatial.transform import Rotation

from examples.policy_docker.example_policy import decode
from robofinals.distributed import policy_v1_pb2 as pb
from robofinals.distributed.grpc_policy import PolicyClient

DT = 0.02
HEAD_INTRINSICS = np.array([[198.967, 0, 320], [0, 198.967, 240], [0, 0, 1]])
LEGS = ((1, 0, .93), (2, 5, 2.50), (3, 46, 1.56), (4, 47, 0), (5, 48, 0))
HEAD = ((1, 49, 0), (2, 52, .35))
LEFT = ((1, 50, 1.134464), (2, 53, -1.308997), (3, 55, -.52359878),
        (4, 57, -1.57079633), (5, 59, 0), (6, 61, 0), (7, 63, 0))
RIGHT = ((1, 51, -1.134464), (2, 54, 1.308997), (3, 56, .52359878),
         (4, 58, 1.57079633), (5, 60, 0), (6, 62, 0), (7, 64, 0))
STOWED_WRISTS = np.array([[.15, .29, 1.12], [.15, -.29, 1.12]])


def transform(position, quaternion):
    out = np.eye(4)
    out[:3, :3] = Rotation.from_quat(quaternion).as_matrix()
    out[:3, 3] = position
    return out


# Joint transforms are read from the published Galbot URDF-equivalent USD.
JOINTS = {
    name: (transform(*values[0]), np.linalg.inv(transform(*values[1])))
    for name, values in json.loads(Path(__file__).with_name("galbot_kinematics.json").read_text()).items()
}
HEAD_MOUNT = transform(
    (.082781626, -.053015078, .031427263), (-.094725615, .702703943, .094480690, .698790116)
)
RIGHT_CAMERA_ROTATION = Rotation.from_quat(
    (.592135017, -.586028699, .383971457, -.398136165)
).as_matrix()


def chain(joints, links, name, start=None):
    out = np.eye(4) if start is None else start.copy()
    for number, index, reference in links:
        parent, child = JOINTS[f"{name}_joint{number}"]
        turn = np.eye(4)
        turn[:3, :3] = Rotation.from_rotvec([0, 0, joints[index] + reference]).as_matrix()
        out = out @ parent @ turn @ child
    return out


def robot_frames(obs):
    joints = obs["joint_pos"]
    torso = chain(joints, LEGS, "leg")
    head = chain(joints, HEAD, "head", torso) @ HEAD_MOUNT
    left = chain(joints, LEFT, "left_arm", torso)
    right = chain(joints, RIGHT, "right_arm", torso)
    wrists = [left, right]
    # The observation publishes the tool frame, rotated 180° about the raw
    # arm-link X axis. Use the raw-link convention for the FK comparison.
    tool_to_link = np.diag([1., -1., -1., 1.])
    roots = [transform(position, orientation) @ tool_to_link @ np.linalg.inv(wrist)
             for position, orientation, wrist in zip(obs["eef_pos"], obs["eef_quat"], wrists)]
    rotation = Rotation.from_matrix(np.stack([root[:3, :3] for root in roots])).mean().as_matrix()
    origin = np.mean([root[:3, 3] for root in roots], axis=0)
    return head, wrists, rotation, origin


@dataclass
class Panel:
    center_x: float
    endpoints: np.ndarray
    clipped: bool
    area: float


def panels(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    mask = (gray < 48).astype(np.uint8)
    mask[:165] = 0
    mask[460:] = 0
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found = []
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 900:
            continue
        (x, y), dimensions, _ = cv2.minAreaRect(contour)
        height, width = sorted(dimensions)
        if not (width > 75 and width > 2.25 * height and 190 < y < 435 and area > .56 * width * height):
            continue
        hull = cv2.convexHull(contour)
        perimeter = cv2.arcLength(hull, True)
        for epsilon in (.012, .018, .025, .032, .04, .05):
            quad = cv2.approxPolyDP(hull, epsilon * perimeter, True).reshape(-1, 2)
            if len(quad) != 4:
                continue
            pts = quad[np.argsort(quad[:, 0])]
            top = np.array([pts[:2][pts[:2, 1].argmin()], pts[2:][pts[2:, 1].argmin()]])
            clipped = pts[:, 0].min() < 6 or pts[:, 0].max() > 634 or pts[:, 1].max() > 453
            if top[1, 0] - top[0, 0] >= 55:
                found.append(Panel(float(x), top, bool(clipped), area))
            break
    return sorted(found, key=lambda panel: panel.area, reverse=True)


def front_pose(camera, panel):
    if panel.clipped:
        return None
    pixels = np.c_[panel.endpoints, np.ones(2)]
    rays = (camera[:3, :3] @ np.linalg.solve(HEAD_INTRINSICS, pixels.T)).T
    if np.max(rays[:, 2]) >= -.10:
        return None
    rays /= -rays[:, 2:]
    # Effective visible dark edge width measured on the released geometry.
    points = camera[:3, 3] + rays * (.475 / np.linalg.norm(rays[1] - rays[0]))
    across = (points[1] - points[0]) / .475
    forward = np.array([-across[1], across[0], 0.0])
    if forward[0] < 0:
        forward = -forward
    toward_robot = points.mean(0) + .055 * across
    if not (.95 <= toward_robot[2] <= 1.19 and np.linalg.norm(toward_robot[:2]) < 1.7):
        return None
    return toward_robot, forward


def unit_xy(vector):
    result = np.array([vector[0], vector[1], 0.0])
    return result / max(np.linalg.norm(result), 1e-7)


def bound(vector, limit):
    return vector * min(1.0, limit / max(np.linalg.norm(vector), 1e-7))


def underside_fraction(rgb):
    """Estimate visible dark lid underside above the gripper in a wrist view."""
    height, width = rgb.shape[:2]
    roi = rgb[:int(.60 * height), int(.18 * width):int(.82 * width)]
    return float((roi.max(axis=2) < 80).mean())


class Opener:
    approach_clearance = None
    def __init__(self, robust_align=False):
        self.robust_align = robust_align
        self.phase = "align"
        self.ticks = 0
        self.phase_age = 0
        self.front = None
        self.forward = None
        self.horizontal_hint = 0.0
        self.good_frames = 0
        self.ready_frames = 0
        self.commanded = None
        self.commanded_rotations = None
        self.hold_rotations = None
        self.lift_progress = 0.0
        self.failures = 0
        self.turning = False
        self.brace_lost_frames = 0
        self.initial_forward = None
        self.recovery_origin = None
        self.recovery_ticks = 0
        self.centered_estimates = deque(maxlen=9)

    def change(self, phase):
        self.phase = phase
        self.phase_age = 0
        self.ready_frames = 0
        print(f"lid policy step {self.ticks}: {phase}", flush=True)

    def observe_front(self, obs, camera, orientation, origin):
        for panel in panels(obs["first_person_camera_rgb"]):
            self.horizontal_hint = np.clip((320 - panel.center_x) / 240, -.3, .3)
            fit = front_pose(camera, panel)
            if fit is None:
                continue
            center, direction = fit
            center = orientation @ center + origin
            direction = unit_xy(orientation @ direction)
            if self.front is not None and (np.linalg.norm(center - self.front) > .16
                                           or direction @ self.forward < .83):
                continue
            if self.front is None:
                self.front, self.forward = center, direction
            else:
                self.front = .88 * self.front + .12 * center
                self.forward = unit_xy(.88 * self.forward + .12 * direction)
            if self.robust_align and abs(panel.center_x - 320) < 65:
                self.centered_estimates.append(center)
                if len(self.centered_estimates) >= 5:
                    self.front = .4 * self.front + .6 * np.median(self.centered_estimates, axis=0)
            self.good_frames += 1
            return

    def step(self, obs):
        self.ticks += 1
        self.phase_age += 1
        camera, arms, orientation, origin = robot_frames(obs)
        wrists = np.stack([arm[:3, 3] for arm in arms])
        if self.commanded is None:
            self.commanded = wrists.copy()
            self.hold_rotations = [arm[:3, :3] for arm in arms]
            self.commanded_rotations = self.hold_rotations.copy()
            self.initial_forward = unit_xy(orientation[:, 0])

        out = np.zeros(19, dtype=np.float32)
        out[14:16] = 1
        targets = self.commanded.copy()
        rotations = self.hold_rotations
        # Refine the clipped, oblique initial estimate once the camera is
        # square to the fixture. Freeze the target when the hands enter view.
        if self.phase in ("align", "dock"):
            self.observe_front(obs, camera, orientation, origin)
        if self.phase == "align" and self.front is None:
            # Move out and across before advancing on a clipped target.
            targets = STOWED_WRISTS
            out[16:19] = (-.12, self.horizontal_hint or .18, 0)
            if self.robust_align and self.phase_age > 135:
                out[16:19] = self.reacquire(orientation, origin)
            elif self.phase_age > 240:
                out[16:19] = (-.08, .12, .06)
        else:
            targets, rotations, base, grip = self.manipulate(obs, orientation, origin, wrists)
            out[16:19] = base
            out[14:16] = grip
        if self.phase == "align" and self.ticks < 45:
            out[16:19] = 0

        if self.approach_clearance is not None and self.phase in ("align", "dock"):
            targets = np.array(targets, copy=True)
            targets[0, 2] = max(targets[0, 2], self.approach_clearance)
            if wrists[0, 2] < self.approach_clearance - .035:
                # Lift the left wrist in place before sweeping it across the tray.
                targets[0, :2] = wrists[0, :2]
                out[16:19] = 0

        for i, start in enumerate((0, 7)):
            self.commanded[i] += bound(targets[i] - self.commanded[i], self.wrist_speed(i) * DT)
            current = self.commanded_rotations[i]
            angular_step = Rotation.from_matrix(current.T @ rotations[i]).as_rotvec()
            self.commanded_rotations[i] = current @ Rotation.from_rotvec(bound(angular_step, 1.55 * DT)).as_matrix()
            out[start:start + 3] = self.commanded[i]
            out[start + 3:start + 7] = Rotation.from_matrix(self.commanded_rotations[i]).as_quat()
        if not np.isfinite(out).all():
            raise ValueError("Non-finite chamber command")
        return out

    def wrist_speed(self, arm):
        return .36

    def reacquire(self, orientation, origin):
        if self.recovery_origin is None:
            self.recovery_origin = origin.copy()
            print(f"lid policy step {self.ticks}: backing away to reacquire the panel", flush=True)
        self.recovery_ticks += 1
        forward = self.initial_forward
        toward_heading = orientation.T @ forward
        heading_error = np.arctan2(toward_heading[1], toward_heading[0])
        backed_off = float((self.recovery_origin - origin) @ forward)
        left = np.array([-forward[1], forward[0], 0.0])
        yaw = np.clip(2.3 * heading_error, -.65, .65)
        if backed_off < .20 and self.recovery_ticks < 95:
            velocity = -.20 * forward
        elif abs(heading_error) > .16:
            velocity = np.zeros(3)
        else:
            velocity = np.copysign(.16, self.horizontal_hint or 1) * left
        return np.r_[(orientation.T @ velocity)[:2], yaw]

    def manipulate(self, obs, orientation, origin, wrists):
        forward = self.forward
        right = np.array([forward[1], -forward[0], 0.0])
        frame = np.stack([right, forward, [0, 0, 1.0]], axis=1)
        phase = self.phase
        views = np.array([underside_fraction(obs[name]) for name in ("left_hand_camera_rgb", "right_hand_camera_rgb")])
        distance = .56 if phase == "align" else .40 - .21 * self.lift_progress**2
        root_target = self.front - distance * forward
        error = orientation.T @ (root_target - origin)
        heading = orientation.T @ forward
        yaw_error = np.arctan2(heading[1], heading[0])
        distance_error = np.linalg.norm(error[:2])
        if phase == "align":
            # Complete translation first. The short in-place turn prevents
            # the heading controller from fighting lateral wheel slip.
            self.turning = distance_error < (.20 if self.turning else .095)
            velocity = np.zeros(2) if self.turning else bound(1.5 * error[:2], .27)
            yaw = 0.0
            if self.turning and abs(yaw_error) > .085:
                yaw = np.copysign(np.clip(3.5 * abs(yaw_error), .40, 1.25), yaw_error)
            base = np.r_[velocity, yaw]
        else:
            base = np.r_[bound(1.25 * error[:2], .16), np.clip(2.2 * yaw_error, -.48, .48)]
        if phase == "align":
            if self.ticks % 100 == 0:
                print(f"alignment {self.ticks}: position error {np.linalg.norm(error[:2]):.3f} m, "
                      f"heading error {np.degrees(yaw_error):.1f} deg", flush=True)
            aligned = self.good_frames >= 8 and distance_error < .125 and abs(yaw_error) < .16
            self.ready_frames = self.ready_frames + 1 if aligned else 0
            if self.ready_frames >= 8:
                print(f"front estimate at arm start: {np.round(self.front, 3).tolist()}", flush=True)
                self.change("dock")
            return STOWED_WRISTS, self.hold_rotations, base, (1, 1)
        if phase == "dock":
            if distance_error < .055 and abs(yaw_error) < .20:
                self.change("preposition")
            return STOWED_WRISTS, self.hold_rotations, base, (1, 1)
        # The left finger hooks under the handle. The right finger braces
        # farther back on the underside, reducing the span the arms must track.
        hinge = np.array([0., .709, .059])
        contact = np.array([[-.236, .065, .112], [.228, .124, .045]])
        lead_progress = min(self.phase_age * DT / 4.5, .23) if phase == "lead" else 0.
        curve = max(self.lift_progress, lead_progress)
        angles = np.array([.92 * curve, .92 * curve])
        contact_frame = np.stack([
            hinge + Rotation.from_rotvec([-angle, 0, 0]).apply(pad - hinge)
            for angle, pad in zip(angles, contact)
        ])
        # Fit the tool direction to the reachable poses in the reference
        # openings while computing pad positions directly from the lid model.
        left_pitch = np.clip(curve / .5, 0, 1)
        left_pose = np.array([-.45, .75, .38, -.28]) * (1-left_pitch) + np.array([-.45,.88,.12,-.03]) * left_pitch
        right_pose = [-.84, .49, -.08, .21]
        tool_rotations = Rotation.from_quat([left_pose, right_pose])
        pad_offset = []
        for tool in tool_rotations:
            pads = tool.apply([[-.255,.067,0],[-.255,-.067,0]])
            pad_offset.append(pads[pads[:, 2].argmin()])
        wrist = contact_frame - np.array(pad_offset)
        if phase == "preposition":
            wrist[:, 1] -= .115
            wrist[:, 2] -= .042
        elif phase == "lead":
            wrist[1, 1] -= .13
            wrist[1, 2] -= .030
        elif phase in ("brace", "lift"):
            # Apply a small forward correction to the side whose camera
            # loses the underside while the opposite wrist still sees it.
            correction = (views < .12) & (views[::-1] > .26)
            wrist[:,1] += correction * .019
            wrist[:,2] -= correction * .009
        expected = self.front + wrist @ frame.T
        targets = (expected - origin) @ orientation
        rotations = [orientation.T @ frame @ pose for pose in tool_rotations.as_matrix()]
        error_by_arm = np.linalg.norm(targets - wrists, axis=1)
        grip = (1, 1)
        if phase == "preposition" and (np.max(error_by_arm) < .045 or self.phase_age >= 150):
            self.change("lead")
        elif phase == "lead" and self.phase_age >= 62:
            self.lift_progress = lead_progress
            self.change("brace")
        elif phase == "brace":
            visible = np.std(obs["left_hand_camera_rgb"]) > 15 and np.std(obs["right_hand_camera_rgb"]) > 15
            ready = visible and np.max(error_by_arm) < .145
            self.ready_frames = self.ready_frames + 1 if ready else 0
            if self.ready_frames >= 8 or self.phase_age >= 110:
                self.change("lift")
        elif phase == "lift":
            strength = (1.0 if views.min() >= .12 else .65)
            if np.max(error_by_arm) < .17:
                self.lift_progress = min(1.0, self.lift_progress + DT * strength / 2.1)
                self.brace_lost_frames = 0
            else:
                self.brace_lost_frames += 1
                if self.brace_lost_frames >= 100 and self.failures == 0 and self.lift_progress < .12:
                    self.failures += 1
                    self.lift_progress = 0.0
                    self.brace_lost_frames = 0
                    self.change("preposition")
            if self.lift_progress >= 1.0:
                self.change("hold")
        return targets, rotations, base, grip


def locate_disk(rgb, camera, estimate, frame):
    """Fit the projected disk edge near the chamber-relative starting estimate."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    offsets = np.arange(-3, 4) * .012
    x, y = np.meshgrid(offsets, offsets)
    candidates = estimate + np.stack([x.ravel(), y.ravel()], axis=1) @ frame[:, :2].T
    angles = np.arange(24) * (2 * np.pi / 24)
    circle = np.c_[np.cos(angles), np.sin(angles)] @ frame[:, :2].T
    rings = candidates[:, None, None, :] + np.array([.128, .172])[None, :, None, None] * circle
    points = (rings - camera[:3, 3]) @ camera[:3, :3]
    projected = points @ HEAD_INTRINSICS.T
    pixels = projected[..., :2] / np.maximum(projected[..., 2:], .01)
    uv = np.rint(pixels).astype(int)
    height, width = gray.shape
    valid = (points[..., 2] > .1) & (uv[..., 0] >= 0) & (uv[..., 0] < width)
    valid &= (uv[..., 1] >= 0) & (uv[..., 1] < height)
    colors = gray[uv[..., 1].clip(0, height - 1), uv[..., 0].clip(0, width - 1)]
    contrast = np.where(valid.all(axis=1), colors[:, 0] - colors[:, 1], 0)
    score = np.median(contrast, axis=1) - 50 * np.hypot(x.ravel(), y.ravel())
    best = int(score.argmax())
    return candidates[best] if score[best] >= 9 else None


def tab_edge(rgb):
    """Find the high-contrast, nearly vertical edge of the disk tab."""
    gray = cv2.cvtColor(rgb[84:158, 30:185], cv2.COLOR_RGB2GRAY)
    blur = cv2.GaussianBlur(gray, (3, 3), .7)
    lines = cv2.HoughLinesP(cv2.Canny(blur, 30, 100), 1, np.pi / 180, 12,
                           minLineLength=18, maxLineGap=6)
    if lines is None:
        return None
    best = None
    best_score = 0
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if y2 < y1:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if y1 > 27 or y2 - y1 < 19 or abs(x2 - x1) * 2 > y2 - y1:
            continue
        if min(x1, x2) < 4 or max(x1, x2) >= gray.shape[1] - 4:
            continue
        rows = np.arange(y1, y2 + 1)
        columns = np.rint(np.linspace(x1, x2, len(rows))).astype(int)
        contrast = np.median(blur[rows, columns - 3].astype(float) - blur[rows, columns + 3])
        if contrast >= 40 and contrast * len(rows) > best_score:
            best_score = contrast * len(rows)
            best = (30 + (x1 + x2) / 2, np.arctan2(x2 - x1, y2 - y1))
    return best


class Extractor(Opener):
    """Keep the left hand at the lid and grasp the disk with the right hand."""

    # Right arm-link targets in metres from the disk center, with XYZW
    # orientations in the chamber frame, fitted to the organizer's replay.
    poses = {
        "clear": ((.37, -.17, .35), (.884, -.428, .063, -.176)),
        "above": ((.30, .015, .43), (.925, -.288, .165, -.185)),
        "align_disk": ((.22, .015, .34), (.845, .032, .529, .069)),
        "grasp": ((.195, .015, .232), (.765, -.138, .578, .249)),
        "test_lift": ((.214, -.009, .326), (.825, -.137, .510, .200)),
        "lift_disk": ((.255, -.04, .452), (.934, -.192, .299, .039)),
        "withdraw": ((.29, -.66, .455), (.908, -.334, .249, .038)),
    }
    tab_center = 92
    tab_tolerance = 12
    tab_samples_required = 1
    retry_drop = .012
    align_tab_angle = False
    retry_heights = None

    def __init__(self, robust_align=False):
        super().__init__(robust_align)
        self.disk_estimates = deque(maxlen=7)
        self.disk = None
        self.left_support = None
        self.grasp_attempt = 0
        self.last_grasp_position = None
        self.grasp_correction = np.zeros(3)
        self.last_tab_error = None
        self.aligned_tab_samples = 0
        self.grasp_roll = 0.

    def manipulate(self, obs, orientation, origin, wrists):
        if self.phase == "hold" and self.phase_age >= 70:
            self.left_support = (origin + orientation @ self.commanded[0],
                                 orientation @ self.commanded_rotations[0])
            self.change("clear")
        if self.left_support is None:
            return super().manipulate(obs, orientation, origin, wrists)

        phase = self.phase
        right = np.array([self.forward[1], -self.forward[0], 0.])
        frame = np.stack([right, self.forward, [0., 0., 1.]], axis=1)
        estimate = self.front + frame @ np.array([0., .363, -.101])
        if phase in ("clear", "dock_for_disk") and self.ticks % 8 == 0:
            camera = (chain(obs["joint_pos"], HEAD, "head", chain(obs["joint_pos"], LEGS, "leg"))
                      @ HEAD_MOUNT)
            camera[:3, :3] = orientation @ camera[:3, :3]
            camera[:3, 3] = origin + orientation @ camera[:3, 3]
            detected = locate_disk(obs["first_person_camera_rgb"], camera, estimate, frame)
            if detected is not None:
                self.disk_estimates.append(detected)
        if self.disk is None:
            disk = np.median(self.disk_estimates, axis=0) if self.disk_estimates else estimate
        else:
            disk = self.disk

        docking = phase in ("dock_for_disk", "above", "align_disk", "grasp", "close_disk",
                            "test_lift", "lift_disk", "withdraw", "disk_held")
        base = np.zeros(3)
        if docking:
            distance = -.83 if phase in ("withdraw", "disk_held") else -.503
            offset = frame @ np.array([.177, distance, 0.])
            error = orientation.T @ (disk + offset - origin)
            heading = orientation.T @ (frame @ np.array([-.26, .966, 0.]))
            yaw_error = np.arctan2(heading[1], heading[0])
            base = np.r_[bound(1.65 * error[:2], .25), np.clip(2.5 * yaw_error, -.60, .60)]

        pose = {"dock_for_disk": "clear", "close_disk": "grasp", "disk_held": "withdraw",
                "grasp_failed": "above"}.get(phase, phase)
        offset, quaternion = self.poses[pose]
        retry_offset = np.array([0., 0., 0.])
        if pose in ("align_disk", "grasp", "test_lift", "lift_disk"):
            height = (-self.retry_drop * self.grasp_attempt if self.retry_heights is None
                      else self.retry_heights[self.grasp_attempt])
            retry_offset[2] = height
        right_target = disk + frame @ (np.array(offset) + retry_offset)
        if pose != "clear":
            right_target += self.grasp_correction
        left_target, left_rotation = self.left_support
        if phase in ("withdraw", "disk_held"):
            left_target = origin + orientation @ STOWED_WRISTS[0]
        targets = (np.stack([left_target, right_target]) - origin) @ orientation
        rotations = [orientation.T @ left_rotation,
                     orientation.T @ frame @ Rotation.from_quat(quaternion).as_matrix()]
        if pose in ("align_disk", "grasp", "test_lift", "lift_disk", "withdraw"):
            rotations[1] = rotations[1] @ Rotation.from_rotvec(
                self.grasp_roll * RIGHT_CAMERA_ROTATION[:, 2]
            ).as_matrix()
        error_right = np.linalg.norm(targets[1] - wrists[1])
        if phase == "grasp" and self.phase_age >= 24 and error_right < .045 and self.phase_age % 8 == 0:
            edge = tab_edge(obs["right_hand_camera_rgb"])
            if edge is not None:
                tab_x, tab_angle = edge
                self.last_tab_error = tab_x - self.tab_center
                angle_error = tab_angle + np.deg2rad(2)
                angle_aligned = not self.align_tab_angle or abs(angle_error) <= np.deg2rad(7)
                if not angle_aligned:
                    self.grasp_roll = np.clip(self.grasp_roll - .2 * angle_error, -.35, .35)
                if abs(self.last_tab_error) > self.tab_tolerance:
                    wrist = Rotation.from_quat(obs["eef_quat"][1]).as_matrix() @ np.diag([1., -1., -1.])
                    direction = unit_xy(wrist @ RIGHT_CAMERA_ROTATION[:, 0])
                    gain, limit = (.00075, .012) if getattr(self, "release_style", "") == "organizer-contact" else (.00048, .009)
                    correction = direction * np.clip(gain * self.last_tab_error, -limit, limit)
                    self.grasp_correction = bound(self.grasp_correction + correction, .052)
                if abs(self.last_tab_error) <= self.tab_tolerance and angle_aligned:
                    self.aligned_tab_samples += 1
                else:
                    self.aligned_tab_samples = 0
            else:
                self.aligned_tab_samples = 0
        if phase == "clear" and (error_right < .035 or self.phase_age >= 90):
            self.change("dock_for_disk")
        elif phase == "dock_for_disk" and (np.linalg.norm(error[:2]) < .025 and abs(yaw_error) < .07
                                         or self.phase_age >= 180):
            self.disk = disk.copy()
            self.change("above")
        elif phase == "above" and (error_right < .04 or self.phase_age >= 85):
            self.change("align_disk")
        elif phase == "align_disk" and (error_right < .04 or self.phase_age >= 75):
            self.last_tab_error = None
            self.aligned_tab_samples = 0
            self.change("grasp")
        elif phase == "grasp" and error_right < .045 and (
            self.phase_age >= 32 and self.aligned_tab_samples >= self.tab_samples_required
            or not self.align_tab_angle and self.phase_age >= 64 and self.last_tab_error is None
        ):
            self.change("close_disk")
        elif phase == "grasp" and self.phase_age >= (140 if self.align_tab_angle else 95):
            if self.align_tab_angle:
                self.retry_grasp()
            else:
                self.change("close_disk")
        elif phase == "close_disk" and self.phase_age >= 26:
            print(f"Grasp {self.grasp_attempt + 1}: wrist error {error_right:.3f} m, "
                  f"finger {obs['gripper_pos'][1]:.3f} rad, tab error {self.last_tab_error}", flush=True)
            if 1.1 <= obs["gripper_pos"][1] <= 1.68:
                self.last_grasp_position = obs["gripper_pos"][1]
                self.change("test_lift")
            else:
                self.retry_grasp()
        elif phase == "test_lift" and self.phase_age >= 30:
            if obs["gripper_pos"][1] < 1.69 and obs["gripper_pos"][1] < self.last_grasp_position + .14:
                self.change("lift_disk")
            else:
                self.retry_grasp()
        elif phase == "lift_disk" and self.phase_age >= 44:
            self.change("withdraw")
        elif phase == "withdraw" and self.phase_age >= 108:
            self.change("disk_held")

        closed = phase in ("close_disk", "test_lift", "lift_disk", "withdraw", "disk_held")
        return targets, rotations, base, (1, -1 if closed else 1)

    def retry_grasp(self):
        if self.grasp_attempt >= 2:
            self.change("grasp_failed")
            return
        self.grasp_attempt += 1
        self.change("above" if self.align_tab_angle else "align_disk")


def estimate_open_lid(rgb, camera, hinge, frame, *, allow_image_offset=False):
    """Estimate the hinge angle from both side edges, even if the top is clipped."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (5, 5), .9).astype(np.float32)
    # Include the partially closed poses seen after a failed release, so the
    # fit can prefer their edges over incidental contrast at the upright pose.
    angles = np.arange(18, 92, 2)
    radial = np.linspace(-.09, -.64, 24)
    edges = np.stack([np.c_[np.full(24, x), radial, np.full(24, .017)] for x in (-.35, .35)])
    rot = Rotation.from_rotvec(np.c_[-np.deg2rad(angles), np.zeros((len(angles), 2))]).as_matrix()
    world = hinge + edges[None] @ np.swapaxes(rot, 1, 2)[:, None] @ frame.T
    points = (world - camera[:3, 3]) @ camera[:3, :3]
    projection = points @ HEAD_INTRINSICS.T
    uv = np.rint(projection[..., :2] / np.maximum(projection[..., 2:], .01)).astype(int)
    x, y = uv[..., 0], uv[..., 1]
    height, width = gray.shape
    valid = (points[..., 2] > .1) & (x >= 10) & (x < width - 10) & (y >= 8) & (y < height - 8)
    x = x.clip(10, width - 11)
    y = y.clip(8, height - 9)
    direction = np.array([-1, 1])[None, :, None]
    outside = np.mean([gray[y, x + offset * direction] for offset in (3, 6, 9)], axis=0)
    inside = np.mean([gray[y, x - offset * direction] for offset in (3, 6, 9)], axis=0)
    if allow_image_offset:
        # A small projection error in the estimated hinge moves both edges.
        # Select one common image offset for the pair, preserving lid geometry.
        offsets = (0, -6, 6, -12, 12, -18, 18)
        edge_scores = []
        for offset in offsets:
            shifted = (x + offset).clip(10, width - 11)
            outer = np.mean([gray[y, shifted + sample * direction] for sample in (3, 6, 9)], axis=0)
            inner = np.mean([gray[y, shifted - sample * direction] for sample in (3, 6, 9)], axis=0)
            edge_scores.append(np.median(np.where(valid, outer - inner, 0), axis=2))
        edge_scores = np.asarray(edge_scores)
        best_offsets = edge_scores.min(axis=2).argmax(axis=0)
        contrast = edge_scores[best_offsets, np.arange(len(angles))]
    else:
        contrast = np.median(np.where(valid, outside - inside, 0), axis=2)
    score = contrast.mean(axis=1)
    # The front edge of a fallen lid can mimic two sides of an upright one.
    # Score the projected top edge as a third independent feature when visible.
    top = np.c_[np.linspace(-.27, .27, 21), np.full(21, -.697), np.full(21, .017)]
    top_world = hinge + top @ np.swapaxes(rot, 1, 2) @ frame.T
    top_view = (top_world - camera[:3, 3]) @ camera[:3, :3]
    top_pixels = top_view @ HEAD_INTRINSICS.T
    top_uv = np.rint(top_pixels[..., :2] / np.maximum(top_pixels[..., 2:], .01)).astype(int)
    tx, ty = top_uv[..., 0], top_uv[..., 1]
    top_valid = (top_view[..., 2] > .1) & (tx >= 0) & (tx < width) & (ty >= 10) & (ty < height - 12)
    tx, ty = tx.clip(0, width - 1), ty.clip(10, height - 13)
    top_contrast = gray[ty - 7, tx] - gray[ty + 11, tx]
    top_score = np.median(np.where(top_valid, top_contrast, 0), axis=1)
    both_sides = contrast.min(axis=1) >= 12
    side_and_top = (contrast.max(axis=1) >= 20) & (contrast.min(axis=1) >= 0) & (top_score >= 15)
    supported = both_sides | side_and_top
    if not supported.any():
        return None
    score = np.where(supported, score + .65 * top_score, -np.inf)
    index = int(score.argmax())
    return int(angles[index])


class ParkedExtractor(Extractor):
    """Push the lid to the hinge stop, then verify it with both wrists clear."""

    # Keep the folded arm behind the front rim when docking for the wafer.
    approach_clearance = 1.27
    parked_angle_minimum = 82
    left_stow = np.array([STOWED_WRISTS[0, 0], STOWED_WRISTS[0, 1], approach_clearance])
    tab_center = 87
    tab_tolerance = 5
    tab_samples_required = 3
    retry_drop = .004
    align_tab_angle = True
    # Chamber-relative arc for the left wrist. The right wrist mirrors it.
    push_path = (
        (-.215, -.496, .419),
        (-.215, -.374, .372),
        (-.215, -.289, .356),
        (-.215, -.045, .365),
    )
    push_start_rotation = np.array([-.62, .73, .23, .16])
    push_end_rotation = np.array([-.68, .73, .04, -.06])
    retreat_rotation = np.array([-.597, .758, .188, .186])
    release_path = (
        (-.146, -.259, .390),
        (-.147, -.265, .404),
        (-.161, -.383, .444),
        (-.185, -.575, .473),
        (-.193, -.765, .456),
        (-.222, -.869, .385),
    )
    # Lift first to clear the fingers before any retreat along the lid.
    left_clearance = .12
    release_style = "vertical"
    left_release_ticks = (0, 10, 20, 33, 47, 62, 74, 92)
    left_release_path = (
        (0., 0., 0.), (-.008, -.041, .017), (-.014, -.118, .040),
        (-.026, -.210, .058), (-.038, -.310, .069),
        (-.044, -.418, .066), (-.046, -.500, .052), (-.074, -.604, -.019),
    )
    park_phases = ("seat_lid_hand", "push_lid_to_stop", "release_lid", "verify_parked_lid", "park_failed")

    def __init__(self, robust_align=False):
        super().__init__(robust_align)
        self.original_brace = None
        self.release_offsets = None
        self.left_release_origin = None
        self.left_release_rotation = None
        self.left_clear_tick = None
        self.release_wrists = None
        self.release_rotations = None
        self.paired_lift_complete = False
        self.lid_parked = False
        self.open_view_angles = deque(maxlen=6)
        self.stop_view_angles = deque(maxlen=6)
        self.falling_views = 0

    def chamber_frame(self):
        right = np.array([self.forward[1], -self.forward[0], 0.])
        frame = np.stack([right, self.forward, [0., 0., 1.]], axis=1)
        return self.front + frame @ [0., .716, .063], frame

    def wrist_speed(self, arm):
        return .62 if self.phase == "release_lid" else super().wrist_speed(arm)

    def lid_angle(self, obs, orientation, origin, hinge, frame):
        camera = chain(obs["joint_pos"], HEAD, "head", chain(obs["joint_pos"], LEGS, "leg")) @ HEAD_MOUNT
        camera[:3, :3] = orientation @ camera[:3, :3]
        camera[:3, 3] = origin + orientation @ camera[:3, 3]
        allow_offset = self.release_style == "organizer-contact" and (
            self.phase == "verify_parked_lid" or self.lid_parked
        )
        return estimate_open_lid(obs["first_person_camera_rgb"], camera, hinge, frame,
                                 allow_image_offset=allow_offset)

    def manipulate(self, obs, orientation, origin, wrists):
        if self.phase == "park_failed":
            return self.commanded, self.commanded_rotations, np.zeros(3), obs["actions"][14:16]
        if self.lid_parked:
            if self.ticks % 8 == 0:
                angle = self.lid_angle(obs, orientation, origin, *self.chamber_frame())
                self.falling_views = self.falling_views + 1 if angle is not None and angle < 76 else 0
                if self.falling_views >= 3:
                    print(f"Lid no longer upright during extraction: {angle} degrees", flush=True)
                    self.change("park_failed")
                    return self.commanded, self.commanded_rotations, np.zeros(3), obs["actions"][14:16]
            # Reuse Run 31's extraction while the left arm stays stowed in
            # the robot frame throughout the approach, grasp, and retreat.
            self.left_support = (origin + orientation @ self.left_stow,
                                 orientation @ self.hold_rotations[0])
            targets, rotations, base, grip = super().manipulate(obs, orientation, origin, wrists)
            targets[0] = self.left_stow
            return targets, rotations, base, grip
        if self.phase == "hold" and self.phase_age >= 70:
            self.original_brace = (origin + orientation @ self.commanded[1],
                                   orientation @ self.commanded_rotations[1])
            self.change("seat_lid_hand")
        if self.phase not in self.park_phases:
            return super().manipulate(obs, orientation, origin, wrists)

        phase = self.phase
        hinge, frame = self.chamber_frame()
        progress = np.clip((self.phase_age - 45) / 128, 0., 1.) if phase == "push_lid_to_stop" else 0.
        position = np.array([np.interp(progress, [0., .34, .67, 1.], axis)
                             for axis in np.asarray(self.push_path).T])
        quaternion = self.push_start_rotation * (1 - progress) + self.push_end_rotation * progress
        left = hinge + frame @ position
        left_rotation = frame @ Rotation.from_quat(quaternion).as_matrix()
        right_wrist, right_rotation = self.original_brace
        side_mirror = np.diag([-1., 1., 1.])
        tool_mirror = np.diag([1., -1., 1.])
        base = np.zeros(3)
        heading = orientation.T @ self.forward
        yaw_error = np.arctan2(heading[1], heading[0])
        if phase == "push_lid_to_stop":
            # Extend in the opening direction only after completing the arc.
            # Slow the last few centimetres so the lid settles at the stop.
            extra_reach = .07 * np.clip((self.phase_age - 173) / 80, 0., 1.)
            left += extra_reach * self.forward
            seat = np.clip(self.phase_age / 45, 0., 1.)
            right_target = hinge + frame @ side_mirror @ position + extra_reach * self.forward
            right_wrist = (1 - seat) * right_wrist + seat * right_target
            mirrored_rotation = frame @ side_mirror @ frame.T @ left_rotation @ tool_mirror
            delta = Rotation.from_matrix(right_rotation.T @ mirrored_rotation).as_rotvec()
            right_rotation = right_rotation @ Rotation.from_rotvec(seat * delta).as_matrix()
            desired = hinge + frame @ [0., -.855, 0.]
            error = orientation.T @ (desired - origin)
            base[:2] = bound(1.6 * error[:2], .15)
            base[2] = np.clip(2.1 * yaw_error, -.45, .45)
            if self.release_style == "organizer-contact":
                # Organizer frames 450, 475, 485 and 495, relative to the hinge.
                contact_path = np.array([[-.162, -.462, .419], [-.155, -.312, .407],
                                         [-.153, -.278, .394], [-.148, -.258, .388]])
                left = hinge + frame @ np.array([
                    np.interp(progress, [0., .45, .73, 1.], axis) for axis in contact_path.T
                ])
                start = np.array([-.6524, .7128, .2238, .127])
                stop = np.array([-.6901, .7101, .1369, .0279])
                left_rotation = frame @ Rotation.from_quat((1 - progress) * start + progress * stop).as_matrix()
                right_wrist = hinge + frame @ [.412, -.604, .14]
                right_rotation = frame @ Rotation.from_quat([.7434, -.6646, .0683, -.0299]).as_matrix()
        elif phase in ("release_lid", "verify_parked_lid"):
            desired = hinge + frame @ [.04, -1.21, 0.]
            error = orientation.T @ (desired - origin)
            retreat_age = self.phase_age
            if phase != "release_lid" or self.left_clear_tick is not None:
                gain, limit = (3.4, .52) if phase == "release_lid" else (1.7, .24)
                base[:2] = bound(gain * error[:2], limit)
                base[2] = np.clip(2.1 * yaw_error, -.45, .45)
            left = origin + orientation @ self.left_stow
            left_rotation, right_rotation = (orientation @ rot for rot in self.hold_rotations)
            right_wrist = hinge + frame @ [.43, -.94, .20]
            right_rotation = frame @ Rotation.from_quat([.74, -.67, .07, -.03]).as_matrix()
            paired_release = self.release_style in ("paired", "paired-lift", "organizer-contact")
            if phase == "release_lid" and paired_release and self.left_clear_tick is None:
                # Break contact together while the chassis is stationary.
                # Keep the finger orientation fixed so it cannot hook the lid.
                actual = origin + wrists @ orientation.T
                lift_first = self.release_style == "paired-lift"
                if lift_first and np.min(actual[:, 2] - self.release_wrists[:, 2]) >= .055:
                    self.paired_lift_complete = True
                retract = not lift_first or self.paired_lift_complete
                lift = .09 if lift_first else .045
                left, right_wrist = self.release_wrists - (.20 if retract else 0.) * self.forward + [0., 0., lift]
                left_rotation, right_rotation = self.release_rotations
                distance = (self.release_wrists - actual) @ self.forward
                if retract and distance.min() >= .14:
                    self.left_clear_tick = retreat_age
                    print(f"Both wrists retracted from the lid at step {self.ticks}", flush=True)
            elif phase == "release_lid" and not paired_release and (self.left_clear_tick is None
                                            or retreat_age <= self.left_clear_tick + 100):
                # Clear the right wrist before retracting the left.
                sample_ticks = (0, 12, 24, 36, 48, 62)
                retreat = np.array([
                    np.interp(retreat_age, sample_ticks, axis)
                    for axis in np.asarray(self.release_path).T
                ])
                offset_weight = 1 - np.clip(retreat_age / 75, 0., 1.)
                right_wrist = hinge + frame @ side_mirror @ retreat + offset_weight * self.release_offsets[1]
                turn = np.clip((retreat_age - 36) / 60, 0., 1.)
                rotation = (1 - turn) * self.push_end_rotation + turn * self.retreat_rotation
                right_rotation = frame @ side_mirror @ Rotation.from_quat(rotation).as_matrix() @ tool_mirror
                actual_left = origin + orientation @ wrists[0]
                short_release = self.release_style != "vertical"
                required_lift = .035 if short_release else self.left_clearance - .025
                cleared_depth = (self.left_release_origin - actual_left) @ self.forward
                if (self.left_clear_tick is None and retreat_age >= 55
                        and (actual_left[2] >= self.left_release_origin[2] + required_lift
                             or short_release and cleared_depth >= .07)):
                    self.left_clear_tick = retreat_age
                    print(f"Left wrist cleared vertically at step {self.ticks}", flush=True)
                left_age = 0 if self.left_clear_tick is None else retreat_age - self.left_clear_tick
                displacement = np.array([
                    np.interp(left_age, self.left_release_ticks, axis)
                    for axis in np.asarray(self.left_release_path).T
                ])
                if retreat_age >= 55:
                    clearance = .07 if short_release else self.left_clearance
                    relief = 1 - np.clip((left_age - 45) / 47, 0., 1.)
                    displacement[2] += clearance * relief
                    if short_release:
                        displacement[1] -= .11 * relief
                        if self.release_style == "outward":
                            displacement[0] -= .07 * relief
                left = self.left_release_origin + frame @ displacement
                left_rotation = self.left_release_rotation

        targets = (np.stack([left, right_wrist]) - origin) @ orientation
        rotations = [orientation.T @ left_rotation, orientation.T @ right_rotation]
        wrist_error = np.linalg.norm(targets - wrists, axis=1)
        # At this distance the fingers cannot contact an upright lid, even
        # if an arm has not reached its exact nominal stow pose yet.
        wrist_depth = (origin + wrists @ orientation.T - hinge) @ self.forward
        hands_clear = wrist_depth.max() < -.57
        if phase == "seat_lid_hand" and (wrist_error[0] < .045 or self.phase_age >= 95):
            self.change("push_lid_to_stop")
        elif phase == "push_lid_to_stop" and self.phase_age >= 256 and self.phase_age % 8 == 0:
            angle = self.lid_angle(obs, orientation, origin, hinge, frame)
            self.stop_view_angles.append(angle if angle is not None else 0)
            stop_visible = len(self.stop_view_angles) == 6 and min(self.stop_view_angles) >= 88
            if stop_visible or self.phase_age >= 328:
                if stop_visible:
                    print(f"Lid seated at full extension: {list(self.stop_view_angles)} degrees", flush=True)
                else:
                    print("Full extension commanded. Checking lid after the wrists clear the view.", flush=True)
                retreat_starts = np.stack([self.release_path[0], side_mirror @ self.release_path[0]])
                self.release_offsets = origin + self.commanded @ orientation.T - (hinge + retreat_starts @ frame.T)
                release_start = self.commanded[0] if self.release_style == "vertical" else wrists[0]
                self.left_release_origin = origin + orientation @ release_start
                self.left_release_rotation = orientation @ self.commanded_rotations[0]
                self.release_wrists = origin + wrists @ orientation.T
                self.release_rotations = [orientation @ rot for rot in self.commanded_rotations]
                self.change("release_lid")
        elif phase == "release_lid" and self.left_clear_tick is not None and self.phase_age >= 212 and hands_clear:
            self.change("verify_parked_lid")
        elif phase == "release_lid" and self.phase_age >= 295:
            print(f"Lid release timeout: wrist_error={wrist_error.round(3).tolist()}, "
                  f"wrist_depth={wrist_depth.round(3).tolist()}, yaw_error={yaw_error:.3f}", flush=True)
            self.change("park_failed")
        elif phase == "verify_parked_lid" and self.phase_age % 8 == 0:
            angle = self.lid_angle(obs, orientation, origin, hinge, frame)
            self.open_view_angles.append(angle if angle is not None and hands_clear else 0)
            verified = len(self.open_view_angles) == 6 and min(self.open_view_angles) >= self.parked_angle_minimum
            if self.release_style == "organizer-contact" and len(self.open_view_angles) == 6:
                # Reflections can shift the fitted lid edges between frames.
                # Require four agreeing views and reject any low or missing view.
                agreeing = sum(value >= self.parked_angle_minimum for value in self.open_view_angles)
                verified = agreeing >= 4 and min(self.open_view_angles) >= self.parked_angle_minimum - 6
            if verified:
                print(f"Lid verified upright with both wrists clear: {list(self.open_view_angles)} degrees", flush=True)
                self.lid_parked = True
                self.change("dock_for_disk")
            elif self.phase_age >= 96:
                print(f"Unconfirmed parked lid: {list(self.open_view_angles)} degrees", flush=True)
                self.change("park_failed")
        return targets, rotations, base, (1, 1)


def extraction_finished(policy, observation):
    grip = np.frombuffer(observation.gripper_pos, dtype="<f4")[1]
    return policy.phase == "disk_held" and policy.phase_age >= 25 and 1.1 <= grip < 1.69


def policy_class(*, extract=False, park_lid=False, pack=False, lid_release="vertical"):
    """Build the same closed-loop policy for the gRPC client or a local rollout."""
    policy_type = ParkedExtractor if park_lid else Extractor if extract else Opener
    if park_lid and (pack or lid_release != "vertical"):
        class ConfiguredExtractor(ParkedExtractor):
            parked_angle_minimum = 76
            release_style = lid_release
            if release_style == "organizer-contact":
                tab_center = 86
                tab_tolerance = 7
                tab_samples_required = 1
                align_tab_angle = False
                retry_heights = (0., .012, -.012)
                # Tool poses measured during the organizer's approach and lift,
                # relative to the wafer center and expressed in chamber axes.
                poses = {
                    **Extractor.poses,
                    "align_disk": ((.199, -.011, .348), (.890, .095, .432, -.106)),
                    "grasp": ((.177, -.014, .234), (.934, -.041, .356, .014)),
                    "test_lift": ((.197, -.037, .307), (.963, -.088, .255, .023)),
                    "lift_disk": ((.222, -.056, .392), (.976, -.127, .176, .007)),
                }

        policy_type = ConfiguredExtractor
        if pack:
            from examples.policy_docker.packing_motion import PackingMotion

            class ParkedPacker(PackingMotion, ConfiguredExtractor):
                packing_left_stow = ParkedExtractor.left_stow

            policy_type = ParkedPacker
    return policy_type


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-steps", type=int, help="Stop after this many accepted actions for a local run")
    parser.add_argument("--robust-align", action="store_true",
                        help="Use bounded visual reacquisition and centered pose refinement")
    parser.add_argument("--extract", action="store_true", help="Continue from the lid hold to disk extraction")
    parser.add_argument("--park-lid", action="store_true", help="Verify the lid stays fully open without a supporting hand")
    parser.add_argument("--pack", action="store_true", help="Continue from hands-free opening through tray placement")
    parser.add_argument("--lid-release", choices=("vertical", "retract", "outward", "paired", "paired-lift",
                                                 "organizer-contact"),
                        default="vertical")
    args = parser.parse_args()
    if args.pack and not args.park_lid:
        parser.error("--pack requires --park-lid in this policy")
    if args.park_lid and not args.extract:
        parser.error("--park-lid requires --extract")
    policy_type = policy_class(extract=args.extract, park_lid=args.park_lid,
                               pack=args.pack, lid_release=args.lid_release)
    endpoint = os.environ["ECM27_EVAL_ENDPOINT"]
    cv2.setNumThreads(1)
    with grpc.insecure_channel(endpoint, options=[("grpc.max_receive_message_length", 64 * 1024 * 1024)]) as channel:
        grpc.channel_ready_future(channel).result(timeout=600)
        client = PolicyClient(channel)
        observation = client.get_observation(pb.Empty(), timeout=30)
        policies = [policy_type(args.robust_align) for _ in observation.observations]
        steps = count() if args.max_steps is None else range(args.max_steps)
        for step in steps:
            actions = [None] * len(policies)
            while True:
                for i, (obs, terminated, truncated) in enumerate(
                    zip(observation.observations, observation.terminated, observation.truncated)
                ):
                    if terminated or truncated:
                        policies[i] = policy_type(args.robust_align)
                        actions[i] = None
                    if actions[i] is None:
                        actions[i] = pb.Action(values=policies[i].step(decode(obs)))
                try:
                    observation = client.step(pb.ActionBatch(actions=actions), timeout=120)
                except grpc.RpcError as failure:
                    if (
                        failure.code() != grpc.StatusCode.FAILED_PRECONDITION
                        or failure.details() != "episode timed out; call GetObservation before Step"
                    ):
                        raise
                    observation = client.get_observation(pb.Empty(), timeout=30)
                else:
                    break
            if step == 0 or (step + 1) % 100 == 0:
                limit = "" if args.max_steps is None else f"/{args.max_steps}"
                print(f"Accepted {step + 1}{limit} policy steps", flush=True)
            if args.extract and args.max_steps is not None and all(
                policy.phase in ("grasp_failed", "park_failed", "packing_failed")
                or args.pack and policy.phase == "packing_done" and policy.phase_age >= 45
                or not args.pack and policy.phase == "disk_held" and policy.phase_age >= 25
                for policy in policies
            ):
                break
        if args.pack and args.max_steps is not None and not all(
            policy.phase == "packing_done" and policy.phase_age >= 45 for policy in policies
        ):
            raise SystemExit("The controller did not finish tray placement in every environment.")
        if args.extract and not args.pack and args.max_steps is not None and not all(
            extraction_finished(policy, obs)
            for policy, obs in zip(policies, observation.observations, strict=True)
        ):
            raise SystemExit("The controller did not reach a settled disk hold in every environment.")


if __name__ == "__main__":
    main()
