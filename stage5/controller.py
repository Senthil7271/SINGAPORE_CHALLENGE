"""Observation-driven replacement wafer pickup, transfer, and installation."""

from collections import deque

import numpy as np
from scipy.spatial.transform import Rotation

from integration.motion import GuardedMotion, Scene, frames, near, shift, station
from stage4.math3d import inverse, points, pose
from stage4.planner import corners
from stage4.transit import LEFT_STOW, RIGHT_CARRY

from .vision import HEAD, PICKUP, SEAT, locate_wafer


# Circumscribed disk and the raised handle. The corners of a square
# envelope substantially overestimate the disk when the gripper yaws.
_disk_angles = np.arange(32) * (2 * np.pi / 32)
_disk_radius = .152 / np.cos(np.pi / 32)
_disk_xy = _disk_radius * np.column_stack((np.cos(_disk_angles), np.sin(_disk_angles)))
PART_ENVELOPE = np.vstack((
    np.column_stack((_disk_xy, np.full(32, -.005))),
    np.column_stack((_disk_xy, np.full(32, .005))),
    corners([[-.071, -.010, .004], [.071, .010, .055]]),
))
SEAT_SUPPORTS = ("Chamber001_Collider23", "Chamber001_Collider32")
# The official demonstration pinches the right half of the transverse handle.
# The finger remains above the wafer and approaches the thin face of the bar.
GRASP_Q = np.array([.852, -.017, .523, .018])
GRASP_PAD_X = .292


class WaferInstaller:
    def __init__(self, locate=locate_wafer):
        self.locate = locate
        self.motion = GuardedMotion()
        self.scene = Scene()
        self.phase = "stow"
        self.age = self.stable = self.attempt = 0
        self.failure = None
        self.done = False
        self.held = False
        self.grasp = None
        self.center = self.pick = self.seat = None
        self.initial_lift = None
        self.terminal = None
        self.pickup_observations = deque(maxlen=7)
        self.seat_observations = deque(maxlen=56)

    def change(self, phase):
        self.phase, self.age, self.stable = phase, 0, 0
        self.motion.reset_route()
        if phase == "localize":
            self.pickup_observations.clear()

    def count(self, condition, steps):
        self.stable = self.stable + 1 if condition else 0
        return self.stable >= steps

    def fail(self, reason):
        self.failure = reason
        self.change("hold")

    def fit(self, obs, camera, seed, radius, height=0., tray_aligned=False):
        return self.locate(obs.get(HEAD), camera, seed, radius, height, tray_aligned)

    def plan_pick(self, center, yaw):
        # The handle is symmetric about its center. Choose the visible end on
        # the robot's right and keep the closing direction perpendicular to it.
        yaw = (yaw + np.pi / 2) % np.pi - np.pi / 2
        rotation = Rotation.from_euler("z", yaw) * Rotation.from_quat(GRASP_Q)
        pad = center + Rotation.from_euler("z", yaw).apply([.049, 0., .040])
        pad[1] += self.attempt * -.008
        pick = pose(pad + rotation.apply([GRASP_PAD_X, 0., 0.]), rotation.as_quat())
        part = pose(center, Rotation.from_euler("z", yaw).as_quat())
        return pick, part

    def step(self, obs):
        root, wrists, camera = frames(obs)
        right = root @ wrists[1]
        grip = -1. if self.held or self.phase == "grasp" else 1.
        if self.failure or self.done:
            if self.terminal is None:
                self.terminal = self.motion.stop(wrists, grip)
            return self.terminal.copy()
        self.age += 1
        phase = self.phase
        active_grip = float(obs["gripper_pos"][1])
        if self.held and not 1.10 < active_grip < 1.68:
            self.fail("Gripper moved outside the occupied handle range")
            return self.motion.stop(wrists, grip)
        phase_budget = 1600 if phase.startswith("dock") else 1200 if phase == "clear_lift" else 575
        if self.age > phase_budget:
            self.fail(f"Timed out during {phase}")
            return self.motion.stop(wrists, grip)

        target = RIGHT_CARRY
        speed = .0038
        if phase == "stow":
            if near(wrists[1], target) and near(wrists[0], LEFT_STOW):
                self.change("dock_pickup")
        elif phase in ("dock_pickup", "dock_chamber"):
            if phase == "dock_pickup":
                dest = station(.055, -.969, np.pi / 2)
                carried = None
            else:
                dest = station(-.55, -.951, np.pi / 2)
                carried = [("wafer", points(wrists[1] @ self.grasp, PART_ENVELOPE))]
            command, reached = self.motion.drive(obs, root, wrists, dest, grip, self.scene, carried)
            if reached:
                self.change("localize" if phase == "dock_pickup" else "prepare_seat")
            return self.check(command)
        elif phase == "localize":
            found = self.fit(obs, camera, PICKUP, .025, tray_aligned=True)
            if found is not None:
                self.pickup_observations.append(np.r_[found[0], found[1]])
            else:
                self.pickup_observations.clear()
            if len(self.pickup_observations) == self.pickup_observations.maxlen:
                measured = np.median(self.pickup_observations, axis=0)
                self.center, yaw = measured[:3], measured[3]
                self.pick, part = self.plan_pick(self.center, yaw)
                self.grasp = inverse(self.pick) @ part
                self.change("pregrasp")
        elif phase in ("pregrasp", "approach", "grasp", "lift"):
            goals = {
                "pregrasp": shift(self.pick, dx=.055, dz=.13),
                "approach": self.pick, "grasp": self.pick,
                "lift": shift(self.pick, dz=.115),
            }
            goal = goals[phase]
            target = inverse(root) @ goal
            if phase == "approach":
                speed = .00135
            if phase == "pregrasp" and near(right, goal, .018):
                self.change("approach")
            elif phase == "approach" and self.count(near(right, goal, .010, .10), 8):
                self.change("grasp")
            elif phase == "grasp" and self.age >= 34:
                if 1.15 < active_grip < 1.68:
                    self.held = True
                    self.grasp = inverse(right) @ (self.pick @ self.grasp)
                    self.change("lift")
                elif self.attempt == 0:
                    self.attempt += 1
                    self.change("retry")
                else:
                    self.fail("Handle did not produce an occupied grip")
            elif phase == "lift" and near(right, goal, .018):
                predicted = (right @ self.grasp)[:3, 3]
                found = self.fit(obs, camera, predicted, .045, .045)
                lifted = (found is not None and found[0][2] > self.center[2] + .065)
                if self.count(lifted, 5):
                    self.initial_lift = float(found[0][2] - self.center[2])
                    self.change("clear_lift")
        elif phase == "retry":
            goal = shift(self.pick, dx=.06, dz=.15)
            target = inverse(root) @ goal
            if near(right, goal):
                self.change("localize")
        elif phase == "clear_lift":
            # Stay on the tray side of the chamber until the entire disk is
            # above the rim. A diagonal rise towards the chamber clips its corner.
            goal = shift(self.pick, dx=.045, dy=-.135, dz=.495)
            target = inverse(root) @ goal
            if near(right, goal, .024):
                self.change("carry")
        elif phase == "carry":
            # Keep the part horizontal while raising it clear of the chamber rim.
            goal = shift(self.pick, dx=-.07, dy=-.16, dz=.535)
            target = inverse(root) @ goal
            if near(right, goal):
                self.change("dock_chamber")
        elif phase in ("prepare_seat", "cross_rim", "lower", "unload", "release", "retract", "verify"):
            if self.seat is None:
                part = self.pick @ self.grasp
                # Offset the release approach from the near edge of the seat.
                # This leaves room for the opening jaw and the disk to settle.
                part[:3, 3] = SEAT + [0., .025, 0.]
                self.seat = part @ inverse(self.grasp)
            goals = {
                "prepare_seat": shift(self.seat, dy=-.180, dz=.24),
                "cross_rim": shift(self.seat, dy=-.025, dz=.205),
                "lower": shift(self.seat, dz=.034),
                "unload": shift(self.seat, dz=.037),
                "release": shift(self.seat, dz=.037),
                "retract": shift(self.seat, dx=.035, dz=.205),
                "verify": root @ RIGHT_CARRY,
            }
            goal = goals[phase]
            target = inverse(root) @ goal
            if phase == "lower":
                speed = .00135
            if phase == "prepare_seat" and near(right, goal, .023):
                self.change("cross_rim")
            elif phase == "cross_rim" and near(right, goal, .030):
                self.change("lower")
            elif phase == "lower" and self.count(near(right, goal, .014, .12), 8):
                self.change("unload")
            elif phase == "unload" and self.count(near(right, goal, .024, .12), 10):
                self.held = False
                self.change("release")
            elif phase == "release" and active_grip < .13:
                self.change("retract")
            elif phase == "retract" and near(right, goal, .022):
                self.change("verify")
            elif phase == "verify" and near(right, goal, .025):
                found = self.fit(obs, camera, SEAT + [0., 0., .012], .028, .014)
                self.seat_observations.append(found[0] if found is not None else None)
                if len(self.seat_observations) == self.seat_observations.maxlen:
                    early = [p for p in list(self.seat_observations)[:28] if p is not None]
                    late = [p for p in list(self.seat_observations)[28:] if p is not None]
                    if min(len(early), len(late)) >= 23:
                        before = np.median(early, axis=0)
                        after = np.median(late, axis=0)
                        self.done = (np.linalg.norm(before - after) <= .015
                                     and np.linalg.norm(SEAT - after) <= .043)
        payload = (self.grasp, PART_ENVELOPE) if self.held else None
        support = SEAT_SUPPORTS if phase in ("lower", "unload") else ()
        command = self.motion.arms(obs, root, wrists, [LEFT_STOW, target], grip, self.scene,
                                   speed=speed, payload=payload, payload_intended=support)
        return self.check(command)

    def check(self, command):
        if self.motion.blocked:
            self.fail(f"Wafer path blocked by {self.motion.blocked}")
        return command
