"""Bimanual rear-panel lid closure around the authored hinge."""

import numpy as np
from scipy.spatial.transform import Rotation

from integration.motion import GuardedMotion, Scene, frames, near, shift, station
from stage4.math3d import inverse, pose
from stage4.transit import LEFT_STOW, RIGHT_CARRY

from .vision import LID_TOP, lid_angle, lid_transform


CONTACT_X = -.185
CONTACT_RADIUS = .500
PAD = np.array([-.275, 0., 0.])
PANEL = "Chamber001_Lid001_Collider9"
PAD_CONTACT = (("right_pad", PANEL), ("left_pad", PANEL))
DOCK = (-.52, .890, -np.pi / 2)
# Round the table on the negative-X side before lining up perpendicular to
# the outer panel. The rear approach keeps both open fingers on one side.
REAR_ROUTE = ((-1.48, -1.075, 1.57), (-1.50, -.74, .40), (-1.54, -.33, 0.),
              (-1.50, .30, -.17), (-1.50, 1.14, -.17), (-1.50, 1.14, -np.pi / 2),
              (-.52, 1.14, -np.pi / 2))



def contact_pose(angle, clearance, x=CONTACT_X):
    """Rotate a single contact point around the hinge; offset on the outer face."""
    angle = float(np.clip(angle, 0., np.pi / 2))
    # The symmetric open jaws support a half-roll about the tool axis.
    # This keeps the wrist close to the right-arm travel orientation.
    palm = (Rotation.from_euler("x", np.pi / 2 - angle) * Rotation.from_euler("z", np.pi / 2)
            * Rotation.from_euler("x", np.pi))
    tip = lid_transform(angle, [x, -CONTACT_RADIUS, LID_TOP + clearance])
    return pose(tip - palm.apply(PAD), palm.as_quat())


class LidCloser:
    def __init__(self, observe=lid_angle):
        self.observe = observe
        self.motion = GuardedMotion()
        self.phase = "stow"
        self.age = self.stable = self.missing = 0
        self.angle = None
        self.terminal = None
        self.engagement = None
        self.failure = None
        self.done = False
        self.retracted = False

    def change(self, state):
        self.phase, self.age, self.stable = state, 0, 0
        self.motion.reset_route()

    def fail(self, reason):
        self.failure = reason
        self.change("hold")

    def step(self, obs):
        root, wrists, camera = frames(obs)
        if self.failure or self.done:
            if self.terminal is None:
                self.terminal = self.motion.stop(wrists, 1.)
            return self.terminal.copy()
        self.age += 1
        phase = self.phase
        phase_limit = {"dock": 2050, "approach": 780}.get(phase, 480)
        if self.age > phase_limit:
            self.fail(f"Timed out during lid {phase}")
            return self.motion.stop(wrists, 1.)
        if phase == "stow" and self.angle is None:
            self.angle = self.observe(obs, camera, None)
        previous_angle = self.angle
        if phase in ("observe", "approach", "close", "retract", "verify"):
            observed = self.observe(obs, camera, self.angle)
            self.missing = self.missing + 1 if observed is None else 0
            if observed is not None:
                self.angle = observed
            if self.missing > 12:
                self.fail("Lid angle no longer observable")
                return self.motion.stop(wrists, 1.)
        angle = self.angle if self.angle is not None else np.pi / 2
        scene = Scene(angle)
        measured = [root @ w for w in wrists]
        targets = [LEFT_STOW, RIGHT_CARRY]
        speed, intended = .0038, ()
        if phase == "stow" and near(wrists[1], RIGHT_CARRY) and near(wrists[0], LEFT_STOW):
            self.change("dock")
        elif phase == "dock":
            waypoints = tuple(station(*value) for value in REAR_ROUTE)
            command, reached = self.motion.drive(obs, root, wrists, station(*DOCK), 1.,
                                                 scene, waypoints=waypoints, speed_limit=.28, heading_tolerance=.055)
            if reached:
                self.change("observe")
            return self.check(command)
        elif phase == "observe" and observed is not None:
            if angle > .020:
                self.change("approach")
            else:
                self.retracted = True
                self.change("verify")
        elif phase in ("approach", "close", "retract"):
            if phase == "approach":
                goals = [contact_pose(angle, .047, x) for x in (-CONTACT_X, CONTACT_X)]
                if all(near(w, g, .023, .14) for w, g in zip(measured, goals)):
                    self.engagement = .047
                    self.change("close")
            elif phase == "close":
                intended = PAD_CONTACT
                speed = .0010
                progress = .0009 if self.engagement > .015 else .00010
                self.engagement = max(-.005, self.engagement - progress)
                goals = [contact_pose(angle, self.engagement, x) for x in (-CONTACT_X, CONTACT_X)]
                if self.engagement <= .015:
                    # Use a fresh Cartesian reference on every step so
                    # remaining tracking error cannot accumulate at contact.
                    normal = np.array([0., np.sin(angle), np.cos(angle)])
                    self.motion.commanded = wrists
                    for goal, wrist in zip(goals, measured):
                        delta = float((goal[:3, 3] - wrist[:3, 3]) @ normal)
                        goal[:3, 3] += (max(delta, -.00016) - delta) * normal
                    speed = .00055
                if angle < 1.30:
                    self.change("retract")
            else:
                if self.age == 1:
                    self.retreat = [shift(wrist, dy=.11, dz=.065) for wrist in measured]
                goals = self.retreat
                intended = PAD_CONTACT if self.age < 18 else ()
                speed = .006
                if all(near(w, g, .030, .14) for w, g in zip(measured, goals)):
                    self.retracted = True
                    self.change("verify")
            targets = [inverse(root) @ goal for goal in goals]
        elif phase == "verify":
            seen_closed = (self.missing == 0 and previous_angle is not None
                           and angle < .022 and abs(previous_angle - angle) < .004)
            self.stable = self.stable + 1 if seen_closed else 0
            stowed = all(near(w, goal, .045, .18) for w, goal in zip(wrists, targets))
            if self.stable >= 55 and stowed:
                self.done = True
        command = self.motion.arms(obs, root, wrists, targets, 1., scene, intended, speed)
        return self.check(command)

    def check(self, command):
        if self.motion.blocked:
            self.fail(f"Lid path blocked by {self.motion.blocked}")
        return command
