"""Experimental closure from a grasp on the upper lid handle."""

import numpy as np
from scipy.spatial.transform import Rotation

from integration.motion import Scene, frames, near, shift
from stage4.math3d import inverse, pose
from stage4.transit import LEFT_STOW, RIGHT_CARRY

from .controller import LidCloser
from .vision import lid_transform


HANDLE = np.array([-.236, -.644, .062])
HANDLE_CONTACT = (("right_pad", "Chamber001_Lid001_Collider22"),)
PALM_OPEN = (Rotation.from_euler("x", -.42) * Rotation.from_euler("z", np.pi / 2)
             * Rotation.from_euler("x", np.pi / 2))
HANDLE_PHASES = ("handle_approach", "handle_engage", "handle_grasp", "handle_pull",
                 "handle_release", "handle_retreat")


def handle_pose(angle, reach):
    palm = Rotation.from_euler("x", np.pi / 2 - angle) * PALM_OPEN
    return pose(lid_transform(angle, HANDLE) + palm.apply([reach, 0., 0.]), palm.as_quat())


class HandleLidCloser(LidCloser):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.grip = 1.
        self.handle_trim = np.zeros(3)

    def step(self, obs):
        if self.failure:
            if self.terminal is None:
                _, wrists, _ = frames(obs)
                self.terminal = self.motion.stop(wrists, self.grip)
            return self.terminal.copy()
        if self.phase not in (*HANDLE_PHASES, "approach"):
            return super().step(obs)
        root, wrists, camera = frames(obs)
        if self.phase == "approach":
            self.change("handle_approach")
        phase = self.phase
        self.age += 1
        right = root @ wrists[1]
        grip_pos = float(obs["gripper_pos"][1])
        angle = self.observe(obs, camera, self.angle)
        if angle is None:
            self.missing += 1
            if self.missing > 12:
                self.fail("Handle approach lost visual lid tracking")
            return self.motion.stop(wrists, self.grip)
        self.missing = 0
        self.angle = angle
        if self.age > (900 if phase in ("handle_approach", "handle_engage") else 540):
            self.fail(f"Timed out during {phase}")
            return self.motion.stop(wrists, self.grip)
        speed = .0035
        intended = ()
        if phase == "handle_approach":
            target = handle_pose(angle, .375)
            if near(right, target, .024, .17):
                self.change("handle_engage")
        elif phase in ("handle_engage", "handle_grasp"):
            target = handle_pose(angle, .307)
            speed = .00135
            if phase == "handle_engage":
                if near(right, target, .037, .15):
                    error = target[:3, 3] - right[:3, 3]
                    self.handle_trim = np.clip(self.handle_trim + .045 * error, -.014, .014)
                aligned = near(right, target, .007, .10)
                self.stable = self.stable + 1 if aligned else 0
                target[:3, 3] += self.handle_trim
                if self.stable >= 8:
                    self.capture_pose = shift(right, dy=.003, dz=.003)
                    self.motion.commanded = wrists
                    target = self.capture_pose
                    self.grip = -1.
                    self.change("handle_grasp")
                    intended = HANDLE_CONTACT
            else:
                target = self.capture_pose
                intended = HANDLE_CONTACT
                if self.age >= 34:
                    if 1.10 < grip_pos < 1.68:
                        self.latch = inverse(handle_pose(angle, .0)) @ right
                        self.change("handle_pull")
                    else:
                        self.grip = 1.
                        self.fail("Gripper did not capture the lid handle")
        elif phase == "handle_pull":
            intended = HANDLE_CONTACT
            if not 1.05 < grip_pos < 1.68:
                self.fail("Lost the lid handle before release")
                return self.motion.stop(wrists, self.grip)
            # Advance gently from the observed lid angle. Rotating the
            # gripped handle reduces the repeated impacts of an open palm push.
            lead = min(.016, self.age * .00020)
            target = handle_pose(angle - lead, .0) @ self.latch
            speed = .00055
            if angle < 1.27:
                self.grip = 1.
                self.change("handle_release")
        elif phase == "handle_release":
            intended = HANDLE_CONTACT
            target = right
            if grip_pos < .13:
                self.retreat = shift(right, dy=.13, dz=.04)
                self.change("handle_retreat")
        else:
            target = self.retreat
            speed = .006
            if near(right, target, .030, .14):
                self.retracted = True
                self.change("verify")
        command = self.motion.arms(obs, root, wrists, [LEFT_STOW, inverse(root) @ target],
                                   self.grip, Scene(angle), intended=intended, speed=speed)
        return self.check(command)
