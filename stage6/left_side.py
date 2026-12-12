"""Close the chamber from its negative-X flank with the left arm."""

from functools import lru_cache

import numpy as np
from scipy.spatial import ConvexHull
from scipy.spatial.transform import Rotation

from integration.motion import (
    GuardedMotion, Scene, arm_clouds, body_clouds, frames, joints_and_links, near, shift, station,
)
from stage4.math3d import inverse, points
from stage4.planner import GEOMETRY, LAYOUT_ORIGIN
from stage4.transit import LEFT_STOW, RIGHT_CARRY

from .vision import lid_angle, lid_transform


DOCK = (-1.365, -.07, .06)
ROUTE = ((-1.48, -1.08, 1.57), (-1.50, -.74, .40), (-1.54, -.33, 0.),
         (-1.54, -.14, .06), (-1.54, DOCK[1], .06))
RAIL = np.array([-.212, -.64466, .06176])
RAIL_CONTACT = (("left_pad", "Chamber001_Lid001_Collider22"),)
GRASP_REACH = .298

# Approach the rail diagonally from the outer face and below its crown.
AXIS = np.array([-.45, 1., -.70])
AXIS /= np.linalg.norm(AXIS)
JAW = np.cross([1., 0., 0.], AXIS)
JAW /= np.linalg.norm(JAW)
OPEN_WRIST = np.column_stack((AXIS, JAW, np.cross(AXIS, JAW)))


@lru_cache(maxsize=None)
def lid_hull(name):
    vertices = np.asarray(GEOMETRY["closed_lid_vertices"][name]) + LAYOUT_ORIGIN
    hull = ConvexHull(vertices)
    faces = hull.simplices
    edges = vertices[faces[:, [1, 2, 0]]] - vertices[faces]
    return vertices, hull.equations[:, :3], edges.reshape(-1, 3)


class FlankScene(Scene):
    def lid_overlap(self, name, cloud, margin):
        # The broad phase uses axis-aligned bounds. At the handle bend, test
        # oriented FK boxes against the actual convex USD mesh before rejecting.
        if len(cloud) != 8:
            return True
        vertices, normals, edges = lid_hull(name)
        box_axes = cloud[[4, 2, 1]] - cloud[0]
        cross_axes = np.cross(box_axes[:, None], edges[None]).reshape(-1, 3)
        axes = np.vstack((normals, box_axes, cross_axes))
        lengths = np.linalg.norm(axes, axis=1)
        axes = axes[lengths > 1e-10] / lengths[lengths > 1e-10, None]
        aa, bb = cloud @ axes.T, vertices @ axes.T
        return bool(np.all((aa.max(0) + margin >= bb.min(0))
                           & (bb.max(0) + margin >= aa.min(0))))


def handle_target(angle, reach):
    target = np.eye(4)
    target[:3, :3] = Rotation.from_euler("x", np.pi / 2 - angle).as_matrix() @ OPEN_WRIST
    target[:3, 3] = lid_transform(angle, RAIL) + reach * target[:3, 0]
    return target


def hinge_station_y(dock_y, start_angle, angle):
    # A full arc exceeds lateral left-arm reach from a fixed dock. Follow
    # part of the handle's Y travel while keeping the base outside the rim.
    travel = lid_transform(angle, RAIL)[1] - lid_transform(start_angle, RAIL)[1]
    return dock_y + .55 * travel


def closing_target(angle, latch, steps):
    # Advance along the hinge arc so the arm loads the grasp in the closing
    # direction. Bound the lead relative to the measured lid angle.
    lead = min(.016, .006 + .00045 * steps)
    return handle_target(max(0., angle - lead), 0.) @ latch


class LeftSideCloser:
    def __init__(self, observe=None):
        self.observe = observe
        self.motion = GuardedMotion()
        self.phase = "stow"
        self.age = self.stable = self.missing = 0
        self.failure = None
        self.done = self.retracted = False
        self.angle = None
        self.grip = 1.
        self.trim = np.zeros(3)
        self.terminal = None

    def change(self, phase):
        self.phase, self.age, self.stable = phase, 0, 0
        self.motion.reset_route()

    def hold(self, wrists, reason=None):
        if reason is not None:
            self.failure = reason
        if self.terminal is None:
            self.terminal = self.motion.stop(wrists, 1., self.grip)
        return self.terminal.copy()

    def step(self, obs):
        root, wrists, camera = frames(obs)
        if self.failure or self.done:
            return self.hold(wrists)
        self.age += 1
        phase = self.phase
        if self.age > {"stow": 575, "dock": 2200, "pregrasp": 650, "engage": 650, "pull": 790}.get(phase, 340):
            return self.hold(wrists, f"Timed out during left-side lid {phase}")

        previous = self.angle
        if phase not in ("stow", "dock"):
            prior = previous if previous is not None else np.pi / 2
            observed = (self.observe(obs, camera, prior) if self.observe is not None
                        else lid_angle(obs, camera, prior, window=(.075, .025)))
            self.missing = self.missing + 1 if observed is None else 0
            if observed is not None:
                self.angle = observed
            elif self.missing > 12:
                return self.hold(wrists, "Lid angle no longer observable from left flank")
            else:
                return self.motion.stop(wrists, 1., self.grip)
        angle = self.angle if self.angle is not None else np.pi / 2
        scene = FlankScene(angle)
        left = root @ wrists[0]
        target, speed, intended = LEFT_STOW, .0038, ()
        base_velocity = None
        fingers = float(obs["gripper_pos"][0])

        if phase == "stow":
            if near(wrists[0], LEFT_STOW) and near(wrists[1], RIGHT_CARRY):
                yaw = np.arctan2(root[1, 0], root[0, 0])
                self.waypoints = (station(root[0, 3], -1.08, yaw), *[station(*p) for p in ROUTE])
                self.change("dock")
        elif phase == "dock":
            command, reached = self.motion.drive(obs, root, wrists, station(*DOCK), 1., scene,
                                                 waypoints=self.waypoints, speed_limit=.24,
                                                 heading_tolerance=.055)
            if self.motion.blocked:
                return self.hold(wrists, f"Left-side route blocked by {self.motion.blocked}")
            if reached:
                self.change("observe")
            return command
        elif phase == "observe":
            if self.angle is not None:
                self.change("pregrasp")
        elif phase in ("pregrasp", "engage", "grasp", "pull", "release", "retract"):
            if phase == "pregrasp":
                goal = handle_target(angle, .380)
                if near(left, goal, .021, .13):
                    self.change("engage")
            elif phase == "engage":
                goal = handle_target(angle, GRASP_REACH)
                rail = lid_transform(angle, RAIL)
                error = rail - points(left, [-GRASP_REACH, 0., 0.])
                # Correct lateral alignment only once the wrist has caught up
                # to the approach. Integrating axial lag advances into the lid.
                axis = goal[:3, 0]
                approach_lag = (left[:3, 3] - goal[:3, 3]) @ axis
                if abs(approach_lag) < .009 and near(left, goal, .025, .10):
                    trim = self.trim + .035 * error
                    trim -= axis * (trim @ axis)
                    self.trim = trim * min(1., .016 / max(np.linalg.norm(trim), 1e-8))
                centered = (np.linalg.norm(error) < .009 and abs(error @ left[:3, 1]) < .003
                            and near(left, goal, .020, .11))
                self.stable = self.stable + 1 if centered else 0
                goal[:3, 3] += self.trim
                speed = .0015
                if self.stable >= 6:
                    self.capture = goal.copy()
                    self.advance_steps = 0
                    self.grip = -1.
                    intended = RAIL_CONTACT
                    self.change("grasp")
            elif phase == "grasp":
                goal, intended, speed = self.capture, RAIL_CONTACT, .001
                if .85 <= fingers < 1.62:
                    if self.advance_steps == 0:
                        self.latch = inverse(handle_target(angle, 0.)) @ left
                        self.start_angle, self.dock_y = angle, root[1, 3]
                    self.advance_steps += 1
                    goal, speed = closing_target(angle, self.latch, self.advance_steps), .0015
                    if fingers >= 1.45:
                        self.change("pull")
                if self.phase == "grasp" and self.age >= 36:
                    self.grip = 1.
                    return self.hold(wrists, "Left jaw did not retain the lid rail")
            elif phase == "pull":
                intended, speed = RAIL_CONTACT, .0015
                if not 1.20 < fingers < 1.68:
                    return self.hold(wrists, "Left jaw lost the lid rail during hinge motion")
                if self.age >= 140 and angle > self.start_angle - .012:
                    return self.hold(wrists, "Left grasp did not start lid rotation")
                retained = handle_target(angle, 0.) @ self.latch
                if not near(left, retained, .035, .24):
                    return self.hold(wrists, "Left wrist departed from the observed lid rail")
                self.advance_steps += 1
                goal = closing_target(angle, self.latch, self.advance_steps)
                lateral = np.clip(2.4 * (hinge_station_y(self.dock_y, self.start_angle, angle)
                                        - root[1, 3]), -.075, .075)
                base_velocity = (*((root[:3, :3].T @ [0., lateral, 0.])[:2]), 0.)
                if angle < .011:
                    base_velocity = None
                    self.release_pose = left.copy()
                    self.grip = 1.
                    self.change("release")
            elif phase == "release":
                goal, intended = self.release_pose, RAIL_CONTACT
                if fingers < .13:
                    self.retreat = shift(left, dx=-.125, dy=.06, dz=.05)
                    self.change("retract")
            else:
                goal, speed = self.retreat, .006
                if near(left, goal, .026, .17):
                    self.retracted = True
                    self.change("verify")
            target = inverse(root) @ goal
        elif phase == "verify":
            still = previous is not None and angle < .022 and abs(previous - angle) < .004
            self.stable = self.stable + 1 if still else 0
            self.done = self.stable >= 55 and all(
                near(wrist, stow, .045, .18) for wrist, stow in zip(wrists, (LEFT_STOW, RIGHT_CARRY))
            )

        command = self.motion.arms(obs, root, wrists, [target, RIGHT_CARRY], 1., scene,
                                   intended, speed, left_grip=self.grip)
        if self.motion.blocked:
            return self.hold(wrists, f"Left-side lid path blocked by {self.motion.blocked}")
        if base_velocity is not None:
            future = root.copy()
            future[:3, 3] += root[:3, :2] @ (np.asarray(base_velocity[:2]) * .06)
            envelope = body_clouds(obs)
            for i, grip in enumerate((self.grip, 1.)):
                links = joints_and_links(obs, i, self.motion.commanded[i])[1]
                envelope.extend(arm_clouds(i, links, grip))
            hit = scene.collision(future, envelope, intended=intended)
            if hit:
                return self.hold(wrists, f"Lateral hinge-following path blocked by {hit}")
            command[16:19] = base_velocity
        return command
