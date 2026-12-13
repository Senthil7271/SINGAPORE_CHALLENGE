"""Experimental left-flank closure with Cartesian force feedback."""

import numpy as np
from scipy.spatial.transform import Rotation

from integration.motion import arm_clouds, body_clouds, frames, joints_and_links, near, shift, station
from stage4.math3d import inverse, points, pose
from stage4.telemetry import Telemetry
from stage4.transit import RIGHT_CARRY

from .left_push import LEADING_TIP, PANEL_CONTACT as PANEL_FACE
from .left_side import DOCK, FlankScene, LeftSideCloser, OPEN_WRIST
from .vision import LID_TOP, lid_angle, lid_transform


# Work near the free edge for a longer lever arm. The negative X flank
# keeps the rest of the open gripper out of the wafer cavity.
CONTACT_POINT = np.array([-.332, -.677, LID_TOP])
PANEL_CONTACT = (*PANEL_FACE, *(("left_pad", f"Chamber001_Lid001_Collider{n}") for n in (1, 13, 23, 25)))
CONTACT_LIMIT = Telemetry.COLLISION_FORCE_N
RIGHT_PARK = shift(RIGHT_CARRY, dx=-.06, dy=-.14, dz=.055)
CONTACT_WRIST = OPEN_WRIST @ Rotation.from_euler("y", .22).as_matrix()


def contact_geometry(angle, *, loaded=False):
    # Slide the contact inward as the panel descends, clear of the handle mount.
    toward_hinge = np.clip((1.12 - angle) / .27, 0., 1.)
    toward_center = np.clip((.83 - angle) / .28, 0., 1.)
    contact = CONTACT_POINT + np.array([.047 * toward_center, .092 * toward_hinge, 0.])
    normal = np.array([0., np.sin(angle), np.cos(angle)])
    rotation = Rotation.from_euler("x", np.pi / 2 - angle).as_matrix() @ CONTACT_WRIST
    if loaded:
        upright = np.clip((angle - 1.10) / .30, 0., 1.)
        rotation = rotation @ Rotation.from_euler("xyz", [-.4 * upright, .2 * upright, 0.]).as_matrix()
    return lid_transform(angle, contact), normal, rotation


class GuardedLeftPush(LeftSideCloser):
    """Follow the observed hinge arc, regulating load at the open left fingertip.

    ``fixture_forces_n`` reports peak summed contact magnitudes at the
    chamber body, lid, and table over the last control step. Sensor absence or
    invalid samples stop motion. ``observe`` can supply a live hinge encoder.
    Without an encoder, the policy tracks the lid outline in the head image.
    """

    def __init__(self, observe=None, *, allow_lid_load=False, lid_force_target=90., lid_force_limit=None):
        super().__init__(observe=observe)
        if not np.isfinite(lid_force_target) or lid_force_target <= 7.5:
            raise ValueError("Lid force target must be finite and greater than 7.5 N")
        if lid_force_limit is not None and (
                not np.isfinite(lid_force_limit) or lid_force_limit < lid_force_target):
            raise ValueError("Lid force limit must be finite and at least the force target")
        self.allow_lid_load = allow_lid_load
        self.lid_force_target = lid_force_target
        self.lid_force_limit = lid_force_limit

    def step(self, obs):
        root, wrists, camera = frames(obs)
        loads = np.asarray(obs.get("fixture_forces_n", ()), dtype=float)
        if loads.shape != (3,) or not np.isfinite(loads).all() or (loads < 0.).any():
            return self.hold(wrists, "Stage 6 contact feedback unavailable")
        if self.lid_force_limit is not None and loads[1] >= self.lid_force_limit:
            return self.hold(wrists, f"Lid force reached the {self.lid_force_limit:g} N experiment limit")
        pressing = self.allow_lid_load and self.phase == "push"
        if (not pressing and loads[1] >= CONTACT_LIMIT) or max(loads[0], loads[2]) > 2.:
            return self.hold(wrists, "Stage 6 fixture contact limit reached")
        if self.phase in ("stow", "dock") or self.failure or self.done:
            return super().step(obs)

        self.age += 1
        angle = (self.observe(obs, camera, self.angle) if self.observe is not None
                 else lid_angle(obs, camera, self.angle, window=(.035, .012)))
        if angle is None or not np.isfinite(angle):
            self.missing += 1
            if self.missing > 12:
                return self.hold(wrists, "Lid position feedback unavailable")
            return self.motion.stop(wrists, 1.)
        self.missing = 0
        previous, self.angle = self.angle, angle
        if self.phase == "verify":
            still = previous is not None and abs(angle - previous) <= .002
            closed = angle <= .005 * (np.pi / 2)
            self.stable = self.stable + 1 if closed and still and loads.max() < 2. else 0
            self.done = self.stable >= 50
            return self.hold(wrists, "Lid did not settle closed" if self.age > 700 else None)
        lid = FlankScene(angle)
        wrist = root @ wrists[0]
        tip = points(wrist, LEADING_TIP)
        contact, normal, rotation = contact_geometry(angle, loaded=self.allow_lid_load)
        wrist_position = contact - rotation @ LEADING_TIP
        intended = PANEL_CONTACT
        lateral = 0.

        if self.phase == "observe":
            travel = .54 * (contact[1] - contact_geometry(np.pi / 2)[0][1])
            self.align_station = station(DOCK[0], DOCK[1] + travel, DOCK[2])
            self.change("align")
            return self.motion.stop(wrists, 1.)
        if self.phase == "align":
            command, reached = self.motion.drive(obs, root, wrists, self.align_station, 1., lid,
                                                 speed_limit=.13, heading_tolerance=.045)
            if self.motion.blocked or self.age > 350:
                return self.hold(wrists, "Left flank alignment failed")
            if reached:
                self.change("pregrasp")
            return command
        if self.phase == "pregrasp":
            target = pose(wrist_position + .070 * normal, Rotation.from_matrix(rotation).as_quat())
            intended = ()
            speed = .003
            if near(wrist, target, .026, .15) and near(wrists[1], RIGHT_PARK):
                self.clearance = .070
                self.previous_load = 0.
                self.dock_y = root[1, 3]
                self.start_contact_y = contact[1]
                self.progress_angle, self.progress_step = angle, 0
                self.change("push")
            elif self.age > 650:
                return self.hold(wrists, "Left wrist could not reach the panel approach")
        elif self.phase == "push":
            if angle < self.progress_angle - .006:
                self.progress_angle, self.progress_step = angle, self.age
            if self.age - self.progress_step > 650 or self.age > 9000:
                return self.hold(wrists, "Lid stalled under the regulated force")
            gap = (tip - contact) @ normal
            load = loads[1]
            # Higher angles need more external closing torque. Ramp the
            # reference down continuously as gravity takes more of the load.
            upright = np.clip((angle - 1.10) / .30, 0., 1.)
            setpoint = 7.5 + (self.lid_force_target - 7.5 if pressing else 21.) * upright
            anticipated_load = load + max(0., load - self.previous_load)
            self.previous_load = load
            advance = np.clip(.000008 * (setpoint - anticipated_load), -.00035, .00022)
            if gap > .023 and load < 1.:
                advance = .001
            soft_limit = setpoint + 12. if pressing else 19. + 9.8 * upright
            if anticipated_load > soft_limit:
                advance = -.00075
            # The force loop adjusts normal offset while the hinge model
            # supplies the tangential and rotational components of the pose.
            # Keep the requested wrist near its measured position as load ramps.
            wrist_gap = (wrist[:3, 3] - wrist_position) @ normal
            depth = .010 + (.040 * upright if pressing else 0.)
            self.clearance = np.clip(self.clearance - advance, -.010 - depth, .080)
            self.clearance = max(self.clearance, wrist_gap - depth)
            target = pose(wrist_position + self.clearance * normal, Rotation.from_matrix(rotation).as_quat())
            speed = .0018
            base_y = self.dock_y + .62 * (contact[1] - self.start_contact_y)
            lateral = np.clip(2.4 * (base_y - root[1, 3]), -.065, .065)
            if angle < .14:
                self.retreat = shift(wrist, dx=-.045, dz=.120)
                self.change("retract")
        else:
            target, speed = self.retreat, .009
            if near(wrist, target, .023, .16) and loads[1] < 2.:
                self.retracted = True
                self.change("verify")
            elif self.age > 100:
                return self.hold(wrists, "Left wrist did not retract")

        command = self.motion.arms(obs, root, wrists, [inverse(root) @ target, RIGHT_PARK],
                                   1., lid, intended, speed)
        if self.motion.blocked:
            return self.hold(wrists, f"Guarded panel path blocked by {self.motion.blocked}")
        if abs(lateral) > .001:
            future = shift(root, dy=lateral * .08)
            envelope = body_clouds(obs)
            for i, goal in enumerate(self.motion.commanded):
                envelope.extend(arm_clouds(i, joints_and_links(obs, i, goal)[1], 1.))
            hit = lid.collision(future, envelope, intended=intended)
            if not hit:
                command[16:18] = (root[:3, :3].T @ [0., lateral, 0.])[:2]
        return command
