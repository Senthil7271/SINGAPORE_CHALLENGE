"""Follow the outer panel with one open finger from the left flank."""

import numpy as np
from scipy.spatial.transform import Rotation

from integration.motion import arm_clouds, body_clouds, frames, joints_and_links, near, shift
from stage4.math3d import inverse, points, pose
from stage4.transit import RIGHT_CARRY

from .left_side import FlankScene, LeftSideCloser, OPEN_WRIST
from .vision import LID_TOP, lid_angle, lid_transform


PANEL_CONTACT = (("left_pad", "Chamber001_Lid001_Collider9"),)
PANEL_POINT = np.array([-.28, -.53, LID_TOP])
# Leading vertex of the authored open left gripper's mesh_70_001,
# expressed in the wrist frame. The collision box corner overhangs it.
LEADING_TIP = np.array([-.27454179, -.06306643, -.00084651])


def panel_pose(angle, clearance):
    normal = np.array([0., np.sin(angle), np.cos(angle)])
    wrist = Rotation.from_euler("x", np.pi / 2 - angle).as_matrix() @ OPEN_WRIST
    contact = lid_transform(angle, PANEL_POINT) + clearance * normal
    return pose(contact - wrist @ LEADING_TIP, Rotation.from_matrix(wrist).as_quat())


class LeftPushCloser(LeftSideCloser):
    """Reuse the approach route, then push without cycling the claw."""

    def step(self, obs):
        phase = self.phase
        if phase in ("stow", "dock", "observe", "verify") or self.failure or self.done:
            return super().step(obs)

        root, wrists, camera = frames(obs)
        self.age += 1
        if self.age > (6800 if phase == "push" else 450):
            return self.hold(wrists, f"Timed out during left panel {phase}")
        angle = (self.observe(obs, camera, self.angle) if self.observe is not None
                 else lid_angle(obs, camera, self.angle, window=(.075, .025)))
        if angle is None:
            self.missing += 1
            if self.missing > 12:
                return self.hold(wrists, "Lid angle no longer observable during panel push")
            return self.motion.stop(wrists, 1.)
        self.missing = 0
        self.angle = angle
        wrist = root @ wrists[0]
        scene = FlankScene(angle)
        normal = np.array([0., np.sin(angle), np.cos(angle)])
        intended, speed = (), .004
        lateral = 0.

        if phase == "pregrasp":
            target = panel_pose(angle, .070)
            if near(wrist, target, .015, .12):
                self.initial_angle = angle
                self.progress_angle, self.progress_step = angle, 0
                self.dock_y = root[1, 3]
                self.clearance = .070
                self.change("push")
        elif phase == "push":
            intended, speed = PANEL_CONTACT, .003
            if angle < self.progress_angle - .004:
                self.progress_angle, self.progress_step = angle, self.age
            if self.age - self.progress_step > 450:
                return self.hold(wrists, "Lid did not progress under the bounded panel push")
            starting = self.initial_angle - angle < .01
            self.clearance = max(-.012 if starting else -.006,
                                 self.clearance - (.0013 if self.clearance > .012 else .00022))
            target = panel_pose(angle, self.clearance)
            # Bound how far ahead the Cartesian drive can load the panel.
            error = target[:3, 3] - wrist[:3, 3]
            gap = error @ normal
            measured_clearance = (wrist[:3, 3] - panel_pose(angle, 0.)[:3, 3]) @ normal
            if measured_clearance <= .012:
                # Once the lid moves, reduce the commanded error to curb
                # the contact spikes seen while following the panel.
                if starting:
                    lead = .0015 + min(.0050, max(0., self.age - 100) * .00002)
                else:
                    tip_gap = (points(wrist, LEADING_TIP) - lid_transform(angle, PANEL_POINT)) @ normal
                    lead = np.clip(.7 * (tip_gap - .00045), -.0009, .00045)
                    transverse = error - gap * normal
                    # Near contact, large corrections along the panel also
                    # load the finger through the arm's coupled joints.
                    limit = min(1., .0035 / max(np.linalg.norm(transverse), 1e-8))
                    target[:3, 3] -= (1. - limit) * transverse
                target[:3, 3] += (max(gap, -lead) - gap) * normal
            delta_y = lid_transform(angle, PANEL_POINT)[1] - lid_transform(self.initial_angle, PANEL_POINT)[1]
            lateral = np.clip(2.4 * (self.dock_y + .55 * delta_y - root[1, 3]), -.075, .075)
            if angle < .010:
                self.retreat = shift(wrist, dx=-.045, dz=.110)
                self.change("retract")
        else:
            target, intended, speed = self.retreat, PANEL_CONTACT, .007
            if near(wrist, target, .021, .16):
                self.retracted = True
                self.change("verify")

        command = self.motion.arms(obs, root, wrists, [inverse(root) @ target, RIGHT_CARRY],
                                   1., scene, intended, speed)
        if self.motion.blocked:
            return self.hold(wrists, f"Left panel path blocked by {self.motion.blocked}")
        if abs(lateral) > .001:
            future = shift(root, dy=lateral * .08)
            envelope = body_clouds(obs)
            for i, goal in enumerate(self.motion.commanded):
                envelope.extend(arm_clouds(i, joints_and_links(obs, i, goal)[1], 1.))
            hit = scene.collision(future, envelope, intended=intended)
            if hit:
                return self.hold(wrists, f"Left panel base motion blocked by {hit}")
            command[16:18] = (root[:3, :3].T @ [0., lateral, 0.])[:2]
        return command
