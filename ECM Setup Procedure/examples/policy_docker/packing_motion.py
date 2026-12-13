"""Shared closed-loop transport and tray placement."""

import numpy as np
from scipy.spatial.transform import Rotation


def bound(vector, limit):
    length = np.linalg.norm(vector)
    return vector * min(1., limit / length) if length else vector


class PackingMotion:
    """Continue extraction with a closed-loop carry and placement."""

    # Dock and wrist targets calibrated from the organizer demonstration.
    # The public end-effector pose and forward kinematics locate the robot.
    dock = np.array([.34, -.99])
    heading = np.array([.33, .944, 0.])
    above_box = np.array([.739, -.595, 1.43])
    in_box = np.array([.739, -.595, 1.043])
    place_rotation = (Rotation.from_quat([-.2588, -.2929, -.5732, .7202]).as_matrix()
                      @ np.diag([1., -1., -1.]))
    placement = "direct"
    packing_left_stow = np.array([.15, .29, 1.12])
    retract_after_release = False
    track_world_wrist = False

    def manipulate(self, obs, orientation, origin, wrists):
        if self.phase == "disk_held" and self.phase_age >= 25:
            self.carry_position = wrists[1].copy()
            self.carry_rotation = self.commanded_rotations[1].copy()
            self.wrist_position_correction = np.zeros(3)
            self.wrist_rotation_correction = np.zeros(3)
            self.change("lift_for_tray")
        if self.phase not in {"lift_for_tray", "clear_table", "carry_to_box", "above_box", "lower_into_box", "release_in_box",
                              "retract_from_box", "packing_done", "packing_failed"}:
            return super().manipulate(obs, orientation, origin, wrists)

        phase = self.phase
        base = np.zeros(3)
        target = self.carry_position
        rotation = self.carry_rotation
        clearance = self.above_box[2]
        if phase in {"lift_for_tray", "clear_table", "carry_to_box"}:
            position = origin + orientation @ target
            position[2] = max(position[2], clearance)
            target = orientation.T @ (position - origin)
        wrist_height = (origin + orientation @ wrists[1])[2]
        released = phase in {"release_in_box", "retract_from_box", "packing_done"}
        if not released and obs["gripper_pos"][1] >= 1.69:
            print(f"packing grip check: right gripper {obs['gripper_pos'][1]:.3f} rad", flush=True)
            self.change("packing_failed")
        elif phase == "lift_for_tray":
            if wrist_height >= clearance - .015 and self.phase_age >= 20:
                self.change("clear_table" if self.placement != "direct" else "carry_to_box")
        elif phase in {"clear_table", "carry_to_box"} and wrist_height >= clearance - .025:
            waypoint = np.array([self.dock[0], -1.16]) if phase == "clear_table" else self.dock
            error = orientation.T @ np.r_[waypoint - origin[:2], 0.]
            local_heading = orientation.T @ self.heading
            yaw = np.arctan2(local_heading[1], local_heading[0])
            base = np.r_[bound(1.3 * error[:2], .24), np.clip(2. * yaw, -.5, .5)]
            if phase == "clear_table":
                base[2] = 0.
                if np.linalg.norm(error[:2]) < .04:
                    self.change("carry_to_box")
            elif np.linalg.norm(error[:2]) < .025 and abs(yaw) < .07:
                self.change("above_box")
        elif phase in {"above_box", "lower_into_box", "release_in_box", "retract_from_box", "packing_done"}:
            release_height = .055 if self.placement == "low-drop" else 0.
            bottom = self.in_box + [0., 0., release_height]
            position = bottom if phase in {"lower_into_box", "release_in_box"} else self.above_box
            target = orientation.T @ (position - origin)
            position_error = np.linalg.norm(target - wrists[1])
            if self.track_world_wrist:
                # Correct the accumulated difference between the commanded
                # kinematic pose and the publicly observed wrist position.
                world_error = position - obs["eef_pos"][1]
                position_error = np.linalg.norm(world_error)
                if position_error < .12:
                    self.wrist_position_correction = bound(
                        self.wrist_position_correction + .04 * world_error, .12
                    )
                target += orientation.T @ self.wrist_position_correction
            rotation = orientation.T @ self.place_rotation
            actual_rotation = Rotation.from_quat(obs["eef_quat"][1]).as_matrix() @ np.diag([1., -1., -1.])
            angle_delta = Rotation.from_matrix(self.place_rotation @ actual_rotation.T)
            angle_error = angle_delta.magnitude()
            if self.track_world_wrist and position_error < .08 and self.phase_age >= 20:
                self.wrist_rotation_correction = bound(
                    self.wrist_rotation_correction + .04 * angle_delta.as_rotvec(), .55
                )
            if self.track_world_wrist:
                rotation = orientation.T @ Rotation.from_rotvec(self.wrist_rotation_correction).as_matrix() @ self.place_rotation
            reached = position_error < .025 and angle_error < .15
            if phase == "above_box" and reached and self.phase_age >= 20:
                self.change("lower_into_box")
            elif phase == "lower_into_box" and reached and self.phase_age >= 30:
                self.change("release_in_box")
            elif phase == "release_in_box" and self.phase_age >= 70 and obs["gripper_pos"][1] < .25:
                self.change("retract_from_box" if self.retract_after_release else "packing_done")
            elif phase == "retract_from_box" and reached:
                self.change("packing_done")
        if phase != "packing_done" and self.phase_age > 300:
            self.change("packing_failed")
        return (np.stack([self.packing_left_stow, target]),
                [self.commanded_rotations[0], rotation], base, (1, 1 if released else -1))
