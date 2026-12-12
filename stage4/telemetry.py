"""Local read-only diagnostics and runtime stop conditions."""
import json

import numpy as np

from .controller import stage1_frames, turquoise
from .math3d import pose, quaternion, rotation_error


class Telemetry:
    COLLISION_FORCE_N = 30.

    def __init__(self, env, task):
        self.env, self.task = env, task
        self.previous_state = None
        self.previous_sponge = None
        robot_prefix = "/World/envs/env_0/Robot/"
        self.filters = [
            "/World/envs/env_0/Scene/Chamber001_01/Chamber001",
            "/World/envs/env_0/Scene/Chamber001_01/Chamber001_Lid001",
            "/World/envs/env_0/Scene/Table291/Table291",
        ]
        sim = env.sim.physics_sim_view
        stage = env.scene.stage
        bodies = [robot_prefix + name for name in env.scene["robot"].body_names
                  if "PhysxContactReportAPI" in stage.GetPrimAtPath(robot_prefix+name).GetAppliedSchemas()]
        self.view = sim.create_rigid_contact_view(
            robot_prefix + "*", filter_patterns=self.filters, max_contact_data_count=4096,
        )
        if self.view.sensor_count < 1 or self.view.filter_count != 3:
            raise RuntimeError("Failed to initialize local robot–chamber/lid/table contact monitor")
        self.paths = getattr(self.view, "sensor_paths", None)
        if self.paths is not None and len(self.paths) != self.view.sensor_count:
            self.paths = None
        self.individual_views = {}
        if self.paths is None:
            for name in bodies:
                view = sim.create_rigid_contact_view(name, filter_patterns=self.filters,
                                                     max_contact_data_count=128)
                if view.sensor_count == 1 and view.filter_count == 3:
                    self.individual_views[name] = view

    def forces(self, view):
        force = view.get_contact_force_matrix(self.env.physics_dt)
        force = force.detach().cpu().numpy() if hasattr(force, "detach") else force.numpy()
        return np.linalg.norm(force.reshape(-1,3,3), axis=-1)

    def record(self, file, tick, cleaner, obs, command):
        from robofinals.utils.isaac_data_compat import as_torch

        task, env = self.task, self.env
        sponge = task._asset_pos_w(env, "spongebody")[0] - env.scene.env_origins[0]
        sponge_xyz = sponge.detach().cpu().numpy()
        sponge_quat = as_torch(env.scene["spongebody"].data.root_pose_w)[0, 3:7].detach().cpu().numpy()
        lid, _ = task._lid_state(env)
        contact = task.check_declared_contact(env, ("spongebody", "chamber"))
        times = task._face_time[0].detach().cpu().tolist()
        metrics = task.get_process_score_metrics()
        _, wrists, rotation, origin = stage1_frames(obs)
        base = np.eye(4)
        base[:3,:3], base[:3,3] = rotation, origin
        root_pose = as_torch(env.scene["robot"].data.root_pose_w)[0].detach().cpu().numpy()
        targets = [pose(command[i:i+3], command[i+3:i+7]) for i in (0,7)]

        def record_pose(t):
            return [*t[:3,3].tolist(), *quaternion(t).tolist()]
        right = wrists[1]
        target = pose(command[7:10], command[10:14])
        actual_world = rotation @ right[:3, 3] + origin
        grasp_error = None
        if cleaner.grasp is not None and command[15] < 0:
            predicted = rotation @ (right @ cleaner.grasp)[:3, 3] + origin
            grasp_error = float(np.linalg.norm(predicted - sponge_xyz))
        per_body = self.forces(self.view)
        force_by_fixture = per_body.max(axis=0)
        active_links = {}
        if self.paths is not None:
            active_links = {str(name): force.tolist() for name,force in zip(self.paths,per_body)
                            if force.max() > .05}
        elif force_by_fixture.max() > .05:
            active_links = {name: force.tolist() for name,view in self.individual_views.items()
                            if (force := self.forces(view)[0]).max() > .05}
        if not np.all(np.isfinite(force_by_fixture)):
            raise RuntimeError("Nonfinite local collision telemetry")
        stop = None
        if force_by_fixture.max() >= self.COLLISION_FORCE_N:
            stop = f"Robot–fixture collision guard: {force_by_fixture.max():.1f} N"
        elif float(lid[0]) < .94:
            stop = "Lid moved below the local fixture clearance limit"
        elif self.previous_sponge is not None and np.linalg.norm(sponge_xyz-self.previous_sponge) > .10:
            stop = "Sponge moved more than 10 cm in one simulation step"
        elif cleaner.holding and grasp_error is not None and grasp_error > .085:
            stop = "Grasp retention lost: sponge is over 85 mm from predicted grasp"
        row = {"tick": tick, "state": cleaner.state.name, "phase": cleaner.phase,
               "failure": cleaner.failure, "stop_reason": stop,
               "planned_passes_executed": cleaner.completed_passes,
               "sponge_env_xyz": sponge_xyz.tolist(), "sponge_quat_xyzw": sponge_quat.tolist(),
               "right_wrist_env_xyz": actual_world.tolist(), "right_gripper_rad": float(obs["gripper_pos"][1]),
               "measured_base_xyz_xyzw": root_pose.tolist(),
               "policy_base_xyz_xyzw": record_pose(base),
               "measured_wrist_env_xyz_xyzw": [record_pose(base@w) for w in wrists],
               "target_wrist_root_xyz_xyzw": [record_pose(w) for w in targets],
               "base_command": command[16:].tolist(),
               "contact_link_paths_n_chamber_lid_table": active_links,
               "above_rim_ready": cleaner.above_rim_ready,
               "held_policy": cleaner.holding, "grasp_position_error_m": grasp_error,
               "grasp_rgb_pixel_fraction": (float(turquoise(obs["right_hand_camera_rgb"]).mean())
                                            if "right_hand_camera_rgb" in obs else 0.0),
               "ik_position_error_m": float(np.linalg.norm(right[:3,3]-target[:3,3])),
               "ik_rotation_error_rad": float(rotation_error(right, target)),
               "robot_fixture_force_n": dict(zip(("chamber", "lid", "table"), force_by_fixture.tolist())),
               "lid_open": float(lid[0]), "contact": bool(contact[0]),
               "face_time_s": dict(zip(task.WIPE_FACE_NAMES, times)),
               "points": metrics["points"], "process_score": metrics["process_score"]}
        file.write(json.dumps(row) + "\n")
        file.flush()
        if self.previous_state != cleaner.state:
            print(f"Stage 4 tick {tick}: {cleaner.state.name} {cleaner.failure or ''}", flush=True)
            self.previous_state = cleaner.state
        self.previous_sponge = sponge_xyz
        return stop
