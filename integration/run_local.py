"""Run replacement and closure against the released evaluator in local PhysX."""

import argparse
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from integration.motion import frames
from integration.wafer_contacts import WaferContacts
from stage4.controller import ChamberCleaner, State
from stage4.fixture import seed_prerequisites
from stage4.math3d import action, points, quaternion
from stage4.telemetry import Telemetry
from stage4.transit import LEFT_STOW, RIGHT_CARRY
from stage5.controller import WaferInstaller
from stage5.vision import SEAT


def save(path, data):
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("stage45", "stage5", "stage6", "combined", "transition"), default="combined",
                        help="stage45 runs cleaning and wafer installation in one episode")
    parser.add_argument("--diagnostic-state", action="store_true")
    parser.add_argument("--record", action="store_true")
    parser.add_argument("--render-on-demand", action="store_true",
                        help="Refresh cameras during visual observations in an unrecorded stage45 run")
    parser.add_argument("--handle-lid", action="store_true", help="Use the rear lid-handle diagnostic controller")
    parser.add_argument("--legacy-panel", action="store_true", help="Use the rear panel diagnostic controller")
    parser.add_argument("--guarded-push", action="store_true", help="Use the experimental force-feedback closure")
    parser.add_argument("--allow-lid-load", action="store_true", help="Exempt intentional left fingertip lid pushing from the local force stop")
    parser.add_argument("--lid-force-target", type=float, default=90.)
    parser.add_argument("--lid-force-limit", type=float)
    parser.add_argument("--guarded-compliance", action="store_true", help="Use a compliant left-arm contact servo")
    parser.add_argument("--render-every", type=int, default=1, help="Local camera render period in policy steps")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--rear-fixture", type=Path, help="Reuse a previously reached rear dock for isolated lid contact diagnostics")
    parser.add_argument("--left-fixture", type=Path, help="Reuse a previously reached left dock for isolated panel contact diagnostics")
    parser.add_argument("--fixture-lid-open", type=float, default=1., help="Initial normalized lid angle for isolated Stage 6 or a guarded combined test")
    parser.add_argument("--max-steps", type=int, default=18000)
    args, kit = parser.parse_known_args()
    if args.lid_force_target != 90. or args.lid_force_limit is not None:
        if not args.guarded_push or not args.allow_lid_load:
            parser.error("Custom lid forces require --guarded-push and --allow-lid-load")
    if not np.isfinite(args.lid_force_target) or args.lid_force_target <= 7.5:
        parser.error("--lid-force-target must be finite and greater than 7.5 N")
    if args.lid_force_limit is not None and (
            not np.isfinite(args.lid_force_limit) or args.lid_force_limit < args.lid_force_target):
        parser.error("--lid-force-limit must be finite and at least the target")
    run_cleaning = args.mode in ("stage45", "transition")
    cv2.setNumThreads(1)
    partial_install = args.guarded_push and args.mode == "combined" and args.fixture_lid_open != 1.
    if args.fixture_lid_open != 1. and (
            (args.mode != "stage6" and not partial_install) or not .4 <= args.fixture_lid_open < 1.):
        parser.error("--fixture-lid-open requires isolated Stage 6 or guarded combined mode and an opening in [.4, 1]")
    if args.guarded_push and (args.handle_lid or args.legacy_panel or args.mode in ("stage5", "stage45")):
        parser.error("--guarded-push requires a Stage 6 mode and excludes rear controllers")
    if args.allow_lid_load and not args.guarded_push:
        parser.error("--allow-lid-load requires --guarded-push")
    if args.guarded_compliance and not args.guarded_push:
        parser.error("--guarded-compliance requires --guarded-push")
    if args.rear_fixture and (args.mode != "stage6" or not (args.handle_lid or args.legacy_panel)):
        parser.error("--rear-fixture requires an isolated rear-controller diagnostic")
    if args.left_fixture and (args.mode != "stage6" or not args.diagnostic_state or args.handle_lid or args.legacy_panel or args.rear_fixture):
        parser.error("--left-fixture requires isolated left-panel diagnostics")
    if args.render_every < 1:
        parser.error("--render-every must be at least one policy step")
    if args.record and args.diagnostic_state:
        parser.error("--record requires the camera policy")
    if args.render_on_demand and (args.mode != "stage45" or args.record or args.diagnostic_state):
        parser.error("--render-on-demand requires the camera policy in an unrecorded stage45 run")
    output = args.output.resolve()
    output.mkdir(parents=True)
    config = json.loads((Path(__file__).resolve().parents[1] / "stage4/fixture_config.json").read_text())
    config.update(layout=str(Path(config["layout"]).resolve(strict=True)), seed=args.seed)
    path = output / "config.json"
    save(path, config)
    os.environ["ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA"] = "0.1"
    sys.argv = [sys.argv[0], "--eval_env_config", str(path), *kit]

    from robofinals.applications.eval.entrypoints import env_server
    from robofinals.distributed.eval_config import load_eval_config
    from robofinals.distributed.grpc_policy import _observation
    from robofinals.utils.isaac_data_compat import as_torch, sim_quat_raw_to_xyzw_torch
    from examples.policy_docker.example_policy import decode
    import torch

    app = recorder = force_feedback = None
    outcome = {"passed": False, "mode": args.mode, "diagnostic_state": args.diagnostic_state,
               "render_on_demand": args.render_on_demand,
               "render_every_policy_steps": args.render_every,
               "lid_controller": ("guarded_left_push" if args.guarded_push else "rear_handle" if args.handle_lid
                                  else "rear_panel" if args.legacy_panel else "left_panel")}
    try:
        app = env_server.make_env(load_eval_config(path), env_server.app_launcher_args)
        env = app.unwrapped
        task = env.cfg.isaaclab_arena_env.task
        if args.render_every > 1:
            env.cfg.sim.render_interval = env.cfg.decimation * args.render_every
        if env.action_space.shape[-1] != 19 or abs(env.step_dt - .02) > 1e-8:
            raise RuntimeError("Unexpected action dimensions or policy step duration")

        def read_obs(raw):
            if not args.diagnostic_state:
                return decode(_observation(raw, 1)[0])
            return {k: as_torch(v)[0].detach().cpu().numpy().copy() for k, v in raw["policy"].items()}

        WaferContacts.enable(env.scene.stage)
        raw, _ = app.reset()
        obs = read_obs(raw)
        if not args.diagnostic_state and not all(obs[k].std() > 2. for k in (
                "first_person_camera_rgb", "left_hand_camera_rgb", "right_hand_camera_rgb")):
            raise RuntimeError("Three nonblank cameras are required for policy validation")
        neutral = action(*frames(obs)[1])

        def tick(command=neutral):
            nonlocal raw, obs
            if recorder is not None:
                recorder.before_step(command[None])
            raw, _, terminated, truncated, _ = app.step(torch.as_tensor(command[None], device=env.device))
            obs = read_obs(raw)
            if recorder is not None:
                recorder.after_step(raw)
            return bool(terminated[0]), bool(truncated[0])

        seed_prerequisites(env, task, tick)
        outcome["fixture_seeded_stages"] = [1, 2, 3]
        if not run_cleaning:
            # Isolated fixture only. Every Stage 5/6 measurement still goes
            # through the released evaluator and its ordinary stability timers.
            task._point_flags[0, 4:10] = True
            outcome["fixture_seeded_stages"].append(4)

        def part_position():
            return (task._asset_pos_w(env, "Chamber002_01")[0] - env.scene.env_origins[0]).cpu().numpy()

        def fixture_part():
            asset = env.scene["Chamber002_01"]
            root = as_torch(asset.data.root_pose_w).clone()
            center = task._old_part_ref[0].clone()
            center[2] += .017
            root[0, :3] = center
            asset.write_root_pose_to_sim(root)
            asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
            for _ in range(125):
                tick()

        if args.mode == "stage6":
            fixture_part()
            outcome["fixture_seeded_stages"].append(5)

        if args.rear_fixture or args.left_fixture:
            from robofinals.utils.isaac_data_compat import isaaclab_asset_quat_buffers_xyzw
            from stage6.controller import DOCK

            with (args.rear_fixture or args.left_fixture).open() as trace:
                dock = next((row for row in map(json.loads, trace) if row.get("phase") == "observe"), None)
            if dock is None or dock["stage"] != 6 or max(dock["forces_n"]) >= 2.:
                raise ValueError("Contact fixture requires a previously reached, contact-free Stage 6 dock")
            robot = env.scene["robot"]
            root = as_torch(robot.data.root_pose_w).clone()
            if args.left_fixture:
                from stage6.left_side import DOCK as LEFT_DOCK

                if np.linalg.norm(np.asarray(dock["base_xyz"][:2]) - LEFT_DOCK[:2]) > .055:
                    raise ValueError("Left fixture was not measured at the validated dock")
                center_xyz = dock["base_xyz"]
                orientation = np.asarray(dock["base_xyz_xyzw"][3:])
            else:
                center_xyz = [DOCK[0], DOCK[1], dock["base_xyz"][2]]
                orientation = Rotation.from_euler("z", DOCK[2]).as_quat()
            root[0, :3] = torch.as_tensor(center_xyz, device=env.device, dtype=root.dtype) + env.scene.env_origins[0]
            if not isaaclab_asset_quat_buffers_xyzw():
                orientation = orientation[[3, 0, 1, 2]]
            root[0, 3:] = torch.as_tensor(orientation, device=env.device, dtype=root.dtype)
            joints = as_torch(robot.data.default_joint_pos).clone()
            joints[0, 49:70] += torch.as_tensor(dock["arm_joints"], device=env.device, dtype=joints.dtype)
            robot.write_root_pose_to_sim(root)
            robot.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))
            robot.write_joint_state_to_sim(joints, torch.zeros_like(joints))
            for _ in range(25):
                tick(action(LEFT_STOW, RIGHT_CARRY))
            outcome["fixture_seeded_robot_dock"] = True

        if args.fixture_lid_open < 1.:
            task.chamber.set_joint_state(args.fixture_lid_open, args.fixture_lid_open, env,
                                         task.chamber.lid_joint_names,
                                         env_ids=torch.tensor([0], device=env.device))
            hold = action(*frames(obs)[1])
            for _ in range(60):
                tick(hold)
            opening = float(task._lid_state(env)[0][0])
            outcome["fixture_seeded_lid_opening"] = opening
            if abs(opening - args.fixture_lid_open) > .01:
                raise RuntimeError("The isolated lid pose did not remain open during the fixture check")

        if args.record:
            from robofinals.applications.eval.episode_records import EpisodeRecords

            recorder = EpisodeRecords(output / "episodes", app, {"mode": args.mode})
            recorder.start(raw)

        diagnostics = Telemetry(env, task)
        if args.guarded_push:
            from stage6.force_feedback import PhysicsForceFeedback

            force_feedback = PhysicsForceFeedback(diagnostics, allow_lid_load=args.allow_lid_load)
            outcome["intentional_lid_load_exempt"] = args.allow_lid_load
            outcome["lid_force_target_n"] = args.lid_force_target
            outcome["lid_force_limit_n"] = args.lid_force_limit
            outcome.update(force_sample_period_s=env.physics_dt, lid_position_source="physx_hinge")
        wafer_contacts = WaferContacts(env)
        stage = 4 if run_cleaning else (6 if args.mode == "stage6" else 5)
        cleaner = None
        if stage == 4 and args.diagnostic_state:
            from stage4.planner import TABLE_SPONGE_Z

            sponge = env.scene["spongebody"]
            xyz = (task._asset_pos_w(env, "spongebody")[0] - env.scene.env_origins[0]).cpu().numpy()
            raw_quaternion = as_torch(sponge.data.root_pose_w)[0, 3:]
            q = sim_quat_raw_to_xyzw_torch(raw_quaternion).cpu().numpy()
            long_axis = Rotation.from_quat(q).apply([1., 0., 0.])
            seed = (np.array([xyz[0], xyz[1], TABLE_SPONGE_Z]), np.arctan2(long_axis[1], long_axis[0]))
            cleaner = ChamberCleaner(localizer=lambda *_: seed,
                                     verifier=lambda o: .15 < o["gripper_pos"][1] < 1.66)
        elif stage == 4:
            cleaner = ChamberCleaner()

        def part_orientation():
            root_pose = as_torch(env.scene["Chamber002_01"].data.root_pose_w)
            return sim_quat_raw_to_xyzw_torch(root_pose[0, 3:]).detach().cpu().numpy()

        def debug_wafer(*_):
            yaw = Rotation.from_quat(part_orientation()).as_euler("zyx")[0]
            return part_position().copy(), float(yaw)

        installer = WaferInstaller(locate=debug_wafer) if args.diagnostic_state else WaferInstaller()
        if partial_install:
            from stage6.left_side import FlankScene
        closer = None
        stop = None
        last = previous_physical = None
        peak = np.zeros(3)
        force_reduce = np.sum if args.guarded_push else np.max
        forces = force_reduce(diagnostics.forces(diagnostics.view), axis=0)
        if args.guarded_compliance:
            robot = env.scene["robot"]
            left_arm, _ = robot.find_joints("left_arm_joint[1-7]")
            stiffness = as_torch(robot.data.joint_stiffness)[:, left_arm].clone()
            damping = as_torch(robot.data.joint_damping)[:, left_arm].clone()
            outcome["left_contact_servo"] = {"stiffness_scale": .65, "damping_scale": .20}
        compliant = False
        peak_wafer_support = peak_wafer_unintended = 0.
        peak_retention = 0.
        stage5_points = ("5a_new_part_lifted_1cm", "5b_new_part_placed_stable")
        with (output / "telemetry.jsonl").open("w", buffering=1) as log:
            for index in range(args.max_steps):
                if stage == 4:
                    command = cleaner.step(obs)
                    if args.render_on_demand:
                        needs_camera = cleaner.state in (State.LOCALIZE_SPONGE, State.VERIFY_GRASP)
                        env.cfg.sim.render_interval = env.cfg.decimation if needs_camera else sys.maxsize
                    tick(command)
                    stop = diagnostics.record(log, index, cleaner, obs, command)
                    if stop or cleaner.state == State.RECOVERY:
                        stop = stop or cleaner.failure
                        break
                    if cleaner.done:
                        handoff = task.get_process_score_metrics()
                        outcome["stage4_handoff"] = handoff
                        if not all(handoff["points"][name] for name in task.POINT_NAMES[:10]):
                            stop = "Stage 4 ended without all ten prerequisite points"
                            break
                        stage = 5
                    continue
                if stage == 6 and closer is None:
                    from stage6.controller import LidCloser
                    from stage6.handle import HandleLidCloser

                    from stage6.left_push import LeftPushCloser

                    closer_type = HandleLidCloser if args.handle_lid else LidCloser if args.legacy_panel else LeftPushCloser
                    if args.guarded_push:
                        from stage6.guarded_push import GuardedLeftPush

                        closer_type = GuardedLeftPush
                    options = {"allow_lid_load": args.allow_lid_load} if args.guarded_push else {}
                    if args.guarded_push:
                        options.update(lid_force_target=args.lid_force_target,
                                       lid_force_limit=args.lid_force_limit)
                    if args.guarded_push or args.diagnostic_state:
                        options["observe"] = lambda *_: float(task._lid_state(env)[1][0])
                    closer = closer_type(**options)
                    if args.rear_fixture or args.left_fixture:
                        closer.change("observe")
                controller = installer if stage == 5 else closer
                if stage == 5 and partial_install:
                    # The partial-opening fixture needs the measured lid shape
                    # in every arm, base, and payload clearance check.
                    installer.scene = FlankScene(float(task._lid_state(env)[1][0]))
                position_before = part_position().copy()
                commanded_phase = controller.phase
                feedback = {**obs, "fixture_forces_n": forces} if stage == 6 and args.guarded_push else obs
                command = controller.step(feedback)
                if args.render_on_demand:
                    needs_camera = installer.phase in ("localize", "lift", "verify")
                    env.cfg.sim.render_interval = env.cfg.decimation if needs_camera else sys.maxsize
                if stage == 6 and args.guarded_compliance:
                    contact_phase = controller.phase in ("push", "retract")
                    if contact_phase != compliant:
                        robot.write_joint_stiffness_to_sim_index(
                            stiffness=stiffness * (.65 if contact_phase else 1.), joint_ids=left_arm)
                        robot.write_joint_damping_to_sim_index(
                            damping=damping * (.20 if contact_phase else 1.), joint_ids=left_arm)
                        compliant = contact_phase
                guarded_step = stage == 6 and force_feedback is not None
                if guarded_step:
                    force_feedback.begin()
                terminated, truncated = tick(command)
                substep_peak = force_feedback.finish() if guarded_step else None
                metrics = task.get_process_score_metrics()
                lid, angle = task._lid_state(env)
                current_root, current_wrists, _ = frames(obs)
                wrist = current_root @ current_wrists[1]
                link_forces = diagnostics.forces(diagnostics.view)
                forces = force_reduce(link_forces, axis=0)
                if substep_peak is not None and not terminated:
                    forces = np.maximum(forces, substep_peak)
                contact_links = {}
                contact_vectors = {}
                if diagnostics.paths is not None:
                    contact_links = {str(name): values.tolist() for name, values in zip(diagnostics.paths, link_forces)
                                     if values.max() > .05}
                    if contact_links:
                        matrix = diagnostics.view.get_contact_force_matrix(env.physics_dt)
                        vectors = as_torch(matrix).cpu().numpy().reshape(-1, 3, 3)
                        contact_vectors = {str(name): values.tolist() for name, values in zip(diagnostics.paths, vectors)
                                           if str(name) in contact_links}
                elif forces.max() > .05:
                    contact_links = {
                        name: values.tolist() for name, view in diagnostics.individual_views.items()
                        if (values := diagnostics.forces(view)[0]).max() > .05
                    }
                measured_forces = substep_peak if terminated and substep_peak is not None else forces
                physical_forces = not terminated or substep_peak is not None
                if physical_forces:
                    peak = np.maximum(peak, measured_forces)
                part = part_position()
                wafer_support = wafer_unintended = 0.
                if not terminated:
                    allow_support = (stage == 6 or commanded_phase in (
                        "lower", "unload", "release", "retract", "verify"
                    )) and np.linalg.norm(part - SEAT) < .060
                    wafer_support, wafer_unintended = wafer_contacts.read(allow_support)
                    peak_wafer_support = max(peak_wafer_support, wafer_support)
                    peak_wafer_unintended = max(peak_wafer_unintended, wafer_unintended)
                if terminated and previous_physical is not None:
                    # Isaac Lab auto-resets on official success. Keep the final
                    # pre-reset physical observation for the terminal checks.
                    outcome["last_physical_observation"] = previous_physical
                retention = None
                if getattr(controller, "held", False) and controller.grasp is not None:
                    retention = float(np.linalg.norm(points(wrist, controller.grasp[:3, 3]) - part))
                    peak_retention = max(peak_retention, retention)
                row = {
                    "tick": index, "stage": stage, "phase": controller.phase, "post_reset": terminated,
                    "failure": controller.failure, "commanded_phase": commanded_phase, "part_xyz": part.tolist(),
                    "part_quat_xyzw": part_orientation().tolist(),
                    "stability_s": task._hold_time[0, 2:4].cpu().tolist(),
                    "part_displacement_m": float(np.linalg.norm(part - position_before)),
                    "base_xyz": current_root[:3, 3].tolist(),
                    "wrist_xyz_xyzw": [*wrist[:3, 3], *quaternion(wrist)],
                    "gripper": float(obs["gripper_pos"][1]),
                    "left_gripper": float(obs["gripper_pos"][0]),
                    "base_xyz_xyzw": [*current_root[:3, 3], *quaternion(current_root)],
                    "left_wrist_xyz_xyzw": [*(current_root @ current_wrists[0])[:3, 3],
                                           *quaternion(current_root @ current_wrists[0])],
                    "forces_n": forces.tolist(),
                    "contact_links_n": contact_links, "contact_vectors_world_n": contact_vectors,
                    "wrists_root_xyz": [w[:3, 3].tolist() for w in current_wrists],
                    "targets_root_xyz": [command[:3].tolist(), command[7:10].tolist()],
                    "arm_joints": obs["joint_pos"][49:70].tolist(),
                    "lid_open": float(lid[0]), "lid_angle_rad": float(angle[0]),
                    "wafer_support_force_n": wafer_support, "wafer_unintended_force_n": wafer_unintended,
                    "retention_error_m": retention, "process_score": metrics["process_score"],
                }
                if args.allow_lid_load and guarded_step:
                    row["unintended_lid_force_n"] = force_feedback.unintended_lid_peak
                log.write(json.dumps(row) + "\n")
                current = stage, controller.phase
                if current != last:
                    print(f"Tick {index} Stage {stage}: {controller.phase} ({metrics['process_score']}/13)", flush=True)
                    last = current
                if stage == 5 and not partial_install and float(lid[0]) < .94:
                    stop = "Lid moved out of the verified open clearance during installation"
                stop_forces = measured_forces.copy()
                if args.allow_lid_load and guarded_step and commanded_phase == "push":
                    stop_forces[1] = force_feedback.unintended_lid_peak
                if physical_forces and (not np.isfinite(measured_forces).all()
                                        or not np.isfinite(stop_forces).all()
                                        or stop_forces.max() >= Telemetry.COLLISION_FORCE_N):
                    stop = f"Robot fixture contact guard: {stop_forces.tolist()}"
                if (stage == 6 and args.lid_force_limit is not None
                        and measured_forces[1] >= args.lid_force_limit):
                    stop = f"Lid force reached the {args.lid_force_limit:g} N experiment limit"
                if wafer_unintended > .25:
                    stop = f"Wafer came into unintended contact with the chamber or lid ({wafer_unintended:.2f} N)"
                if retention is not None and retention > .085:
                    stop = f"Wafer over 85 mm from predicted grasp ({retention:.3f} m)"
                if controller.failure or stop or truncated:
                    stop = stop or controller.failure or "Episode timed out"
                    break
                if stage == 5 and controller.done:
                    if not all(metrics["points"][name] for name in stage5_points):
                        stop = "Wafer controller finished without both evaluator points"
                        break
                    outcome["stage5_handoff"] = metrics
                    if args.mode in ("stage45", "stage5"):
                        outcome["passed"] = True
                        break
                    stage = 6
                    previous_physical = row
                    continue
                if stage == 6 and (controller.done or terminated):
                    terminal = previous_physical if terminated else row
                    seated = terminal is not None and np.linalg.norm(np.asarray(terminal["part_xyz"]) - SEAT) <= .050
                    safe = (controller.retracted and terminal is not None
                            and max(terminal["forces_n"]) < 2.
                            and min(wrist[2] for wrist in terminal["wrists_root_xyz"]) > 1.22)
                    outcome["passed"] = bool(safe and seated and metrics["points"]["6_lid_closed_stable"])
                    if not outcome["passed"]:
                        stop = "Evaluator episode ended before terminal retraction" if terminated else "Closure point missing"
                    break
                previous_physical = row
        outcome.update(stop_reason=stop or (None if outcome["passed"] else "Step limit reached"),
                       last_stage=stage, peak_robot_fixture_force_n=dict(zip(("chamber", "lid", "table"), peak.tolist())),
                       peak_grasp_retention_error_m=peak_retention,
                       peak_wafer_support_force_n=peak_wafer_support,
                       peak_wafer_unintended_force_n=peak_wafer_unintended)
        save(output / "metrics.json", task.get_process_score_metrics())
        print(outcome, flush=True)
    except BaseException as exc:
        outcome["error"] = str(exc)
        raise
    finally:
        save(output / "outcome.json", outcome)
        try:
            if force_feedback is not None:
                force_feedback.close()
            if recorder is not None:
                recorder.close()
        finally:
            try:
                if app is not None:
                    app.close()
            finally:
                if env_server.simulation_app is not None:
                    env_server.simulation_app.close()
    if not outcome["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
