"""Run opening, extraction, packing, cleaning, replacement and closure in one reset."""

import argparse
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-steps", type=int, default=33000)
    parser.add_argument("--keep-open", action="store_true", help="Keep the simulator viewport open after the attempt")
    parser.add_argument("--tail-render-every", type=int, default=3)
    args, kit = parser.parse_known_args()
    if args.tail_render_every < 1 or args.max_steps < 1:
        parser.error("--tail-render-every and --max-steps must be positive")
    output = args.output.resolve()
    output.mkdir(parents=True)
    config_path = output / "chamber.json"
    config_path.write_text(json.dumps({
        "task": "ChamberServiceTask", "robot": "Galbot-Mobile", "layout": str(args.layout.resolve()),
        "scene_backend": "local", "task_backend": "local", "device": "cpu",
        "num_envs": 1, "seed": args.seed, "physics_backend": "physx", "enable_full_local_scene": True,
        "replay_cfgs": {"add_camera_to_observation": True},
    }, indent=2))
    sys.path.append(str(args.upstream.resolve(strict=True)))
    sys.argv = [sys.argv[0], "--eval_env_config", str(config_path), *kit]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("ROBOFINALS_EVAL_CPU_THREADS", "8")
    os.environ.setdefault("ECM_LOCAL_LID_TRACE", "1")
    os.environ.setdefault("ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA", "0.1")

    from robofinals.applications.eval.entrypoints import env_server
    from robofinals.applications.eval.episode_records import EpisodeRecords
    from robofinals.distributed.eval_config import load_eval_config
    from robofinals.utils.isaac_data_compat import as_torch
    import examples.policy_docker
    policy_path = Path(__file__).resolve().parents[2] / "ECM Setup Procedure/examples/policy_docker"
    examples.policy_docker.__path__ = [str(policy_path), *examples.policy_docker.__path__]
    from examples.policy_docker.chamber_open_bimanual import policy_class
    from integration.wafer_contacts import WaferContacts
    from stage4.controller import ChamberCleaner, State
    from stage4.telemetry import Telemetry
    from stage5.controller import WaferInstaller, SEAT
    from stage6.force_feedback import PhysicsForceFeedback
    from stage6.guarded_push import GuardedLeftPush
    import cv2
    import torch

    cv2.setNumThreads(1)

    FullServiceCleaner = ChamberCleaner

    app = records = force_feedback = None
    status = 1
    outcome = {"passed": False, "seed": args.seed, "fixture_seeded_stages": [],
               "parked_lid_feedback": "simulator hinge angle after both wrists clear",
               "stage6_feedback": "simulator hinge angle and contact forces",
               "stage6_intended_left_fingertip_load_exempt_during_push": True,
               "stage6_left_contact_servo_scales": {"stiffness": .65, "damping": .20}}
    try:
        app = env_server.make_env(load_eval_config(config_path), env_server.app_launcher_args)
        env = app.unwrapped
        task = env.cfg.isaaclab_arena_env.task
        WaferContacts.enable(env.scene.stage)
        raw, _ = app.reset()
        diagnostics = Telemetry(env, task)
        wafer_contacts = WaferContacts(env)
        records = EpisodeRecords(output / "episodes", app, outcome)
        records.start(raw)
        front_type = policy_class(extract=True, park_lid=True, pack=True, lid_release="organizer-contact")

        class OpeningAndPacking(front_type):
            def lid_angle(self, obs, orientation, origin, hinge, frame):
                if self.phase == "verify_parked_lid" or self.lid_parked:
                    return self.measured_lid_degrees
                return super().lid_angle(obs, orientation, origin, hinge, frame)

        controller = OpeningAndPacking(robust_align=True)
        stage = 3
        last_phase = None
        force = np.zeros(3)
        peak = np.zeros(3)
        peak_unintended_lid = 0.
        peak_unintended_wafer = 0.
        previous_physical = None
        compliant = False
        cleaning_retry = False
        robot = env.scene["robot"]
        arm, _ = robot.find_joints("left_arm_joint[1-7]")
        stiffness = as_torch(robot.data.joint_stiffness)[:, arm].clone()
        damping = as_torch(robot.data.joint_damping)[:, arm].clone()
        tail_interval = env.cfg.decimation * args.tail_render_every
        outcome["handoffs"] = []

        with (output / "telemetry.jsonl").open("w", buffering=1) as trace:
            for step in range(1, args.max_steps + 1):
                obs = {key: as_torch(value)[0].detach().cpu().numpy()
                       for key, value in raw["policy"].items()}
                if stage == 3:
                    controller.measured_lid_degrees = float(torch.rad2deg(task._lid_state(env)[1][0]))
                if stage == 6:
                    obs["fixture_forces_n"] = force
                commanded_phase = getattr(controller, "phase", None)
                command = controller.step(obs)
                phase = controller.state.name if stage == 4 else controller.phase
                if phase != last_phase or step % 250 == 0:
                    print(f"Step {step}, Stage {stage}: {phase}, score {task._process_score[0].item()}/13",
                          flush=True)
                    last_phase = phase
                env.cfg.sim.render_interval = (
                    env.cfg.decimation
                    if stage == 3 or phase in {"LOCALIZE_SPONGE", "VERIFY_GRASP", "localize", "lift", "verify"}
                    else tail_interval
                )
                if stage == 6:
                    contact_phase = phase in {"push", "retract"}
                    if compliant != contact_phase:
                        robot.write_joint_stiffness_to_sim_index(
                            stiffness=stiffness * (.65 if contact_phase else 1.), joint_ids=arm)
                        robot.write_joint_damping_to_sim_index(
                            damping=damping * (.20 if contact_phase else 1.), joint_ids=arm)
                        compliant = contact_phase
                    force_feedback.begin()

                if command.shape != (19,) or not np.isfinite(command).all():
                    raise ValueError(f"Invalid Stage {stage} command at step {step}")
                applied = command.copy()
                for indices in (slice(3, 7), slice(10, 14)):
                    norm = np.linalg.norm(applied[indices].astype(np.float64))
                    if norm < 1e-6:
                        raise ValueError(f"Invalid wrist rotation at step {step}")
                    applied[indices] /= norm
                records.before_step(command[None], applied_action=applied[None])
                raw, _, terminated, truncated, _ = app.step(torch.as_tensor(applied[None], device=env.device))
                terminal = bool(terminated[0] or truncated[0])
                if stage == 6:
                    force = force_feedback.finish()
                    peak = np.maximum(peak, force)
                    peak_unintended_lid = max(peak_unintended_lid, force_feedback.unintended_lid_peak)
                if terminal:
                    outcome["last_physical_observation"] = previous_physical
                    break
                records.after_step(raw)

                points = task._point_flags[0].tolist()
                score = sum(points)
                lid = float(task._lid_state(env)[0][0])
                replacement = (task._asset_pos_w(env, "Chamber002_01")[0] - env.scene.env_origins[0]).cpu().numpy()
                row = {"step": step, "stage": stage, "phase": phase, "score": score,
                       "lid_open_fraction": lid, "replacement_xyz_m": replacement.tolist()}
                stop = None

                if stage == 3 and phase in {"grasp_failed", "park_failed", "packing_failed"}:
                    stop = f"Opening, extraction or packing stopped at {phase}"
                if stage == 3 and step >= 900 and phase == "align":
                    stop = "The opening controller could not localize and dock at the chamber"
                if stage == 4:
                    stop = diagnostics.record(trace, step, controller, obs, command)
                    stop = stop or controller.failure
                if stage >= 5:
                    if stage == 5:
                        force = diagnostics.forces(diagnostics.view).max(axis=0)
                        peak = np.maximum(peak, force)
                    guarded_force = force.copy()
                    if stage == 6 and commanded_phase == "push":
                        guarded_force[1] = force_feedback.unintended_lid_peak
                    if not np.isfinite(guarded_force).all() or guarded_force.max() >= Telemetry.COLLISION_FORCE_N:
                        stop = f"Fixture contact guard: {guarded_force.tolist()}"
                    support = ((stage == 6 or commanded_phase in {"lower", "unload", "release", "retract", "verify"})
                               and np.linalg.norm(replacement - SEAT) < .060)
                    _, unintended = wafer_contacts.read(support)
                    peak_unintended_wafer = max(peak_unintended_wafer, unintended)
                    if unintended > .25:
                        stop = f"Unintended replacement contact: {unintended:.2f} N"
                    if stage == 5 and lid < .94:
                        stop = "Lid moved out of the installation clearance"
                    stop = stop or controller.failure
                    row.update(forces_n=force.tolist(), unintended_wafer_contact_n=unintended)
                if stage != 4:
                    trace.write(json.dumps(row) + "\n")
                previous_physical = row

                if stop:
                    outcome["stop_reason"] = stop
                    break
                if stage == 3 and phase == "packing_done" and controller.phase_age >= 45:
                    if not all(points[:4]):
                        outcome["stop_reason"] = "Packing finished without all four prerequisite points"
                        break
                    controller = FullServiceCleaner()
                    stage = 4
                elif stage == 4 and controller.done and controller.state == State.COMPLETE:
                    if not all(points[:10]):
                        missing = [face for face, credited in zip(task.WIPE_FACE_NAMES, points[5:10]) if not credited]
                        if cleaning_retry or not missing or not all(points[:5]):
                            outcome["stop_reason"] = "Cleaning finished without all six cleaning points"
                            break
                        cleaning_retry = True
                        controller = FullServiceCleaner(order=missing)
                        outcome["retried_cleaning_faces"] = missing
                        print(f"Cleaning will revisit uncredited faces: {missing}", flush=True)
                        continue
                    controller = WaferInstaller()
                    stage = 5
                elif stage == 5 and controller.done:
                    if not all(points[:12]):
                        outcome["stop_reason"] = "Replacement finished without both evaluator points"
                        break
                    force_feedback = PhysicsForceFeedback(diagnostics, allow_lid_load=True)
                    force = diagnostics.forces(diagnostics.view).sum(axis=0)
                    controller = GuardedLeftPush(observe=lambda *_: float(task._lid_state(env)[1][0]),
                                                 allow_lid_load=True)
                    stage = 6
                elif stage == 6 and controller.done:
                    break
                if stage != row["stage"]:
                    outcome["handoffs"].append({"after_stage": row["stage"], "step": step, "score": score})
                    print(f"Handoff to Stage {stage} at step {step}, score {score}/13", flush=True)

        metrics = task.get_checker_results()
        score = metrics["chamber_process"]["process_score"]
        retracted = stage == 6 and controller.retracted
        seated = previous_physical is not None and np.linalg.norm(
            np.asarray(previous_physical["replacement_xyz_m"]) - SEAT
        ) <= .050
        outcome.update(passed=bool(score == 13 and retracted and seated and not outcome.get("stop_reason")),
                       final_stage=stage, final_phase=phase, steps=step, process_score=score,
                       peak_tail_forces_n=peak.tolist(), peak_unintended_lid_force_n=peak_unintended_lid,
                       peak_unintended_wafer_force_n=peak_unintended_wafer)
        if not outcome["passed"]:
            outcome.setdefault("stop_reason", "Full service did not reach a verified 13/13 completion")
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
        (output / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
        print(json.dumps(outcome), flush=True)
        status = 0 if outcome["passed"] else 1
    except Exception:
        traceback.print_exc()
    finally:
        if force_feedback is not None:
            force_feedback.close()
        if records is not None:
            records.close()
        if args.keep_open and app is not None and env_server.simulation_app is not None:
            print("Attempt ended. Keeping the scene open for inspection. Close the simulator window to exit.", flush=True)
            app.unwrapped.sim.pause()
            while env_server.simulation_app.is_running():
                env_server.simulation_app.update()
        if app is not None:
            app.close()
        if env_server.simulation_app is not None:
            env_server.simulation_app.close(exit_code=status)
    return status


if __name__ == "__main__":
    sys.exit(main())
