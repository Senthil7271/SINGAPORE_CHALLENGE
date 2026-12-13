"""Replay organizer Stage 6 actions in the released local evaluator."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

from integration.run_local import save


EPISODE = "ChamberServiceTask_1793168616115074"
SOURCE_SHA256 = "9d6678f0e7839a38f6ca36ce82a2e68bc9215bb7070ebb4c831b609b6f0e5382"
SOURCE_REVISION = "b53d7a5b1ff5e9b401d2e0cb1cd4f138e9afbb59"
POINT = "6_lid_closed_stable"


def open_source(archive):
    with archive.open("rb") as file:
        archive_sha = hashlib.file_digest(file, "sha256").hexdigest()
    if archive_sha != SOURCE_SHA256:
        raise ValueError(f"Expected the pinned organizer archive for {EPISODE}")
    with tarfile.open(archive, "r:gz") as tar:
        with tar.extractfile(f"{EPISODE}/galbot_success.hdf5") as member:
            hdf = io.BytesIO(member.read())
    return h5py.File(hdf)


def check_start(demo, start):
    if not 1 <= start < len(demo["actions"]):
        raise ValueError("Start must follow a recorded state and leave at least one action")


def load_motion(archive, start):
    with open_source(archive) as file:
        demo = file["data/demo_0"]
        check_start(demo, start)
        metadata = json.loads(file["data"].attrs["env_args"])
        state = {
            kind: {name: {key: values[start - 1:start] for key, values in asset.items()}
                   for name, asset in assets.items()}
            for kind, assets in demo["states"].items()
        }
        actions = demo["actions"][start:]
        if actions.shape[1:] != (20,) or not np.isfinite(actions).all():
            raise ValueError("Invalid organizer Galbot actions")
        # Map the source wrist rotations to the evaluator's XYZW convention.
        # This mapping matches the released wrist observations in the root frame.
        for offset in (0, 7):
            actions[:, offset + 3:offset + 7] = actions[:, [offset + i for i in (6, 5, 4, 3)]] * [-1, -1, 1, 1]
        # The evaluator latches the original part after 0.5 seconds at 50 Hz.
        old_part = demo["states/rigid_object/Chamber002/root_pose"][25, :3]
        base = demo["states/articulation/robot/root_pose"][start - 1:]
        wrists = demo["obs/eef_pos"][start:]
    return metadata, state, actions, old_part, base, wrists


def export_motion(archive, destination, start):
    """Write the source movement window in the organizer's HDF5 layout."""
    with open_source(archive) as source:
        recorded = source["data/demo_0"]
        check_start(recorded, start)
        rows = len(recorded["actions"]) - start
        with h5py.File(destination, "x") as target:
            target.attrs.update(source.attrs)
            target.attrs.update(source_episode=EPISODE, source_revision=SOURCE_REVISION,
                                source_sha256=SOURCE_SHA256, source_first_action_row=start,
                                source_initial_state_row=start - 1)
            data = target.create_group("data")
            data.attrs.update(source["data"].attrs)
            data.attrs["total"] = rows
            demo = data.create_group("demo_0")
            demo.attrs["num_samples"] = rows
            fields = ("actions", "processed_actions", "joint_targets", "states", "obs/joint_pos",
                      "obs/joint_vel", "obs/eef_pos", "obs/eef_quat", "obs/gripper_pos")

            def copy_rows(path, node, selection):
                if isinstance(node, h5py.Dataset):
                    demo.create_dataset(path, data=node[selection], compression="gzip").attrs.update(node.attrs)

            for path in fields:
                node = recorded[path]
                if isinstance(node, h5py.Dataset):
                    copy_rows(path, node, slice(start, None))
                else:
                    node.visititems(lambda name, value: copy_rows(f"{path}/{name}", value, slice(start, None)))
            recorded["states"].visititems(
                lambda name, value: copy_rows(f"initial_state/{name}", value, slice(start - 1, start))
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--start", type=int, default=4220, help="First action row (zero-based)")
    parser.add_argument("--record", action="store_true", help="Record the three camera streams")
    parser.add_argument("--export-only", action="store_true", help="Write the source movement window without launching Isaac Sim")
    args, kit_args = parser.parse_known_args()
    output = args.output.resolve()
    if args.export_only:
        output.mkdir(parents=True, exist_ok=True)
        export_motion(args.archive, output / "movement.hdf5", args.start)
        return 0
    metadata, state, actions, old_part, base, wrists = load_motion(args.archive, args.start)
    output.mkdir(parents=True)
    config = json.loads((Path(__file__).resolve().parents[1] / "stage4/fixture_config.json").read_text())
    config.update(layout=str(Path(config["layout"]).resolve(strict=True)), seed=metadata["seed"],
                  replay_cfgs={"add_camera_to_observation": args.record})
    config_path = output / "config.json"
    save(config_path, config)
    sys.argv = [sys.argv[0], "--eval_env_config", str(config_path), *kit_args]

    from robofinals.applications.eval.entrypoints import env_server
    from robofinals.distributed.eval_config import load_eval_config
    from robofinals.utils.isaac_data_compat import as_torch, sim_quat_raw_to_xyzw_torch
    import torch

    from integration.wafer_contacts import WaferContacts
    from stage4.telemetry import Telemetry

    outcome = {"episode": EPISODE, "source_revision": SOURCE_REVISION, "source_sha256": SOURCE_SHA256,
               "initial_state_row": args.start - 1, "first_action_row": args.start,
               "fixture_seeded_stages": [1, 2, 3, 4, 5], "passed": False}
    app = recorder = None
    try:
        app = env_server.make_env(load_eval_config(config_path), env_server.app_launcher_args)
        env = app.unwrapped
        task = env.cfg.isaaclab_arena_env.task
        if not np.isclose(env.step_dt, metadata["sim_args"]["dt"] * metadata["sim_args"]["decimation"]):
            raise RuntimeError("The evaluator and organizer demonstration have different timesteps")
        WaferContacts.enable(env.scene.stage)
        initial = {kind: {name: {key: torch.as_tensor(value, device=env.device) for key, value in asset.items()}
                          for name, asset in assets.items()}
                   for kind, assets in state.items()}
        raw, _ = app.reset_to(initial, is_relative=True)
        seat = torch.as_tensor(old_part, device=env.device) + env.scene.env_origins[0]
        part_start = task._asset_pos_w(env, "Chamber002_01")[0]
        opening, _ = task._lid_state(env)
        if float(opening[0]) < task.LID_OPEN_THRESHOLD or (
                float(torch.linalg.vector_norm(part_start - seat)) > task.NEW_PART_PLACE_DISTANCE_M):
            raise ValueError("The replay must start with an open lid and seated replacement")

        if args.record:
            from robofinals.applications.eval.episode_records import EpisodeRecords

            recorder = EpisodeRecords(output / "episodes", app, outcome)
            recorder.start(raw)
        robot = env.scene["robot"]
        origin = env.scene.env_origins[0].cpu().numpy()
        base_yaw = Rotation.from_quat(base[:, 3:]).as_euler("xyz")[:, 2]
        contacts = Telemetry(env, task)
        wafer = WaferContacts(env)
        peak = np.zeros(3)
        peak_unintended = 0.
        last = None
        with (output / "telemetry.jsonl").open("w", buffering=1) as log:
            for index, action in enumerate(actions):
                frame = index + args.start
                current = as_torch(robot.data.root_pose_w)[0]
                q = sim_quat_raw_to_xyzw_torch(current[3:]).cpu().numpy()
                rotation = Rotation.from_quat(q)
                position = current[:3].cpu().numpy() - origin
                desired_world = ((base[index + 1, :3] - base[index, :3]) / env.step_dt
                                 + 8. * (base[index, :3] - position))
                vx, vy = np.clip(rotation.inv().apply(desired_world)[:2], -.85, .85)
                yaw = rotation.as_euler("xyz")[2]
                yaw_error = (base_yaw[index] - yaw + np.pi) % (2 * np.pi) - np.pi
                yaw_step = (base_yaw[index + 1] - base_yaw[index] + np.pi) % (2 * np.pi) - np.pi
                wz = np.clip(yaw_step / env.step_dt + 8. * yaw_error, -1.3, 1.3)
                action = action.copy()
                action[16:20] = [vx - vy - wz, vx + vy + wz, vx + vy - wz, vx - vy + wz]
                if recorder is not None:
                    recorder.before_step(action[None])
                raw, _, terminated, truncated, _ = app.step(torch.as_tensor(action[None], device=env.device))
                if index == 0:
                    # The evaluator clears its buffers on the first live episode step.
                    task._point_flags[0, :12] = True
                metrics = task.get_process_score_metrics()
                if bool(terminated[0]) or bool(truncated[0]):
                    break
                if recorder is not None:
                    recorder.after_step(raw)
                opening, angle = task._lid_state(env)
                part = task._asset_pos_w(env, "Chamber002_01")[0]
                seat_error = float(torch.linalg.vector_norm(part - seat))
                forces = contacts.forces(contacts.view).max(axis=0)
                support, unintended = wafer.read(seat_error <= task.NEW_PART_PLACE_DISTANCE_M)
                if not np.isfinite(forces).all():
                    raise RuntimeError("Nonfinite robot–fixture contact telemetry")
                peak = np.maximum(peak, forces)
                peak_unintended = max(peak_unintended, unintended)
                last = {"action_row": frame, "lid_open": float(opening[0]), "lid_angle_deg": float(torch.rad2deg(angle[0])),
                        "seat_error_m": seat_error, "forces_n": forces.tolist(), "wafer_support_force_n": support,
                        "wafer_unintended_force_n": unintended,
                        "base_xyz": as_torch(robot.data.root_pos_w)[0].tolist(),
                        "source_base_xyz": base[index + 1, :3].tolist(),
                        "wrist_xyz": as_torch(raw["policy"]["eef_pos"])[0].tolist(),
                        "source_wrist_xyz": wrists[index].tolist()}
                log.write(json.dumps(last) + "\n")
                if (frame - args.start) % 25 == 0:
                    print(f"Frame {frame} lid {last['lid_angle_deg']:.2f} deg, seat {seat_error:.3f} m", flush=True)
                if metrics["points"][POINT]:
                    break
        outcome.update(last_physical_observation=last, last_action_row=frame,
                       peak_robot_fixture_force_n=dict(zip(("chamber", "lid", "table"), peak.tolist())),
                       peak_wafer_unintended_force_n=peak_unintended)
        outcome["passed"] = bool(metrics["points"][POINT] and last is not None
                                 and last["seat_error_m"] <= task.NEW_PART_PLACE_DISTANCE_M)
        save(output / "metrics.json", metrics)
    except BaseException as exc:
        outcome["error"] = str(exc)
        raise
    finally:
        save(output / "outcome.json", outcome)
        try:
            if recorder is not None:
                recorder.close()
        finally:
            try:
                if app is not None:
                    app.close()
            finally:
                if env_server.simulation_app is not None:
                    env_server.simulation_app.close()
    return 0 if outcome["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
