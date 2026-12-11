"""Opt-in Isaac Sim fixture runner, for use after runtime setup is authorized."""
import argparse
import json
import os
from pathlib import Path
import sys

from .controller import ChamberCleaner, State, stage1_frames
from .fixture import seed_prerequisites
from .math3d import action
from .telemetry import Telemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--max-steps", type=int, default=4500)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--limit", choices=("approach", "floor", "x_neg", "all"), default="approach")
    parser.add_argument("--record", action="store_true", help="Record official head and wrist RGB streams")
    parser.add_argument("--seed", type=int, default=1)
    args, kit_args = parser.parse_known_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = json.loads(Path(__file__).with_name("fixture_config.json").read_text())
    config["layout"] = str(Path(config["layout"]).resolve(strict=True))
    config["seed"] = args.seed
    path = output / "config.json"
    path.write_text(json.dumps(config, indent=2) + "\n")
    os.environ["ROBOFINALS_GALBOT_WHEEL_SMOOTHING_ALPHA"] = "0.1"
    # The released entrypoint parses its own CLI at import, before make_env starts Kit.
    sys.argv = [sys.argv[0], "--eval_env_config", str(path), *kit_args]
    from robofinals.applications.eval.entrypoints import env_server
    from robofinals.distributed.eval_config import load_eval_config
    from robofinals.distributed.grpc_policy import _observation
    from examples.policy_docker.example_policy import decode
    import torch

    app = recorder = None
    try:
        app = env_server.make_env(load_eval_config(path), env_server.app_launcher_args)
        import inspect
        from robofinals.data import robofinals_DATA_PATH
        env = app.unwrapped
        task = env.cfg.isaaclab_arena_env.task
        raw, _ = app.reset()
        obs = decode(_observation(raw, 1)[0])
        _, wrists, _, _ = stage1_frames(obs)
        neutral = action(*wrists)

        def tick(command=neutral):
            nonlocal obs, raw
            if recorder is not None:
                recorder.before_step(command[None])
            raw, _, terminated, truncated, _ = app.step(torch.as_tensor(command[None], device=env.device))
            if bool(terminated[0]) or bool(truncated[0]):
                raise RuntimeError("Fixture episode ended before the local test stopped")
            obs = decode(_observation(raw, 1)[0])
            if recorder is not None:
                recorder.after_step(raw)

        task_path = Path(inspect.getfile(type(task))).resolve()
        local_repo = Path(__file__).resolve().parents[1]
        for source in (task_path, Path(robofinals_DATA_PATH).resolve(), Path(config["layout"])):
            if not source.is_relative_to(local_repo):
                raise RuntimeError(f"Evaluator resolved outside dev2 checkout: {source}")
        if env.action_space.shape[-1] != 19 or abs(env.step_dt - .02) > 1e-8:
            raise RuntimeError(f"Unexpected evaluator action interface: {env.action_space}, dt={env.step_dt}")
        seed_prerequisites(env, task, tick)
        metrics = task.get_process_score_metrics()
        snapshot = {"task_source": str(task_path), "asset_root": str(robofinals_DATA_PATH),
                    "layout": config["layout"], "action_dimension": 19, "step_dt": env.step_dt,
                    "lid_open": float(task._lid_state(env)[0][0]),
                    "old_part_ref": task._old_part_ref[0].detach().cpu().tolist(),
                    "old_part_position": task._asset_pos_w(env, "Chamber002")[0].detach().cpu().tolist(),
                    "camera": {k: {"shape": list(v.shape), "std": float(v.std())}
                               for k, v in obs.items() if k.endswith("_rgb")},
                    "metrics": metrics}
        (output / "smoke.json").write_text(json.dumps(snapshot, indent=2, default=str) + "\n")
        if len(snapshot["camera"]) != 3 or any(v["std"] < 2 for v in snapshot["camera"].values()):
            raise RuntimeError("Missing or blank smoke-test camera")
        if args.smoke_only:
            import cv2
            for camera in snapshot["camera"]:
                cv2.imwrite(str(output / f"{camera}.png"), cv2.cvtColor(obs[camera], cv2.COLOR_RGB2BGR))
            return
        if args.record:
            from robofinals.applications.eval.episode_records import EpisodeRecords

            recorder = EpisodeRecords(output / "episodes", app, {"mode": "local_stage4_fixture"})
            recorder.start(raw)
        cleaner = ChamberCleaner()
        diagnostics = Telemetry(env, task)
        stop = None
        with (output / "telemetry.jsonl").open("w") as log:
            for index in range(args.max_steps):
                command = cleaner.step(obs)
                tick(command)
                stop = diagnostics.record(log, index, cleaner, obs, command)
                approach_ok = args.limit == "approach" and cleaner.above_rim_ready
                floor_ok = args.limit == "floor" and "floor" in cleaner.completed_passes
                x_neg_ok = args.limit == "x_neg" and "x_neg" in cleaner.completed_passes
                if stop or approach_ok or floor_ok or x_neg_ok or cleaner.done or (cleaner.state == State.RECOVERY and cleaner.age >= 150):
                    break
        metrics = task.get_process_score_metrics()
        (output / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str) + "\n")
        reached = {"approach": cleaner.above_rim_ready and metrics["points"]["4a_sponge_picked_up"],
                   "floor": "floor" in cleaner.completed_passes and metrics["points"]["4b_wipe_floor"],
                   "x_neg": ({"floor", "x_neg"}.issubset(cleaner.completed_passes)
                             and metrics["points"]["4a_sponge_picked_up"]
                             and metrics["points"]["4b_wipe_floor"]
                             and metrics["points"]["4b_wipe_wall_x_neg"]
                             and cleaner.holding),
                   "all": cleaner.done and metrics["stage_scores"]["4. Wiping of the chamber"] == 6}
        passed = not stop and reached[args.limit]
        result = {"passed": passed, "limit": args.limit, "stop_reason": stop or cleaner.failure,
                  "state": cleaner.state.name, "completed_passes": cleaner.completed_passes}
        (output / "outcome.json").write_text(json.dumps(result, indent=2) + "\n")
        print(f"Stage 4 outcome: {result}", flush=True)
        if not passed:
            raise SystemExit(1)
    finally:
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


if __name__ == "__main__":
    main()
