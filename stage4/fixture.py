"""Local-only fixture setup. No scorer flags, references, or timers are assigned."""
import numpy as np


def seed_prerequisites(env, task, tick):
    """Prepare one real environment. tick() applies a neutral official action."""
    import torch
    from robofinals.utils.isaac_data_compat import as_torch

    if env.num_envs != 1:
        raise ValueError("The Stage 4 fixture supports a single environment")

    def ticks(seconds):
        for _ in range(int(np.ceil(seconds / env.step_dt))):
            tick()

    def old_position():
        return task._asset_pos_w(env, "Chamber002")[0].clone()

    def move_old(position):
        asset = env.scene["Chamber002"]
        root = as_torch(asset.data.root_pose_w).to(env.device).clone()
        root[0, :3] = position
        asset.write_root_pose_to_sim(root)
        asset.write_root_velocity_to_sim(torch.zeros((1, 6), device=env.device))

    def require(*names):
        points = task.get_process_score_metrics()["points"]
        missing = [name for name in names if not points[name]]
        if missing:
            raise RuntimeError(f"Fixture prerequisite missing from evaluator: {missing}")

    ticks(.60)
    resting = old_position()
    if not bool(task._ref_valid[0]) or float(torch.linalg.vector_norm(task._old_part_ref[0] - resting)) > .02:
        raise RuntimeError("Evaluator did not latch the settled old-part cavity reference")
    env_ids = torch.tensor([0], device=env.device, dtype=torch.long)
    task.chamber.set_joint_state(1., 1., env, task.chamber.lid_joint_names, env_ids=env_ids)
    ticks(1.30)
    require("1a_lid_lifted_1cm", "1b_lid_stable_open")

    lifted = resting.clone()
    lifted[2] += .10
    move_old(lifted)
    tick()
    require("2_part_lifted_1cm")

    x, y, _, rim = task._box_geometry()
    packed = env.scene.env_origins[0].clone()
    packed += torch.tensor([x, y, rim+.035], device=env.device)
    move_old(packed)
    ticks(2.0)
    require("3_part_in_box_stable")
    lid, _ = task._lid_state(env)
    if float(lid[0]) < .97:
        raise RuntimeError("Fixture requires the lid to remain nearly upright")
