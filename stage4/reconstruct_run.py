"""Join legacy telemetry and action logs with an explicitly estimated base trajectory."""
import argparse
import json
from pathlib import Path

import numpy as np

from .math3d import pose, quaternion


def yaw_matrix(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


def reconstruct(telemetry, commands):
    """Fit initial heading/translation using actual right XYZ and late tracking.

    Historical runs lack measured left pose, right orientation, and odometry.
    The estimated base is a command-integrated model, not an observation.
    """
    right_xyz = np.array([row["right_wrist_env_xyz"] for row in telemetry])
    errors = np.array([row["ik_position_error_m"] for row in telemetry])
    raw = np.array(commands)
    velocity, xy, yaw = np.zeros(3), np.zeros(2), 0.
    base_xy, base_yaw = [], []
    for command in raw[:,16:]:
        velocity += .1*(command-velocity)
        yaw += .02*velocity[2]
        xy += yaw_matrix(yaw) @ velocity[:2]*.02
        base_xy.append(xy.copy())
        base_yaw.append(yaw)
    model = np.array(base_xy) + np.array(
        [yaw_matrix(t) @ row[7:9] for row,t in zip(raw,base_yaw)])
    moving = np.flatnonzero(np.linalg.norm(raw[:,16:],axis=1)>1e-6)
    good = moving[errors[moving] < .007]
    a, b = model[good], right_xyz[good,:2]
    ac, bc = a-a.mean(0), b-b.mean(0)
    dot = (ac*bc).sum()
    cross = (ac[:,0]*bc[:,1]-ac[:,1]*bc[:,0]).sum()
    initial_yaw = np.arctan2(cross,dot)
    offset = b.mean(0) - yaw_matrix(initial_yaw) @ a.mean(0)
    root_z = np.median(right_xyz[good,2]-raw[good,9])
    residual = b - (a @ yaw_matrix(initial_yaw).T + offset)
    rows = []
    for i in range(142, len(raw)):
        angle = initial_yaw+base_yaw[i]
        root = pose([*(offset + yaw_matrix(initial_yaw) @ base_xy[i]), root_z],
                    [0,0,np.sin(angle/2),np.cos(angle/2)])
        goals = [root @ pose(raw[i,j:j+3], raw[i,j+3:j+7]) for j in (0,7)]
        rows.append({"tick": i, "state": telemetry[i]["state"], "phase": telemetry[i]["phase"],
                     "base_estimated_xyz": root[:3,3].tolist(), "base_estimated_heading_rad": float(angle),
                     "command_wrist_root_xyz_xyzw": [raw[i,:7].tolist(), raw[i,7:14].tolist()],
                     "estimated_world_wrist_targets_xyz_xyzw": [
                         [*t[:3,3].tolist(), *quaternion(t).tolist()] for t in goals],
                     "right_wrist_measured_xyz": right_xyz[i].tolist(),
                     "right_wrist_position_tracking_error_m": float(errors[i]),
                     "right_wrist_rotation_tracking_error_rad": telemetry[i]["ik_rotation_error_rad"],
                     "left_wrist_measurement_available": False, "right_wrist_quaternion_available": False})
    return {"model": "nominal exponential wheel smoothing and 2D right-wrist position fit",
            "fit_samples": len(good), "fit_rms_m": float(np.sqrt(np.mean(np.sum(residual**2,axis=1)))),
            "rows": rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    telem = [json.loads(v) for v in (args.run/"telemetry.jsonl").read_text().splitlines()]
    events = next(args.run.glob("episodes/*/env_0000/episode_000000/events.jsonl"))
    commands = [v["values"] for v in map(json.loads, events.read_text().splitlines())
                if v["type"] == "action"]
    if len(telem) != len(commands):
        raise ValueError("Mismatched action/telemetry length")
    args.output.write_text(json.dumps(reconstruct(telem,commands),indent=2)+"\n")


if __name__ == "__main__":
    main()
