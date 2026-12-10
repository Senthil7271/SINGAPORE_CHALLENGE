"""Extract pose seeds from the organizer HDF5 with the project HDF5 dependency."""
import argparse
import json
from pathlib import Path

import numpy as np

from .math3d import inverse, pose, quaternion

WINDOWS = {
    "floor": (2424, 2482), "x_neg": (1545, 1590), "x_pos": (2752, 2785),
    "y_neg": (2948, 3010), "y_pos": (1879, 1947),
}
TOOL_TO_LINK = np.diag([1., -1., -1., 1.])


def extract(read):
    sponge = read("states/rigid_object/spongebody/root_pose")
    robot = read("states/articulation/robot/root_pose")
    chamber = read("states/articulation/Chamber001_01/root_pose")
    lid = read("states/articulation/Chamber001_01/joint_position")
    eef_pos, eef_quat = read("obs/eef_pos"), read("obs/eef_quat")
    actions = read("actions")

    def wrist(i):
        return pose(eef_pos[i, 1], eef_quat[i, 1]) @ TOOL_TO_LINK

    def pack(t):
        return {"xyz": t[:3,3].round(7).tolist(), "xyzw": quaternion(t).round(7).tolist()}

    grasp = inverse(wrist(1350)) @ pose(sponge[1350,:3], sponge[1350,3:])
    grasp[:3,3] = np.median([
        (inverse(wrist(i)) @ pose(sponge[i,:3], sponge[i,3:]))[:3,3]
        for i in range(1300, 1420)
    ], axis=0)
    faces = {}
    for key, (start, end) in WINDOWS.items():
        candidates = []
        for i in (start, (start + end)//2, end):
            local = inverse(pose(chamber[i,:3], chamber[i,3:]))
            candidates.append({
                "row": i, "sponge": pack(local @ pose(sponge[i,:3], sponge[i,3:])),
                "wrist": pack(local @ wrist(i)),
                "base": pack(local @ pose(robot[i,:3], robot[i,3:])),
            })
        faces[key] = {"rows": [start, end], "candidates": candidates}
    return {
        "episode": "ChamberServiceTask_1793077412860260",
        "sha256": "e6db68dc5104926cba3603228e1f673863b0d942407f538859cc6df5ff7ffd77",
        "sample_count": len(actions), "row_time_verified": False,
        "lid_angle_rad": float(np.median(lid[1400:3000,0])),
        "right_handoff_grasp": pack(grasp), "faces": faces,
    }


def main():
    import h5py
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hdf5", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with h5py.File(args.hdf5, "r") as source:
        data = extract(lambda path: source["data/demo_0/" + path][:])
    args.output.write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    main()
