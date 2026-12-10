"""Read the hydrated USD without starting a simulator."""
import json
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

DIRECTORY = Path(__file__).resolve().parent
ASSETS = DIRECTORY.parent / "ECM Setup Procedure/robofinals/data/assets"
FACES = {"floor": (2, 2, 1), "x_neg": (5, 0, 1), "x_pos": (4, 0, -1),
         "y_neg": (11, 1, 1), "y_pos": (6, 1, -1)}


def collider_vertices(stage, frame):
    cache = UsdGeom.XformCache()
    root_inv = cache.GetLocalToWorldTransform(frame).GetInverse()
    for prim in Usd.PrimRange(frame):
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            matrix = cache.GetLocalToWorldTransform(prim) * root_inv
            yield prim.GetName(), np.array([matrix.Transform(p) for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()])


def main():
    stage = Usd.Stage.Open(str(ASSETS / "Scene/scene04_1.usd"))
    chamber = stage.GetPrimAtPath("/World/Chamber001_01")
    parts = dict(collider_vertices(stage, chamber))
    body = {name: vertices for name, vertices in parts.items() if name.startswith("Chamber001_Collider")}
    lid = {name: vertices for name, vertices in parts.items() if name.startswith("Chamber001_Lid")}
    joint = stage.GetPrimAtPath("/World/Chamber001_01/Chamber001_Lid001/Lid001_joint")
    sponge_stage = Usd.Stage.Open(str(ASSETS / "roco_chamber_service/Sponge027/Sponge027.usd"))
    sponge = dict(collider_vertices(sponge_stage, sponge_stage.GetDefaultPrim()))
    robot = Usd.Stage.Open(str(ASSETS / "galbot_one_golf_description/usd/galbot_one_golf.usda"))
    cache = UsdGeom.XformCache()
    wrist = robot.GetPrimAtPath("/galbot_one_golf/right_arm_link7")
    inv = cache.GetLocalToWorldTransform(wrist).GetInverse()
    hand = [vertices for _, vertices in collider_vertices(robot, wrist)]
    # Keep both pads' open-pose envelopes and extend along X for the observed loaded reach.
    fingers = []
    for side in ("l", "r"):
        finger = robot.GetPrimAtPath(f"/galbot_one_golf/right_gripper_{side}_finger_link")
        matrix = cache.GetLocalToWorldTransform(finger) * inv
        vertices = np.concatenate([np.array([matrix.Transform(tuple(v)) for v in verts])
                                   for _, verts in collider_vertices(robot, finger)])
        fingers.append(vertices)
    bounds = lambda v: np.stack([v.min(0), v.max(0)]).round(7).tolist()
    result = {
        "chamber_origin": list(cache.GetLocalToWorldTransform(chamber).ExtractTranslation()),
        "faces": {key: {"axis": axis, "sign": sign, "collider": n,
                        "plane": float((body[f"Chamber001_Collider{n}"][:,axis].max() if sign > 0
                                        else body[f"Chamber001_Collider{n}"][:,axis].min()))}
                  for key, (n, axis, sign) in FACES.items()},
        "body_boxes": {name: bounds(v) for name, v in body.items()},
        "closed_lid_vertices": {name: v.round(7).tolist() for name, v in lid.items()},
        "lid_pivot": list(joint.GetAttribute("physics:localPos0").Get()),
        "sponge_vertices": sponge["Sponge027_Collider1"].round(7).tolist(),
        "wrist_colliders": [bounds(v) for v in hand],
        "open_finger_bounds": [bounds(v) for v in fingers],
    }
    (DIRECTORY / "geometry.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
