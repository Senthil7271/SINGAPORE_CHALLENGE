"""Export link-local and scene collision bounds, including USD instance proxies."""
import json
import numpy as np
from pxr import Usd, UsdGeom, UsdPhysics

from .extract_geometry import ASSETS, DIRECTORY


def clouds(stage, frame, world=False):
    cache = UsdGeom.XformCache()
    inverse = cache.GetLocalToWorldTransform(frame).GetInverse()
    for prim in Usd.PrimRange(frame, Usd.TraverseInstanceProxies()):
        if prim.IsA(UsdGeom.Mesh) and prim.HasAPI(UsdPhysics.CollisionAPI):
            matrix = cache.GetLocalToWorldTransform(prim)
            if not world:
                matrix = matrix * inverse
            vertices = np.array([matrix.Transform(v) for v in UsdGeom.Mesh(prim).GetPointsAttr().Get()])
            yield np.array([vertices.min(0), vertices.max(0)])


def main():
    robot = Usd.Stage.Open(str(ASSETS / "galbot_one_golf_description/usd/galbot_one_golf.usda"))
    names = ["base_link", *[f"leg_link{i}" for i in range(1,6)], "head_link1", "head_link2",
             *[f"{side}_arm_link{i}" for side in ("left","right") for i in range(1,8)]]
    bounds = {}
    for name in names:
        prim = robot.GetDefaultPrim().GetChild(name)
        boxes = np.array(list(clouds(robot, prim)))
        if not boxes.size:
            continue  # Some intermediate joints have no collision shape.
        bounds[name] = boxes.round(5).tolist()
    # Include the wheels (and their motion) in a fixed chassis-frame envelope.
    bounds["base_link"].append([[-.345,-.345,-.035],[.345,.345,.10]])
    scene = Usd.Stage.Open(str(ASSETS / "Scene/scene04_1.usd"))
    table = np.array(list(clouds(scene, scene.GetPrimAtPath("/World/Table291"), world=True)))
    result = {"links": bounds, "table": table.round(5).tolist()}
    (DIRECTORY / "robot_bounds.json").write_text(json.dumps(result, separators=(",", ":")) + "\n")


if __name__ == "__main__":
    main()
