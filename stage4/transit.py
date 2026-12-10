"""Plan fixed-posture base segments against authored scene and Galbot bounds."""
import json

import numpy as np

from .math3d import interpolate, pose, points, rotation_error
from .planner import DIRECTORY, HAND, LAYOUT_ORIGIN, SPONGE, GEOMETRY, corners

# Left stow pose from organizer HDF5 row 1350; high compact right carry pose
# verified in 1-step DLS replay to keep right_arm_link3..7 clear of the rim.
LEFT_STOW = pose([.297,.326,1.307], [.038,.987,-.075,.136])
RIGHT_CARRY = pose([.168,-.376,1.536], [.040,.995,.028,.088])
CONTACT_MARGIN = .012
ROUTE_MARGIN = .018
BOUNDS = json.loads((DIRECTORY / "robot_bounds.json").read_text())
LINK_CORNERS = {name: [corners(b) for b in boxes]
                for name, boxes in BOUNDS["links"].items()}
LEFT_OPEN = [corners(b) * [1,-1,1] for b in GEOMETRY["open_finger_bounds"]]
LEFT_OPEN.append(corners([[-.225,-.067,-.041],[.018,.067,.041]]))


def robot_clouds(obs, wrists, grasp):
    """Measured FK for all arm/body links, plus hand and sponge envelopes."""
    from examples.policy_docker.chamber_open_bimanual import LEGS, HEAD, LEFT, RIGHT, chain

    joints = obs["joint_pos"]
    model = [("base_link", np.eye(4))]
    model += [(f"leg_link{i}", chain(joints, LEGS[:i], "leg")) for i in range(1,6)]
    torso = model[-1][1]
    model += [(f"head_link{i}", chain(joints, HEAD[:i], "head", torso)) for i in (1,2)]
    for side, specs in (("left", LEFT), ("right", RIGHT)):
        model += [(f"{side}_arm_link{i}", chain(joints, specs[:i], f"{side}_arm", torso))
                  for i in range(1,8)]
    return [(name, points(link, cloud)) for name, link in model for cloud in LINK_CORNERS.get(name, ())] + [
        *hand_clouds(0, wrists[0], grasp),
        *hand_clouds(1, wrists[1], grasp),
    ]


def hand_clouds(side, wrist, grasp):
    if side == 0:
        return [("left_gripper", points(wrist, v)) for v in LEFT_OPEN]
    return [("right_gripper", points(wrist, v)) for v in HAND] + [
        ("sponge", points(wrist @ grasp, SPONGE)),
    ]


class Transit:
    def __init__(self, geometry):
        self.names = geometry.names + ["table"]*len(BOUNDS["table"])
        self.boxes = np.concatenate([geometry.boxes+LAYOUT_ORIGIN, BOUNDS["table"]])
        self.last_blocked = None

    def collision(self, root, envelope, margin=CONTACT_MARGIN):
        for link, cloud in envelope:
            world = points(root, cloud)
            overlap = ((world.max(0)+margin > self.boxes[:,0]) &
                       (world.min(0)-margin < self.boxes[:,1])).all(1)
            if overlap.any():
                return link, self.names[int(overlap.argmax())]
        return None

    def segment_clear(self, start, end, envelope, margin=ROUTE_MARGIN):
        n = max(1, int(np.ceil(np.linalg.norm(start[:3,3]-end[:3,3])/.035)),
                int(np.ceil(rotation_error(start, end)/.06)))
        for i in range(n+1):
            self.last_blocked = self.collision(interpolate(start,end,i/n), envelope, margin)
            if self.last_blocked:
                return False
        return True

    def route(self, start, station, envelope):
        # The demonstration backs into front free space before moving laterally.
        # Route variants preserve that corridor and defer heading changes to docking.
        for corridor in (-1.18, -1.30, -1.46):
            for offset in (0., -.06, -.12, -.19, -.25, -.31, -.38):
                for x_adjust in (0., .07, -.07):
                    retreat, lateral, align, dock = (start.copy() for _ in range(4))
                    retreat[1,3] = min(corridor, start[1,3])
                    lateral[:2,3] = [station[0,3]+x_adjust, retreat[1,3]]
                    align[:3,:3] = station[:3,:3]
                    align[:3,3] = lateral[:3,3]
                    dock[:3,:3] = align[:3,:3]
                    dock[:2,3] = [lateral[0,3], station[1,3]+offset]
                    route = (retreat, lateral, align, dock)
                    if all(self.segment_clear(a,b,envelope) for a,b in zip((start,*route),route)):
                        return route
        return None


def predict_arms(obs, wrists, targets, grasp):
    """One small damped FK step for arm-motion lookahead, with an observed state seed."""
    from scipy.spatial.transform import Rotation
    from examples.policy_docker.chamber_open_bimanual import LEGS, LEFT, RIGHT, chain

    q = obs["joint_pos"].copy()
    torso = chain(q, LEGS, "leg")
    predicted = []
    for name, specs, wrist, goal in zip(("left_arm","right_arm"),
                                            (LEFT, RIGHT), wrists, targets):
        indices = [item[1] for item in specs]

        def twist(start, end):
            angular = Rotation.from_matrix(end[:3,:3] @ start[:3,:3].T).as_rotvec()
            return np.r_[end[:3,3]-start[:3,3], angular]

        jacobian = []
        for index in indices:
            shifted = q.copy()
            shifted[index] += .001
            jacobian.append(twist(wrist, chain(shifted,specs,name,torso))/.001)
        jacobian = np.array(jacobian).T
        delta = twist(wrist,goal)
        dq = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + np.eye(6)*.008, delta)
        q[indices] += np.clip(dq,-.045,.045)
        predicted.append(chain(q,specs,name,torso))
    return robot_clouds({"joint_pos": q}, predicted, grasp)
