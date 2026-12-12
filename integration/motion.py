"""Joint-limited Galbot FK lookahead and guarded Cartesian commands."""

import numpy as np
from scipy.spatial.transform import Rotation

from stage4.controller import stage1_frames
from stage4.math3d import action, interpolate, inverse, points, pose, rate_limit, rotation_error
from stage4.planner import GEOMETRY, Geometry, LAYOUT_ORIGIN, corners
from stage4.transit import BOUNDS, LEFT_OPEN, LINK_CORNERS, Transit

RIGHT_PADS_OPEN = [corners(bounds) for bounds in GEOMETRY["open_finger_bounds"]]
RIGHT_WRIST = [corners(bounds) for bounds in GEOMETRY["wrist_colliders"]]
RIGHT_PADS_CLOSED = [
    corners([[-.310, .001, -.011], [-.250, .022, .011]]),
    corners([[-.310, -.022, -.011], [-.250, -.001, .011]]),
]

RIGHT_LIMIT_DEG = [
    [-172.135, 172.135], [-92.135, 92.135], [-167.130, 167.130],
    [-107.135, 147.135], [-167.130, 167.130], [-42.135, 47.135], [-88.133, 88.133],
]
LEFT_LIMIT_DEG = [
    [-172.135, 172.135], [-92.135, 92.135], [-167.130, 167.130],
    [-147.135, 107.135], [-167.130, 167.130], [-47.135, 42.135], [-88.133, 88.133],
]


def frames(obs):
    camera, wrists, rotation, origin = stage1_frames(obs)
    root = np.eye(4)
    root[:3, :3], root[:3, 3] = rotation, origin
    return root, wrists, root @ camera


def station(x, y, yaw, z=.032):
    return pose([x, y, z], Rotation.from_euler("z", yaw).as_quat())


def shift(matrix, dx=0., dy=0., dz=0.):
    result = matrix.copy()
    result[:3, 3] += [dx, dy, dz]
    return result


def near(current, target, distance=.024, angle=.13):
    return (np.linalg.norm(current[:3, 3] - target[:3, 3]) <= distance
            and rotation_error(current, target) <= angle)


def joints_and_links(obs, side, goal=None, iterations=1):
    """Analytic geometric Jacobian in root coordinates, using the observed seed."""
    from examples.policy_docker.chamber_open_bimanual import JOINTS, LEGS, LEFT, RIGHT, chain

    specs, limits = (LEFT, LEFT_LIMIT_DEG) if side == 0 else (RIGHT, RIGHT_LIMIT_DEG)
    name = "left_arm" if side == 0 else "right_arm"
    transforms = [JOINTS[f"{name}_joint{i}"] for i, _, _ in specs]
    refs = np.array([ref for _, _, ref in specs])
    q = np.array([obs["joint_pos"][index] for _, index, _ in specs]) + refs
    lo, hi = np.deg2rad(limits).T
    torso = chain(obs["joint_pos"], LEGS, "leg")

    for iteration in range(iterations + 1):
        links, axes, pivots = [], [], []
        link = torso
        for angle, (before, after) in zip(q, transforms):
            pivot = link @ before
            axes.append(pivot[:3, 2])
            pivots.append(pivot[:3, 3])
            rot = np.eye(4)
            rot[:3, :3] = Rotation.from_rotvec([0., 0., angle]).as_matrix()
            link = pivot @ rot @ after
            links.append(link)
        if goal is None or iteration == iterations or near(link, goal, .003, .018):
            return q - refs, links
        angular = Rotation.from_matrix(goal[:3, :3] @ link[:3, :3].T).as_rotvec()
        error = np.r_[goal[:3, 3] - link[:3, 3], angular]
        jacobian = np.c_[np.cross(axes, link[:3, 3] - pivots), axes].T
        delta = jacobian.T @ np.linalg.solve(jacobian @ jacobian.T + .002 * np.eye(6), error)
        q = np.clip(q + np.clip(delta, -.065, .065), lo + .003, hi - .003)


def arm_clouds(side, links, grip):
    name = "left" if side == 0 else "right"
    yield from ((key, points(frame, cloud))
                for i, frame in enumerate(links, 1)
                for key in [f"{name}_arm_link{i}"]
                for cloud in LINK_CORNERS.get(key, ()))
    if side == 0:
        pads = LEFT_OPEN[:2] if grip > 0 else RIGHT_PADS_CLOSED
        yield from (("left_pad", points(links[-1], cloud)) for cloud in pads)
        yield "left_hand", points(links[-1], LEFT_OPEN[-1])
    else:
        yield from (("right_hand", points(links[-1], cloud)) for cloud in RIGHT_WRIST)
        pads = RIGHT_PADS_OPEN if grip > 0 else RIGHT_PADS_CLOSED
        yield from (("right_pad", points(links[-1], cloud)) for cloud in pads)


def body_clouds(obs):
    from examples.policy_docker.chamber_open_bimanual import HEAD, LEGS, chain

    q = obs["joint_pos"]
    legs = [chain(q, LEGS[:length], "leg") for length in range(1, len(LEGS) + 1)]
    head = chain(q, HEAD, "head", legs[-1])
    links = [("base_link", np.eye(4)), ("head_link2", head)]
    links += [(f"leg_link{i}", frame) for i, frame in enumerate(legs, 1)]
    return [(name, points(frame, cloud)) for name, frame in links for cloud in LINK_CORNERS.get(name, ())]


def opposing_arm_overlap(left, right):
    def distal_bounds(arm):
        return [(name, cloud.min(0), cloud.max(0)) for name, cloud in arm
                if not name.endswith(("link1", "link2", "link3"))]

    for left_name, low, high in distal_bounds(left):
        for right_name, other_low, other_high in distal_bounds(right):
            if ((high + .002 > other_low) & (other_high + .002 > low)).all():
                return left_name, right_name
    return None


class Scene(Transit):
    def __init__(self, lid_angle=np.pi / 2):
        geometry = Geometry(-lid_angle)
        super().__init__(geometry)
        self.hinge = LAYOUT_ORIGIN + GEOMETRY["lid_pivot"]
        self.lid_unrotate = Rotation.from_euler("x", lid_angle).as_matrix()
        self.lid_indices = np.array([i for i, name in enumerate(self.names) if "_Lid" in name])
        self.lid_closed_bounds = np.array([
            [np.min(vertices, axis=0), np.max(vertices, axis=0)]
            for vertices in GEOMETRY["closed_lid_vertices"].values()
        ]) + LAYOUT_ORIGIN
        # The two trays have thin floor and rim colliders. Include their bounding
        # shells in base and arm route planning.
        for center_x, center_y in ((.00704, -.42833), (.69786, -.42227)):
            center = np.array([center_x, center_y, .77990])
            local = [
                [[-.165, -.165, -.025], [.165, .165, -.019]],
                [[-.166, -.166, -.020], [-.155, .166, .025]],
                [[.155, -.166, -.020], [.166, .166, .025]],
                [[-.155, -.166, -.020], [.155, -.155, .025]],
                [[-.155, .155, -.020], [.155, .166, .025]],
            ]
            self.boxes = np.concatenate((self.boxes, np.asarray(local) + center))
            self.names += ["tray"] * len(local)

    def collision(self, root, envelope, margin=.002, intended=()):
        world = [(link, points(root, cloud)) for link, cloud in envelope]
        for link, cloud in world:
            overlap = ((cloud.max(0) + margin > self.boxes[:, 0])
                       & (cloud.min(0) - margin < self.boxes[:, 1])).all(1)
            lid_contacts = overlap[self.lid_indices]
            if lid_contacts.any():
                pivot_points = (cloud - self.hinge) @ self.lid_unrotate.T + self.hinge
                overlap[self.lid_indices] = (
                    (pivot_points.max(0) + margin > self.lid_closed_bounds[:, 0])
                    & (pivot_points.min(0) - margin < self.lid_closed_bounds[:, 1])
                ).all(1) & lid_contacts
            for index in np.flatnonzero(overlap):
                name = self.names[index]
                if (link, name) in intended:
                    continue
                if lid_contacts.any() and index in self.lid_indices and not self.lid_overlap(name, pivot_points, margin):
                    continue
                return link, name
        return None

    def lid_overlap(self, name, cloud, margin):
        return True

    def payload_collision(self, world_poses, vertices, intended=(), margin=.012):
        """Check the carried wafer independently of the arm link envelopes."""
        for world_pose in world_poses:
            cloud = points(world_pose, vertices)
            low, high = cloud.min(0) - margin, cloud.max(0) + margin
            candidates = np.flatnonzero(((high > self.boxes[:, 0]) & (low < self.boxes[:, 1])).all(1))
            for index in candidates:
                name = self.names[index]
                if not name.startswith("Chamber001_") or name in intended:
                    continue
                if index in self.lid_indices:
                    lid_index = np.searchsorted(self.lid_indices, index)
                    lid_points = (cloud - self.hinge) @ self.lid_unrotate.T + self.hinge
                    bottom, top = self.lid_closed_bounds[lid_index]
                    if not ((lid_points.max(0) + margin > bottom)
                            & (lid_points.min(0) - margin < top)).all():
                        continue
                return "wafer", name
        return None


class GuardedMotion:
    def __init__(self):
        self.commanded = None
        self.route = None
        self.blocked = None

    def reset_route(self):
        self.route = None

    def stop(self, wrists, grip, left_grip=1.):
        self.commanded = [w.copy() for w in wrists]
        return action(*wrists, left_grip=left_grip, right_grip=grip)

    def arms(self, obs, base, wrists, targets, grip, scene, intended=(), speed=.0035,
             payload=None, payload_intended=(), left_grip=1.):
        if self.commanded is None:
            self.commanded = wrists
        commands = [rate_limit(rate_limit(w, old, .032, .15), goal, speed, .022)
                    for w, old, goal in zip(wrists, self.commanded, targets)]
        arm_links = [joints_and_links(obs, i, goal)[1] for i, goal in enumerate(commands)]
        left, right = (list(arm_clouds(i, links, gripper))
                       for i, (links, gripper) in enumerate(zip(arm_links, (left_grip, grip))))
        self.blocked = opposing_arm_overlap(left, right) or scene.collision(
            base, [*left, *right], intended=intended)
        if not self.blocked and payload is not None:
            grasp, vertices = payload
            endpoints = (arm_links[1][-1], commands[1])
            sweep = [base @ wrists[1] @ grasp]
            for endpoint in endpoints:
                sweep.extend(base @ interpolate(wrists[1], endpoint, t) @ grasp for t in (.5, 1.))
            self.blocked = scene.payload_collision(sweep, vertices, intended=payload_intended)
        if self.blocked:
            return self.stop(wrists, grip, left_grip)
        self.commanded = commands
        return action(*commands, left_grip=left_grip, right_grip=grip)

    def drive(self, obs, base, wrists, goal, grip, scene, carried=None, waypoints=(),
              speed_limit=.20, heading_tolerance=.035):
        envelope = [*arm_clouds(0, joints_and_links(obs, 0)[1], 1.),
                    *arm_clouds(1, joints_and_links(obs, 1)[1], grip),
                    *body_clouds(obs)]
        if carried is not None:
            envelope.extend(carried)
        if self.route is None:
            candidates = [(goal,)] if not waypoints else [(*waypoints, goal)]
            self.route = next((route for route in candidates if
                               all(scene.segment_clear(a, b, envelope)
                                   for a, b in zip((base, *route), route))), None)
            if self.route is None and not waypoints:
                self.route = scene.route(base, goal, envelope)
                if self.route is not None and not scene.segment_clear(self.route[-1], goal, envelope):
                    self.route = None
                if self.route is not None:
                    self.route = (*self.route, goal)
            if self.route is None:
                self.blocked = scene.last_blocked or ("base", "route")
                return self.stop(wrists, grip), False
        dest = self.route[0]
        relative = inverse(base) @ dest
        xy = relative[:2, 3]
        yaw = np.arctan2(relative[1, 0], relative[0, 0])
        distance = np.linalg.norm(xy)
        if distance < .017 and abs(yaw) < heading_tolerance:
            self.route = self.route[1:]
            done = not self.route
            return action(*self.commanded, right_grip=grip), done
        velocity = xy * min(2., speed_limit / max(distance, 1e-8))
        ahead = interpolate(base, dest, min(1., .045 / max(distance, .045)))
        self.blocked = scene.collision(ahead, envelope)
        if self.blocked:
            return self.stop(wrists, grip), False
        return action(*self.commanded, right_grip=grip, base=(*velocity, np.clip(2 * yaw, -.40, .40))), False
