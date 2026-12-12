"""Stage 4 policy. The only per-tick input is the decoded official observation."""
from enum import Enum, auto

import numpy as np

from .math3d import action, inverse, pose, rate_limit, rotation_error
from .transit import LEFT_STOW, RIGHT_CARRY, Transit, predict_arms, robot_clouds
from .planner import (CONTACT_HOLD_S, LAYOUT_ORIGIN, ORDER, TABLE_SPONGE_Z,
                      Geometry, tabletop_grasp)


class State(Enum):
    INITIALIZE = auto()
    LOCALIZE_SPONGE = auto()
    APPROACH_SPONGE = auto()
    ALIGN_GRIPPER = auto()
    GRASP_SPONGE = auto()
    LIFT_SPONGE = auto()
    VERIFY_GRASP = auto()
    STOW_LEFT_ARM = auto()
    VERIFY_LEFT_STOW = auto()
    ESTABLISH_RIGHT_CARRY_POSE = auto()
    VERIFY_CARRY_CLEARANCE = auto()
    RETRACT_TO_CLEAR_CORRIDOR = auto()
    TRANSIT_TO_CHAMBER = auto()
    DOCK_AT_WIPE_STATION = auto()
    VERIFY_ABOVE_RIM_POSE = auto()
    CROSS_RIM = auto()
    WIPE_FLOOR = auto()
    WIPE_X_NEG = auto()
    WIPE_X_POS = auto()
    WIPE_Y_NEG = auto()
    WIPE_Y_POS = auto()
    RETURN_SPONGE = auto()
    RETRACT = auto()
    COMPLETE = auto()
    RECOVERY = auto()


DT = .02
TRANSIT_STATES = {State.STOW_LEFT_ARM, State.VERIFY_LEFT_STOW,
                  State.ESTABLISH_RIGHT_CARRY_POSE, State.VERIFY_CARRY_CLEARANCE,
                  State.RETRACT_TO_CLEAR_CORRIDOR, State.TRANSIT_TO_CHAMBER,
                  State.DOCK_AT_WIPE_STATION, State.VERIFY_ABOVE_RIM_POSE}
WIPE_STATES = {face: State["WIPE_" + face.upper()] for face in ORDER}


def stage1_frames(obs):
    from examples.policy_docker.chamber_open_bimanual import robot_frames

    return robot_frames(obs)


def turquoise(rgb):
    r, g, b = np.moveaxis(rgb.astype(float), -1, 0)
    return (g > 75) & (b > 65) & (g-r > 22) & (b-r > 14) & (g > b*.85)


def localize_sponge(obs, world_camera):
    """Back-project the turquoise top to the nominal table plane, then fit its long axis."""
    from examples.policy_docker.chamber_open_bimanual import HEAD_INTRINSICS

    mask = turquoise(obs["first_person_camera_rgb"])
    origin = world_camera[:3,3]
    if origin[2] <= TABLE_SPONGE_Z+.015:
        return None

    def estimate(y, x):
        if len(x) < 25:
            return None
        rays = np.linalg.solve(HEAD_INTRINSICS, np.stack((x, y, np.ones_like(x)))).T
        rays = rays @ world_camera[:3,:3].T
        rays = rays[rays[:,2] < -.10]
        cloud = origin + rays * ((TABLE_SPONGE_Z+.015-origin[2])/rays[:,2:3])
        cloud = cloud[np.all(abs(cloud[:,:2] - [.37, -.50]) < .14, axis=1)]
        if len(cloud) < 25:
            return None
        xy = cloud[:,:2]
        _, axes = np.linalg.eigh(np.cov(xy.T))
        long = axes[:,1]
        size = np.ptp(xy @ axes, axis=0)
        if not (.045 <= size[1] <= .15 and .015 <= size[0] <= .085):
            return None
        return np.r_[np.median(xy, axis=0), TABLE_SPONGE_Z], np.arctan2(long[1], long[0]), size

    result = estimate(*np.nonzero(mask))
    if result is not None:
        return result[:2]
    # RTX exposure can admit blue floor/grid fragments into the projected ROI.
    # Preserve the initial estimator and retry only with coherent sponge-size blobs.
    import cv2

    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
    candidates = [estimate(*np.nonzero(labels == i)) for i in range(1, count)
                  if 25 <= stats[i, cv2.CC_STAT_AREA] <= 2500]
    valid = [candidate for candidate in candidates if candidate is not None]
    if not valid:
        return None
    best = min(valid, key=lambda x: np.linalg.norm(x[2] - [.05,.10]))
    return best[:2]


def grasp_visible(obs):
    mask = turquoise(obs["right_hand_camera_rgb"])
    h, w = mask.shape
    region = mask[h//5:4*h//5, w//5:4*w//5]
    # Open and fully closed are both weak evidence for a loaded grasp.
    return region.mean() > .025 and .15 < obs["gripper_pos"][1] < 1.66


def raised(target, height_or_offset, relative=False):
    result = target.copy()
    result[2,3] = result[2,3] + height_or_offset if relative else max(result[2,3], height_or_offset)
    return result


class ChamberCleaner:
    """Advance one environment at 50 Hz after the Stage 3 handoff.

    The fixed released layout and near-upright lid are deployment assumptions.
    The optional fallback object exposes step(obs), grasp_transform and failed.
    """
    def __init__(self, *, frames=stage1_frames, localizer=localize_sponge,
                 verifier=grasp_visible, fallback=None, lid_angle=-np.pi/2,
                 envelope=robot_clouds, predict_envelope=predict_arms, order=ORDER):
        self.frames, self.localizer, self.verifier = frames, localizer, verifier
        self.fallback = fallback
        self.envelope = envelope
        self.predict_envelope = predict_envelope
        self.order = tuple(order)
        self.above_rim_ready = False
        self.state = State.INITIALIZE
        self.age = self.phase = self.stable = self.face_index = 0
        self.grip = 1.
        self.left_grip = 1.
        self.holding = False
        self.done = False
        self.failure = None
        self.commanded = self.left_hold = self.grasp = self.plan = self.recovery_hold = None
        self.geometry = Geometry(lid_angle)
        self.transit = Transit(self.geometry)
        self.chamber = pose(LAYOUT_ORIGIN, (0,0,0,1))
        self.chamber_inv = inverse(self.chamber)
        self.completed_passes = []
        self.last_result = None
        self.fallback_active = False

    def change(self, state):
        self.state = state
        self.age = self.phase = self.stable = 0

    def advance(self):
        self.phase += 1
        self.stable = 0

    def fail(self, reason):
        self.above_rim_ready = False
        self.failure = reason
        self.recovery_from = self.state
        self.recovery_phase = self.phase
        self.recovery_hold = None
        self.change(State.RECOVERY)

    def arrived(self, current, goal, tolerance=.025):
        return (np.linalg.norm(current[:3,3]-goal[:3,3]) < tolerance
                and rotation_error(current, goal) < .14)

    def hold_for(self, condition, ticks):
        self.stable = self.stable + 1 if condition else 0
        return self.stable >= ticks

    def sponge_now(self, right):
        return self.chamber_inv @ right @ self.grasp

    def wrist_goal(self, sponge):
        return self.chamber @ sponge @ inverse(self.grasp)

    def safe_carry(self, current, goal, allowed_face=None):
        start = self.sponge_now(current)
        end = self.sponge_now(goal)
        return self.geometry.clear_segment(start, end, self.grasp, allowed_face)

    def base_command(self, root, world_station):
        error = inverse(root) @ world_station
        xy = error[:2,3]
        yaw = np.arctan2(error[1,0], error[0,0])
        aligned = bool(np.linalg.norm(xy) < .022 and abs(yaw) < .060)
        if np.linalg.norm(xy) < .014 and abs(yaw) < .035:
            return np.zeros(3), True
        velocity = xy * min(.85, .115/max(np.linalg.norm(xy), 1e-9))
        return np.r_[velocity, np.clip(1.2*yaw, -.28, .28)], aligned

    def step(self, obs):
        head, wrists, rotation, origin = self.frames(obs)
        root = np.eye(4)
        root[:3,:3], root[:3,3] = rotation, origin
        left, right = [root @ wrist for wrist in wrists]
        if self.commanded is None:
            self.commanded = right.copy()
            # Preserve the handoff arm pose in root coordinates as the base moves.
            self.left_hold = wrists[0].copy()
        self.age += 1
        old_state = self.state
        self.observed_wrists = wrists
        goal, base, allowed_face = self.update(obs, root, head, right)
        if self.fallback_active:
            out = np.asarray(self.fallback.step(obs), dtype=np.float32)
            if out.shape != (19,) or not np.isfinite(out).all():
                raise ValueError("Expected a finite handoff action with 19 values")
            if self.fallback.failed:
                self.fallback_active = False
                self.failure = "left-to-right handoff failed"
                self.grip, self.left_grip = out[15], out[14]
                self.commanded = right.copy()
            elif self.fallback.grasp_transform is not None:
                self.grasp = self.fallback.grasp_transform
                if not hasattr(self, "pickup"):
                    self.pickup, _ = tabletop_grasp([.37, -.50, TABLE_SPONGE_Z], 0.)
                    self.pickup_station = pose([.35, -.98, .032], [0., 0., .7071068, .7071068])
                self.grip = -1.
                self.commanded = right.copy()
                self.left_hold = wrists[0].copy()
                self.holding = True
                self.fallback_active = False
                self.failure = None
                self.change(State.STOW_LEFT_ARM)
            return out
        if self.state == State.RECOVERY and old_state in TRANSIT_STATES:
            # Freeze the measured pose on a rejected route. Do not keep pursuing the previous setpoint.
            goal = right.copy()
            self.commanded = goal.copy()
            self.left_hold = wrists[0].copy()
            self.recovery_hold = goal.copy()
        if old_state in TRANSIT_STATES:
            travel = .0025
            angular = .012
            last_left = getattr(self, "left_commanded", wrists[0])
            left_goal = self.left_hold
            left_seed = rate_limit(wrists[0], last_left, .017, .065)
            self.left_commanded = rate_limit(left_seed, left_goal, travel, angular)
        else:
            travel = .0024 if allowed_face else .004
            angular = .032
            self.left_commanded = self.left_hold
        if np.any(base):
            self.commanded = goal.copy()
        else:
            seed = rate_limit(right, self.commanded, .017, .12) if old_state in TRANSIT_STATES else self.commanded
            candidate = rate_limit(seed, goal, travel, angular)
            if self.holding and not self.safe_carry(right, candidate, allowed_face):
                if self.state != State.RECOVERY:
                    self.fail("held-tool swept-volume check failed")
                candidate = right.copy()
            if (old_state in TRANSIT_STATES or old_state == State.CROSS_RIM
                    or old_state in WIPE_STATES.values()) and self.state != State.RECOVERY:
                predicted = self.predict_envelope(obs, wrists, (self.left_commanded, inverse(root)@candidate), self.grasp)
                # Sponge-to-face contact and HAND 4 mm clearance are checked in Geometry.safe_carry during wipe passes.
                skip = {"sponge"} | ({"right_gripper"} if old_state in WIPE_STATES.values() and allowed_face is not None else set())
                robot_only = [(name, cloud) for name, cloud in predicted if name not in skip]
                hit = self.transit.collision(root, robot_only, margin=.002)
                if hit:
                    self.fail(f"Predicted arm clearance: {hit}")
                    self.left_commanded = wrists[0].copy()
                    self.left_hold = self.left_commanded
                    candidate = right.copy()
            self.commanded = candidate
        return action(self.left_commanded, inverse(root) @ self.commanded,
                      self.left_grip, self.grip, base)

    def update(self, obs, root, head, right):
        goal, base, allowed = right, np.zeros(3), None
        state = self.state
        if self.age > (1800 if state in TRANSIT_STATES or state == State.RETURN_SPONGE else 900) and state not in (State.RECOVERY, State.COMPLETE):
            self.fail(f"timed out in {state.name}")
            return right, base, None
        if state == State.INITIALIZE:
            self.change(State.LOCALIZE_SPONGE)
        elif state == State.LOCALIZE_SPONGE:
            result = self.localizer(obs, root @ head)
            coherent = result is not None and (self.last_result is None
                        or np.linalg.norm(result[0]-self.last_result[0]) < .020)
            self.last_result = result
            if self.hold_for(coherent, 5):
                center, yaw = result
                if np.dot(center[:2]-root[:2,3], [np.cos(yaw), np.sin(yaw)]) < 0:
                    yaw += np.pi
                self.pickup, self.pick_wrist = tabletop_grasp(center, yaw)
                self.grasp = inverse(self.pick_wrist) @ self.pickup
                self.pickup_station = root.copy()
                self.change(State.APPROACH_SPONGE)
            elif self.age > 180:
                self.fail("no stable tabletop sponge estimate")
        elif state == State.APPROACH_SPONGE:
            goal = raised(self.pick_wrist, .10, True)
            if self.arrived(right, goal):
                self.change(State.ALIGN_GRIPPER)
        elif state == State.ALIGN_GRIPPER:
            goal = self.pick_wrist
            if self.hold_for(self.arrived(right, goal, .015), 5):
                self.change(State.GRASP_SPONGE)
        elif state == State.GRASP_SPONGE:
            self.grip = -1.
            goal = self.pick_wrist
            if self.age >= 18:
                self.change(State.LIFT_SPONGE)
        elif state in (State.LIFT_SPONGE, State.VERIFY_GRASP):
            goal = raised(self.pick_wrist, .055, True)
            if state == State.LIFT_SPONGE and self.arrived(right, goal, .015):
                self.change(State.VERIFY_GRASP)
            elif state == State.VERIFY_GRASP:
                if self.hold_for(self.verifier(obs), 8):
                    self.holding = True
                    self.change(State.STOW_LEFT_ARM)
                elif self.age > 50:
                    self.fail("right-hand grasp could not be verified")
        elif state in TRANSIT_STATES:
            goal, base = self.transit_step(obs, root, right)
        elif state == State.CROSS_RIM:
            if self.age == 1:
                self.entry_wrist = right.copy()
                pre = self.plan.precontact @ inverse(self.grasp)
                self.entry_bridge = self.geometry.entry_bridge(self.chamber_inv @ right, pre, self.grasp)
                if self.entry_bridge is None:
                    self.fail("No checked wrist bridge over the rim")
                    return right, base, None
            goal = self.chamber @ self.entry_bridge[self.phase]
            if self.hold_for(self.arrived(right, goal, .012), 8):
                if self.phase == len(self.entry_bridge)-1:
                    self.change(WIPE_STATES[self.plan.face])
                    self.exit_bridge = None
                else:
                    self.advance()
        elif state in WIPE_STATES.values():
            goal, allowed = self.wipe(right)
        elif state == State.RETURN_SPONGE:
            # Bring the sponge back over the original pickup point, then lower it.
            if self.phase == 0:
                goal = self.carry
                if self.arrived(right, goal):
                    self.carry_root = inverse(root) @ right
                    self.advance()
            elif self.phase == 1:
                goal = root @ self.carry_root
                base, aligned = self.base_command(root, self.pickup_station)
                if self.hold_for(aligned, 12):
                    self.advance()
            else:
                drop = self.pickup @ inverse(self.grasp)
                goal = raised(drop, .22, True) if self.phase == 2 else raised(drop, .10, True)
                if self.arrived(right, goal, .025):
                    if self.phase == 3:
                        self.release_goal = goal
                        self.grip = 1.
                        self.holding = False
                        self.change(State.RETRACT)
                    else:
                        self.advance()
        elif state == State.RETRACT:
            goal = self.release_goal if self.age < 15 else raised(self.release_goal, .15, True)
            if self.age >= 15 and self.arrived(right, goal):
                self.done = True
                self.change(State.COMPLETE)
        elif state == State.RECOVERY:
            goal, allowed = self.recover(right)
        return goal, base, allowed

    def at_safe_pose(self, actual, target):
        return np.linalg.norm(actual[:3,3]-target[:3,3]) < .018 and rotation_error(actual,target) < .105

    def transit_step(self, obs, root, right):
        state = self.state
        zero = np.zeros(3)
        goal = right
        local = self.observed_wrists
        if state == State.STOW_LEFT_ARM:
            if self.age == 1:
                self.left_hold = LEFT_STOW.copy()
                self.post_pickup_hold = right.copy()
                self.above_rim_ready = False
            goal = self.post_pickup_hold
            if self.at_safe_pose(local[0], self.left_hold):
                self.change(State.VERIFY_LEFT_STOW)
        elif state == State.VERIFY_LEFT_STOW:
            goal = self.post_pickup_hold
            if self.hold_for(self.at_safe_pose(local[0], self.left_hold), 12):
                self.change(State.ESTABLISH_RIGHT_CARRY_POSE)
        elif state == State.ESTABLISH_RIGHT_CARRY_POSE:
            # First lift vertically away from the table, then adopt the demo carry pitch.
            lift = raised(self.post_pickup_hold, 1.14)
            goal = lift if self.phase == 0 else root @ RIGHT_CARRY
            if self.hold_for(self.at_safe_pose(right, goal), 8):
                if self.phase == 0:
                    self.advance()
                else:
                    self.change(State.VERIFY_CARRY_CLEARANCE)
        elif state == State.VERIFY_CARRY_CLEARANCE:
            goal = root @ RIGHT_CARRY
            ready = self.at_safe_pose(local[0], self.left_hold) and self.at_safe_pose(local[1], RIGHT_CARRY)
            env = self.envelope(obs, local, self.grasp)
            margin = .018 if self.face_index > 0 else .012
            clear = self.transit.collision(root, env, margin=margin) is None
            if ready and not clear and self.face_index > 0:
                undock = root.copy()
                undock[1, 3] = min(root[1, 3] - .12, -1.04)
                if (self.transit.collision(root, env, margin=.002) is None
                        and self.transit.segment_clear(root, undock, env, margin=.002)
                        and self.transit.collision(undock, env, margin=.018) is None):
                    self.stable = 0
                    return goal, self.base_command(root, undock)[0]
            if ready and self.hold_for(clear, 12):
                try:
                    self.plan = self.geometry.plan(self.order[self.face_index], self.grasp)
                except ValueError as error:
                    self.fail(str(error))
                    return right, zero
                station = self.chamber @ self.plan.station
                self.route = self.transit.route(root, station, env)
                if self.route is None:
                    self.fail(f"No swept-envelope base route: {self.transit.last_blocked}")
                else:
                    self.carry_root = RIGHT_CARRY.copy()
                    self.change(State.RETRACT_TO_CLEAR_CORRIDOR)
            elif not ready:
                self.stable = 0
        elif state in (State.RETRACT_TO_CLEAR_CORRIDOR, State.TRANSIT_TO_CHAMBER,
                       State.DOCK_AT_WIPE_STATION):
            goal = root @ self.carry_root
            if any(np.linalg.norm(measured[:3,3]-safe[:3,3]) > .025 or rotation_error(measured,safe) > .12
                   for measured, safe in zip(local, (self.left_hold, self.carry_root))):
                self.stable = 0
                return goal, zero
            leg = {State.RETRACT_TO_CLEAR_CORRIDOR: 0, State.TRANSIT_TO_CHAMBER: 1,
                   State.DOCK_AT_WIPE_STATION: 2}[state] + self.phase
            waypoint = self.route[leg]
            env = self.envelope(obs, local, self.grasp)
            # Check the remaining leg with the measured arm posture, including braking margin.
            if not self.transit.segment_clear(root, waypoint, env, margin=.012):
                self.fail(f"Transit clearance lost: {self.transit.last_blocked}")
                return goal, zero
            command, aligned = self.base_command(root, waypoint)
            if self.hold_for(aligned, 13):
                if leg == 0:
                    self.change(State.TRANSIT_TO_CHAMBER)
                elif leg == 1:
                    self.change(State.DOCK_AT_WIPE_STATION)
                elif leg == 2:
                    self.advance()
                else:
                    self.entry_pose = right.copy()
                    self.entry_sponge = self.chamber @ self.plan.above
                    self.change(State.VERIFY_ABOVE_RIM_POSE)
                return goal, zero
            return goal, command
        else:
            goal = self.entry_sponge @ inverse(self.grasp)
            above_ok = np.linalg.norm(right[:3,3]-goal[:3,3]) < .018 and rotation_error(right, goal) < .115
            if self.hold_for(above_ok and self.at_safe_pose(local[0], self.left_hold), 14):
                self.above_rim_ready = True
                self.change(State.CROSS_RIM)
        return goal, zero

    def wipe(self, right):
        plan = self.plan
        allowed = plan.face if self.phase < 3 else None
        if self.phase == 0:
            goal = self.wrist_goal(plan.contact)
            blocked = np.linalg.norm(self.commanded[:3,3] - goal[:3,3]) < .002 and self.age >= 120
            ready = self.arrived(right, goal, .045 if blocked else .035) and (
                self.geometry.contact_proxy(self.sponge_now(right), plan.face) or blocked)
            if self.hold_for(ready, 8):
                self.stroke_ticks = 0
                self.advance()
        elif self.phase == 1:
            # Require tracking and settle at the end if the traverse took less than the dwell budget.
            fraction = min(1., (self.stroke_ticks+1)/round(CONTACT_HOLD_S/DT))
            target = plan.contact.copy()
            target[:3,3] += fraction*(plan.stroke_end[:3,3] - plan.contact[:3,3])
            goal = self.wrist_goal(target)
            near = self.geometry.contact_proxy(self.sponge_now(right), plan.face)
            if self.arrived(right, goal, .035 if near else .048):
                self.stroke_ticks += 1
            dwell = round(CONTACT_HOLD_S/DT)
            if (self.hold_for(near, dwell) and self.stroke_ticks >= dwell) or (
                    self.arrived(right, goal, .048) and self.stroke_ticks >= dwell + 45):
                self.advance()
        else:
            if self.phase == 2:
                goal = self.wrist_goal(plan.retract)
                if self.arrived(right, goal, .022):
                    self.advance()
            else:
                if self.exit_bridge is None:
                    intermediate = self.geometry.entry_bridge(
                        self.chamber_inv @ right, self.chamber_inv @ self.entry_wrist, self.grasp)
                    if intermediate is None:
                        self.fail("No checked wrist bridge out of the chamber")
                        return right, None
                    self.exit_bridge = intermediate
                goal = self.chamber @ self.exit_bridge[self.phase-3]
                if self.hold_for(self.arrived(right, goal, .022), 8):
                    if self.phase-3 < len(self.exit_bridge)-1:
                        self.advance()
                    else:
                        self.completed_passes.append(plan.face)
                        self.face_index += 1
                        self.plan = None
                        if self.face_index < len(self.order):
                            self.change(State.STOW_LEFT_ARM)
                        else:
                            self.carry = raised(right, 1.38)
                            self.change(State.RETURN_SPONGE)
        return goal, allowed

    def recover(self, right):
        if self.holding and self.plan is not None:
            if self.recovery_from in WIPE_STATES.values():
                face = self.plan.face
                target = self.plan.precontact if self.phase == 0 else self.plan.above
                goal = self.wrist_goal(target)
                allowed = face if self.phase == 0 else None
                if self.safe_carry(right, goal, allowed):
                    if self.arrived(right, goal) and self.phase == 0:
                        self.advance()
                    return goal, allowed
                lift = raised(right, .06, True)
                if not self.geometry.collisions(self.sponge_now(lift), self.grasp, face):
                    return lift, face
        elif not self.holding and self.fallback is not None and self.phase == 0:
            # Only hand over from a cleared position. The fallback owns both arms.
            if not hasattr(self, "fallback_clear"):
                self.fallback_clear = raised(right, .10, True)
            goal = self.fallback_clear
            if self.arrived(right, goal):
                self.fallback_active = True
                self.advance()
            return goal, None
        if self.recovery_hold is None:
            self.recovery_hold = right.copy()
        return self.recovery_hold, None
