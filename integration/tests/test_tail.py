import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from integration.motion import Scene, arm_clouds, body_clouds, joints_and_links, near, opposing_arm_overlap, shift, station
from integration.policy import ChamberServiceTail
from stage4.controller import State
from stage4.math3d import interpolate, inverse, points, pose
from stage4.transit import LEFT_STOW, RIGHT_CARRY
from stage5.controller import PART_ENVELOPE, SEAT_SUPPORTS, WaferInstaller
from stage5.vision import BAR, PICKUP, RIM, SEAT, locate_wafer, project
from stage6.controller import CONTACT_RADIUS, DOCK, PAD, REAR_ROUTE, contact_pose
from stage6.handle import CAPTURE_REACH, HANDLE, HandleLidCloser, handle_pose
from stage6.vision import LID_TOP, LENGTH, PIVOT, WIDTH, lid_angle, lid_transform


class GeometryTests(unittest.TestCase):
    def test_pinhole_fit_estimates_wafer_center(self):
        rotation = np.diag([1., -1., -1.])
        camera = pose(PICKUP + [.006, .050, .82], Rotation.from_matrix(rotation).as_quat())
        center = PICKUP + [.018, -.012, 0.]
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        xyz = np.r_[RIM + center, BAR + center]
        uv, depth = project(camera, xyz)
        self.assertTrue((depth > 0).all())
        xy = uv.round().astype(np.int32)
        cv2.polylines(rgb, [xy[:len(RIM)]], True, (210, 210, 210), 2)
        cv2.line(rgb, xy[len(RIM)], xy[-1], (180, 180, 180), 2)
        result = locate_wafer(rgb, camera, PICKUP, .050)
        self.assertIsNotNone(result)
        self.assertLess(np.linalg.norm(result[0] - center), .016)
        self.assertIsNone(locate_wafer(np.zeros_like(rgb), camera, PICKUP))

    def test_tray_prior_rejects_a_diagonal_reflection(self):
        camera = pose(PICKUP + [.006, .050, .82], Rotation.from_matrix(np.diag([1., -1., -1.])).as_quat())
        rgb = np.zeros((480, 640, 3), dtype=np.uint8)
        uv, _ = project(camera, PICKUP + np.r_[RIM, BAR])
        xy = uv.round().astype(np.int32)
        cv2.polylines(rgb, [xy[:len(RIM)]], True, (210, 210, 210), 2)
        cv2.line(rgb, xy[len(RIM)], xy[-1], (100, 100, 100), 2)
        cv2.line(rgb, (300, 228), (349, 273), (255, 255, 255), 3)
        fit = locate_wafer(rgb, camera, PICKUP, .025, tray_aligned=True)
        self.assertIsNotNone(fit)
        self.assertLessEqual(abs(fit[1]), .14)
        self.assertLess(np.linalg.norm(fit[0] - PICKUP), .020)

    def test_contact_follows_hinge_and_clearance(self):
        x_axis = np.array([1., 0., 0.])
        for angle in np.linspace(0., np.pi / 2, 11):
            contact = points(contact_pose(angle, 0.), PAD)
            clearance = points(contact_pose(angle, .025), PAD)
            self.assertAlmostEqual(np.linalg.norm(clearance - contact), .025)
            self.assertAlmostEqual((clearance - contact) @ x_axis, 0.)
            self.assertGreater((clearance - contact) @ [0., np.sin(angle), np.cos(angle)], .024)
            self.assertAlmostEqual(np.linalg.norm((contact - PIVOT)[1:]), np.hypot(CONTACT_RADIUS, LID_TOP))
        self.assertTrue(np.allclose(lid_transform(.7, [0., 0., 0.]), PIVOT))

    def test_lid_tracking_uses_visible_edges_when_front_is_clipped(self):
        from examples.policy_docker.chamber_open_bimanual import HEAD as HEAD_LINKS
        from examples.policy_docker.chamber_open_bimanual import HEAD_MOUNT, LEGS, chain

        q = np.zeros(77)
        camera = station(*DOCK) @ chain(q, HEAD_LINKS, "head", chain(q, LEGS, "leg")) @ HEAD_MOUNT
        outline = [[-WIDTH, 0., LID_TOP], [WIDTH, 0., LID_TOP],
                   [WIDTH, -LENGTH, LID_TOP], [-WIDTH, -LENGTH, LID_TOP]]
        for expected in [np.pi / 2, 1.30, .65, .0]:
            rgb = np.zeros((480, 640, 3), dtype=np.uint8)
            uv, _ = project(camera, lid_transform(expected, outline))
            cv2.polylines(rgb, [uv.round().astype(np.int32)], True, (220, 220, 220), 2)
            result = lid_angle({"first_person_camera_rgb": rgb}, camera, min(np.pi / 2, expected + .07))
            self.assertIsNotNone(result)
            self.assertAlmostEqual(result, expected, delta=.055)

    def test_reference_wrist_poses_are_joint_feasible(self):
        seed = np.zeros(77)
        installer = WaferInstaller()
        pick, initial = installer.plan_pick(PICKUP, 0.)
        grasp = inverse(pick) @ initial
        seat = shift(initial, *(SEAT - PICKUP)) @ inverse(grasp)
        pickup_station = station(.055, -.969, np.pi / 2)
        chamber_station = station(-.55, -.951, np.pi / 2)
        rear_station = station(*DOCK)
        targets = [
            RIGHT_CARRY, inverse(pickup_station) @ shift(pick, dx=.055, dz=.13),
            inverse(pickup_station) @ pick, inverse(pickup_station) @ shift(pick, dz=.115),
            inverse(chamber_station) @ shift(seat, dz=.205), inverse(chamber_station) @ seat,
            *[inverse(rear_station) @ contact_pose(angle, .015) for angle in np.linspace(np.pi / 2, 1.30, 7)],
        ]
        for goal in targets:
            q, links = joints_and_links({"joint_pos": seed}, 1, goal, iterations=110)
            self.assertTrue(near(links[-1], goal, .013, .055), msg=str(goal[:3, 3]))
            seed[[51, 54, 56, 58, 60, 62, 64]] = q

    def test_rear_route_preserves_full_robot_clearance(self):
        q = np.zeros(77)
        obs = {"joint_pos": q}
        left, _ = joints_and_links(obs, 0, LEFT_STOW, iterations=110)
        right, _ = joints_and_links(obs, 1, RIGHT_CARRY, iterations=110)
        q[[50, 53, 55, 57, 59, 61, 63]] = left
        q[[51, 54, 56, 58, 60, 62, 64]] = right
        envelope = [*body_clouds(obs), *arm_clouds(0, joints_and_links(obs, 0)[1], 1.),
                    *arm_clouds(1, joints_and_links(obs, 1)[1], 1.)]
        scene = Scene()
        route = [station(-.55, -.95, np.pi / 2), *[station(*item) for item in REAR_ROUTE], station(*DOCK)]
        for start, end in zip(route, route[1:]):
            self.assertTrue(scene.segment_clear(start, end, envelope), msg=str(scene.last_blocked))

    def test_both_arms_have_a_clear_rear_approach(self):
        q = np.zeros(77)
        names = ([50, 53, 55, 57, 59, 61, 63], [51, 54, 56, 58, 60, 62, 64])
        obs = {"joint_pos": q}
        root = station(*DOCK)
        starts = [LEFT_STOW, RIGHT_CARRY]
        targets = [inverse(root) @ contact_pose(np.pi / 2, .047, side) for side in (.185, -.185)]
        for i, initial in enumerate(starts):
            q[names[i]], _ = joints_and_links(obs, i, initial, iterations=110)
        scene = Scene()
        for fraction in np.linspace(0, 1, 21):
            envelopes = []
            for side, (initial, target) in enumerate(zip(starts, targets)):
                goal = interpolate(initial, target, fraction)
                q[names[side]], links = joints_and_links(obs, side, goal, iterations=65)
                self.assertTrue(near(links[-1], goal, .018, .095))
                envelopes.append(list(arm_clouds(side, links, 1.)))
            self.assertIsNone(opposing_arm_overlap(*envelopes))
            self.assertIsNone(scene.collision(root, [*envelopes[0], *envelopes[1]]))

    def test_handle_grasp_tracks_handle_through_hinge_motion(self):
        for angle in np.linspace(np.pi / 2, 1.27, 8):
            wrist = handle_pose(angle, CAPTURE_REACH)
            np.testing.assert_allclose(points(wrist, [-CAPTURE_REACH, 0., 0.]),
                                       lid_transform(angle, HANDLE), atol=1e-8)

    def test_wafer_sweep_rejects_low_corner_crossing(self):
        scene = Scene()
        start = pose([.014, -.440, .872], [0., 0., 0., 1.])
        prior_carry = shift(start, dx=-.075, dy=-.150, dz=.413)
        clearance = shift(start, dx=.045, dy=-.135, dz=.380)
        legacy_sweep = [interpolate(start, prior_carry, t) for t in np.linspace(0, 1, 41)]
        self.assertIsNotNone(scene.payload_collision(legacy_sweep, PART_ENVELOPE))
        for begin, end in [(start, clearance), (clearance, prior_carry)]:
            safe_sweep = [interpolate(begin, end, t) for t in np.linspace(0, 1, 41)]
            self.assertIsNone(scene.payload_collision(safe_sweep, PART_ENVELOPE))

    def test_wafer_support_exception_never_exempts_rim(self):
        scene = Scene()
        seat = pose(SEAT, [0., 0., 0., 1.])
        self.assertIsNotNone(scene.payload_collision([seat], PART_ENVELOPE))
        self.assertIsNone(scene.payload_collision([seat], PART_ENVELOPE, intended=SEAT_SUPPORTS))
        rim = pose([-.23, -.60, 1.14], [0., 0., 0., 1.])
        self.assertIsNotNone(scene.payload_collision([rim], PART_ENVELOPE, intended=SEAT_SUPPORTS))

    def test_collision_query_includes_fixed_chamber(self):
        scene = Scene()
        root = np.eye(4)
        self.assertIsNone(scene.collision(root, [("right_pad", [[3., 3., 3.]])]))
        self.assertIsNotNone(scene.collision(root, [("right_pad", [[-.522, -.600, 1.14]])]))


class TransitionTests(unittest.TestCase):
    def test_handle_backoff_applies_on_capture_transition(self):
        controller = HandleLidCloser(observe=lambda *_: np.pi / 2)
        controller.phase = "handle_grasp"
        controller.capture_pose = handle_pose(np.pi / 2, CAPTURE_REACH)
        controller.grip = -1.
        wrist = controller.capture_pose.copy()
        with (patch("stage6.handle.frames", return_value=(np.eye(4), [LEFT_STOW, wrist], np.eye(4))),
              patch.object(controller.motion, "arms") as commanded):
            controller.step({"gripper_pos": [0., 1.58]})
        self.assertEqual(controller.phase, "handle_pull")
        self.assertEqual(commanded.call_args.args[4], 1.)

    def test_tail_waits_for_verified_controller_completion(self):
        prior = SimpleNamespace(done=False, failure=None, state=State.RETRACT, step=lambda _: "clean")
        install = SimpleNamespace(done=False, failure=None, step=lambda _: "replace")
        close = SimpleNamespace(done=False, failure=None, step=lambda _: "close")
        with (patch("integration.policy.ChamberCleaner", return_value=prior),
              patch("integration.policy.WaferInstaller", return_value=install),
              patch("integration.policy.LeftSideCloser", return_value=close)):
            policy = ChamberServiceTail()
        self.assertEqual(policy.step({}), "clean")
        prior.done, prior.state = True, State.COMPLETE
        self.assertEqual(policy.step({}), "clean")
        self.assertEqual(policy.step({}), "replace")
        self.assertEqual(policy.stage, 5)
        install.done = True
        self.assertEqual(policy.step({}), "replace")
        self.assertEqual(policy.step({}), "close")
        self.assertFalse(policy.done)
        close.done = True
        self.assertTrue(policy.done)


if __name__ == "__main__":
    unittest.main()
