import unittest
from unittest.mock import patch

import numpy as np

from integration.motion import arm_clouds, body_clouds, joints_and_links, near, shift, station
from stage4.math3d import interpolate, inverse, points, pose
from stage4.transit import LEFT_STOW, RIGHT_CARRY
from stage5.controller import PART_ENVELOPE
from stage6.left_side import (
    DOCK, GRASP_REACH, RAIL, RAIL_CONTACT, ROUTE, FlankScene, LeftSideCloser, handle_target, hinge_station_y,
)
from stage6.left_push import LEADING_TIP, PANEL_CONTACT, PANEL_POINT, panel_pose
from stage6.vision import lid_transform


class LeftSideTests(unittest.TestCase):
    def setUp(self):
        self.obs = {"joint_pos": np.zeros(77)}
        self.indices = ([50, 53, 55, 57, 59, 61, 63], [51, 54, 56, 58, 60, 62, 64])
        # Observed arm branch at the successful seed-1 Stage 5 endpoint.
        self.obs["joint_pos"][self.indices[0]] = [
            -.30756, -.13566, -.37077, -.66538, -.37228, .71268, .18643,
        ]
        self.obs["joint_pos"][self.indices[1]] = [
            -.50366, -1.07644, 1.45071, .72822, 1.99457, -.59093, .74616,
        ]

    def solve(self, side, goal):
        q, links = joints_and_links(self.obs, side, goal, iterations=110)
        self.obs["joint_pos"][self.indices[side]] = q
        return links

    def test_left_flank_route_from_stage5_clears_scene(self):
        envelope = body_clouds(self.obs)
        for side in (0, 1):
            envelope.extend(arm_clouds(side, joints_and_links(self.obs, side)[1], 1.))
        poses = [station(-.543, -.941, 1.562), station(-.543, -1.08, 1.562),
                 *(station(*p) for p in ROUTE), station(*DOCK)]
        scene = FlankScene()
        for start, end in zip(poses, poses[1:]):
            self.assertTrue(scene.segment_clear(start, end, envelope), scene.last_blocked)

    def test_left_approach_and_sampled_hinge_arc(self):
        base = station(*DOCK)
        pre = inverse(base) @ handle_target(np.pi / 2, .38)
        grasp = inverse(base) @ handle_target(np.pi / 2, GRASP_REACH)
        scene = FlankScene()
        for start, end in ((LEFT_STOW, pre), (pre, grasp)):
            for fraction in np.linspace(0, 1, 21):
                goal = interpolate(start, end, fraction)
                links = self.solve(0, goal)
                self.assertTrue(near(links[-1], goal, .008, .13), (fraction, links[-1][:3, 3], goal[:3, 3]))
                self.assertIsNone(scene.collision(base, arm_clouds(0, links, 1.)))
        for angle in np.linspace(np.pi / 2, 0., 21):
            base = station(DOCK[0], hinge_station_y(DOCK[1], np.pi / 2, angle), DOCK[2])
            target = handle_target(angle, GRASP_REACH)
            np.testing.assert_allclose(points(target, [-GRASP_REACH, 0., 0.]),
                                       lid_transform(angle, RAIL))
            goal = inverse(base) @ target
            links = self.solve(0, goal)
            self.assertTrue(near(links[-1], goal, .017, .14), angle)
            envelope = [*body_clouds(self.obs), *arm_clouds(0, links, -1.),
                        *arm_clouds(1, joints_and_links(self.obs, 1)[1], 1.)]
            self.assertIsNone(FlankScene(angle).collision(base, envelope, intended=RAIL_CONTACT))

        released = inverse(base) @ handle_target(0., GRASP_REACH)
        retreat = inverse(base) @ shift(handle_target(0., GRASP_REACH), dx=-.125, dy=.06, dz=.05)
        scene = FlankScene(0.)
        for start, end in ((released, retreat), (retreat, LEFT_STOW)):
            for fraction in np.linspace(0, 1, 21):
                goal = interpolate(start, end, fraction)
                links = self.solve(0, goal)
                self.assertTrue(near(links[-1], goal, .017, .14))
                self.assertIsNone(scene.collision(base, arm_clouds(0, links, 1.)))

    def test_engage_trim_does_not_compensate_for_axial_approach_lag(self):
        controller = LeftSideCloser(observe=lambda *_: np.pi / 2)
        controller.change("engage")
        base = station(*DOCK)
        goal = handle_target(np.pi / 2, GRASP_REACH)
        axis, jaw, normal = goal[:3, :3].T
        wrist = shift(goal, *(.024 * axis))
        obs = {"gripper_pos": [0., 0.]}
        with patch.object(controller.motion, "arms"):
            with patch("stage6.left_side.frames", return_value=(base, [inverse(base) @ wrist, RIGHT_CARRY], base)):
                controller.step(obs)
            np.testing.assert_array_equal(controller.trim, np.zeros(3))

            wrist = shift(goal, *(.005 * axis - .010 * jaw + .008 * normal))
            with patch("stage6.left_side.frames", return_value=(base, [inverse(base) @ wrist, RIGHT_CARRY], base)):
                controller.step(obs)
            self.assertAlmostEqual(controller.trim @ axis, 0.)
            self.assertGreater(controller.trim @ jaw, 0.)

    def test_lid_arc_clears_the_wafer_at_the_live_handoff(self):
        wafer = pose([-.51447, -.24008, 1.00723], [-.06396, .05377, -.04049, .99568])
        for angle in np.linspace(np.pi / 2, 0., 101):
            scene = FlankScene(angle)
            stationary = tuple(name for name in scene.names if "_Lid" not in name)
            self.assertIsNone(scene.payload_collision([wafer], PART_ENVELOPE, intended=stationary))

    def test_open_pad_follows_outer_panel_through_full_arc(self):
        angle = np.pi / 2
        base = station(*DOCK)
        start = LEFT_STOW
        for clearance in (.07, .002):
            target = inverse(base) @ panel_pose(angle, clearance)
            for fraction in np.linspace(0, 1, 21):
                goal = interpolate(start, target, fraction)
                links = self.solve(0, goal)
                self.assertTrue(near(links[-1], goal, .016, .14))
                allowed = PANEL_CONTACT if clearance < .01 else ()
                self.assertIsNone(FlankScene(angle).collision(base, arm_clouds(0, links, 1.), intended=allowed))
            start = target
        initial = lid_transform(angle, PANEL_POINT)
        self.assertGreater(np.linalg.norm(panel_pose(angle, 0.)[:3, 3] - panel_pose(0., 0.)[:3, 3]), .30)
        for angle in np.linspace(np.pi / 2, 0., 33):
            contact = lid_transform(angle, PANEL_POINT)
            target = panel_pose(angle, 0.)
            np.testing.assert_allclose(points(target, LEADING_TIP), contact)
            base = station(DOCK[0], DOCK[1] + .55 * (contact[1] - initial[1]), DOCK[2])
            goal = inverse(base) @ target
            links = self.solve(0, goal)
            self.assertTrue(near(links[-1], goal, .018, .14))
            envelope = [*body_clouds(self.obs), *arm_clouds(0, links, 1.),
                        *arm_clouds(1, joints_and_links(self.obs, 1)[1], 1.)]
            self.assertIsNone(FlankScene(angle).collision(base, envelope, intended=PANEL_CONTACT))

    def test_jaw_stays_closed_as_arm_advances_along_hinge(self):
        controller = LeftSideCloser(observe=lambda *_: np.pi / 2)
        controller.change("grasp")
        controller.grip = -1.
        controller.advance_steps = 0
        controller.capture = handle_target(np.pi / 2, GRASP_REACH)
        base = station(*DOCK)
        wrists = [inverse(base) @ controller.capture, RIGHT_CARRY]
        with (patch("stage6.left_side.frames", return_value=(base, wrists, base)),
              patch.object(FlankScene, "collision", return_value=None),
              patch.object(controller.motion, "arms", return_value=np.zeros(19)) as arms):
            controller.motion.commanded = wrists
            controller.step({"gripper_pos": [.86, 0.]})
            self.assertEqual(controller.phase, "grasp")
            self.assertLess((base @ arms.call_args.args[3][0])[1, 3], controller.capture[1, 3])
            controller.step({"gripper_pos": [1.46196, 0.]})
            self.assertEqual(controller.phase, "pull")
            self.assertEqual(arms.call_args.kwargs["left_grip"], -1.)
            first = base @ arms.call_args.args[3][0]
            controller.advance_steps = 24
            controller.step({**self.obs, "gripper_pos": [1.61, 0.]})
            advanced = base @ arms.call_args.args[3][0]
        self.assertEqual(arms.call_args.kwargs["left_grip"], -1.)
        self.assertLess(advanced[1, 3], first[1, 3] - .004)


if __name__ == "__main__":
    unittest.main()
