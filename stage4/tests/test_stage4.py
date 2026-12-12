import unittest

import numpy as np

from stage4.controller import ChamberCleaner, State
from stage4.transit import RIGHT_CARRY, Transit
from stage4.math3d import action, inverse, pose, quaternion
from stage4.planner import (GEOMETRY, LAYOUT_ORIGIN, ORDER, SPONGE, Geometry,
                            tabletop_grasp)


class MathTests(unittest.TestCase):
    def test_xyzw_half_turn_and_round_trip(self):
        for q in ((1,0,0,0), (0,1,0,0), (.3,.1,.4,.7)):
            t = pose((1., 2., 3.), q)
            np.testing.assert_allclose(t @ inverse(t), np.eye(4), atol=1e-12)
            np.testing.assert_allclose(pose(t[:3,3], quaternion(t)), t, atol=1e-12)
        np.testing.assert_allclose(pose((0,0,0), (1,0,0,0))[:3,:3], np.diag([1,-1,-1]))

    def test_action_layout(self):
        left, right = pose([1,2,3], [0,0,0,1]), pose([4,5,6], [0,1,0,0])
        row = action(left, right, 1, -1, (.1,.2,.3))
        self.assertEqual(row.shape, (19,))
        self.assertEqual(row.dtype, np.float32)
        np.testing.assert_allclose(row[:7], [1,2,3,0,0,0,1])
        np.testing.assert_allclose(row[7:14], [4,5,6,0,1,0,0])
        np.testing.assert_allclose(row[14:], [1,-1,.1,.2,.3], atol=1e-7)


class PlannerTests(unittest.TestCase):
    def test_all_faces_approach_stroke_and_exit(self):
        sponge, wrist = tabletop_grasp([.375,-.547,.765], .24)
        grasp = inverse(wrist) @ sponge
        geometry = Geometry(-np.pi/2)
        np.testing.assert_allclose(np.ptp(SPONGE, axis=0), [.10,.05,.03], atol=1e-5)
        for name in ORDER:
            with self.subTest(face=name):
                plan = geometry.plan(name, grasp)
                face = GEOMETRY["faces"][name]
                axis = face["axis"]
                self.assertAlmostEqual(plan.stroke_end[axis,3], plan.contact[axis,3])
                self.assertGreaterEqual(np.linalg.norm(plan.stroke_end[:3,3]-plan.contact[:3,3]), .049)
                self.assertTrue(geometry.clear_segment(plan.above, plan.precontact, grasp))
                self.assertTrue(geometry.clear_segment(plan.contact, plan.stroke_end, grasp, name))
                self.assertTrue(geometry.clear_segment(plan.retract, plan.exit, grasp))
                self.assertGreater(plan.exit[2,3], .20)

    def test_swept_route_rejects_direct_crossing(self):
        planner = Transit(Geometry(-np.pi/2))
        clouds = [("held_tool", np.array([[0.,0.,0.], [.10,.10,.06]]))]
        start = pose([.20,-.8,1.], [0,0,0,1])
        dock = pose([-.60,-.75,1.], [0,0,0,1])
        # A line through the cavity is blocked independently of the planned dock route.
        collision_target = pose([-.70,-.30,1.], [0,0,0,1])
        self.assertFalse(planner.segment_clear(start,collision_target,clouds))
        route = planner.route(start,dock,clouds)
        self.assertIsNotNone(route)
        self.assertLessEqual(route[0][1,3], -1.18)

    def test_checked_floor_bridge(self):
        sponge, wrist = tabletop_grasp([.351,-.507,.765],-.55)
        grasp = inverse(wrist) @ sponge
        chamber = Geometry(-np.pi/2)
        floor = chamber.plan("floor", grasp)
        start = floor.above @ inverse(grasp)
        end = floor.precontact @ inverse(grasp)
        bridge = chamber.entry_bridge(start,end,grasp)
        self.assertIsNotNone(bridge)
        self.assertTrue(all(chamber.wrist_segment_clear(a,b,grasp)
                            for a,b in zip([start,*bridge],bridge)))

    def test_center_post_blocks_floor_entry(self):
        sponge, wrist = tabletop_grasp([0,.009,-.156], 0)
        names = {name for _, name in Geometry(-np.pi/2).collisions(sponge, inverse(wrist) @ sponge, "floor")}
        self.assertIn("Chamber001_Collider23", names)


def kinematic_trace(max_steps=6500, approach_only=True, stop_after_passes=None, order=None):
    """Perfect wrist tracking and simple base integration. No physics or RGB inference."""
    root = pose([.4,-.85,.032], [0,0,np.sqrt(.5),np.sqrt(.5)])
    wrists = [pose([.28,.28,1.10], [0,0,0,1]), pose([.29,-.24,1.1], [0,0,0,1])]

    def frames(_):
        return np.eye(4), wrists, root[:3,:3], root[:3,3]

    cleaner = ChamberCleaner(frames=frames,
                             localizer=lambda *_: (np.array([.375,-.547,.765]), .24),
                             verifier=lambda _: True, envelope=lambda *_: [],
                             predict_envelope=lambda *_: [],
                             **({} if order is None else {"order": order}))
    for _ in range(max_steps):
        row = cleaner.step({})
        goal = pose(row[7:10], row[10:14])
        if np.any(row[16:]):
            delta = float(row[18])*.02
            root = root @ pose([*row[16:18]*.02, 0], [0,0,np.sin(delta/2),np.cos(delta/2)])
        wrists[0] = pose(row[:3], row[3:7])
        wrists[1] = goal
        wrist = root @ goal
        sponge = wrist @ cleaner.grasp if cleaner.holding else None
        yield cleaner, wrist, sponge, root
        done_passes = stop_after_passes is not None and set(stop_after_passes).issubset(cleaner.completed_passes)
        if (approach_only and cleaner.above_rim_ready) or done_passes or cleaner.done or cleaner.state == State.RECOVERY:
            break


class ControllerTests(unittest.TestCase):
    def test_successful_kinematic_flow(self):
        states = []
        for cleaner, *_ in kinematic_trace():
            if not states or states[-1] != cleaner.state:
                states.append(cleaner.state)
        self.assertIsNone(cleaner.failure)
        self.assertEqual(cleaner.completed_passes, [])
        self.assertEqual(states, [
            State.LOCALIZE_SPONGE, State.APPROACH_SPONGE, State.ALIGN_GRIPPER,
            State.GRASP_SPONGE, State.LIFT_SPONGE, State.VERIFY_GRASP,
            State.STOW_LEFT_ARM, State.VERIFY_LEFT_STOW, State.ESTABLISH_RIGHT_CARRY_POSE,
            State.VERIFY_CARRY_CLEARANCE, State.RETRACT_TO_CLEAR_CORRIDOR, State.TRANSIT_TO_CHAMBER,
            State.DOCK_AT_WIPE_STATION, State.VERIFY_ABOVE_RIM_POSE, State.CROSS_RIM,
        ])
        self.assertTrue(cleaner.above_rim_ready)

    def test_x_neg_high_wrist_plan_and_kinematic_flow(self):
        sponge, wrist = tabletop_grasp([.375,-.547,.765], .24)
        grasp = inverse(wrist) @ sponge
        chamber = Geometry(-np.pi/2)
        plan = chamber.plan("x_neg", grasp)
        wrist_contact = plan.contact @ inverse(grasp)
        self.assertGreater(wrist_contact[2, 3], .22)
        self.assertEqual(len(chamber.entry_bridge(plan.above @ inverse(grasp), plan.precontact @ inverse(grasp), grasp)), 1)
        self.assertEqual(len(chamber.entry_bridge(plan.retract @ inverse(grasp), plan.above @ inverse(grasp), grasp)), 1)
        states = []
        for cleaner, *_ in kinematic_trace(max_steps=8000, approach_only=False, stop_after_passes=("floor", "x_neg"), order=("floor", "x_neg")):
            if not states or states[-1] != cleaner.state:
                states.append(cleaner.state)
        self.assertIsNone(cleaner.failure)
        self.assertTrue(cleaner.holding)
        self.assertEqual(cleaner.completed_passes, ["floor", "x_neg"])
        self.assertIn(State.WIPE_FLOOR, states)
        self.assertIn(State.WIPE_X_NEG, states)

    def test_all_faces_plans_and_kinematic_flow(self):
        sponge, wrist = tabletop_grasp([.3511833,-.5076674,.765], 2.571074)
        grasp = inverse(wrist) @ sponge
        chamber = Geometry(-np.pi/2)
        transit = Transit(chamber)
        for face in ("y_neg", "x_pos", "y_pos"):
            plan = chamber.plan(face, grasp)
            station = pose(LAYOUT_ORIGIN, (0,0,0,1)) @ plan.station
            self.assertIsNone(transit.collision(station, [], margin=.018))
            self.assertIsNotNone(chamber.entry_bridge(plan.above @ inverse(grasp), plan.precontact @ inverse(grasp), grasp))
            self.assertIsNotNone(chamber.entry_bridge(plan.retract @ inverse(grasp), plan.above @ inverse(grasp), grasp))
        states = []
        for cleaner, *_ in kinematic_trace(max_steps=20000, approach_only=False):
            if not states or states[-1] != cleaner.state:
                states.append(cleaner.state)
            if cleaner.done:
                break
        self.assertIsNone(cleaner.failure)
        self.assertTrue(cleaner.done)
        self.assertEqual(cleaner.completed_passes, list(ORDER))
        self.assertIn(State.WIPE_Y_NEG, states)
        self.assertIn(State.WIPE_X_POS, states)
        self.assertIn(State.WIPE_Y_POS, states)
        self.assertIn(State.RETURN_SPONGE, states)
        self.assertIn(State.RETRACT, states)

    def test_missing_detection_enters_recovery(self):
        identity = np.eye(4)
        cleaner = ChamberCleaner(frames=lambda _: (identity, [identity]*2,
                                                     identity[:3,:3], LAYOUT_ORIGIN),
                                 localizer=lambda *_: None)
        for _ in range(190):
            row = cleaner.step({})
        self.assertEqual(cleaner.state, State.RECOVERY)
        self.assertFalse(cleaner.done)
        self.assertTrue(np.all(row[16:] == 0))
        self.assertEqual(row[15], 1.)


if __name__ == "__main__":
    unittest.main()
