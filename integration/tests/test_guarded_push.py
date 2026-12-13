import unittest
from unittest.mock import patch

import numpy as np

from stage6.guarded_push import GuardedLeftPush, contact_geometry
from stage6.vision import PIVOT


class GuardedPushTests(unittest.TestCase):
    def test_force_feedback_fails_closed(self):
        wrist = np.eye(4)
        for loads in (None, [0., np.nan, 0.], [0., 30., 0.]):
            with self.subTest(loads=loads):
                controller = GuardedLeftPush()
                obs = {} if loads is None else {"fixture_forces_n": loads}
                with patch("stage6.guarded_push.frames", return_value=(wrist, (wrist, wrist), wrist)):
                    command = controller.step(obs)
                self.assertIsNotNone(controller.failure)
                np.testing.assert_array_equal(command[16:], np.zeros(3))

    def test_contact_remains_on_outer_face_as_lid_descends(self):
        for angle in np.linspace(0., np.pi / 2, 20):
            contact, normal, rotation = contact_geometry(angle)
            self.assertAlmostEqual(np.linalg.norm(normal), 1.)
            self.assertAlmostEqual((contact - PIVOT) @ normal, .016)
            self.assertAlmostEqual(np.linalg.det(rotation), 1.)


if __name__ == "__main__":
    unittest.main()
