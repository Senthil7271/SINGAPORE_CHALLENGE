"""Local PhysX adapter for the guarded Stage 6 force observation."""

import numpy as np


class PhysicsForceFeedback:
    def __init__(self, diagnostics, *, allow_lid_load=False):
        from isaaclab_physx.physics.physx_manager import IsaacEvents

        self.diagnostics = diagnostics
        self.expected_samples = diagnostics.env.cfg.decimation
        self.peak = np.zeros(3)
        self.samples = 0
        self.active = False
        self.unintended_lid_peak = 0.
        self.allowed_pad_rows = None
        self.pad_views = ()
        if allow_lid_load:
            fingers = {"left_gripper_l_finger_link", "left_gripper_r_finger_link"}
            if diagnostics.paths is not None:
                self.allowed_pad_rows = [i for i, path in enumerate(diagnostics.paths)
                                         if str(path).rsplit("/", 1)[-1] in fingers]
                found = len(self.allowed_pad_rows)
            else:
                self.pad_views = tuple(view for path, view in diagnostics.individual_views.items()
                                       if str(path).rsplit("/", 1)[-1] in fingers)
                found = len(self.pad_views)
            if found != len(fingers):
                raise RuntimeError("Both left fingertip contact sensors are required")
        self.callback = diagnostics.env.sim.physics_manager.register_callback(
            self.sample, IsaacEvents.POST_PHYSICS_STEP)

    def begin(self):
        self.samples = 0
        self.peak.fill(0.)
        self.unintended_lid_peak = 0.
        self.active = True

    def sample(self, _):
        if self.active:
            per_link = self.diagnostics.forces(self.diagnostics.view)
            loads = per_link.sum(axis=0)
            if self.allowed_pad_rows is not None:
                pads = per_link[self.allowed_pad_rows, 1].sum()
            else:
                pads = sum(self.diagnostics.forces(view)[0, 1] for view in self.pad_views)
            self.unintended_lid_peak = float(np.maximum(self.unintended_lid_peak, loads[1] - pads))
            self.peak = np.maximum(self.peak, loads)
            self.samples += 1

    def finish(self):
        self.active = False
        if self.samples != self.expected_samples:
            raise RuntimeError(f"Expected {self.expected_samples} physics force samples, got {self.samples}")
        return self.peak.copy()

    def close(self):
        self.callback.deregister()
