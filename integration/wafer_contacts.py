"""Read wafer-to-chamber contacts in the local PhysX runner."""

import numpy as np

from stage5.vision import SEAT


class WaferContacts:
    BODY = "/World/envs/env_0/Scene/Chamber002_01/Chamber002"
    CHAMBER = "/World/envs/env_0/Scene/Chamber001_01/"

    @classmethod
    def enable(cls, stage):
        from robofinals.utils.usd_utils import OpenUsd

        if not OpenUsd.enable_contact_reporter(stage.GetPrimAtPath(cls.BODY)):
            raise RuntimeError(f"Could not enable wafer contact reporting for {cls.BODY}")

    def __init__(self, env):
        self.env = env
        self.view = env.sim.physics_sim_view.create_rigid_contact_view(
            self.BODY,
            filter_patterns=[self.CHAMBER + "Chamber001", self.CHAMBER + "Chamber001_Lid001"],
            max_contact_data_count=128,
        )
        if self.view.sensor_count != 1 or self.view.filter_count != 2:
            raise RuntimeError("PhysX did not resolve the wafer and both chamber contact bodies")

    def read(self, allow_support):
        from robofinals.utils.isaac_data_compat import as_torch

        impulses, positions, _, _, counts, starts = self.view.get_contact_data(dt=self.env.physics_dt)
        magnitudes, positions, counts, starts = (
            as_torch(item).detach().cpu().numpy() for item in (impulses, positions, counts, starts)
        )
        origin = as_torch(self.env.scene.env_origins)[0].detach().cpu().numpy()
        expected = unexpected = 0.
        for fixture, (count, start) in enumerate(zip(counts.flat, starts.flat)):
            for idx in range(int(start), int(start) + int(count)):
                xyz = positions[idx] - origin
                force = abs(float(np.asarray(magnitudes[idx]).item()))
                if not np.isfinite(force):
                    raise RuntimeError("Nonfinite wafer contact force")
                support = (allow_support and fixture == 0
                           and np.linalg.norm(xyz[:2] - SEAT[:2]) <= .123
                           and .966 <= xyz[2] <= 1.012)
                if support:
                    expected = max(expected, force)
                else:
                    unexpected = max(unexpected, force)
        return expected, unexpected
