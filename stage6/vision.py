"""Estimate opening angle from the moving lid outline and fixed hinge."""

import numpy as np

from stage4.planner import GEOMETRY, LAYOUT_ORIGIN
from stage5.vision import HEAD, edge_distance, samples


PIVOT = LAYOUT_ORIGIN + GEOMETRY["lid_pivot"]
WIDTH = .350
LENGTH = .698
LID_TOP = .016


def lid_transform(angle, closed):
    x, y, z = np.moveaxis(np.asarray(closed), -1, 0)
    sine, cosine = np.sin(angle), np.cos(angle)
    return np.stack(np.broadcast_arrays(x, cosine * y + sine * z, -sine * y + cosine * z), axis=-1) + PIVOT


def lid_angle(obs, camera, previous=None, *, window=(.46, .11)):
    if HEAD not in obs:
        return None
    d = edge_distance(obs[HEAD])
    low, high = (0., np.pi / 2) if previous is None else (
        max(0., previous - window[0]), min(np.pi / 2, previous + window[1]))
    angles = np.linspace(low, high, 57)
    x = np.linspace(-WIDTH + .035, WIDTH - .035, 31)
    y = -np.linspace(.10, LENGTH - .027, 32)
    outline = np.concatenate((
        np.column_stack((x, np.full_like(x, -LENGTH), np.full_like(x, LID_TOP))),
        np.column_stack((np.full_like(y, -WIDTH), y, np.full_like(y, LID_TOP))),
        np.column_stack((np.full_like(y, WIDTH), y, np.full_like(y, LID_TOP))),
    ))
    trace = lid_transform(angles[:, None], outline)
    distances = samples(d, camera, trace)
    # In a side view the front edge can be above the image while a long
    # edge remains visible. Evaluate each line over the portion in frame.
    lines = np.split(distances, [len(x), len(x) + len(y)], axis=1)
    line_costs = []
    for line in lines:
        visible = line < 20.
        count = visible.sum(axis=1)
        clipped = np.minimum(line, 11.) * visible
        cost = clipped.sum(axis=1) / np.maximum(count, 1)
        line_costs.append(np.where(count >= 9, cost + .7 * (1. - visible.mean(axis=1)), 12.))
    costs = np.sort(np.stack(line_costs, axis=1), axis=1)
    cost = costs[:, 0] + .24 * costs[:, 1]
    if previous is not None:
        cost += 2.2 * abs(angles - previous)
    best = int(cost.argmin())
    return float(angles[best]) if costs[best, 0] < 6.5 else None
