"""Small NumPy pose helpers. Quaternions at policy boundaries are XYZW."""
import numpy as np


def pose(position, quaternion):
    q = np.asarray(quaternion, dtype=float)
    norm = np.linalg.norm(q)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("Invalid rotation quaternion")
    x, y, z, w = q / norm
    result = np.eye(4)
    result[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ]
    result[:3, 3] = position
    return result


def quaternion(matrix):
    """Convert a proper rotation to an XYZW quaternion, including half turns."""
    r = np.asarray(matrix)[:3, :3]
    k = np.array([
        [r[0,0]-r[1,1]-r[2,2], r[1,0]+r[0,1], r[2,0]+r[0,2], r[2,1]-r[1,2]],
        [r[1,0]+r[0,1], r[1,1]-r[0,0]-r[2,2], r[2,1]+r[1,2], r[0,2]-r[2,0]],
        [r[2,0]+r[0,2], r[2,1]+r[1,2], r[2,2]-r[0,0]-r[1,1], r[1,0]-r[0,1]],
        [r[2,1]-r[1,2], r[0,2]-r[2,0], r[1,0]-r[0,1], np.trace(r)],
    ])
    q = np.linalg.eigh(k)[1][:, -1]
    return -q if q[3] < 0 else q


def inverse(matrix):
    result = np.eye(4)
    result[:3, :3] = matrix[:3, :3].T
    result[:3, 3] = -result[:3, :3] @ matrix[:3, 3]
    return result


def points(matrix, xyz):
    return np.asarray(xyz) @ matrix[:3, :3].T + matrix[:3, 3]


def rotation_error(a, b):
    return 2 * np.arccos(np.clip(abs(quaternion(a) @ quaternion(b)), 0, 1))


def interpolate(a, b, fraction):
    q, r = quaternion(a), quaternion(b)
    dot = q @ r
    if dot < 0:
        r, dot = -r, -dot
    angle = np.arccos(np.clip(dot, 0, 1))
    if angle > 1e-5:
        blend = (np.sin((1-fraction)*angle)*q + np.sin(fraction*angle)*r) / np.sin(angle)
    else:
        blend = (1-fraction)*q + fraction*r
    return pose((1-fraction)*a[:3,3] + fraction*b[:3,3], blend)


def rate_limit(a, b, translation, rotation):
    distance = np.linalg.norm(a[:3,3] - b[:3,3])
    angle = rotation_error(a, b)
    return interpolate(a, b, min(1., translation/max(distance, 1e-9), rotation/max(angle, 1e-9)))


def action(left, right, left_grip=1., right_grip=1., base=(0., 0., 0.)):
    values = np.asarray([*left[:3,3], *quaternion(left), *right[:3,3], *quaternion(right),
                         left_grip, right_grip, *base], dtype=np.float32)
    if values.shape != (19,) or not np.isfinite(values).all():
        raise ValueError("Invalid Galbot action")
    return values
