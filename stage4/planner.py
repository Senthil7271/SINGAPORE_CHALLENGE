"""Conservative end-effector clearance checks in the authored chamber frame."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .math3d import interpolate, inverse, points, pose, rotation_error

DIRECTORY = Path(__file__).resolve().parent
GEOMETRY = json.loads((DIRECTORY / "geometry.json").read_text())
REFERENCE = json.loads((DIRECTORY / "reference.json").read_text())
ORDER = ("x_pos", "floor", "x_neg", "y_neg", "y_pos")
SPONGE = np.array(GEOMETRY["sponge_vertices"])
LAYOUT_ORIGIN = np.array(GEOMETRY["chamber_origin"])
# Offline tuning seeds. Table Z is the demonstrated resting center minus half thickness.
TABLE_SPONGE_Z = .765
ABOVE_RIM = .30
CONTACT_HOLD_S = .84
TOOL_TO_LINK = np.diag([1., -1., -1., 1.])
HANDOFF = REFERENCE["right_handoff_grasp"]


def unpack(data):
    return pose(data["xyz"], data["xyzw"])


def corners(bounds):
    lo, hi = np.asarray(bounds)
    return np.array([[x, y, z] for x in (lo[0], hi[0])
                     for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])


# Loaded main pad envelope reconstructed from the model at reference row 1350.
# Bracket tracking and grasp variation with an extra 4 mm in the collision query.
LOADED_PADS = [
    [[-.306, .016, -.011], [-.244, .031, .011]],
    [[-.306, -.031, -.011], [-.244, -.016, .011]],
]
# Connect the pad backs to the wrist using a conservative flange/knuckle envelope.
HAND = [corners(b) for b in [*LOADED_PADS, [[-.246,-.052,-.026],[-.174,.052,.026]],
                             [[-.174,-.045,-.044],[.018,.045,.044]],
                             *GEOMETRY["wrist_colliders"]]]


@dataclass(frozen=True)
class WipePlan:
    face: str
    station: np.ndarray
    above: np.ndarray
    precontact: np.ndarray
    contact: np.ndarray
    stroke_end: np.ndarray
    retract: np.ndarray
    exit: np.ndarray


class Geometry:
    def __init__(self, lid_angle):
        half = lid_angle / 2
        rotate = pose((0, 0, 0), (np.sin(half), 0, 0, np.cos(half)))
        pivot = np.array(GEOMETRY["lid_pivot"])
        self.names = list(GEOMETRY["body_boxes"]) + list(GEOMETRY["closed_lid_vertices"])
        lid = [points(rotate, np.asarray(v) - pivot) + pivot
               for v in GEOMETRY["closed_lid_vertices"].values()]
        self.boxes = np.array([*GEOMETRY["body_boxes"].values(),
                               *[np.stack((v.min(0), v.max(0))) for v in lid]])

    def collisions(self, sponge, grasp, contact_face=None):
        wrist = sponge @ inverse(grasp)
        clouds = [points(sponge, SPONGE), *[points(wrist, shape) for shape in HAND]]
        target = GEOMETRY["faces"][contact_face] if contact_face else None
        intended = f"Chamber001_Collider{target['collider']}" if target else None
        result = []
        for i, cloud in enumerate(clouds):
            margin = .002 if i == 0 else .004
            overlap = ((cloud.max(0) + margin > self.boxes[:,0]) &
                       (cloud.min(0) - margin < self.boxes[:,1])).all(axis=1)
            for index in np.flatnonzero(overlap):
                if i != 0 or self.names[index] != intended:
                    result.append((i, self.names[index]))
        return result

    def clear_segment(self, start, end, grasp, contact_face=None):
        if self.collisions(start, grasp, contact_face) or self.collisions(end, grasp, contact_face):
            return False
        same_rotation = np.allclose(start[:3,:3], end[:3,:3])
        count = max(1, int(np.ceil(np.linalg.norm(start[:3,3]-end[:3,3])/.012)))
        if not same_rotation:
            count = max(count, int(np.ceil(rotation_error(start, end)/.10)))
        for i in range(1, count):
            if same_rotation:
                sample = start.copy()
                sample[:3,3] += (end[:3,3]-start[:3,3])*(i/count)
            else:
                sample = interpolate(start, end, i/count)
            if self.collisions(sample, grasp, contact_face):
                return False
        return True

    def wrist_segment_clear(self, start, end, grasp):
        """Check a Cartesian wrist interpolation with the sponge rotating about the wrist."""
        distance = np.linalg.norm(start[:3,3]-end[:3,3])
        count = max(1, int(np.ceil(distance/.013)), int(np.ceil(rotation_error(start,end)/.09)))
        return all(not self.collisions(interpolate(start,end,i/count) @ grasp, grasp)
                   for i in range(count+1))

    def entry_bridge(self, start, end, grasp):
        if self.wrist_segment_clear(start,end,grasp):
            return [end]
        # Keep the wrist below the large vertical lift required by the fixed
        # sponge-orientation prepose. The carried sponge arcs over the rim.
        for world_height in (1.31, 1.34, 1.37, 1.40, 1.43):
            for dy in (0., -.04, -.08, .04, .08):
                for dx in (0., .04, -.04, .08, -.08):
                    middle = end.copy()
                    middle[:3,3] += [dx,dy,0.]
                    middle[2,3] = world_height-LAYOUT_ORIGIN[2]
                    if (self.wrist_segment_clear(start,middle,grasp)
                            and self.wrist_segment_clear(middle,end,grasp)):
                        return [middle,end]
        return None

    def contact_proxy(self, sponge, face):
        """Observation-based geometry proxy. Official scores also require PhysX contact."""
        spec = GEOMETRY["faces"][face]
        xyz = points(sponge, SPONGE)
        gap = np.min((xyz[:,spec["axis"]] - spec["plane"]) * spec["sign"])
        # Nominal settled old-part reference from the organizer episode.
        x, y, z = sponge[:3,3] - [.00005, .009313, .001074]
        distances = np.array([x+.344, .344-x, y+.347, .347-y, z+.183])
        nearest = ("x_neg", "x_pos", "y_neg", "y_pos", "floor")[distances.argmin()]
        return abs(gap) <= .012 and nearest == face and -.010 <= distances.min() <= .080 and distances[-1] <= .30

    def plan(self, face, grasp):
        spec = GEOMETRY["faces"][face]
        axis, sign = spec["axis"], spec["sign"]
        inward = np.eye(3)[axis] * sign
        ref = REFERENCE["faces"][face]["candidates"]
        if face == "y_neg":
            station = inverse(pose(LAYOUT_ORIGIN, (0, 0, 0, 1))) @ pose(
                [-.30, -.92, .032], [0., 0., np.sin(np.radians(170.) / 2), np.cos(np.radians(170.) / 2)])
        elif face == "x_pos":
            station = inverse(pose(LAYOUT_ORIGIN, (0, 0, 0, 1))) @ pose(
                [-.597, -.890, .032], [0., 0., np.sin(np.radians(100.0) / 2), np.cos(np.radians(100.0) / 2)])
        elif face == "y_pos":
            station = inverse(pose(LAYOUT_ORIGIN, (0, 0, 0, 1))) @ pose(
                [-.650, -.840, .032], [0., 0., np.sin(np.radians(92.0) / 2), np.cos(np.radians(92.0) / 2)])
        else:
            station = unpack(ref[1]["base"])
        tangent = np.eye(3)[1 if axis == 0 or face == "floor" else 0]
        orientations = []
        if face == "y_neg":
            lean_tilts = ((.5, 1.6), (.5, 1.8), (.5, 1.3), (.25, 1.4), (.0, 1.8))
            rolls = (0., np.pi, -np.pi/2, np.pi/2)
        elif face == "x_pos":
            lean_tilts = ((.0, .65), (-.1, .65), (.0, .55), (-.2, .55))
            rolls = (np.pi/2, -np.pi/2, 0., np.pi)
        elif face == "y_pos":
            lean_tilts = ((.0, .65), (.0, .55), (-.2, .65), (.2, .65))
            rolls = (np.pi, -np.pi/2, np.pi/2, 0.)
        elif face == "x_neg":
            lean_tilts = tuple((0., t) for t in (1.2, 1.4, 1.7, 2.0, .70, .35, 0.))
            rolls = (np.pi, -3*np.pi/4, 3*np.pi/4, -np.pi/2, np.pi/2, 0., -np.pi/4, np.pi/4)
        else:
            lean_tilts = tuple((0., t) for t in (0., .35, .70))
            rolls = (-3*np.pi/4, 0., np.pi/2, -np.pi/2, np.pi, 3*np.pi/4, -np.pi/4, np.pi/4)
        for lean, tilt in lean_tilts:
            wrist_x = inward + lean * tangent + (np.array([0., 0., tilt]) if axis != 2 else np.array([tilt, 0., 0.]))
            wrist_x /= np.linalg.norm(wrist_x)
            ref_v = np.cross(inward, wrist_x) if abs(lean) > 1e-6 else tangent
            across = ref_v - wrist_x * (ref_v @ wrist_x)
            if np.linalg.norm(across) < 1e-6:
                across = tangent - wrist_x * (tangent @ wrist_x)
            across /= np.linalg.norm(across)
            third = np.cross(wrist_x, across)
            for roll in rolls:
                wrist = np.eye(4)
                wrist[:3,:3] = np.column_stack((wrist_x, np.cos(roll)*across + np.sin(roll)*third,
                                               -np.sin(roll)*across + np.cos(roll)*third))
                orientations.append(wrist @ grasp)
        for row in (ref[1], ref[0], ref[2]):
            recorded = unpack(row["sponge"])
            wrist_seed = unpack(row["wrist"]) @ grasp
            candidates = (*orientations, recorded, wrist_seed) if face in ("floor", "y_neg", "x_pos") else (recorded, wrist_seed, *orientations)
            if face == "floor":
                shifts, strokes = (-.04, 0., .04, -.08, .08), (-.05, .05, -.08, .08)
            elif face in ("x_neg", "y_neg"):
                shifts, strokes = (-.08, -.04, 0., .04, .08) if face == "y_neg" else (-.04, 0., .04, -.08, .08), (.06, -.06, .08, -.08, .05, -.05)
            elif face == "x_pos":
                shifts, strokes = (0., -.04, .04), (-.06, .06, -.08, .08)
            elif face == "y_pos":
                shifts, strokes = (.0, -.04, .05), (.06, -.06, .08, -.08)
            else:
                shifts, strokes = (0., .04, -.04, .08, -.08), (.08, -.08, .05, -.05)
            for orientation in candidates:
                for shift in shifts:
                    for stroke in strokes:
                        contact = orientation.copy()
                        contact[:3,3] = recorded[:3,3] + tangent*shift
                        if face == "y_pos":
                            contact[2,3] += .13
                        elif face == "x_pos":
                            contact[2,3] += .05
                        rotated = SPONGE @ contact[:3,:3].T
                        support = np.min(rotated[:,axis]*sign)
                        depth = .0055 if face == "y_neg" else (.0030 if face == "y_pos" else (.004 if face in ("x_neg", "x_pos") else .001))
                        contact[axis,3] = spec["plane"] - support*sign - depth*sign
                        end = contact.copy()
                        end[:3,3] += tangent*stroke
                        pre = contact.copy()
                        pre[:3,3] += inward*.060
                        retract = end.copy()
                        retract[:3,3] += inward*.065
                        above = pre.copy()
                        above[2,3] = max(ABOVE_RIM, pre[2,3] + .075)
                        exit_pose = retract.copy()
                        exit_pose[2,3] = max(ABOVE_RIM, retract[2,3] + .075)
                        if face == "x_pos":
                            from scipy.spatial.transform import Rotation
                            from .transit import RIGHT_CARRY

                            r_pre = (pre @ inverse(grasp))[:3,:3]
                            r_carry = (station @ RIGHT_CARRY)[:3,:3]
                            d_rot = Rotation.from_matrix(r_carry @ r_pre.T).as_rotvec()
                            r_abv = Rotation.from_rotvec(d_rot * .45).as_matrix() @ r_pre
                            for high in (above, exit_pose):
                                high[:3,:3] = r_abv @ grasp[:3,:3]
                        if not all(self.contact_proxy(sample, face)
                                   for sample in (contact, interpolate(contact, end, .5), end)):
                            continue
                        segments = ((above, pre, None), (pre, contact, face),
                                    (contact, end, face), (end, retract, face),
                                    (retract, exit_pose, None))
                        if all(self.clear_segment(a, b, grasp, allow) for a,b,allow in segments):
                            return WipePlan(face, station, above, pre, contact, end, retract, exit_pose)
        raise ValueError(f"No checked approach for {face} with this grasp and lid angle")


def tabletop_grasp(center, yaw):
    """Pinch the two long sides, with a downward-tilted wrist approach."""
    x = np.array([np.cos(yaw), np.sin(yaw), 0.])
    y = np.cross([0., 0., 1.], x)
    sponge = np.eye(4)
    sponge[:3,:3] = np.column_stack((x, -y, [0., 0., -1.]))
    sponge[:3,3] = center
    wrist_x = -.94*x + np.array([0., 0., np.sqrt(1-.94**2)])
    wrist = np.eye(4)
    wrist[:3,:3] = np.column_stack((wrist_x, y, np.cross(wrist_x, y)))
    wrist[:3,3] = center + wrist_x*.265
    # At close, the fingertip travels farther along -X than at open.
    # Account for both envelopes at the acquisition pose.
    hand_clouds = [*HAND, *[corners(b) for b in GEOMETRY["open_finger_bounds"]]]
    lowest = min(points(wrist, cloud)[:,2].min() for cloud in hand_clouds)
    nominal_table = center[2] - .015
    wrist[2,3] += max(0., nominal_table+.003-lowest)
    return sponge, wrist
