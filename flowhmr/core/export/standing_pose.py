"""Standing pose correction for baked target FBX transforms."""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from flowhmr.multishot.timeline import validity
from flowhmr.utils.runtime_torso_optimization import _align, _normalize
from .fbx_profiles import _xyz


def _dot(a, b):
    return np.sum(a * b, axis=-1)


def _horizontal(v, up):
    return v - (v @ up)[..., None] * up


def _turn(axis, angle):
    return Rotation.from_rotvec(axis * angle[:, None]).as_matrix()


def _head(world, positions, rest, rest_rotation, head, neck, up, front, valid):
    forward = world[head] @ (rest_rotation[head].T @ front)
    flat = _normalize(_horizontal(forward, up))
    axis = np.cross(flat, up)
    pitch = np.arcsin(np.clip(forward @ up, -1., 1.))
    baseline = np.median(pitch[valid])
    if baseline >= np.deg2rad(-7):
        return {}
    desired = np.deg2rad(-4) + .55 * (pitch - baseline)
    raise_by = np.clip(desired - pitch, 0., np.deg2rad(35))
    raise_by *= np.clip((np.deg2rad(-4) - pitch) / np.deg2rad(8), 0., 1.) * valid
    result = {head: _turn(axis, raise_by) @ world[head]}
    if neck is not None:
        offset = positions[head] - positions[neck]
        rest_offset = rest[head] - rest[neck]
        rest_lean = np.arctan2(rest_offset @ front, rest_offset @ up)
        lean = np.arctan2(_dot(offset, flat), offset @ up)
        extension = np.minimum(.55 * np.maximum(lean - max(rest_lean, np.deg2rad(8)), 0.), .45 * raise_by)
        result[neck] = _turn(axis, extension) @ world[neck]
    return result


def _legs(world, positions, pelvis, spine, legs, up, forward, valid, fps):
    hips, knees, ankles = np.asarray(legs).T
    origin = positions[pelvis]
    hip, knee, ankle = (np.stack([positions[i] for i in indices], axis=1) for indices in (hips, knees, ankles))
    upper, lower = knee - hip, ankle - knee
    a, b = (np.linalg.norm(v, axis=-1) for v in (upper, lower))
    if min(a.min(), b.min()) <= 1e-8:
        raise ValueError("The mapped standing-pose legs contain a zero-length segment")
    leg_length = (a + b).mean(axis=1)
    bend = np.arctan2(np.linalg.norm(np.cross(upper, lower), axis=-1), _dot(upper, lower))
    # Keep intentional crouches and frames with a lifted foot out of the standing adjustment.
    weight = np.clip((bend.min(axis=1) - np.deg2rad(7)) / np.deg2rad(7), 0., 1.)
    weight *= np.clip((((hip - ankle) @ up).min(axis=1) / leg_length - .85) / .08, 0., 1.)
    weight *= np.clip((.13 - np.abs((ankle[:, 0] - ankle[:, 1]) @ up) / leg_length) / .08, 0., 1.)
    weight *= valid
    if not np.any(weight > 1e-6):
        return {}, np.zeros_like(leg_length)

    axis = _normalize(_horizontal(forward, up))
    desired = a*a + b*b + 2*a*b*np.cos(np.deg2rad(5))
    offset = hip - origin[:, None]

    def limits(roll):
        moved = (_turn(axis, roll)[:, None] @ offset[..., None])[..., 0] + origin[:, None] - ankle
        horizontal = _horizontal(moved, up)
        return np.sqrt(np.maximum(desired - _dot(horizontal, horizontal), 0.)) - moved @ up

    # Balance the height available to both legs with a small roll about the pelvis.
    neutral = limits(np.zeros(len(origin)))
    slope = (limits(np.full(len(origin), .01)) - neutral) / .01
    derivative = slope[:, 0] - slope[:, 1]
    roll = np.divide(neutral[:, 1] - neutral[:, 0], derivative, out=np.zeros(len(origin)),
                     where=np.abs(derivative) > 1e-6)
    sigma = max(.5, fps * .1)
    roll = gaussian_filter1d(np.clip(roll, -np.deg2rad(4), np.deg2rad(4)), sigma, mode="nearest") * weight
    roll[limits(roll).min(axis=1) <= 0.] = 0.
    lift = np.clip(limits(roll).min(axis=1) - leg_length * .00065, 0., leg_length * .05) * weight
    lift = np.minimum(lift, gaussian_filter1d(lift, sigma, mode="nearest"))
    turn = _turn(axis, roll)
    new_hip = (turn[:, None] @ offset[..., None])[..., 0] + origin[:, None] + lift[:, None, None] * up
    goal = ankle - new_hip
    distance = np.linalg.norm(goal, axis=-1)
    margin = leg_length[:, None] * 1e-7
    active = (weight > 1e-6) & np.all((distance > np.abs(a-b)+margin) & (distance < a+b-margin), axis=1)
    active &= (lift > 1e-8) | (np.abs(roll) > 1e-8)
    if not active.any():
        return {}, np.zeros_like(leg_length)

    result = {joint: world[joint].copy() for joint in (pelvis, spine, *hips, *knees, *ankles)}
    result[pelvis][active] = turn[active] @ world[pelvis][active]
    for side, (h, k, f) in enumerate(legs):
        line = _normalize(goal[active, side])
        d, l1, l2 = (value[active, side] for value in (distance, a, b))
        along = (l1*l1 - l2*l2 + d*d) / (2*d)
        height = np.sqrt(np.maximum(l1*l1 - along*along, 0.))
        pole = upper[active, side]
        pole -= _dot(pole, line)[:, None] * line
        singular = np.linalg.norm(pole, axis=-1) < 1e-8
        guide = forward[active]
        pole[singular] = (guide - _dot(guide, line)[:, None]*line)[singular]
        target_upper = along[:, None]*line + height[:, None]*_normalize(pole)
        result[h][active] = _align(upper[active, side], target_upper) @ world[h][active]
        result[k][active] = _align(lower[active, side], goal[active, side] - target_upper) @ world[k][active]
    return result, np.where(active, lift, 0.)


def _rest_transform(node):
    matrix = node.EvaluateGlobalTransform()
    q = matrix.GetQ()
    return _xyz(matrix.GetT()), Rotation.from_quat([q[i] for i in range(4)]).as_matrix(), _xyz(matrix.GetS())


def _standing_targets(positions, world, rest, rest_rotation, bones, up, valid, fps):
    pelvis, spine, neck, head, *legs_flat = bones
    legs = (legs_flat[:3], legs_flat[3:])
    front = _normalize(np.cross(rest[legs[0][0]] - rest[legs[1][0]], up))
    if np.linalg.norm(front) < .99 or (rest[head] - rest[pelvis]) @ up <= 0.:
        raise ValueError("Could not determine the target character's standing axes")
    if not valid.any():
        return {}, np.zeros(len(valid))
    forward = world[pelvis] @ (rest_rotation[pelvis].T @ front)
    desired, lift = _legs(world, positions, pelvis, spine, legs, up, forward, valid, fps)
    desired.update(_head(world, positions, rest, rest_rotation, head, neck, up, front, valid))
    return desired, lift


def preview_standing_pose(samples, fps, has_neck, valid_frames):
    """Return actor-space target quaternions and pelvis lift from preview samples."""
    positions = samples[1:, :, :3].transpose(1, 0, 2)
    rotations = Rotation.from_quat(samples[..., 3:].reshape(-1, 4)).as_matrix().reshape(-1, 10, 3, 3)
    world = rotations[1:].transpose(1, 0, 2, 3)
    bones = list(range(10))
    if not has_neck:
        bones[2] = None
    valid = validity(valid_frames, len(samples) - 1)
    desired, lift = _standing_targets(positions, world, samples[0, :, :3], rotations[0],
                                      bones, np.array([0., 1., 0.]), valid, fps)
    tracks = sorted(map(int, desired))
    result = np.empty((len(valid), 1 + 4*len(tracks)), dtype="<f4")
    result[:, 0] = lift
    for i, joint in enumerate(tracks):
        result[:, 1+4*i:5+4*i] = Rotation.from_matrix(desired[joint]).as_quat()
    return tracks, result


def correct_standing_pose(scene, nodes, paths, values, bones, fps, valid_frames):
    """Solve in the character's world space and write back its original local channels."""
    pelvis, spine, neck, head, *legs_flat = bones
    legs = (legs_flat[:3], legs_flat[3:])
    required = (pelvis, spine, head, *legs_flat)
    if any(not isinstance(i, int) or isinstance(i, bool) or not 0 <= i < len(paths) for i in required):
        raise ValueError("Map the pelvis, spine, head and both leg chains before correcting the standing pose")
    if neck is not None and (type(neck) is not int or not 0 <= neck < len(paths)):
        raise ValueError("Invalid mapped neck bone")
    if len(set(bones)) != len(bones):
        raise ValueError("The standing-pose bones must map to distinct target nodes")

    paths = list(map(tuple, paths))
    def descendant(child, parent):
        return len(paths[child]) > len(paths[parent]) and paths[child][:len(paths[parent])] == paths[parent]
    chains = [(pelvis, spine, head) if neck is None else (pelvis, spine, neck, head),
              *((pelvis, *leg) for leg in legs)]
    if any(not descendant(child, parent) for chain in chains for parent, child in zip(chain, chain[1:])):
        raise ValueError("The mapped head and leg bones do not follow the FBX hierarchy")

    frames = values.shape[1]
    valid = validity(valid_frames, frames)
    if not valid.any():
        return values, set()
    relevant = {paths[i][:length] for i in bones if i is not None for length in range(1, len(paths[i])+1)}
    order = sorted((i for i, path in enumerate(paths) if path in relevant), key=lambda i: len(paths[i]))
    lookup = {path: i for i, path in enumerate(paths)}
    parents = {i: lookup.get(paths[i][:-1]) for i in order}
    rest_data = {i: _rest_transform(nodes[paths[i]]) for i in order}
    rest = {i: transform[0] for i, transform in rest_data.items()}
    rest_rotation = {i: transform[1] for i, transform in rest_data.items()}
    basis, sign = scene.GetGlobalSettings().GetAxisSystem().GetUpVector()
    up = np.eye(3)[int(basis.value)-1] * sign

    local = {i: Rotation.from_quat(values[i, :, 3:7]).as_matrix() for i in order}
    exterior = {}
    for i in order:
        if parents[i] is None:
            pos, rotation, scale = _rest_transform(nodes[paths[i]].GetParent())
            exterior[i] = (pos, rotation, rotation * scale)

    def evaluate(data, rotations, desired=None, lift=None):
        positions, world, linear = {}, {}, {}
        for i in order:
            p = parents[i]
            pos, rotation, transform = exterior[i] if p is None else (positions[p], world[p], linear[p])
            if desired is not None:
                if i == pelvis:
                    data[i, :, :3] += np.linalg.solve(np.broadcast_to(transform, (frames, 3, 3)),
                                                     (lift[:, None]*up)[..., None])[..., 0]
                if i in desired:
                    rotations[i] = np.swapaxes(rotation, -1, -2) @ desired[i]
                    data[i, :, 3:7] = Rotation.from_matrix(rotations[i]).as_quat()
            positions[i] = pos + (transform @ data[i, :, :3, None])[..., 0]
            world[i] = rotation @ rotations[i]
            linear[i] = transform @ (rotations[i] * data[i, :, None, 7:10])
        return positions, world

    positions, world = evaluate(values, local)
    desired, lift = _standing_targets(positions, world, rest, rest_rotation, bones, up, valid, fps)
    if not desired:
        return values, set()
    adjusted = values.copy()
    final, _ = evaluate(adjusted, local, desired, lift)
    for h, _, f in legs:
        drift = np.linalg.norm(final[f] - positions[f], axis=-1)
        length = np.linalg.norm(positions[f] - positions[h], axis=-1).mean()
        if drift.max() > .001 * length:
            raise ValueError("The target's bone scaling prevents the standing correction from preserving the feet")
    # Full sampling on the changed paths and their ancestors retains the IK result.
    dense = {lookup[path] for i in desired for length in range(1, len(paths[i])+1)
             if (path := paths[i][:length]) in lookup}
    return adjusted, dense
