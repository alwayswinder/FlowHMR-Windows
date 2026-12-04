"""Post-HaMeR keyframe selection + finger temporal stabilization for the Web pipeline."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from flowhmr.core.math.geometry import rot6d_to_rotation_matrix
from flowhmr.utils.runtime_hamer import checked_finger_rot6d
from flowhmr.utils.hand_stabilizer import (
    compute_occlusion_confidence,
    scatter_and_smooth_hamer_pose,
    select_hamer_keyframes,
    smooth_hamer_hand_pose,
    stabilize_hand_bboxes,
)

PRESETS = {
    # off: keep the lam smoothing but do not add occlusion weights / IRLS reweighting.
    "off": dict(use_occlusion=False, irls_iters=0, irls_delta=0.25, w_min=0.06, overlap=0.25),
    "standard": dict(use_occlusion=True, irls_iters=2, irls_delta=0.25, w_min=0.06, overlap=0.25),
    "strong": dict(use_occlusion=True, irls_iters=2, irls_delta=0.15, w_min=0.03, overlap=0.15),
}


def _points(boxes):
    frames = len(boxes)
    points = np.zeros((frames, 4, 3), np.float32)
    x1, y1, x2, y2 = (boxes[:, i] for i in range(4))
    ones = np.ones(frames, np.float32)
    points[:, 0] = np.stack([x1, y1, ones], axis=-1)
    points[:, 1] = np.stack([x2, y1, ones], axis=-1)
    points[:, 2] = np.stack([x2, y2, ones], axis=-1)
    points[:, 3] = np.stack([x1, y2, ones], axis=-1)
    return points


def _joints_from_output(output, smpl_mesh):
    rot6d = output["rot6d"][0]
    frames = rot6d.shape[0]
    shapes = output["shapes"].reshape(1, -1)
    trans = output["trans"][0]
    device = rot6d.device
    model_device = smpl_mesh.J_regressor.device
    if device != model_device:
        rot6d = rot6d.to(model_device)
        shapes = shapes.to(model_device)
        trans = trans.to(model_device)
    regressor = smpl_mesh.J_regressor
    result = []
    with torch.no_grad():
        for start in range(0, frames, 256):
            stop = min(frames, start + 256)
            verts = smpl_mesh({"rot6d": rot6d[start:stop], "shapes": shapes})["vertices"]
            joints = torch.einsum("jv,tvc->tjc", regressor, verts)
            result.append((joints + trans[start:stop, None, :]).float().cpu().numpy())
    return np.concatenate(result)


def _hand_context(output, boxes, smpl_mesh, fps, settings):
    joints = _joints_from_output(output, smpl_mesh)
    width = float(max(1.0, boxes[..., 2].max()))
    height = float(max(1.0, boxes[..., 3].max()))
    hands = []
    for side, wrist in ((0, 20), (1, 21)):
        info = stabilize_hand_bboxes(
            _points(boxes[:, side]), np.eye(3, dtype=np.float32),
            img_wh=(width, height), fps=fps, min_box_size=1.0, det_blend_weight=0.0)
        wrist_positions = joints[:, wrist]
        velocity = (np.gradient(wrist_positions, axis=0) * fps
                    if len(joints) > 1 else np.zeros_like(wrist_positions))
        hands.append(dict(info=info, velocity=velocity, wrist=wrist))
    if settings["use_occlusion"]:
        for side in (0, 1):
            hands[side]["occlusion"] = compute_occlusion_confidence(
                hands[side]["info"]["bboxes_xyxy"], hands[1 - side]["info"]["bboxes_xyxy"],
                hand_depth=hands[side]["info"]["hand_depth"], occluder_joints_3d=None,
                overlap_thresh=settings["overlap"], w_min=settings["w_min"])
    else:
        for hand in hands:
            hand["occlusion"] = None
    return hands


def _load_boxes(hand_boxes_path, frames):
    path = Path(hand_boxes_path)
    if not path.is_file():
        return None
    boxes = np.load(path, allow_pickle=False)
    if boxes.shape != (frames, 2, 4) or not np.isfinite(boxes).all():
        return None
    valid = (boxes[..., 2] > boxes[..., 0]) & (boxes[..., 3] > boxes[..., 1])
    return boxes if valid.any() else None


def select_hamer_mask(output, hand_boxes_path, smpl_mesh, *, fps=30.0, skip_thresh=0.25,
                      max_skip_gap=10, max_occ_skip_gap=30, preset="standard"):
    """Choose frames worth running HaMeR on; returns (T, 2) bool and a small report."""
    frames = output["rot6d"].shape[1]
    boxes = _load_boxes(hand_boxes_path, frames)
    if boxes is None or smpl_mesh is None:
        return np.ones((frames, 2), bool), {"status": "all", "reason": "no hand boxes"}
    settings = PRESETS.get(preset, PRESETS["standard"])
    hands = _hand_context(output, boxes, smpl_mesh, fps, settings)
    masks = []
    for side in (0, 1):
        mask, weights = select_hamer_keyframes(
            hands[side]["velocity"], proj_span=hands[side]["info"]["proj_span"],
            occlusion_weights=hands[side]["occlusion"], skip_thresh=skip_thresh,
            max_skip_gap=max_skip_gap, severe_occ_thresh=0.12, max_occ_skip_gap=max_occ_skip_gap)
        masks.append(mask)
        print(f"  [hand-skip] side {side}: {int(mask.sum())}/{frames} "
              f"({mask.mean() * 100:.1f}%)", flush=True)
    mask = np.stack(masks, axis=1)
    return mask, {"status": "selected", "frames": frames,
                  "selected": [int(m.sum()) for m in masks],
                  "ratio": float(mask.mean())}


def masked_hand_boxes(hand_boxes_path, mask):
    boxes = np.load(hand_boxes_path, allow_pickle=False).astype(np.float32, copy=True)
    boxes[~mask] = np.nan
    return boxes


def stabilize_final_fingers(output, hand_boxes_path, smpl_mesh, *, strength=15.0, preset="standard",
                            fps=30.0, infer_mask=None, sparse=None):
    """Smooth both hands, optionally from a sparse HaMeR result (infer_mask/sparse)."""
    started = time.monotonic()
    strength = float(strength)
    if preset not in PRESETS:
        preset = "standard"
    if strength <= 0:
        return output, {"status": "off", "strength": strength, "preset": preset}
    if smpl_mesh is None:
        return output, {"status": "unavailable", "reason": "no SMPL-H model"}
    frames = output["rot6d"].shape[1]
    if frames < 3:
        return output, {"status": "unavailable", "reason": "too few frames to smooth"}
    boxes = _load_boxes(hand_boxes_path, frames)
    if boxes is None:
        return output, {"status": "unavailable", "reason": "missing/invalid hand boxes"}
    settings = PRESETS[preset]
    hands = _hand_context(output, boxes, smpl_mesh, fps, settings)

    rot6d = output["rot6d"].clone()
    weight_report = []
    sparse_ok = (infer_mask is not None and sparse is not None
                 and sparse.get("rotations") is not None and sparse.get("valid") is not None)
    if sparse_ok:
        infer_mask = np.asarray(infer_mask, bool)
        if infer_mask.shape != (frames, 2):
            raise ValueError("infer_mask shape does not match the motion")
    for side, start in enumerate((22, 37)):
        hand = hands[side]
        kwargs = dict(lam=strength, v_low=0.35, sigma_v=0.85,
                      w_min=settings["w_min"], proj_span=hand["info"]["proj_span"],
                      occlusion_weights=hand["occlusion"], irls_iters=settings["irls_iters"],
                      irls_delta=settings["irls_delta"])
        if sparse_ok:
            used = infer_mask[:, side] & np.asarray(sparse["valid"])[:, side]
            inferred = int(used.sum())
            if inferred < 2:
                # The second-difference fit needs at least two observations.
                # Keep the input pose (including any already merged HaMeR frame).
                weight_report.append(dict(side=side, inferred=inferred, median=0.0))
                continue
            matrices = np.asarray(sparse["rotations"])[used, side]
            subset = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 15, 3)
            smoothed, weights = scatter_and_smooth_hamer_pose(
                subset, used, hand["velocity"], **kwargs)
        else:
            matrices = rot6d_to_rotation_matrix(rot6d[0, :, start:start + 15]).detach().cpu().numpy()
            aa = Rotation.from_matrix(matrices.reshape(-1, 3, 3)).as_rotvec().reshape(frames, 15, 3)
            smoothed, weights = smooth_hamer_hand_pose(aa, hand["velocity"], **kwargs)
            inferred = frames
        matrices = Rotation.from_rotvec(smoothed.reshape(-1, 3)).as_matrix().reshape(frames, 15, 3, 3)
        # The smoother works with concatenated columns internally. The model
        # expects them interleaved, as in the ordinary HaMeR merge path; the
        # shared encoder also round-trips the result to catch a bad layout.
        rot6d[0, :, start:start + 15] = checked_finger_rot6d(torch.from_numpy(matrices), rot6d)
        valid_weights = np.asarray(weights)[weights > 0] if weights is not None else np.array([])
        weight_report.append(dict(side=side, inferred=inferred,
                                  min=float(valid_weights.min()) if valid_weights.size else 0.0,
                                  median=float(np.median(valid_weights)) if valid_weights.size else 0.0,
                                  max=float(valid_weights.max()) if valid_weights.size else 0.0))

    result = dict(output)
    result["rot6d"] = rot6d
    result["body_rot6d"] = rot6d[:, :, 1:]
    result.pop("local_joints_positions", None)
    report = {"status": "applied", "strength": strength, "preset": preset,
              "frames": frames, "sparse": bool(sparse_ok),
              "rotation_writeback_verified": True,
              "weights": weight_report, "seconds": round(time.monotonic() - started, 3)}
    print(f"  [hand-stabilizer] applied strength={strength:g} preset={preset} "
          f"sparse={sparse_ok}", flush=True)
    return result, report
