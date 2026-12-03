"""Pipeline wrapper around the standalone (per-bone) keyframe reducer.

The core algorithm lives in ``flowhmr/utils/keyframe_reducer.py``
(per-bone PCHIP on S^3). This module only loads the final FlowHMR motion,
assembles optional contact segments/seams, calls ``reduce_keyframes``,
builds a dense reconstruction with ``reconstruct_from_per_bone_keyframes``
(for preview / export verification) and writes the result files.

Output schema (``keyframes.npz``, ``allow_pickle=False`` friendly):
  schema_version        int64 scalar
  bone_keyframe_flat    int64 (sum_of_counts,)
  bone_keyframe_offsets int64 (53,)      -> bone j owns flat[off[j]:off[j+1]]
  bone_keyframe_values  float32 (sum_of_counts, 3)  uninterpolated axis-angle at those frames
  root_keyframes        int64 (K_root,)
  root_keyframe_values  float32 (K_root, 3)          uninterpolated root translation
  all_keyframes         int64 (K_union,) -> union over the 52 bones, reference only
  reconstructed_poses   float32 (T,52,3) local axis-angle reconstruction
  reconstructed_trans   float32 (T,3)
  keyframe_poses        float32 (K_union,52,3) reference samples at union frames
  keyframe_trans        float32 (K_union,3)
  keyframe_foot_contacts float32 (K_union,4) if contacts exist
  fps                   float32 scalar

Compression is reported with the per-bone ratios:
  metrics["body_key_ratio"], ["hand_key_ratio"], ["overall_key_ratio"]
(mean fraction of kept frames per bone; not the union frame count).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from flowhmr.utils.keyframe_reducer import reduce_keyframes, reconstruct_from_per_bone_keyframes

SCHEMA_VERSION = 2


def _contact_ranges(report):
    if not report:
        return None
    segments = report.get("segments")
    if not segments:
        return None
    ranges = []
    for segment in segments:
        try:
            start, end = int(segment["start"]), int(segment["end"]) - 1
        except (KeyError, TypeError, ValueError):
            continue
        if end >= start:
            ranges.append((start, end))
    return ranges or None


def _seam_frames(job):
    stitching = (job or {}).get("fragment_stitching") or {}
    seams = stitching.get("seams") or []
    frames = set()
    for item in seams:
        try:
            a, b = int(item[0]), int(item[1])
        except (TypeError, ValueError, IndexError):
            continue
        frames.add(a)
        frames.add(max(a, b - 1))
    return sorted(frames) or None


def _flatten_per_bone(bone_keyframes):
    counts = np.asarray([len(k) for k in bone_keyframes], dtype=np.int64)
    offsets = np.concatenate([np.zeros(1, np.int64), np.cumsum(counts)]).astype(np.int64)
    flat = np.concatenate([np.asarray(k, np.int64) for k in bone_keyframes]).astype(np.int64)
    return flat, offsets, counts


def compute_and_save_keyframes(motion_path, out_root, *, job=None, correction_report=None,
                               fps=30.0, hand_infer_mask=None, params=None):
    """Run the per-bone reducer on a final motion.npz and save keyframes.npz/json."""
    started = time.monotonic()
    out_root = Path(out_root)
    with np.load(motion_path, allow_pickle=False) as data:
        poses = np.asarray(data["poses"], np.float32).reshape(-1, 52, 3)
        trans = np.asarray(data["trans"], np.float32)
        contacts = np.asarray(data["foot_contacts"], np.float32) if "foot_contacts" in data.files else None
        if "mocap_framerate" in data.files:
            fps = float(np.asarray(data["mocap_framerate"]).item())

    kwargs = dict(
        fps=fps, foot_contacts=contacts,
        contact_segments=_contact_ranges(correction_report),
        seams=_seam_frames(job), hand_infer_mask=hand_infer_mask,
        interpolation="fbx",
    )
    if params:
        kwargs.update(params)
    result = reduce_keyframes(poses, trans, **kwargs)
    interpolation = str(kwargs.get("interpolation", "fbx"))

    bone_keyframes = list(result["bone_keyframes"])
    root_kf = np.asarray(result["root_keyframes"], np.int64)
    all_kf = np.asarray(result["all_keyframes"], np.int64)
    flat, offsets, counts = _flatten_per_bone(bone_keyframes)
    n_frames = int(len(poses))
    bone_kf_values = np.concatenate(
        [np.asarray(poses[kf, j], np.float32) for j, kf in enumerate(bone_keyframes)]
    ).astype(np.float32)
    root_kf_values = np.asarray(trans[root_kf], np.float32)

    t_rec = time.monotonic()
    clamp_indices = np.asarray(result.get("clamp_indices", np.empty(0, np.int64)), np.int64)
    poses_rec, trans_rec = reconstruct_from_per_bone_keyframes(
        n_frames, poses.astype(np.float64), trans.astype(np.float64), bone_keyframes, root_kf,
        clamp_indices=set(int(x) for x in clamp_indices), interpolation=interpolation)
    reconstruct_seconds = round(time.monotonic() - t_rec, 3)

    npz_path = out_root / "keyframes.npz"
    np.savez(
        npz_path,
        schema_version=np.array(SCHEMA_VERSION, np.int64),
        bone_keyframe_flat=flat,
        bone_keyframe_offsets=offsets,
        bone_keyframe_values=bone_kf_values,
        root_keyframes=root_kf,
        root_keyframe_values=root_kf_values,
        clamp_indices=clamp_indices,
        all_keyframes=all_kf,
        reconstructed_poses=poses_rec.astype(np.float32),
        reconstructed_trans=trans_rec.astype(np.float32),
        keyframe_poses=poses[all_kf].astype(np.float32),
        keyframe_trans=trans[all_kf].astype(np.float32),
        keyframe_foot_contacts=(contacts[all_kf].astype(np.float32)
                                if contacts is not None else np.empty((0, 4), np.float32)),
        fps=np.array(fps, np.float32),
    )

    metrics = {key: float(value) for key, value in result["metrics"].items()}
    summary = {
        "schema_version": SCHEMA_VERSION,
        "frames": n_frames,
        "fps": float(fps),
        "counts": {
            "bone_keyframes_per_bone": counts.tolist(),
            "bone_keyframes_min": int(counts.min()) if n_frames else 0,
            "bone_keyframes_median": float(np.median(counts)) if n_frames else 0,
            "bone_keyframes_max": int(counts.max()) if n_frames else 0,
            "bone_keyframes_mean": float(counts.mean()) if n_frames else 0,
            "root_keyframes": int(len(root_kf)),
            "all_keyframes": int(len(all_kf)),
            "all_keyframes_note": "union over the 52 bones; reference only, not the compression ratio",
        },
        "metrics": metrics,
        "compression": {
            "body_key_ratio": metrics.get("body_key_ratio"),
            "hand_key_ratio": metrics.get("hand_key_ratio"),
            "overall_key_ratio": metrics.get("overall_key_ratio"),
            "note": "mean kept-frame fraction per bone; use these instead of all_keyframes/frames",
        },
        "reconstruction": {
            "method": ("reconstruct_from_per_bone_keyframes (FBX-compatible sxyz Euler curves with linear interpolation + linear root)"
                       if interpolation == "fbx" else
                       "reconstruct_from_per_bone_keyframes (non-uniform Bessel/Catmull-Rom Hermite on S^3 + root Hermite, clamp at snap anchors)"),
            "interpolation": interpolation,
            "saved": str(npz_path),
            "seconds": reconstruct_seconds,
        },
        "params": {
            "interpolation": interpolation,
            "lower_body_tol_deg": float(kwargs.get("lower_body_tol_deg", 1.2)),
            "contact_lower_tol_deg": float(kwargs.get("contact_lower_tol_deg", 0.9)),
            "torso_tol_deg": float(kwargs.get("torso_tol_deg", kwargs.get("upper_body_tol_deg", 1.2))),
            "arm_tol_deg": float(kwargs.get("arm_tol_deg", kwargs.get("upper_body_tol_deg", 2.0))),
            "upper_body_tol_deg": float(kwargs.get("upper_body_tol_deg", 1.2)),
            "hand_tol_deg": float(kwargs.get("hand_tol_deg", 4.0)),
            "root_tol_m": float(kwargs.get("root_tol_m", 0.008)),
            "preserve_snap": bool(kwargs.get("preserve_snap", True)),
            "max_iters": int(kwargs.get("max_iters", 64)),
            "clamp_indices": int(len(clamp_indices)),
        },
        "files": {"npz": str(npz_path), "json": str(out_root / "keyframes.json")},
        "seconds": round(time.monotonic() - started, 3),
    }
    (out_root / "keyframes.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  [keyframes] per-bone ratios body {metrics.get('body_key_ratio', 0):.3f} / "
          f"hand {metrics.get('hand_key_ratio', 0):.3f} / overall {metrics.get('overall_key_ratio', 0):.3f} "
          f"(union {len(all_kf)}/{n_frames} frames, reference) · "
          f"body max err {metrics.get('max_body_rot_err_deg', 0):.3f} deg · "
          f"root max err {metrics.get('max_root_err_m', 0) * 1000:.2f} mm · "
          f"{summary['seconds']:.2f}s", flush=True)
    return summary
