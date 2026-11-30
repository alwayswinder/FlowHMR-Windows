"""
FlowHMR-Windows HaMeR 手部精修后处理与裁剪框稳态模块（零新增依赖：仅需 numpy / scipy / torch）

核心功能：
1. 基于 FlowHMR 3D 手部关节投影与零相位滤波（filtfilt）的手部裁剪框（BBox）稳定，无需 SAM 2.1。
2. 推理前关键帧筛选（select_hamer_keyframes）：跳过高速模糊 / 严重遮挡 / 极低清帧，减少 HaMeR 推理量。
3. 四重置信度门控（速度模糊 w_vel × 相对分辨率保护 w_res × 肢体/双手遮挡 w_occ × IRLS 离群抑制）
   驱动的 6D 旋转 Whittaker 时序平滑，对跳过帧（w=0）自动做连续插值补全，
   并通过 Gram-Schmidt 正交化还原为合法 SO(3) 与 axis-angle，直接对接现有 SMPL-H 合并模块。
"""

from __future__ import annotations

from typing import Any, Optional, Tuple, Union

import numpy as np
from scipy import sparse
from scipy.signal import butter, filtfilt
from scipy.sparse.linalg import spsolve

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]

ArrayLike = Union[np.ndarray, Any]


def _to_numpy(x: ArrayLike) -> Tuple[np.ndarray, bool, Any, Any]:
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy().astype(np.float64), True, x.device, x.dtype
    return np.asarray(x, dtype=np.float64), False, None, None


def _from_numpy(arr: np.ndarray, was_tensor: bool, device: Any, dtype: Any) -> ArrayLike:
    if was_tensor and torch is not None:
        return torch.from_numpy(arr).to(device=device, dtype=dtype)
    return arr


# ---------------------------------------------------------------------------
# 1. 旋转表示转换与 Gram-Schmidt 正交化 (NumPy 向量化实现)
# ---------------------------------------------------------------------------

def axis_angle_to_rotmat_np(aa: np.ndarray) -> np.ndarray:
    """将轴角 (..., 3) 转换为旋转矩阵 (..., 3, 3)，数值稳定处理小角度。"""
    orig_shape = aa.shape[:-1]
    aa_flat = aa.reshape(-1, 3).astype(np.float64)
    theta = np.linalg.norm(aa_flat, axis=-1, keepdims=True)

    small = theta[:, 0] < 1e-6
    k1 = np.empty_like(theta[:, 0])
    k2 = np.empty_like(theta[:, 0])

    t_s = theta[small, 0]
    k1[small] = 1.0 - (t_s ** 2) / 6.0
    k2[small] = 0.5 - (t_s ** 2) / 24.0

    t_l = theta[~small, 0]
    k1[~small] = np.sin(t_l) / t_l
    k2[~small] = (1.0 - np.cos(t_l)) / (t_l ** 2)

    kx, ky, kz = aa_flat[:, 0], aa_flat[:, 1], aa_flat[:, 2]
    N = aa_flat.shape[0]
    K = np.zeros((N, 3, 3), dtype=np.float64)
    K[:, 0, 1], K[:, 0, 2] = -kz, ky
    K[:, 1, 0], K[:, 1, 2] = kz, -kx
    K[:, 2, 0], K[:, 2, 1] = -ky, kx

    I = np.broadcast_to(np.eye(3, dtype=np.float64), (N, 3, 3))
    R = I + k1[:, None, None] * K + k2[:, None, None] * (K @ K)
    return R.reshape(*orig_shape, 3, 3)


def rotmat_to_6d_np(R: np.ndarray) -> np.ndarray:
    """提取旋转矩阵 (..., 3, 3) 的前两列作为 6D 连续旋转表示 (..., 6)。"""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rot6d_to_rotmat_np(r6d: np.ndarray) -> np.ndarray:
    """通过 Gram-Schmidt 正交化将 6D 旋转 (..., 6) 还原为合法 SO(3) 矩阵 (..., 3, 3)。"""
    a1 = r6d[..., :3]
    a2 = r6d[..., 3:6]

    norm1 = np.linalg.norm(a1, axis=-1, keepdims=True)
    b1 = np.where(norm1 > 1e-8, a1 / np.maximum(norm1, 1e-8), np.array([1.0, 0.0, 0.0]))

    proj = np.sum(b1 * a2, axis=-1, keepdims=True) * b1
    u2 = a2 - proj
    norm2 = np.linalg.norm(u2, axis=-1, keepdims=True)
    b2 = u2 / np.maximum(norm2, 1e-8)

    degenerate = norm2[..., 0] < 1e-6
    if np.any(degenerate):
        fallback = np.zeros_like(b1)
        use_x = np.abs(b1[..., 0]) < 0.9
        fallback[use_x] = np.array([1.0, 0.0, 0.0])
        fallback[~use_x] = np.array([0.0, 1.0, 0.0])
        u2_fb = fallback - np.sum(b1 * fallback, axis=-1, keepdims=True) * b1
        u2_fb /= np.maximum(np.linalg.norm(u2_fb, axis=-1, keepdims=True), 1e-8)
        b2[degenerate] = u2_fb[degenerate]

    b3 = np.cross(b1, b2)
    return np.stack([b1, b2, b3], axis=-1)


def rotmat_to_axis_angle_np(R: np.ndarray) -> np.ndarray:
    """将合法旋转矩阵 (..., 3, 3) 转换回轴角 (..., 3)，支持 theta -> 0 与 theta -> pi。"""
    orig_shape = R.shape[:-2]
    R_flat = R.reshape(-1, 3, 3).astype(np.float64)
    N = R_flat.shape[0]

    trace = R_flat[:, 0, 0] + R_flat[:, 1, 1] + R_flat[:, 2, 2]
    cos_theta = np.clip((trace - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_theta)

    skew = np.stack(
        [
            R_flat[:, 2, 1] - R_flat[:, 1, 2],
            R_flat[:, 0, 2] - R_flat[:, 2, 0],
            R_flat[:, 1, 0] - R_flat[:, 0, 1],
        ],
        axis=-1,
    )

    aa = np.zeros((N, 3), dtype=np.float64)

    mid = (theta >= 1e-5) & (theta < np.pi - 1e-3)
    if np.any(mid):
        t_m = theta[mid, None]
        aa[mid] = skew[mid] * (t_m / (2.0 * np.sin(t_m)))

    small = theta < 1e-5
    if np.any(small):
        aa[small] = 0.5 * skew[small]

    near_pi = theta >= (np.pi - 1e-3)
    if np.any(near_pi):
        for idx in np.where(near_pi)[0]:
            M = R_flat[idx] + np.eye(3, dtype=np.float64)
            col_norms = np.linalg.norm(M, axis=0)
            axis = M[:, np.argmax(col_norms)]
            axis_norm = np.linalg.norm(axis)
            if axis_norm > 1e-8:
                axis = axis / axis_norm
                if np.dot(axis, skew[idx]) < 0:
                    axis = -axis
                aa[idx] = axis * theta[idx]

    return aa.reshape(*orig_shape, 3)


# ---------------------------------------------------------------------------
# 2. 基于 3D 手部关节投影与零相位滤波的裁剪框稳定
# ---------------------------------------------------------------------------

def _to_camera_space(
    points_3d: ArrayLike,
    R_cam: Optional[ArrayLike] = None,
    t_cam: Optional[ArrayLike] = None,
) -> np.ndarray:
    pts, _, _, _ = _to_numpy(points_3d)
    if pts.ndim == 2:
        pts = pts[None, :, :]
    if R_cam is not None:
        R_np, _, _, _ = _to_numpy(R_cam)
        pts = np.einsum("tij,tmj->tmi", R_np, pts)
    if t_cam is not None:
        t_np, _, _, _ = _to_numpy(t_cam)
        pts = pts + t_np[:, None, :]
    return pts


def project_points_3d_to_2d(
    points_3d: ArrayLike,
    K: ArrayLike,
    R_cam: Optional[ArrayLike] = None,
    t_cam: Optional[ArrayLike] = None,
) -> np.ndarray:
    """将 3D 关键点 (T, M, 3) 投影到 2D 像素坐标系 (T, M, 2)。"""
    pts = _to_camera_space(points_3d, R_cam=R_cam, t_cam=t_cam)
    T = pts.shape[0]

    K_np, _, _, _ = _to_numpy(K)
    if K_np.ndim == 2:
        K_np = np.broadcast_to(K_np[None, :, :], (T, 3, 3))

    z = np.maximum(pts[..., 2:3], 1e-4)
    pts_norm = pts / z
    pts_proj = np.einsum("tij,tmj->tmi", K_np, pts_norm)
    return pts_proj[..., :2]


def zero_phase_lowpass(
    signal: np.ndarray,
    cutoff_hz: float = 4.5,
    fps: float = 30.0,
    order: int = 2,
) -> np.ndarray:
    """对 (T, D) 时序信号做双向零相位低通滤波，短序列自动降级以免报错。"""
    T = signal.shape[0]
    if T <= 3:
        return signal.copy()

    nyq = 0.5 * fps
    wn = np.clip(cutoff_hz / max(nyq, 1e-6), 1e-3, 0.95)
    b, a = butter(order, wn, btype="low", analog=False)
    padlen = 3 * (max(len(a), len(b)) - 1)

    if T <= padlen + 1:
        padded = np.pad(signal, ((1, 1), (0, 0)), mode="edge")
        return 0.25 * padded[:-2] + 0.5 * padded[1:-1] + 0.25 * padded[2:]

    return filtfilt(b, a, signal, axis=0)


def stabilize_hand_bboxes(
    hand_joints_3d: ArrayLike,
    K: ArrayLike,
    R_cam: Optional[ArrayLike] = None,
    t_cam: Optional[ArrayLike] = None,
    det_bboxes_xyxy: Optional[ArrayLike] = None,
    det_conf: Optional[ArrayLike] = None,
    img_wh: Optional[Tuple[int, int]] = None,
    expand_factor: float = 1.75,
    min_box_size: float = 64.0,
    det_blend_weight: float = 0.4,
    max_center_jump_ratio: float = 0.35,
    bbox_cutoff_hz: float = 4.5,
    fps: float = 30.0,
) -> dict:
    """
    基于 FlowHMR 3D 手部关节投影与零相位滤波生成稳定的正方形 HaMeR 裁剪框。

    返回 dict:
        - "bboxes_xyxy": (T, 4) 稳定后的正方形裁剪框 [x1, y1, x2, y2]
        - "bboxes_cxs": (T, 3) 稳定后的 [cx, cy, size]
        - "proj_span": (T,) 手部 2D 投影原始跨度（像素，供相对分辨率保护使用）
        - "pixel_velocity": (T,) 投影手部中心的 2D 像素速度 (px/s)
        - "joints_2d": (T, M, 2) 投影后的 2D 关节坐标
        - "hand_depth": (T,) 手部中心在相机坐标系下的平均深度 Z
    """
    pts_cam = _to_camera_space(hand_joints_3d, R_cam=R_cam, t_cam=t_cam)
    joints_2d = project_points_3d_to_2d(pts_cam, K)
    T = joints_2d.shape[0]
    hand_depth = np.mean(pts_cam[..., 2], axis=1)

    xy_min = np.min(joints_2d, axis=1)
    xy_max = np.max(joints_2d, axis=1)
    proj_cx = 0.5 * (xy_min[:, 0] + xy_max[:, 0])
    proj_cy = 0.5 * (xy_min[:, 1] + xy_max[:, 1])
    proj_span = np.maximum(xy_max[:, 0] - xy_min[:, 0], xy_max[:, 1] - xy_min[:, 1])
    proj_size = np.maximum(proj_span * expand_factor, min_box_size)

    cxs = np.stack([proj_cx, proj_cy, proj_size], axis=-1)

    if det_bboxes_xyxy is not None and det_blend_weight > 0.0:
        det_np, _, _, _ = _to_numpy(det_bboxes_xyxy)
        det_w = det_np[:, 2] - det_np[:, 0]
        det_h = det_np[:, 3] - det_np[:, 1]
        det_cx = 0.5 * (det_np[:, 0] + det_np[:, 2])
        det_cy = 0.5 * (det_np[:, 1] + det_np[:, 3])
        det_size = np.maximum(np.maximum(det_w, det_h) * 1.15, min_box_size)

        valid = np.isfinite(det_np).all(axis=-1) & (det_w > 4.0) & (det_h > 4.0)
        if det_conf is not None:
            conf_np, _, _, _ = _to_numpy(det_conf)
            valid = valid & np.isfinite(conf_np) & (conf_np > 0.25)
        else:
            conf_np = np.ones(T, dtype=np.float64)

        dist = np.hypot(det_cx - proj_cx, det_cy - proj_cy)
        consistent = valid & (dist <= max_center_jump_ratio * proj_size)

        if np.any(consistent):
            alpha = det_blend_weight * np.clip(conf_np[consistent], 0.0, 1.0)
            det_cxs = np.stack(
                [det_cx[consistent], det_cy[consistent], det_size[consistent]],
                axis=-1,
            )
            cxs[consistent] = (1.0 - alpha[:, None]) * cxs[consistent] + alpha[:, None] * det_cxs

    cxs_smooth = zero_phase_lowpass(cxs, cutoff_hz=bbox_cutoff_hz, fps=fps, order=2)
    cxs_smooth[:, 2] = np.maximum(cxs_smooth[:, 2], min_box_size)

    if img_wh is not None:
        W_img, H_img = float(img_wh[0]), float(img_wh[1])
        cxs_smooth[:, 0] = np.clip(cxs_smooth[:, 0], 0.0, W_img)
        cxs_smooth[:, 1] = np.clip(cxs_smooth[:, 1], 0.0, H_img)

    half = 0.5 * cxs_smooth[:, 2]
    bboxes_xyxy = np.stack(
        [
            cxs_smooth[:, 0] - half,
            cxs_smooth[:, 1] - half,
            cxs_smooth[:, 0] + half,
            cxs_smooth[:, 1] + half,
        ],
        axis=-1,
    )

    if T >= 2:
        disp = np.linalg.norm(np.gradient(cxs_smooth[:, :2], axis=0), axis=-1)
        pixel_velocity = disp * fps
    else:
        pixel_velocity = np.zeros(T, dtype=np.float64)

    return {
        "bboxes_xyxy": bboxes_xyxy,
        "bboxes_cxs": cxs_smooth,
        "proj_span": proj_span,
        "pixel_velocity": pixel_velocity,
        "joints_2d": joints_2d,
        "hand_depth": hand_depth,
    }


# ---------------------------------------------------------------------------
# 3. 多重置信度门控与推理前关键帧筛选（减少 HaMeR 推理帧数）
# ---------------------------------------------------------------------------

def compute_blur_confidence(
    hand_velocity: ArrayLike,
    v_low: float = 0.35,
    sigma_v: float = 0.85,
    w_min: float = 0.08,
    sharpness_scores: Optional[ArrayLike] = None,
) -> np.ndarray:
    """基于手部速度计算动态模糊置信度 w_vel in [w_min, 1.0]。"""
    vel_np, _, _, _ = _to_numpy(hand_velocity)
    speed = np.linalg.norm(vel_np, axis=-1) if vel_np.ndim > 1 else np.abs(vel_np)

    excess = np.maximum(0.0, speed - v_low)
    weights = np.exp(-(excess ** 2) / (2.0 * max(sigma_v, 1e-6) ** 2))

    if sharpness_scores is not None:
        sharp_np, _, _, _ = _to_numpy(sharpness_scores)
        weights = weights * np.clip(sharp_np, 0.1, 1.0)

    return np.clip(weights, w_min, 1.0)


def compute_relative_resolution_weights(
    proj_span: ArrayLike,
    rel_ratio: float = 0.65,
    abs_min_span: float = 16.0,
    w_min: float = 0.15,
) -> np.ndarray:
    """
    相对分辨率保护 w_res：
    以整段视频手部跨度中位数 S_med 为基准，正常远景（如 1080p 全身舞始终 35~45px）保持 w_res = 1.0，
    仅当人物突然走极远（< rel_ratio * S_med）或手部极端过小（< abs_min_span）时才温和降权。
    """
    span_np, _, _, _ = _to_numpy(proj_span)
    valid_spans = span_np[np.isfinite(span_np) & (span_np > 0)]
    if valid_spans.size == 0:
        return np.ones_like(span_np, dtype=np.float64)

    s_med = float(np.median(valid_spans))
    thresh = max(abs_min_span, rel_ratio * s_med)
    ratio = np.clip(span_np / max(thresh, 1e-6), 0.0, 1.0)
    return np.clip(ratio ** 2, w_min, 1.0)


def compute_occlusion_confidence(
    self_bboxes_xyxy: ArrayLike,
    other_hand_bboxes_xyxy: Optional[ArrayLike] = None,
    hand_depth: Optional[ArrayLike] = None,
    occluder_joints_3d: Optional[ArrayLike] = None,
    K: Optional[ArrayLike] = None,
    R_cam: Optional[ArrayLike] = None,
    t_cam: Optional[ArrayLike] = None,
    overlap_thresh: float = 0.25,
    depth_margin: float = 0.05,
    w_min: float = 0.05,
) -> np.ndarray:
    """
    计算手部遮挡置信度 w_occ in [w_min, 1.0]：
    1) 双手互遮（如胸前交叠）：检测左右手 2D 框交集占自身面积比例；
    2) 肢体/躯干遮挡（如侧身抱臂）：检查 FlowHMR 前方身体关节是否落在手部框内。
    """
    box_np, _, _, _ = _to_numpy(self_bboxes_xyxy)
    T = box_np.shape[0]
    w_occ = np.ones(T, dtype=np.float64)

    self_area = np.maximum((box_np[:, 2] - box_np[:, 0]) * (box_np[:, 3] - box_np[:, 1]), 1.0)

    if other_hand_bboxes_xyxy is not None:
        oth_np, _, _, _ = _to_numpy(other_hand_bboxes_xyxy)
        ix1 = np.maximum(box_np[:, 0], oth_np[:, 0])
        iy1 = np.maximum(box_np[:, 1], oth_np[:, 1])
        ix2 = np.minimum(box_np[:, 2], oth_np[:, 2])
        iy2 = np.minimum(box_np[:, 3], oth_np[:, 3])
        inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
        overlap_ratio = inter / self_area

        excess = np.maximum(0.0, overlap_ratio - overlap_thresh) / max(1.0 - overlap_thresh, 1e-6)
        w_lr = np.exp(-3.5 * excess)
        w_occ *= np.clip(w_lr, w_min, 1.0)

    if occluder_joints_3d is not None and hand_depth is not None and K is not None:
        occ_cam = _to_camera_space(occluder_joints_3d, R_cam=R_cam, t_cam=t_cam)
        occ_2d = project_points_3d_to_2d(occ_cam, K)
        h_z, _, _, _ = _to_numpy(hand_depth)

        in_x = (occ_2d[..., 0] >= box_np[:, 0:1]) & (occ_2d[..., 0] <= box_np[:, 2:3])
        in_y = (occ_2d[..., 1] >= box_np[:, 1:2]) & (occ_2d[..., 1] <= box_np[:, 3:4])
        in_front = occ_cam[..., 2] < (h_z[:, None] - depth_margin)

        occ_hits = np.sum(in_x & in_y & in_front, axis=1)
        w_body = np.where(occ_hits == 0, 1.0, np.exp(-1.5 * occ_hits))
        w_occ *= np.clip(w_body, w_min, 1.0)

    return np.clip(w_occ, w_min, 1.0)


def select_hamer_keyframes(
    hand_velocity: ArrayLike,
    proj_span: Optional[ArrayLike] = None,
    occlusion_weights: Optional[ArrayLike] = None,
    sharpness_scores: Optional[ArrayLike] = None,
    v_low: float = 0.35,
    sigma_v: float = 0.85,
    w_min: float = 0.06,
    skip_thresh: float = 0.25,
    max_skip_gap: int = 10,
    severe_occ_thresh: float = 0.12,
    max_occ_skip_gap: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    在调用 HaMeR 之前，基于前置信号筛选需要实际推理的关键帧，跳过低价值不可靠帧。

    说明:
        - 综合前置置信度 w_pre < skip_thresh 的帧默认跳过 HaMeR 推理；
        - 为防止长段连续跳过导致手势演变丢失，常规不可靠段每隔 max_skip_gap 帧
          强制保留 1 帧作为过渡锚点（严重遮挡 w_occ <= severe_occ_thresh 可放宽至 max_occ_skip_gap）；
        - 始终保留首帧与末帧中最接近可靠状态的边界锚点。

    返回:
        infer_mask: (T,) bool 数组，True 表示需要运行 HaMeR，False 表示可直接跳过。
        w_pre: (T,) 综合前置置信度分数。
    """
    w_pre = compute_blur_confidence(
        hand_velocity,
        v_low=v_low,
        sigma_v=sigma_v,
        w_min=w_min,
        sharpness_scores=sharpness_scores,
    )
    T = w_pre.shape[0]

    if proj_span is not None:
        w_pre *= compute_relative_resolution_weights(proj_span, w_min=w_min)

    w_occ = np.ones(T, dtype=np.float64)
    if occlusion_weights is not None:
        w_occ, _, _, _ = _to_numpy(occlusion_weights)
        w_occ = np.clip(w_occ, w_min, 1.0)
        w_pre *= w_occ

    w_pre = np.clip(w_pre, w_min, 1.0)
    infer_mask = w_pre >= skip_thresh

    if T == 0:
        return infer_mask, w_pre

    # 若整段全部低于阈值，至少按 max_skip_gap 均匀抽帧兜底
    if not np.any(infer_mask):
        infer_mask[:: max(1, max_skip_gap)] = True
        infer_mask[-1] = True
        return infer_mask, w_pre

    # 始终保留首帧、末帧作为边界锚点。
    infer_mask[0] = True
    infer_mask[-1] = True

    def run_gap_limit(start, end):
        is_severe_occ = np.median(w_occ[start:end]) <= severe_occ_thresh
        return max(1, max_occ_skip_gap if is_severe_occ else max_skip_gap)

    # 大段连续跳过：两端各强制保留一帧锚点，避免开头/段首完全依赖远处插值。
    for start, end in np.flatnonzero(np.diff(np.r_[False, ~infer_mask, False])).reshape(-1, 2):
        if end - start > run_gap_limit(start, end):
            infer_mask[start] = True
            infer_mask[end - 1] = True

    # 控制最大连续跳过间隔：在不可靠区间内挑局部 w_pre 最高的帧作为兜底锚点
    t = 0
    while t < T:
        if infer_mask[t]:
            t += 1
            continue
        start = t
        while t < T and not infer_mask[t]:
            t += 1
        end = t  # [start, end) 为连续跳过区间

        # 根据该段遮挡严重程度决定允许的最大连续跳过长度
        gap_limit = run_gap_limit(start, end)

        if end - start > gap_limit:
            pos = start + gap_limit // 2
            while pos < end:
                win_l = max(start, pos - 1)
                win_r = min(end, pos + 2)
                best_local = win_l + int(np.argmax(w_pre[win_l:win_r]))
                infer_mask[best_local] = True
                pos = best_local + gap_limit

    return infer_mask, w_pre


# ---------------------------------------------------------------------------
# 4. 6D 旋转 Whittaker 平滑 + IRLS 离群抑制（支持跳过帧 w=0 自动插值）
# ---------------------------------------------------------------------------

def whittaker_smooth_weighted(
    y: np.ndarray,
    weights: np.ndarray,
    lam: float = 15.0,
) -> np.ndarray:
    """求解带置信度权重的二阶差分 Whittaker 平滑。"""
    T = y.shape[0]
    if T < 3 or lam <= 0.0:
        return y.copy()

    w = np.asarray(weights, dtype=np.float64)
    # 防止极端情况所有权重都为 0 导致矩阵奇异
    if np.all(w <= 1e-12):
        return y.copy()

    W = sparse.diags(w, offsets=0, shape=(T, T), format="csc")

    diags = np.vstack([np.ones(T), -2.0 * np.ones(T), np.ones(T)])
    D2 = sparse.spdiags(diags, [0, 1, 2], T - 2, T, format="csc")

    A = W + lam * (D2.T @ D2)
    rhs = w[:, None] * y
    return spsolve(A, rhs)


def whittaker_smooth_irls(
    y: np.ndarray,
    base_weights: np.ndarray,
    infer_mask: Optional[np.ndarray] = None,
    lam: float = 15.0,
    irls_iters: int = 2,
    irls_delta: float = 0.25,
    w_min: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    迭代重加权最小二乘（IRLS）Whittaker 平滑：
    - infer_mask 为 False 的跳过帧权重严格锁定为 0.0，由前后可靠帧平滑插值补全；
    - 推理帧中“静止却突然抽搐”的单帧跳变会被 Huber 权重自动降权。
    """
    base_w = np.asarray(base_weights, dtype=np.float64).copy()
    if infer_mask is not None:
        base_w = np.where(infer_mask, base_w, 0.0)

    w_eff = base_w.copy()
    x = whittaker_smooth_weighted(y, w_eff, lam=lam)

    if y.shape[0] < 3 or lam <= 0.0 or irls_iters <= 0:
        return x, w_eff

    for _ in range(irls_iters):
        res = np.sqrt(np.mean((y - x) ** 2, axis=1))
        huber = np.where(res <= irls_delta, 1.0, irls_delta / np.maximum(res, 1e-8))
        w_eff = np.clip(base_w * huber, w_min, 1.0)
        if infer_mask is not None:
            w_eff = np.where(infer_mask, w_eff, 0.0)
        x = whittaker_smooth_weighted(y, w_eff, lam=lam)

    return x, w_eff


def smooth_hamer_hand_pose(
    hand_pose_aa: ArrayLike,
    hand_velocity: ArrayLike,
    lam: float = 15.0,
    v_low: float = 0.35,
    sigma_v: float = 0.85,
    w_min: float = 0.06,
    proj_span: Optional[ArrayLike] = None,
    occlusion_weights: Optional[ArrayLike] = None,
    sharpness_scores: Optional[ArrayLike] = None,
    infer_mask: Optional[ArrayLike] = None,
    irls_iters: int = 2,
    irls_delta: float = 0.25,
) -> Tuple[ArrayLike, np.ndarray]:
    """
    在 6D 连续旋转空间对 HaMeR 输出的局部手部姿态做多重门控 + IRLS Whittaker 平滑，
    若传入 infer_mask（部分帧跳过未推理），被跳过帧会自动完成三次样条级插值补全。
    """
    aa_np, was_tensor, device, dtype = _to_numpy(hand_pose_aa)
    is_flat_45 = aa_np.ndim == 2 and aa_np.shape[1] == 45
    if is_flat_45:
        aa_j = aa_np.reshape(aa_np.shape[0], 15, 3)
    elif aa_np.ndim == 3 and aa_np.shape[2] == 3:
        aa_j = aa_np
    else:
        raise ValueError(f"Unsupported hand_pose_aa shape: {aa_np.shape}, expected (T, 45) or (T, J, 3)")

    T, J, _ = aa_j.shape

    w_base = compute_blur_confidence(
        hand_velocity,
        v_low=v_low,
        sigma_v=sigma_v,
        w_min=w_min,
        sharpness_scores=sharpness_scores,
    )
    if proj_span is not None:
        w_base *= compute_relative_resolution_weights(proj_span, w_min=w_min)
    if occlusion_weights is not None:
        w_occ, _, _, _ = _to_numpy(occlusion_weights)
        w_base *= np.clip(w_occ, w_min, 1.0)

    w_base = np.clip(w_base, w_min, 1.0)

    mask_np: Optional[np.ndarray] = None
    if infer_mask is not None:
        m_arr, _, _, _ = _to_numpy(infer_mask)
        mask_np = m_arr.astype(bool)

    R = axis_angle_to_rotmat_np(aa_j)
    r6d = rotmat_to_6d_np(R).reshape(T, J * 6)

    r6d_smooth, eff_weights = whittaker_smooth_irls(
        r6d,
        w_base,
        infer_mask=mask_np,
        lam=lam,
        irls_iters=irls_iters,
        irls_delta=irls_delta,
        w_min=w_min,
    )
    R_smooth = rot6d_to_rotmat_np(r6d_smooth.reshape(T, J, 6))
    aa_smooth = rotmat_to_axis_angle_np(R_smooth)

    if is_flat_45:
        aa_smooth = aa_smooth.reshape(T, 45)

    return _from_numpy(aa_smooth, was_tensor, device, dtype), eff_weights


def scatter_and_smooth_hamer_pose(
    hamer_pose_subset: ArrayLike,
    infer_mask: ArrayLike,
    hand_velocity: ArrayLike,
    **smooth_kwargs: Any,
) -> Tuple[ArrayLike, np.ndarray]:
    """
    便捷接口：直接接收稀疏推理结果 hamer_pose_subset (K, 45)/(K, 15, 3) 与 infer_mask (T,)，
    自动填回 (T, ...) 序列并平滑插值补全未推理帧。
    """
    sub_np, was_tensor, device, dtype = _to_numpy(hamer_pose_subset)
    mask_raw, _, _, _ = _to_numpy(infer_mask)
    mask_bool = mask_raw.astype(bool)

    T = mask_bool.shape[0]
    expected_k = int(np.sum(mask_bool))
    if sub_np.shape[0] != expected_k:
        raise ValueError(
            f"hamer_pose_subset length ({sub_np.shape[0]}) != infer_mask True count ({expected_k})"
        )

    full_np = np.zeros((T, *sub_np.shape[1:]), dtype=np.float64)
    full_np[mask_bool] = sub_np
    full_in = _from_numpy(full_np, was_tensor, device, dtype)

    return smooth_hamer_hand_pose(
        full_in,
        hand_velocity=hand_velocity,
        infer_mask=mask_bool,
        **smooth_kwargs,
    )