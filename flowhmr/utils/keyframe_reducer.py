"""
FlowHMR-Windows 核心减帧模块（仅依赖 numpy / scipy）

v2.1 核心改进（针对脚部微微颤动诊断）：
1. 上肢（3, 6, 9, 12..21）与左右手（22..51）维持逐骨骼独立减帧（Per-Bone），保持高压缩率。
2. 下肢运动链 + 根平移（[0, 1, 2, 4, 5, 7, 8] + root）改为同链同步减帧，彻底消除骨盆/髋/膝/踝
   节点错拍导致的 Kimodo IK 反向抵消失效与末端脚部放大抖动。
3. 使用非均匀 Bessel/Catmull-Rom 切线（仅在急停卡点/接触跳变锚点处钳位切线），
   既消除 PCHIP 在密集节点处强行归零斜率导致的 $C^1$ 加速度尖峰，又避免全局样条过冲，保住动作“寸劲”。
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

# SMPL-H 52 关节分区索引
LEG_SYNC_INDICES = np.array([0, 1, 2, 4, 5, 7, 8], dtype=np.int64)
TOE_INDICES = np.array([10, 11], dtype=np.int64)
LOWER_BODY_INDICES = np.array([0, 1, 2, 4, 5, 7, 8, 10, 11], dtype=np.int64)
UPPER_BODY_INDICES = np.array([3, 6, 9, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], dtype=np.int64)
TORSO_INDICES = (3, 6, 9, 12, 15)
ARM_INDICES = (13, 14, 16, 17, 18, 19)
WRIST_INDICES = (20, 21)
BODY_INDICES = np.arange(0, 22, dtype=np.int64)
LEFT_HAND_INDICES = np.arange(22, 37, dtype=np.int64)
RIGHT_HAND_INDICES = np.arange(37, 52, dtype=np.int64)


# ---------------------------------------------------------------------------
# 1. 四元数基础运算与抗尖峰 Hermite/Bessel 曲线插值（w, x, y, z 约定）
# ---------------------------------------------------------------------------

def axis_angle_to_quat(aa: np.ndarray) -> np.ndarray:
    """将轴角 (..., 3) 转换为单位四元数 (..., 4) [w, x, y, z]。"""
    aa_f = np.asarray(aa, dtype=np.float64)
    theta = np.linalg.norm(aa_f, axis=-1, keepdims=True)
    half = 0.5 * theta

    small = theta[..., 0] < 1e-6
    scale = np.empty_like(theta[..., 0])
    t_s = theta[small, 0]
    scale[small] = 0.5 - (t_s ** 2) / 48.0
    t_l = theta[~small, 0]
    scale[~small] = np.sin(0.5 * t_l) / t_l

    w = np.cos(half[..., 0])
    xyz = aa_f * scale[..., None]
    q = np.concatenate([w[..., None], xyz], axis=-1)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.maximum(norm, 1e-12)


def quat_to_axis_angle(q: np.ndarray) -> np.ndarray:
    """将单位四元数 (..., 4) [w, x, y, z] 转换回轴角 (..., 3)。"""
    q_f = np.asarray(q, dtype=np.float64)
    q_f = q_f / np.maximum(np.linalg.norm(q_f, axis=-1, keepdims=True), 1e-12)
    sign = np.where(q_f[..., :1] < 0.0, -1.0, 1.0)
    q_f = q_f * sign

    sin_half = np.linalg.norm(q_f[..., 1:], axis=-1)
    cos_half = np.clip(q_f[..., 0], -1.0, 1.0)
    half_angle = np.arctan2(sin_half, cos_half)

    small = sin_half < 1e-6
    scale = np.empty_like(sin_half)
    scale[small] = 2.0
    scale[~small] = (2.0 * half_angle[~small]) / sin_half[~small]
    return q_f[..., 1:] * scale[..., None]


def enforce_quat_continuity(quats: np.ndarray) -> np.ndarray:
    """沿时间轴 T (T, ..., 4) 统一半球符号，保证相邻帧 dot(q[t-1], q[t]) >= 0。"""
    out = quats.copy()
    T = out.shape[0]
    for t in range(1, T):
        dots = np.sum(out[t - 1] * out[t], axis=-1, keepdims=True)
        out[t] = np.where(dots < 0.0, -out[t], out[t])
    return out


def quat_geodesic_angle_deg(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """计算四元数之间的测地线旋转角误差（度），范围 [0, 180]。"""
    dots = np.abs(np.sum(q1 * q2, axis=-1))
    dots = np.clip(dots, 0.0, 1.0)
    return 2.0 * np.arccos(dots) * (180.0 / np.pi)


def hermite_bessel_interp(
    kf: np.ndarray,
    y_kf: np.ndarray,
    T: int,
    clamp_indices: Optional[Set[int]] = None,
) -> np.ndarray:
    """
    非均匀 Bessel / Catmull-Rom 三次 Hermite 插值（无 Runge 过冲，且不强行在微抖节点将斜率归零）：
    - 普通关键帧：用相邻区间长度加权调和切线（消除 PCHIP 在 2 帧节点上的加速度尖峰）。
    - clamp_indices（急停卡点/接触跳变锚点）：单调反号处切线归零钳位，锁住爆发定格“寸劲”。
    """
    K = len(kf)
    if K <= 1:
        return np.repeat(y_kf[:1], T, axis=0)

    k_f = kf.astype(np.float64)
    dydx = np.zeros_like(y_kf, dtype=np.float64)

    if K >= 3:
        dt_l = (k_f[1:-1] - k_f[:-2])[:, None]
        dt_r = (k_f[2:] - k_f[1:-1])[:, None]
        s_l = (y_kf[1:-1] - y_kf[:-2]) / np.maximum(dt_l, 1e-6)
        s_r = (y_kf[2:] - y_kf[1:-1]) / np.maximum(dt_r, 1e-6)
        dydx[1:-1] = (dt_r * s_l + dt_l * s_r) / np.maximum(dt_l + dt_r, 1e-6)

        if clamp_indices:
            for i in range(1, K - 1):
                if int(kf[i]) in clamp_indices:
                    # 急停/跳变锚点处若斜率变号或急降，钳位防过冲
                    opp = (s_l[i - 1] * s_r[i - 1]) <= 0.0
                    dydx[i] = np.where(opp, 0.0, dydx[i] * 0.5)

    dydx[0] = (y_kf[1] - y_kf[0]) / max(k_f[1] - k_f[0], 1e-6)
    dydx[-1] = (y_kf[-1] - y_kf[-2]) / max(k_f[-1] - k_f[-2], 1e-6)

    t_all = np.arange(T, dtype=np.float64)
    return CubicHermiteSpline(k_f, y_kf, dydx, axis=0)(t_all)


def hermite_interp_quat(
    kf: np.ndarray,
    q_kf: np.ndarray,
    T: int,
    clamp_indices: Optional[Set[int]] = None,
) -> np.ndarray:
    """在 S^3 上做非均匀 Bessel/Catmull-Rom 三次插值并重投影到单位球面。"""
    q_hat = hermite_bessel_interp(kf, q_kf, T, clamp_indices=clamp_indices)
    norm = np.linalg.norm(q_hat, axis=-1, keepdims=True)
    return q_hat / np.maximum(norm, 1e-12)


def _nearest_euler(euler: np.ndarray, previous: np.ndarray) -> np.ndarray:
    """Match the FBX exporter's equivalent-XYZ branch choice."""
    x, y, z = euler
    choices = np.array([(x, y, z), (x + 180.0, 180.0 - y, z + 180.0)])
    delta = (choices - previous + 180.0) % 360.0 - 180.0
    return previous + delta[np.argmin((delta * delta).sum(axis=1))]


def euler_linear_interp_quat(quats_dense: np.ndarray, kf: np.ndarray, T: int, eulers: Optional[np.ndarray] = None) -> np.ndarray:
    """Reconstruct the FBX preview: XYZ Euler curves with linear interpolation.

    The exporter converts local rotations to the same ``sxyz`` Euler convention
    and lets FBX/Blender interpolate each channel linearly.  This is deliberately
    not the S^3 Hermite curve used by the default reducer preview.
    """
    if eulers is None:
        eulers = euler_sequence(quats_dense)
    kf = np.unique(np.asarray(kf, np.int64))
    t_all = np.arange(T, dtype=np.float64)
    interpolation = np.column_stack([
        np.interp(t_all, kf.astype(np.float64), eulers[kf, component])
        for component in range(3)
    ])
    return Rotation.from_euler("xyz", interpolation, degrees=True).as_quat()[:, [3, 0, 1, 2]]


def euler_sequence(quats_dense: np.ndarray) -> np.ndarray:
    """FBX-compatible XYZ Euler sequence with equivalent-branch continuity."""
    # transforms3d's static sxyz convention equals scipy's lowercase xyz.
    eulers = Rotation.from_quat(np.asarray(quats_dense)[:, [1, 2, 3, 0]]).as_euler(
        "xyz", degrees=True)
    for t in range(1, len(eulers)):
        eulers[t] = _nearest_euler(eulers[t], eulers[t - 1])
    return eulers


def euler_linear_interp_root(kf: np.ndarray, values: np.ndarray, T: int) -> np.ndarray:
    """Linear root-translation interpolation matching a sparse FBX export."""
    kf = np.unique(np.asarray(kf, np.int64))
    if len(kf) <= 1:
        return np.repeat(np.asarray(values, dtype=np.float64)[:1], T, axis=0)
    t_all = np.arange(T, dtype=np.float64)
    return np.column_stack([
        np.interp(t_all, kf.astype(np.float64), np.asarray(values, dtype=np.float64)[kf, component])
        for component in range(3)
    ])


# ---------------------------------------------------------------------------
# 2. 分侧接触提取与急停硬锚点
# ---------------------------------------------------------------------------

def _hysteresis_binary(prob: np.ndarray, low: float = 0.35, high: float = 0.65, min_len: int = 3) -> np.ndarray:
    """对接触概率做迟滞二值化并过滤短毛刺。"""
    T = prob.shape[0]
    state = np.zeros(T, dtype=bool)
    curr = bool(prob[0] >= high) if T > 0 else False
    for t in range(T):
        if curr:
            if prob[t] < low:
                curr = False
        else:
            if prob[t] >= high:
                curr = True
        state[t] = curr

    if min_len > 1 and T > min_len:
        t = 0
        while t < T:
            val = state[t]
            s = t
            while t < T and state[t] == val:
                t += 1
            if t - s < min_len:
                state[s:t] = not val
    return state


def extract_sided_contacts(
    T: int,
    foot_contacts: Optional[np.ndarray] = None,
    contact_segments: Optional[Sequence[Tuple[int, int]]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[int], List[int]]:
    """提取左/右脚接触掩码与接触起止跳变锚点。"""
    left_active = np.zeros(T, dtype=bool)
    right_active = np.zeros(T, dtype=bool)
    left_anchors: List[int] = []
    right_anchors: List[int] = []

    if contact_segments:
        for s, e in contact_segments:
            s_c = max(0, min(T - 1, int(s)))
            e_c = max(0, min(T - 1, int(e)))
            if e_c >= s_c:
                left_active[s_c : e_c + 1] = True
                right_active[s_c : e_c + 1] = True
                left_anchors.extend([s_c, e_c])
                right_anchors.extend([s_c, e_c])
        return left_active, right_active, left_anchors, right_anchors

    if foot_contacts is not None and T > 0:
        fc = np.asarray(foot_contacts, dtype=np.float64)
        if fc.shape[1] >= 1:
            left_active = _hysteresis_binary(fc[:, 0], low=0.35, high=0.65, min_len=3)
            for idx in np.where(left_active[1:] != left_active[:-1])[0]:
                left_anchors.extend([int(idx), int(idx + 1)])
        if fc.shape[1] >= 3:
            right_active = _hysteresis_binary(fc[:, 2], low=0.35, high=0.65, min_len=3)
            for idx in np.where(right_active[1:] != right_active[:-1])[0]:
                right_anchors.extend([int(idx), int(idx + 1)])

    return left_active, right_active, left_anchors, right_anchors


def detect_bone_snap_anchors(
    q_bone: np.ndarray,
    fps: float = 30.0,
    snap_hi_deg_s: float = 180.0,
    snap_lo_deg_s: float = 45.0,
) -> List[int]:
    """检测单根骨骼的高速甩动后骤停卡点（双帧钳位 [t, t+1]）。"""
    T = q_bone.shape[0]
    if T < 4:
        return []
    omega = quat_geodesic_angle_deg(q_bone[:-1], q_bone[1:]) * fps
    anchors: List[int] = []
    for t in range(1, T - 1):
        if omega[t - 1] >= snap_hi_deg_s and omega[t] <= snap_lo_deg_s:
            anchors.append(t)
            anchors.append(t + 1)
    return anchors


def detect_root_hard_anchors(
    trans: np.ndarray,
    fps: float = 30.0,
    contact_anchors: Iterable[int] = (),
    seams: Optional[Iterable[int]] = None,
    preserve_snap: bool = True,
) -> List[int]:
    """提取根平移的硬锚点。"""
    T = trans.shape[0]
    anchors = {0, max(0, T - 1)}
    for idx in contact_anchors:
        if 0 <= idx < T:
            anchors.add(int(idx))
    if seams is not None:
        for idx in seams:
            if 0 <= idx < T:
                anchors.add(int(idx))

    if T >= 4 and preserve_snap:
        vel = np.diff(trans, axis=0) * fps
        vy = vel[:, 1]
        y_flip = np.where((vy[:-1] * vy[1:]) < 0.0)[0] + 1
        for idx in y_flip:
            if abs(vy[idx - 1] - vy[idx]) > 0.15:
                anchors.add(int(idx))

        speed = np.linalg.norm(vel, axis=-1)
        for t in range(1, T - 2):
            if speed[t - 1] >= 0.8 and speed[t] <= 0.15:
                anchors.add(t)
                anchors.add(t + 1)

    return sorted(anchors)


# ---------------------------------------------------------------------------
# 3. 同步下肢链减帧 & 单骨骼独立减帧
# ---------------------------------------------------------------------------

def reduce_leg_chain_synced(
    quats_leg: np.ndarray,
    trans: np.ndarray,
    leg_tol_deg: np.ndarray,
    root_tol_m: float,
    hard_anchors: Iterable[int],
    clamp_indices: Set[int],
    max_iters: int = 64,
    interpolation: str = "hermite",
    euler_sequences: Optional[Sequence[np.ndarray]] = None,
) -> np.ndarray:
    """
    下肢运动链 [0, 1, 2, 4, 5, 7, 8] + 根平移 trans 同链同步减帧：
    所有腿部关节与根平移共享同一组关键帧，彻底避免串联骨骼节点错拍引起的末端脚部颤动。
    """
    T, L_cnt, _ = quats_leg.shape
    if T <= 2:
        return np.arange(T, dtype=np.int64)

    kf_set = {0, T - 1}
    for idx in hard_anchors:
        if 0 <= idx < T:
            kf_set.add(int(idx))
    kf = np.array(sorted(kf_set), dtype=np.int64)

    for _ in range(max_iters):
        max_ratio_frame = np.zeros(T, dtype=np.float64)
        for k in range(L_cnt):
            if interpolation == "fbx":
                eulers = euler_sequences[k] if euler_sequences is not None else None
                q_hat = euler_linear_interp_quat(quats_leg[:, k], kf, T, eulers=eulers)
            else:
                q_hat = hermite_interp_quat(kf, quats_leg[kf, k], T, clamp_indices=clamp_indices)
            err_deg = quat_geodesic_angle_deg(quats_leg[:, k], q_hat)
            r = err_deg / np.maximum(leg_tol_deg[:, k], 1e-4)
            max_ratio_frame = np.maximum(max_ratio_frame, r)

        if root_tol_m > 0.0:
            if interpolation == "fbx":
                tr_hat = euler_linear_interp_root(kf, trans, T)
            else:
                tr_hat = hermite_bessel_interp(kf, trans[kf], T, clamp_indices=clamp_indices)
            r_tr = np.linalg.norm(trans - tr_hat, axis=-1) / root_tol_m
            max_ratio_frame = np.maximum(max_ratio_frame, r_tr)

        if np.max(max_ratio_frame) <= 1.0:
            break

        new_points: List[int] = []
        for i in range(len(kf) - 1):
            a, b = int(kf[i]), int(kf[i + 1])
            if b - a <= 1:
                continue
            seg = max_ratio_frame[a + 1 : b]
            lm = int(np.argmax(seg))
            if seg[lm] > 1.0:
                new_points.append(a + 1 + lm)

        if not new_points:
            break
        kf = np.unique(np.concatenate([kf, np.array(new_points, dtype=np.int64)]))

    return kf


def reduce_single_bone_hermite(
    q_bone: np.ndarray,
    tol_per_frame_deg: np.ndarray,
    hard_anchors: Iterable[int],
    clamp_indices: Set[int],
    prefer_mask: Optional[np.ndarray] = None,
    max_iters: int = 64,
    interpolation: str = "hermite",
    eulers: Optional[np.ndarray] = None,
) -> np.ndarray:
    """单根骨骼独立减帧（用于脚趾、躯干上肢及左右手）。"""
    T = q_bone.shape[0]
    if T <= 2:
        return np.arange(T, dtype=np.int64)

    kf_set = {0, T - 1}
    for idx in hard_anchors:
        if 0 <= idx < T:
            kf_set.add(int(idx))
    kf = np.array(sorted(kf_set), dtype=np.int64)

    for _ in range(max_iters):
        if interpolation == "fbx":
            q_hat = euler_linear_interp_quat(q_bone, kf, T, eulers=eulers)
        else:
            q_hat = hermite_interp_quat(kf, q_bone[kf], T, clamp_indices=clamp_indices)
        err_deg = quat_geodesic_angle_deg(q_bone, q_hat)
        ratio = err_deg / np.maximum(tol_per_frame_deg, 1e-4)

        if np.max(ratio) <= 1.0:
            break

        new_points: List[int] = []
        for i in range(len(kf) - 1):
            a, b = int(kf[i]), int(kf[i + 1])
            if b - a <= 1:
                continue
            seg_ratio = ratio[a + 1 : b]
            local_max = int(np.argmax(seg_ratio))
            if seg_ratio[local_max] > 1.0:
                split_idx = a + 1 + local_max
                if prefer_mask is not None and not prefer_mask[split_idx]:
                    best_r = seg_ratio[local_max]
                    for delta in (-1, 1):
                        cand = local_max + delta
                        if 0 <= cand < len(seg_ratio):
                            if prefer_mask[a + 1 + cand] and seg_ratio[cand] >= 0.85 * best_r:
                                split_idx = a + 1 + cand
                                break
                new_points.append(split_idx)

        if not new_points:
            break
        kf = np.unique(np.concatenate([kf, np.array(new_points, dtype=np.int64)]))

    return kf


# ---------------------------------------------------------------------------
# 4. 完整重建与减帧主入口
# ---------------------------------------------------------------------------

def reconstruct_from_per_bone_keyframes(
    T: int,
    poses_dense: np.ndarray,
    trans_dense: np.ndarray,
    bone_keyframes: Sequence[np.ndarray],
    root_keyframes: np.ndarray,
    clamp_indices: Optional[Set[int]] = None,
    interpolation: str = "fbx",
) -> Tuple[np.ndarray, np.ndarray]:
    """按逐骨骼/同步链关键帧重建完整 (T, 52, 3) 局部轴角与 (T, 3) 根平移。

    ``interpolation="fbx"`` matches the exported sparse FBX curves: XYZ Euler
    with linear interpolation. ``interpolation="hermite"`` keeps the old
    S^3 Bessel/Catmull-Rom reconstruction for A/B comparison.
    """
    if interpolation not in ("fbx", "hermite"):
        raise ValueError(f"Unknown reconstruction interpolation: {interpolation}")
    quats_all = enforce_quat_continuity(axis_angle_to_quat(poses_dense))
    quats_rec = np.empty((T, 52, 4), dtype=np.float64)

    for j in range(52):
        kf_j = np.unique(bone_keyframes[j])
        if interpolation == "fbx":
            quats_rec[:, j, :] = euler_linear_interp_quat(quats_all[:, j, :], kf_j, T)
        else:
            quats_rec[:, j, :] = hermite_interp_quat(kf_j, quats_all[kf_j, j, :], T,
                                                     clamp_indices=clamp_indices)

    poses_rec = quat_to_axis_angle(quats_rec)

    rk = np.unique(root_keyframes)
    if interpolation == "fbx":
        trans_rec = euler_linear_interp_root(rk, trans_dense, T)
    elif len(rk) >= 2:
        trans_rec = hermite_bessel_interp(rk, trans_dense[rk], T, clamp_indices=clamp_indices)
    else:
        trans_rec = np.repeat(trans_dense[:1], T, axis=0)

    return poses_rec, trans_rec


def reduce_keyframes(
    poses: np.ndarray,
    trans: np.ndarray,
    *,
    fps: float = 30.0,
    foot_contacts: Optional[np.ndarray] = None,
    contact_segments: Optional[Sequence[Tuple[int, int]]] = None,
    seams: Optional[Iterable[int]] = None,
    hand_infer_mask: Optional[np.ndarray] = None,
    lower_body_tol_deg: float = 1.2,
    contact_lower_tol_deg: float = 0.9,
    torso_tol_deg: Optional[float] = None,
    arm_tol_deg: Optional[float] = 2.0,
    upper_body_tol_deg: float = 1.2,
    hand_tol_deg: float = 4.0,
    root_tol_m: float = 0.008,
    preserve_snap: bool = True,
    max_iters: int = 64,
    interpolation: str = "fbx",
) -> Dict[str, object]:
    """
    核心减帧入口：
    - 下肢与根平移 ([0, 1, 2, 4, 5, 7, 8] + root)：同链同步减帧 + 非均匀 Bessel/Catmull-Rom 切线，
      消除运动链错拍与 PCHIP 节点加速度尖峰；
    - 脚趾、躯干上肢与双手：逐骨骼独立减帧；
    - 急停卡点/接触跳变锚点处切线钳位，保留动作爆发力。
    """
    poses_np = np.asarray(poses, dtype=np.float64)
    trans_np = np.asarray(trans, dtype=np.float64)
    T = poses_np.shape[0]

    if T <= 2:
        idx = np.arange(T, dtype=np.int64)
        return {
            "bone_keyframes": [idx.copy() for _ in range(52)],
            "root_keyframes": idx.copy(),
            "all_keyframes": idx.copy(),
            "metrics": {
                "max_body_rot_err_deg": 0.0,
                "p95_body_rot_err_deg": 0.0,
                "max_hand_rot_err_deg": 0.0,
                "max_root_err_m": 0.0,
                "body_key_ratio": 1.0,
                "hand_key_ratio": 1.0,
                "overall_key_ratio": 1.0,
            },
        }

    quats = enforce_quat_continuity(axis_angle_to_quat(poses_np))
    euler_cache = ([euler_sequence(quats[:, j, :]) for j in range(52)]
                   if interpolation == "fbx" else None)
    torso_tol = upper_body_tol_deg if torso_tol_deg is None else float(torso_tol_deg)
    arm_tol = upper_body_tol_deg if arm_tol_deg is None else float(arm_tol_deg)

    left_active, right_active, left_c_anchors, right_c_anchors = extract_sided_contacts(
        T, foot_contacts=foot_contacts, contact_segments=contact_segments
    )
    seams_list = [int(i) for i in seams if 0 <= int(i) < T] if seams is not None else []

    # 1. 下肢 + 根平移同步链
    leg_hard: List[int] = [0, T - 1] + seams_list + left_c_anchors + right_c_anchors
    leg_clamp: Set[int] = set(seams_list + left_c_anchors + right_c_anchors)

    if preserve_snap:
        root_snaps = detect_root_hard_anchors(trans_np, fps=fps, preserve_snap=True)
        leg_hard.extend(root_snaps)
        leg_clamp.update(root_snaps)
        for j in LEG_SYNC_INDICES:
            snaps_j = detect_bone_snap_anchors(quats[:, j, :], fps=fps)
            leg_hard.extend(snaps_j)
            leg_clamp.update(snaps_j)

    leg_tol = np.empty((T, len(LEG_SYNC_INDICES)), dtype=np.float64)
    for k, j in enumerate(LEG_SYNC_INDICES):
        if j in (1, 4, 7):
            leg_tol[:, k] = np.where(left_active, contact_lower_tol_deg, lower_body_tol_deg)
        elif j in (2, 5, 8):
            leg_tol[:, k] = np.where(right_active, contact_lower_tol_deg, lower_body_tol_deg)
        else:
            leg_tol[:, k] = np.where(left_active | right_active, contact_lower_tol_deg, lower_body_tol_deg)

    leg_kf = reduce_leg_chain_synced(
        quats[:, LEG_SYNC_INDICES, :],
        trans_np,
        leg_tol,
        root_tol_m=root_tol_m,
        hard_anchors=leg_hard,
        clamp_indices=leg_clamp,
        max_iters=max_iters,
        interpolation=interpolation,
        euler_sequences=([euler_cache[int(j)] for j in LEG_SYNC_INDICES]
                         if euler_cache is not None else None),
    )
    root_keyframes = leg_kf.copy()

    # 2. 其余骨骼（脚趾 10/11、上肢 3,6,9,12..21、双手 22..51）逐骨骼独立减帧
    lh_prefer = hand_infer_mask[:, 0].astype(bool) if hand_infer_mask is not None else None
    rh_prefer = hand_infer_mask[:, 1].astype(bool) if hand_infer_mask is not None else None

    leg_sync_set = set(int(x) for x in LEG_SYNC_INDICES)
    bone_keyframes: List[np.ndarray] = [np.empty(0, dtype=np.int64) for _ in range(52)]
    for j in LEG_SYNC_INDICES:
        bone_keyframes[j] = leg_kf.copy()

    global_clamp: Set[int] = set(leg_clamp)
    for j in range(52):
        if j in leg_sync_set:
            continue
        hard_j: List[int] = [0, T - 1] + seams_list
        clamp_j: Set[int] = set(seams_list)

        if j == 10:
            hard_j.extend(left_c_anchors)
            clamp_j.update(left_c_anchors)
            tol_j = np.where(left_active, contact_lower_tol_deg, lower_body_tol_deg)
        elif j == 11:
            hard_j.extend(right_c_anchors)
            clamp_j.update(right_c_anchors)
            tol_j = np.where(right_active, contact_lower_tol_deg, lower_body_tol_deg)
        elif j in TORSO_INDICES:
            tol_j = np.full(T, torso_tol, dtype=np.float64)
        elif j in ARM_INDICES:
            tol_j = np.full(T, arm_tol, dtype=np.float64)
        elif j in WRIST_INDICES:
            tol_j = np.full(T, hand_tol_deg, dtype=np.float64)
        elif j < 22:
            tol_j = np.full(T, upper_body_tol_deg, dtype=np.float64)
        else:
            tol_j = np.full(T, hand_tol_deg, dtype=np.float64)

        if preserve_snap:
            snaps_j = detect_bone_snap_anchors(quats[:, j, :], fps=fps)
            hard_j.extend(snaps_j)
            clamp_j.update(snaps_j)
            global_clamp.update(snaps_j)

        prefer = lh_prefer if 22 <= j < 37 else (rh_prefer if j >= 37 else None)
        bone_keyframes[j] = reduce_single_bone_hermite(
            quats[:, j, :], tol_j, hard_j, clamp_indices=clamp_j, prefer_mask=prefer, max_iters=max_iters,
            interpolation=interpolation, eulers=(euler_cache[j] if euler_cache is not None else None),
        )

    # 3. 误差与压缩率统计
    poses_rec, trans_rec = reconstruct_from_per_bone_keyframes(
        T, poses_np, trans_np, bone_keyframes, root_keyframes, clamp_indices=global_clamp,
        interpolation=interpolation,
    )
    quats_rec = axis_angle_to_quat(poses_rec)
    rot_err = quat_geodesic_angle_deg(quats, quats_rec)
    body_err = rot_err[:, BODY_INDICES]
    hand_err = rot_err[:, 22:]
    root_err = np.linalg.norm(trans_np - trans_rec, axis=-1)

    body_key_ratio = float(np.mean([len(bone_keyframes[j]) for j in BODY_INDICES]) / T)
    hand_key_ratio = float(np.mean([len(bone_keyframes[j]) for j in range(22, 52)]) / T)
    overall_key_ratio = float(np.mean([len(kf) for kf in bone_keyframes]) / T)
    all_kf = np.unique(np.concatenate(bone_keyframes + [root_keyframes]))

    return {
        "bone_keyframes": bone_keyframes,
        "root_keyframes": root_keyframes,
        "all_keyframes": all_kf,
        "clamp_indices": np.array(sorted(global_clamp), dtype=np.int64),
        "metrics": {
            "max_body_rot_err_deg": float(np.max(body_err)),
            "p95_body_rot_err_deg": float(np.percentile(body_err, 95)),
            "max_hand_rot_err_deg": float(np.max(hand_err)),
            "max_root_err_m": float(np.max(root_err)),
            "body_key_ratio": body_key_ratio,
            "hand_key_ratio": hand_key_ratio,
            "overall_key_ratio": overall_key_ratio,
        },
    }
