from typing import Union
import numpy as np


SkeletonInput = Union[np.ndarray, list]

def _compute_batch_angles( coordinates: np.ndarray, idx_a: int, idx_b: int, idx_c: int, valid_mask: np.ndarray,) -> np.ndarray:
    """
    세 관절(A, B, C)의 사잇각(B가 꼭짓점)을 계산하고 0~1 범위로 정규화
    - coordinates shape: (batch, frames, 24, 2)
    - valid_mask shape: (batch, frames)
    - 반환 shape: (batch, frames, 1)
    """
    a = coordinates[..., idx_a, :]
    b = coordinates[..., idx_b, :]
    c = coordinates[..., idx_c, :]

    ba = a - b
    bc = c - b

    dot = np.sum(ba * bc, axis=-1)
    mag_ba = np.linalg.norm(ba, axis=-1)
    mag_bc = np.linalg.norm(bc, axis=-1)

    denom = mag_ba * mag_bc
    angle_valid = valid_mask & (denom >= np.float32(1e-6))

    cos_theta = np.zeros_like(dot, dtype=np.float32)
    if np.any(angle_valid):
        cos_theta[angle_valid] = np.clip(
            dot[angle_valid] / denom[angle_valid], -1.0, 1.0
        )

    angles = np.zeros_like(dot, dtype=np.float32)
    if np.any(angle_valid):
        angles[angle_valid] = np.degrees(np.arccos(cos_theta[angle_valid])) / np.float32(180.0)

    return angles[..., None]

def normalize_skeleton(keypoints: SkeletonInput) -> np.ndarray:
    """48차원 스켈레톤 벡터 또는 시퀀스를 정규화하고 105차원으로 확장

    [확장 차원 설명]
    - 입력 형태: 기존과 동일하게 (48,), (frames, 48), (batch, frames, 48) 모두 지원
    - 출력 형태: 마지막 축이 48 -> 105로 확장됨
      1) 정규화된 24개 관절 좌표 (48차원) -존 기 척추 길이(목-골반) 기준 유지
      2) 핵심 관절 사잇각 9개 (9차원) - 카메라 각도 불변 기하학 피처
      3) 프레임 간 좌표 변화량 Δx, Δy (48차원) - 정적/동적 자세 구분 피처

    패딩 프레임 및 비정상 프레임은 모든 피처가 0 벡터로 반환된다.
    """

    original_ndim = array.ndim
    original_shape = array.shape

    try:
        array = np.asarray(keypoints, dtype=np.float32)
    except (TypeError, ValueError) as exc:
        raise ValueError("keypoints must be convertible to a float32 NumPy array") from exc

    original_shape = array.shape

    if array.ndim == 1:
        if array.shape != (48,):
            raise ValueError(f"keypoints must have 48 features; got shape {array.shape}")
        batch_array = array.reshape(1, 1, 48)
    elif array.ndim == 2:
        if array.shape[1] != 48:
            raise ValueError(f"keypoints must have shape (frames, 48); got shape {array.shape}")
        batch_array = array.reshape(1, array.shape[0], 48)
    elif array.ndim == 3:
        if array.shape[2] != 48:
            raise ValueError(f"keypoints must have shape (batch, frames, 48); got shape {array.shape}")
        batch_array = array
    else:
        raise ValueError(
            "keypoints must have shape (48,), (frames, 48), or (batch, frames, 48); "
            f"got shape {array.shape}"
        )

    # 1. 골반 중심, 척추 길이 기준 좌표 정규화 (+48차원)
    normalized = np.zeros_like(batch_array, dtype=np.float32)

    xyz_shape = batch_array.shape[:-1] + (24, 2)
    coordinates = batch_array.reshape(xyz_shape)

    padding_mask = np.all(batch_array == 0.0, axis=-1)
    finite_mask = np.all(np.isfinite(batch_array), axis=-1)

    left_hip = coordinates[..., 11, :]  
    right_hip = coordinates[..., 12, :]
    pelvis_center = (left_hip + right_hip) * np.float32(0.5)

    centered = coordinates - pelvis_center[..., None, :]
    neck_centered = centered[..., 17, :]
    spine_length = np.linalg.norm(neck_centered, axis=-1)

    valid_mask = finite_mask & ~padding_mask & (spine_length >= np.float32(1e-6))

    if np.any(valid_mask):
        valid_coordinates = centered[valid_mask]
        valid_lengths = spine_length[valid_mask, None]
        normalized[valid_mask] = (
            (valid_coordinates / valid_lengths[..., None])
            .reshape(-1, 48)
            .astype(np.float32)
        )


    # 2. 핵심 관절 사잇각 9개 계산 (+9차원)

    norm_coords_2d = normalized.reshape(xyz_shape)  # (batch, frames, 24, 2)

    # 좌/우 팔꿈치 (어깨 5/6 - 팔꿈치 7/8 - 손목 9/10)
    l_elbow = _compute_batch_angles(norm_coords_2d, 5, 7, 9, valid_mask)
    r_elbow = _compute_batch_angles(norm_coords_2d, 6, 8, 10, valid_mask)

    # 좌/우 어깨 (팔꿈치 7/8 - 어깨 5/6 - 골반 11/12)
    l_shoulder = _compute_batch_angles(norm_coords_2d, 7, 5, 11, valid_mask)
    r_shoulder = _compute_batch_angles(norm_coords_2d, 8, 6, 12, valid_mask)

    # 좌/우 무릎 (골반 11/12 - 무릎 13/14 - 발목 15/16)
    l_knee = _compute_batch_angles(norm_coords_2d, 11, 13, 15, valid_mask)
    r_knee = _compute_batch_angles(norm_coords_2d, 12, 14, 16, valid_mask)

    # 좌/우 고관절 (어깨 5/6 - 골반 11/12 - 무릎 13/14)
    l_hip = _compute_batch_angles(norm_coords_2d, 5, 11, 13, valid_mask)
    r_hip = _compute_batch_angles(norm_coords_2d, 6, 12, 14, valid_mask)

    # 몸통 일직선 각도 (목 17 - 허리 21 - 발목 중점)
    ankle_center = (norm_coords_2d[..., 15:16, :] + norm_coords_2d[..., 16:17, :]) * np.float32(0.5)
    coords_with_ankle = np.concatenate([norm_coords_2d, ankle_center], axis=-2)
    torso_align = _compute_batch_angles(coords_with_ankle, 17, 21, 24, valid_mask)

    joint_angles = np.concatenate(
        [l_elbow, r_elbow, l_shoulder, r_shoulder, l_knee, r_knee, l_hip, r_hip, torso_align],
        axis=-1,
    ) 


    # 3. 프레임 간 좌표 변화량(Velocity, Δx, Δy) 계산 (+48차원)

    velocity = np.zeros_like(normalized, dtype=np.float32)

    if batch_array.shape[1] > 1:
        diff = normalized[:, 1:, :] - normalized[:, :-1, :]
        valid_transition = (valid_mask[:, 1:] & valid_mask[:, :-1])[..., None]
        velocity[:, 1:, :] = np.where(valid_transition, diff, np.float32(0.0))
 
    features = np.concatenate([normalized, joint_angles, velocity], axis=-1)

    if original_ndim == 1:
        output_shape = (105,)
    elif original_ndim == 2:
        output_shape = (original_shape[0], 105)
    else:
        output_shape = (original_shape[0], original_shape[1], 105)

    return features.reshape(output_shape).astype(np.float32, copy=False)