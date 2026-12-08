from typing import Union
import numpy as np


SkeletonInput = Union[np.ndarray, list]


def normalize_skeleton(keypoints: SkeletonInput) -> np.ndarray:
    """48차원 스켈레톤 벡터 또는 시퀀스를 정규화한다.

    지원하는 입력 형태는 ``(48,)``, ``(frames, 48)``, 그리고
    ``(batch, frames, 48)``이다. 
    
    매 프레임마다 골반 중점(원점 이동)과
    목-골반 간 거리(척추 길이 스케일링)를 기준으로 독립적인 정규화를 수행한다.

    패딩 프레임 및 비정상 프레임은 0 벡터로 반환된다.
    """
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

    return normalized.reshape(original_shape).astype(np.float32, copy=False)
