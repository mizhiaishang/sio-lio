from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Sequence

import numpy as np


def _as_matrix4(matrix: Any) -> np.ndarray:
    arr = np.asarray(matrix, dtype=float)
    if arr.shape != (4, 4):
        raise ValueError("Transform matrix must have shape (4, 4)")
    if not np.allclose(arr[3], np.array([0.0, 0.0, 0.0, 1.0]), atol=1e-6):
        raise ValueError("Transform matrix last row must be [0, 0, 0, 1]")
    return arr


def _normalize_quaternion_xyzw(quaternion_xyzw: Sequence[float]) -> np.ndarray:
    q = np.asarray(quaternion_xyzw, dtype=float)
    if q.shape != (4,):
        raise ValueError("Quaternion must contain 4 values in xyzw order")
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        raise ValueError("Quaternion norm is zero")
    return q / norm


def quaternion_xyzw_to_matrix(quaternion_xyzw: Sequence[float]) -> np.ndarray:
    x, y, z, w = _normalize_quaternion_xyzw(quaternion_xyzw)
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z
    return np.array(
        [
            [1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)],
            [2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)],
            [2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)],
        ],
        dtype=float,
    )


def matrix_to_quaternion_xyzw(rotation: np.ndarray) -> np.ndarray:
    r = np.asarray(rotation, dtype=float)
    if r.shape != (3, 3):
        raise ValueError("Rotation matrix must have shape (3, 3)")

    trace = np.trace(r)
    if trace > 0.0:
        s = np.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (r[2, 1] - r[1, 2]) / s
        y = (r[0, 2] - r[2, 0]) / s
        z = (r[1, 0] - r[0, 1]) / s
    elif r[0, 0] > r[1, 1] and r[0, 0] > r[2, 2]:
        s = np.sqrt(1.0 + r[0, 0] - r[1, 1] - r[2, 2]) * 2.0
        w = (r[2, 1] - r[1, 2]) / s
        x = 0.25 * s
        y = (r[0, 1] + r[1, 0]) / s
        z = (r[0, 2] + r[2, 0]) / s
    elif r[1, 1] > r[2, 2]:
        s = np.sqrt(1.0 + r[1, 1] - r[0, 0] - r[2, 2]) * 2.0
        w = (r[0, 2] - r[2, 0]) / s
        x = (r[0, 1] + r[1, 0]) / s
        y = 0.25 * s
        z = (r[1, 2] + r[2, 1]) / s
    else:
        s = np.sqrt(1.0 + r[2, 2] - r[0, 0] - r[1, 1]) * 2.0
        w = (r[1, 0] - r[0, 1]) / s
        x = (r[0, 2] + r[2, 0]) / s
        y = (r[1, 2] + r[2, 1]) / s
        z = 0.25 * s
    return _normalize_quaternion_xyzw([x, y, z, w])


@dataclass(frozen=True)
class Transform3D:
    """Rigid transform with explicit frame semantics.

    The matrix maps points from ``source_frame`` into ``target_frame``:
    ``p_target = matrix @ p_source``.
    """

    target_frame: str
    source_frame: str
    matrix: np.ndarray
    stamp: Optional[float] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "matrix", _as_matrix4(self.matrix))
        if not self.target_frame or not self.source_frame:
            raise ValueError("target_frame and source_frame must be non-empty")

    @classmethod
    def identity(
        cls, target_frame: str, source_frame: Optional[str] = None, stamp: Optional[float] = None
    ) -> "Transform3D":
        return cls(target_frame, source_frame or target_frame, np.eye(4), stamp=stamp)

    @classmethod
    def from_translation_quaternion(
        cls,
        target_frame: str,
        source_frame: str,
        translation_xyz: Sequence[float],
        quaternion_xyzw: Sequence[float],
        stamp: Optional[float] = None,
    ) -> "Transform3D":
        translation = np.asarray(translation_xyz, dtype=float)
        if translation.shape != (3,):
            raise ValueError("Translation must contain 3 values")
        matrix = np.eye(4)
        matrix[:3, :3] = quaternion_xyzw_to_matrix(quaternion_xyzw)
        matrix[:3, 3] = translation
        return cls(target_frame, source_frame, matrix, stamp=stamp)

    @property
    def translation(self) -> np.ndarray:
        return self.matrix[:3, 3].copy()

    @property
    def rotation(self) -> np.ndarray:
        return self.matrix[:3, :3].copy()

    def quaternion_xyzw(self) -> np.ndarray:
        return matrix_to_quaternion_xyzw(self.rotation)

    def validate_rotation(self, atol: float = 1e-5) -> None:
        rotation = self.rotation
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=atol):
            raise ValueError("Rotation block is not orthonormal")
        det = np.linalg.det(rotation)
        if not np.isclose(det, 1.0, atol=atol):
            raise ValueError("Rotation determinant must be 1.0")

    def inverse(self) -> "Transform3D":
        rotation = self.rotation
        inv = np.eye(4)
        inv[:3, :3] = rotation.T
        inv[:3, 3] = -rotation.T @ self.translation
        return Transform3D(self.source_frame, self.target_frame, inv, stamp=self.stamp)

    def compose(self, other: "Transform3D") -> "Transform3D":
        """Compose ``self`` with ``other``.

        ``self`` must be T_a_b and ``other`` must be T_b_c. The result is
        T_a_c.
        """

        if self.source_frame != other.target_frame:
            raise ValueError(
                "Frame mismatch: cannot compose %s<- %s with %s<- %s"
                % (self.target_frame, self.source_frame, other.target_frame, other.source_frame)
            )
        stamp = self.stamp if self.stamp is not None else other.stamp
        return Transform3D(
            self.target_frame,
            other.source_frame,
            self.matrix @ other.matrix,
            stamp=stamp,
        )

    def apply(self, points_xyz: Any) -> np.ndarray:
        points = np.asarray(points_xyz, dtype=float)
        if points.ndim == 1:
            points = points.reshape(1, 3)
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError("Points must have shape (N, 3)")
        homogeneous = np.ones((points.shape[0], 4), dtype=float)
        homogeneous[:, :3] = points
        transformed = (self.matrix @ homogeneous.T).T
        return transformed[:, :3]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "target_frame": self.target_frame,
            "source_frame": self.source_frame,
            "stamp": self.stamp,
            "matrix": self.matrix.tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "Transform3D":
        return cls(
            target_frame=data["target_frame"],
            source_frame=data["source_frame"],
            stamp=data.get("stamp"),
            matrix=np.asarray(data["matrix"], dtype=float),
        )
