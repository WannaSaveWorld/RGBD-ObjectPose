from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Camera:
    """Pinhole intrinsics in pixels and a raw-depth-to-millimeter multiplier."""

    K: np.ndarray
    depth_scale: float

    def __post_init__(self):
        K = np.array(self.K, dtype=np.float64, copy=True)
        if (K.shape != (3, 3) or not np.isfinite(K).all()
                or not np.allclose(K[2], [0, 0, 1])
                or K[0, 0] <= 0 or K[1, 1] <= 0 or abs(np.linalg.det(K)) < 1e-12):
            raise ValueError("invalid pinhole intrinsics")
        if not np.isfinite(self.depth_scale) or self.depth_scale <= 0:
            raise ValueError("depth_scale must be finite and positive")
        K.setflags(write=False)
        object.__setattr__(self, "K", K)

    @classmethod
    def from_bop(cls, record):
        return cls(np.asarray(record["cam_K"]).reshape(3, 3), float(record["depth_scale"]))

    def backproject(self, depth, mask=None):
        depth = np.asarray(depth)
        if depth.ndim != 2:
            raise ValueError("depth must be two-dimensional")
        valid = np.isfinite(depth) & (depth > 0)
        if mask is not None:
            mask = np.asarray(mask)
            if mask.shape != depth.shape:
                raise ValueError("mask shape must match depth")
            valid &= mask.astype(bool)
        v, u = np.nonzero(valid)
        pixels = np.column_stack((u, v, np.ones(len(u))))
        rays = np.linalg.solve(self.K, pixels.T).T
        return rays * (depth[v, u].astype(np.float64) * self.depth_scale)[:, None]

    def project(self, points):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all() or (points[:, 2] <= 0).any():
            raise ValueError("projection requires finite Nx3 points in front of the camera")
        pixels = points @ self.K.T
        return pixels[:, :2] / pixels[:, 2:3]
