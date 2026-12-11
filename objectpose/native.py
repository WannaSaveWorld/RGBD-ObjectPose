"""Typed NumPy adapter for the optional C++ geometry library."""
import ctypes as c
from pathlib import Path

import numpy as np
from numpy.ctypeslib import ndpointer

F64 = ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
U16 = ndpointer(dtype=np.uint16, flags="C_CONTIGUOUS")
U8 = ndpointer(dtype=np.uint8, flags="C_CONTIGUOUS")


class NativeGeometry:
    def __init__(self, library):
        dll = c.CDLL(str(Path(library).resolve()))
        self._backproject = dll.rgbd_backproject
        self._backproject.argtypes = [U16, U8, c.c_int, c.c_int, c.c_double, F64, F64]
        self._backproject.restype = c.c_size_t
        self._score = dll.rgbd_visible_score
        self._score.argtypes = [F64, c.c_size_t, F64, F64, U16, U8, c.c_int, c.c_int,
                                c.c_double, c.c_double, F64]
        self._score.restype = c.c_double

    @staticmethod
    def _images(depth, mask):
        depth, mask = np.asarray(depth), np.asarray(mask, dtype=bool)
        if depth.ndim != 2 or mask.shape != depth.shape or depth.dtype != np.uint16:
            raise ValueError("native geometry requires shape-matched masks and uint16 depth")
        return np.ascontiguousarray(depth), np.ascontiguousarray(mask, dtype=np.uint8)

    def backproject(self, camera, depth, mask):
        depth, mask = self._images(depth, mask)
        height, width = depth.shape
        points = np.empty((int(np.count_nonzero(mask & (depth != 0))), 3))
        inverse = np.ascontiguousarray(np.linalg.inv(camera.K))
        count = self._backproject(depth, mask, width, height, camera.depth_scale, inverse, points)
        return points[:count]

    def visible_score(self, points, pose, camera, depth, mask, tolerance):
        depth, mask = self._images(depth, mask)
        points, pose = np.ascontiguousarray(points, dtype=float), np.ascontiguousarray(pose, dtype=float)
        if (points.ndim != 2 or points.shape[1] != 3 or pose.shape != (4, 4)
                or not np.isfinite(points).all() or not np.isfinite(pose).all()
                or not np.isfinite(tolerance) or tolerance < 0):
            raise ValueError("native scoring requires Nx3 points and a 4x4 pose")
        height, width = depth.shape
        return self._score(points, len(points), pose, camera.K, depth, mask, width, height,
                           camera.depth_scale, tolerance, np.empty(depth.shape))
