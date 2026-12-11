from pathlib import Path

import numpy as np
import pytest

from objectpose.camera import Camera
from objectpose.native import NativeGeometry
from objectpose.registration import visible_depth_score


def test_native_projection_and_depth_score_match_numpy():
    paths = list(Path("build").rglob("*objectpose_geometry*"))
    library = next((p for p in paths if p.suffix in {".dll", ".so", ".dylib"}), None)
    if library is None:
        pytest.skip("build the C++ library with CMake")
    native = NativeGeometry(library)
    camera = Camera(np.array([[200, 3, 2], [0, 100, 1], [0, 0, 1]]), 0.1)
    depth = np.arange(20, dtype=np.uint16).reshape(4, 5) * 30
    mask = depth % 4 == 0
    points = camera.backproject(depth, mask)
    np.testing.assert_allclose(native.backproject(camera, depth, mask), points, atol=1e-12)
    for z in (-10, 0, 10):
        transform = np.eye(4)
        transform[2, 3] = z
        expected = visible_depth_score(points, transform, camera, depth, mask, 2)
        assert native.visible_score(points, transform, camera, depth, mask, 2) == pytest.approx(expected)
