import numpy as np
import pytest

from objectpose.camera import Camera


def test_bop_depth_scale_and_off_center_projection():
    camera = Camera.from_bop({"cam_K": [200, 0, 2, 0, 100, 1, 0, 0, 1], "depth_scale": 0.1})
    depth = np.zeros((4, 5), dtype=np.uint16)
    depth[3, 4] = 10000
    points = camera.backproject(depth)
    np.testing.assert_allclose(points, [[10, 20, 1000]])
    np.testing.assert_allclose(camera.project(points), [[4, 3]])


def test_visible_mask_and_invalid_depth():
    camera = Camera(np.eye(3), 2)
    depth = np.array([[10, 0], [20, 30]], dtype=np.uint16)
    mask = np.array([[False, True], [True, False]])
    np.testing.assert_allclose(camera.backproject(depth, mask), [[0, 40, 40]])
    with pytest.raises(ValueError, match="shape"):
        camera.backproject(depth, np.ones((1, 2)))
