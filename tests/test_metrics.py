import numpy as np

from objectpose.metrics import add_mm, mssd_mm, transform_points


def test_model_to_camera_rotates_before_translating():
    transform = np.eye(4)
    transform[:2, :2] = [[0, -1], [1, 0]]
    transform[:3, 3] = [10, 20, 1000]
    np.testing.assert_allclose(transform_points([[2, 3, 4]], transform), [[7, 22, 1004]])


def test_mssd_accepts_model_space_symmetry_at_translated_pose():
    vertices = np.array([[1, 0, 0], [-1, 0, 0]])
    truth = np.eye(4)
    truth[:3, 3] = [10, 20, 1000]
    symmetry = np.diag([-1.0, -1.0, 1.0, 1.0])
    estimated = truth @ symmetry
    assert add_mm(vertices, estimated, truth) == 2.0
    assert mssd_mm(vertices, estimated, truth, [np.eye(4), symmetry]) == 0.0
