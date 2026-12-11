import numpy as np

from objectpose.camera import Camera
from objectpose.registration import visible_depth_score


def test_depth_score_distinguishes_exact_fit_and_foreground_violation():
    camera = Camera(np.eye(3), 1.0)
    depth = np.array([[100]], dtype=np.uint16)
    mask = np.array([[True]])
    mesh_samples = np.array([[0., 0., 100.], [0., 0., 120.]])
    moved = np.eye(4)
    moved[2, 3] = -15
    assert visible_depth_score(mesh_samples, np.eye(4), camera, depth, mask, 2) == 1
    assert visible_depth_score(mesh_samples, moved, camera, depth, mask, 2) == -1
