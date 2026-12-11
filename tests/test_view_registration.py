import numpy as np

from objectpose.view_registration import view_rotations, front_surface, visible_model_matches


def test_view_grid_produces_proper_rotations():
    rotations = view_rotations(12, 4)
    assert rotations.shape == (48, 3, 3)
    np.testing.assert_allclose(rotations @ rotations.transpose(0, 2, 1),
                               np.broadcast_to(np.eye(3), rotations.shape), atol=1e-12)
    np.testing.assert_allclose(np.linalg.det(rotations), 1, atol=1e-12)


def test_orthographic_surface_keeps_nearest_point_per_cell():
    points = np.array([[0.2, 0.5, 7], [0.7, 0.1, 2], [6.2, 0.0, 9], [6.8, 0.0, 11]])
    surface = front_surface(points, 2)
    np.testing.assert_array_equal(np.sort(surface[:, 2]), [2, 9])



def test_reverse_icp_support_uses_the_front_model_surface_and_observed_mask():
    points = np.array([[0, 0, 10], [0, 0, 20], [10, 0, 10], [0, 10, 10], [0, 0, -4]])
    from objectpose.camera import Camera
    camera = Camera(np.eye(3), 1.0)
    depth = np.array([[10, 10], [1, 10]], dtype=np.uint16)
    mask = np.array([[True, False], [True, True]])
    np.testing.assert_array_equal(visible_model_matches(points, camera, depth, mask, 3), [0])



def test_reverse_icp_returns_a_model_to_camera_pose(monkeypatch):
    from types import SimpleNamespace
    from objectpose import view_registration

    measured, surface = object(), object()
    initial = np.eye(4)
    initial[:3, 3] = [7, 5, 500]
    expected = initial.copy()
    expected[1, 3] += 2

    def icp(src, dst, threshold, initial_inverse, estimation, criteria):
        assert src is measured and dst is surface
        np.testing.assert_allclose(initial_inverse, np.linalg.inv(initial))
        return SimpleNamespace(fitness=0.9, transformation=np.linalg.inv(expected))

    monkeypatch.setattr(view_registration.reg, "registration_icp", icp)
    refined, fitness = view_registration.reverse_icp_refinement(measured, surface, initial, 4)
    np.testing.assert_allclose(refined, expected)
    assert fitness == 0.9
