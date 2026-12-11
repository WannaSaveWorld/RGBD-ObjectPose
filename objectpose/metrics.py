import numpy as np


def transform_points(points, pose):
    return np.asarray(points) @ pose[:3, :3].T + pose[:3, 3]


def add_mm(vertices, estimate, ground_truth):
    delta = transform_points(vertices, estimate) - transform_points(vertices, ground_truth)
    return float(np.linalg.norm(delta, axis=1).mean())


def mssd_mm(vertices, estimate, ground_truth, symmetries):
    """Maximum surface distance, minimized over model-space symmetry transforms."""
    predicted = transform_points(vertices, estimate)
    errors = []
    for symmetry in symmetries:
        equivalent = transform_points(vertices, ground_truth @ symmetry)
        errors.append(np.linalg.norm(predicted - equivalent, axis=1).max())
    if not errors:
        raise ValueError("symmetries must include identity")
    return float(min(errors))
