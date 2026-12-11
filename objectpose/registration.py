from dataclasses import dataclass

import numpy as np
import open3d as o3d

reg = o3d.pipelines.registration


def cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))


def describe(points, voxel_mm):
    reduced = points.voxel_down_sample(voxel_mm)
    reduced.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(voxel_mm * 2, 30))
    features = reg.compute_fpfh_feature(
        reduced, o3d.geometry.KDTreeSearchParamHybrid(voxel_mm * 5, 100)
    )
    return reduced, features


def visible_depth_score(model_points, transform, camera, depth, mask, tolerance_mm):
    """Score visible support and penalize predicted surfaces in front of the observation."""
    points = model_points @ transform[:3, :3].T + transform[:3, 3]
    points = points[points[:, 2] > 0]
    shape = depth.shape
    pixels = np.rint(camera.project(points)).astype(int)
    u, v = pixels.T
    inside = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    rendered = np.full(shape, np.inf)
    np.minimum.at(rendered, (v[inside], u[inside]), points[inside, 2])
    observed = depth.astype(float) * camera.depth_scale
    valid = np.isfinite(observed) & (observed > 0)
    overlap = valid & np.isfinite(rendered)
    delta = rendered[overlap] - observed[overlap]
    on_target = mask[overlap]
    matches = np.count_nonzero(on_target & (np.abs(delta) <= tolerance_mm))
    violations = np.count_nonzero(delta < -tolerance_mm)
    target_count = np.count_nonzero(mask & valid)
    return float((matches - violations) / max(1, target_count))


@dataclass
class Candidate:
    coarse: np.ndarray
    refined: np.ndarray
    fitness: float
    depth_score: float


class Registrar:
    def __init__(self, mesh_path, voxel_mm=4.0, seed=42):
        if voxel_mm <= 0:
            raise ValueError("voxel size must be positive")
        self.voxel_mm = voxel_mm
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if mesh.is_empty() or not mesh.has_triangles():
            raise ValueError(f"invalid triangle mesh: {mesh_path}")
        o3d.utility.random.seed(seed)
        dense = mesh.sample_points_uniformly(30000)
        self.dense_points = np.asarray(dense.points).copy()
        self.source, self.features = describe(dense, voxel_mm)

    def estimate(self, camera, depth, mask, attempts=4, seed=42, geometry=None):
        if attempts < 1:
            raise ValueError("at least one registration attempt is required")
        points = (camera.backproject(depth, mask) if geometry is None
                  else geometry.backproject(camera, depth, mask))
        if len(points) < 30:
            raise ValueError("too few valid visible depth points")
        target, features = describe(cloud(points), self.voxel_mm)
        if len(target.points) < 12:
            raise ValueError("too few points after downsampling")
        threshold = self.voxel_mm * 1.5
        candidates = []
        for attempt in range(attempts):
            o3d.utility.random.seed(seed + attempt)
            coarse = reg.registration_ransac_based_on_feature_matching(
                self.source, target, self.features, features, True, threshold,
                reg.TransformationEstimationPointToPoint(False), 3,
                [reg.CorrespondenceCheckerBasedOnEdgeLength(0.9),
                 reg.CorrespondenceCheckerBasedOnDistance(threshold)],
                reg.RANSACConvergenceCriteria(30000, 0.999),
            )
            if coarse.fitness <= 0:
                continue
            refined = reg.registration_icp(
                self.source, target, threshold, coarse.transformation,
                reg.TransformationEstimationPointToPlane(),
            )
            if refined.fitness <= 0:
                continue
            scorer = visible_depth_score if geometry is None else geometry.visible_score
            score = scorer(
                self.dense_points, refined.transformation, camera, depth, mask, threshold
            )
            candidates.append(Candidate(coarse.transformation, refined.transformation, refined.fitness, score))
        if not candidates:
            raise ValueError("no valid registration candidate")
        return candidates
