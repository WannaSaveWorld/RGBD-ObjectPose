"""Multi-view CAD initialization followed by partial-surface ICP."""
from dataclasses import dataclass

import numpy as np
import open3d as o3d

from .registration import Candidate, cloud, visible_depth_score

reg = o3d.pipelines.registration


def view_rotations(views, rolls):
    indices = np.arange(views) + 0.5
    z = 1 - 2 * indices / views
    theta = indices * np.pi * (3 - np.sqrt(5))
    radial = np.sqrt(1 - z * z)
    directions = np.column_stack((radial * np.cos(theta), radial * np.sin(theta), z))
    rotations = []
    for direction in directions:
        axis = np.eye(3)[np.argmin(np.abs(direction))]
        right = np.cross(axis, direction)
        right /= np.linalg.norm(right)
        down = np.cross(direction, right)
        for angle in 2 * np.pi * np.arange(rolls) / rolls:
            c, s = np.cos(angle), np.sin(angle)
            rotations.append([c * right + s * down, -s * right + c * down, direction])
    return np.asarray(rotations)


def front_surface(points, voxel):
    """Return the first CAD sample along each orthographic view ray."""
    cells = np.floor(points[:, :2] / voxel).astype(np.int64)
    _, pixel = np.unique(cells, axis=0, return_inverse=True)
    order = np.lexsort((points[:, 2], pixel))
    first = np.r_[True, np.diff(pixel[order]) != 0]
    return points[order[first]]


@dataclass(frozen=True)
class View:
    rotation: np.ndarray
    visible_camera: np.ndarray
    center: np.ndarray


def project_integer(points, camera, shape):
    pixels = points @ camera.K.T
    coords = np.zeros((len(points), 2), dtype=np.int64)
    valid = points[:, 2] > 0
    coords[valid] = np.rint(pixels[valid, :2] / pixels[valid, 2:3]).astype(np.int64)
    col, row = coords.T
    inside = ((row >= 0) & (row < shape[0]) & (col >= 0) & (col < shape[1])
              & valid)
    return inside, row[inside], col[inside]


def rate_initial_view(view, center, camera, observed, mask, tolerance):
    offset = center - view.center
    points = view.visible_camera + offset
    inside, row, col = project_integer(points, camera, mask.shape)
    visible_depth = observed[row, col]
    usable = (visible_depth > 0) & mask[row, col]
    if np.count_nonzero(usable) >= 8:
        residual = visible_depth[usable] - points[inside, 2][usable]
        correction = np.clip(np.median(residual), -tolerance, tolerance)
        offset[2] += correction
        points = view.visible_camera + offset
        inside, row, col = project_integer(points, camera, mask.shape)
        visible_depth = observed[row, col]
    delta = points[inside, 2] - visible_depth
    valid = visible_depth > 0
    difference = np.abs(delta)
    close_on_mask = valid & mask[row, col] & (difference <= tolerance)
    support = np.sum(1 - 0.5 * difference[close_on_mask] / tolerance)
    violations = np.count_nonzero(valid & (delta < -tolerance))
    return (support - 0.65 * violations) / np.sqrt(len(view.visible_camera)), offset


class ViewRegistrar:
    def __init__(self, mesh_path, voxel_mm=4.0, seed=42, *, directions=42, rolls=6):
        if voxel_mm <= 0:
            raise ValueError("voxel size must be positive")
        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
        if mesh.is_empty() or not mesh.has_triangles():
            raise ValueError(f"invalid triangle mesh: {mesh_path}")
        self.voxel_mm = voxel_mm
        o3d.utility.random.seed(seed)
        dense = mesh.sample_points_uniformly(30000)
        self.dense_points = np.asarray(dense.points).copy()
        self.dense_cloud = dense
        sparse = np.asarray(dense.voxel_down_sample(voxel_mm * 0.70).points)
        self.size_mm = float(np.linalg.norm(np.ptp(sparse, axis=0)))
        self.views = []
        for rotation in view_rotations(directions, rolls):
            visible = front_surface(sparse @ rotation.T, voxel_mm * 0.85)
            self.views.append(View(rotation, visible, np.median(visible, axis=0)))

    def estimate(self, camera, depth, mask, attempts=4, seed=42, geometry=None):
        if attempts < 1:
            raise ValueError("at least one registration attempt is required")
        raw = camera.backproject(depth, mask) if geometry is None else geometry.backproject(camera, depth, mask)
        if len(raw) < 30:
            raise ValueError("too few valid visible depth points")
        center = np.median(raw, axis=0)
        selected = np.linalg.norm(raw - center, axis=1) <= self.size_mm * 0.8
        target = cloud(raw[selected]).voxel_down_sample(self.voxel_mm)
        if len(target.points) < 12:
            raise ValueError("too few points after mask depth filtering")
        target.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(self.voxel_mm * 3, 45))
        observed = np.asarray(depth, dtype=np.float64) * camera.depth_scale
        tolerance = max(self.voxel_mm * 3, 0.09 * self.size_mm)
        ranked = [(score, offset, view) for view in self.views
                  for score, offset in [rate_initial_view(view, center, camera, observed, mask, tolerance)]]
        ranked.sort(key=lambda row: row[0], reverse=True)

        scorer = visible_depth_score if geometry is None else geometry.visible_score
        search = reg.ICPConvergenceCriteria(max_iteration=35)
        candidates = []
        for _, offset, view in ranked[:max(1, 3 * attempts)]:
            coarse = np.eye(4)
            coarse[:3, :3] = view.rotation
            coarse[:3, 3] = offset
            source = cloud(view.visible_camera @ view.rotation)
            initial = reg.registration_icp(
                source, target, tolerance * 1.6, coarse,
                reg.TransformationEstimationPointToPlane(reg.TukeyLoss(tolerance)), search,
            )
            if initial.fitness <= 0:
                continue
            refinement = reg.registration_icp(
                source, target, self.voxel_mm * 2, initial.transformation,
                reg.TransformationEstimationPointToPlane(reg.TukeyLoss(self.voxel_mm * 2)), search,
            )
            if refinement.fitness <= 0:
                continue
            final = refinement.transformation
            score = scorer(self.dense_points, final, camera, depth, mask, self.voxel_mm * 1.5)
            candidates.append(Candidate(coarse, final, refinement.fitness, score))
        if not candidates:
            raise ValueError("no valid view registration candidate")
        return candidates



def visible_model_matches(points, camera, depth, mask, tolerance_mm):
    """Select the nearest model sample at each target pixel with depth support."""
    inside, row, col = project_integer(points, camera, depth.shape)
    if not row.size:
        return np.empty(0, dtype=np.int64)
    indices = np.flatnonzero(inside)
    pixels = row * depth.shape[1] + col
    order = np.lexsort((points[indices, 2], pixels))
    front = order[np.r_[True, np.diff(pixels[order]) != 0]]
    row, col, indices = row[front], col[front], indices[front]
    observed = depth[row, col] * camera.depth_scale
    support = (observed > 0) & mask[row, col] & (np.abs(observed - points[indices, 2]) < tolerance_mm)
    return indices[support]


def reverse_icp_refinement(measured, surface, model_to_camera, voxel_mm):
    result = reg.registration_icp(
        measured, surface, voxel_mm * 3, np.linalg.inv(model_to_camera),
        reg.TransformationEstimationPointToPlane(reg.TukeyLoss(voxel_mm * 2.5)),
        reg.ICPConvergenceCriteria(max_iteration=30),
    )
    if result.fitness <= 0:
        return None
    return np.linalg.inv(result.transformation), result.fitness


class OcclusionViewRegistrar(ViewRegistrar):
    """Use finer CAD views, then fit the measured partial surface to visible CAD."""

    comparable_icp_fitness = False

    def __init__(self, mesh_path, voxel_mm=4.0, seed=42):
        super().__init__(mesh_path, voxel_mm, seed, directions=72, rolls=10)
        model = self.dense_cloud.voxel_down_sample(voxel_mm * 0.60)
        model.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(voxel_mm * 2.0, 36))
        self.visible_points = np.asarray(model.points).copy()
        self.visible_normals = np.asarray(model.normals).copy()

    def estimate(self, camera, depth, mask, attempts=4, seed=42, geometry=None):
        candidates = super().estimate(camera, depth, mask, attempts, seed, geometry)
        raw = camera.backproject(depth, mask) if geometry is None else geometry.backproject(camera, depth, mask)
        measured = cloud(raw).voxel_down_sample(self.voxel_mm * 0.75)
        score = visible_depth_score if geometry is None else geometry.visible_score
        refined = []
        for candidate in candidates:
            rotation, origin = candidate.refined[:3, :3], candidate.refined[:3, 3]
            points = self.visible_points @ rotation.T + origin
            supported = visible_model_matches(points, camera, depth, mask, self.voxel_mm * 5)
            if len(supported) < 30:
                refined.append(candidate)
                continue
            surface = cloud(self.visible_points[supported])
            surface.normals = o3d.utility.Vector3dVector(self.visible_normals[supported])
            reverse = reverse_icp_refinement(measured, surface, candidate.refined, self.voxel_mm)
            if reverse is None:
                refined.append(candidate)
                continue
            model_to_camera, fitness = reverse
            depth_score = score(self.dense_points, model_to_camera, camera, depth, mask, self.voxel_mm * 1.5)
            refined.append(Candidate(candidate.coarse, model_to_camera, fitness, depth_score))
        return refined


def registrar_for_method(method):
    from .registration import Registrar

    return {"fpfh": Registrar, "views": ViewRegistrar, "views-occlusion": OcclusionViewRegistrar}[method]
