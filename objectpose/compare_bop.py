"""Re-score public BOP localization submissions on the project's LM-O subset."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import open3d as o3d

from .benchmark import OBJECTS, select_targets
from .metrics import mssd_mm

THRESHOLDS = tuple(index / 20 for index in range(1, 11))


def target_key(row):
    return int(row["scene_id"]), int(row["im_id"]), int(row["obj_id"])


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def load_top_poses(path):
    result = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = target_key(row)
            confidence = float(row["score"])
            if not np.isfinite(confidence):
                raise ValueError(f"nonfinite confidence for {key}")
            if key[-1] not in OBJECTS or (key in result and confidence <= result[key][0]):
                continue
            pose = np.eye(4)
            pose[:3, :3] = np.asarray(row["R"].split(), dtype=float).reshape(3, 3)
            pose[:3, 3] = np.asarray(row["t"].split(), dtype=float)
            if not np.isfinite(pose).all():
                raise ValueError(f"nonfinite pose for {key}")
            result[key] = confidence, pose
    return {key: pair[1] for key, pair in result.items()}


def evaluate_distances(targets, errors, diameters):
    ratios = np.asarray([errors.get(target_key(row), np.inf) / diameters[row["obj_id"]]
                         for row in targets])
    curve = [float(np.mean(ratios <= threshold)) for threshold in THRESHOLDS] if len(targets) else []
    return {
        "targets": len(targets),
        "returned": int(np.isfinite(ratios).sum()),
        "mssd_at_0.10d_successes": int(np.count_nonzero(ratios <= 0.10)),
        "mssd_at_0.10d_recall": curve[1] if curve else None,
        "mssd_recall_mean_over_subset_thresholds": float(np.mean(curve)) if curve else None,
        "mssd_recall_curve": dict(zip(THRESHOLDS, curve)) if curve else {},
    }


def load_truth(root, targets, metadata):
    geometry, annotations, info, truth = {}, {}, {}, {}
    for item in targets:
        scene, frame, obj = target_key(item)
        if obj not in geometry:
            mesh = o3d.io.read_triangle_mesh(str(root / "models_eval" / f"obj_{obj:06}.ply"))
            vertices = np.asarray(mesh.vertices).copy()
            if not len(vertices) or metadata[str(obj)].get("symmetries_continuous"):
                raise ValueError(f"unsupported model/symmetry for object {obj}")
            symmetries = [np.eye(4)] + [
                np.asarray(pose).reshape(4, 4) for pose in metadata[str(obj)].get("symmetries_discrete", [])
            ]
            geometry[obj] = vertices, symmetries
        if scene not in annotations:
            directory = root / "test" / f"{scene:06}"
            annotations[scene] = json.loads((directory / "scene_gt.json").read_text(encoding="utf-8"))
            info[scene] = json.loads((directory / "scene_gt_info.json").read_text(encoding="utf-8"))
        matches = [(i, entry) for i, entry in enumerate(annotations[scene][str(frame)]) if entry["obj_id"] == obj]
        if len(matches) != 1 or item["inst_count"] != 1:
            raise ValueError("this comparison expects one instance of each target object")
        index, annotation = matches[0]
        pose = np.eye(4)
        pose[:3, :3] = np.asarray(annotation["cam_R_m2c"]).reshape(3, 3)
        pose[:3, 3] = annotation["cam_t_m2c"]
        truth[(scene, frame, obj)] = pose, info[scene][str(frame)][index]["visib_fract"]
    return truth, geometry


def compare(root, inputs, manifest_path):
    targets = select_targets(json.loads(manifest_path.read_text(encoding="utf-8")), 0)
    metadata = json.loads((root / "models/models_info.json").read_text(encoding="utf-8"))
    diameters = {obj: metadata[str(obj)]["diameter"] for obj in OBJECTS}
    truth, geometry = load_truth(root, targets, metadata)
    results = {}
    for name, path in inputs:
        path = Path(path)
        if path.suffix.lower() == ".csv":
            poses = load_top_poses(path)
            errors = {}
            for key, (pose, _) in truth.items():
                if key in poses:
                    vertices, symmetries = geometry[key[-1]]
                    errors[key] = mssd_mm(vertices, poses[key], pose, symmetries)
        else:
            data = json.loads(path.read_text(encoding="utf-8"))
            frames = {target_key(row): row for row in data["frames"]}
            if set(frames) != set(truth) or len(data["frames"]) != len(truth):
                raise ValueError(f"{path} does not contain the same target set")
            errors = {key: row["poses"]["reranked_gated"]["mssd_mm"] for key, row in frames.items()
                      if "reranked_gated" in row["poses"]}
        group = {"all": evaluate_distances(targets, errors, diameters)}
        for label, low in (("below_0.6", True), ("at_least_0.6", False)):
            group[label] = evaluate_distances(
                [row for row in targets if (truth[target_key(row)][1] < 0.6) == low], errors, diameters
            )
        group["by_object"] = {obj: evaluate_distances([row for row in targets if row["obj_id"] == obj],
                                                        errors, diameters) for obj in OBJECTS}
        group["sha256"] = file_hash(path)
        results[name] = group
    return {"target_manifest_sha256": file_hash(manifest_path), "object_ids": OBJECTS,
            "protocol": "Top-confidence 6D localization, project subset, MSSD only",
            "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source", action="append", nargs=2, metavar=("NAME", "CSV_OR_JSON"), required=True)
    args = parser.parse_args()
    manifest = args.root / "test_targets_bop19.json"
    if not manifest.is_file():
        manifest = args.root / "lmo" / manifest.name
    result = compare(args.root, args.source, manifest)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    for name, group in result["results"].items():
        print(name, group["all"]["mssd_at_0.10d_successes"], "/", group["all"]["targets"],
              f"MSSD mean recall {group['all']['mssd_recall_mean_over_subset_thresholds']:.2%}")


if __name__ == "__main__":
    main()
