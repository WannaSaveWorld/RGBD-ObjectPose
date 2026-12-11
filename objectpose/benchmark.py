"""Evaluate registration and optional segmentation on a fixed LM-O target manifest."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .bop import Scene
from .metrics import mssd_mm
from .registration import Registrar
from .view_registration import registrar_for_method

OBJECTS = (1, 5, 8, 10)
STAGES = ("coarse", "icp", "icp_best_fitness", "reranked", "reranked_gated")


def select_targets(manifest, per_object):
    selected = []
    for obj in OBJECTS:
        targets = sorted((row for row in manifest if row["obj_id"] == obj),
                         key=lambda row: (row["scene_id"], row["im_id"]))
        if not targets:
            raise ValueError(f"missing targets for object {obj}")
        if per_object:
            indices = np.linspace(0, len(targets) - 1, min(len(targets), per_object), dtype=int)
            targets = [targets[index] for index in indices]
        selected.extend(targets)
    return sorted(selected, key=lambda row: (row["scene_id"], row["im_id"], row["obj_id"]))


def summarize(rows, stage_names=STAGES):
    stages = {}
    for stage in stage_names:
        predictions = [row["poses"][stage] for row in rows if stage in row["poses"]]
        errors = [item["mssd_mm"] for item in predictions]
        successes = sum(item["success_at_0.1d"] for item in predictions)
        stages[stage] = {
            "estimates": len(predictions),
            "successes_at_0.1d": successes,
            "success_rate_at_0.1d": successes / len(rows) if rows else None,
            "median_mssd_mm_of_estimates": float(np.median(errors)) if errors else None,
        }
    return {"targets": len(rows), "failed": sum(not row["poses"] for row in rows), "stages": stages}


def evaluate(root, per_object, attempts, geometry=None, segmenter=None, registrar_type=Registrar,
             target_manifest=None, models_root=None, min_depth_support=0.0):
    models_root = root if models_root is None else models_root
    model_dir = models_root / "models"
    metadata = json.loads((model_dir / "models_info.json").read_text(encoding="utf-8"))
    manifest = target_manifest
    if manifest is None:
        manifest = root / "test_targets_bop19.json"
        if not manifest.is_file():
            manifest = root / "lmo" / manifest.name
    targets = select_targets(json.loads(manifest.read_text(encoding="utf-8")), per_object)
    scenes, registrars, meshes = {}, {}, {}
    predictions = {}
    rows = []
    comparable_fitness = getattr(registrar_type, "comparable_icp_fitness", True)
    stage_names = STAGES if comparable_fitness else tuple(stage for stage in STAGES if stage != "icp_best_fitness")
    for index, target in enumerate(targets):
        if index % 100 == 0:
            print(f"LM-O targets processed: {index}/{len(targets)}", file=sys.stderr, flush=True)
        scene_id, image_id, obj_id = (target[field] for field in ("scene_id", "im_id", "obj_id"))
        if target["inst_count"] != 1:
            raise ValueError("this LM-O subset expects one instance per object ID")
        if scene_id not in scenes:
            scenes[scene_id] = Scene(root / "test" / f"{scene_id:06}")
        scene = scenes[scene_id]
        camera, depth = scene.depth(image_id)
        indices = [i for i, annotation in enumerate(scene.poses[str(image_id)])
                   if annotation["obj_id"] == obj_id]
        if len(indices) != 1:
            raise ValueError("ground-truth instance does not match target manifest")
        _, truth, mask, info = scene.instance(image_id, indices[0])
        settings = metadata[str(obj_id)]
        if settings.get("symmetries_continuous"):
            raise ValueError("continuous symmetries require explicit sampling")
        symmetries = [np.eye(4)] + [
            np.asarray(flat).reshape(4, 4) for flat in settings.get("symmetries_discrete", [])
        ]
        if obj_id not in registrars:
            mesh_name = f"obj_{obj_id:06}.ply"
            registrars[obj_id] = registrar_type(model_dir / mesh_name)
            meshes[obj_id] = np.asarray(
                o3d.io.read_triangle_mesh(str(models_root / "models_eval" / mesh_name)).vertices
            ).copy()
            if not len(meshes[obj_id]):
                raise ValueError(f"empty evaluation mesh for {obj_id}")
        row = {**target, "visible_fraction": info["visib_fract"], "poses": {}}
        start = time.perf_counter()
        if segmenter is not None:
            key = (scene_id, image_id)
            if key not in predictions:
                predictions[key] = (segmenter.predict_frame(*key) if hasattr(segmenter, "predict_frame")
                                    else segmenter.predict(scene.rgb(image_id)))
                row["segmentation_seconds"] = time.perf_counter() - start
            options = [d for d in predictions[key] if d.object_id == obj_id]
            if not options:
                row["failure"] = "no prediction for target class"
                row["seconds"] = time.perf_counter() - start
                rows.append(row)
                continue
            detection = max(options, key=lambda d: d.confidence)
            row["mask_iou"] = float(np.count_nonzero(detection.mask & mask) /
                                    max(1, np.count_nonzero(detection.mask | mask)))
            row["mask_confidence"] = detection.confidence
            mask = detection.mask
        geometry_start = time.perf_counter()
        try:
            candidates = registrars[obj_id].estimate(camera, depth, mask, attempts, geometry=geometry)
        except ValueError as error:
            row["failure"] = str(error)
        else:
            first = candidates[0]
            best = max(candidates, key=lambda candidate: candidate.depth_score)
            row["depth_score"] = best.depth_score
            poses = {"coarse": first.coarse, "icp": first.refined, "reranked": best.refined}
            if comparable_fitness:
                poses["icp_best_fitness"] = max(candidates, key=lambda item: item.fitness).refined
            if best.depth_score > min_depth_support:
                poses["reranked_gated"] = best.refined
            for stage, pose in poses.items():
                error = mssd_mm(meshes[obj_id], pose, truth, symmetries)
                row["poses"][stage] = {
                    "mssd_mm": error,
                    "success_at_0.1d": error <= 0.1 * settings["diameter"],
                    "translation_error_mm": float(np.linalg.norm(pose[:3, 3] - truth[:3, 3])),
                    "T_model_to_camera_mm": pose.tolist(),
                }
        row["geometry_seconds"] = time.perf_counter() - geometry_start
        row["seconds"] = time.perf_counter() - start
        rows.append(row)
    print(f"LM-O targets processed: {len(rows)}/{len(targets)}", file=sys.stderr, flush=True)
    result = {
        "input_mask": "ground_truth_visible" if segmenter is None else "predicted_top_confidence_per_class",
        "geometry_backend": "numpy" if geometry is None else "cpp",
        "attempts": attempts,
        "registration_method": registrar_type.__name__,
        "minimum_depth_support": min_depth_support,
        "open3d_version": o3d.__version__,
        "target_manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "paired_stage_policy": ("first depth-ranked view with successful partial ICP"
                                if registrar_type is not Registrar
                                else "first hypothesis with positive coarse and ICP fitness"),
        "selection": {"source": manifest.name, "samples_per_object": per_object, "object_ids": OBJECTS},
        "overall": summarize(rows, stage_names),
        "by_object": {obj: summarize([r for r in rows if r["obj_id"] == obj], stage_names) for obj in OBJECTS},
        "by_visibility": {
            "below_0.6": summarize([r for r in rows if r["visible_fraction"] < 0.6], stage_names),
            "at_least_0.6": summarize([r for r in rows if r["visible_fraction"] >= 0.6], stage_names),
        },
        "frames": rows,
    }
    if segmenter is not None:
        recognized = [r for r in rows if "mask_iou" in r]
        result["segmentation"] = {
            "class_candidates": len(recognized),
            "targets_with_mask_iou_at_least_0.5": sum(r["mask_iou"] >= 0.5 for r in recognized),
            "class_candidates_below_mask_iou_0.5": sum(r["mask_iou"] < 0.5 for r in recognized),
            "target_mask_recall_at_0.5": sum(r["mask_iou"] >= 0.5 for r in recognized) / len(rows),
            "frame_forward_count": len(predictions),
            "forward_median_ms": float(np.median([
                1000 * row["segmentation_seconds"] for row in rows if "segmentation_seconds" in row
            ])),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--per-object", type=int, default=12, help="0 evaluates all listed targets")
    parser.add_argument("--attempts", type=int, default=4)
    parser.add_argument("--native-library", type=Path)
    segmentation = parser.add_mutually_exclusive_group()
    segmentation.add_argument("--segmenter", type=Path)
    segmentation.add_argument("--bop-detections", type=Path)
    segmentation.add_argument("--reference-bank", type=Path)
    parser.add_argument("--target-manifest", type=Path)
    parser.add_argument("--models-root", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--registration", choices=("fpfh", "views", "views-occlusion"), default="fpfh")
    parser.add_argument("--multiscale", action="store_true", help="use 1024 and 640 FastSAM with a reference bank")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--min-depth-support", type=float, default=0.0)
    args = parser.parse_args()
    if args.multiscale and args.reference_bank is None:
        parser.error("--multiscale requires --reference-bank")
    if (args.per_object < 0 or args.attempts < 1 or
            not 0 <= args.min_depth_support <= 1 or
            (args.confidence is not None and not 0 <= args.confidence <= 1)):
        parser.error("invalid count or confidence threshold")
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    geometry = None
    if args.native_library:
        from .native import NativeGeometry
        geometry = NativeGeometry(args.native_library)
    segmenter = None
    model_confidence = 0.20 if args.confidence is None else args.confidence
    if args.segmenter:
        from .segmentation import Segmenter
        segmenter = Segmenter(args.segmenter, args.device, confidence=model_confidence)
    if args.bop_detections:
        from .bop_detections import BopDetections
        segmenter = BopDetections(args.bop_detections, model_confidence)
    if args.reference_bank is not None:
        from .reference_masks import ReferenceSegmenter
        segmenter = ReferenceSegmenter(args.reference_bank, device=args.device, confidence=args.confidence,
                                       multiscale=args.multiscale)
    registrar_type = registrar_for_method(args.registration)
    result = evaluate(args.root, args.per_object, args.attempts, geometry, segmenter, registrar_type,
                      args.target_manifest, args.models_root, args.min_depth_support)
    if args.segmenter is not None:
        with args.segmenter.open("rb") as checkpoint:
            result["segmentation"].update({
                "weights_sha256": hashlib.file_digest(checkpoint, "sha256").hexdigest(),
                "image_size": segmenter.size,
                "confidence_threshold": segmenter.confidence,
                "device": segmenter.device,
            })
    if args.bop_detections:
        with args.bop_detections.open("rb") as detections:
            result["segmentation"].update({
                "source": "external_bop_detections",
                "detections_sha256": hashlib.file_digest(detections, "sha256").hexdigest(),
                "confidence_threshold": segmenter.confidence,
            })
    if args.reference_bank:
        with args.reference_bank.open("rb") as bank:
            result["segmentation"].update({
                "source": "live_fastsam_dinov2",
                "reference_bank_sha256": hashlib.file_digest(bank, "sha256").hexdigest(),
                "reference_bank_metadata": segmenter.bank_metadata,
                "fastsam_weights_sha256": segmenter.detector_sha256,
                "fastsam_proposal_sizes": [segmenter.size, 640] if segmenter.multiscale else [segmenter.size],
                "confidence_threshold": segmenter.confidence,
                "image_size": segmenter.size,
                "device": segmenter.device,
            })
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))


if __name__ == "__main__":
    main()
