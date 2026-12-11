"""Estimate RGB-D poses from predicted or supplied masks without reading pose labels."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .bop import read_image
from .camera import Camera
from .metrics import transform_points
from .registration import cloud
from .view_registration import registrar_for_method
from .segmentation import Segmenter
from .training import CLASS_NAMES


def overlay_box(canvas, points, pose, camera):
    corners = np.array(list(itertools.product(*zip(points.min(axis=0), points.max(axis=0)))))
    corners_camera = transform_points(corners, pose)
    if (corners_camera[:, 2] <= 0).any():
        return
    pixels = np.rint(camera.project(corners_camera)).astype(int)
    for i in range(8):
        for bit in (1, 2, 4):
            j = i ^ bit
            if i < j:
                cv2.line(canvas, tuple(pixels[i]), tuple(pixels[j]), (20, 230, 255), 2, cv2.LINE_AA)


def top_per_class(detections):
    top = {}
    for detection in detections:
        current = top.get(detection.object_id)
        if current is None or detection.confidence > current.confidence:
            top[detection.object_id] = detection
    return top.values()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgb", type=Path, required=True)
    parser.add_argument("--depth", type=Path, required=True)
    parser.add_argument("--camera", type=Path, required=True)
    parser.add_argument("--image-id", type=int, required=True)
    parser.add_argument("--models", type=Path, required=True)
    input_mask = parser.add_mutually_exclusive_group(required=True)
    input_mask.add_argument("--weights", type=Path, help="segmentation checkpoint or ONNX file")
    input_mask.add_argument("--reference-bank", type=Path, help="independent DINOv2 reference bank")
    input_mask.add_argument("--mask", type=Path, help="binary instance mask aligned with the depth image")
    parser.add_argument("--object-id", type=int, choices=CLASS_NAMES, help="CAD object ID for --mask")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--native-library", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--registration", choices=("fpfh", "views", "views-occlusion"), default="fpfh")
    parser.add_argument("--multiscale", action="store_true", help="use 1024 and 640 FastSAM with a reference bank")
    parser.add_argument("--confidence", type=float)
    parser.add_argument("--fallback-weights", type=Path, help="optional YOLO checkpoint for missing reference poses")
    parser.add_argument("--fallback-device", default="cpu")
    parser.add_argument("--fallback-confidence", type=float, default=0.005)
    parser.add_argument("--fallback-depth-support", type=float, default=0.40)
    parser.add_argument("--min-depth-support", type=float, default=0.0)
    args = parser.parse_args()
    if (args.multiscale or args.fallback_weights) and args.reference_bank is None:
        parser.error("--multiscale and --fallback-weights require --reference-bank")
    if (not 0 <= args.min_depth_support <= 1 or
            not 0 <= args.fallback_confidence <= 1 or
            not 0 <= args.fallback_depth_support <= 1 or
            (args.confidence is not None and not 0 <= args.confidence <= 1)):
        parser.error("thresholds must be between 0 and 1")
    if (args.mask is None) != (args.object_id is None):
        parser.error("--mask and --object-id must be supplied together")
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    camera = Camera.from_bop(json.loads(args.camera.read_text(encoding="utf-8"))[str(args.image_id)])
    image = read_image(args.rgb, cv2.IMREAD_COLOR)
    depth = read_image(args.depth, cv2.IMREAD_UNCHANGED)
    if depth.dtype != np.uint16 or depth.shape != image.shape[:2]:
        raise ValueError("RGB and 16-bit depth must be pixel-aligned and shape-matched")
    geometry = None
    if args.native_library:
        from .native import NativeGeometry
        geometry = NativeGeometry(args.native_library)
    if args.reference_bank is not None:
        from .reference_masks import ReferenceSegmenter
        segmenter = ReferenceSegmenter(args.reference_bank, device=args.device, confidence=args.confidence,
                                       multiscale=args.multiscale)
        instances = [(d.object_id, d.mask, d.confidence) for d in top_per_class(segmenter.predict(image))]
    elif args.weights is not None:
        confidence = 0.20 if args.confidence is None else args.confidence
        segmenter = Segmenter(args.weights, args.device, confidence=confidence)
        instances = [(d.object_id, d.mask, d.confidence) for d in segmenter.predict(image)]
    else:
        mask = read_image(args.mask, cv2.IMREAD_GRAYSCALE)
        if mask.shape != depth.shape:
            raise ValueError("supplied instance mask must be aligned with depth")
        instances = [(args.object_id, mask != 0, None)]
    canvas = image.copy()
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("choose an empty output directory so results cannot mix with a previous run")
    args.output.mkdir(parents=True, exist_ok=True)
    registrar_type = registrar_for_method(args.registration)
    rows, models = [], {}
    accepted = set()

    def candidate_groups():
        yield "primary", args.min_depth_support, instances
        if args.fallback_weights is not None and accepted != set(CLASS_NAMES):
            fallback = Segmenter(args.fallback_weights, args.fallback_device, confidence=args.fallback_confidence)
            detections = top_per_class(fallback.predict(image))
            yield "yolo_fallback", args.fallback_depth_support, (
                (d.object_id, d.mask, d.confidence) for d in detections
            )

    for source, minimum_support, candidates in candidate_groups():
        for obj, mask, confidence in candidates:
            if source == "yolo_fallback" and obj in accepted:
                continue
            index = len(rows)
            row = {"object_id": obj, "source": source}
            if confidence is not None:
                row["confidence"] = confidence
            if obj not in models:
                models[obj] = registrar_type(args.models / f"obj_{obj:06}.ply")
            registrar = models[obj]
            try:
                pool = registrar.estimate(camera, depth, mask, geometry=geometry)
            except ValueError as error:
                row["failure"] = str(error)
            else:
                best = max(pool, key=lambda candidate: candidate.depth_score)
                row["depth_score"] = best.depth_score
                if best.depth_score <= minimum_support:
                    row["failure"] = "visible-depth support below threshold"
                else:
                    accepted.add(obj)
                    row["T_model_to_camera_mm"] = best.refined.tolist()
                    overlay_box(canvas, registrar.dense_points, best.refined, camera)
                    path = args.output / f"object-{obj:06}-instance-{index:03}.ply"
                    if not o3d.io.write_point_cloud(str(path), cloud(transform_points(registrar.dense_points, best.refined))):
                        raise OSError(f"could not write {path}")
            rows.append(row)
    report = {"image_id": args.image_id,
              "input_mask": "predicted" if args.mask is None else "supplied",
              "detections": rows}
    (args.output / "poses.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    ok, encoded = cv2.imencode(".png", canvas)
    if not ok:
        raise OSError("could not encode pose overlay")
    (args.output / "overlay.png").write_bytes(encoded.tobytes())
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
