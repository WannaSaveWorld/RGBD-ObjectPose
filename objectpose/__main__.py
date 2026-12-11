import argparse
import json
import time
from pathlib import Path

import numpy as np
import open3d as o3d

from .bop import Scene
from .registration import Registrar


def main():
    parser = argparse.ArgumentParser(description="LM-O geometry smoke run with a ground-truth visible mask")
    parser.add_argument("scene", type=Path)
    parser.add_argument("models", type=Path)
    parser.add_argument("image", type=int)
    parser.add_argument("instance", type=int)
    parser.add_argument("--attempts", type=int, default=4)
    args = parser.parse_args()
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    scene = Scene(args.scene)
    camera, depth = scene.depth(args.image)
    obj, ground_truth, mask, info = scene.instance(args.image, args.instance)
    registrar = Registrar(args.models / f"obj_{obj:06}.ply")
    start = time.perf_counter()
    candidates = registrar.estimate(camera, depth, mask, args.attempts)
    first = candidates[0]
    best = max(candidates, key=lambda pose: pose.depth_score)
    report = {
        "input_mask": "ground_truth_visible",
        "object_id": obj,
        "visible_fraction": info["visib_fract"],
        "camera_K": camera.K.tolist(),
        "depth_scale": camera.depth_scale,
        "candidates": len(candidates),
        "elapsed_seconds": time.perf_counter() - start,
    }
    for name, transform in [("coarse", first.coarse), ("icp", first.refined), ("reranked", best.refined)]:
        report[name] = {
            "T_model_to_camera_mm": transform.tolist(),
            "translation_error_mm": float(np.linalg.norm(transform[:3, 3] - ground_truth[:3, 3])),
        }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
