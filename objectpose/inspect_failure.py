"""Create an annotated overlay for a selected benchmark record."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from .bop import Scene
from .infer import overlay_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--stage", default="reranked")
    parser.add_argument("--image", type=int)
    parser.add_argument("--object", type=int)
    args = parser.parse_args()
    rows = json.loads(args.report.read_text(encoding="utf-8"))["frames"]
    selected = [r for r in rows if args.stage in r["poses"]
                and (args.image is None or args.image == r["im_id"])
                and (args.object is None or args.object == r["obj_id"])]
    if not selected:
        raise ValueError("no matching prediction")
    row = max(selected, key=lambda item: item["poses"][args.stage]["mssd_mm"])
    scene = Scene(args.root / "test" / f"{row['scene_id']:06}")
    image_id, obj = row["im_id"], row["obj_id"]
    index = next(i for i, instance in enumerate(scene.poses[str(image_id)]) if instance["obj_id"] == obj)
    _, truth, mask, _ = scene.instance(image_id, index)
    camera, _ = scene.depth(image_id)
    rgb = scene.rgb(image_id)
    vertices = np.asarray(o3d.io.read_triangle_mesh(str(args.root / "models" / f"obj_{obj:06}.ply")).vertices)
    poses = (truth, np.asarray(row["poses"][args.stage]["T_model_to_camera_mm"]))
    panels = []
    for tag, pose in zip(("Ground truth", args.stage), poses, strict=True):
        panel = rgb.copy()
        panel[mask] = np.rint(.7 * panel[mask] + .3 * np.array([0, 195, 40])).astype(np.uint8)
        overlay_box(panel, vertices, pose, camera)
        cv2.putText(panel, tag, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, .7, (20, 230, 255), 2)
        panels.append(panel)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ok, image = cv2.imencode(".png", np.concatenate(panels, axis=1))
    if not ok:
        raise OSError("could not encode overlay")
    args.output.write_bytes(image.tobytes())
    print(f"scene {row['scene_id']}, frame {image_id}, object {obj}, "
          f"MSSD {row['poses'][args.stage]['mssd_mm']:.1f} mm")


if __name__ == "__main__":
    main()
