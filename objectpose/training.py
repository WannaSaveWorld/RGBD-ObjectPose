"""Convert the official synthetic LM-O archive into YOLO instance polygons."""

import argparse
import json
from pathlib import Path, PurePosixPath
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

CLASS_NAMES = {1: "ape", 5: "can", 8: "driller", 10: "eggbox"}


def polygon_label(mask, class_index):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if cv2.contourArea(contour) < 32:
        return None
    points = cv2.approxPolyDP(contour, 0.7, True).reshape(-1, 2)
    if len(points) < 3:
        return None
    points = points / np.array([mask.shape[1], mask.shape[0]])
    return str(class_index) + " " + " ".join(f"{x:.6f}" for x in points.ravel())


def augment_render(image, mask, rng):
    """Composite renders on procedural texture, with scale and position variations."""
    height, width = mask.shape
    x, y, w, h = cv2.boundingRect(mask)
    if not w or not h:
        return image, mask
    scale = float(rng.uniform(0.60, 1.14))
    angle = float(rng.uniform(-12, 12))
    center = np.array([x + w / 2, y + h / 2])
    new_center = rng.uniform([width * .22, height * .22], [width * .78, height * .78])
    warp = cv2.getRotationMatrix2D(tuple(center), angle, scale)
    warp[:, 2] += new_center - center
    foreground = cv2.warpAffine(image, warp, (width, height))
    visible = cv2.warpAffine(mask, warp, (width, height), flags=cv2.INTER_NEAREST)

    low_frequency = rng.integers(25, 180, (7, 9, 3), dtype=np.uint8)
    background = cv2.resize(low_frequency, (width, height), interpolation=cv2.INTER_CUBIC)
    for _ in range(5):
        xy = rng.integers([0, 0], [width, height])
        end = np.minimum(xy + rng.integers([12, 12], [width // 2, height // 2]), [width, height])
        color = tuple(map(int, rng.integers(25, 215, size=3)))
        cv2.rectangle(background, tuple(xy), tuple(end), color, -1)
    noise = rng.normal(0, 3, (height, width, 1))
    background = np.clip(background.astype(float) + noise, 0, 255).astype(np.uint8)
    background[visible > 0] = foreground[visible > 0]
    return background, visible


def convert(archive, destination, per_class, seed):
    destination = destination.resolve()
    rng = np.random.default_rng(seed)
    records = []
    with ZipFile(archive) as source:
        members = set(source.namelist())
        annotations = {}
        grouped = {object_id: [] for object_id in CLASS_NAMES}
        for member in sorted(members):
            if not member.endswith("/scene_gt.json"):
                continue
            scene = str(PurePosixPath(member).parent)
            labels = json.loads(source.read(member))
            annotations[scene] = labels
            for image, objects in labels.items():
                for index, label in enumerate(objects):
                    object_id = label["obj_id"]
                    if object_id not in grouped:
                        continue
                    key = f"{int(image):06}"
                    image_path = next((f"{scene}/rgb/{key}.{suffix}" for suffix in ("png", "jpg")
                                       if f"{scene}/rgb/{key}.{suffix}" in members), None)
                    mask_path = next((f"{scene}/{folder}/{key}_{index:06}.png"
                                      for folder in ("mask_visib", "mask")
                                      if f"{scene}/{folder}/{key}_{index:06}.png" in members), None)
                    if image_path and mask_path:
                        grouped[object_id].append((scene, int(image), image_path, mask_path))
        for cls, (obj, examples) in enumerate(grouped.items()):
            if len(examples) < 20:
                raise ValueError(f"only {len(examples)} usable rendered images for object {obj}")
            # The isolated-object archive has one scene per object. Reserve a contiguous
            # view-index block rather than alternating near-identical neighboring renders.
            examples.sort()
            cut = int(len(examples) * 0.8)
            partitions = {"train": examples[:cut], "val": examples[cut:]}
            for split, population in partitions.items():
                count = min(len(population), per_class if split == "train" else max(1, per_class // 5))
                chosen = sorted(rng.choice(len(population), size=count, replace=False))
                for offset in chosen:
                    scene, image_id, image_path, mask_path = population[offset]
                    if len(annotations[scene][str(image_id)]) != 1:
                        raise ValueError("the isolated-render converter expects a single instance in each frame")
                    pixels = source.read(image_path)
                    image = cv2.imdecode(np.frombuffer(pixels, dtype=np.uint8), cv2.IMREAD_COLOR)
                    mask = cv2.imdecode(np.frombuffer(source.read(mask_path), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
                    if image is None or mask is None or image.shape[:2] != mask.shape:
                        raise ValueError(f"invalid image or mask at {image_path}")
                    image, mask = augment_render(image, mask, rng)
                    label = polygon_label(mask, cls)
                    if label is None:
                        continue
                    name = f"{obj:02}_{image_id:06}"
                    relative_image = Path("images") / split / (name + ".jpg")
                    label_path = destination / "labels" / split / (name + ".txt")
                    label_path.parent.mkdir(parents=True, exist_ok=True)
                    (destination / relative_image).parent.mkdir(parents=True, exist_ok=True)
                    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 93])
                    if not ok:
                        raise ValueError(f"could not encode rendered image {image_path}")
                    (destination / relative_image).write_bytes(encoded.tobytes())
                    label_path.write_text(label + "\n", encoding="utf-8")
                    records.append({"split": split, "object_id": obj, "source": image_path, "label": mask_path})
    config = {"path": destination.as_posix(), "train": "images/train", "val": "images/val",
              "names": list(CLASS_NAMES.values())}
    (destination / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (destination / "manifest.json").write_text(json.dumps(records, indent=2), encoding="utf-8")
    print({split: sum(row["split"] == split for row in records) for split in ("train", "val")})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--per-class", type=int, default=480)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("choose a new destination so older labels cannot contaminate this split")
    if args.per_class <= 0:
        parser.error("--per-class must be positive")
    convert(args.archive, args.destination, args.per_class, seed=42)


if __name__ == "__main__":
    main()
