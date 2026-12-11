"""Prepare LM real images and copy-paste composites for LM-O segmentation."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import yaml

from .bop import Scene, read_image
from .training import CLASS_NAMES, polygon_label


def read_selection(path):
    selection = json.loads(path.read_text(encoding="utf-8"))
    for key, partitions in selection.items():
        scene_id = int(key)
        if scene_id not in CLASS_NAMES:
            raise ValueError(f"scene {scene_id} is outside the independent LM scene set")
        frames = [{row[0] for row in partitions[split]} for split in ("train", "val")]
        if not all(frames) or frames[0] & frames[1]:
            raise ValueError(f"scene {scene_id} must have disjoint, nonempty frame splits")
    if set(map(int, selection)) != set(CLASS_NAMES):
        raise ValueError("selection must cover all four LM source scenes")
    return selection


def paste_instance(canvas, instances, rgb, mask, cls, x, y):
    """Paste one foreground and subtract that exact footprint from older labels."""
    height, width = mask.shape
    footprint = np.zeros(canvas.shape[:2], dtype=bool)
    footprint[y:y + height, x:x + width] = mask
    canvas[y:y + height, x:x + width][mask] = rgb[mask]
    for _, existing in instances:
        existing[footprint] = False
    instances.append((cls, footprint))


def load_samples(root, selection):
    splits = {"train": [], "val": []}
    for cls, obj in enumerate(CLASS_NAMES):
        scene = Scene(root / "test" / f"{obj:06}")
        for split, frames in selection[str(obj)].items():
            for image_id, index in frames:
                annotation = scene.poses[str(image_id)][index]
                if annotation["obj_id"] != obj:
                    raise ValueError(f"unexpected object in LM scene {obj}, frame {image_id}")
                image = scene.rgb(image_id)
                path = scene.path / "mask_visib" / f"{image_id:06}_{index:06}.png"
                mask = read_image(path, cv2.IMREAD_GRAYSCALE) > 0
                if not mask.any() or mask.shape != image.shape[:2]:
                    raise ValueError(f"empty or misaligned mask {path}")
                splits[split].append((cls, image_id, image, mask))
    return splits


def encode_instances(instances, min_iou=None):
    labels = []
    for cls, mask in instances:
        label = polygon_label(mask.astype(np.uint8), cls)
        if not label:
            if min_iou is not None and np.count_nonzero(mask) >= 32:
                return None
            continue
        if min_iou is not None:
            width_height = np.array(mask.shape[::-1])
            vertices = np.fromstring(label, sep=" ")[1:].reshape(-1, 2)
            vertices = np.rint(vertices * width_height).astype(np.int32)
            rendered = np.zeros(mask.shape, dtype=np.uint8)
            cv2.fillPoly(rendered, [vertices], 1)
            overlap = np.count_nonzero(mask & rendered)
            union = np.count_nonzero(mask | rendered)
            if overlap / union < min_iou:
                return None
        labels.append(label)
    return labels


def write_sample(destination, split, name, image, labels):
    if not labels:
        raise ValueError(f"no valid polygon for {name}")
    ok, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise ValueError(f"could not encode {name}")
    (destination / "images" / split / (name + ".jpg")).write_bytes(encoded.tobytes())
    (destination / "labels" / split / (name + ".txt")).write_text(
        "\n".join(labels) + "\n", encoding="utf-8"
    )


def make_dataset(root, destination, composites, selection_path):
    selection = read_selection(selection_path)
    splits = load_samples(root, selection)
    rng = np.random.default_rng(42)
    destination = destination.resolve()
    for split, samples in splits.items():
        for folder in ("images", "labels"):
            (destination / folder / split).mkdir(parents=True, exist_ok=True)
        for cls, image_id, image, mask in samples:
            labels = encode_instances([(cls, mask)])
            write_sample(destination, split, f"{cls}_{image_id:06}", image, labels)
    train = splits["train"]
    image_index = 0
    for _ in range(composites * 6):
        if image_index == composites:
            break
        cls, _, background, original = train[rng.integers(len(train))]
        canvas = background.copy()
        instances = [(cls, original.copy())]
        height, width = canvas.shape[:2]
        for _ in range(int(rng.integers(1, 5))):
            cls, _, foreground, mask = train[rng.integers(len(train))]
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            scale = rng.uniform(0.55, 1.15)
            size = (max(1, round(w * scale)), max(1, round(h * scale)))
            if size[0] > width or size[1] > height:
                continue
            patch = cv2.resize(foreground[y:y+h, x:x+w], size)
            opaque = cv2.resize(mask[y:y+h, x:x+w].astype(np.uint8), size,
                                interpolation=cv2.INTER_NEAREST) > 0
            left = int(rng.integers(0, width - size[0] + 1))
            top = int(rng.integers(0, height - size[1] + 1))
            paste_instance(canvas, instances, patch, opaque, cls, left, top)
        labels = encode_instances(instances, min_iou=0.90)
        if labels:
            write_sample(destination, "train", f"paste_{image_index:06}", canvas, labels)
            image_index += 1
    if image_index != composites:
        raise ValueError(f"only {image_index} of {composites} composites passed polygon validation")
    config = {"path": destination.as_posix(), "train": "images/train", "val": "images/val",
              "names": list(CLASS_NAMES.values())}
    (destination / "dataset.yaml").write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    (destination / "selection.json").write_text(json.dumps(selection, indent=2) + "\n", encoding="utf-8")
    print({"train_original": len(train), "train_copy_paste": composites, "val_original": len(splits["val"])})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--composites", type=int, default=520)
    parser.add_argument("--selection", type=Path, help="path to the fixed LM frame split")
    args = parser.parse_args()
    if args.destination.exists() or args.composites < 0:
        parser.error("provide a new destination and a nonnegative composite count")
    make_dataset(args.root, args.destination, args.composites,
                 args.selection or args.root / "selection.json")


if __name__ == "__main__":
    main()
