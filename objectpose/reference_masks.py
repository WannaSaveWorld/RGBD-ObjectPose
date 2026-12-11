"""Label FastSAM masks using DINOv2 descriptors from independent reference views."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .bop import Scene
from .mixed_training import read_selection
from .segmentation import Detection
from .training import CLASS_NAMES

FASTSAM_WEIGHTS = Path("data/archives/FastSAM-s.pt")
DINO_WEIGHTS = Path("data/archives/dinov2-vits14.safetensors")
DINO_CONFIG = Path("data/archives/dinov2-vits14-config.json")
REFERENCE_SIZE = 224
CROP_SCHEMA = "masked-rgb-letterbox224-imagenet-cls-v1"


def file_sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def encoder_identity(weights, config):
    return {"weights_sha256": file_sha256(weights),
            "config_sha256": file_sha256(config),
            "crop_schema": CROP_SCHEMA}


def check_bank_encoder(metadata, identity):
    if metadata.get("encoder") != identity:
        raise ValueError("reference bank encoder or crop preprocessing differs from this runtime")


def masked_crop(image, mask, size=REFERENCE_SIZE):
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    if not width or not height:
        raise ValueError("cannot describe an empty mask")
    rgb = image[y:y + height, x:x + width, ::-1].copy()
    rgb[~mask[y:y + height, x:x + width]] = 0
    scale = size / max(width, height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    crop = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    padded = np.zeros((size, size, 3), dtype=np.uint8)
    left, top = (size - w) // 2, (size - h) // 2
    padded[top:top + h, left:left + w] = crop
    return padded


def class_scores(descriptors, references, object_ids):
    similarities = descriptors @ references.T
    classes = np.unique(object_ids)
    result = []
    for object_id in classes:
        scores = similarities[:, object_ids == object_id]
        count = min(5, scores.shape[1])
        best = np.partition(scores, -count, axis=1)[:, -count:]
        result.append(best.mean(axis=1))
    return classes, np.stack(result, axis=1)


def suppress_overlapping_masks(detections, threshold):
    """Keep the highest-scoring shape among overlapping same-class masks."""
    by_class = {}
    retained = []
    for detection in sorted(detections, key=lambda candidate: candidate.confidence, reverse=True):
        area = np.count_nonzero(detection.mask)
        peers = by_class.setdefault(detection.object_id, [])
        for existing, existing_area in peers:
            if min(area, existing_area) < threshold * max(area, existing_area):
                continue
            overlap = np.count_nonzero(detection.mask & existing.mask)
            if overlap > threshold * (area + existing_area - overlap):
                break
        else:
            peers.append((detection, area))
            retained.append(detection)
    return retained


def reference_entries(root, split, partition="train"):
    for key in sorted(split, key=int):
        object_id = int(key)
        scene = root / "test" / f"{object_id:06}"
        for image_id, index in split[key][partition]:
            yield object_id, scene, image_id, index


def _device(device):
    import torch

    if device == "auto":
        return "cuda:0" if torch.cuda.is_available() else "cpu"
    return f"cuda:{device}" if str(device).isdigit() else str(device)


class _Dino:
    def __init__(self, weights, config, device):
        import torch
        from safetensors.torch import load_file
        from transformers import Dinov2Config, Dinov2Model

        self.torch = torch
        self.device = _device(device)
        self.model = Dinov2Model(Dinov2Config.from_json_file(str(config)))
        self.model.load_state_dict(load_file(str(weights)))
        self.model.eval().to(self.device)
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        self.model.to(dtype=self.dtype)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]

    def embed(self, crops, batch_size=24):
        torch = self.torch
        embeddings = []
        with torch.inference_mode():
            for start in range(0, len(crops), batch_size):
                batch = np.stack(crops[start:start + batch_size])
                pixels = torch.from_numpy(batch).to(self.device).permute(0, 3, 1, 2)
                pixels = (pixels.float().div(255) - self.mean) / self.std
                output = self.model(pixel_values=pixels.to(self.dtype)).last_hidden_state
                descriptors = torch.nn.functional.normalize(output[:, 0].float(), dim=1)
                embeddings.append(descriptors.cpu().numpy())
        return np.concatenate(embeddings)


def build_reference_bank(root, split_path, output, dino_weights=DINO_WEIGHTS,
                         dino_config=DINO_CONFIG, device="auto"):
    split = read_selection(Path(split_path))
    extractor = _Dino(dino_weights, dino_config, device)
    scenes = {}
    ids, crops = [], []
    source_digest = hashlib.sha256()
    for expected_id, scene_path, image_id, index in reference_entries(Path(root), split):
        if scene_path not in scenes:
            scenes[scene_path] = Scene(scene_path)
        scene = scenes[scene_path]
        object_id, _, mask, _ = scene.instance(image_id, index)
        if object_id != expected_id:
            raise ValueError(f"unexpected class {object_id} in {scene_path}, frame {image_id}")
        image = scene.rgb(image_id)
        if not mask.any() or mask.shape != image.shape[:2]:
            raise ValueError(f"empty or misaligned reference mask in {scene_path}, frame {image_id}")
        ids.append(object_id)
        crops.append(masked_crop(image, mask))
        entry = np.asarray([object_id, image_id, index, *mask.shape], dtype="<u8")
        source_digest.update(entry.tobytes())
        source_digest.update(image.tobytes())
        source_digest.update(mask.tobytes())
    descriptors = extractor.embed(crops)
    metadata = {
        "encoder": encoder_identity(dino_weights, dino_config),
        "selection_sha256": file_sha256(split_path),
        "reference_rgb_masks_sha256": source_digest.hexdigest(),
        "source_scene_ids": sorted(set(ids)),
        "partition": "train",
        "reference_count": len(ids),
    }
    output = Path(output)
    temporary = output.with_suffix(output.suffix + ".part")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, object_ids=np.asarray(ids), descriptors=descriptors,
                            metadata=json.dumps(metadata, sort_keys=True))
    temporary.replace(output)
    return len(ids)


class ReferenceSegmenter:
    """Recognize objects by matching masks against independent reference images."""

    def __init__(self, bank_path, fastsam_weights=FASTSAM_WEIGHTS, dino_weights=DINO_WEIGHTS,
                 dino_config=DINO_CONFIG, device="auto", confidence=None, size=1024,
                 multiscale=False):
        from ultralytics import FastSAM

        if not Path(fastsam_weights).is_file():
            raise FileNotFoundError(fastsam_weights)
        self.model = FastSAM(str(fastsam_weights))
        self.device = _device(device)
        self.size = size
        self.multiscale = multiscale
        self.confidence = 0.65 if confidence is None else confidence
        self.detector_sha256 = file_sha256(fastsam_weights)
        identity = encoder_identity(dino_weights, dino_config)
        self.extractor = _Dino(dino_weights, dino_config, self.device)
        with np.load(bank_path, allow_pickle=False) as bank:
            if "metadata" not in bank.files:
                raise ValueError("reference bank has no encoder provenance; rebuild it with the current CLI")
            self.bank_metadata = json.loads(bank["metadata"].item())
            check_bank_encoder(self.bank_metadata, identity)
            source_hash = self.bank_metadata.get("reference_rgb_masks_sha256")
            if not source_hash or source_hash == hashlib.sha256().hexdigest():
                raise ValueError("reference bank has no source image fingerprint; rebuild it")
            self.object_ids = bank["object_ids"]
            self.descriptors = bank["descriptors"]
        if (self.object_ids.ndim != 1 or set(self.object_ids) != set(CLASS_NAMES)
                or self.descriptors.shape != (len(self.object_ids), self.extractor.model.config.hidden_size)
                or not np.allclose(np.linalg.norm(self.descriptors, axis=1), 1, atol=1e-4)):
            raise ValueError("invalid reference descriptor bank")

    def _proposals_at_size(self, image, size, proposal_confidence):
        result = self.model.predict(
            image, imgsz=size, device=self.device, conf=proposal_confidence, iou=0.80,
            retina_masks=True, verbose=False,
        )[0]
        if result.masks is None:
            return []
        masks = result.masks.data.cpu().numpy().astype(bool)
        if masks.shape[1:] != image.shape[:2]:
            raise ValueError("segmentation mask resolution differs from depth frame")
        minimum_area = max(32, int(image.shape[0] * image.shape[1] * 0.0003))
        maximum_area = image.shape[0] * image.shape[1] * 0.25
        return [mask for mask in masks if minimum_area <= np.count_nonzero(mask) <= maximum_area]

    def proposals(self, image):
        masks = self._proposals_at_size(image, self.size, 0.05)
        if self.multiscale and self.size != 640:
            masks.extend(self._proposals_at_size(image, 640, 0.15))
        return masks

    def predict(self, image):
        masks = self.proposals(image)
        if not masks:
            return []
        descriptors = self.extractor.embed([masked_crop(image, mask) for mask in masks])
        classes, scores = class_scores(descriptors, self.descriptors, self.object_ids)
        winners = scores.argmax(axis=1)
        detections = [Detection(int(classes[k]), float(row[k]), mask)
                      for row, k, mask in zip(scores, winners, masks, strict=True)
                      if row[k] >= self.confidence]
        return suppress_overlapping_masks(detections, 0.80) if self.multiscale else detections


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="independent LINEMOD BOP dataset root")
    parser.add_argument("split", type=Path, help="independent LINEMOD split manifest")
    parser.add_argument("output", type=Path, help="output descriptor bank (.npz)")
    parser.add_argument("--dino-weights", type=Path, default=DINO_WEIGHTS)
    parser.add_argument("--dino-config", type=Path, default=DINO_CONFIG)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    count = build_reference_bank(args.root, args.split, args.output, args.dino_weights,
                                 args.dino_config, args.device)
    print(f"Saved {count} reference descriptors to {args.output}")


if __name__ == "__main__":
    main()
