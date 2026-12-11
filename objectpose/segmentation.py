"""YOLO26 instance masks at the original depth-image resolution."""
from dataclasses import dataclass

import numpy as np

from .training import CLASS_NAMES


@dataclass(frozen=True)
class Detection:
    object_id: int
    confidence: float
    mask: np.ndarray


class Segmenter:
    def __init__(self, weights, device="cpu", size=416, confidence=0.20):
        from ultralytics import YOLO

        self.model = YOLO(str(weights), task="segment")
        self.device = device
        self.size = size
        self.confidence = confidence

    def predict(self, image):
        result = self.model.predict(
            image, imgsz=self.size, device=self.device, conf=self.confidence,
            retina_masks=True, rect=False, verbose=False,
        )[0]
        expected_names = list(CLASS_NAMES.values())
        if [result.names[i] for i in sorted(result.names)] != expected_names:
            raise ValueError(f"expected segmentation classes {expected_names}, got {result.names}")
        if result.masks is None:
            return []
        masks = result.masks.data.cpu().numpy().astype(bool)
        boxes = result.boxes
        classes = boxes.cls.cpu().numpy().astype(int)
        confidence = boxes.conf.cpu().numpy()
        if masks.shape[1:] != image.shape[:2]:
            raise ValueError("segmentation mask resolution differs from depth frame")
        ids = tuple(CLASS_NAMES)
        return [Detection(ids[cls], float(score), mask)
                for cls, score, mask in zip(classes, confidence, masks, strict=True)
                if 0 <= cls < len(ids)]
