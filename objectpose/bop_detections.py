"""Load BOP detection results with uncompressed COCO RLE masks."""
from collections import defaultdict
import json

import numpy as np

from .segmentation import Detection
from .training import CLASS_NAMES


def decode_uncompressed_rle(rle):
    height, width = rle["size"]
    counts = np.asarray(rle["counts"])
    if (height <= 0 or width <= 0 or counts.ndim != 1 or counts.dtype.kind not in "iu"
            or np.any(counts < 0) or int(counts.sum()) != height * width):
        raise ValueError("invalid uncompressed BOP RLE mask")
    return np.repeat(np.arange(len(counts)) % 2, counts).reshape((height, width), order="F").astype(bool)


class BopDetections:
    def __init__(self, path, confidence=0.2):
        frames = defaultdict(list)
        for row in json.loads(path.read_text(encoding="utf-8")):
            if row["category_id"] in CLASS_NAMES and row["score"] >= confidence:
                frames[row["scene_id"], row["image_id"]].append(row)
        self.frames = frames
        self.confidence = confidence

    def predict_frame(self, scene_id, image_id):
        return [Detection(row["category_id"], row["score"],
                          decode_uncompressed_rle(row["segmentation"]))
                for row in self.frames.get((scene_id, image_id), ())]
