import json
from pathlib import Path

import cv2
import numpy as np

from .camera import Camera


def read_image(path, flags):
    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"cannot decode {path}")
    return image


class Scene:
    """Read a BOP scenewise directory without recalibrating the sensor."""

    def __init__(self, path):
        self.path = Path(path)
        self.cameras = self._read("scene_camera")
        self.poses = self._read("scene_gt")
        self.info = self._read("scene_gt_info")

    def _read(self, stem):
        return json.loads((self.path / f"{stem}.json").read_text(encoding="utf-8"))

    def depth(self, image_id):
        camera = Camera.from_bop(self.cameras[str(image_id)])
        depth = read_image(self.path / "depth" / f"{image_id:06}.png", cv2.IMREAD_UNCHANGED)
        if depth.ndim != 2 or depth.dtype != np.uint16:
            raise ValueError("BOP depth must be a 16-bit single-channel PNG")
        return camera, depth

    def rgb(self, image_id):
        for suffix in ("png", "jpg"):
            path = self.path / "rgb" / f"{image_id:06}.{suffix}"
            if path.is_file():
                return read_image(path, cv2.IMREAD_COLOR)
        raise FileNotFoundError(f"missing RGB frame {image_id} in {self.path}")

    def instance(self, image_id, index):
        annotation = self.poses[str(image_id)][index]
        rotation = np.asarray(annotation["cam_R_m2c"], dtype=float).reshape(3, 3)
        translation = np.asarray(annotation["cam_t_m2c"], dtype=float).reshape(3)
        transform = np.eye(4)
        transform[:3, :3], transform[:3, 3] = rotation, translation
        mask_path = self.path / "mask_visib" / f"{image_id:06}_{index:06}.png"
        mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE) > 0
        return int(annotation["obj_id"]), transform, mask, self.info[str(image_id)][index]
