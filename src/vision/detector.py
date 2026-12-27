"""Object detection with YOLO and computation of the three attributes."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from ultralytics import YOLO

from src.config import DATA, OUT, YOLO_MODEL
from src.vision.objects import DetectedObject, make_class

log = logging.getLogger(__name__)

COLORS = {
    "red": (200, 30, 30), "green": (30, 150, 30), "blue": (30, 30, 200),
    "yellow": (220, 200, 30), "white": (240, 240, 240), "black": (20, 20, 20),
    "gray": (128, 128, 128), "brown": (130, 80, 40), "orange": (240, 140, 30),
}


class ImageAnalyzer:
    """Keeps the 3 most confident objects per image and computes colour, size and position."""

    def __init__(self, top_k: int = 3) -> None:
        self.model = YOLO(YOLO_MODEL)
        self.top_k = top_k
        self.classes: dict[str, type] = {}

    @staticmethod
    def dominant_color(img: Image.Image, box: list[float]) -> str:
        """Nearest basic colour to the average colour of the box."""
        x1, y1, x2, y2 = (int(v) for v in box)
        mean = np.array(img.crop((x1, y1, x2, y2)).convert("RGB")).reshape(-1, 3).mean(axis=0)
        return min(COLORS, key=lambda c: sum((a - b) ** 2 for a, b in zip(COLORS[c], mean)))

    @staticmethod
    def size_of(box: list[float], w: int, h: int) -> str:
        """small / medium / large according to the box area relative to the image."""
        area = (box[2] - box[0]) * (box[3] - box[1]) / (w * h)
        return "small" if area < 0.05 else "medium" if area < 0.25 else "large"

    @staticmethod
    def position_of(box: list[float], w: int) -> str:
        """left / center / right according to the horizontal centre of the box."""
        cx = (box[0] + box[2]) / 2
        return "left" if cx < w / 3 else "center" if cx < 2 * w / 3 else "right"

    def analyze_image(self, path: Path) -> list[DetectedObject]:
        """Detect objects in one image and return the top_k as DetectedObject subclasses."""
        img = Image.open(path)
        w, h = img.size
        res = self.model(str(path), verbose=False)[0]
        dets = sorted(zip(res.boxes.conf.tolist(), res.boxes.cls.tolist(),
                          res.boxes.xyxy.tolist()), reverse=True)[: self.top_k]
        objs = []
        for conf, cls, box in dets:
            name = self.model.names[int(cls)]
            cls_obj = self.classes.setdefault(name, make_class(name))
            objs.append(cls_obj(name, round(conf, 3), tuple(round(v) for v in box),
                                self.dominant_color(img, box), self.size_of(box, w, h),
                                self.position_of(box, w)))
        return objs

    def run(self, in_dir: Path = DATA / "images_selected", out_dir: Path = OUT) -> dict:
        """Process a folder, write image_objects.json and the annotated images."""
        results: dict[str, list[dict]] = {}
        (out_dir / "annotated").mkdir(parents=True, exist_ok=True)
        for path in sorted(in_dir.glob("*.jpg")):
            objs = self.analyze_image(path)
            results[path.name] = [o.to_dict() for o in objs]
            img = Image.open(path).convert("RGB")
            draw = ImageDraw.Draw(img)
            for o in objs:
                draw.rectangle(list(o.bbox), outline="red", width=3)
                draw.text((o.bbox[0] + 4, o.bbox[1] + 4), f"{o.label} {o.confidence}", fill="red")
            img.save(out_dir / "annotated" / path.name)
            log.info("%s -> %s", path.name, [(o.label, o.color, o.size, o.position) for o in objs])
        (out_dir / "image_objects.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
        return results
