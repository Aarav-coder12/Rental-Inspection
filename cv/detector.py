"""Defect detection pipeline.

Two detectors, both honest about what they are:

1. OpenCVHeuristicDetector - classical image processing (no training). It finds
   *candidate* thin dark lines (possible cracks) and large low-contrast dark
   patches (possible stains / damp). It is NOT a trained model, its "score" is
   a heuristic 0-1 value rather than a calibrated probability, and it can be
   fooled by shadows, furniture edges, wall decor and lighting. Every result
   needs human review.

2. YoloDetector - runs custom-trained YOLO weights if (and only if) the file
   configured in YOLO_WEIGHTS exists and `ultralytics` is installed. Only the
   classes the weights were trained on are reported.

Categories such as scratches, damaged furniture and broken doors/windows are
reported ONLY through YOLO weights trained for them. They are never faked.
"""
from dataclasses import dataclass
import os

import cv2
import numpy as np

CATEGORY_LABELS = {
    "crack": "Possible wall crack",
    "stain": "Possible wall stain / damp patch",
    "scratch": "Possible scratch",
    "damaged_furniture": "Possible damaged furniture",
    "damaged_door_window": "Possible damaged door/window",
}
HEURISTIC_CATEGORIES = {"crack", "stain"}


@dataclass
class Detection:
    category: str
    confidence: float
    x: int
    y: int
    w: int
    h: int
    source: str  # 'opencv-heuristic' or 'yolo'


def load_image(path, max_side=1280):
    img = cv2.imread(path)
    if img is None:
        raise ValueError("Image could not be read (corrupt or unsupported file).")
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    return img


class OpenCVHeuristicDetector:
    name = "opencv-heuristic"

    def detect(self, img):
        return self._cracks(img) + self._stains(img)

    def _cracks(self, img):
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        # Black-hat highlights thin dark structures on a lighter surface.
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        blackhat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
        _, mask = cv2.threshold(blackhat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        H, W = gray.shape
        out = []
        for c in contours:
            if cv2.contourArea(c) < 40 or len(c) < 15:
                continue
            (_, _), (rw, rh), _ = cv2.minAreaRect(c)
            long_s, short_s = max(rw, rh), max(min(rw, rh), 1)
            length_ratio = long_s / max(H, W)
            elong = long_s / short_s
            if elong < 5 or length_ratio < 0.08:
                continue
            x, y, w, h = cv2.boundingRect(c)
            score = min(1.0, 0.35 + 0.25 * min(elong / 15, 1) + 0.4 * min(length_ratio / 0.4, 1))
            out.append(Detection("crack", round(score * 0.85, 2), x, y, w, h, self.name))
        return sorted(out, key=lambda d: -d.confidence)[:5]

    def _stains(self, img):
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        L = lab[:, :, 0].astype(np.float32)
        H, W = L.shape
        k = (min(H, W) // 4) | 1
        background = cv2.medianBlur(lab[:, :, 0], k).astype(np.float32)
        diff = background - cv2.GaussianBlur(L, (9, 9), 0)
        mask = (diff > 14).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in contours:
            area = cv2.contourArea(c)
            frac = area / (H * W)
            if frac < 0.012 or frac > 0.45:
                continue
            x, y, w, h = cv2.boundingRect(c)
            solidity = area / max(w * h, 1)
            if solidity < 0.3:
                continue
            region = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
            texture = float(np.std(region))
            if texture > 45:  # highly textured = probably an object, not a stain
                continue
            score = min(1.0, 0.3 + 3 * frac + 0.2 * solidity)
            out.append(Detection("stain", round(score * 0.7, 2), x, y, w, h, self.name))
        return sorted(out, key=lambda d: -d.confidence)[:4]


class YoloDetector:
    name = "yolo"

    def __init__(self, weights, conf):
        from ultralytics import YOLO  # imported lazily: optional dependency
        self.model = YOLO(weights)
        self.conf = conf

    def detect(self, img):
        out = []
        res = self.model.predict(img, conf=self.conf, verbose=False)[0]
        for box in res.boxes:
            label = self.model.names[int(box.cls)].lower().replace(" ", "_")
            category = label if label in CATEGORY_LABELS else "other:" + label
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            out.append(Detection(category, round(float(box.conf), 2), x1, y1, x2 - x1, y2 - y1, self.name))
        return out


def build_detectors(config):
    """Return (detectors, status_notes). Never raises for missing optional parts."""
    detectors, notes = [OpenCVHeuristicDetector()], []
    weights = config["YOLO_WEIGHTS"]
    if os.path.exists(weights):
        try:
            detectors.append(YoloDetector(weights, config["YOLO_CONFIDENCE"]))
            notes.append("Custom YOLO weights loaded.")
        except Exception as exc:  # ultralytics missing or bad weights
            notes.append(f"YOLO weights found but could not be loaded: {exc}")
    else:
        notes.append(
            "No trained damage model installed: scratches, damaged furniture and "
            "broken doors/windows cannot be detected. Only heuristic crack/stain "
            "candidates are reported."
        )
    return detectors, notes


def analyze(path, config):
    """Run all detectors. Returns (detections, notes)."""
    img = load_image(path)
    detectors, notes = build_detectors(config)
    found = []
    for d in detectors:
        found.extend(d.detect(img))
    return img, found, notes


def draw_boxes(img, detections):
    out = img.copy()
    colors = {"crack": (40, 40, 230), "stain": (30, 140, 240)}
    for i, d in enumerate(detections, 1):
        col = colors.get(d.category, (200, 80, 160))
        cv2.rectangle(out, (d.x, d.y), (d.x + d.w, d.y + d.h), col, 3)
        label = f"#{i} {d.category} {d.confidence:.2f}"
        cv2.putText(out, label, (d.x, max(d.y - 8, 16)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    return out
