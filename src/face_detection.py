"""
Multi-Face Detection Module using OpenCV YuNet DNN (with Haar Cascade fallback).

Supports detecting multiple faces per photograph, extracting confidence scores,
bounding boxes, and 5-point facial landmarks (eyes, nose, mouth corners).
"""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

logger = logging.getLogger("nexus_vision_ai.face_detection")

YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"


class FaceDetector:
    """
    Hybrid face detector:
    1. Primary: OpenCV YuNet ONNX DNN (`cv2.FaceDetectorYN`) — fast, accurate, 5 landmarks.
    2. Fallback: OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`) if offline
       and YuNet weights have not been downloaded yet.
    """

    def __init__(
        self,
        models_dir: Path | str = "models",
        score_threshold: float = 0.65,
        nms_threshold: float = 0.30,
        auto_download: bool = True,
    ) -> None:
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.yunet_path = self.models_dir / YUNET_FILENAME
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold

        self.backend_name = "uninitialized"
        self._yunet: Optional[Any] = None
        self._haar: Optional[cv2.CascadeClassifier] = None

        self._initialize_detector(auto_download=auto_download)

    def _initialize_detector(self, auto_download: bool = True) -> None:
        """Load YuNet if available (or download once), else fall back to Haar Cascade."""
        if not self.yunet_path.exists() and auto_download:
            try:
                logger.info("Downloading OpenCV YuNet ONNX face detector to %s ...", self.yunet_path)
                urllib.request.urlretrieve(YUNET_MODEL_URL, str(self.yunet_path))
                logger.info("YuNet face detector downloaded successfully.")
            except Exception as exc:
                logger.warning(
                    "Could not download YuNet ONNX model (%s). Falling back to OpenCV Haar Cascade.",
                    exc,
                )

        if self.yunet_path.exists() and hasattr(cv2, "FaceDetectorYN"):
            try:
                self._yunet = cv2.FaceDetectorYN.create(
                    model=str(self.yunet_path),
                    config="",
                    input_size=(320, 320),
                    score_threshold=self.score_threshold,
                    nms_threshold=self.nms_threshold,
                    top_k=5000,
                )
                self.backend_name = "OpenCV YuNet DNN (face_detection_yunet_2023mar.onnx)"
                logger.info("Initialized FaceDetector with %s", self.backend_name)
                return
            except Exception as exc:
                logger.warning("YuNet initialization failed (%s). Falling back to Haar Cascade.", exc)

        # Reliable offline fallback built directly into opencv-python
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self._haar = cv2.CascadeClassifier(cascade_path)
        self.backend_name = "OpenCV Haar Cascade Frontal Face (Offline Fallback)"
        logger.info("Initialized FaceDetector with %s", self.backend_name)

    def detect(self, bgr_image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Detect all human faces in an OpenCV BGR image.

        Returns a list of dicts sorted left-to-right:
            {
                "bbox": [x, y, w, h],
                "confidence": float (0..1),
                "landmarks": [[x1, y1], ...],  # 5 points for YuNet, empty for Haar
                "detector": str,
            }
        """
        if bgr_image is None or bgr_image.size == 0:
            return []

        img_h, img_w = bgr_image.shape[:2]
        detections: List[Dict[str, Any]] = []

        if self._yunet is not None:
            # Downscale ultra-large images for YuNet detection while preserving coordinate accuracy
            max_dim = 1280
            scale = 1.0
            work_img = bgr_image
            if max(img_w, img_h) > max_dim:
                scale = max_dim / float(max(img_w, img_h))
                work_img = cv2.resize(
                    bgr_image,
                    (int(img_w * scale), int(img_h * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            wh, ww = work_img.shape[:2]
            self._yunet.setInputSize((ww, wh))
            _, raw_faces = self._yunet.detect(work_img)

            if raw_faces is not None and len(raw_faces) > 0:
                inv = 1.0 / scale
                for row in raw_faces:
                    x = max(0, int(round(row[0] * inv)))
                    y = max(0, int(round(row[1] * inv)))
                    w = int(round(row[2] * inv))
                    h = int(round(row[3] * inv))
                    # Clamp to image dimensions
                    w = min(w, img_w - x)
                    h = min(h, img_h - y)
                    if w < 16 or h < 16:
                        continue
                    score = float(np.clip(row[14], 0.0, 1.0))
                    landmarks = []
                    for i in range(5):
                        lx = int(round(row[4 + 2 * i] * inv))
                        ly = int(round(row[5 + 2 * i] * inv))
                        landmarks.append([lx, ly])
                    detections.append(
                        {
                            "bbox": [x, y, w, h],
                            "confidence": round(score, 4),
                            "landmarks": landmarks,
                            "detector": "YuNet DNN",
                        }
                    )

        elif self._haar is not None:
            gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
            gray = cv2.equalizeHist(gray)
            min_side = max(30, min(img_w, img_h) // 16)
            rects, reject_levels, level_weights = self._haar.detectMultiScale3(
                gray,
                scaleFactor=1.12,
                minNeighbors=5,
                minSize=(min_side, min_side),
                outputRejectLevels=True,
            )
            for idx, (x, y, w, h) in enumerate(rects):
                weight = float(level_weights[idx]) if len(level_weights) > idx else 1.5
                # Normalize Haar level weight into a bounded heuristic confidence
                conf = float(min(0.99, max(0.55, 1.0 / (1.0 + np.exp(-0.5 * (weight - 1.5))))))
                detections.append(
                    {
                        "bbox": [int(x), int(y), int(w), int(h)],
                        "confidence": round(conf, 4),
                        "landmarks": [],
                        "detector": "Haar Cascade",
                    }
                )

        # Sort faces deterministically from left to right, then top to bottom
        detections.sort(key=lambda d: (d["bbox"][0], d["bbox"][1]))
        return detections
