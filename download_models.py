"""
NEXUS VISION AI — Pretrained Model Setup & Download Utility.

Run this script once before launching the dashboard if you want all pretrained
models cached locally inside `models/` for instant offline startup:
    python download_models.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
HF_CACHE = str(MODELS_DIR / "hf_cache")


def main() -> int:
    print("=" * 64)
    print("  NEXUS VISION AI — Pretrained Model Downloader")
    print("=" * 64)

    # 1. OpenCV YuNet Face Detector
    print("\n[1/3] Downloading OpenCV YuNet ONNX Face Detector...")
    from src.face_detection import FaceDetector

    detector = FaceDetector(models_dir=MODELS_DIR, auto_download=True)
    print(f"      Active face detector: {detector.backend_name}")

    # 2. Hugging Face Emotion Recognition ViT
    print("\n[2/3] Downloading Facial Expression ViT (mo-thecreator/vit-Facial-Expression-Recognition)...")
    from src.emotion_detection import EmotionRecognizer

    emo = EmotionRecognizer(cache_dir=HF_CACHE)
    emo.load()
    print(f"      Supported emotion classes: {', '.join(emo.supported_labels)}")

    # 3. Hugging Face Age Estimation ViT
    print("\n[3/3] Downloading Age Estimation ViT (nateraw/vit-age-classifier)...")
    from src.age_estimation import AgeEstimator

    age = AgeEstimator(cache_dir=HF_CACHE)
    age.load()
    print("      Age estimator loaded successfully.")

    print("\nAll models are cached and ready in:", MODELS_DIR)
    print("Launch the application with: python app.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
