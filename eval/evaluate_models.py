"""
Model Performance Evaluation Script for NEXUS VISION AI.

Evaluates pretrained emotion or age estimation models against a user-supplied,
appropriately licensed, consented labelled CSV dataset and computes real:
- Accuracy
- Precision (macro & weighted)
- Recall (macro & weighted)
- F1-Score (macro & weighted)
- Confusion Matrix & Per-Class Classification Report

Saves results to `data/eval_results.json` so Page 6 (About & Evaluation) displays
genuine metrics from your own test set without fabricating numbers.

Expected CSV Format:
    image_path,label
    data/test_images/img_001.jpg,Happy
    data/test_images/img_002.jpg,Neutral

Usage:
    python eval/evaluate_models.py --task emotion --csv data/emotion_test.csv
    python eval/evaluate_models.py --task age --csv data/age_test.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.age_estimation import AgeEstimator
from src.emotion_detection import EmotionRecognizer
from src.face_detection import FaceDetector
from utils.helpers import utc_now_iso
from utils.image_processing import crop_face_with_margin, pil_to_bgr


def evaluate_dataset(task: str, csv_path: Path, output_json: Path, crop_faces: bool = True) -> Dict[str, Any]:
    if not csv_path.exists():
        raise FileNotFoundError(f"Labelled evaluation CSV not found: {csv_path}")

    detector = FaceDetector(models_dir=ROOT_DIR / "models", auto_download=True) if crop_faces else None
    hf_cache = str(ROOT_DIR / "models" / "hf_cache")

    if task == "emotion":
        model = EmotionRecognizer(cache_dir=hf_cache)
        model.load()
        model_id = model.model_id
    elif task == "age":
        model = AgeEstimator(cache_dir=hf_cache)
        model.load()
        model_id = model.model_id
    else:
        raise ValueError("Task must be 'emotion' or 'age'.")

    y_true: List[str] = []
    y_pred: List[str] = []
    skipped = 0

    with csv_path.open("r", encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        if "image_path" not in (reader.fieldnames or []) or "label" not in (reader.fieldnames or []):
            raise ValueError("CSV must contain 'image_path' and 'label' columns.")

        for row in reader:
            img_p = Path(row["image_path"].strip())
            if not img_p.is_absolute():
                img_p = ROOT_DIR / img_p
            gt = row["label"].strip()
            if not img_p.exists() or not gt:
                skipped += 1
                continue

            pil_img = Image.open(img_p).convert("RGB")
            target_img = pil_img
            if detector is not None:
                faces = detector.detect(pil_to_bgr(pil_img))
                if faces:
                    # Pick the largest detected face
                    primary = max(faces, key=lambda f: f["bbox"][2] * f["bbox"][3])
                    target_img = crop_face_with_margin(pil_img, tuple(primary["bbox"]))

            if task == "emotion":
                pred = model.predict(target_img)["predicted_emotion"]
            else:
                pred = model.predict(target_img)["top_bracket"]

            y_true.append(gt)
            y_pred.append(pred)

    if not y_true:
        raise RuntimeError("No valid images were evaluated. Verify image paths in your CSV.")

    labels = sorted(set(y_true) | set(y_pred))
    acc = float(accuracy_score(y_true, y_pred))
    prec_m, rec_m, f1_m, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    prec_w, rec_w, f1_w, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels).tolist()
    per_class = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)

    payload: Dict[str, Any] = {
        "evaluated_at_utc": utc_now_iso(),
        "task": task,
        "model_id": model_id,
        "dataset_csv": str(csv_path.name),
        "samples_evaluated": len(y_true),
        "samples_skipped": skipped,
        "metrics": {
            "accuracy": round(acc, 4),
            "precision_macro": round(float(prec_m), 4),
            "recall_macro": round(float(rec_m), 4),
            "f1_macro": round(float(f1_m), 4),
            "precision_weighted": round(float(prec_w), 4),
            "recall_weighted": round(float(rec_w), 4),
            "f1_weighted": round(float(f1_w), 4),
        },
        "labels": labels,
        "confusion_matrix": cm,
        "per_class_report": per_class,
    }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload["metrics"], indent=2))
    print(f"Saved full evaluation report (including confusion matrix) to: {output_json}")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate NEXUS VISION AI models on a consented labelled dataset.")
    parser.add_argument("--task", choices=["emotion", "age"], required=True, help="Model task to evaluate.")
    parser.add_argument("--csv", type=Path, required=True, help="Path to labelled CSV (columns: image_path,label).")
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT_DIR / "data" / "eval_results.json",
        help="Destination JSON path (read automatically by the GUI About page).",
    )
    parser.add_argument(
        "--no-face-crop",
        action="store_true",
        help="Set if dataset images are already tightly cropped faces (e.g., FER-2013).",
    )
    args = parser.parse_args()
    evaluate_dataset(args.task, args.csv, args.out, crop_faces=not args.no_face_crop)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
