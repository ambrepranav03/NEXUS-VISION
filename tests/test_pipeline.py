"""
Automated unit tests for NEXUS VISION AI core logic:
- Verified Nationality Handler (never guesses from appearance)
- Conditional Decision Engine (Indian, United States, African, Other, Unknown)
- Clothing Colour Segmentation & Lab K-Means detection
- Image Validation & Annotation helpers
- PDF, JSON, and CSV report generators
"""

from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

from src.clothing_detection import ClothingColorDetector
from src.decision_engine import ConditionalDecisionEngine
from src.nationality_handler import NationalityHandler
from src.reporting import generate_csv_report, generate_json_report, generate_pdf_report
from utils.helpers import validate_uploaded_image
from utils.image_processing import draw_futuristic_annotations


class TestConditionalDecisionEngine(unittest.TestCase):
    def test_indian_shows_all_four_fields(self):
        nat = NationalityHandler.resolve("Indian", "user_metadata")
        pol = ConditionalDecisionEngine.get_policy(nat)
        self.assertTrue(nat.is_verified)
        self.assertEqual(nat.display_label, "Indian")
        self.assertTrue(pol.show_nationality)
        self.assertTrue(pol.show_age)
        self.assertTrue(pol.show_emotion)
        self.assertTrue(pol.show_dress_colour)

    def test_us_omits_dress_colour(self):
        nat = NationalityHandler.resolve("United States", "user_metadata")
        pol = ConditionalDecisionEngine.get_policy(nat)
        self.assertTrue(pol.show_nationality)
        self.assertTrue(pol.show_age)
        self.assertTrue(pol.show_emotion)
        self.assertFalse(pol.show_dress_colour)

    def test_african_omits_age_and_shows_dress_colour(self):
        nat = NationalityHandler.resolve("African", "labelled_dataset")
        pol = ConditionalDecisionEngine.get_policy(nat)
        self.assertEqual(nat.field_heading, "Nationality category")
        self.assertTrue(pol.show_nationality)
        self.assertFalse(pol.show_age)
        self.assertTrue(pol.show_emotion)
        self.assertTrue(pol.show_dress_colour)

    def test_other_shows_nationality_and_emotion_only(self):
        nat = NationalityHandler.resolve("Other", "user_metadata", custom_label="Japan")
        pol = ConditionalDecisionEngine.get_policy(nat)
        self.assertEqual(nat.display_label, "Japan")
        self.assertTrue(pol.show_nationality)
        self.assertFalse(pol.show_age)
        self.assertTrue(pol.show_emotion)
        self.assertFalse(pol.show_dress_colour)

    def test_unknown_never_guesses_nationality(self):
        nat = NationalityHandler.resolve("Unknown")
        pol = ConditionalDecisionEngine.get_policy(nat)
        self.assertFalse(nat.is_verified)
        self.assertEqual(nat.display_label, "Nationality unknown")
        self.assertFalse(pol.show_age)
        self.assertFalse(pol.show_dress_colour)
        self.assertTrue(pol.show_emotion)

    def test_payload_strips_suppressed_fields(self):
        nat = NationalityHandler.resolve("United States")
        pol = ConditionalDecisionEngine.get_policy(nat)
        payload = ConditionalDecisionEngine.build_face_payload(
            face_index=1,
            bbox=[10, 10, 100, 100],
            detection_confidence=0.95,
            face_crop_uri="",
            nationality_record=nat,
            policy=pol,
            emotion_result={"predicted_emotion": "Happy", "confidence": 88.2, "probabilities": []},
            age_result={"estimated_age": 29, "age_range": "24-34 years"},
            clothing_result={"dominant_color_name": "Navy Blue", "hex": "#18264E"},
        )
        self.assertIn("age", payload)
        self.assertNotIn("dress_colour", payload)


class TestClothingColorDetector(unittest.TestCase):
    def test_detects_emerald_shirt_against_gray_background(self):
        # Construct a synthetic 400x500 portrait: gray background, face box, bright emerald shirt below
        img = np.full((500, 400, 3), (180, 180, 180), dtype=np.uint8)
        # Simulated face region (150..250, 60..160)
        face_bbox = (150, 60, 100, 100)
        cv2.rectangle(img, (150, 60), (250, 160), (140, 175, 220), -1)
        # Simulated emerald green shirt in torso ROI (BGR: 92, 146, 24)
        cv2.rectangle(img, (90, 175), (310, 420), (92, 146, 24), -1)

        detector = ClothingColorDetector(max_clusters=3)
        res = detector.detect(img, face_bbox)
        self.assertTrue(res["detected"])
        self.assertIn("Green", res["dominant_color_name"])
        self.assertTrue(res["hex"].startswith("#"))
        self.assertGreaterEqual(len(res["palette"]), 1)


class TestValidationAndReporting(unittest.TestCase):
    def test_image_validation_rejects_bad_extension(self):
        with self.assertRaises(ValueError):
            validate_uploaded_image("malware.exe", b"12345")

    def test_image_validation_accepts_valid_png(self):
        buf = io.BytesIO()
        Image.new("RGB", (240, 240), (30, 60, 120)).save(buf, format="PNG")
        img, meta = validate_uploaded_image("sample.png", buf.getvalue(), "image/png")
        self.assertEqual(img.size, (240, 240))
        self.assertEqual(meta["extension"], "PNG")

    def test_pdf_json_csv_generation(self):
        nat = NationalityHandler.resolve("Indian", "user_metadata")
        pol = ConditionalDecisionEngine.get_policy(nat)
        record = {
            "analysis_id": "NV-TEST-001",
            "timestamp_utc": "2026-12-14T16:00:00Z",
            "image_metadata": {"filename": "test.jpg", "dimensions": "640 × 480 px", "size_human": "45.0 KB"},
            "face_detector": "OpenCV YuNet DNN",
            "faces_detected": 1,
            "processing_time_ms": 210,
            "verified_nationality": nat.to_dict(),
            "policy": pol.to_dict(),
            "faces": [
                {
                    "face_id": 1,
                    "bbox": [100, 80, 120, 120],
                    "detection_confidence": 0.96,
                    "policy_code": pol.policy_code,
                    "nationality": nat.to_dict(),
                    "age": {
                        "estimated_age": 27,
                        "age_range": "22–32 years",
                        "top_bracket": "20-29",
                        "top_bracket_confidence": 74.5,
                        "confidence_band": "High",
                    },
                    "emotion": {
                        "predicted_emotion": "Happy",
                        "confidence": 91.4,
                        "probabilities": [
                            {"label": "Happy", "percentage": 91.4},
                            {"label": "Neutral", "percentage": 6.1},
                        ],
                    },
                    "dress_colour": {
                        "dominant_color_name": "Royal Blue",
                        "hex": "#2454C4",
                        "rgb": [36, 84, 196],
                        "pattern_summary": "Primarily Royal Blue",
                    },
                }
            ],
        }
        pdf_bytes = generate_pdf_report(record)
        self.assertTrue(pdf_bytes.startswith(b"%PDF"))
        json_data = json.loads(generate_json_report(record).decode("utf-8"))
        self.assertEqual(json_data["analysis_id"], "NV-TEST-001")
        csv_text = generate_csv_report(record).decode("utf-8")
        self.assertIn("Royal Blue", csv_text)


if __name__ == "__main__":
    unittest.main()
