"""
Pretrained Facial Age Estimation Module.

Uses Hugging Face Transformers Vision Transformer:
    Model: nateraw/vit-age-classifier (ViT-Base fine-tuned on FairFace)
    Classes: 0-2, 3-9, 10-19, 20-29, 30-39, 40-49, 50-59, 60-69, more than 70

Computes:
- Expected approximate age (probability-weighted expectation across brackets)
- Uncertainty range (± standard deviation of the posterior distribution)
- Top predicted age bracket & full bracket probability distribution
- Clear Responsible AI notice stating that age estimation is approximate
"""

from __future__ import annotations

import logging
import math
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image

logger = logging.getLogger("nexus_vision_ai.age_estimation")

DEFAULT_AGE_MODEL_ID = "nateraw/vit-age-classifier"

# Bracket midpoints and half-widths used to compute continuous expected age & uncertainty
AGE_BRACKET_SPECS: Dict[str, Tuple[float, float]] = {
    "0-2": (1.0, 1.0),
    "3-9": (6.0, 3.0),
    "10-19": (14.5, 4.5),
    "20-29": (24.5, 4.5),
    "30-39": (34.5, 4.5),
    "40-49": (44.5, 4.5),
    "50-59": (54.5, 4.5),
    "60-69": (64.5, 4.5),
    "more than 70": (76.0, 6.0),
}


class AgeEstimator:
    """Wrapper around Hugging Face ViT age classification model with uncertainty estimation."""

    def __init__(
        self,
        model_id: str = DEFAULT_AGE_MODEL_ID,
        device: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.model_id = model_id
        self.cache_dir = cache_dir
        self._device = device
        self._processor: Any = None
        self._model: Any = None
        self._loaded = False

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self) -> None:
        """Lazily load model weights and image processor into memory."""
        if self._loaded:
            return

        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        if self._device is None:
            if torch.cuda.is_available():
                self._device = "cuda"
            elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
                self._device = "mps"
            else:
                self._device = "cpu"

        logger.info("Loading age estimation model '%s' on %s ...", self.model_id, self._device)
        self._processor = AutoImageProcessor.from_pretrained(
            self.model_id, cache_dir=self.cache_dir
        )
        self._model = AutoModelForImageClassification.from_pretrained(
            self.model_id, cache_dir=self.cache_dir
        )
        self._model.to(self._device)
        self._model.eval()
        self._loaded = True
        logger.info("Age estimation model loaded successfully.")

    def predict(self, face_pil: Image.Image) -> Dict[str, Any]:
        """
        Estimate approximate age and uncertainty interval from a cropped RGB face image.
        """
        if not self._loaded:
            self.load()

        import torch

        rgb = face_pil.convert("RGB")
        inputs = self._processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = self._model(**inputs)
            probs_tensor = torch.softmax(outputs.logits, dim=-1)[0].detach().cpu()

        id2label: Dict[int, str] = self._model.config.id2label
        probabilities: List[Dict[str, Any]] = []

        weighted_mean = 0.0
        weighted_second_moment = 0.0
        entropy = 0.0

        for idx in range(len(probs_tensor)):
            label = str(id2label.get(idx, id2label.get(str(idx), f"Class_{idx}")))
            prob = float(probs_tensor[idx].item())
            probabilities.append({"bracket": label, "probability": round(prob, 4)})

            midpoint, half_width = AGE_BRACKET_SPECS.get(label.lower(), (30.0, 5.0))
            weighted_mean += prob * midpoint
            # Law of total variance: E[X^2 | bracket] = midpoint^2 + (half_width^2 / 3)
            weighted_second_moment += prob * (midpoint ** 2 + (half_width ** 2) / 3.0)
            if prob > 1e-9:
                entropy -= prob * math.log(prob)

        variance = max(4.0, weighted_second_moment - weighted_mean ** 2)
        std_dev = math.sqrt(variance)

        # Identify top bracket
        top_entry = max(probabilities, key=lambda x: x["probability"])
        estimated_age = int(round(weighted_mean))
        margin = max(3, int(round(std_dev)))
        lower_bound = max(0, estimated_age - margin)
        upper_bound = min(100, estimated_age + margin)

        # Normalized certainty score from Shannon entropy (0 = uniform, 1 = certain)
        max_entropy = math.log(max(2, len(probabilities)))
        certainty = max(0.0, min(1.0, 1.0 - (entropy / max_entropy)))

        if certainty >= 0.72:
            confidence_band = "High"
        elif certainty >= 0.45:
            confidence_band = "Moderate"
        else:
            confidence_band = "Low (Wide Uncertainty)"

        return {
            "estimated_age": estimated_age,
            "age_range": f"{lower_bound}–{upper_bound} years",
            "uncertainty_margin": f"±{margin} years",
            "top_bracket": top_entry["bracket"],
            "top_bracket_confidence": round(top_entry["probability"] * 100.0, 1),
            "distribution_certainty": round(certainty * 100.0, 1),
            "confidence_band": confidence_band,
            "bracket_probabilities": probabilities,
            "model_id": self.model_id,
            "disclaimer": (
                "Age estimation is approximate and can vary with lighting, angle, "
                "image resolution, and individual appearance."
            ),
        }
