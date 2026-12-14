"""
Pretrained Facial Expression / Apparent Emotion Recognition Module.

Uses Hugging Face Transformers Vision Transformer:
    Model: mo-thecreator/vit-Facial-Expression-Recognition
    (ViT-Base fine-tuned on FER-2013, MMI Facial Expression DB, and AffectNet)

Dynamically reads `model.config.id2label` so ONLY labels genuinely supported by
the loaded pretrained model are displayed.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional

from PIL import Image

logger = logging.getLogger("nexus_vision_ai.emotion_detection")

DEFAULT_EMOTION_MODEL_ID = "mo-thecreator/vit-Facial-Expression-Recognition"

# Standardized presentation mapping for common FER label variants
LABEL_DISPLAY_MAP: Dict[str, Dict[str, str]] = {
    "happy": {"name": "Happy", "icon": "smile", "color": "#22D3EE"},
    "happiness": {"name": "Happy", "icon": "smile", "color": "#22D3EE"},
    "sad": {"name": "Sad", "icon": "frown", "color": "#60A5FA"},
    "sadness": {"name": "Sad", "icon": "frown", "color": "#60A5FA"},
    "angry": {"name": "Angry", "icon": "flame", "color": "#F87171"},
    "anger": {"name": "Angry", "icon": "flame", "color": "#F87171"},
    "neutral": {"name": "Neutral", "icon": "minus-circle", "color": "#A78BFA"},
    "fear": {"name": "Fearful", "icon": "alert-triangle", "color": "#FBBF24"},
    "fearful": {"name": "Fearful", "icon": "alert-triangle", "color": "#FBBF24"},
    "disgust": {"name": "Disgust", "icon": "x-circle", "color": "#34D399"},
    "surprise": {"name": "Surprised", "icon": "zap", "color": "#F472B6"},
    "surprised": {"name": "Surprised", "icon": "zap", "color": "#F472B6"},
}


class EmotionRecognizer:
    """Wrapper around Hugging Face ViT facial expression classifier."""

    def __init__(
        self,
        model_id: str = DEFAULT_EMOTION_MODEL_ID,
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

    @property
    def supported_labels(self) -> List[str]:
        """Return exact emotion labels supported by the loaded model."""
        if not self._loaded or self._model is None:
            return ["Angry", "Disgust", "Fearful", "Happy", "Neutral", "Sad", "Surprised"]
        labels = []
        for idx in sorted(int(k) for k in self._model.config.id2label.keys()):
            raw = str(self._model.config.id2label[idx])
            meta = LABEL_DISPLAY_MAP.get(raw.lower())
            labels.append(meta["name"] if meta else raw.title())
        return labels

    def load(self) -> None:
        """Lazily load pretrained ViT weights and image processor."""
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

        logger.info("Loading emotion recognition model '%s' on %s ...", self.model_id, self._device)
        self._processor = AutoImageProcessor.from_pretrained(
            self.model_id, cache_dir=self.cache_dir
        )
        self._model = AutoModelForImageClassification.from_pretrained(
            self.model_id, cache_dir=self.cache_dir
        )
        self._model.to(self._device)
        self._model.eval()
        self._loaded = True
        logger.info("Emotion recognition model loaded successfully.")

    def predict(self, face_pil: Image.Image) -> Dict[str, Any]:
        """
        Predict apparent facial expression and full probability distribution.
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

        id2label = self._model.config.id2label
        distribution: List[Dict[str, Any]] = []

        for idx in range(len(probs_tensor)):
            raw_label = str(id2label.get(idx, id2label.get(str(idx), f"Class_{idx}")))
            meta = LABEL_DISPLAY_MAP.get(
                raw_label.lower(),
                {"name": raw_label.title(), "icon": "activity", "color": "#38BDF8"},
            )
            prob = float(probs_tensor[idx].item())
            distribution.append(
                {
                    "label": meta["name"],
                    "raw_model_label": raw_label,
                    "probability": round(prob, 4),
                    "percentage": round(prob * 100.0, 1),
                    "icon": meta["icon"],
                    "color": meta["color"],
                }
            )

        distribution.sort(key=lambda item: item["probability"], reverse=True)
        top = distribution[0]

        return {
            "predicted_emotion": top["label"],
            "confidence": top["percentage"],
            "icon": top["icon"],
            "accent_color": top["color"],
            "probabilities": distribution,
            "supported_labels": [d["label"] for d in distribution],
            "model_id": self.model_id,
            "disclaimer": (
                "Facial expression recognition estimates visible facial cues only; "
                "it does not establish a person's internal emotional state."
            ),
        }
