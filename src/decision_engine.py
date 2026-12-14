"""
Modular Conditional Decision Engine for NEXUS VISION AI.

Implements the exact project specification:
- IF verified_nationality == "Indian":
      Display nationality, estimated age, emotion, dress colour
- ELIF verified_nationality == "United States":
      Display nationality, estimated age, emotion (NO dress colour)
- ELIF verified_nationality == "African":
      Display nationality category, emotion, dress colour (NO age)
- ELSE (Other verified nationalities):
      Display verified nationality, emotion only (NO age, NO dress colour)
- IF nationality is Unknown / Not provided:
      Do not guess nationality; clearly display "Nationality unknown"
      and display only independently supported baseline analysis fields (emotion).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional

from src.nationality_handler import VerifiedNationalityRecord


@dataclass(frozen=True)
class ConditionalPolicy:
    """Boolean policy flags dictating which analyses execute and render."""

    category: str
    show_nationality: bool
    show_age: bool
    show_emotion: bool
    show_dress_colour: bool
    policy_code: str
    policy_description: str
    enabled_fields: List[str]
    suppressed_fields: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConditionalDecisionEngine:
    """Determines required analysis modules and filters face output payloads strictly."""

    @staticmethod
    def get_policy(nationality_record: VerifiedNationalityRecord) -> ConditionalPolicy:
        """Evaluate conditional rules based solely on verified nationality metadata."""
        verified_nationality = nationality_record.category

        if verified_nationality == "Indian":
            return ConditionalPolicy(
                category="Indian",
                show_nationality=True,
                show_age=True,
                show_emotion=True,
                show_dress_colour=True,
                policy_code="RULE_INDIAN",
                policy_description=(
                    "Verified Indian nationality: Displaying Nationality, Estimated Age, "
                    "Facial Expression / Emotion, and Dress Colour."
                ),
                enabled_fields=["nationality", "age", "emotion", "dress_colour"],
                suppressed_fields=[],
            )

        elif verified_nationality == "United States":
            return ConditionalPolicy(
                category="United States",
                show_nationality=True,
                show_age=True,
                show_emotion=True,
                show_dress_colour=False,
                policy_code="RULE_UNITED_STATES",
                policy_description=(
                    "Verified United States nationality: Displaying Nationality, Estimated Age, "
                    "and Facial Expression / Emotion. Dress colour is omitted per policy."
                ),
                enabled_fields=["nationality", "age", "emotion"],
                suppressed_fields=["dress_colour"],
            )

        elif verified_nationality == "African":
            return ConditionalPolicy(
                category="African",
                show_nationality=True,
                show_age=False,
                show_emotion=True,
                show_dress_colour=True,
                policy_code="RULE_AFRICAN",
                policy_description=(
                    "Verified African nationality category: Displaying Nationality Category, "
                    "Facial Expression / Emotion, and Dress Colour. Age estimation is omitted per policy."
                ),
                enabled_fields=["nationality", "emotion", "dress_colour"],
                suppressed_fields=["age"],
            )

        elif verified_nationality == "Other":
            return ConditionalPolicy(
                category="Other",
                show_nationality=True,
                show_age=False,
                show_emotion=True,
                show_dress_colour=False,
                policy_code="RULE_OTHER",
                policy_description=(
                    "Other verified nationality: Displaying Verified Nationality and "
                    "Facial Expression / Emotion only. Age and dress colour are omitted per policy."
                ),
                enabled_fields=["nationality", "emotion"],
                suppressed_fields=["age", "dress_colour"],
            )

        else:
            # Unknown / Not provided
            return ConditionalPolicy(
                category="Unknown",
                show_nationality=True,
                show_age=False,
                show_emotion=True,
                show_dress_colour=False,
                policy_code="RULE_UNKNOWN",
                policy_description=(
                    "Nationality unknown (not provided and never inferred from appearance). "
                    "Displaying independently supported facial expression analysis only."
                ),
                enabled_fields=["nationality", "emotion"],
                suppressed_fields=["age", "dress_colour"],
            )

    @staticmethod
    def build_face_payload(
        face_index: int,
        bbox: List[int],
        detection_confidence: float,
        face_crop_uri: str,
        nationality_record: VerifiedNationalityRecord,
        policy: ConditionalPolicy,
        emotion_result: Dict[str, Any],
        age_result: Optional[Dict[str, Any]] = None,
        clothing_result: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Assemble the final per-face dictionary, strictly omitting suppressed fields
        so irrelevant data never leaks into UI cards or exported reports.
        """
        payload: Dict[str, Any] = {
            "face_id": face_index,
            "bbox": bbox,
            "detection_confidence": round(float(detection_confidence), 4),
            "face_crop_uri": face_crop_uri,
            "policy_code": policy.policy_code,
            "enabled_fields": policy.enabled_fields,
            "nationality": nationality_record.to_dict(),
            "emotion": emotion_result,
        }

        if policy.show_age and age_result is not None:
            payload["age"] = age_result

        if policy.show_dress_colour and clothing_result is not None:
            payload["dress_colour"] = clothing_result

        return payload
