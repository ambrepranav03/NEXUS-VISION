"""
Verified Nationality Metadata Handler.

RESPONSIBLE AI PRINCIPLE:
Nationality, citizenship, and ethnicity CANNOT be reliably determined from facial
appearance or skin tone. This module strictly handles explicitly consented,
verified nationality metadata provided by the user or a trusted labelled dataset.
It NEVER performs appearance-based nationality or demographic inference.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

ALLOWED_CATEGORIES = {
    "indian": "Indian",
    "india": "Indian",
    "united states": "United States",
    "us": "United States",
    "usa": "United States",
    "united states of america": "United States",
    "african": "African",
    "african category": "African",
    "other": "Other",
    "unknown": "Unknown",
    "not provided": "Unknown",
    "": "Unknown",
}

ALLOWED_SOURCES = {
    "user_metadata": "User-Provided Verified Metadata",
    "labelled_dataset": "Trusted Labelled Dataset",
    "not_provided": "Not Provided (Not Inferred from Appearance)",
}


@dataclass(frozen=True)
class VerifiedNationalityRecord:
    """Structured record clearly separating verified metadata from ML predictions."""

    category: str                  # Canonical key: Indian | United States | African | Other | Unknown
    display_label: str             # Exact human-facing label
    field_heading: str             # "Nationality" or "Nationality category"
    is_verified: bool              # True only when explicitly verified/provided
    verification_source: str       # Clear provenance string
    custom_nationality: Optional[str] = None
    disclaimer: str = (
        "Nationality is sourced strictly from verified user/dataset metadata and is "
        "never inferred from facial appearance or skin tone."
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class NationalityHandler:
    """Validates and normalizes verified nationality inputs without visual inference."""

    @staticmethod
    def resolve(
        nationality_input: Optional[str],
        verification_source: str = "user_metadata",
        custom_label: Optional[str] = None,
    ) -> VerifiedNationalityRecord:
        """
        Normalize user-provided or dataset-verified nationality input.

        Args:
            nationality_input: One of 'Indian', 'United States', 'African', 'Other', 'Unknown'.
            verification_source: 'user_metadata', 'labelled_dataset', or 'not_provided'.
            custom_label: Optional specific nationality string when category is 'Other'.
        """
        raw = (nationality_input or "").strip().lower()
        canonical = ALLOWED_CATEGORIES.get(raw, "Unknown")

        source_label = ALLOWED_SOURCES.get(
            (verification_source or "user_metadata").strip().lower(),
            ALLOWED_SOURCES["user_metadata"],
        )

        if canonical == "Indian":
            return VerifiedNationalityRecord(
                category="Indian",
                display_label="Indian",
                field_heading="Nationality",
                is_verified=True,
                verification_source=source_label,
            )

        if canonical == "United States":
            return VerifiedNationalityRecord(
                category="United States",
                display_label="United States",
                field_heading="Nationality",
                is_verified=True,
                verification_source=source_label,
            )

        if canonical == "African":
            return VerifiedNationalityRecord(
                category="African",
                display_label="African",
                field_heading="Nationality category",
                is_verified=True,
                verification_source=source_label,
            )

        if canonical == "Other":
            cleaned_custom = (custom_label or "").strip()[:80]
            label = cleaned_custom if cleaned_custom else "Other (Verified)"
            return VerifiedNationalityRecord(
                category="Other",
                display_label=label,
                field_heading="Nationality",
                is_verified=True,
                verification_source=source_label,
                custom_nationality=cleaned_custom or None,
            )

        # Fallback: Unknown / Not provided — NEVER guess nationality
        return VerifiedNationalityRecord(
            category="Unknown",
            display_label="Nationality unknown",
            field_heading="Nationality",
            is_verified=False,
            verification_source=ALLOWED_SOURCES["not_provided"],
        )
