"""
General-purpose helper utilities for NEXUS VISION AI.
Handles validation, unique IDs, formatting, device detection, and safe cleanup.
"""

from __future__ import annotations

import datetime
import io
import logging
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Tuple

from PIL import Image, UnidentifiedImageError

logger = logging.getLogger("nexus_vision_ai")

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
SUPPORTED_MIME_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/webp"}
MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB per image


def configure_logging(level: int = logging.INFO) -> logging.Logger:
    """Configure application-wide structured logging."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    return logger


def generate_analysis_id() -> str:
    """Generate a compact, collision-resistant identifier for an analysis session."""
    ts = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d%H%M%S")
    short = uuid.uuid4().hex[:6].upper()
    return f"NV-{ts}-{short}"


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def format_file_size(num_bytes: int) -> str:
    """Convert raw byte size into human-readable KB/MB string."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024:.1f} KB"
    return f"{num_bytes / (1024 * 1024):.2f} MB"


def detect_compute_device() -> Dict[str, Any]:
    """
    Detect available PyTorch compute backend (CUDA GPU, Apple MPS, or CPU).
    Prioritizes CPU compatibility while enabling GPU acceleration automatically.
    """
    info: Dict[str, Any] = {
        "device": "cpu",
        "device_name": "CPU",
        "cuda_available": False,
        "torch_installed": False,
    }
    try:
        import torch  # type: ignore

        info["torch_installed"] = True
        if torch.cuda.is_available():
            info["device"] = "cuda"
            info["device_name"] = torch.cuda.get_device_name(0)
            info["cuda_available"] = True
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            info["device"] = "mps"
            info["device_name"] = "Apple Silicon MPS"
        else:
            info["device"] = "cpu"
            info["device_name"] = f"CPU ({os.cpu_count() or 1} threads)"
    except Exception:
        pass
    return info


def validate_uploaded_image(
    filename: str,
    raw_bytes: bytes,
    content_type: str | None = None,
) -> Tuple[Image.Image, Dict[str, Any]]:
    """
    Validate file extension, size, and image integrity before ML inference.

    Returns:
        (rgb_pil_image, metadata_dict)

    Raises:
        ValueError if the upload is invalid, unsupported, corrupted, or oversized.
    """
    if not filename:
        raise ValueError("Uploaded file is missing a filename.")

    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format '{ext}'. Allowed formats: JPG, JPEG, PNG, WEBP."
        )

    if content_type and content_type.lower() not in SUPPORTED_MIME_TYPES:
        # Allow application/octet-stream only if extension & PIL check pass
        if content_type.lower() != "application/octet-stream":
            raise ValueError(
                f"Unsupported MIME type '{content_type}'. Allowed: image/jpeg, image/png, image/webp."
            )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise ValueError("Uploaded file is empty (0 bytes).")
    if size_bytes > MAX_UPLOAD_BYTES:
        raise ValueError(
            f"File exceeds the maximum allowed size of {format_file_size(MAX_UPLOAD_BYTES)}."
        )

    try:
        img = Image.open(io.BytesIO(raw_bytes))
        img.verify()  # Verify structural integrity without full decode
        # Re-open after verify() to decode pixel buffer safely
        img = Image.open(io.BytesIO(raw_bytes))
        # Honor EXIF orientation for smartphone photographs
        from PIL import ImageOps

        img = ImageOps.exif_transpose(img)
        rgb_img = img.convert("RGB")
    except (UnidentifiedImageError, OSError, SyntaxError) as exc:
        raise ValueError(f"Could not decode image '{filename}': {exc}") from exc

    width, height = rgb_img.size
    if width < 32 or height < 32:
        raise ValueError(
            f"Image resolution ({width}x{height}) is too small for reliable facial analysis. Minimum 32x32 px."
        )

    metadata = {
        "filename": Path(filename).name,
        "extension": ext.lstrip(".").upper(),
        "width": width,
        "height": height,
        "dimensions": f"{width} × {height} px",
        "size_bytes": size_bytes,
        "size_human": format_file_size(size_bytes),
    }
    return rgb_img, metadata
