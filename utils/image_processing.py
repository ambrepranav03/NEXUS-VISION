"""
Image preprocessing, annotation, cropping, and Base64 serialization utilities.
"""

from __future__ import annotations

import base64
import io
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


def pil_to_bgr(pil_image: Image.Image) -> np.ndarray:
    """Convert an RGB PIL Image into an OpenCV BGR NumPy array."""
    rgb = np.array(pil_image.convert("RGB"), dtype=np.uint8)
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def bgr_to_pil(bgr_image: np.ndarray) -> Image.Image:
    """Convert an OpenCV BGR NumPy array into an RGB PIL Image."""
    rgb = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def pil_to_data_uri(pil_image: Image.Image, fmt: str = "JPEG", quality: int = 90) -> str:
    """Encode a PIL Image as a browser-ready Base64 Data URI."""
    buf = io.BytesIO()
    save_img = pil_image.convert("RGB") if fmt.upper() == "JPEG" else pil_image
    save_img.save(buf, format=fmt, quality=quality)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    mime = "image/jpeg" if fmt.upper() == "JPEG" else f"image/{fmt.lower()}"
    return f"data:{mime};base64,{encoded}"


def resize_for_preview(pil_image: Image.Image, max_side: int = 1280) -> Image.Image:
    """Resize large images proportionally for fast dashboard rendering."""
    w, h = pil_image.size
    longest = max(w, h)
    if longest <= max_side:
        return pil_image.copy()
    scale = max_side / float(longest)
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    return pil_image.resize(new_size, Image.Resampling.LANCZOS)


def crop_face_with_margin(
    pil_image: Image.Image,
    bbox: Tuple[int, int, int, int],
    margin_ratio: float = 0.22,
) -> Image.Image:
    """
    Crop a face bounding box with a proportional margin for ViT inference.
    ViT models trained on FairFace/FER benefit from slight head/chin context.
    """
    img_w, img_h = pil_image.size
    x, y, w, h = bbox
    pad_x = int(w * margin_ratio)
    pad_y = int(h * margin_ratio)

    x1 = max(0, x - pad_x)
    y1 = max(0, y - pad_y)
    x2 = min(img_w, x + w + pad_x)
    y2 = min(img_h, y + h + pad_y)

    if x2 <= x1 or y2 <= y1:
        return pil_image.crop((max(0, x), max(0, y), min(img_w, x + max(1, w)), min(img_h, y + max(1, h))))
    return pil_image.crop((x1, y1, x2, y2))


def draw_futuristic_annotations(
    bgr_image: np.ndarray,
    faces: List[Dict[str, Any]],
    clothing_boxes: Optional[List[Optional[Tuple[int, int, int, int]]]] = None,
) -> np.ndarray:
    """
    Render sleek neon-cyan face bounding boxes, corner brackets, landmark dots,
    face index pills, and optional purple clothing ROI boxes onto a copy of the image.
    """
    annotated = bgr_image.copy()
    img_h, img_w = annotated.shape[:2]
    thickness = max(2, int(round(min(img_w, img_h) / 360)))
    font_scale = max(0.55, min(1.1, min(img_w, img_h) / 900.0))

    # Neon palette in BGR
    cyan = (238, 211, 34)       # #22D3EE
    purple = (246, 92, 139)     # #8B5CF6
    blue = (246, 130, 59)       # #3B82F6
    dark_bg = (22, 11, 9)       # Deep obsidian pill

    for idx, face in enumerate(faces):
        x, y, w, h = face["bbox"]
        conf = face.get("confidence", 0.0)
        x1, y1, x2, y2 = x, y, x + w, y + h

        # Subtle glowing outer rectangle
        overlay = annotated.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), blue, thickness + 3)
        cv2.addWeighted(overlay, 0.28, annotated, 0.72, 0, annotated)

        # Thin inner bounding frame
        cv2.rectangle(annotated, (x1, y1), (x2, y2), cyan, max(1, thickness - 1))

        # Futuristic corner brackets
        corner = max(12, min(w, h) // 5)
        b_thick = thickness + 1
        # Top-left
        cv2.line(annotated, (x1, y1), (x1 + corner, y1), cyan, b_thick)
        cv2.line(annotated, (x1, y1), (x1, y1 + corner), cyan, b_thick)
        # Top-right
        cv2.line(annotated, (x2, y1), (x2 - corner, y1), cyan, b_thick)
        cv2.line(annotated, (x2, y1), (x2, y1 + corner), cyan, b_thick)
        # Bottom-left
        cv2.line(annotated, (x1, y2), (x1 + corner, y2), cyan, b_thick)
        cv2.line(annotated, (x1, y2), (x1, y2 - corner), cyan, b_thick)
        # Bottom-right
        cv2.line(annotated, (x2, y2), (x2 - corner, y2), cyan, b_thick)
        cv2.line(annotated, (x2, y2), (x2, y2 - corner), cyan, b_thick)

        # Optional 5-point facial landmarks (from YuNet)
        for lx, ly in face.get("landmarks", []):
            cv2.circle(annotated, (int(lx), int(ly)), max(2, thickness), purple, -1)

        # Label pill above bounding box
        label = f"FACE #{idx + 1} | {conf * 100:.0f}%"
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, max(1, thickness)
        )
        pill_y1 = max(0, y1 - th - 14)
        pill_y2 = pill_y1 + th + 12
        pill_x1 = max(0, x1)
        pill_x2 = min(img_w, pill_x1 + tw + 16)

        pill_overlay = annotated.copy()
        cv2.rectangle(pill_overlay, (pill_x1, pill_y1), (pill_x2, pill_y2), dark_bg, -1)
        cv2.addWeighted(pill_overlay, 0.82, annotated, 0.18, 0, annotated)
        cv2.rectangle(annotated, (pill_x1, pill_y1), (pill_x2, pill_y2), cyan, 1)
        cv2.putText(
            annotated,
            label,
            (pill_x1 + 8, pill_y2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            max(1, thickness),
            cv2.LINE_AA,
        )

        # Optional clothing ROI visualization box (dashed purple border)
        if clothing_boxes and idx < len(clothing_boxes) and clothing_boxes[idx] is not None:
            cx, cy, cw, ch = clothing_boxes[idx]  # type: ignore[misc]
            cx1, cy1, cx2, cy2 = cx, cy, cx + cw, cy + ch
            cloth_overlay = annotated.copy()
            cv2.rectangle(cloth_overlay, (cx1, cy1), (cx2, cy2), purple, -1)
            cv2.addWeighted(cloth_overlay, 0.12, annotated, 0.88, 0, annotated)
            cv2.rectangle(annotated, (cx1, cy1), (cx2, cy2), purple, max(1, thickness))
            c_label = f"CLOTHING ROI #{idx + 1}"
            (ctw, cth), _ = cv2.getTextSize(
                c_label, cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.8, 1
            )
            cv2.rectangle(
                annotated,
                (cx1, max(0, cy1)),
                (min(img_w, cx1 + ctw + 12), min(img_h, cy1 + cth + 10)),
                dark_bg,
                -1,
            )
            cv2.putText(
                annotated,
                c_label,
                (cx1 + 6, min(img_h - 4, cy1 + cth + 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale * 0.8,
                (235, 200, 255),
                1,
                cv2.LINE_AA,
            )

    return annotated
