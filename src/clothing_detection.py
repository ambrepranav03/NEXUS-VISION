"""
Clothing / Dress Colour Detection Module.

Uses OpenCV anatomical torso localization, GrabCut foreground segmentation,
YCrCb/HSV skin-pixel exclusion, and CIE Lab K-Means clustering (Scikit-learn)
to isolate garment regions rather than sampling the full image.
Handles complex backgrounds and multicoloured outfits accurately.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from sklearn.cluster import KMeans

from utils.image_processing import bgr_to_pil, pil_to_data_uri

logger = logging.getLogger("nexus_vision_ai.clothing_detection")

# Curated fashion & CSS color vocabulary (Name -> RGB) for perceptual CIE Lab matching
NAMED_COLORS_RGB: Dict[str, Tuple[int, int, int]] = {
    "Jet Black": (20, 20, 24),
    "Charcoal Gray": (54, 58, 66),
    "Slate Gray": (108, 117, 130),
    "Silver Gray": (176, 182, 190),
    "Ivory White": (244, 242, 236),
    "Pure White": (250, 250, 252),
    "Cream Beige": (228, 212, 188),
    "Warm Khaki": (189, 166, 128),
    "Camel Tan": (176, 132, 86),
    "Chocolate Brown": (92, 56, 36),
    "Espresso Brown": (58, 36, 26),
    "Crimson Red": (196, 30, 48),
    "Ruby Red": (158, 22, 42),
    "Scarlet Red": (222, 49, 45),
    "Maroon / Burgundy": (112, 24, 42),
    "Coral Pink": (235, 112, 108),
    "Blush Pink": (238, 178, 190),
    "Hot Pink / Magenta": (214, 44, 136),
    "Rose Mauve": (178, 106, 134),
    "Burnt Orange": (204, 88, 34),
    "Tangerine Orange": (238, 128, 38),
    "Peach": (244, 186, 148),
    "Mustard Yellow": (212, 166, 38),
    "Golden Yellow": (238, 198, 48),
    "Lemon Yellow": (244, 232, 92),
    "Olive Green": (102, 114, 48),
    "Sage Green": (146, 172, 138),
    "Forest Green": (34, 86, 52),
    "Emerald Green": (24, 146, 92),
    "Mint Green": (142, 218, 182),
    "Teal / Peacock": (22, 124, 132),
    "Turquoise / Cyan": (42, 184, 206),
    "Sky Blue": (118, 184, 236),
    "Denim Blue": (66, 104, 152),
    "Royal Blue": (36, 84, 196),
    "Cobalt Blue": (28, 62, 158),
    "Navy Blue": (24, 38, 78),
    "Indigo": (64, 52, 138),
    "Royal Purple": (114, 52, 164),
    "Lavender": (178, 152, 214),
    "Plum / Aubergine": (88, 36, 84),
}


def _precompute_named_lab() -> Tuple[List[str], np.ndarray]:
    names = list(NAMED_COLORS_RGB.keys())
    rgb_arr = np.array([NAMED_COLORS_RGB[n] for n in names], dtype=np.uint8).reshape(-1, 1, 3)
    lab_arr = cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return names, lab_arr


_COLOR_NAMES, _COLOR_LAB_TABLE = _precompute_named_lab()


def rgb_to_hex(rgb: Tuple[int, int, int]) -> str:
    return "#{:02X}{:02X}{:02X}".format(int(rgb[0]), int(rgb[1]), int(rgb[2]))


def nearest_color_name(rgb: Tuple[int, int, int]) -> str:
    """Match an RGB tuple to the perceptually closest named clothing color in CIE Lab space."""
    pixel = np.array([[[int(rgb[0]), int(rgb[1]), int(rgb[2])]]], dtype=np.uint8)
    lab = cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB).reshape(1, 3).astype(np.float32)
    dists = np.linalg.norm(_COLOR_LAB_TABLE - lab, axis=1)
    return _COLOR_NAMES[int(np.argmin(dists))]


class ClothingColorDetector:
    """
    Detects dominant garment colour(s) beneath a detected human face using:
    1. Anatomical upper-torso ROI estimation (aware of neighboring faces)
    2. GrabCut foreground extraction to suppress complex backgrounds
    3. YCrCb + HSV skin-region exclusion so neck/chest skin is ignored
    4. CIE Lab K-Means clustering to rank primary & secondary garment colours
    """

    def __init__(self, max_clusters: int = 3) -> None:
        self.max_clusters = max_clusters

    @staticmethod
    def estimate_clothing_roi(
        img_shape: Tuple[int, int],
        face_bbox: Tuple[int, int, int, int],
        all_face_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Compute the probable upper-torso clothing bounding box directly below a face.
        Returns (x, y, w, h) or None if the face sits right at the bottom edge of the frame.
        """
        img_h, img_w = img_shape[:2]
        fx, fy, fw, fh = face_bbox

        # Start slightly below chin to clear jaw/neck; extend downward across upper torso
        top = int(fy + fh * 1.18)
        bottom = int(min(img_h, fy + fh * 3.15))

        # Horizontal span wider than head to capture shoulders/shirt, narrower than full frame
        center_x = fx + fw / 2.0
        half_width = fw * 0.95
        left = int(max(0, center_x - half_width))
        right = int(min(img_w, center_x + half_width))

        # Prevent overlap with neighboring faces horizontally in group photos
        if all_face_bboxes:
            for other in all_face_bboxes:
                if tuple(other) == tuple(face_bbox):
                    continue
                ox, oy, ow, oh = other
                other_cx = ox + ow / 2.0
                # If neighbor is roughly at similar vertical level, split midpoint
                if abs(oy - fy) < fh * 1.5:
                    midpoint = int((center_x + other_cx) / 2.0)
                    if other_cx < center_x:
                        left = max(left, midpoint)
                    else:
                        right = min(right, midpoint)

        roi_w = right - left
        roi_h = bottom - top

        if roi_h < 20 or roi_w < 20 or top >= img_h - 10:
            return None
        return (left, top, roi_w, roi_h)

    @staticmethod
    def _segment_garment_mask(roi_bgr: np.ndarray) -> np.ndarray:
        """
        Create a binary mask (255 = garment pixel, 0 = background/skin) inside the torso ROI.
        """
        h, w = roi_bgr.shape[:2]
        # Resize ROI for consistent fast GrabCut performance
        scale = 1.0
        if max(h, w) > 220:
            scale = 220.0 / float(max(h, w))
            small = cv2.resize(roi_bgr, (max(16, int(w * scale)), max(16, int(h * scale))))
        else:
            small = roi_bgr.copy()

        sh, sw = small.shape[:2]
        fg_mask = np.zeros((sh, sw), dtype=np.uint8)

        # Run GrabCut with probable foreground in center chest and probable background on edges
        try:
            gc_mask = np.full((sh, sw), cv2.GC_PR_BGD, dtype=np.uint8)
            mx = max(2, int(sw * 0.16))
            my_top = max(2, int(sh * 0.08))
            my_bot = max(2, int(sh * 0.08))
            gc_mask[my_top : max(my_top + 2, sh - my_bot), mx : max(mx + 2, sw - mx)] = (
                cv2.GC_PR_FGD
            )
            # Core center chest is very likely garment
            cx1, cx2 = int(sw * 0.30), int(sw * 0.70)
            cy1, cy2 = int(sh * 0.25), int(sh * 0.80)
            if cx2 > cx1 and cy2 > cy1:
                gc_mask[cy1:cy2, cx1:cx2] = cv2.GC_FGD

            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            cv2.grabCut(small, gc_mask, None, bgd_model, fgd_model, 3, cv2.GC_INIT_WITH_MASK)
            fg_mask = np.where(
                (gc_mask == cv2.GC_FGD) | (gc_mask == cv2.GC_PR_FGD), 255, 0
            ).astype(np.uint8)
        except Exception:
            # Safe central elliptical torso mask fallback
            cv2.ellipse(
                fg_mask,
                (sw // 2, int(sh * 0.55)),
                (int(sw * 0.38), int(sh * 0.42)),
                0,
                0,
                360,
                255,
                -1,
            )

        # Exclude probable skin pixels (neck/collarbone/hands) using YCrCb + HSV intersection
        ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
        skin_ycrcb = cv2.inRange(ycrcb, np.array([45, 135, 85]), np.array([255, 175, 128]))
        skin_hsv = cv2.inRange(hsv, np.array([0, 35, 50]), np.array([25, 185, 255]))
        skin_mask = cv2.bitwise_and(skin_ycrcb, skin_hsv)

        # Only subtract skin if plenty of non-skin garment pixels remain (protects tan/peach clothes!)
        non_skin_fg = cv2.bitwise_and(fg_mask, cv2.bitwise_not(skin_mask))
        if int(np.count_nonzero(non_skin_fg)) >= max(80, int(0.18 * sh * sw)):
            final_mask = non_skin_fg
        elif int(np.count_nonzero(fg_mask)) >= max(60, int(0.10 * sh * sw)):
            final_mask = fg_mask
        else:
            # Center chest fallback if foreground mask collapsed
            final_mask = np.zeros((sh, sw), dtype=np.uint8)
            final_mask[int(sh * 0.2) : int(sh * 0.85), int(sw * 0.2) : int(sw * 0.8)] = 255

        # Morphological cleanup
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        final_mask = cv2.morphologyEx(final_mask, cv2.MORPH_OPEN, kernel)

        if scale != 1.0:
            final_mask = cv2.resize(final_mask, (w, h), interpolation=cv2.INTER_NEAREST)
        return final_mask

    def detect(
        self,
        bgr_image: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        all_face_bboxes: Optional[List[Tuple[int, int, int, int]]] = None,
    ) -> Dict[str, Any]:
        """
        Detect dominant clothing colours for a given person's face bounding box.
        """
        roi_box = self.estimate_clothing_roi(bgr_image.shape[:2], face_bbox, all_face_bboxes)
        if roi_box is None:
            return {
                "detected": False,
                "dominant_color_name": "Unavailable (No clothing region visible)",
                "hex": "#475569",
                "rgb": [71, 85, 105],
                "is_multicolored": False,
                "palette": [],
                "roi_bbox": None,
                "roi_preview_uri": None,
                "note": (
                    "The photograph is tightly cropped around the face; no upper-torso "
                    "clothing region could be reliably segmented."
                ),
            }

        x, y, w, h = roi_box
        roi_bgr = bgr_image[y : y + h, x : x + w]
        mask = self._segment_garment_mask(roi_bgr)

        # Extract masked RGB pixels
        roi_rgb = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2RGB)
        pixels_rgb = roi_rgb[mask > 0]
        if len(pixels_rgb) < 40:
            pixels_rgb = roi_rgb.reshape(-1, 3)

        # Subsample up to 4000 pixels deterministically for fast K-Means clustering
        if len(pixels_rgb) > 4000:
            step = max(1, len(pixels_rgb) // 4000)
            pixels_rgb = pixels_rgb[::step]

        # Cluster in perceptually uniform CIE Lab color space
        pixels_lab = cv2.cvtColor(pixels_rgb.reshape(-1, 1, 3), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)

        n_unique = len(np.unique(pixels_rgb, axis=0))
        k = min(self.max_clusters, max(1, n_unique))

        kmeans = KMeans(n_clusters=k, n_init=8, random_state=42)
        labels = kmeans.fit_predict(pixels_lab)
        counts = np.bincount(labels, minlength=k)
        total = float(counts.sum())

        # Convert cluster centroids back from Lab to RGB and merge clusters with identical color names
        merged: Dict[str, Dict[str, Any]] = {}
        for cluster_idx in np.argsort(counts)[::-1]:
            share = float(counts[cluster_idx]) / total
            if share < 0.06:
                continue
            centroid_lab = np.clip(kmeans.cluster_centers_[cluster_idx], 0, 255).astype(np.uint8).reshape(1, 1, 3)
            centroid_rgb = cv2.cvtColor(centroid_lab, cv2.COLOR_LAB2RGB).reshape(3)
            rgb_tuple = (int(centroid_rgb[0]), int(centroid_rgb[1]), int(centroid_rgb[2]))
            cname = nearest_color_name(rgb_tuple)
            if cname in merged:
                merged[cname]["coverage"] += share
            else:
                merged[cname] = {
                    "name": cname,
                    "rgb": list(rgb_tuple),
                    "hex": rgb_to_hex(rgb_tuple),
                    "coverage": share,
                }

        palette = sorted(merged.values(), key=lambda p: p["coverage"], reverse=True)
        if not palette:
            mean_rgb = tuple(int(v) for v in pixels_rgb.mean(axis=0))
            palette = [
                {
                    "name": nearest_color_name(mean_rgb),
                    "rgb": list(mean_rgb),
                    "hex": rgb_to_hex(mean_rgb),
                    "coverage": 1.0,
                }
            ]

        # Normalize percentages to sum to 100%
        cov_sum = sum(p["coverage"] for p in palette)
        for p in palette:
            p["percentage"] = round((p["coverage"] / cov_sum) * 100.0, 1)
            del p["coverage"]

        dominant = palette[0]
        is_multicolored = len(palette) >= 2 and palette[1]["percentage"] >= 22.0

        # Build a clean visual preview highlighting segmented garment pixels
        vis_bgr = roi_bgr.copy()
        dimmed = (vis_bgr.astype(np.float32) * 0.28).astype(np.uint8)
        vis_bgr = np.where(mask[:, :, None] > 0, vis_bgr, dimmed)
        roi_pil = bgr_to_pil(vis_bgr)
        roi_pil.thumbnail((240, 240), Image.Resampling.LANCZOS)

        return {
            "detected": True,
            "dominant_color_name": dominant["name"],
            "rgb": dominant["rgb"],
            "hex": dominant["hex"],
            "dominant_percentage": dominant["percentage"],
            "is_multicolored": is_multicolored,
            "pattern_summary": (
                f"Multicoloured ({palette[0]['name']} & {palette[1]['name']})"
                if is_multicolored
                else f"Primarily {dominant['name']}"
            ),
            "palette": palette,
            "roi_bbox": list(roi_box),
            "roi_preview_uri": pil_to_data_uri(roi_pil, fmt="JPEG", quality=88),
            "segmentation_method": "GrabCut Torso Segmentation + Skin Masking + CIE Lab K-Means",
        }
