"""
NEXUS VISION AI – Intelligent Image Analysis System
Main Application Entry Point (FastAPI + Uvicorn + Futuristic Animated Web GUI).

Runs 100% locally without paid APIs. Prioritizes CPU compatibility while
automatically utilizing CUDA/MPS GPU acceleration when available.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import webbrowser
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from src.age_estimation import AgeEstimator, DEFAULT_AGE_MODEL_ID
from src.clothing_detection import ClothingColorDetector
from src.decision_engine import ConditionalDecisionEngine
from src.emotion_detection import DEFAULT_EMOTION_MODEL_ID, EmotionRecognizer
from src.face_detection import FaceDetector
from src.nationality_handler import NationalityHandler
from src.reporting import generate_csv_report, generate_json_report, generate_pdf_report
from utils.helpers import (
    configure_logging,
    detect_compute_device,
    generate_analysis_id,
    utc_now_iso,
    validate_uploaded_image,
)
from utils.image_processing import (
    bgr_to_pil,
    crop_face_with_margin,
    draw_futuristic_annotations,
    pil_to_bgr,
    pil_to_data_uri,
    resize_for_preview,
)

# ---------------------------------------------------------------------------
# Configuration & Paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"
TEMPLATES_DIR = ASSETS_DIR / "templates"
DATA_DIR = ROOT_DIR / "data"
REPORTS_DIR = ROOT_DIR / "reports"

MODELS_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

logger = configure_logging(logging.INFO)
DEVICE_INFO = detect_compute_device()

# Ephemeral in-memory session store (Privacy by Design: images are NOT saved to disk)
MAX_HISTORY_ITEMS = 40
ANALYSIS_HISTORY: "OrderedDict[str, Dict[str, Any]]" = OrderedDict()
HISTORY_LOCK = threading.Lock()
PIPELINE_LOCK = threading.Lock()


class VisionPipelineManager:
    """
    Coordinates face detection, conditional ML inference, and clothing segmentation.
    Uses lazy model initialization so the GUI starts instantaneously on Windows 11,
    then caches models in memory for fast subsequent analyses.
    """

    def __init__(self) -> None:
        self.face_detector = FaceDetector(models_dir=MODELS_DIR, auto_download=True)
        self.age_estimator = AgeEstimator(
            model_id=DEFAULT_AGE_MODEL_ID,
            device=DEVICE_INFO["device"],
            cache_dir=str(MODELS_DIR / "hf_cache"),
        )
        self.emotion_recognizer = EmotionRecognizer(
            model_id=DEFAULT_EMOTION_MODEL_ID,
            device=DEVICE_INFO["device"],
            cache_dir=str(MODELS_DIR / "hf_cache"),
        )
        self.clothing_detector = ClothingColorDetector(max_clusters=3)

    def status(self) -> Dict[str, Any]:
        return {
            "application": "NEXUS VISION AI – Intelligent Image Analysis System",
            "version": "1.0.0",
            "device": DEVICE_INFO,
            "face_detector": self.face_detector.backend_name,
            "age_model": {
                "id": self.age_estimator.model_id,
                "loaded": self.age_estimator.is_loaded,
            },
            "emotion_model": {
                "id": self.emotion_recognizer.model_id,
                "loaded": self.emotion_recognizer.is_loaded,
                "supported_labels": self.emotion_recognizer.supported_labels,
            },
            "clothing_detector": "OpenCV GrabCut + Skin Masking + CIE Lab K-Means",
            "privacy_mode": "Ephemeral in-memory processing (no permanent image storage)",
        }

    def analyze_image(
        self,
        filename: str,
        raw_bytes: bytes,
        content_type: Optional[str],
        nationality_input: str,
        verification_source: str = "user_metadata",
        custom_nationality: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Execute full conditional vision analysis on a single uploaded photograph."""
        t0 = time.perf_counter()

        # 1. Validate & decode image cleanly
        pil_img, img_meta = validate_uploaded_image(filename, raw_bytes, content_type)
        bgr_img = pil_to_bgr(pil_img)

        # 2. Resolve verified nationality metadata & conditional policy (NEVER visually inferred)
        nat_record = NationalityHandler.resolve(
            nationality_input=nationality_input,
            verification_source=verification_source,
            custom_label=custom_nationality,
        )
        policy = ConditionalDecisionEngine.get_policy(nat_record)

        # 3. Multi-face detection
        detected_faces = self.face_detector.detect(bgr_img)
        all_bboxes = [tuple(f["bbox"]) for f in detected_faces]

        face_results: List[Dict[str, Any]] = []
        clothing_boxes: List[Optional[tuple]] = []

        # 4. Run ONLY the required models per conditional policy for each detected face
        with PIPELINE_LOCK:
            for idx, face in enumerate(detected_faces, start=1):
                bbox = face["bbox"]
                face_crop = crop_face_with_margin(pil_img, tuple(bbox), margin_ratio=0.22)
                thumb = face_crop.copy()
                thumb.thumbnail((200, 200))
                face_crop_uri = pil_to_data_uri(thumb, fmt="JPEG", quality=88)

                # Emotion is supported across all categories
                emotion_res = self.emotion_recognizer.predict(face_crop)

                # Age estimation ONLY when authorized by policy (Indian, United States)
                age_res = None
                if policy.show_age:
                    age_res = self.age_estimator.predict(face_crop)

                # Clothing colour detection ONLY when authorized by policy (Indian, African)
                clothing_res = None
                cloth_box = None
                if policy.show_dress_colour:
                    clothing_res = self.clothing_detector.detect(
                        bgr_img, tuple(bbox), all_face_bboxes=all_bboxes
                    )
                    if clothing_res.get("roi_bbox"):
                        cloth_box = tuple(clothing_res["roi_bbox"])
                clothing_boxes.append(cloth_box)

                face_payload = ConditionalDecisionEngine.build_face_payload(
                    face_index=idx,
                    bbox=bbox,
                    detection_confidence=face["confidence"],
                    face_crop_uri=face_crop_uri,
                    nationality_record=nat_record,
                    policy=policy,
                    emotion_result=emotion_res,
                    age_result=age_res,
                    clothing_result=clothing_res,
                )
                face_results.append(face_payload)

        # 5. Render annotated preview (bounding boxes + optional clothing ROI)
        annotated_bgr = draw_futuristic_annotations(
            bgr_img,
            detected_faces,
            clothing_boxes=clothing_boxes if policy.show_dress_colour else None,
        )
        original_preview = resize_for_preview(pil_img, max_side=1200)
        annotated_preview = resize_for_preview(bgr_to_pil(annotated_bgr), max_side=1200)

        elapsed_ms = int(round((time.perf_counter() - t0) * 1000))
        analysis_id = generate_analysis_id()

        warning_msg = None
        if len(detected_faces) == 0:
            warning_msg = (
                "No human face was detected in this image. Please upload a clearer, "
                "well-lit front-facing photograph where the person's face is unobstructed."
            )

        record: Dict[str, Any] = {
            "analysis_id": analysis_id,
            "timestamp_utc": utc_now_iso(),
            "image_metadata": img_meta,
            "face_detector": self.face_detector.backend_name,
            "faces_detected": len(detected_faces),
            "warning": warning_msg,
            "processing_time_ms": elapsed_ms,
            "verified_nationality": nat_record.to_dict(),
            "policy": policy.to_dict(),
            "faces": face_results,
            "original_image_uri": pil_to_data_uri(original_preview, fmt="JPEG", quality=88),
            "annotated_image_uri": pil_to_data_uri(annotated_preview, fmt="JPEG", quality=90),
        }

        with HISTORY_LOCK:
            ANALYSIS_HISTORY[analysis_id] = record
            ANALYSIS_HISTORY.move_to_end(analysis_id, last=False)
            while len(ANALYSIS_HISTORY) > MAX_HISTORY_ITEMS:
                ANALYSIS_HISTORY.popitem(last=True)

        return record


# ---------------------------------------------------------------------------
# FastAPI App Initialization
# ---------------------------------------------------------------------------
app = FastAPI(
    title="NEXUS VISION AI – Intelligent Image Analysis System",
    version="1.0.0",
    description="Responsible, modular computer vision application with conditional inference.",
)

app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")
pipeline = VisionPipelineManager()


@app.get("/", response_class=HTMLResponse)
async def serve_dashboard() -> HTMLResponse:
    """Serve the futuristic animated NEXUS VISION AI dashboard."""
    index_path = TEMPLATES_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=500, detail="Dashboard template missing.")
    return HTMLResponse(content=index_path.read_text(encoding="utf-8"))


@app.get("/api/health")
async def api_health() -> JSONResponse:
    """Return runtime status, compute device, model loading state, and session stats."""
    with HISTORY_LOCK:
        total_analyses = len(ANALYSIS_HISTORY)
        total_faces = sum(item.get("faces_detected", 0) for item in ANALYSIS_HISTORY.values())
        avg_ms = (
            int(
                sum(item.get("processing_time_ms", 0) for item in ANALYSIS_HISTORY.values())
                / total_analyses
            )
            if total_analyses > 0
            else 0
        )

    info = pipeline.status()
    info["stats"] = {
        "total_analyses": total_analyses,
        "total_faces_detected": total_faces,
        "avg_processing_ms": avg_ms,
    }
    return JSONResponse(content=info)


@app.post("/api/preload")
async def api_preload_models() -> JSONResponse:
    """Optional endpoint to warm up pretrained Hugging Face models on demand."""
    try:
        with PIPELINE_LOCK:
            pipeline.emotion_recognizer.load()
            pipeline.age_estimator.load()
        return JSONResponse(content={"status": "ready", "details": pipeline.status()})
    except Exception as exc:
        logger.exception("Failed to preload pretrained models.")
        raise HTTPException(status_code=500, detail=f"Model loading failed: {exc}") from exc


@app.post("/api/analyze")
async def api_analyze(
    files: List[UploadFile] = File(...),
    metadata_json: str = Form("[]"),
) -> JSONResponse:
    """
    Analyze one or multiple uploaded photographs with per-image verified nationality metadata.

    `metadata_json` is a JSON list aligned with `files`:
      [{"nationality": "Indian", "verification_source": "user_metadata", "custom_nationality": ""}, ...]
    """
    if not files:
        raise HTTPException(status_code=400, detail="Please upload at least one image.")

    try:
        meta_list = json.loads(metadata_json)
        if not isinstance(meta_list, list):
            meta_list = []
    except json.JSONDecodeError:
        meta_list = []

    results: List[Dict[str, Any]] = []
    errors: List[Dict[str, str]] = []

    for idx, upload in enumerate(files):
        raw_bytes = await upload.read()
        meta = meta_list[idx] if idx < len(meta_list) and isinstance(meta_list[idx], dict) else {}
        nat_val = str(meta.get("nationality", "Unknown"))
        src_val = str(meta.get("verification_source", "user_metadata"))
        custom_val = str(meta.get("custom_nationality", "")).strip() or None

        try:
            record = pipeline.analyze_image(
                filename=upload.filename or f"upload_{idx + 1}.jpg",
                raw_bytes=raw_bytes,
                content_type=upload.content_type,
                nationality_input=nat_val,
                verification_source=src_val,
                custom_nationality=custom_val,
            )
            results.append(record)
        except ValueError as ve:
            errors.append({"filename": upload.filename or f"image_{idx + 1}", "error": str(ve)})
        except Exception as exc:
            logger.exception("Unexpected error analyzing %s", upload.filename)
            errors.append(
                {
                    "filename": upload.filename or f"image_{idx + 1}",
                    "error": (
                        f"Inference error: {exc}. If this is your first run, ensure internet "
                        "access is available to download pretrained Hugging Face weights or run "
                        "`python download_models.py`."
                    ),
                }
            )

    if not results and errors:
        raise HTTPException(status_code=400, detail=errors[0]["error"])

    return JSONResponse(
        content={
            "status": "completed",
            "processed_count": len(results),
            "error_count": len(errors),
            "results": results,
            "errors": errors,
        }
    )


@app.get("/api/history")
async def api_history() -> JSONResponse:
    """Return lightweight summary list of current ephemeral session history."""
    with HISTORY_LOCK:
        summaries = [
            {
                "analysis_id": rec["analysis_id"],
                "timestamp_utc": rec["timestamp_utc"],
                "filename": rec["image_metadata"]["filename"],
                "dimensions": rec["image_metadata"]["dimensions"],
                "faces_detected": rec["faces_detected"],
                "nationality_label": rec["verified_nationality"]["display_label"],
                "policy_code": rec["policy"]["policy_code"],
                "processing_time_ms": rec["processing_time_ms"],
                "thumbnail_uri": rec["annotated_image_uri"],
            }
            for rec in ANALYSIS_HISTORY.values()
        ]
    return JSONResponse(content={"history": summaries})


@app.get("/api/history/{analysis_id}")
async def api_get_analysis(analysis_id: str) -> JSONResponse:
    """Retrieve a full analysis record from ephemeral session memory."""
    with HISTORY_LOCK:
        record = ANALYSIS_HISTORY.get(analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return JSONResponse(content=record)


@app.delete("/api/history/{analysis_id}")
async def api_delete_analysis(analysis_id: str) -> JSONResponse:
    """Delete a single analysis record from memory immediately."""
    with HISTORY_LOCK:
        removed = ANALYSIS_HISTORY.pop(analysis_id, None)
    if not removed:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")
    return JSONResponse(content={"status": "deleted", "analysis_id": analysis_id})


@app.post("/api/history/clear")
async def api_clear_history() -> JSONResponse:
    """Privacy reset: immediately purge all in-memory images and analysis history."""
    with HISTORY_LOCK:
        count = len(ANALYSIS_HISTORY)
        ANALYSIS_HISTORY.clear()
    return JSONResponse(
        content={"status": "cleared", "deleted_records": count}
    )


@app.get("/api/report/{analysis_id}/{fmt}")
async def api_download_report(analysis_id: str, fmt: str) -> Response:
    """Download an analysis report as PDF, JSON, or CSV."""
    with HISTORY_LOCK:
        record = ANALYSIS_HISTORY.get(analysis_id)
    if not record:
        raise HTTPException(status_code=404, detail=f"Analysis '{analysis_id}' not found.")

    fmt_clean = fmt.lower().strip()
    if fmt_clean == "pdf":
        data = generate_pdf_report(record)
        return Response(
            content=data,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="nexus_report_{analysis_id}.pdf"'},
        )
    if fmt_clean == "json":
        data = generate_json_report(record)
        return Response(
            content=data,
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="nexus_report_{analysis_id}.json"'},
        )
    if fmt_clean == "csv":
        data = generate_csv_report(record)
        return Response(
            content=data,
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": f'attachment; filename="nexus_report_{analysis_id}.csv"'},
        )
    raise HTTPException(status_code=400, detail="Unsupported format. Choose pdf, json, or csv.")


@app.get("/api/evaluation")
async def api_evaluation() -> JSONResponse:
    """
    Return real local evaluation results if `data/eval_results.json` has been
    generated by `eval/evaluate_models.py`, alongside published reference model cards.
    Never fabricates or invents evaluation metrics.
    """
    local_eval_path = DATA_DIR / "eval_results.json"
    local_results = None
    if local_eval_path.exists():
        try:
            local_results = json.loads(local_eval_path.read_text(encoding="utf-8"))
        except Exception:
            local_results = None

    published_references = [
        {
            "module": "Face Detection",
            "model": "OpenCV YuNet (face_detection_yunet_2023mar.onnx)",
            "source_benchmark": "WIDER FACE Validation (OpenCV Zoo Official Card)",
            "reported_metrics": "AP Easy: 0.834 | AP Medium: 0.824 | AP Hard: 0.708",
            "notes": "Lightweight millisecond DNN detector with 5 facial landmarks.",
        },
        {
            "module": "Facial Expression Recognition",
            "model": DEFAULT_EMOTION_MODEL_ID,
            "source_benchmark": "FER-2013 + MMI + AffectNet Eval Set (Model Card)",
            "reported_metrics": "Eval Accuracy: 84.34% | Eval Loss: 0.4503 (7 classes)",
            "notes": "Estimates visible facial expressions only; subject to lighting, occlusion, and dataset bias.",
        },
        {
            "module": "Age Estimation",
            "model": DEFAULT_AGE_MODEL_ID,
            "source_benchmark": "FairFace Validation (9 Age Brackets)",
            "reported_metrics": "Bracket classification across 9 age groups (0–2 to 70+)",
            "notes": "Run `python eval/evaluate_models.py` on a consented local test set to compute task-specific Precision, Recall, F1, and Confusion Matrix.",
        },
        {
            "module": "Nationality Handling",
            "model": "Deterministic Verified Metadata Engine (No Visual ML)",
            "source_benchmark": "Policy-Enforced Exact Matching",
            "reported_metrics": "Not applicable — nationality is never visually predicted",
            "notes": "Strictly avoids appearance-based ethnicity, citizenship, or skin-tone inference.",
        },
    ]
    return JSONResponse(
        content={
            "local_evaluation_available": local_results is not None,
            "local_evaluation": local_results,
            "published_references": published_references,
            "how_to_evaluate": "python eval/evaluate_models.py --task emotion --csv data/my_test_labels.csv",
        }
    )


def _open_browser_delayed(url: str, delay_sec: float = 1.6) -> None:
    time.sleep(delay_sec)
    try:
        webbrowser.open(url)
    except Exception:
        pass


if __name__ == "__main__":
    host = os.environ.get("NEXUS_HOST", "127.0.0.1")
    port = int(os.environ.get("NEXUS_PORT", "8000"))
    url = f"http://{host}:{port}"

    logger.info("=" * 68)
    logger.info("  NEXUS VISION AI – Intelligent Image Analysis System")
    logger.info("  Dashboard URL : %s", url)
    logger.info("  Compute Device: %s", DEVICE_INFO["device_name"])
    logger.info("  Privacy Mode  : Ephemeral in-memory processing (Zero disk retention)")
    logger.info("=" * 68)

    if os.environ.get("NEXUS_NO_BROWSER", "0") != "1":
        threading.Thread(target=_open_browser_delayed, args=(url,), daemon=True).start()

    uvicorn.run(app, host=host, port=port, log_level="info")
