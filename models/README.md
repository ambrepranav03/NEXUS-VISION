# Pretrained Models Directory

NEXUS VISION AI keeps pretrained model weights cleanly separated from datasets and application code.

When you run `python download_models.py` (or perform your first analysis), the following open-source models are cached inside this directory:

1. **Face Detection (OpenCV YuNet ONNX):**
   - File: `models/face_detection_yunet_2023mar.onnx`
   - Source: OpenCV Zoo (`opencv/face_detection_yunet`)
   - Offline Fallback: Built-in OpenCV Haar Cascade (`haarcascade_frontalface_default.xml`)

2. **Facial Expression Recognition (Vision Transformer):**
   - Model ID: `mo-thecreator/vit-Facial-Expression-Recognition` (Apache-2.0)
   - Cache Path: `models/hf_cache/`
   - Supported Labels: Angry, Disgust, Fearful, Happy, Neutral, Sad, Surprised

3. **Age Estimation (Vision Transformer):**
   - Model ID: `nateraw/vit-age-classifier` (Fine-tuned on FairFace)
   - Cache Path: `models/hf_cache/`
   - Output: 9 age brackets converted into expected approximate age + uncertainty interval

4. **Nationality Handling:**
   - **No visual ML model is used.** Nationality is resolved strictly from verified user or trusted dataset metadata.
