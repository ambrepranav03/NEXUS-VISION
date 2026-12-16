# NEXUS VISION AI – Intelligent Image Analysis System

NEXUS VISION AI is a computer vision application with an interactive GUI that previews uploaded photographs, detects faces, and predicts nationality and facial emotion. Based on the detected nationality category, a conditional rule engine dynamically displays additional insights—showing estimated age and dress colour for Indian individuals, age for United States individuals, dress colour for African individuals, and only nationality and emotion for all other nationalities.

A complete, locally-hosted, Responsible AI computer vision application featuring multi-face detection, pretrained Vision Transformer emotion & approximate age estimation, OpenCV garment colour segmentation, a modular conditional decision engine, PDF/JSON/CSV report generation, and a futuristic animated dark-mode dashboard.

---

## 1. Key Capabilities & Conditional Policy Engine

NEXUS VISION AI strictly enforces Responsible AI principles: **nationality, ethnicity, and citizenship are never predicted or inferred from facial appearance or skin tone.** Nationality is accepted exclusively through verified user-provided metadata or a trusted labelled dataset.

| Verified Nationality | Nationality Display | Estimated Age | Apparent Emotion | Dress Colour |
| :--- | :--- | :---: | :---: | :---: |
| **Indian** | `Nationality: Indian` | Displayed | Displayed | Displayed |
| **United States** | `Nationality: United States` | Displayed | Displayed | *Omitted* |
| **African Category** | `Nationality category: African` | *Omitted* | Displayed | Displayed |
| **Other (Verified)** | `Nationality: <Verified>` | *Omitted* | Displayed | *Omitted* |
| **Unknown / Not provided** | `Nationality unknown` | *Omitted* | Displayed | *Omitted* |

---

## 2. Project Structure

```text
nexus_vision_ai/
├── app.py                     # FastAPI backend server & local browser launcher
├── download_models.py         # Pre-cache OpenCV YuNet + Hugging Face ViT weights
├── requirements.txt           # All Python dependencies (CPU & GPU compatible)
├── run_windows.bat            # One-click Windows 11 virtual env setup & launcher
├── README.md                  # Full documentation & installation guide
├── .vscode/
│   └── launch.json            # VS Code F5 Run/Debug configurations
├── src/
│   ├── face_detection.py      # OpenCV YuNet DNN face detector (+ Haar fallback)
│   ├── nationality_handler.py # Verified nationality metadata resolver (no visual ML)
│   ├── age_estimation.py      # Hugging Face ViT age estimator + uncertainty interval
│   ├── emotion_detection.py   # Hugging Face 7-class ViT expression recognizer
│   ├── clothing_detection.py  # GrabCut torso segmentation + skin mask + Lab K-Means
│   ├── decision_engine.py     # Modular conditional policy & payload filter
│   └── reporting.py           # Branded PDF (ReportLab), JSON & CSV exporters
├── eval/
│   └── evaluate_models.py     # Real Accuracy, Precision, Recall, F1 & Confusion Matrix
├── utils/
│   ├── image_processing.py    # Cropping, neon bounding-box annotations, Data URIs
│   └── helpers.py             # Image validation, EXIF handling, CPU/GPU detection
├── assets/
│   ├── templates/index.html   # 6-page futuristic animated AI SaaS dashboard
│   ├── css/styles.css         # Glassmorphism, neon gradients, scanning animations
│   ├── js/app.js              # Particles, slider comparison, zoom, Canvas charts
│   └── icons/logo.svg         # Brand vector emblem
├── models/                    # Local cache for ONNX & Hugging Face weights
├── reports/                   # Includes sample PDF, JSON & CSV format reports
├── data/                      # Consented evaluation datasets (kept separate)
└── tests/
    └── test_pipeline.py       # Automated unit tests for core modules
```

---

## 3. Windows 11 Installation & Quick Start (Beginner-Friendly)

### Prerequisites
- **Windows 11** (also works on Windows 10, macOS, and Linux)
- **Python 3.10 or 3.11** (Download from [python.org](https://www.python.org/downloads/) — check **"Add python.exe to PATH"**)
- **VS Code** (optional, recommended for editing/debugging)

### Option A — One-Click Windows Launch
1. Extract `nexus_vision_ai.zip` to a folder (e.g., `C:\Projects\nexus_vision_ai`).
2. Double-click **`run_windows.bat`**.
3. On the first run, it automatically creates `.venv`, installs `requirements.txt`, starts the local server, and opens `http://127.0.0.1:8000` in your default browser.

### Option B — Opening & Running in VS Code
1. Extract the ZIP archive and open the `nexus_vision_ai` folder in **VS Code** (`File → Open Folder`).
2. Open the VS Code Integrated Terminal (`Ctrl + ~`) and run:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. *(Recommended)* Pre-download the pretrained models once so your first analysis runs instantaneously:
   ```powershell
   python download_models.py
   ```
4. Launch the application:
   ```powershell
   python app.py
   ```
   Or press **`F5`** in VS Code and select **NEXUS VISION AI: Launch Dashboard**.

### Optional: NVIDIA GPU (CUDA) Acceleration
PyTorch automatically uses your NVIDIA GPU if CUDA-enabled PyTorch is installed. If you have an NVIDIA GPU on Windows 11, install the CUDA wheel from [pytorch.org/get-started/locally](https://pytorch.org/get-started/locally/) inside `.venv`. Otherwise, CPU mode works out-of-the-box with zero extra setup.

---

## 4. Running Automated Tests & Model Evaluation

### Verify Core Logic & Reporting
```powershell
python -m unittest discover -s tests -v
```

### Evaluate Models on Your Own Consented Dataset
No evaluation metrics are ever fabricated. To compute real **Accuracy, Precision, Recall, F1-Score, and Confusion Matrix** on a consented labelled dataset:
```powershell
python eval/evaluate_models.py --task emotion --csv data/your_test_set.csv
```
Results are written to `data/eval_results.json` and automatically displayed on **Page 6 – About & Responsible AI**.

---

## 5. Responsible AI & Privacy Architecture

- **No Appearance-Based Nationality Inference:** The system never guesses nationality, ethnicity, or African identity from skin colour or facial features.
- **Emotion Estimation Caveat:** Facial expression models analyze visible facial muscle cues only; they do not infer internal mental or emotional states.
- **Approximate Age Output:** Age predictions include an explicit uncertainty range (`± years`) and disclaimer.
- **Zero Permanent Storage by Default:** Uploaded photographs remain in volatile local RAM only during the active session and can be purged immediately using **Clear & Delete All Session Data** on Page 5.
