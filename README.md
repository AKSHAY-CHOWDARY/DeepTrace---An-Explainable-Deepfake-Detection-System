# Explainable Deepfake Detection System

An end-to-end deepfake detection project that combines a PyTorch video classifier, Grad-CAM visual explanations, a FastAPI inference service, and a Next.js interface for uploading videos and reviewing the model's evidence.

The system is designed for interpretable media forensics: it predicts whether a video is real or fake, returns confidence, generates frame-level Grad-CAM heatmaps, and optionally uses Qwen-VL through Hugging Face to produce a plain-language explanation.

## Highlights

- CNN + dual attention + BiLSTM architecture for spatial and temporal video analysis.
- Face-centered preprocessing with MTCNN and uniform frame sampling.
- Grad-CAM visualizations for model evidence inspection.
- FastAPI backend with `/upload` and `/health` endpoints.
- Next.js frontend with drag-and-drop upload, confidence display, frame playback, and AI explanation panel.
- Training, evaluation, inference, resume-training, and visualization scripts.
- Research-friendly documentation for architecture, datasets, model behavior, and publication status.

## System Overview

```mermaid
flowchart LR
    A[Video Upload] --> B[FastAPI Backend]
    B --> C[Frame Sampling]
    C --> D[Face Detection and Preprocessing]
    D --> E[ResNet50 Feature Extractor]
    E --> F[Temporal + Channel Attention]
    F --> G[BiLSTM Temporal Modeling]
    G --> H[Real/Fake Prediction]
    G --> I[Grad-CAM Heatmaps]
    H --> J[Qwen-VL Explanation]
    I --> J
    H --> K[Next.js Results UI]
    I --> K
    J --> K
```

## Repository Structure

```text
.
├── backend/                 # FastAPI service and Qwen-VL explanation pipeline
├── dataset/                 # Local datasets only; ignored by Git
├── docs/                    # Architecture, dataset, model, and research notes
├── frontend/                # Next.js web interface
├── models/                  # PyTorch model architecture
├── utils/                   # Face detection and preprocessing utilities
├── config.py                # Training and inference configuration
├── train.py                 # Training entry point
├── resume_training.py       # Resume training from checkpoint
├── evaluate.py              # Evaluation script
├── inference.py             # CLI inference script
└── gradcam.py               # Grad-CAM visualization pipeline
```

## Tech Stack

- **Machine learning:** PyTorch, torchvision, scikit-learn
- **Computer vision:** OpenCV, facenet-pytorch, Grad-CAM
- **Backend:** FastAPI, Uvicorn
- **Frontend:** Next.js, React, Tailwind CSS, Framer Motion
- **Optional explanation layer:** Hugging Face router with Qwen-VL

## Quick Start

### 1. Clone and create a Python environment

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r backend/requirements.txt
```

On Linux/macOS, use `source .venv/bin/activate` instead of the Windows activation command.

### 2. Configure the backend

```bash
copy backend\.env.example backend\.env
```

Set `HF_API_TOKEN` only if you want generated multimodal explanations. The core detector and Grad-CAM pipeline can run without it, but the backend will return a fallback explanation.

The trained checkpoint is expected at:

```text
checkpoints/best_model.pth
```

Large checkpoints should not be committed to Git. Use GitHub Releases, Google Drive, Hugging Face Hub, or another artifact store and link to the download in the README.

### 3. Run the backend

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

### 4. Run the frontend

```bash
cd frontend
npm install
copy .env.example .env.local
npm run dev
```

Open `http://localhost:3000`.

## Training

Prepare datasets locally using the structure in [Dataset Guide](docs/DATASET.md), then run:

```bash
python train.py
```

Resume from a saved checkpoint:

```bash
python resume_training.py
```

Evaluate:

```bash
python evaluate.py
```

Generate Grad-CAM visualizations:

```bash
python gradcam.py
```

## Documentation

- [GitHub Repository Guide](GITHUB_REPOSITORY_GUIDE.md)
- [Architecture](docs/ARCHITECTURE.md)
- [Dataset Guide](docs/DATASET.md)
- [Model Card](docs/MODEL_CARD.md)
- [Research and Publication Notes](docs/RESEARCH.md)
- [Repository Polish Checklist](docs/REPOSITORY_GUIDE.md)
- [Contributing](CONTRIBUTING.md)
- [Security](SECURITY.md)

## What Not To Commit

This repository intentionally excludes:

- Raw datasets and downloaded videos
- Trained checkpoints and model weights
- Uploaded videos and generated runtime outputs
- `.env` files and API tokens
- `node_modules`, `.venv`, caches, and logs
- Unpublished papers unless you explicitly choose to release a preprint

## Research Paper Status

Do not add the unpublished paper PDF to the public repo yet unless your supervisor/co-authors approve it and the target venue permits preprints. The safer professional approach is:

1. Keep the manuscript private while under review.
2. Add a short research summary in [docs/RESEARCH.md](docs/RESEARCH.md).
3. After publication, add the DOI, citation, and accepted paper link.
4. If allowed before publication, upload a preprint to arXiv/SSRN/institutional repository and link to that stable page.

## Visual Evidence Showcase

Use this section to show how the system behaves on sample manipulated frames. Add permission-safe images under `docs/assets/showcase/`.

| Morphed / Manipulated Frame | Grad-CAM Output |
| --- | --- |
| `docs/assets/showcase/frame-01-morphed.png` | `docs/assets/showcase/frame-01-gradcam.png` |
| `docs/assets/showcase/frame-02-morphed.png` | `docs/assets/showcase/frame-02-gradcam.png` |

After adding images, replace the paths above with Markdown image tags like:

```md
| ![](docs/assets/showcase/frame-01-morphed.png) | ![](docs/assets/showcase/frame-01-gradcam.png) |
```

## License

No license has been selected yet. Add a license before making the repository public so people know what they are allowed to do with the code.
