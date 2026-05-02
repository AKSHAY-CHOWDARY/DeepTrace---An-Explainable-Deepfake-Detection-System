# Architecture

This project is organized as a full-stack explainable AI system for deepfake detection.

## Runtime Flow

```mermaid
sequenceDiagram
    participant U as User
    participant UI as Next.js Frontend
    participant API as FastAPI Backend
    participant ML as PyTorch Pipeline
    participant VL as Qwen-VL Explainer

    U->>UI: Upload video
    UI->>API: POST /upload
    API->>ML: Run preprocessing, inference, Grad-CAM
    ML-->>API: Prediction, confidence, heatmap frames
    API->>VL: Optional explanation request
    VL-->>API: Natural-language explanation
    API-->>UI: JSON result
    UI-->>U: Verdict, confidence, frames, explanation
```

## Core Components

### Frontend

The frontend in `frontend/` is a Next.js app. It provides drag-and-drop video upload, progress feedback, prediction display, confidence visualization, Grad-CAM frame playback, and rendered Markdown explanations.

### Backend

The backend in `backend/` exposes:

- `GET /health` for service health checks.
- `POST /upload` for video upload and analysis.
- `/outputs/{job_id}/...` for generated Grad-CAM frames.

Uploaded videos are stored under `backend/uploads/`, and generated frames are stored under `backend/outputs/`. Both folders are runtime artifacts and should stay out of Git.

### ML Pipeline

The model pipeline:

1. Samples frames from the input video.
2. Detects and crops faces.
3. Applies image preprocessing.
4. Extracts spatial features with ResNet50.
5. Applies temporal and channel attention.
6. Models frame sequences with a bidirectional LSTM.
7. Produces a binary real/fake prediction.
8. Generates Grad-CAM visualizations for interpretability.

### Explanation Layer

When `HF_API_TOKEN` is configured, the backend sends the model verdict and selected Grad-CAM frames to a Hugging Face-hosted Qwen-VL model. The result is a user-facing explanation that describes possible visual cues without claiming absolute proof.

## Deployment Notes

- Store model weights outside Git and fetch them during deployment.
- Restrict CORS before deploying beyond local development.
- Add upload size limits and file cleanup policies for production.
- Keep API tokens in environment variables or a secret manager.
