# GitHub Repository Guide

This is the exact plan to make the project look professional, complete, and safe for GitHub.

## 1. What To Commit

Commit these:

- source code: `backend/`, `frontend/`, `models/`, `utils/`, `dataset/video_dataset.py`
- training and inference scripts: `train.py`, `resume_training.py`, `evaluate.py`, `inference.py`, `gradcam.py`
- documentation: `README.md`, `docs/`, `CONTRIBUTING.md`, `SECURITY.md`
- config examples: `backend/.env.example`, `frontend/.env.example`
- architecture diagrams and screenshots exported as PNG/SVG in `docs/assets/`

Do not commit these:

- `.env` files
- Hugging Face/API tokens
- `node_modules/`
- `.venv/`
- raw datasets
- checkpoints/model weights
- uploaded videos
- generated outputs
- logs
- cache files
- the huge project zip

The `.gitignore` already protects these.

## 2. Research Paper

Do not add the unpublished paper PDF yet unless your guide/supervisor/co-authors approve it and the journal/conference allows preprints.

Best approach:

- Mention that the project is part of ongoing research.
- Add a short summary in `docs/RESEARCH.md`.
- After publication, add DOI, citation, and paper link.
- If allowed before publication, upload a preprint to arXiv or an institutional repository and link it from the README.

Professional wording:

> This implementation is part of an ongoing research project on explainable deepfake detection. Citation details will be added after publication.

## 3. Architecture Diagrams And PPT

Use the diagrams, not the whole PPT.

Export the best slides as clean images:

- `docs/assets/system-architecture.png`
- `docs/assets/model-architecture.png`
- `docs/assets/backend-flow.png`
- `docs/assets/frontend-demo.png`

Then add them to the README like this:

```md
![System Architecture](docs/assets/system-architecture.png)
```

Only upload the PPT if it is polished, has no private notes, no internal comments, no teacher feedback, no private dataset links, and no unpublished-paper claims.

## 4. Morphed Frames And Grad-CAM Showcase

Create this folder:

```text
docs/assets/showcase/
```

Add images like:

```text
docs/assets/showcase/frame-01-morphed.png
docs/assets/showcase/frame-01-gradcam.png
docs/assets/showcase/frame-02-morphed.png
docs/assets/showcase/frame-02-gradcam.png
```

Use this README table:

```md
| Morphed / Manipulated Frame | Grad-CAM Output |
| --- | --- |
| ![](docs/assets/showcase/frame-01-morphed.png) | ![](docs/assets/showcase/frame-01-gradcam.png) |
| ![](docs/assets/showcase/frame-02-morphed.png) | ![](docs/assets/showcase/frame-02-gradcam.png) |
```

Important: use only images you are allowed to show publicly.

## 5. Model Weights

Do not push `.pth` files to GitHub.

Better options:

- GitHub Releases
- Hugging Face Hub
- Google Drive
- OneDrive

Then add a link in README:

```md
Download trained checkpoint: [best_model.pth](YOUR_LINK_HERE)
```

## 6. Final GitHub Polish

Before public release:

- add final architecture image
- add frontend screenshot
- add morphed-frame vs Grad-CAM table
- add verified metrics in `docs/MODEL_CARD.md`
- add a license
- revoke any token that was ever saved in `.env.example`
- make sure no private dataset files are staged

Suggested GitHub repo description:

```text
Explainable deepfake detection system with PyTorch, Grad-CAM, FastAPI, Next.js, and Qwen-VL explanations.
```

Suggested topics:

```text
deepfake-detection
explainable-ai
computer-vision
pytorch
grad-cam
fastapi
nextjs
video-forensics
media-forensics
qwen-vl
```
