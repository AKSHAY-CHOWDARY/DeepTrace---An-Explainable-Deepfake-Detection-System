# Repository Polish Checklist

Use this checklist before making the repository public.

## Must Do Before First Push

- Revoke any API token that was ever stored in `.env` or `.env.example`.
- Confirm `.gitignore` excludes datasets, checkpoints, uploads, outputs, logs, virtual environments, and `node_modules`.
- Remove generated cache files from Git tracking if a repository is initialized later.
- Add a license after deciding how others may use the code.
- Add final screenshots or exported architecture diagrams under `docs/assets/`.
- Add a model weight download link outside Git.
- Add verified evaluation metrics to `docs/MODEL_CARD.md`.

## Strong Additions

- Demo GIF or short screen recording.
- Release notes for trained checkpoints.
- Small synthetic sample video for smoke testing, if permission-safe.
- GitHub Actions for frontend build and Python import checks.
- A `CITATION.cff` file after the paper is published.

## Suggested GitHub Description

Explainable deepfake detection system with PyTorch, Grad-CAM, FastAPI, Next.js, and Qwen-VL explanations.

## Suggested Topics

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
