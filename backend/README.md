# Backend (FastAPI)

## Setup

```bash
cd backend
pip install -r requirements.txt
copy .env.example .env
```

Set `HF_API_TOKEN` inside `.env` to enable explanation generation.

Optional settings:
- `HF_MODEL=Qwen/Qwen3-VL-8B-Instruct:novita`
- `HF_API_URL=https://router.huggingface.co/v1/chat/completions`
- `HF_MAX_FRAMES=4`

## Run

```bash
cd backend
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- Upload endpoint: `POST /upload`
- Health endpoint: `GET /health`
- Grad-CAM frames served from: `/outputs/{job_id}/frame_XXX.png`
- Explanations are generated with Hugging Face using Qwen-VL plus Grad-CAM frames.
