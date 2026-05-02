from __future__ import annotations

import shutil
import sys
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from app.services.llm import HuggingFaceQwenVLExplainer
from app.services.pipeline import DeepfakePipeline
from app.settings import OUTPUT_DIR, UPLOAD_DIR, get_extension, make_job_id


class UploadResponse(BaseModel):
    prediction: str = Field(description="REAL or FAKE")
    confidence: float = Field(ge=0.0, le=1.0)
    frames: list[str]
    explanation: str


pipeline = DeepfakePipeline()
explainer = HuggingFaceQwenVLExplainer()

app = FastAPI(title="Deepfake Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.mount("/outputs", StaticFiles(directory=OUTPUT_DIR), name="outputs")


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/upload", response_model=UploadResponse)
async def upload_video(request: Request, file: UploadFile = File(...)) -> UploadResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")

    content_type = (file.content_type or "").lower()
    if not content_type.startswith("video/"):
        raise HTTPException(status_code=400, detail="Only video uploads are supported.")

    job_id = make_job_id()
    extension = get_extension(file.filename)
    upload_path = UPLOAD_DIR / f"{job_id}{extension}"
    output_dir = OUTPUT_DIR / job_id
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        with upload_path.open("wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        pipeline_result = await run_in_threadpool(pipeline.run, upload_path, output_dir)
        llm_result = await run_in_threadpool(
            explainer.explain,
            pipeline_result.prediction,
            pipeline_result.confidence,
            pipeline_result.frame_paths,
        )

        base = str(request.base_url).rstrip("/")
        frame_urls = [
            f"{base}/outputs/{job_id}/{frame_path.name}"
            for frame_path in pipeline_result.frame_paths
        ]

        return UploadResponse(
            prediction=pipeline_result.prediction,
            confidence=pipeline_result.confidence,
            frames=frame_urls,
            explanation=llm_result.text,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Failed to process video: {exc}") from exc
    finally:
        file.file.close()


@app.exception_handler(HTTPException)
async def http_exception_handler(_, exc: HTTPException) -> JSONResponse:
    return JSONResponse(status_code=exc.status_code, content={"error": exc.detail})
