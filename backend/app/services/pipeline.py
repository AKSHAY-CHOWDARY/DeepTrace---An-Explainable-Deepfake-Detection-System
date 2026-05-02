from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import torch

from config import Config
from gradcam import process_video
from models.deepfake_model import DeepfakeModel
from utils.face_detection import FaceDetector
from utils.preprocessing import VideoPreprocessor

from app.settings import MODEL_PATH


@dataclass
class PipelineOutput:
    prediction: str
    confidence: float
    frame_paths: list[Path]


class DeepfakePipeline:
    def __init__(self) -> None:
        self.model: DeepfakeModel | None = None
        self.preprocessor: VideoPreprocessor | None = None
        self.face_detector: FaceDetector | None = None

    def load(self) -> None:
        if self.model is not None:
            return

        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model checkpoint not found: {MODEL_PATH}")

        device = Config.DEVICE
        model = DeepfakeModel().to(device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
        model.eval()

        self.model = model
        self.preprocessor = VideoPreprocessor()
        self.face_detector = FaceDetector(device=device)

    def run(self, video_path: Path, output_dir: Path) -> PipelineOutput:
        self.load()
        assert self.model is not None
        assert self.preprocessor is not None
        assert self.face_detector is not None

        result = process_video(
            video_path=str(video_path),
            model=self.model,
            preprocessor=self.preprocessor,
            face_detector=self.face_detector,
            output_dir=str(output_dir),
        )

        if not result:
            raise RuntimeError("Grad-CAM pipeline did not return a result.")

        return PipelineOutput(
            prediction=result["prediction"],
            confidence=float(result["confidence"]),
            frame_paths=[Path(path) for path in result["frames"]],
        )
