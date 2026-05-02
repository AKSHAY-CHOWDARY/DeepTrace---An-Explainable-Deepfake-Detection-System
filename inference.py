import torch
import os
from config import Config
from deepfake_model import DeepfakeModel
from preprocessing import VideoPreprocessor, val_transforms
from face_detection import FaceDetector
from PIL import Image


def load_model(model_path, device):
    model = DeepfakeModel()
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model


def predict_video(video_path, model, preprocessor, face_detector, device):
    """
    Returns (prediction, confidence)
      prediction : 0 = REAL, 1 = FAKE
      confidence : probability of FAKE (0-1)
    """
    try:
        frames   = preprocessor.extract_frames_uniform(video_path)
        sequence = preprocessor.preprocess_frames(frames, face_detector)

        processed = []
        for frame in sequence:
            processed.append(val_transforms(Image.fromarray(frame)))
        sequence = torch.stack(processed).unsqueeze(0).to(device)  # (1,T,C,H,W)

        with torch.no_grad():
            prob_orig = torch.sigmoid(model(sequence).squeeze()).item()
            # TTA — flip width axis (dims=[-1] on (1,T,C,H,W))
            prob_flip = torch.sigmoid(
                model(torch.flip(sequence, dims=[-1])).squeeze()
            ).item()

        avg_prob = (prob_orig + prob_flip) / 2.0
        return int(avg_prob > 0.5), avg_prob

    except Exception as e:
        print(f"Error: {e}")
        return None, None


def main():
    Config.set_seed()

    model_path = os.path.join(Config.MODEL_SAVE_PATH, 'best_model.pth')
    if not os.path.exists(model_path):
        print("best_model.pth not found — train first.")
        return

    device       = Config.DEVICE
    model        = load_model(model_path, device)
    preprocessor = VideoPreprocessor()
    detector     = FaceDetector(device=device)

    video_path = input("Enter video path: ").strip()
    if not os.path.exists(video_path):
        print("File not found.")
        return

    pred, conf = predict_video(video_path, model, preprocessor, detector, device)
    if pred is not None:
        print(f"Prediction : {'FAKE' if pred else 'REAL'}")
        print(f"Confidence : {conf:.4f}")
    else:
        print("Could not process video.")


if __name__ == '__main__':
    main()