import torch
import torch.nn as nn
import cv2
import numpy as np
import os
from PIL import Image
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image

from config import Config
from models.deepfake_model import DeepfakeModel
from utils.preprocessing import VideoPreprocessor, val_transforms
from utils.face_detection import FaceDetector


# ------------------------------------------------------------------ #
#  GradCAM wrapper                                                    #
# ------------------------------------------------------------------ #

class _SequenceToSingleFrame(nn.Module):
    """
    Thin wrapper that lets pytorch-grad-cam treat the model as if it
    receives a plain (B, C, H, W) tensor.

    Internally we keep the full (1, T, C, H, W) sequence in
    `self.sequence` and replace one frame at a time so that GradCAM
    can hook into `model.cnn[7]` (layer4) while still running the
    complete temporal forward pass.

    Why this is needed
    ------------------
    pytorch-grad-cam calls `model(input_tensor)` where input_tensor is
    always 4-D (B, C, H, W).  Our model expects 5-D (B, T, C, H, W).
    Rather than patching the library we adapt a wrapper that re-inserts
    the single frame into the full sequence at the right position before
    forwarding, so spatial gradients at layer4 are computed correctly.
    """

    def __init__(self, deepfake_model, sequence, frame_idx):
        super().__init__()
        # Store the real model OUTSIDE PyTorch's submodule registry by
        # writing directly into the instance __dict__.  If we used a normal
        # attribute assignment (self.inner = ...) PyTorch would register it as
        # a child module, and any mode change on this wrapper (e.g. the
        # internal model.eval() that pytorch-grad-cam calls) would propagate
        # to the LSTM, triggering the cuDNN training-mode assertion on backward.
        # Bypassing __setattr__ prevents that propagation entirely.
        object.__setattr__(self, '_inner',     deepfake_model)
        object.__setattr__(self, '_sequence',  sequence)
        object.__setattr__(self, '_frame_idx', frame_idx)

    def forward(self, frame_tensor):
        # frame_tensor: (1, C, H, W) — injected by GradCAM
        inner     = object.__getattribute__(self, '_inner')
        sequence  = object.__getattribute__(self, '_sequence')
        frame_idx = object.__getattribute__(self, '_frame_idx')

        seq = sequence.clone()
        seq[0, frame_idx] = frame_tensor[0]   # replace one frame
        return inner(seq)                      # (1, 1)

    # Expose inner model behavior so GradCAM can find parameters/device.
    def parameters(self, recurse=True):
        return object.__getattribute__(self, '_inner').parameters(recurse)

    def named_parameters(self, recurse=True):
        return object.__getattribute__(self, '_inner').named_parameters(recurse)

    def modules(self):
        return object.__getattribute__(self, '_inner').modules()

    def to(self, *args, **kwargs):
        object.__getattribute__(self, '_inner').to(*args, **kwargs)
        return self


class DeepfakeGradCAM:
    def __init__(self, model, target_layer):
        self.model        = model
        self.target_layer = target_layer

    # ---------------------------------------------------------------- #
    def generate(self, sequence):
        """
        sequence : (1, T, C, H, W) — full normalised sequence on CPU or GPU.
        Returns  : list of T heatmaps, each (H, W) float32 in [0, 1].
        """
        sequence = sequence.to(Config.DEVICE)
        T        = sequence.shape[1]

        # cuDNN's LSTM kernel only saves activations for backprop when the
        # module is in *training* mode.  Calling model.eval() (or setting
        # any LSTM sub-module to eval) before backward raises:
        #   "cudnn RNN backward can only be called in training mode"
        #
        # Correct recipe:
        #   1. Set the entire model to train() — this satisfies cuDNN.
        #   2. Walk the tree and put ONLY BatchNorm + Dropout back to
        #      eval() so their behaviour is deterministic (no running-stat
        #      updates, no stochastic zeroing).
        #   3. Never touch nn.LSTM / nn.LSTMCell training flags.
        self.model.train()
        for m in self.model.modules():
            if isinstance(m, (torch.nn.BatchNorm1d,
                               torch.nn.BatchNorm2d,
                               torch.nn.BatchNorm3d,
                               torch.nn.Dropout,
                               torch.nn.Dropout2d,
                               torch.nn.Dropout3d)):
                m.eval()

        heatmaps = []
        for t in range(T):
            # Do NOT call .to() on the wrapper — the inner model is already
            # on the device, and re-registering it as a submodule via .to()
            # can silently reset its training-mode flags.
            wrapper = _SequenceToSingleFrame(self.model, sequence, frame_idx=t)

            frame_t = sequence[:, t, :, :, :]   # (1, C, H, W)
            frame_t = frame_t.detach().requires_grad_(True)

            with GradCAM(
                model=wrapper,
                target_layers=[self.target_layer]   # still layer4 of inner model
            ) as cam:
                grayscale = cam(
                    input_tensor=frame_t,
                    targets=[ClassifierOutputTarget(0)]
                )                                   # (1, H, W)

            heatmaps.append(grayscale[0])           # (H, W)

        return heatmaps                             # list of T arrays

    # ---------------------------------------------------------------- #
    @staticmethod
    def overlay(face_rgb_uint8, heatmap):
        """
        face_rgb_uint8 : (H, W, 3) uint8 RGB numpy array
        heatmap        : (H, W)    float32 numpy array
        Returns        : (H, W, 3) uint8 RGB overlay
        """
        heatmap = heatmap.copy().astype(np.float32)
        lo, hi  = heatmap.min(), heatmap.max()
        heatmap = (heatmap - lo) / (hi - lo + 1e-8)
        return show_cam_on_image(face_rgb_uint8 / 255.0, heatmap, use_rgb=True)


# ------------------------------------------------------------------ #
#  Per-video pipeline                                                 #
# ------------------------------------------------------------------ #

def process_video(video_path, model, preprocessor, face_detector, output_dir):
    try:
        frames = preprocessor.extract_frames_uniform(video_path)

        # layer4 lives at index 7 of model.cnn (nn.Sequential)
        target_layer = model.cnn[7][-1].conv3   # last conv in the last Bottleneck
        gcam         = DeepfakeGradCAM(model, target_layer)

        os.makedirs(output_dir, exist_ok=True)

        processed_frames = []
        faces            = []

        # ── Preprocess every frame ──────────────────────────────── #
        for frame in frames:
            face_rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_crop = preprocessor.crop_face(face_rgb, face_detector)
            face_224  = cv2.resize(face_crop, Config.IMAGE_SIZE)

            tensor = val_transforms(Image.fromarray(face_224))   # (C, H, W)
            processed_frames.append(tensor)
            faces.append(face_224)

        # (T, C, H, W) → (1, T, C, H, W)
        sequence = torch.stack(processed_frames).unsqueeze(0)
        sequence = sequence.to(Config.DEVICE)

        # ── Inference prediction for full sequence ─────────────── #
        with torch.no_grad():
            output = model(sequence)
            prob = torch.sigmoid(output).item()
            pred = "FAKE" if prob > 0.5 else "REAL"
        print(f"Prediction: {pred}, Confidence: {prob:.4f}")

        # ── Generate one heatmap per frame ──────────────────────── #
        heatmaps = gcam.generate(sequence)          # list of T (H, W) arrays

        # ── Save overlaid images ────────────────────────────────── #
        saved_frames = []
        for i, (face, heatmap) in enumerate(zip(faces, heatmaps)):
            overlay  = gcam.overlay(face, heatmap)
            out_path = os.path.join(output_dir, f"frame_{i:03d}.png")
            cv2.imwrite(out_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
            saved_frames.append(out_path)

        print(f"Saved {len(frames)} Grad-CAM frames to '{output_dir}'")
        return {
            "prediction": pred,
            "confidence": float(prob),
            "frames": saved_frames,
        }

    except Exception as e:
        import traceback
        print(f"Grad-CAM error: {e}")
        traceback.print_exc()
        raise


# ------------------------------------------------------------------ #
#  Entry point                                                        #
# ------------------------------------------------------------------ #

def main():
    model_path = os.path.join(Config.MODEL_SAVE_PATH, 'best_model.pth')
    if not os.path.exists(model_path):
        print(f"best_model.pth not found at '{model_path}'. Train first.")
        return

    device = Config.DEVICE
    model  = DeepfakeModel().to(device)
    model.load_state_dict(
        torch.load(model_path, map_location=device, weights_only=True)
    )
    # Keep model in eval for inference; generate() will set train() internally
    model.eval()

    preprocessor  = VideoPreprocessor()
    face_detector = FaceDetector(device=device)

    video_path = input("Enter video path: ").strip()
    if not os.path.exists(video_path):
        print(f"File not found: '{video_path}'")
        return

    process_video(video_path, model, preprocessor, face_detector, "gradcam_outputs")


if __name__ == '__main__':
    main()
