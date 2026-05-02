import cv2
import numpy as np
import torch
from torchvision import transforms
import random
from PIL import Image

# ------------------------------------------------------------------ #
#  ImageNet statistics — must match ResNet50 pretraining             #
# ------------------------------------------------------------------ #
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ------------------------------------------------------------------ #
#  JPEG compression simulation                                        #
#  quality range 23-100 covers both FF++ (heavy) and CelebDF (light) #
# ------------------------------------------------------------------ #
def simulate_compression(image_tensor, quality=80):
    """
    Simulate JPEG compression artifacts.
    image_tensor : (C, H, W) float32 in [0, 1], RGB channel order.
    Returns      : (C, H, W) float32 in [0, 1], RGB.
    """
    # tensor (C,H,W) RGB → numpy (H,W,C) uint8 BGR  [for cv2]
    img_np = (image_tensor.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_np, cv2.COLOR_RGB2BGR)

    # encode → decode
    encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]
    _, encoded   = cv2.imencode('.jpg', img_bgr, encode_param)
    decoded_bgr  = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    # BGR → RGB → tensor
    decoded_rgb = cv2.cvtColor(decoded_bgr, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(decoded_rgb).float().permute(2, 0, 1) / 255.0


# ------------------------------------------------------------------ #
#  Transforms                                                         #
# ------------------------------------------------------------------ #
def make_train_transforms(compress_min=23, compress_max=100):
    return transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
        transforms.RandomAdjustSharpness(2, p=0.3),
        transforms.RandomGrayscale(p=0.05),
        transforms.ToTensor(),
        transforms.Lambda(
            lambda x: simulate_compression(
                x, quality=random.randint(compress_min, compress_max)
            )
        ),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

# default train_transforms using the full compression range
train_transforms = make_train_transforms(compress_min=23, compress_max=100)


# ------------------------------------------------------------------ #
#  Video preprocessor                                                 #
# ------------------------------------------------------------------ #
class VideoPreprocessor:
    def __init__(self, num_frames=8, image_size=(224, 224)):
        self.num_frames = num_frames
        self.image_size = image_size

    def extract_frames_uniform(self, video_path):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total < self.num_frames:
            cap.release()
            raise ValueError(
                f"Video has {total} frames, need {self.num_frames}"
            )

        indices = np.linspace(0, total - 1, self.num_frames, dtype=int)
        frames  = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if ret:
                frame = cv2.resize(frame, self.image_size)
                frames.append(frame)
            else:
                break
        cap.release()

        if len(frames) < self.num_frames:
            raise ValueError("Could not extract enough frames.")
        return frames

    def crop_face(self, frame_rgb, face_detector):
        """
        frame_rgb : (H, W, 3) uint8 RGB numpy array
        Returns cropped face as (H', W', 3) RGB numpy array.
        """
        faces = face_detector.detect_faces(frame_rgb)
        if not faces:
            h, w = frame_rgb.shape[:2]
            size = min(h, w)
            x = (w - size) // 2
            y = (h - size) // 2
            return frame_rgb[y:y+size, x:x+size]

        # box is (x, y, w, h) — use w*h for area
        largest = max(faces, key=lambda f: f['box'][2] * f['box'][3])
        x, y, w, h = largest['box']

        pad = int(0.1 * max(w, h))
        x   = max(0, x - pad)
        y   = max(0, y - pad)
        w   = min(frame_rgb.shape[1] - x, w + 2 * pad)
        h   = min(frame_rgb.shape[0] - y, h + 2 * pad)

        return frame_rgb[y:y+h, x:x+w]

    def preprocess_frames(self, frames, face_detector):
        """
        frames : list of BGR numpy arrays (from cv2)
        Returns: list of RGB numpy arrays (H, W, 3) uint8
        """
        result = []
        for frame in frames:
            frame_rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face        = self.crop_face(frame_rgb, face_detector)
            face_resized = cv2.resize(face, self.image_size)
            result.append(face_resized)
        return result
