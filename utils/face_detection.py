from facenet_pytorch import MTCNN
import torch

class FaceDetector:
    def __init__(self, device='cpu'):
        self.device = device
        self.detector = MTCNN(keep_all=True, device=device)

    def detect_faces(self, image):
        """Detect faces in image using MTCNN"""
        # image should be RGB numpy array
        boxes, probs = self.detector.detect(image)

        faces = []
        if boxes is not None:
            for box, prob in zip(boxes, probs):
                if prob > 0.9:  # Confidence threshold
                    x1, y1, x2, y2 = box
                    faces.append({
                        'box': (int(x1), int(y1), int(x2 - x1), int(y2 - y1)),
                        'confidence': prob
                    })

        return faces