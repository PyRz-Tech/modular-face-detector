import numpy as np
from .config_model import ConfigModel
from .opencv_base import OpenCVBase

class FaceDetector(OpenCVBase):
    def __init__(self, model_name="yolov9t-face-lindevs.pt"):
        super().__init__()
        self.model = ConfigModel.get_model(model_name)
        self.faces = []

    def detect_faces(self):
        results = self.model(self.img)[0]
        boxes = results.boxes.xyxy.cpu().numpy()

        self.faces = [
            (int(x1), int(y1), int(x2 - x1), int(y2 - y1))
            for (x1, y1, x2, y2) in boxes
        ]

        return self.faces
