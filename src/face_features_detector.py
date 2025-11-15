import cv2
import mediapipe as mp
import numpy as np
from .opencv_base import OpenCVBase

class FaceFeaturesDetector(OpenCVBase):
    def __init__(self):
        super().__init__()
        self.features = {}
        self.mp_face_mesh = mp.solutions.face_mesh
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

    def detect_features(self):
        self.features = {
            "face_outline": [],
            "left_eye": [],
            "right_eye": [],
            "lips_outer": [],
            "lips_inner": []
        }

        rgb_img = cv2.cvtColor(self.img, cv2.COLOR_BGR2RGB)
        results = self.face_mesh.process(rgb_img)

        if not results.multi_face_landmarks:
            return self.features

        h, w, _ = self.img.shape
        for face_landmarks in results.multi_face_landmarks:
            landmarks = np.array([(int(lm.x * w), int(lm.y * h)) for lm in face_landmarks.landmark])

            left_eye_idx = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
            self.features["left_eye"].append(landmarks[left_eye_idx])

            right_eye_idx = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
            self.features["right_eye"].append(landmarks[right_eye_idx])

            lips_outer_idx = [
                61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291,
                375, 321, 405, 314, 17, 84, 181, 91, 146, 61
            ]
            self.features["lips_outer"].append(landmarks[lips_outer_idx])

            lips_inner_idx = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191, 78]
            self.features["lips_inner"].append(landmarks[lips_inner_idx])

        return self.features
