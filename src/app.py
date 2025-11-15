import cv2
from .config_model import ConfigModel
from .face_detector import FaceDetector
from .face_features_detector import FaceFeaturesDetector
from .view import View
import os
from pathlib import Path

ROOT_DIR = Path(__file__).parent.parent
MODEL_PATH = ROOT_DIR / "model" / "yolov9t-face-lindevs.pt"

class FaceApp:
    def __init__(self, model_name="yolo_face", model_file=MODEL_PATH):
        ConfigModel.load_model(model_name, model_file)

        self.face_detector = FaceDetector(model_name)
        self.feature_detector = FaceFeaturesDetector()
        self.view = View()

        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise RuntimeError("Cannot open webcam!")

    def run(self):
        print("FaceApp started. Press 'q' to quit.")

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("Failed to grab frame.")
                break

            self.face_detector.img = frame
            self.feature_detector.img = frame


            faces = self.face_detector.detect_faces()
            features = self.feature_detector.detect_features()


            self.view.draw_faces(frame, faces)
            self.view.draw_features(frame, features)


            self.view.show(frame, "Face Detection - OOP")

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        print("FaceApp stopped.")

if __name__ == "__main__":
    app = FaceApp()
    app.run()
