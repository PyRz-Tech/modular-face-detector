import cv2

class OpenCVBase:
    def __init__(self):
        self.img = None

    def read_img(self, path=None, webcam=False):
        if webcam:
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            self.img = frame
        else:
            self.img = cv2.imread(path)
