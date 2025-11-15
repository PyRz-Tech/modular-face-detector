import cv2
import numpy as np

class View:
    def draw_faces(self, img, faces, color=(0, 255, 0)):
        for (x, y, w, h) in faces:
            center = (x + w // 2, y + h // 2)
            axis_width = w // 2 + 10   
            axis_height = h // 2 + 20  

            cv2.ellipse(
                img,
                center=center,
                axes=(axis_width, axis_height),
                angle=0,
                startAngle=0,
                endAngle=360,
                color=color,
                thickness=2,
                lineType=cv2.LINE_AA
            )

    def draw_features(self, img, features, colors=None):
        GREEN = (0, 255, 0)
        overlay = img.copy()

        for key, polys in features.items():
            if not polys:
                continue

            for poly in polys:
                poly = poly.astype(np.int32)
                n = len(poly)

                for (x, y) in poly:
                    cv2.circle(overlay, (x, y), radius=1, color=GREEN, thickness=-1, lineType=cv2.LINE_AA)

                for i in range(n):
                    pt1 = tuple(poly[i])
                    pt2 = tuple(poly[(i + 1) % n])
                    cv2.line(overlay, pt1, pt2, color=GREEN, thickness=1, lineType=cv2.LINE_AA)

        cv2.addWeighted(overlay, 0.7, img, 0.3, 0, img)

    def show(self, img, window="Frame"):
        cv2.imshow(window, img)
