import cv2
import numpy as np
import os


class VideoFeatures:

    def __init__(self, frames_path):
        self.frames_path = frames_path

        # OpenCV face + mouth detectors
        self.face_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        )
        self.mouth_cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + 'haarcascade_smile.xml'
        )

    def get_motion_signal(self):
        files = sorted(os.listdir(self.frames_path))

        prev = None
        motion = []

        for f in files:
            img = cv2.imread(os.path.join(self.frames_path, f))
            if img is None:
                continue

            gray_full = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            faces = self.face_cascade.detectMultiScale(gray_full, 1.3, 5)

            if len(faces) == 0:
                continue

            (x, y, w, h) = faces[0]
            face = gray_full[y:y+h, x:x+w]

            mouths = self.mouth_cascade.detectMultiScale(face, 1.7, 11)

            if len(mouths) > 0:
                (mx, my, mw, mh) = mouths[0]
                mouth = face[my:my+mh, mx:mx+mw]
            else:
                # fallback: lower half of face
                mouth = face[int(h*0.6):h, :]

            if mouth.size == 0:
                continue

            mouth = cv2.resize(mouth, (64, 64))

            if prev is not None:
                diff = cv2.absdiff(prev, mouth)
                motion.append(np.mean(diff))

            prev = mouth

        return np.array(motion)