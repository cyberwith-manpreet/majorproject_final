import cv2
import os

class VideoProcessor:

    def __init__(self, video_path, output_folder):
        self.video_path = video_path
        self.output_folder = output_folder

        os.makedirs(self.output_folder, exist_ok=True)


    def extract_frames(self):

        cap = cv2.VideoCapture(self.video_path)

        if not cap.isOpened():
            raise Exception("Error opening video")
        
        frame_count = 0

        while True:
            ret, frame = cap.read()

            if not ret:
                break


            frame_path = os.path.join(
                self.output_folder,
                f"frame_{frame_count:04d}.jpg"
            )

            cv2.imwrite(frame_path, frame)
            frame_count += 1

        cap.release()


        print(f"Frames extracted: {frame_count}")
        