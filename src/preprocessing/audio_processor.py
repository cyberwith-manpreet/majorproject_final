import os
import subprocess
import numpy as np
import soundfile as sf


class AudioProcessor:

    def __init__(self, video_path, output_path):
        self.video_path = video_path
        self.output_path = output_path

    def extract_audio(self):

        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)

        command = [
            "ffmpeg",
            "-y",
            "-i", self.video_path,
            "-vn",
            "-acodec", "pcm_s16le",
            "-ar", "16000",
            "-ac", "1",
            self.output_path
        ]

        subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        
        if not os.path.exists(self.output_path):

            print("No audio found → creating dummy audio")

            dummy = np.zeros(16000)  # 1 sec silence
            sf.write(self.output_path, dummy, 16000)

        print("Audio ready at:", self.output_path)

        return self.output_path