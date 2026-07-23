import os
import shutil
import numpy as np

from src.main_pipeline import run_pipeline
from src.model.model import DeepfakeModel

DATASET = "dataset"


def clear_folders():
    for folder in ["data/frames", "data/audio", "data/graphs"]:
        if os.path.exists(folder):
            shutil.rmtree(folder)
        os.makedirs(folder, exist_ok=True)


def train():

    X = []
    y = []

    for label, folder in enumerate(["real", "fake"]):

        folder_path = os.path.join(DATASET, folder)

        if not os.path.exists(folder_path):
            print(f"Missing folder: {folder_path}")
            continue

        for file in os.listdir(folder_path):

            video_path = os.path.join(folder_path, file)

            if not os.path.isfile(video_path):
                continue

            if not file.lower().endswith((".mp4", ".avi", ".mov")):
                continue

            try:
                
                clear_folders()

                
                feature = run_pipeline(video_path=video_path, save_outputs=False)

                if feature is None:
                    print("Skipped (empty features):", file)
                    continue

                X.append(feature)
                y.append(label)

                print("Processed:", file)

            except Exception as e:
                print("Failed:", file, e)

    if len(X) == 0:
        print("No data to train")
        return

    model = DeepfakeModel()
    model.train(X, y)

    
    clear_folders()


if __name__ == "__main__":
    train()