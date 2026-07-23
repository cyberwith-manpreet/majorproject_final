from src.features.video_features import VideoFeatures

frames_folder = "data/frames"

vf = VideoFeatures(frames_folder)
features = vf.extract_features()

print("Video features:", features)
