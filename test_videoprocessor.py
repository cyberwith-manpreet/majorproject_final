from src.preprocessing.video_processor import VideoProcessor

video_path = "data/raw/video.mp4"
output_folder = "data/frames"

vp = VideoProcessor(video_path, output_folder)
vp.extract_frames()
