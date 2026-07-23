from src.preprocessing.audio_processor import AudioProcessor

video_path = "data/raw/video.mp4"
audio_path = "data/audio/audio.wav"

ap = AudioProcessor(video_path, audio_path)
ap.extract_audio()
