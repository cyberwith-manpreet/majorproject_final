from src.features.audio_features import AudioFeatures

audio_path = "data/audio/audio.wav"

af = AudioFeatures(audio_path)
features = af.extract_features()

print("Feature shape:", features.shape)
