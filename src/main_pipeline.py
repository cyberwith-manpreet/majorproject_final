import os
import shutil
import numpy as np
import matplotlib.pyplot as plt

from src.preprocessing.video_processor import VideoProcessor
from src.preprocessing.audio_processor import AudioProcessor
from src.features.audio_features import AudioFeatures
from src.features.video_features import VideoFeatures


def safe_corr(a, b):
    if len(a) == 0 or len(b) == 0:
        return 0.0

    std_a = np.std(a)
    std_b = np.std(b)

    if std_a == 0 or std_b == 0:
        return 0.0

    a_norm = (a - np.mean(a)) / std_a
    b_norm = (b - np.mean(b)) / std_b

    corr = np.mean(a_norm * b_norm)

    if np.isnan(corr) or np.isinf(corr):
        return 0.0

    return corr


def run_pipeline(video_path="data/raw/video.mp4", save_outputs=True):

    frame_path = "data/frames"
    audio_path_out = "data/audio/audio.wav"
    graph_path = "data/graphs"

    for folder in [frame_path, "data/audio", graph_path]:
        if os.path.exists(folder):
            shutil.rmtree(folder)

    os.makedirs(frame_path, exist_ok=True)
    os.makedirs("data/audio", exist_ok=True)
    os.makedirs(graph_path, exist_ok=True)

    vp = VideoProcessor(video_path, frame_path)
    vp.extract_frames()

    ap = AudioProcessor(video_path, audio_path_out)
    audio_path = ap.extract_audio()

    af = AudioFeatures(audio_path)
    audio_signal = af.get_signal()

    vf = VideoFeatures(frame_path)
    video_signal = vf.get_motion_signal()

    if len(audio_signal) == 0 or len(video_signal) == 0:
        return None

    n = min(len(audio_signal), len(video_signal))
    audio_signal = audio_signal[:n]
    video_signal = video_signal[:n]

    max_corr = -1
    best_lag = 0
    lag_values = []
    corr_values = []

    for lag in range(-15, 16):

        if lag < 0:
            a = audio_signal[:lag]
            v = video_signal[-lag:]
        elif lag > 0:
            a = audio_signal[lag:]
            v = video_signal[:-lag]
        else:
            a = audio_signal
            v = video_signal

        corr = safe_corr(a, v)

        lag_values.append(lag)
        corr_values.append(corr)

        if corr > max_corr:
            max_corr = corr
            best_lag = lag

    
    if save_outputs:

        plt.figure()
        plt.plot(audio_signal)
        plt.title("Audio Signal")
        plt.savefig(os.path.join(graph_path, "audio_signal.png"))
        plt.close()

        
        plt.figure()
        plt.plot(video_signal)
        plt.title("Video Motion Signal")
        plt.savefig(os.path.join(graph_path, "video_motion.png"))
        plt.close()

       
        plt.figure()
        plt.plot(lag_values, corr_values, marker='o')
        plt.axvline(0)
        plt.title("Lag vs Correlation")
        plt.xlabel("Lag")
        plt.ylabel("Correlation")
        plt.savefig(os.path.join(graph_path, "lag_correlation.png"))
        plt.close()

    return {
        "audio_length": len(audio_signal),
        "video_length": len(video_signal),
        "audio_mean": float(np.mean(audio_signal)),
        "audio_std": float(np.std(audio_signal)),
        "video_mean": float(np.mean(video_signal)),
        "video_std": float(np.std(video_signal)),
        "max_correlation": float(max_corr),
        "best_lag": int(best_lag),
        "lag_values": lag_values,
        "corr_values": corr_values
    }