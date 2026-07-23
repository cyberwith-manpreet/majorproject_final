import librosa
import numpy as np


class AudioFeatures:

    def __init__(self, path):
        self.path = path

    def get_signal(self):
        y, sr = librosa.load(self.path, sr=16000)

        if len(y) == 0:
            return np.array([])

        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)

        signal = np.mean(mfcc, axis=0)

        return signal