import pickle
import os
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler


class DeepfakeModel:

    def __init__(self):
        self.model = RandomForestClassifier(n_estimators=100)
        self.scaler = StandardScaler()

    def train(self, X, y):
        X = np.array(X)

        X_scaled = self.scaler.fit_transform(X)
        self.model.fit(X_scaled, y)

        os.makedirs("models", exist_ok=True)

        with open("models/model.pkl", "wb") as f:
            pickle.dump(self.model, f)

        with open("models/scaler.pkl", "wb") as f:
            pickle.dump(self.scaler, f)

        print("Model + scaler saved!")

    def load(self):
        with open("models/model.pkl", "rb") as f:
            self.model = pickle.load(f)

        with open("models/scaler.pkl", "rb") as f:
            self.scaler = pickle.load(f)

    def predict(self, feature):
        feature = np.array(feature).reshape(1, -1)
        feature_scaled = self.scaler.transform(feature)
        pred = self.model.predict(feature_scaled)[0]

        return 1 if pred == 0 else 0 