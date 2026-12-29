# Load the trained LSTM-VAE and forecast N2O 30 minutes ahead.

import json
from pathlib import Path
import numpy as np
import torch
from .model import LSTMVAE

SENSORS = ["N2O_T1", "O2_T1", "NO3_T1"]    # same order as in training
WINDOW = 60                                # 60 rows x 2 minutes = 2 hours


class Forecaster:
    def __init__(self, model, settings):
        self.model = model.eval()          # no random noise when predicting
        self.mean = settings["mean"]
        self.scale = settings["scale"]
        self.limit = settings["limit"]

    @classmethod
    def load(cls, model_path, settings_path):
        """Load the trained weights (.pt) and the settings (.json) from the same training run."""
        settings = json.loads(Path(settings_path).read_text())
        model = LSTMVAE()
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        return cls(model, settings)

    def predict(self, readings):
        """Forecast N2O 30 minutes after the last reading.

        readings: at least 2 hours of data, with the time as index
                  and the columns N2O_T1, O2_T1 and NO3_T1.
        Returns None if there isn't enough data.
        """
        x = readings[SENSORS].resample("2min").mean()              # same 2-minute grid
        x["N2O_T1"] = x["N2O_T1"].where(x["N2O_T1"] <= 2.01)       # same cleaning
        missing = x.isna().astype("float32")
        filled = x.ffill(limit=5)                                  # up to 10 minutes

        if len(x) < WINDOW or np.isnan(filled["N2O_T1"].iloc[-1]):
            return None

        scaled = ((filled - self.mean) / self.scale).fillna(0)     # same scaling
        window = np.concatenate([scaled, missing], axis=1)[-WINDOW:].astype("float32")
        with torch.no_grad():
            change = self.model(torch.from_numpy(window).unsqueeze(0))[0].item()

        now = filled["N2O_T1"].iloc[-1]
        forecast = now + change
        was_high = filled["N2O_T1"].iloc[-30:].max() > self.limit  # 1-hour pause, includes "now"
        return {
            "time": x.index[-1],
            "n2o_now": float(now),
            "n2o_forecast_30mins": float(forecast),
            "warn": bool(forecast > 0.9 * self.limit and not was_high),
        }

