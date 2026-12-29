from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from n2o_forecast import Forecaster

RESULTS = Path(__file__).parent.parent / "results"


@pytest.fixture
def forecaster():
    return Forecaster.load(
        model_path=RESULTS / "final_LSTM-VAE_seed42.pt",
        settings_path=RESULTS / "final_LSTM-VAE_settings.json",
    )


def make_readings(n2o):
    """Made-up readings, one every 2 minutes, with steady O2 and NO3."""
    time = pd.date_range("2024-01-01", periods=len(n2o), freq="2min", tz="UTC")
    return pd.DataFrame({"N2O_T1": n2o, "O2_T1": 0.6, "NO3_T1": 2.7}, index=time)


def test_low_n2o_gives_no_warning(forecaster):
    result = forecaster.predict(make_readings(np.full(90, 0.05)))
    assert result["n2o_now"] == pytest.approx(0.05)
    assert not result["warn"]


def test_rising_n2o_gives_a_warning(forecaster):
    result = forecaster.predict(make_readings(np.linspace(0.05, 0.54, 90)))
    assert result["warn"]


def test_no_warning_soon_after_high_n2o(forecaster):
    n2o = np.linspace(0.05, 0.54, 90)
    n2o[-20] = 0.7                          # high 38 minutes ago
    result = forecaster.predict(make_readings(n2o))
    assert result["n2o_forecast_30mins"] > 0.9 * forecaster.limit    # the forecast is high enough...
    assert not result["warn"]                                 # ...but the pause stops the warning


def test_too_little_data_gives_none(forecaster):
    assert forecaster.predict(make_readings(np.full(30, 0.05))) is None


def test_missing_n2o_gives_none(forecaster):
    n2o = np.full(90, 0.05)
    n2o[-10:] = np.nan                      # no N2O for the last 20 minutes
    assert forecaster.predict(make_readings(n2o)) is None