# Forecasting N₂O in wastewater treatment

Can we warn a wastewater plant that nitrous oxide (N₂O) is about to get high?

N₂O is a strong greenhouse gas that forms during biological wastewater treatment. This
project uses two years of sensor data from a real plant in Denmark to forecast N₂O
30 minutes ahead and warn operators early. The final model is available as a small
Python package.

![Simulated live forecasts and warnings, 27-28 May 2024](figures/live_simulation_three_models.gif)

*Simulated live use on one night from the test period, with a new forecast every 10 minutes.
The LSTM-VAE (the final model) and
[gradient boosting](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.HistGradientBoostingRegressor.html)
were trained on 21 months of data from this plant.
[Chronos-3 mini](https://huggingface.co/amazon/chronos-3-mini), a pretrained time series
model released by Amazon in December 2026 (2 keynotes on ICLR 2026), only saw the last 34 hours before each forecast.*

*Simulated live use on unseen data. The LSTM-VAEmodel warned before 5 of 7 high-N₂O events, 10 to
 2 minutes ahead.*


## Main observations:

- **Forecasts:** on unseen data, the LSTM-VAE's error was 21% lower than assuming that N₂O
  stays the same. Gradient boosting was almost as good (20%).
- **Early warnings:** the LSTM-VAE warned at least 30 minutes ahead for about 20 of 34
  high-N₂O events, compared with 14 for a simple threshold.
- **In practice:** gradient boosting could be the first (and simpler) choice.
- **Still difficult:** sudden peaks, and quiet seasons when N₂O hardly changes.

## Use the LSTM-VAE model:

```bash
git clone https://github.com/katwre/n2o-time-series-ml.git
cd n2o-time-series-ml
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

```python
import pandas as pd
from n2o_forecast import Forecaster

forecaster = Forecaster.load(
    model_path="results/final_LSTM-VAE_seed42.pt",
    settings_path="results/final_LSTM-VAE_settings.json",
)

# At least 2 hours of readings, with the columns time, N2O_T1, O2_T1 and NO3_T1
readings = pd.read_csv("my_readings.csv", index_col="time", parse_dates=["time"])
forecaster.predict(readings)
```

Example output:

```python
{'time': Timestamp('2024-05-27 22:50:00+0000', tz='UTC'),   # last reading
 'n2o_now': 0.351,
 'n2o_forecast_30mins': 0.510,
 'warn': True}
```

The model was trained on one plant, so test it before using it on another.

Example usage of Chrono-3-mini please find in the notebooks: `notebooks/05_N2O_forecast_chronos.ipynb` (first try with Chronos-3) and `notebooks/06_N20_forecast_simulation.ipynb` (live simulation with the LSTM-VAE and Chronos-3).


## Results

How I split the data: each round trains on time windows including varying seasons:
```text
          2022          2023                    2024
          Jun                     Jun   Sep   Dec   Mar   Jun
Round 1   ░░░░░░░░░░░░░░░░░░░░░░░░██████
Round 2   ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██████
Round 3   ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░██████
Final     ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░▓▓▓▓▓▓▓

░ training   █ validation   ▓ final test
```

Thus, final test on unseen data (March to June 2024):

| Method | MAE (mg N₂O-N/L) | Better than no change | MAE on high N₂O |
|---|---|---|---|
| No change | 0.0496 | – | 0.0948 |
| Gradient boosting | 0.0397 | 20% | 0.0900 |
| LSTM | 0.0412 | 17% | **0.0886** |
| LSTM-VAE | **0.0393** | **21%** | 0.0901 |

MAE is the average forecast error, so lower is better. LSTM and LSTM-VAE results are
averages of three training runs.

**Early warnings.** "High" N₂O means above 0.56 mg N₂O-N/L, a level that only 5% of the
training data exceeded. A warning is sent when N₂O gets close to that level (above 0.51). The simple rule looks at N₂O now; the others look at the forecast.

| Warning rule | Events caught (of 34) | Caught 30+ min ahead | False alarms per week |
|---|---|---|---|
| Simple rule | **29** | 14 | 1.4 |
| Gradient boosting | 26 | 17 | **1.0** |
| LSTM | 28.3 | **19.7** | 2.1 |
| LSTM-VAE | 28.7 | **19.7** | 1.8 |

Pausing warnings after a peak: After the final test, I added a 1-hour pause after high N₂O. 

## Data

The [public dataset](https://data.mendeley.com/datasets/xmbxhscgpr/4) covers June 2022 to
June 2024. I put the measurements on a regular 2-minute grid (526,320 time steps) and set
518 N₂O readings above about 2.01 mg N₂O-N/L to missing. Some were clear sensor faults,
but others may have been real peaks.

**Choosing the sensors:** I trained a gradient boosting model on 13 signals, then shuffled
one signal at a time to see how much worse its forecasts got. I kept the three that
mattered most (blue): N₂O, dissolved oxygen (O₂) and nitrate (NO₃).

![Importance of each sensor for forecasting N₂O, by season](figures/sensor_importance.png)

## Methods

1. **No change:** assumes that N₂O stays the same. This is the baseline to beat.
2. **Linear and ridge regression** on past N₂O. Neither beat no change on average in
   validation (MAE 0.037 and 0.036, compared with 0.035), so I didn't take them further.
3. **Gradient boosting** on selected past values of the three sensors.
4. **LSTM:** reads the last 2 hours of the three sensors and predicts the change in N₂O.
5. **LSTM-VAE:** also compresses those 2 hours into 16 numbers, and learns to rebuild the
   sensor signals from them.

Models were always trained on the past and evaluated on later data. I compared them on
three validation periods, and fixed the models, training length and original warning rule
before the final test.

| Validation period (MAE) | No change | Gradient boosting | LSTM |
|---|---|---|---|
| Summer 2023 | 0.074 | 0.058 | **0.056** |
| Autumn 2023 | **0.013** | 0.022 | 0.017 |
| Winter 2023/24 | **0.020** | 0.025 | 0.024 |

LSTM scores are from one training run and its best epoch, so they are slightly optimistic.
The LSTM-VAE was only validated on summer (average MAE 0.053 over three runs).

## Limitations

- The data comes from one tank in one plant, with one test period of about 15 weeks.
- No model beat no change in autumn or winter 2023/24, or during storm mode (2.4% of the
  test period).
- On high N₂O, the models were only 5-7% better than no change.
- "High" is a statistical limit, not an official one. The dataset paper doesn't define a
  high N₂O level.

## Repository

| Path | Contents |
|---|---|
| `src/n2o_forecast/` | Python package: the LSTM-VAE and the forecaster |
| `tests/` | Tests for the package |
| `notebooks/01_N2O_EDA.ipynb` | Data exploration, 2-minute grid and cleaning |
| `notebooks/02_N20_forecast_method_comparison.ipynb` | Model comparison, warnings and final test |
| `notebooks/03_N20_forecastfinal_VAELSTM.ipynb` | Training the final LSTM-VAE and simulated live use |
| `notebooks/04_N20_forecast_package.ipynb` | Example of using the package |
| `notebooks/05_N2O_forecast_chronos.ipynb` | First try with Chronos-3 |
| `notebooks/06_N20_forecast_simulation.ipynb` | Live simulation with the LSTM-VAE and Chronos-3 |
| `results/` | Trained models, test predictions and scores |
| `figures/` | Project figures |

## Reproduce the analysis

Developed with Python 3.12. After the installation steps above:

1. Run `pip install -r requirements.txt` to get the exact versions I used.
2. Download the [dataset](https://data.mendeley.com/datasets/xmbxhscgpr/4) and unpack it
   into `n2odata/`. The notebooks expect the files in
   `n2odata/Time Series Dataset for Modeling and Forecasting of N2O in Wastewater Treatment/`.
3. Run notebook 01 first, because it creates the cleaned data. Notebooks 02, 03 and 04 can
   then be run separately.

To run the tests: `pip install pytest`, then `pytest`.

## Next steps

- Test the model and the 1-hour pause on new data, including other plants and seasons.
- Run the package on a live data stream, for example with Kafka. The pipeline: sensors → Kafka → small script (keeps the last 3 hours, calls predict) → Kafka → notification.
- Compare Chronos-3 with the other models over full seasons, and test how much history a
  new plant needs before training its own model is worth it.

## References

- [Time Series Dataset for Modeling and Forecasting of N₂O in Wastewater
  Treatment](https://data.mendeley.com/datasets/xmbxhscgpr/4), Mendeley Data, version 4. Article: [Hansen et al, arXiv 2024](https://arxiv.org/abs/2407.05959)
- Park, D., Hoshi, Y. and Kemp, C. C. (2018). *A Multimodal Anomaly Detector for
  Robot-Assisted Feeding Using an LSTM-based Variational Autoencoder.*
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [LSTM-VAE in PyTorch](https://github.com/dion-jy/lstm-vae-torch)
- Amazon (2026). [Chronos-3 mini](https://huggingface.co/amazon/chronos-3-mini), the
  pretrained forecasting model used in the demo.
- Ansari, A. F. et al. (2024). [*Chronos: Learning the Language of Time
  Series.*](https://arxiv.org/abs/2403.07815)

## License

MIT