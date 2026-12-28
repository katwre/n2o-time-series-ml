# Forecasting N₂O in wastewater treatment

Can we warn a wastewater plant that nitrous oxide (N₂O) is about to get high?

N₂O is a strong greenhouse gas that forms during biological wastewater treatment.
This project uses two years of sensor data from a real plant in Denmark to forecast
N₂O 30 minutes ahead, and tests whether those forecasts could give operators an
early warning.

![Real N₂O, 30-minute forecasts and warnings, 26-28 May 2024](figures/live_forecast_warnings.png)

*Simulated live use of the LSTM-VAE on unseen data, with one forecast every 10 minutes.
It warned before 5 of 7 high-N₂O events, 10 to 52 minutes ahead. The two it missed came
soon after other peaks, when warnings were paused (see below).*

## Main results

Final test on unseen data (March to June 2024):

| Method | MAE (mg N₂O-N/L) | Better than no change | MAE on high N₂O |
|---|---|---|---|
| No change | 0.0496 | – | 0.0948 |
| Gradient boosting | 0.0397 | 20% | 0.0900 |
| LSTM | 0.0412 | 17% | **0.0886** |
| LSTM-VAE | **0.0393** | **21%** | 0.0901 |

"No change" assumes that N₂O stays the same for the next 30 minutes. "High" means
above the 95th percentile of the training data (0.56 mg N₂O-N/L). LSTM and LSTM-VAE
results are averages of three training runs.

Early warnings for the 34 high-N₂O events in the same period:

| Warning rule | Events caught | Caught 30+ min ahead | False alarms per week |
|---|---|---|---|
| Simple: N₂O now is above 90% of the limit | **29** | 14 | 1.4 |
| Gradient boosting forecast | 26 | 17 | **1.0** |
| LSTM forecast | 28.3 | **19.7** | 2.1 |
| LSTM-VAE forecast | 28.7 | **19.7** | 1.8 |

- All three models beat the no-change forecast.
- The "simple" rule doesn't use a model: it just sends a warning when N₂O is already close to the level we call "high".
- - "High" N₂O means above 0.56 mg N₂O-N/L, a level that only 5% of the past readings at this plant exceeded. The "simple" rule doesn't use a model: it sends a warning when N₂O reaches 90% of that level (0.51), so that the warning comes before N₂O is high.
- The LSTM-VAE and gradient boosting were almost equally accurate.
- The neural networks gave more early warnings, but also more false alarms.
- Gradient boosting could be the first choice in practice: it is simpler, about as accurate, and gave the fewest false alarms.
- Peaks remain hard to predict: on high N₂O, the models were only 5-7% better than no change.

**Pausing warnings after a peak:** the table above uses the original warning rule. After
the final test, I added a 1-hour pause after high N₂O, which is used in the plot at the
top. For the LSTM-VAE, it cut false alarms in summer 2023 from 0.7 to 0.5 per week and
still caught 33 of 38 events. In the test period it didn't reduce false alarms, and
events caught 30+ minutes ahead fell from about 20 to 11, because peaks often came close
together.

## Data

The [public dataset](https://data.mendeley.com/datasets/xmbxhscgpr/4) covers June
2022 to June 2024. I put the measurements on a regular 2-minute grid, which gives
526,320 time steps.

**Sensor:** the default range is 0-1.5 mg N₂O-N/L, with an accuracy of ±5% within
±3 °C of the calibration temperature. Some readings are above 1.5, so the sensor may
have been recalibrated for a wider range, but no calibration records are available.

The LSTM and LSTM-VAE use the last 2 hours of three sensors from the same tank:
N₂O, dissolved oxygen (O₂) and nitrate (NO₃). Gradient boosting uses selected past values of the same sensors.

**Cleaning:** I set 518 N₂O readings above about 2.01 mg N₂O-N/L to missing. Some
were clear sensor faults, but others may have been real peaks, so the results may
not apply to the most extreme values.

**Choosing the sensors:** I trained a gradient boosting model on 13 signals, then shuffled
one signal at a time to see how much worse its forecasts got. The bigger the increase in
error, the more the model relied on that signal. I kept the top three (blue).

![Importance of each sensor for forecasting N₂O, by season](figures/sensor_importance.png)

## Methods

1. **No change:** the baseline to beat.
2. **Ridge regression** on past N₂O. It did not beat no change on average in
   validation, so I did not take it further.
3. **Gradient boosting** on past N₂O, O₂ and NO₃.
4. **LSTM:** reads the 2-hour window and predicts the change in N₂O.
5. **LSTM-VAE:** compresses the window into 16 numbers, which it uses both to
   rebuild the sensor signals and to predict the change in N₂O.

**Evaluation**
- Models were always trained on the past and evaluated on later data.
- I compared models and chose settings on three validation periods: summer, autumn
  and winter 2023/24.
- I fixed the models, number of epochs and original warning rule before running the
  final test.

## Validation by season

MAE for the 30-minute forecast:

| Period | No change | Gradient boosting | LSTM |
|---|---|---|---|
| Summer 2023 | 0.074 | 0.058 | **0.056** |
| Autumn 2023 | **0.013** | 0.022 | 0.017 |
| Winter 2023/24 | **0.020** | 0.025 | 0.024 |

The models helped in summer, when N₂O was active. In autumn and winter N₂O changed
little, and assuming no change was more accurate. LSTM scores are from one training
run and its best validation epoch, so they are slightly optimistic. The LSTM-VAE
was only validated on summer (average MAE 0.053 over three runs).

## Limitations

- The data comes from one tank in one plant, with a single test period of about
  15 weeks.
- No model beat no change in autumn or winter 2023/24, or during storm mode (2.4% of the
  test period). Storm mode had almost no effect as an input to gradient boosting, so it
  isn't in the final models.
- "High" is a statistical limit (the 95th percentile of the training data). The
  dataset paper doesn't define a high N₂O level. It only gives the sensor's default measuring range, 0-1.5 mg N₂O-N/L.

## Repository

| Path | Contents |
|---|---|
| `notebooks/01_N2O_EDA.ipynb` | Data exploration, 2-minute grid and cleaning |
| `notebooks/02_N20_forecast_method_comparison.ipynb` | Model comparison, warnings and final test |
| `notebooks/03_N20_forecastfinal_VAELSTM.ipynb` | Final LSTM-VAE, and how to use it on new data |
| `figures/` | Project figures |
| `results/` | Trained models, test predictions and scores |

## How to run

Developed with Python 3.12.

```bash
git clone https://github.com/katwre/n2o-time-series-ml.git
cd n2o-time-series-ml
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

1. Download the [dataset](https://data.mendeley.com/datasets/xmbxhscgpr/4) and
   unpack it into `n2odata/`. The notebooks expect the files in
   `n2odata/Time Series Dataset for Modeling and Forecasting of N2O in Wastewater Treatment/`.
2. Run `01_N2O_EDA.ipynb` to create the cleaned data.
3. Run `02_N20_forecast_method_comparison.ipynb` to compare the models.
4. Run `03_N20_forecastfinal_VAELSTM.ipynb` to train the LSTM-VAE and forecast on new
   data. It doesn't need notebook 02 to be run first.

## Next steps

- Test the models and the 1-hour pause on new data, including other plants and seasons.
- Use a limit chosen with plant operators.
- Use the LSTM-VAE's rebuilding error to flag unusual sensor behaviour.

## References

- Park, D., Hoshi, Y. and Kemp, C. C. (2018). *A Multimodal Anomaly Detector for
  Robot-Assisted Feeding Using an LSTM-based Variational Autoencoder.*
- [Understanding LSTM Networks](https://colah.github.io/posts/2015-08-Understanding-LSTMs/)
- [LSTM-VAE in PyTorch](https://github.com/dion-jy/lstm-vae-torch)
