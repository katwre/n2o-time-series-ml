# Goal

Anomal detection: joint imputation and forecasting of chemicals in waster water


# Description

This project focuses on detecting N₂O (nitrous oxide) in waste water. N₂O is a greenhouse gas that wastewater plants accidentally produce. The goal is to predict it early so operators can reduce its emissions.

The authors collected 2 years of measurements from a real wastewater treatment plant in Denmark (one measurement every 2 minutes) and made the data public so researchers can build machine learning models to predict N₂O levels. This dataset presents two years of high-resolution nitrous oxide (N2O) measurements for time series modeling and forecasting in wastewater treatment plants (WWTP). 
Data is downloaded from https://data.mendeley.com/datasets/xmbxhscgpr/4?utm_source.


# Notes

Park et al.: one z_t per timestep
From the paper: "Given a multimodal input x_t at time t, the encoder approximates the posterior p(z_t | x_t) ... the randomly sampled z from p(z_t | x_t) feeds into the decoder's LSTM. The final outputs are the reconstruction mean μ_xt and co-variance Σ_xt."
x_1 → LSTM → z_1 → LSTM → (μ_x1, σ_x1)
x_2 → LSTM → z_2 → LSTM → (μ_x2, σ_x2)
 ...
x_t → LSTM → z_t → LSTM → (μ_xt, σ_xt)


Each timestep gets its own latent (only 3-dimensional in their case). The LSTMs carry memory forward, so z_t summarises "now plus the recent past". They also say "we are not using a sliding window in this work". They use stateful LSTMs over the whole execution and reset state only at the start of each sequence.

	Your notebook	Park et al.
Latent	one per window, 16-d	one per timestep, 3-d
Decoder output	a value (MSE loss)	a distribution: mean and variance (Gaussian NLL)
Corruption during training	hidden N₂O blocks (masking)	Gaussian noise added to all inputs (denoising)
Prior	N(0, 1)	"progress-based" prior whose mean moves over the course of a task
Direction	bidirectional GRU	forward-only LSTM, so it can run online
Task	imputation	anomaly detection only, no missing data
Anomaly score	not yet built	−log p(x_t | μ_xt, σ_xt), with a threshold that depends on z_t (SVR)


Two tasks, two settings
Imputation (notebook 02)	Anomaly detection (notebook 03)
Question	"What was N₂O during this gap?"	"Is something going wrong right now, or soon?"
When it runs	Offline, on historical data	Live, as each reading arrives
Data after time t?	Available, so use it	Not available yet
Encoder	Bidirectional	Forward-only (causal)


For imputation you have the whole recording, so throwing away the data after a gap would be wasteful. That's where your bidirectional GRU belongs.

For live alarms, Park is right. At 10:00 the machine has no idea what happens at 10:02, so the model can only look backwards. A bidirectional model would look great in testing because it peeks at the future, and then fail in production where it can't.



1. "Anomaly now" vs "anomaly soon" are different models.

Now: reconstruction. Park's approach asks how surprising the current reading is, given the past.
Soon: forecasting. LSTM-AD, and the forecast head in your README, predict the next 10 minutes and raise an alarm if the forecast crosses a level or if reality departs from the forecast.

For an operator who wants a warning before an N₂O spike, the forecasting part is what gives the early warning. Your README already plans both, which is good.



I imeplemtneed in imputation: Gradient clipping, which caps how big one update step can be. 


# Methods

## Target model LSTM-VAE:

- Encoder:
    - sequence VAE with an LSTM encoder. Sequence VAE is a Variational Autoencoder made for time-series windows, not single rows.
- Latent space:
    - sample latent vector z
- Decoder:
    - LSTM decoder for missing-interval reconstruction
    - condition decoder on time/exogenous features, like in the article
- Forecast head:
    - add a forecast head for anomaly detection
    - from z or the encoder hidden state, predict the next 1 to 15 steps of N2O
- Anomaly score:
    - combine reconstruction error and forecast error
    - s_t=α⋅e_trecon + β⋅e_tforecast
​

One model with three jobs:
- fill missing intervals
- detect abnormal dynamics
- forecast N₂O levels


A practical architecture for this dataset:
- Window length: 60 to 180 minutes
- Encoder: GRU or LSTM, hidden size 32 to 64
- Latent size: 8 to 16
- Decoder: symmetric recurrent decoder
- Forecast horizon: start with 1-step and 6-step ahead


Our model follows the same sequence-VAE design used in recurrent variational autoencoders for sequential data, where an encoder maps a temporal window to a latent representation and a decoder reconstructs the window while forecasting future values. The latent code is then used for anomaly detection by combining reconstruction and forecast errors
Similar to the "Generating Sentences from a Continuous Space" by Bowman et al. 2015. paper by Standford and Google Mind
- text, sentence generation, latent semantics
- the decoder generates discrete words
- the model learns sentence-level latent meaning
Probably the most relevant paper to this project is by Park, D., Hoshi, Y., & Kemp, C. C. (2018) "Multimodal Anomaly Detection for Multivariate Time Series via Variational Autoencoder". Their model uses a VAE for multivariate time series and applies it to anomaly detection, for robot feeding anomalies with multiple sensors.
-  it is built for multivariate time-series anomaly detection rather than text.
- instead of using a fixed normal prior like N(0,1), they make the latent prior vary over time as the task progresses. Why it matters: in a wastewater plant, the process state changes over time, the same sensor values may be normal at one time and abnormal at another, a static prior may be too rigid.
- they add Gaussian noise to the inputs during training. This helps the model learn stable latent representations instead of memorizing the training data.
- state-based thresholding, so the architecture is not identical, but the logic is very close:
    - normal behavior is learned from historical data,
    - abnormal behavior is identified by poor reconstruction / bad prediction,
    - temporal structure is captured by LSTM/GRU,
    - latent variables represent hidden operating states.


## Baseline Models Compared

I compared my target LSTM-VAE against 4 baseline detectors:

- OSVM (One-Class SVM) — trained only on non-anomalous data, using a sliding window (size 3) similar to EncDec-AD; sensitivity controlled via number of support vectors.
    - Tests: works fine on tabular/windowed N2O + exogenous features. Classical baseline.

- AE — a conventional (non-recurrent) autoencoder with a 3-timestep sliding window, based on An & Cho 2015 (reconstruction probability approach).
    - Tests: does the LSTM/temporal structure help at all, vs. just a windowed AE?

- EncDec-AD — an LSTM-based encoder-decoder (Malhotra et al. 2016), the most similar prior architecture — reconstruction-based, but a plain LSTM autoencoder (no variational/probabilistic latent space), window size 3.
    - Tests: does the variational latent space help?

- LSTM-AD (Malhotra et al. 2015) — an LSTM that predicts the next value(s) and flags anomalies via prediction error, no reconstruction or latent space.
    - Tests: does reconstruction + forecast combined help vs. forecast-only?

- LSTM-VAE — the target model (this project): reconstruction + forecast + variational latent space combined.
    - Tests: full model, combining all components above.


## Input features:

- BIOLOGY.LINE 3 TANK 1.N2O value = target signal
- SWM is not the target, but it is very important context. It tells the model whether the plant is in storm-water mode. Storm periods can change inflow, dilution, oxygen dynamics, nitrogen behavior, and therefore N2O
- NH4, NO3, O2: biological nitrogen/oxygen state
- Airflow, Valve, O2 setpoint: control/aeration behavior
- INLET.Q: gives the actual total wastewater inflow
- Temperature, SS, PO4: process/environment context
- PROCESSPHASE, inlet/outlet tank: operating regime



# Literature
- understanding LSTM: https://colah.github.io/posts/2015-08-Understanding-LSTMs/
- LSTM_AE https://joungheekim.github.io/2020/10/11/code-review/ (in korean)
- A Simple Pytorch Implementation of LSTM-based Variational Autoencoder(VAE) https://github.com/dion-jy/lstm-vae-torch/blob/main/src/models.py