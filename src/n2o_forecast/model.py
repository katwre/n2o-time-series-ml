import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset

class ForecastDataset(Dataset):
    # window: how many past rows the model sees for each forecast. 60 rows × 2 minutes = 2 hours
    # Forecast at 10:00  →  rows from 08:02 to 10:00
    def __init__(self, X, index, y, window=60):
        if min(index) < window - 1:
            raise ValueError(f"Each forecast needs {window} rows of history")
        self.window = window
        self.values = X.astype("float32") 
        self.targets = y.astype("float32") 
        self.index = index
    def __len__(self):
        return len(self.index)
    def __getitem__(self, idx):
        # where is now?
        now = self.index[idx]
        # 60 rows, including "now"
        start = now - self.window + 1
        x = torch.from_numpy(self.values[start : now + 1])
        y = torch.tensor(self.targets[idx])
        return x, y

class LSTMVAE(nn.Module):
    """
        input_dim:  columns per time step (3 sensors + 3 missing masks)
        hidden_dim: size of the LSTM's memory
        latent_dim: how many numbers summarise one window
        n_sensors:  how many sensors the decoder rebuilds
        window:     time steps per window (60 = 2 hours)
        """

    def __init__(self, input_dim=6, hidden_dim=64, latent_dim=16, 
                    n_sensors=3, window=60):
        """
        input_size: int, batch_size x sequence_length x input_dim
        hidden_size: int, output size of LSTM AE
        latent_size: int, latent z-layer size
        num_lstm_layer: int, number of layers in LSTM
        """
        super().__init__()
        self.window = window

        # Encoder: same as before, byt ends in mu and logvar
        # Squeezes the 2-hour window into 16 numbers
        self.lstm_enc = nn.LSTM(
            input_dim, 
            hidden_dim, 
            num_layers=1,
            batch_first=True
        )
        # mu, logvar: the centre and spread of those 16 numbers
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)

        # Decoder: rebuilds the 3 sensors from z
        # Tries to rebuild the sensor signals from them
        self.lstm_dec = nn.LSTM(
            latent_dim,
            hidden_dim, 
            num_layers=1,
            batch_first=True
        )
        # decoder should rebuild 3 real sensors: N₂O, O₂ and NO₃
        # Input:    [60, 6]  =  N₂O, O₂, NO₃  +  3 missing masks
        # Rebuilt:  [60, 3]  =  N₂O, O₂, NO₃
        self.to_sensors = nn.Linear(hidden_dim, n_sensors)

        ## Forecast head: predicts the 30-min N2O change, using mu as input
        self.forecast = nn.Sequential(nn.Linear(latent_dim, 32), 
                                        nn.ReLU(), nn.Linear(32, 1))

    def reparametize(self, mu, logvar):
        if not self.training: # no randomness when predicting
            return mu  # no noise after model.eval()
        std = torch.exp(0.5 * logvar)
        noise = torch.randn_like(std)
        z = mu + noise * std
        return z

    def forward(self, x): 
        out_, (h, c_) = self.lstm_enc(x)
        mu, logvar = self.to_mu(h[-1]), self.to_logvar(h[-1])

        z = self.reparametize(mu, logvar)

        z_steps = z.unsqueeze(1).repeat(1, self.window, 1)  # the same z for all 60 steps
        out, _ = self.lstm_dec(z_steps)
        return self.forecast(mu).squeeze(-1), self.to_sensors(out), mu, logvar


def vae_loss(pred, y, rebuilt, x, mu, logvar, a=0.1, b=0.001):
    sensors, missing = x[:, :, :3], x[:, :, 3:]

    # 1. Forecast error (MAE), as in the plain LSTM
    forecast = F.l1_loss(pred, y)

    # 2. Rebuilding error, only on readings that really existed
    real = 1 - missing
    # it calculates how badly the decoder rebuilt the window, 
    # as an average over the real readings only
    # .clamp(min=1) = makes that count at least 1
    rebuild = ((rebuilt - sensors).abs() * real).sum() / real.sum().clamp(min=1)

    # 3. KL: keeps mu and logvar close to a standard normal distribution
    kl = -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1).mean()

    return forecast + a * rebuild + b * kl, forecast, rebuild
