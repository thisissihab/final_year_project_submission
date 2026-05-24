"""
Plot first 100 test samples — actual CH4, model prediction, and input window (last step).
Run with:  python plot_test_data.py
"""

from pathlib import Path
import numpy as np
import joblib
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

BASE = Path(__file__).parent

# ── Load scalers ──────────────────────────────────────────────────────────────
ts = joblib.load(BASE / "scalers/target_scaler.pkl")    # target_scaler (MM256_mean)

# ── Load test data ────────────────────────────────────────────────────────────
X  = np.load(BASE / "models/30min/X_test_30min.npy")          # (744, 24, 4) feature-scaled
y_real = np.load(BASE / "models/30min/y_test_real_30min.npy") # (744,)  real CH4 % vol

N = 100   # number of samples to plot
X100    = X[:N]
y100    = y_real[:N]

# ── Inverse-transform input window — last timestep, col 1 (MM256_mlag1) ──────
last_mm256 = X100[:, -1, 1]                                     # (100,) feature-scaled
current_ch4 = ts.inverse_transform(last_mm256.reshape(-1, 1)).flatten()  # real CH4

# ── Run model inference on first 100 samples ─────────────────────────────────
class LSTMRegressor(nn.Module):
    def __init__(self, input_size=4, hidden_size=16, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size, batch_first=True)
        self.fc1  = nn.Linear(hidden_size, 8)
        self.relu = nn.ReLU()
        self.fc2  = nn.Linear(8, output_size)
    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc2(self.relu(self.fc1(out[:, -1, :])))

ck  = torch.load(BASE / "models/30min/lstm_methane_model_30min.pt",
                 map_location="cpu", weights_only=False)
mdl = LSTMRegressor(
    input_size=ck.get("input_size", 4),
    hidden_size=ck.get("hidden_size", 16),
    output_size=ck.get("output_size", 1),
)
mdl.load_state_dict(ck["model_state_dict"])
mdl.eval()

with torch.no_grad():
    preds_scaled = mdl(torch.tensor(X100, dtype=torch.float32)).numpy().flatten()

predicted_ch4 = ts.inverse_transform(preds_scaled.reshape(-1, 1)).flatten()

# ── Plot ──────────────────────────────────────────────────────────────────────
x_axis = np.arange(N)

plt.figure(figsize=(14, 5))
plt.plot(x_axis, y100,           label="Actual CH4 (y_test_real)",       linewidth=2)
plt.plot(x_axis, current_ch4,    label="Input last step (MM256_mlag1)",   linewidth=1.5, linestyle="--")
plt.plot(x_axis, predicted_ch4,  label="30min Prediction (model output)", linewidth=2,   linestyle="-.")

plt.axhline(0.65, color="orange", linewidth=1, linestyle=":", label="Warning 0.65%")
plt.axhline(0.85, color="red",    linewidth=1, linestyle=":", label="Danger 0.85%")

plt.title("First 100 Test Samples — CH4 % vol (inverse transformed)")
plt.xlabel("Sample index")
plt.ylabel("CH4 (% vol)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(BASE / "test_data_plot.png", dpi=150)
plt.show()
print("Saved → fyp_final/test_data_plot.png")
