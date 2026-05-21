import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import pywt
import math
import copy
import os
import joblib
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader


# =========================
# 0. CONFIGURATION
# =========================
USE_DWT = True          # Set False to disable DWT
DWT_LEVEL = 4
DWT_THRESHOLD_SCALE = 5

_BASE_DIR   = Path(__file__).parent.parent   # fyp_final/
MODELS_DIR  = str(_BASE_DIR / "models")
SCALERS_DIR = str(_BASE_DIR / "scalers")
EXPORT_DIR  = MODELS_DIR                     # backward-compat alias
os.makedirs(MODELS_DIR,  exist_ok=True)
os.makedirs(SCALERS_DIR, exist_ok=True)

# Select forecast mode here:
# "single" -> only one-step 30 min forecast
# "multi"  -> trains separate direct models for 30 min, 1 hour, and 2 hour forecasts
FORECAST_MODE = "multi"       # choose: "single" or "multi"

# Because the dataframe is resampled to 30 minutes:
# 1 step = 30 min, 2 steps = 1 hour, 4 steps = 2 hours
if FORECAST_MODE == "single":
    FORECAST_HORIZONS = {
        "30min": 1,
    }
elif FORECAST_MODE == "multi":
    FORECAST_HORIZONS = {
        "30min": 1,
        "1hour": 2,
        "2hour": 4,
    }
else:
    raise ValueError("FORECAST_MODE must be either 'single' or 'multi'")

DWT_PLOT_PATH = os.path.join(MODELS_DIR, "dwt_original_vs_denoised.png")

FEATURE_SCALER_PATH = os.path.join(SCALERS_DIR, "feature_scaler.pkl")
TARGET_SCALER_PATH  = os.path.join(SCALERS_DIR, "target_scaler.pkl")

SEQ_LEN = 24
HIDDEN_SIZE = 16
BATCH_SIZE = 32
EPOCHS = 500
PATIENCE = 3
LEARNING_RATE = 0.0001


# =========================
# 1. DEVICE SETUP
# =========================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_GPU = torch.cuda.is_available()

print("Using device:", device)

if USE_GPU:
    print("GPU name:", torch.cuda.get_device_name(0))
else:
    print("GPU not available. Training will run on CPU.")


# =========================
# 2. INITIAL FEATURE / TARGET CONFIG
# =========================
FEATURE_COLS = [
    "MM256_mean",
    "MM256_std",
    "MM256_max",
    "MM263_mean",
    "MM264_mean",
    "RH1712_mean",
    "AN423_mean",
]

TARGET_COL = "MM256_mean"


# =========================
# 3. READ CSV
# =========================
df = pd.read_csv(str(_BASE_DIR / "dataset/methane_data.csv"))

print("Original dataframe head:")
print(df.head())

df["datetime"] = pd.to_datetime(df[["year", "month", "day", "hour", "minute", "second"]])
df = df.sort_values("datetime").reset_index(drop=True)

agg = df.set_index("datetime").resample("30min").agg(
        MM256_mean  = ("MM256",  "mean"),
        MM211_mean  = ("MM211",  "mean"),
        MM211_max   = ("MM211",  "max"),
        MM211_std   = ("MM211",  "std"),
        MM256_max   = ("MM256",  "max"),
        MM256_std   = ("MM256",  "std"),
        MM263_mean  = ("MM263",  "mean"),
        MM263_max   = ("MM263",  "max"),
        MM263_std   = ("MM263",  "std"),
        MM264_mean  = ("MM264",  "mean"),
        MM264_max   = ("MM264",  "max"),
        MM264_std   = ("MM264",  "std"),
        RH1712_mean = ("RH1712", "mean"),
        AN423_mean  = ("AN423",  "mean"),
        AN311_mean  = ("AN311",  "mean"),
        AN422_mean  = ("AN422",  "mean"),
    ).dropna(subset=["MM256_mean"]).reset_index()


# =========================
# 4. FEATURE ENGINEERING FUNCTIONS
# =========================
def apply_dwt(sgnl, lvl, thrs):
    signal = sgnl
    signal = pd.Series(signal).interpolate().bfill().ffill().values

    wavelet = "db4"
    level = lvl

    coeffs = pywt.wavedec(signal, wavelet=wavelet, level=level)

    sigma = np.median(np.abs(coeffs[-1])) / 0.6745

    threshold = sigma * np.sqrt(2 * np.log(len(signal)))
    threshold = threshold * thrs

    denoised_coeffs = [coeffs[0]]

    for detail in coeffs[1:]:
        denoised_detail = pywt.threshold(detail, threshold, mode="soft")
        denoised_coeffs.append(denoised_detail)

    denoised_signal = pywt.waverec(denoised_coeffs, wavelet=wavelet)
    denoised_signal = denoised_signal[:len(signal)]

    return denoised_signal


def apply_dwt_by_split(agg, col_name, train_end, val_end, lvl=4, thrs=5.0):
    """
    Apply DWT separately to train, validation, and test sections.
    This avoids full-series DWT leakage across train/val/test.
    """

    train_values = agg.iloc[:train_end][col_name].to_numpy()
    val_values   = agg.iloc[train_end:val_end][col_name].to_numpy()
    test_values  = agg.iloc[val_end:][col_name].to_numpy()

    agg.loc[agg.index[:train_end], col_name] = apply_dwt(train_values, lvl, thrs)
    agg.loc[agg.index[train_end:val_end], col_name] = apply_dwt(val_values, lvl, thrs)
    agg.loc[agg.index[val_end:], col_name] = apply_dwt(test_values, lvl, thrs)

    return agg


def suppress_peaks(agg, col_name, k):
    print("Feature Name:", col_name, "| Threshold:", k)

    for i in range(0, len(agg)):
        if agg[col_name][i] > k:
            agg.loc[i, col_name] = agg[col_name].mean()


def originalVsDenoised(original, denoised, save_path=None):
    plt.figure(figsize=(14, 5))
    plt.plot(original[:2000], label="Original", alpha=0.7)
    plt.plot(denoised[:2000], label="DWT Denoised", linewidth=2)
    plt.legend()
    plt.title("Methane Signal Denoising using DWT")
    plt.xlabel("Sample")
    plt.ylabel("Methane Concentration")
    plt.grid(True)

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"DWT plot saved to: {save_path}")

    plt.show()
    plt.close()


# =========================
# 5. PEAK SUPPRESSION
# =========================
criteria = {
    "MM256_max": 5,
    "MM256_std": 0.5,
    "MM263_max": 5,
    "MM263_std": 0.5,
    "MM264_max": 5,
    "MM264_std": 0.7,
    "MM256_mean": 2.0,
    "MM211_mean": 5,
    "MM264_mean": 5
}

REQ_COLS = [
    "MM256_mean",
    "MM211_mean",
    "MM263_max",
    "MM263_std",
    "MM264_max",
    "MM264_mean"
]

for i in range(0, len(REQ_COLS)):
    suppress_peaks(agg, REQ_COLS[i], criteria[REQ_COLS[i]])


# Keep a fixed copy before DWT for plotting
temp_before_dwt = agg["MM256_mean"].values.copy()


# =========================
# 6. TRAIN / VAL / TEST SPLIT INDEXES
# =========================
n = len(agg)
train_end = int(n * 0.7)
val_end   = train_end + int(n * 0.15)

print("Total samples:", n)
print("Train end index:", train_end)
print("Validation end index:", val_end)


# =========================
# 7. OPTIONAL DWT BY SPLIT
# =========================
if USE_DWT:
    print("DWT is ENABLED")

    agg = apply_dwt_by_split(
        agg=agg,
        col_name="MM256_mean",
        train_end=train_end,
        val_end=val_end,
        lvl=DWT_LEVEL,
        thrs=DWT_THRESHOLD_SCALE
    )

    agg = apply_dwt_by_split(
        agg=agg,
        col_name="MM211_mean",
        train_end=train_end,
        val_end=val_end,
        lvl=DWT_LEVEL,
        thrs=DWT_THRESHOLD_SCALE
    )

    agg = apply_dwt_by_split(
        agg=agg,
        col_name="MM264_mean",
        train_end=train_end,
        val_end=val_end,
        lvl=DWT_LEVEL,
        thrs=DWT_THRESHOLD_SCALE
    )

else:
    print("DWT is DISABLED")


originalVsDenoised(
    temp_before_dwt,
    agg["MM256_mean"].values,
    save_path=DWT_PLOT_PATH
)


# =========================
# 8. LAG / DIFF / ROLLING FEATURES
# =========================
agg["MM256_mlag1"]  = agg["MM256_mean"].shift(1).bfill()
agg["MM211_mlag2"]  = agg["MM211_mean"].shift(2).bfill()
agg["MM256_mlag3"]  = agg["MM256_mean"].shift(6).bfill()
agg["MM211_mlag1"]  = agg["MM211_mean"].shift(1).bfill()
agg["MM264_mlag1"]  = agg["MM264_mean"].shift(1).bfill()
agg["MM211_mdiff"]  = agg["MM211_mean"].diff().fillna(0.0)
agg["MM256_mdiff"]  = agg["MM256_mean"].diff().fillna(0.0)
agg["MM256_mroll6"] = agg["MM256_mean"].rolling(3, min_periods=1).mean()

FEATURE_COLS = [
    "MM211_mlag1",
    "MM256_mlag1",
    "MM256_mdiff",
    "MM256_mroll6",
]

TARGET_COL = "MM256_mean"


# =========================
# 9. SEQUENCE CREATION
# =========================
def create_sequences(features_scaled: np.ndarray,
                     target_scaled: np.ndarray,
                     target_real: np.ndarray,
                     seq_len: int,
                     horizon_steps: int):
    """
    Direct horizon sequence creation.

    Because the data is resampled to 30 minutes:
        horizon_steps=1 -> target at t+30 min
        horizon_steps=2 -> target at t+1 hour
        horizon_steps=4 -> target at t+2 hours

    For each sample:
        X = features[i : i + seq_len]
        y = target[i + seq_len + horizon_steps - 1]
        persistence baseline = last known target value at target[i + seq_len - 1]
    """
    X, y, y_real, last_known_real = [], [], [], []

    max_i = len(features_scaled) - seq_len - horizon_steps + 1

    for i in range(max_i):
        target_index = i + seq_len + horizon_steps - 1
        last_known_index = i + seq_len - 1

        X.append(features_scaled[i : i + seq_len])
        y.append([target_scaled[target_index]])
        y_real.append(target_real[target_index])
        last_known_real.append(target_real[last_known_index])

    return (
        np.array(X, dtype=np.float32),
        np.array(y, dtype=np.float32),
        np.array(y_real, dtype=np.float32).reshape(-1),
        np.array(last_known_real, dtype=np.float32).reshape(-1),
    )


# =========================
# 10. DATA PREPARATION
# =========================
feat_arr = agg[FEATURE_COLS].values.astype(np.float32)
tgt_arr  = agg[TARGET_COL].values.astype(np.float32).reshape(-1, 1)

feature_scaler = StandardScaler()
target_scaler = StandardScaler()

X_tr_s = feature_scaler.fit_transform(feat_arr[:train_end])
X_va_s = feature_scaler.transform(feat_arr[train_end:val_end])
X_te_s = feature_scaler.transform(feat_arr[val_end:])

y_tr_s = target_scaler.fit_transform(tgt_arr[:train_end]).reshape(-1)
y_va_s = target_scaler.transform(tgt_arr[train_end:val_end]).reshape(-1)
y_te_s = target_scaler.transform(tgt_arr[val_end:]).reshape(-1)

y_tr_real = tgt_arr[:train_end].reshape(-1)
y_va_real = tgt_arr[train_end:val_end].reshape(-1)
y_te_real_series = tgt_arr[val_end:].reshape(-1)

# Save scalers for later deployment/testing
joblib.dump(feature_scaler, FEATURE_SCALER_PATH)
joblib.dump(target_scaler, TARGET_SCALER_PATH)

print(f"Feature scaler saved to: {FEATURE_SCALER_PATH}")
print(f"Target scaler saved to: {TARGET_SCALER_PATH}")


# =========================
# 11. PYTORCH LSTM MODEL
# =========================
class LSTMRegressor(nn.Module):
    def __init__(self, input_size, hidden_size=16, output_size=1):
        super(LSTMRegressor, self).__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            batch_first=True
        )

        self.fc1 = nn.Linear(hidden_size, 8)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(8, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_time_step = lstm_out[:, -1, :]
        x = self.fc1(last_time_step)
        x = self.relu(x)
        x = self.fc2(x)
        return x


# =========================
# 12. METRICS / EXPORT HELPERS
# =========================
def mean_absolute_percentage_error_safe(y_true, y_pred):
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()

    epsilon = 1e-8
    denominator = np.where(np.abs(y_true) < epsilon, epsilon, np.abs(y_true))

    return np.mean(np.abs((y_true - y_pred) / denominator)) * 100


def compute_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    rmse = math.sqrt(mse)
    mape = mean_absolute_percentage_error_safe(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return mae, mse, rmse, mape, r2


def persistence_skill_score(y_true, y_pred, last_known):
    """
    Compute RMSE(model) / RMSE(persistence baseline).
    For a horizon H, persistence predicts the future target as the last known input target value.
    """
    y_true_flat = np.array(y_true).flatten()
    y_pred_flat = np.array(y_pred).flatten()
    last_known = np.array(last_known).flatten()

    min_len = min(len(y_true_flat), len(y_pred_flat), len(last_known))
    y_true_flat = y_true_flat[:min_len]
    y_pred_flat = y_pred_flat[:min_len]
    last_known = last_known[:min_len]

    rmse_model = math.sqrt(mean_squared_error(y_true_flat, y_pred_flat))
    rmse_persist = math.sqrt(mean_squared_error(y_true_flat, last_known))
    skill = rmse_model / (rmse_persist + 1e-8)

    return skill, rmse_model, rmse_persist


def plot_predictions(y_true, y_pred, horizon_label, save_path):
    plot_len = min(100, len(y_true))

    plt.figure(figsize=(14, 5))
    plt.plot(y_true[:plot_len], label="Actual", linewidth=2)
    plt.plot(y_pred[:plot_len], label="Prediction", linewidth=2)
    plt.title(f"Actual vs Prediction - {horizon_label} Forecast - First {plot_len} Test Samples")
    plt.xlabel("Test Sample Index")
    plt.ylabel("Methane Concentration (% CH4)")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Actual vs prediction plot saved to: {save_path}")

    plt.show()
    plt.close()


def plot_loss_curve(train_loss_history, val_loss_history, horizon_label, save_path):
    """
    Save the training-vs-validation loss curve for one forecast horizon.
    The values are the average batch MSE losses for each completed epoch.
    """
    epochs = np.arange(1, len(train_loss_history) + 1)

    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_loss_history, label="Training Loss", linewidth=2)
    plt.plot(epochs, val_loss_history, label="Validation Loss", linewidth=2)
    plt.title(f"Training and Validation Loss - {horizon_label} Forecast")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    print(f"Training/validation loss curve saved to: {save_path}")

    plt.show()
    plt.close()


def export_onnx_model(model, onnx_path, input_size, seq_len):
    model.eval()
    dummy_input = torch.randn(1, seq_len, input_size, dtype=torch.float32).to(device)

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=17,
        do_constant_folding=True,
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={
            "input": {0: "batch_size"},
            "output": {0: "batch_size"},
        },
    )

    print(f"ONNX model exported to: {onnx_path}")


# =========================
# 13. TRAIN / EVALUATE / EXPORT PER HORIZON
# =========================
def train_evaluate_export_for_horizon(horizon_label, horizon_steps):
    print("\n" + "=" * 70)
    print(f"TRAINING HORIZON: {horizon_label} | horizon_steps={horizon_steps}")
    print("=" * 70)

    horizon_dir = os.path.join(MODELS_DIR, horizon_label)
    os.makedirs(horizon_dir, exist_ok=True)

    model_export_path = os.path.join(horizon_dir, f"lstm_methane_model_{horizon_label}.pt")
    onnx_export_path = os.path.join(horizon_dir, f"lstm_methane_model_{horizon_label}.onnx")
    x_test_export_path = os.path.join(horizon_dir, f"X_test_{horizon_label}.npy")
    y_test_export_path = os.path.join(horizon_dir, f"y_test_scaled_{horizon_label}.npy")
    y_test_real_export_path = os.path.join(horizon_dir, f"y_test_real_{horizon_label}.npy")
    prediction_csv_path = os.path.join(horizon_dir, f"test_predictions_{horizon_label}.csv")
    prediction_plot_path = os.path.join(horizon_dir, f"actual_vs_prediction_{horizon_label}.png")
    loss_curve_path = os.path.join(horizon_dir, f"training_validation_loss_{horizon_label}.png")
    loss_history_csv_path = os.path.join(horizon_dir, f"training_validation_loss_{horizon_label}.csv")

    X_tr, y_tr, y_tr_real_seq, last_known_tr = create_sequences(
        X_tr_s, y_tr_s, y_tr_real, SEQ_LEN, horizon_steps
    )
    X_va, y_va, y_va_real_seq, last_known_va = create_sequences(
        X_va_s, y_va_s, y_va_real, SEQ_LEN, horizon_steps
    )
    X_te, y_te, y_te_real, last_known_te = create_sequences(
        X_te_s, y_te_s, y_te_real_series, SEQ_LEN, horizon_steps
    )

    print("X_tr shape:", X_tr.shape)
    print("y_tr shape:", y_tr.shape)
    print("X_te shape:", X_te.shape)
    print("y_te shape:", y_te.shape)
    print("Number of features:", len(FEATURE_COLS))

    X_tr_tensor = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_tensor = torch.tensor(y_tr, dtype=torch.float32)

    X_va_tensor = torch.tensor(X_va, dtype=torch.float32)
    y_va_tensor = torch.tensor(y_va, dtype=torch.float32)

    X_te_tensor = torch.tensor(X_te, dtype=torch.float32)

    train_dataset = TensorDataset(X_tr_tensor, y_tr_tensor)
    val_dataset = TensorDataset(X_va_tensor, y_va_tensor)

    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        pin_memory=USE_GPU
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        pin_memory=USE_GPU
    )

    model = LSTMRegressor(
        input_size=len(FEATURE_COLS),
        hidden_size=HIDDEN_SIZE,
        output_size=1
    ).to(device)

    print(model)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")
    best_model_state = None
    patience_counter = 0

    train_loss_history = []
    val_loss_history = []

    for epoch in range(EPOCHS):
        model.train()
        train_losses = []

        for batch_X, batch_y in train_loader:
            batch_X = batch_X.to(device, non_blocking=USE_GPU)
            batch_y = batch_y.to(device, non_blocking=USE_GPU)

            optimizer.zero_grad()

            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        train_loss = np.mean(train_losses)

        model.eval()
        val_losses = []

        with torch.no_grad():
            for batch_X, batch_y in val_loader:
                batch_X = batch_X.to(device, non_blocking=USE_GPU)
                batch_y = batch_y.to(device, non_blocking=USE_GPU)

                outputs = model(batch_X)
                loss = criterion(outputs, batch_y)

                val_losses.append(loss.item())

        val_loss = np.mean(val_losses)
        val_rmse = np.sqrt(val_loss)

        train_loss_history.append(train_loss)
        val_loss_history.append(val_loss)

        print(
            f"[{horizon_label}] Epoch [{epoch + 1}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} "
            f"Val Loss: {val_loss:.6f} "
            f"Val RMSE: {val_rmse:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            print(f"[{horizon_label}] Early stopping triggered at epoch {epoch + 1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"[{horizon_label}] Best model weights restored.")

    # Export training/validation loss history and loss curve
    loss_history_df = pd.DataFrame({
        "Epoch": np.arange(1, len(train_loss_history) + 1),
        "Train_Loss": train_loss_history,
        "Validation_Loss": val_loss_history,
    })
    loss_history_df.to_csv(loss_history_csv_path, index=False)
    print(f"Training/validation loss history CSV exported to: {loss_history_csv_path}")

    plot_loss_curve(
        train_loss_history=train_loss_history,
        val_loss_history=val_loss_history,
        horizon_label=horizon_label,
        save_path=loss_curve_path,
    )

    # Prediction
    model.eval()

    with torch.no_grad():
        X_te_tensor_device = X_te_tensor.to(device, non_blocking=USE_GPU)
        predictions_scaled = model(X_te_tensor_device).cpu().numpy()

    predictions = target_scaler.inverse_transform(
        predictions_scaled.reshape(-1, 1)
    ).reshape(-1)

    print(f"[{horizon_label}] First 10 scaled predictions:")
    print(predictions_scaled[:10])

    print(f"[{horizon_label}] First 10 real predictions:")
    print(predictions[:10])

    # Metrics
    mae, mse, rmse, mape, r2 = compute_metrics(y_te_real, predictions)
    skill, rmse_model, rmse_persist = persistence_skill_score(
        y_te_real, predictions, last_known_te
    )

    print("\n" + "=" * 50)
    print(f"MODEL TEST METRICS - {horizon_label}")
    print("=" * 50)
    print(f"MAE  : {mae:.6f} % CH4")
    print(f"MSE  : {mse:.6f}")
    print(f"RMSE : {rmse:.6f} % CH4")
    print(f"MAPE : {mape:.4f} %")
    print(f"R2   : {r2:.6f}")
    print("=" * 50)

    print("\n" + "=" * 50)
    print(f"PERSISTENCE SKILL SCORE - {horizon_label}")
    print("=" * 50)
    print(f"  RMSE (model)             : {rmse_model:.6f} % CH4")
    print(f"  RMSE (persistence ŷ=y(t)): {rmse_persist:.6f} % CH4")
    print(f"  Skill score              : {skill:.4f}")

    if skill < 0.8:
        verdict = "GOOD  — model beats persistence comfortably ✓"
    elif skill < 1.0:
        verdict = "MARGINAL — model beats persistence, but barely"
    else:
        verdict = "FAIL  — model is no better than predicting current value ✗"

    print(f"  Verdict                  : {verdict}")
    print("=" * 50)

    # Export .pt model
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_size": len(FEATURE_COLS),
            "hidden_size": HIDDEN_SIZE,
            "output_size": 1,
            "seq_len": SEQ_LEN,
            "forecast_mode": FORECAST_MODE,
            "horizon_label": horizon_label,
            "horizon_steps": horizon_steps,
            "horizon_minutes": horizon_steps * 30,
            "feature_cols": FEATURE_COLS,
            "target_col": TARGET_COL,
            "use_dwt": USE_DWT,
            "dwt_level": DWT_LEVEL,
            "dwt_threshold_scale": DWT_THRESHOLD_SCALE,
            "feature_scaler_path": FEATURE_SCALER_PATH,
            "target_scaler_path": TARGET_SCALER_PATH,
            "loss_history": {
                "train_loss": train_loss_history,
                "validation_loss": val_loss_history,
            },
            "metrics": {
                "MAE": mae,
                "MSE": mse,
                "RMSE": rmse,
                "MAPE": mape,
                "R2": r2,
                "PersistenceSkill": skill,
                "RMSE_Model": rmse_model,
                "RMSE_Persistence": rmse_persist,
            }
        },
        model_export_path
    )

    print(f"PyTorch model exported to: {model_export_path}")

    # Export .onnx model
    export_onnx_model(
        model=model,
        onnx_path=onnx_export_path,
        input_size=len(FEATURE_COLS),
        seq_len=SEQ_LEN,
    )

    # Export test arrays
    np.save(x_test_export_path, X_te)
    np.save(y_test_export_path, y_te)
    np.save(y_test_real_export_path, y_te_real)

    print(f"X_test exported to: {x_test_export_path}")
    print(f"y_test scaled exported to: {y_test_export_path}")
    print(f"y_test real exported to: {y_test_real_export_path}")

    # Export prediction CSV
    test_results = pd.DataFrame({
        "Actual": y_te_real,
        "Prediction": predictions,
        "Persistence": last_known_te,
        "Error": y_te_real - predictions,
        "Persistence_Error": y_te_real - last_known_te,
    })

    test_results.to_csv(prediction_csv_path, index=False)
    print(f"Test prediction CSV exported to: {prediction_csv_path}")

    # Export plot
    plot_predictions(
        y_true=y_te_real,
        y_pred=predictions,
        horizon_label=horizon_label,
        save_path=prediction_plot_path,
    )

    return {
        "horizon_label": horizon_label,
        "horizon_steps": horizon_steps,
        "model_path": model_export_path,
        "onnx_path": onnx_export_path,
        "prediction_csv_path": prediction_csv_path,
        "prediction_plot_path": prediction_plot_path,
        "loss_curve_path": loss_curve_path,
        "loss_history_csv_path": loss_history_csv_path,
        "best_val_loss": best_val_loss,
        "epochs_completed": len(train_loss_history),
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "MAPE": mape,
        "R2": r2,
        "PersistenceSkill": skill,
        "RMSE_Model": rmse_model,
        "RMSE_Persistence": rmse_persist,
    }


# =========================
# 14. RUN ALL SELECTED HORIZONS
# =========================
all_results = []

for horizon_label, horizon_steps in FORECAST_HORIZONS.items():
    result = train_evaluate_export_for_horizon(horizon_label, horizon_steps)
    all_results.append(result)

summary_df = pd.DataFrame(all_results)
summary_path = str(_BASE_DIR / "forecast_summary_metrics.csv")
summary_df.to_csv(summary_path, index=False)

print("\n" + "=" * 70)
print("FORECAST SUMMARY")
print("=" * 70)
print(summary_df)
print(f"Summary metrics exported to: {summary_path}")
print("=" * 70)
