import os
import math
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")

# Initial configuration trainer (60-min resampling, 3 features, hidden=64)
# Superseded by training.py — kept for reference.
_BASE_DIR = Path(__file__).parent.parent   # fyp_final/
CSV_PATH  = str(_BASE_DIR / "dataset/methane_data.csv")

# Use only MM256_mean as input feature
FEATURE_COLS = ["MM256_mean", "MM256_max", "MM256_std"]
TARGET_COL = "MM256_mean"

# 60-minute frequency dataset
SEQUENCE_LENGTH = 24           # past 24 hours
FORECAST_WINDOWS = [1, 2, 4]   # 1h, 2h, 4h ahead

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15

BATCH_SIZE = 32
HIDDEN_SIZE = 64
NUM_LAYERS = 2
DROPOUT = 0.2

LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-5

EPOCHS = 80
PATIENCE = 10

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

OUTPUT_DIR = str(_BASE_DIR / "models/initial_config")
os.makedirs(OUTPUT_DIR, exist_ok=True)



# REPRODUCIBILITY

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


set_seed()


# DATASET CLASS

class SequenceDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]



# MODEL DEFINITION

class MultiStepLSTM(nn.Module):
    def __init__(self, input_size, output_steps):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=HIDDEN_SIZE,
            num_layers=NUM_LAYERS,
            dropout=DROPOUT if NUM_LAYERS > 1 else 0.0,
            batch_first=True
        )

        self.fc = nn.Sequential(
            nn.Linear(HIDDEN_SIZE, HIDDEN_SIZE),
            nn.ReLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN_SIZE, output_steps)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out



# DATA LOADING AND PREPERATION FOR TRAINING

def load_dataset(csv_path):
    df = pd.read_csv(csv_path)

    if "datetime" in df.columns:
        df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
        df = df.sort_values("datetime").reset_index(drop=True)

    required_cols = list(dict.fromkeys(FEATURE_COLS + [TARGET_COL]))

    missing_cols = [c for c in required_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Missing columns: {missing_cols}\n"
            f"Available columns: {list(df.columns)}"
        )

    df = df.replace([np.inf, -np.inf], np.nan)
    df[required_cols] = df[required_cols].apply(pd.to_numeric, errors="coerce")
    df[required_cols] = df[required_cols].interpolate(method="linear", limit_direction="both")
    df[required_cols] = df[required_cols].ffill().bfill()

    return df


def split_data(features, target, datetimes=None):
    n = len(features)

    train_end = int(n * TRAIN_RATIO)
    val_end = train_end + int(n * VAL_RATIO)

    X_train = features[:train_end]
    y_train = target[:train_end]

    X_val = features[train_end:val_end]
    y_val = target[train_end:val_end]

    X_test = features[val_end:]
    y_test = target[val_end:]

    if datetimes is None:
        return X_train, y_train, X_val, y_val, X_test, y_test

    dt_train = datetimes[:train_end]
    dt_val = datetimes[train_end:val_end]
    dt_test = datetimes[val_end:]

    return X_train, y_train, X_val, y_val, X_test, y_test, dt_train, dt_val, dt_test


def create_sequences(features, target, datetimes, sequence_length, output_steps):
    X, y, y_time = [], [], []

    max_start = len(features) - sequence_length - output_steps + 1

    for i in range(max_start):
        X.append(features[i:i + sequence_length])
        y.append(target[i + sequence_length:i + sequence_length + output_steps])

        if datetimes is not None:
            y_time.append(datetimes[i + sequence_length:i + sequence_length + output_steps])

    X = np.array(X, dtype=np.float32)
    y = np.array(y, dtype=np.float32)

    if datetimes is not None:
        y_time = np.array(y_time, dtype=object)
        return X, y, y_time

    return X, y, None



# TRAIN / EVAL

def train_epoch(model, loader, criterion, optimizer):
    model.train()
    total_loss = 0.0

    for X, y in loader:
        X = X.to(DEVICE)
        y = y.to(DEVICE)

        optimizer.zero_grad()
        pred = model(X)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * X.size(0)

    return total_loss / len(loader.dataset)


def evaluate(model, loader, criterion):
    model.eval()
    total_loss = 0.0
    preds, trues = [], []

    with torch.no_grad():
        for X, y in loader:
            X = X.to(DEVICE)
            y = y.to(DEVICE)

            pred = model(X)
            loss = criterion(pred, y)

            total_loss += loss.item() * X.size(0)
            preds.append(pred.cpu().numpy())
            trues.append(y.cpu().numpy())

    preds = np.vstack(preds)
    trues = np.vstack(trues)

    return total_loss / len(loader.dataset), trues, preds



# METRICS

def compute_overall_metrics(y_true, y_pred):
    yt = y_true.reshape(-1)
    yp = y_pred.reshape(-1)

    mse = mean_squared_error(yt, yp)
    mae = mean_absolute_error(yt, yp)
    rmse = math.sqrt(mse)
    r2 = r2_score(yt, yp)

    eps = 1e-8
    mape = np.mean(np.abs((yt - yp) / (np.abs(yt) + eps))) * 100.0
    smape = 100.0 * np.mean(2.0 * np.abs(yp - yt) / (np.abs(yt) + np.abs(yp) + eps))

    return {
        "MSE": mse,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE_percent": mape,
        "sMAPE_percent": smape
    }


def compute_per_horizon_metrics(y_true, y_pred):
    rows = []
    eps = 1e-8

    for h in range(y_true.shape[1]):
        yt = y_true[:, h]
        yp = y_pred[:, h]

        mse = mean_squared_error(yt, yp)
        mae = mean_absolute_error(yt, yp)
        rmse = math.sqrt(mse)
        r2 = r2_score(yt, yp)
        mape = np.mean(np.abs((yt - yp) / (np.abs(yt) + eps))) * 100.0
        smape = 100.0 * np.mean(2.0 * np.abs(yp - yt) / (np.abs(yt) + np.abs(yp) + eps))

        rows.append({
            "Horizon_Hour": h + 1,
            "MSE": mse,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "MAPE_percent": mape,
            "sMAPE_percent": smape
        })

    return pd.DataFrame(rows)



# PLOTTING  - NOT RELATED TO THE PLOTTING DONE IN THE DASHBOARD

def save_loss_curve(train_history, val_history, output_dir, forecast_window):
    plt.figure(figsize=(8, 5))
    plt.plot(train_history, label="Train Loss")
    plt.plot(val_history, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("MSE Loss")
    plt.title(f"Loss Curve ({forecast_window}h Forecast)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "loss_curve.png"), dpi=300)
    plt.close()


def save_metric_curves(per_horizon_df, output_dir, forecast_window):
    for metric in ["MSE", "RMSE", "MAE", "R2"]:
        plt.figure(figsize=(8, 5))
        plt.plot(per_horizon_df["Horizon_Hour"], per_horizon_df[metric], marker="o")
        plt.xlabel("Forecast Horizon (hours ahead)")
        plt.ylabel(metric)
        plt.title(f"{metric} by Horizon ({forecast_window}h Forecast)")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{metric.lower()}_by_horizon.png"), dpi=300)
        plt.close()


def save_prediction_plots(y_true, y_pred, output_dir, forecast_window):
    if forecast_window == 1:
        horizons = [1]
    elif forecast_window == 2:
        horizons = [1, 2]
    elif forecast_window == 4:
        horizons = [1, 2, 4]
    else:
        horizons = [1, forecast_window]

    horizons = [h for h in horizons if h <= y_true.shape[1]]

    for h in horizons:
        idx = h - 1
        plt.figure(figsize=(12, 5))
        plt.plot(y_true[:, idx], label=f"Actual t+{h}h")
        plt.plot(y_pred[:, idx], label=f"Predicted t+{h}h")
        plt.xlabel("Test Sample")
        plt.ylabel(TARGET_COL)
        plt.title(f"Actual vs Predicted ({forecast_window}h Forecast, Horizon t+{h}h)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"actual_vs_pred_tplus_{h}h.png"), dpi=300)
        plt.close()


def build_combined_forecast_dataframe(df, forecast_outputs):
    combined_df = df[["datetime", TARGET_COL]].copy()

    for horizon, pred_df in forecast_outputs.items():
        pred_col = f"Pred_{horizon}h"
        combined_df[pred_col] = np.nan

        dt_col = f"Datetime_t+{horizon}h"
        val_col = f"Predicted_t+{horizon}h"

        if dt_col not in pred_df.columns or val_col not in pred_df.columns:
            continue

        pred_temp = pred_df[[dt_col, val_col]].copy()
        pred_temp.columns = ["datetime", pred_col]
        pred_temp["datetime"] = pd.to_datetime(pred_temp["datetime"], errors="coerce")

        combined_df = combined_df.merge(pred_temp, on="datetime", how="left", suffixes=("", "_new"))

        if f"{pred_col}_new" in combined_df.columns:
            combined_df[pred_col] = combined_df[f"{pred_col}_new"].combine_first(combined_df[pred_col])
            combined_df.drop(columns=[f"{pred_col}_new"], inplace=True)

    return combined_df


def save_combined_forecast_plot(combined_df, output_dir, show_fraction=0.5):
    # keep only last X% of data
    n = len(combined_df)
    start_idx = int(n * (1 - show_fraction))
    df_plot = combined_df.iloc[start_idx:].copy()

    plt.figure(figsize=(16, 6))

    # real data
    plt.plot(df_plot["datetime"], df_plot[TARGET_COL], label="real", linewidth=1.8)

    # forecasts
    if "Pred_1h" in df_plot.columns:
        plt.plot(df_plot["datetime"], df_plot["Pred_1h"], label="1h", linewidth=2)
    if "Pred_2h" in df_plot.columns:
        plt.plot(df_plot["datetime"], df_plot["Pred_2h"], label="2h", linewidth=2)
    if "Pred_4h" in df_plot.columns:
        plt.plot(df_plot["datetime"], df_plot["Pred_4h"], label="4h", linewidth=2)

    plt.xlabel("Datetime")
    plt.ylabel("Gas concentration")
    plt.title(f"Forecast Visualization (Last {int(show_fraction*100)}% of Data)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "combined_forecast_plot_zoomed.png"), dpi=300)
    plt.close()




# TRAIN ONE FORECAST WINDOW

def train_for_window(features, target, datetimes, forecast_window):
    print("\n" + "=" * 70)
    print(f"Training model for {forecast_window}-hour forecasting window")
    print("=" * 70)

    run_dir = os.path.join(OUTPUT_DIR, f"{forecast_window}h")
    os.makedirs(run_dir, exist_ok=True)
    model_path = os.path.join(run_dir, "best_model.pt")

    split_result = split_data(features, target, datetimes)
    X_train_raw, y_train_raw, X_val_raw, y_val_raw, X_test_raw, y_test_raw, _, _, dt_test = split_result

    x_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_train_scaled = x_scaler.fit_transform(X_train_raw)
    X_val_scaled = x_scaler.transform(X_val_raw)
    X_test_scaled = x_scaler.transform(X_test_raw)

    y_train_scaled = y_scaler.fit_transform(y_train_raw.reshape(-1, 1)).flatten()
    y_val_scaled = y_scaler.transform(y_val_raw.reshape(-1, 1)).flatten()
    y_test_scaled = y_scaler.transform(y_test_raw.reshape(-1, 1)).flatten()

    X_train, y_train, _ = create_sequences(
        X_train_scaled, y_train_scaled, None, SEQUENCE_LENGTH, forecast_window
    )
    X_val, y_val, _ = create_sequences(
        X_val_scaled, y_val_scaled, None, SEQUENCE_LENGTH, forecast_window
    )
    X_test, y_test, y_test_time = create_sequences(
        X_test_scaled, y_test_scaled, dt_test, SEQUENCE_LENGTH, forecast_window
    )

    
    # SAVES DATA FOR EDGE DEVICE
    
    
    np.save(os.path.join(run_dir, "X_test.npy"), X_test)
    np.save(os.path.join(run_dir, "y_test.npy"), y_test)
    
    # Save scalers
    import joblib
    joblib.dump(x_scaler, os.path.join(run_dir, "x_scaler.pkl"))
    joblib.dump(y_scaler, os.path.join(run_dir, "y_scaler.pkl"))
    
    print("✅ Test data exported for Jetson")

    print("Train shape:", X_train.shape, y_train.shape)
    print("Val shape:", X_val.shape, y_val.shape)
    print("Test shape:", X_test.shape, y_test.shape)

    train_loader = DataLoader(SequenceDataset(X_train, y_train), batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(SequenceDataset(X_val, y_val), batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(SequenceDataset(X_test, y_test), batch_size=BATCH_SIZE, shuffle=False)

    model = MultiStepLSTM(
        input_size=X_train.shape[2],
        output_steps=forecast_window
    ).to(DEVICE)

    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    best_val_loss = float("inf")
    patience_counter = 0
    train_history = []
    val_history = []

    for epoch in range(EPOCHS):
        train_loss = train_epoch(model, train_loader, criterion, optimizer)
        val_loss, _, _ = evaluate(model, val_loader, criterion)

        train_history.append(train_loss)
        val_history.append(val_loss)

        print(
            f"Window {forecast_window:02d}h | "
            f"Epoch [{epoch + 1:03d}/{EPOCHS}] "
            f"Train Loss: {train_loss:.6f} | Val Loss: {val_loss:.6f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            torch.save(model.state_dict(), model_path)
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch + 1}.")
                break

    model.load_state_dict(torch.load(model_path, map_location=DEVICE))

    test_loss, y_true_scaled, y_pred_scaled = evaluate(model, test_loader, criterion)

    y_true = y_scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).reshape(y_true_scaled.shape)
    y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(y_pred_scaled.shape)

    overall_metrics = compute_overall_metrics(y_true, y_pred)
    per_horizon_df = compute_per_horizon_metrics(y_true, y_pred)

    print("\n===== TEST RESULTS =====")
    print(f"Forecast window: {forecast_window} hour(s)")
    print(f"Test Loss (scaled MSE): {test_loss:.6f}")
    for k, v in overall_metrics.items():
        print(f"{k}: {v:.6f}")

    overall_df = pd.DataFrame([{
        "Target": TARGET_COL,
        "Input_Features": ", ".join(FEATURE_COLS),
        "Sequence_Length": SEQUENCE_LENGTH,
        "Output_Steps_Hours": forecast_window,
        "Test_Loss_Scaled_MSE": test_loss,
        **overall_metrics
    }])
    overall_df.to_csv(os.path.join(run_dir, "overall_metrics.csv"), index=False)

    per_horizon_df.to_csv(os.path.join(run_dir, "per_horizon_metrics.csv"), index=False)

    pred_data = {}
    for h in range(forecast_window):
        pred_data[f"Datetime_t+{h+1}h"] = y_test_time[:, h] if y_test_time is not None else None
        pred_data[f"Actual_t+{h+1}h"] = y_true[:, h]
        pred_data[f"Predicted_t+{h+1}h"] = y_pred[:, h]
        pred_data[f"Error_t+{h+1}h"] = y_true[:, h] - y_pred[:, h]

    pred_df = pd.DataFrame(pred_data)
    pred_df.to_csv(os.path.join(run_dir, "multistep_test_predictions.csv"), index=False)

    save_loss_curve(train_history, val_history, run_dir, forecast_window)
    save_metric_curves(per_horizon_df, run_dir, forecast_window)
    save_prediction_plots(y_true, y_pred, run_dir, forecast_window)

    return {
        "summary": {
            "Forecast_Window_Hours": forecast_window,
            "Test_Loss_Scaled_MSE": test_loss,
            **overall_metrics
        },
        "pred_df": pred_df
    }



# MAIN function
def main():
    print("Using device:", DEVICE)

    df = load_dataset(CSV_PATH)

    print("Columns in dataset:")
    print(df.columns.tolist())
    print("\nFeature columns:", FEATURE_COLS)
    print("Target column:", TARGET_COL)

    features = df[FEATURE_COLS].values.astype(np.float32)
    target = df[TARGET_COL].values.astype(np.float32)
    datetimes = df["datetime"].values if "datetime" in df.columns else None

    summary_rows = []
    forecast_outputs = {}

    for forecast_window in FORECAST_WINDOWS:
        result = train_for_window(features, target, datetimes, forecast_window)
        summary_rows.append(result["summary"])
        forecast_outputs[forecast_window] = result["pred_df"]

    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "summary_all_models.csv"), index=False)

    if "datetime" in df.columns:
        combined_df = build_combined_forecast_dataframe(df, forecast_outputs)
        combined_df.to_csv(os.path.join(OUTPUT_DIR, "combined_forecasts.csv"), index=False)
        save_combined_forecast_plot(combined_df, OUTPUT_DIR)

    print("\n" + "=" * 70)
    print("ALL MODEL TRAINING COMPLETED")
    print("=" * 70)
    print(summary_df)
    print(f"\nAll outputs saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()