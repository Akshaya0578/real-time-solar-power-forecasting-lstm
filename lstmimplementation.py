import glob
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


def log(msg):
    print(msg, flush=True)
    sys.stdout.flush()


# --- STEP 1: HARDWARE CHECK & DEVICE SETUP ---
log("\n[1/6] Checking Hardware Acceleration...")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
log(f" -> Active Device: {device}")

if device.type == "cuda":
    log(f" -> GPU Model: {torch.cuda.get_device_name(0)}")
    torch.backends.cudnn.benchmark = True
else:
    log(" -> Running on CPU mode.")

# --- STEP 2: LOAD AND CLEAN DATA ---
log("\n[2/6] Loading Excel Data File...")
folder_path = r"C:\Users\aksha\OneDrive\Desktop\Original Data\Solar station og"
log(f" -> Searching directory: {folder_path}")

site1_files = glob.glob(
    os.path.join(folder_path, "**", "*site 1*.xls*"), recursive=True
)
if not site1_files:
    raise FileNotFoundError(
        "ERROR: Could not locate Site 1 Excel file in specified directory."
    )

site1_file = site1_files[0]
log(f" -> Found File: {site1_file}")
log(" -> Reading Excel file into pandas DataFrame...")

df_raw = pd.read_excel(
    site1_file, engine="openpyxl" if site1_file.endswith(".xlsx") else None
)
log(f" -> Raw Data Loaded! Shape: {df_raw.shape}")

log(" -> Normalizing column names...")
df_raw.columns = df_raw.columns.astype(str).str.strip()

rename_dict = {}
for col in df_raw.columns:
    c = col.lower()
    if "time" in c or "date" in c:
        rename_dict[col] = "timestamp"
    elif "total solar" in c or "tsi" in c:
        rename_dict[col] = "tsi"
    elif "direct normal" in c or "dni" in c:
        rename_dict[col] = "dni"
    elif "global horizontal" in c or "ghi" in c:
        rename_dict[col] = "ghi"
    elif "temperature" in c or "temp" in c or c == "at":
        rename_dict[col] = "at"
    elif "power" in c or "pow" in c:
        rename_dict[col] = "pow"

df = df_raw.rename(columns=rename_dict)[["timestamp", "tsi", "dni", "ghi", "at", "pow"]]
log(" -> Converting timestamps and dropping invalid rows...")
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = (
    df.dropna(subset=["timestamp"])
    .drop_duplicates(subset=["timestamp"])
    .sort_values("timestamp")
    .set_index("timestamp")
)

log(" -> Converting numeric columns and handling missing values...")
for col in ["tsi", "dni", "ghi", "at", "pow"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.interpolate(method="linear").bfill().ffill()
log(f" -> Cleaned Dataset Shape: {df.shape}")

# --- STEP 3: FAST DYNAMIC DAYLIGHT FILTERING ---
log("\n[3/6] Applying Dynamic Sunrise-Sunset Time Windowing (theta = 2 hours)...")
df_5months = df.loc["2019-11-01 00:00:00":"2020-03-31 23:45:00"].copy()
theta = pd.Timedelta(hours=2)
cleaned_days = []

grouped_days = list(df_5months.groupby(df_5months.index.date))
total_days = len(grouped_days)
log(f" -> Processing {total_days} days of solar records...")

for idx, (date, day_data) in enumerate(grouped_days, start=1):
    active_sun = day_data[day_data["ghi"] > 0]
    if not active_sun.empty:
        start_w = max(day_data.index.min(), active_sun.index.min() - theta)
        end_w = min(day_data.index.max(), active_sun.index.max() + theta)
        cleaned_days.append(day_data.loc[start_w:end_w])
    if idx % 30 == 0 or idx == total_days:
        log(
            f"    - Filtered daylight transition for Day [{idx}/{total_days}] ({date})"
        )

df_dynamic = pd.concat(cleaned_days)
log(f" -> Dynamic Filtering Completed! Total Filtered Rows: {len(df_dynamic)}")

# --- STEP 4: NORMALIZATION & SLIDING WINDOW CREATION ---
log("\n[4/6] Normalizing Features and Generating Sliding Windows...")
train_df = df_dynamic.loc["2019-11-01":"2020-02-29"]
test_df = df_dynamic.loc["2020-03-01":"2020-03-31"]

features = ["tsi", "dni", "ghi", "at"]
target_col = "pow"

X_tr_raw = train_df[features].values
y_tr_raw = train_df[[target_col]].values

log(" -> Calculating Min-Max normalization bounds on training data...")
x_min, x_max = X_tr_raw.min(axis=0), X_tr_raw.max(axis=0)
y_min, y_max = y_tr_raw.min(axis=0), y_tr_raw.max(axis=0)

x_denom = np.where((x_max - x_min) == 0, 1.0, (x_max - x_min))
y_denom = np.where((y_max - y_min) == 0, 1.0, (y_max - y_min))

train_x_scaled = (X_tr_raw - x_min) / x_denom
train_y_scaled = (y_tr_raw - y_min) / y_denom

WINDOW_SIZE, HORIZON = 128, 8
log(
    f" -> Sliding Window Parameters: Lookback Window = {WINDOW_SIZE}, Forecast Horizon = {HORIZON}"
)


def create_windows(x_data, y_data):
    X, y = [], []
    for i in range(len(x_data) - WINDOW_SIZE - HORIZON + 1):
        X.append(x_data[i : i + WINDOW_SIZE])
        y.append(y_data[i + WINDOW_SIZE : i + WINDOW_SIZE + HORIZON, 0])
    return np.array(X), np.array(y)


log(" -> Creating training windows...")
X_train, y_train = create_windows(train_x_scaled, train_y_scaled)
log(f" -> X_train Shape: {X_train.shape} | y_train Shape: {y_train.shape}")

# --- STEP 5: MODEL DEFINITION & INITIAL BATCH TRAINING (300 EPOCHS) ---
log("\n[5/6] Building LSTM Architecture and Starting Initial Batch Training...")


class SolarLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(4, 100, batch_first=True)
        self.lstm2 = nn.LSTM(100, 85, batch_first=True)
        self.lstm3 = nn.LSTM(85, 75, batch_first=True)
        self.fc = nn.Linear(75, HORIZON)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        _, (h_n, _) = self.lstm3(x)
        return self.fc(h_n[-1])


model = SolarLSTM().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

train_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    ),
    batch_size=16,
    shuffle=True,
)

initial_epochs = 300
log(f" -> Starting Batch Training ({initial_epochs} Epochs, Batch Size = 16)...")
t0 = time.time()

for epoch in range(1, initial_epochs + 1):
    model.train()
    running_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * bx.size(0)

    avg_loss = running_loss / len(train_loader.dataset)
    if epoch == 1 or epoch % 10 == 0 or epoch == initial_epochs:
        log(
            f" -> Initial Epoch [{epoch:03d}/{initial_epochs:03d}] | Loss: {avg_loss:.6f} | Time Elapsed: {time.time()-t0:.1f}s"
        )

log(f" -> Initial Batch Training Finished in {(time.time()-t0)/60:.2f} minutes!")

# --- STEP 6: ONLINE LEARNING & REAL-TIME EVALUATION ON MARCH TEST SET ---
log("\n[6/6] Starting Online Learning Loop on March Test Set...")

X_te_raw = test_df[features].values
y_te_raw = test_df[[target_col]].values

test_x_scaled = (X_te_raw - x_min) / x_denom
test_y_scaled = (y_te_raw - y_min) / y_denom

log(" -> Generating test set sliding windows...")
X_test, y_test = create_windows(test_x_scaled, test_y_scaled)
log(f" -> X_test Shape: {X_test.shape} | y_test Shape: {y_test.shape}")

online_optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
online_epochs = 50
online_predictions = []
online_actuals = []

X_test_tensor = torch.tensor(X_test, dtype=torch.float32, device=device)
y_test_tensor = torch.tensor(y_test, dtype=torch.float32, device=device)

t_online = time.time()
num_test_samples = len(X_test)
log(
    f" -> Starting sequential online updates ({num_test_samples} stream steps, {online_epochs} online epochs per step)..."
)

for i in range(num_test_samples):
    x_step = X_test_tensor[i : i + 1]
    y_step = y_test_tensor[i : i + 1]

    # 1. Predict BEFORE updating on the current sample (Test-Then-Train)
    model.eval()
    with torch.no_grad():
        pred = model(x_step)
        online_predictions.append(pred.squeeze(0).cpu().numpy())
        online_actuals.append(y_step.squeeze(0).cpu().numpy())

    # 2. Online weight update on the newly observed sample
    model.train()
    for _ in range(online_epochs):
        online_optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(x_step), y_step)
        loss.backward()
        online_optimizer.step()

    if (i + 1) % 200 == 0 or (i + 1) == num_test_samples:
        log(
            f"    - Online Step [{i + 1}/{num_test_samples}] | Elapsed: {time.time() - t_online:.1f}s"
        )

