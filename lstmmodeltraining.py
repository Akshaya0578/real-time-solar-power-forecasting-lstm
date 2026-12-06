import glob
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# --- Step 1: Load and Clean Data ---
print("1/3 Loading and cleaning Site 1...", flush=True)
folder_path = r"C:\Users\aksha\OneDrive\Desktop\Original Data\Solar station og"
files = glob.glob(os.path.join(folder_path, "**", "*site 1*.xls*"), recursive=True)

if not files:
    raise FileNotFoundError(f"No matching Excel file found in {folder_path}")

df_raw = pd.read_excel(files[0])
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
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
df = (
    df.dropna(subset=["timestamp"])
    .drop_duplicates(subset=["timestamp"])
    .sort_values("timestamp")
    .set_index("timestamp")
)

for col in ["tsi", "dni", "ghi", "at", "pow"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
df = df.interpolate(method="linear").bfill().ffill()

# Dynamic daylight filtering (Nov 2019 - Mar 2020)
df_5months = df.loc["2019-11-01 00:00:00":"2020-03-31 23:45:00"].copy()
theta = pd.Timedelta(hours=2)
cleaned_days = []

for date, day_data in df_5months.groupby(df_5months.index.date):
    active_sun = day_data[day_data["ghi"] > 0]
    if not active_sun.empty:
        start_w = max(day_data.index.min(), active_sun.index.min() - theta)
        end_w = min(day_data.index.max(), active_sun.index.max() + theta)
        cleaned_days.append(day_data.loc[start_w:end_w])

df_dynamic = pd.concat(cleaned_days)

# --- Step 2: Normalization and Sliding Windows ---
print("2/3 Generating sliding windows...", flush=True)
train_df = df_dynamic.loc["2019-11-01":"2020-02-29"]
test_df = df_dynamic.loc["2020-03-01":"2020-03-31"]

features, target = ["tsi", "dni", "ghi", "at"], "pow"
X_tr_raw, y_tr_raw = train_df[features].values, train_df[[target]].values
X_te_raw, y_te_raw = test_df[features].values, test_df[[target]].values

x_min, x_max = X_tr_raw.min(axis=0), X_tr_raw.max(axis=0)
y_min, y_max = y_tr_raw.min(axis=0), y_tr_raw.max(axis=0)

x_denom = np.where((x_max - x_min) == 0, 1.0, (x_max - x_min))
y_denom = np.where((y_max - y_min) == 0, 1.0, (y_max - y_min))

train_x_scaled = (X_tr_raw - x_min) / x_denom
train_y_scaled = (y_tr_raw - y_min) / y_denom
test_x_scaled = (X_te_raw - x_min) / x_denom
test_y_scaled = (y_te_raw - y_min) / y_denom

WINDOW_SIZE, HORIZON = 128, 8


def create_windows(x_data, y_data):
    X, y = [], []
    for i in range(len(x_data) - WINDOW_SIZE - HORIZON + 1):
        X.append(x_data[i : i + WINDOW_SIZE])
        y.append(y_data[i + WINDOW_SIZE : i + WINDOW_SIZE + HORIZON, 0])
    return np.array(X), np.array(y)


X_train, y_train = create_windows(train_x_scaled, train_y_scaled)
X_test, y_test = create_windows(test_x_scaled, test_y_scaled)

# --- Step 3: Model Definition & Training ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(
    f"3/3 Starting model training on {device} (X_train: {X_train.shape})...",
    flush=True,
)

# Updated batch_size to 16 as specified in Table 2 of the paper
train_loader = DataLoader(
    TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32),
    ),
    batch_size=16,
    shuffle=True,
)


class SolarLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm1 = nn.LSTM(4, 100, batch_first=True)
        self.lstm2 = nn.LSTM(100, 85, batch_first=True)
        self.lstm3 = nn.LSTM(85, 75, batch_first=True)
        self.fc = nn.Linear(75, 8)

    def forward(self, x):
        x, _ = self.lstm1(x)
        x, _ = self.lstm2(x)
        _, (h_n, _) = self.lstm3(x)
        return self.fc(h_n[-1])


model = SolarLSTM().to(device)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

# Updated epochs to 300 for initial training as specified in Table 2 of the paper
epochs = 300
t0 = time.time()

for epoch in range(1, epochs + 1):
    model.train()
    running_loss = 0.0
    for bx, by in train_loader:
        bx, by = bx.to(device), by.to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = criterion(model(bx), by)
        loss.backward()
        optimizer.step()
        running_loss += loss.item() * bx.size(0)

    avg_loss = running_loss / len(train_loader.dataset)
    if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
        print(
            f"Epoch [{epoch:03d}/{epochs:03d}] | Loss: {avg_loss:.6f} | Elapsed: {time.time()-t0:.1f}s",
            flush=True,
        )

print(f"\nTraining successfully finished in {(time.time()-t0)/60:.2f} minutes!")
