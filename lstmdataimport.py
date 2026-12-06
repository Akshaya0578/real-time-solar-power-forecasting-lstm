import glob
import os

import numpy as np
import pandas as pd

# Confirmed directory path
folder_path = os.path.join("data")
file_patterns = [
    os.path.join(folder_path, "**", "*.xls*"),
    os.path.join(folder_path, "**", "*.csv*"),
]

all_files = []
for pattern in file_patterns:
    all_files.extend(glob.glob(pattern, recursive=True))

print(f"Total files detected: {len(all_files)}")

all_dataframes = {}
for file_path in all_files:
    file_name = os.path.basename(file_path)
    try:
        if file_path.endswith((".xls", ".xlsx")):
            df = pd.read_excel(file_path)
        else:
            df = pd.read_csv(file_path)

        all_dataframes[file_name] = df
        print(f"Loaded: {file_name} | Rows: {len(df)}")
    except Exception as e:
        print(f"Error loading {file_name}: {e}")

if not all_dataframes:
    raise ValueError(f"No valid data files found in: {folder_path}")

master_df = pd.concat(all_dataframes.values(), ignore_index=True)
print(f"\nTotal combined solar records: {len(master_df)} rows.")

# --- ROBUST COLUMN MAPPING ---
df_clean = master_df.copy()
df_clean.columns = df_clean.columns.astype(str).str.strip()

rename_dict = {}
for col in df_clean.columns:
    col_lower = col.lower()
    if "time" in col_lower or "date" in col_lower:
        rename_dict[col] = "timestamp"
    elif "total solar" in col_lower or "tsi" in col_lower:
        rename_dict[col] = "tsi"
    elif "direct normal" in col_lower or "dni" in col_lower:
        rename_dict[col] = "dni"
    elif "global horizontal" in col_lower or "ghi" in col_lower:
        rename_dict[col] = "ghi"
    elif "temperature" in col_lower or "temp" in col_lower or col_lower == "at":
        rename_dict[col] = "at"
    elif "power" in col_lower or "pow" in col_lower:
        rename_dict[col] = "pow"

df_clean = df_clean.rename(columns=rename_dict)

target_cols = ["timestamp", "tsi", "dni", "ghi", "at", "pow"]
available_cols = [c for c in target_cols if c in df_clean.columns]
df_clean = df_clean[available_cols]

# Standardize timestamps and remove duplicates
df_clean["timestamp"] = pd.to_datetime(df_clean["timestamp"], errors="coerce")
df_clean = df_clean.dropna(subset=["timestamp"])
df_clean = df_clean.drop_duplicates(subset=["timestamp"])
df_clean = df_clean.sort_values("timestamp").set_index("timestamp")

# --- FIX: FORCE NUMERIC DTYPES ---
# Converts non-numeric string values/spaces into NaN so interpolate can process them
numeric_cols = [c for c in ["tsi", "dni", "ghi", "at", "pow"] if c in df_clean.columns]
for col in numeric_cols:
    df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")

# Linear interpolation for missing sensor values
df_clean = df_clean.interpolate(method="linear").bfill().ffill()

# Zero out nighttime readings while preserving continuous time steps
if "ghi" in df_clean.columns:
    zero_targets = [c for c in ["tsi", "dni", "ghi", "pow"] if c in df_clean.columns]
    df_clean.loc[df_clean["ghi"] <= 0, zero_targets] = 0.0

final_df = df_clean

print("\nData cleaning complete!")
print(f"Cleaned Continuous Records: {len(final_df)} rows")
print(final_df.info())
print(final_df.head())
