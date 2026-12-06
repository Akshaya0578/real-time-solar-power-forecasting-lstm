import glob
import os
import numpy as np
import pandas as pd

# 1. Load Site 1 (50 MW)
folder_path = r"C:\Users\aksha\OneDrive\Desktop\Original Data\Solar station og"
files = glob.glob(os.path.join(folder_path, "**", "*site 1*.xls*"), recursive=True)

if not files:
    raise FileNotFoundError(f"No matching Excel file found in {folder_path}")

site1_file = files[0]
print(f"Loading: {os.path.basename(site1_file)}")
df_raw = pd.read_excel(site1_file)
df_raw.columns = df_raw.columns.astype(str).str.strip()

# Standardize columns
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
df = df.dropna(subset=["timestamp"]).drop_duplicates(subset=["timestamp"])
df = df.sort_values("timestamp").set_index("timestamp")

for col in ["tsi", "dni", "ghi", "at", "pow"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.interpolate(method="linear").bfill().ffill()

# 2. Slice 5 Months: Nov 1, 2019 to Mar 31, 2020 (Section IV-A)
df_5months = df.loc["2019-11-01 00:00:00":"2020-03-31 23:45:00"].copy()

# 3. Dynamic Sunrise-Sunset Window Filtering (theta = 2 hours)
theta = pd.Timedelta(hours=2)
cleaned_days = []

for date, day_data in df_5months.groupby(df_5months.index.date):
    active_sun = day_data[day_data["ghi"] > 0]
    if not active_sun.empty:
        sunrise = active_sun.index.min()
        sunset = active_sun.index.max()
        start_w = max(day_data.index.min(), sunrise - theta)
        end_w = min(day_data.index.max(), sunset + theta)
        cleaned_days.append(day_data.loc[start_w:end_w])

df_dynamic = pd.concat(cleaned_days)
print(f"\nRaw 5-month records: {len(df_5months)}")
print(f"Dynamic window (night removed) records: {len(df_dynamic)}")

# 4. Train (Nov 2019 - Feb 2020) & Online Test (March 2020) Split
train_df = df_dynamic.loc["2019-11-01":"2020-02-29"]
test_df = df_dynamic.loc["2020-03-01":"2020-03-31"]

print(f"Initial Training rows (Nov-Feb): {len(train_df)}")
print(f"Online Learning/Test rows (March): {len(test_df)}")
