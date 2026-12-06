import numpy as np

# 1. Feature & Target Selection (Table 2: 4 input features)
feature_cols = ["tsi", "dni", "ghi", "at"]
target_col = "pow"

X_train_raw = train_df[feature_cols].values
y_train_raw = train_df[[target_col]].values
X_test_raw = test_df[feature_cols].values
y_test_raw = test_df[[target_col]].values

# 2. MinMax Normalization using pure NumPy (Fitted on Training Set Only)
x_min = X_train_raw.min(axis=0)
x_max = X_train_raw.max(axis=0)
y_min = y_train_raw.min(axis=0)
y_max = y_train_raw.max(axis=0)

# Prevent division by zero if max == min
x_denom = np.where((x_max - x_min) == 0, 1.0, (x_max - x_min))
y_denom = np.where((y_max - y_min) == 0, 1.0, (y_max - y_min))

train_x_scaled = (X_train_raw - x_min) / x_denom
train_y_scaled = (y_train_raw - y_min) / y_denom
test_x_scaled = (X_test_raw - x_min) / x_denom
test_y_scaled = (y_test_raw - y_min) / y_denom

# 3. Sliding Window Creation (Window size = 128, Horizon = 8 steps / 2 hours)
WINDOW_SIZE = 128
HORIZON = 8


def create_sliding_windows(x_data, y_data, window_size, horizon):
    X, y = [], []
    for i in range(len(x_data) - window_size - horizon + 1):
        X.append(x_data[i : i + window_size])
        y.append(y_data[i + window_size : i + window_size + horizon, 0])
    return np.array(X), np.array(y)


X_train, y_train = create_sliding_windows(
    train_x_scaled, train_y_scaled, WINDOW_SIZE, HORIZON
)
X_test, y_test = create_sliding_windows(
    test_x_scaled, test_y_scaled, WINDOW_SIZE, HORIZON
)

print(f"X_train shape: {X_train.shape} -> (samples, window_size, features)")
print(f"y_train shape: {y_train.shape} -> (samples, horizon_steps)")
print(f"X_test shape:  {X_test.shape}")
print(f"y_test shape:  {y_test.shape}")
