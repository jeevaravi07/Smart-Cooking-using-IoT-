
import os
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = "dataset.csv"
MODEL_DIR = "models"

TARGET_COLUMN = "future_temperature_5min_c"

os.makedirs(MODEL_DIR, exist_ok=True)

print("\n========================================")
print(" SMART COOKING - FUTURE TEMPERATURE")
print("          PREDICTION SYSTEM")
print("========================================\n")

# ==========================================
# LOAD DATASET
# ==========================================

if not os.path.exists(DATASET_PATH):
    raise FileNotFoundError(
        f"Dataset not found: {DATASET_PATH}"
    )

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# ==========================================
# DATA PREPROCESSING
# ==========================================

required_columns = [
    "timestamp",
    "room_temperature_c",
    "future_temperature_5min_c",
    "temperature_change_5min_c"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Missing column: {col}")

df["timestamp"] = pd.to_datetime(
    df["timestamp"], errors="coerce"
)

df["room_temperature_c"] = pd.to_numeric(
    df["room_temperature_c"], errors="coerce"
)

df["future_temperature_5min_c"] = pd.to_numeric(
    df["future_temperature_5min_c"], errors="coerce"
)

df["temperature_change_5min_c"] = pd.to_numeric(
    df["temperature_change_5min_c"], errors="coerce"
)

df.dropna(subset=required_columns, inplace=True)

df = df.sort_values("timestamp").reset_index(drop=True)

print("\nPreprocessing completed!")
print("Clean dataset shape:", df.shape)

# ==========================================
# FEATURE ENGINEERING
# ==========================================

df["hour"] = df["timestamp"].dt.hour
df["minute"] = df["timestamp"].dt.minute
df["day_of_week"] = df["timestamp"].dt.dayofweek

df["temperature_lag_1"] = (
    df["room_temperature_c"].shift(1)
)

df["temperature_lag_2"] = (
    df["room_temperature_c"].shift(2)
)

df["temperature_lag_3"] = (
    df["room_temperature_c"].shift(3)
)

df["temperature_avg_5"] = (
    df["room_temperature_c"]
    .rolling(window=5)
    .mean()
)

df["temperature_avg_10"] = (
    df["room_temperature_c"]
    .rolling(window=10)
    .mean()
)

df["temperature_std_5"] = (
    df["room_temperature_c"]
    .rolling(window=5)
    .std()
)

# Remove rows created by lag and rolling operations
df.dropna(inplace=True)
df.reset_index(drop=True, inplace=True)

FEATURE_COLUMNS = [
    "room_temperature_c",
    "temperature_lag_1",
    "temperature_lag_2",
    "temperature_lag_3",
    "temperature_avg_5",
    "temperature_avg_10",
    "temperature_std_5",
    "hour",
    "minute",
    "day_of_week"
]

X = df[FEATURE_COLUMNS]
y = df[TARGET_COLUMN]

print("\nFeature columns:", FEATURE_COLUMNS)
print("Input shape:", X.shape)
print("Target shape:", y.shape)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

# Time-series data must remain chronological.
split_index = int(len(df) * 0.80)

X_train = X.iloc[:split_index]
X_test = X.iloc[split_index:]

y_train = y.iloc[:split_index]
y_test = y.iloc[split_index:]

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# ==========================================
# FEATURE SCALING
# ==========================================

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

joblib.dump(
    scaler,
    os.path.join(MODEL_DIR, "scaler.pkl")
)

# ==========================================
# DEFINE MODELS
# ==========================================

models = {
    "Linear Regression": LinearRegression(),

    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=15,
        min_samples_split=4,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Extra Trees": ExtraTreesRegressor(
        n_estimators=200,
        max_depth=15,
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.9,
        colsample_bytree=0.9,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
}

# ==========================================
# MODEL TRAINING AND EVALUATION
# ==========================================

results = []
trained_models = {}

for name, model in models.items():

    print("\n----------------------------------------")
    print("Training:", name)
    print("----------------------------------------")

    # Linear Regression uses scaled features.
    # Tree-based models use original features.
    if name == "Linear Regression":
        model.fit(X_train_scaled, y_train)
        predictions = model.predict(X_test_scaled)
    else:
        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(
        mean_squared_error(y_test, predictions)
    )

    r2 = r2_score(y_test, predictions)

    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R2 Score:", round(r2, 4))

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })

    trained_models[name] = model

    filename = (
        name.lower().replace(" ", "_")
        + "_model.pkl"
    )

    joblib.dump(
        model,
        os.path.join(MODEL_DIR, filename)
    )

# ==========================================
# MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="MAE",
    ascending=True
).reset_index(drop=True)

print("\n========================================")
print("          MODEL COMPARISON")
print("========================================")

print(results_df.to_string(index=False))

results_df.to_csv(
    os.path.join(MODEL_DIR, "model_results.csv"),
    index=False
)

# ==========================================
# SELECT BEST MODEL
# ==========================================

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    os.path.join(MODEL_DIR, "best_model.pkl")
)

joblib.dump(
    FEATURE_COLUMNS,
    os.path.join(MODEL_DIR, "feature_columns.pkl")
)

print("\n========================================")
print("          BEST MODEL")
print("========================================")

print("Best Model:", best_model_name)
print("Best MAE:", round(results_df.iloc[0]["MAE"], 4))
print("Best RMSE:", round(results_df.iloc[0]["RMSE"], 4))
print("Best R2:", round(results_df.iloc[0]["R2 Score"], 4))

# ==========================================
# PREDICTION COMPARISON GRAPH
# ==========================================

if best_model_name == "Linear Regression":
    best_predictions = best_model.predict(X_test_scaled)
else:
    best_predictions = best_model.predict(X_test)

plt.figure(figsize=(12, 6))

plt.plot(
    y_test.values[:200],
    label="Actual Temperature",
    linewidth=2
)

plt.plot(
    best_predictions[:200],
    label="Predicted Temperature",
    linewidth=2
)

plt.xlabel("Test Sample")
plt.ylabel("Temperature (°C)")
plt.title(
    "Smart Cooking - Actual vs Future Temperature Prediction"
)

plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(MODEL_DIR, "prediction_graph.png")
)

plt.show()

# ==========================================
# SAMPLE FUTURE PREDICTION
# ==========================================

sample = X_test.iloc[[0]]

if best_model_name == "Linear Regression":
    sample_prediction = best_model.predict(
        scaler.transform(sample)
    )[0]
else:
    sample_prediction = best_model.predict(sample)[0]

current_temperature = sample["room_temperature_c"].iloc[0]

print("\n========================================")
print("       FUTURE TEMPERATURE PREDICTION")
print("========================================")

print(
    "Current Room Temperature:",
    round(current_temperature, 2), "°C"
)

print(
    "Predicted Temperature After 5 Minutes:",
    round(float(sample_prediction), 2), "°C"
)

print(
    "Expected Temperature Change:",
    round(float(sample_prediction - current_temperature), 2),
    "°C"
)

print("\nAll models trained successfully!")
print("Saved models inside:", MODEL_DIR)
