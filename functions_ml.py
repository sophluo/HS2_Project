import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import time
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt

def prepare_data(df):
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")

    if df["measure_type"].mode().iloc[0] == "air_quality":
        target_col = "pm10_ug_m3"
    elif df["measure_type"].mode().iloc[0] == "noise":
        target_col = "noise_leq"
    elif df["measure_type"].mode().iloc[0] == "vibration":  # fixed typo
        target_col = "ppv_resultant"

    # Keep the raw target untouched — this is what you'll evaluate against
    df["target_raw"] = df[target_col]

    # Track which rows were imputed, before you fill anything
    df["target_was_imputed"] = df[target_col].isna()

    # Imputed version, used ONLY for building features (lags, rolling means)
    # so a short gap doesn't wipe out every lag feature that touches it
    df["target_imputed"] = df[target_col].ffill(limit=6)

    # Time-based features
    df["hour"] = df.index.hour
    df["day_of_week"] = df.index.dayofweek
    df["month"] = df.index.month
    df["year"] = df.index.year
    df["day_of_year"] = df.index.dayofyear
    df["is_weekend"] = df["day_of_week"].isin([5, 6]).astype(int)

    mask = (((df["day_of_week"] < 5) & (df["hour"] >= 8) & (df["hour"] < 18)) | ((df["day_of_week"] == 5) & (df["hour"] >= 8) & (df["hour"] < 13)))
    df["during_work_hours"] = mask.astype(int)

    # Rolling means and lags built from the IMPUTED series (continuous)
    df["rolling_mean_3h"]  = df["target_imputed"].rolling(3,  min_periods=1).mean().shift(1)
    df["rolling_mean_6h"]  = df["target_imputed"].rolling(6,  min_periods=1).mean().shift(1)
    df["rolling_mean_24h"] = df["target_imputed"].rolling(24, min_periods=1).mean().shift(1)
    df["lag_1"]  = df["target_imputed"].shift(1)
    df["lag_2"]  = df["target_imputed"].shift(2)
    df["lag_3"]  = df["target_imputed"].shift(3)
    # df["lag_4"]  = df["target_imputed"].shift(4)
    # df["lag_5"]  = df["target_imputed"].shift(5)
    # df["lag_6"]  = df["target_imputed"].shift(6)
    # df["lag_7"]  = df["target_imputed"].shift(7)
    # df["lag_8"]  = df["target_imputed"].shift(8)
    # df["lag_9"]  = df["target_imputed"].shift(9)
    # df["lag_10"] = df["target_imputed"].shift(10)
    # df["lag_11"] = df["target_imputed"].shift(11)
    # df["lag_12"] = df["target_imputed"].shift(12)
    # df["lag_13"] = df["target_imputed"].shift(13)
    # df["lag_14"] = df["target_imputed"].shift(14)
    # df["lag_15"] = df["target_imputed"].shift(15)
    # df["lag_16"] = df["target_imputed"].shift(16)
    # df["lag_17"] = df["target_imputed"].shift(17)
    # df["lag_18"] = df["target_imputed"].shift(18)
    # df["lag_19"] = df["target_imputed"].shift(19)
    # df["lag_20"] = df["target_imputed"].shift(20)
    # df["lag_21"] = df["target_imputed"].shift(21)
    # df["lag_22"] = df["target_imputed"].shift(22)
    # df["lag_23"] = df["target_imputed"].shift(23)
    df["lag_24"] = df["target_imputed"].shift(24)

    df = df.dropna()

    # Drop rows where the TARGET itself was imputed - only train/
    # evaluate on genuine readings.
    df = df[~df["target_was_imputed"]]

    X = df.drop(columns=[
        target_col, "target_raw", "target_imputed", "target_was_imputed",
        "measure_type", "source_file"
    ])
    y = df["target_raw"]

    return df, X, y

def evaluate_model(df, model_name, model, X, y):
    # Define split dates (adjust as needed)
    train_end = "2025-10-01"        # train up to 30 Sep 2025
    cal_end   = "2025-12-01"        # calibration: Oct & Nov 2025
    # evaluation: Dec 2025 & Jan 2026
    
    # Split indices
    train_idx = df.index < train_end
    # # cal_idx   = (df.index >= train_end) & (df.index < cal_end)
    test_idx  = df.index >= train_end
    
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    # X_cal,   y_cal   = X.loc[cal_idx],   y.loc[cal_idx]
    X_test,  y_test  = X.iloc[test_idx],  y.iloc[test_idx]
    
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows")
    results = {}
    start = time.time()
    model = model
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    end = time.time()
    elapsed = end - start

    rmse = root_mean_squared_error(y_test.values, y_pred)
    print("RMSE:", rmse)
    r2 = r2_score(y_test, y_pred)
    print("r2:", r2)
    print(f"Time taken: {elapsed:.3f} seconds")


    
    # Create a plot to compare the forecast with the actual test data
    plt.figure(figsize=(24,6))
    plt.plot(df.index[train_idx], y_train.values, label="Training Data")
    plt.plot(df.index[test_idx], y_test.values, label="Actual Data", color="orange")
    plt.plot(df.index[test_idx], y_pred, label="Forecasted Data", color="green")
    plt.title(f"{model_name} Model Evaluation")
    plt.xlabel("Date")
    plt.ylabel("$PM_{10}$ ($\mu g/m^3$)")
    plt.legend()
    plt.show()

    plt.figure(figsize=(24,6))
    plt.plot(df.index[test_idx], abs(y_test.values - y_pred), label="Absolute residuals", linestyle="dashed", color="gray")
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    plt.axhline(y=mean_absolute_error(y_test.values, y_pred), label="MAE", color='green', linestyle='--', alpha=0.5)
    rolling_mean = pd.Series(abs(y_test.values - y_pred)).rolling(window=24).mean()
    plt.plot(df.index[test_idx], rolling_mean, color='blue', label='24‑hour rolling mean')
    plt.title("Linear Regression Model Evaluation")
    plt.xlabel("Date")
    plt.ylabel("$PM_{10} (\mu g/m^3)$")
    plt.legend()
    plt.show()
    
    

    start = time.time()
    cv = TimeSeriesSplit(n_splits=5)
    cv_scores = cross_val_score(model, X, y, cv=cv, scoring="neg_root_mean_squared_error")
    mean_rmse = - cv_scores.mean()
    sd_rmse = cv_scores.std()
    end = time.time()
    elapsed = end - start
    print(f"Time taken: {elapsed:.3f} seconds")
    results = {
        "model": model_name,
        "RMSE": rmse,
        "r2": r2,
        "time taken": f"{elapsed:.3f}",
        "mean RMSE": mean_rmse,
        "standard deviation RMSE": sd_rmse
    }
    return results

    