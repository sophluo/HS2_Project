import pandas as pd
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import time
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor


lag_sets = {
    "baseline": [1, 2, 3, 24],
    "short_lags": [1, 2, 3, 4, 5, 6],
    "all_lags": list(range(1, 25)),
    "selected_lags": [1, 2, 3, 6, 12, 18, 24]
}

unit_map = {
    "air_quality": {
        "label": r"$PM_{10}$ ($\mu g/m^3$)",
        "unit":  r"$\mu g/m^3$",
    },
    "noise": {
        "label": "Sound level (dB(A))",
        "unit":  "dB(A)",
    },
    "vibration": {
        "label": "PPV (mm/s)",
        "unit":  "mm/s",
    }
}


   

def prepare_data(df, target_col=None, train_end="2025-12-01", lag_config="baseline"):
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime")
    if target_col == None:
        if df["measure_type"].mode().iloc[0] == "air_quality":
            target_col = "pm10_ug_m3"
        elif df["measure_type"].mode().iloc[0] == "noise":
            target_col = "noise_leq"
            df = df.drop(columns=["noise_lmax", "noise_l90"])
        elif df["measure_type"].mode().iloc[0] == "vibration": 
            target_col = "ppv_resultant"

    # Keep the raw target untouched
    df["target_raw"] = df[target_col]

    # Track which rows were imputed before filling anything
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
    for lag in lag_sets[lag_config]:
        df[f"lag_{lag}"] = df["target_imputed"].shift(lag)

    df = df.dropna()

    # Drop rows where the TARGET itself was imputed - only train/evaluate on genuine readings.
    df = df[~df["target_was_imputed"]]

    X = df.drop(columns=[
        target_col, "target_raw", "target_imputed", "target_was_imputed",
        "measure_type", "source_file"
    ])
    y = df["target_raw"]

    # Split indices
    train_idx = df.index < train_end
    test_idx  = df.index >= train_end
    
    X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
    X_test,  y_test  = X.iloc[test_idx],  y.iloc[test_idx]

    return df, X_train, X_test, y_train, y_test, train_idx, test_idx



def get_top_features(X_train, y_train, top_k):
    """
    Fit a quick RandomForest on the training data only 
    and return the names of the top_k most important features by
    feature_importances_, ranked descending.
    """
    ranker = RandomForestRegressor(random_state=42, n_estimators=100)
    ranker.fit(X_train, y_train)
    importances = pd.Series(ranker.feature_importances_, index=X_train.columns)
    top_features = importances.sort_values(ascending=False).head(top_k).index.tolist()
    return top_features



def evaluate_model(model, X_train, X_test, y_train, y_test):
    print(f"Train: {len(X_train)} rows, Test: {len(X_test)} rows")
    results = {}
    start = time.time()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    end = time.time()
    elapsed = end - start

    rmse = root_mean_squared_error(y_test.values, y_pred)
    # print("RMSE:", rmse)
    mae = mean_absolute_error(y_test.values, y_pred)
    # print("MAE:", mae)
    r2 = r2_score(y_test, y_pred)
    # print("r2:", r2)
    # print(f"Time taken: {elapsed:.3f} seconds")

    results = {
        "model": model,
        "RMSE": f"{rmse:.3f}",
        "MAE": f"{mae:.3f}",
        "r2": f"{r2:.3f}",
        "time taken": f"{elapsed:.3f}",
        "y_pred": y_pred,
        "y_test": y_test
    }
    return results

    
def rolling_window(df, model, X_train, y_train, X_test, y_test, window, horizon):
    # Stitch train + test back into one continuous series so i indexes into something the right length.
    X_full = pd.concat([X_train, X_test])
    y_full = pd.concat([y_train, y_test])
 
    train_size = len(X_train)
    start = time.time()
    results = {}
 
    predictions = []
 
    for i in range(train_size, len(X_full), horizon):
 
        X_window = X_full.iloc[i-window:i]
        y_window = y_full.iloc[i-window:i]
 
        X_test_window = X_full.iloc[i:i+horizon]
 
        model.fit(X_window, y_window)
        pred = model.predict(X_test_window)
        upper = y_window.max() * 1.5   # or some rule
        pred = np.clip(pred, 0, upper)
        predictions.extend(pred)

    end = time.time()
    elapsed = end - start
    rmse = root_mean_squared_error(y_test.values, predictions)
    # print(f"RMSE: {rmse:.2f}")
    mae = mean_absolute_error(y_test.values, predictions)
    # print(f"MAE: {mae:.2f}")
    r2 = r2_score(y_test, predictions)
    # print(f"r2: {r2:.3f}")
    results = {
        "model": model,
        "RMSE": f"{rmse:.3f}",
        "MAE": f"{mae:.3f}",
        "r2": f"{r2:.3f}",
        "time taken": f"{elapsed:.3f}",
        "y_pred": predictions,
        "y_test": y_test
    }
    return results


def plot_forecast(result):
    y_test = result["y_test"]
    y_pred = result["y_pred"]

    model = result["Model"]
    rolling = result["Rolling"]
    window = result["Window"]
    unit = result["Unit"]
    label = result["Unit label"]

    if rolling:
        title = f"{model} - rolling window ({window})"
    else:
        title = f"{model} - standard"

    plt.figure(figsize=(24, 6))
    plt.plot(y_test.index, y_test.values, label="Actual", color="orange")
    plt.plot(y_test.index, y_pred, label="Forecast", color="green")
    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel(label)
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(24,6))
    plt.plot(y_test.index, y_test.values - y_pred, label="Residuals", linestyle="dashed", color="gray")
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    rolling_mean = pd.Series(y_test.values - y_pred).rolling(window=24).mean()
    plt.plot(y_test.index, rolling_mean, color='blue', label='24‑hour rolling mean')
    plt.title(f"{model} Model Evaluation")
    plt.xlabel("Date")
    plt.ylabel(f"Residuals ({unit})")
    min_lim = min(10, (y_test.values - y_pred).min() * 1.1)
    max_lim = max(10, (y_test.values - y_pred).max() * 1.1)
    plt.ylim(min_lim, max_lim)
    plt.legend()
    plt.show()
    
    plt.figure(figsize=(24,6))
    plt.plot(y_test.index, abs(y_test.values - y_pred), label="Absolute residuals", linestyle="dashed", color="gray")
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    plt.axhline(y=mean_absolute_error(y_test.values, y_pred), label="MAE", color='green', linestyle='--', alpha=0.5)
    rolling_mean = pd.Series(abs(y_test.values - y_pred)).rolling(window=24).mean()
    plt.plot(y_test.index, rolling_mean, color='blue', label='24‑hour rolling mean')
    plt.title(f"{model} Model Evaluation")
    plt.xlabel("Date")
    plt.ylabel(f"Absolute residuals ({unit})")
    m = max(10, abs(y_test.values - y_pred).max() * 1.1)
    plt.ylim(-m, m)
    plt.legend()
    plt.show()

# def plot_forecast(y_test, y_pred, title):
    # Create a plot to compare the forecast with the actual test data
    # plt.figure(figsize=(24,6))
    # plt.plot(df.index[train_idx], y_train.values, label="Training Data")
    # plt.plot(df.index[test_idx], y_test.values, label="Actual Data", color="orange")
    # plt.plot(df.index[test_idx], predictions, label="Forecasted Data", color="green")
    # plt.title(f"{model_name} Model Evaluation")
    # plt.xlabel("Date")
    # plt.ylabel(r"$PM_{10}$ ($\mu g/m^3$)")
    # plt.ylim(-20, 320)
    # plt.legend()
    # plt.show()
    
    # plt.figure(figsize=(24,6))
    # plt.plot(df.index[test_idx], abs(y_test.values - predictions), label="Absolute residuals", linestyle="dashed", color="gray")
    # plt.axhline(y=0, color='red', linestyle='--', alpha=0.5)
    # plt.axhline(y=mean_absolute_error(y_test.values, predictions), label="MAE", color='green', linestyle='--', alpha=0.5)
    # rolling_mean = pd.Series(abs(y_test.values - predictions)).rolling(window=24).mean()
    # plt.plot(df.index[test_idx], rolling_mean, color='blue', label='24‑hour rolling mean')
    # plt.title(f"{model_name} Model Evaluation")
    # plt.xlabel("Date")
    # plt.ylabel(r"Absolute residuals ($\mu g/m^3$)")
    # plt.ylim(-20, 50)
    # plt.legend()
    # plt.show()
    



def run_experiment(df, model, train_end="2025-12-01", lag_config="baseline", rolling=False, window=720, horizon=24, plot=False, top_k_features=None, features=None):
    experiments = []
    info = unit_map.get(df["measure_type"].mode().iloc[0], {"label": "value", "unit": ""})
    
    df, X_train, X_test, y_train, y_test, train_idx, test_idx = prepare_data(df, train_end=train_end, lag_config=lag_config)
    
    selected_features = list(X_train.columns)
    if features is not None:
        selected_features = features
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]
    if top_k_features is not None:
        selected_features = get_top_features(X_train, y_train, top_k_features)
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]
        
    if rolling == True:
        result = rolling_window(df, model, X_train, y_train, X_test, y_test, window=window, horizon=horizon)
    else:
        result = evaluate_model(model, X_train, X_test, y_train, y_test)


    experiment = {
        "Experiment": len(experiments) + 1,
        "Model": f"{model.__class__.__name__}",
        "Train end": train_end,
        "Lag config": lag_config,
        "Rolling": rolling,
        "Window": window if rolling else None,
        "Horizon": horizon if rolling else None,
        "Number of features": len(selected_features), 
        "Unit": info["unit"],
        "Unit label": info["label"],
        "RMSE": result["RMSE"],
        "MAE": result["MAE"],
        "r2": result["r2"],
        "time": result["time taken"],
        "y_pred": result["y_pred"],
        "y_test": result["y_test"]
    }
    
    if plot == True:
        plot_forecast(experiment)
    return experiment

def experiments_to_df(experiment):
    results_df = pd.DataFrame(experiment)
    results_df["RMSE"] = results_df["RMSE"].astype(float)
    results_df["MAE"]  = results_df["MAE"].astype(float)
    results_df["r2"]   = results_df["r2"].astype(float)
    results_df["time"] = results_df["time"].astype(float)
    results_df = results_df.sort_values("RMSE")
    return results_df