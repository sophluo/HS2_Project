import pandas as pd
from scipy.signal import find_peaks
from scipy.stats import linregress
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score
import time
from sklearn.model_selection import TimeSeriesSplit
from sklearn.model_selection import cross_val_score
from sklearn.metrics import mean_absolute_error
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.base import clone
from mapie.regression import SplitConformalRegressor

lag_sets = {
    "original_lags": [1, 2, 3, 24],
    "minimal_lags": [24, 48, 168, 336],
    "all_lags_48h":  list(range(24, 49)) + [168, 336],
    "lag_168h": [168, 336]
    
}

unit_map = {
    "air_quality": {
        "target_col": "pm10_ug_m3",
        "label": r"$PM_{10}$ ($\mu g/m^3$)",
        "unit":  r"$\mu g/m^3$",
    },
    "noise": {
        "target_col": "noise_leq",
        "label": "Sound level (dB(A))",
        "unit":  "dB(A)",
    },
    "vibration": {
        "target_col": "ppv_resultant",
        "label": "PPV (mm/s)",
        "unit":  "mm/s",
    }
}  

noise_cols = ["noise_leq", "noise_lmax", "noise_l90"]

def prepare_data(df, target_col=None, train_end="2025-12-01", lag_config="minimal_lags", cp=False, cal_end="2025-12-01", work_hours_only=False, train_work_hours=False, use_change_point=False):
    if cp == True:
        train_end = "2025-11-01"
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

    if df["measure_type"].mode().iloc[0] == "noise":
        cols_to_drop = [c for c in noise_cols if c != target_col and c in df.columns]
        df = df.drop(columns=cols_to_drop)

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

    # Lags built from the IMPUTED series (continuous)
    # Rolling means and lags built from the IMPUTED series (continuous)
    if lag_config=="original_lags":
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

    if cp == True:
        # Split indices
        train_idx = df.index < train_end
        cal_idx = (df.index >= train_end) & (df.index < cal_end)
        test_idx = df.index >= cal_end

        wh = df["during_work_hours"].astype(bool).values
        if use_change_point == True:
            df["detected_work"] = 0
            df["gradient_6h"] = (
                df["noise_leq"]
                .rolling("6h")
                .apply(rolling_gradient, raw=False)
            )
            # fig, ax = plt.subplots(figsize=(24, 6))
            for date, group in df.groupby(df.index.date):
                X_temp = group.index
                y_temp = group["gradient_6h"]
                y_smooth = y_temp.rolling(window=3, center=True).mean().fillna(y_temp)
                
                max_idx = y_smooth.idxmax()
                max_value = y_smooth.max()
                max_pos = y_smooth.index.get_loc(max_idx) 
            
                max_time = group["gradient_6h"].idxmax()
                min_time = group["gradient_6h"].idxmin()
                minima_indices, _ = find_peaks(-y_smooth, prominence=0.1)
                valid_minima_positions = [pos for pos in minima_indices if pos > max_pos]
                if valid_minima_positions:
                    end_work_pos = valid_minima_positions[0]
                    end_work_idx = y_temp.index[end_work_pos]
                    end_work_val = y_temp.iloc[end_work_pos]
                else:
                    # Fallback: If no local min is found after max, take the absolute min
                    # in the remainder of the day.
                    end_work_idx = y_temp.iloc[max_pos:].idxmin()
                    end_work_val = y_temp.iloc[max_pos:].min()
                
                df.loc[max_idx:end_work_idx, "detected_work"] = True
                
            detected_work = df["detected_work"].astype(bool).values
            working_day = (df["day_of_week"] != 6).astype(bool).values
            train_idx = train_idx & detected_work & working_day
            cal_idx  = cal_idx & detected_work & working_day
            test_idx = test_idx & detected_work & working_day
                
        if work_hours_only:          # calibrate + evaluate on work hours only
            cal_idx  = cal_idx & wh
            test_idx = test_idx & wh
        if train_work_hours:         # optional: also train only on work hours
            train_idx = train_idx & wh
        
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_cal, y_cal = X.iloc[cal_idx], y.iloc[cal_idx]
        X_test,  y_test  = X.iloc[test_idx],  y.iloc[test_idx]
        # display(X_test.index)
    
        return df, X_train, X_cal, X_test, y_train, y_cal, y_test, train_idx, cal_idx, test_idx

    elif cp == False:
        # Split indices
        train_idx = df.index < train_end
        test_idx  = df.index >= train_end
        
        X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
        X_test,  y_test  = X.iloc[test_idx],  y.iloc[test_idx]
    
        return df, X_train, X_test, y_train, y_test, train_idx, test_idx
    
def rolling_gradient(x):
    """
    Calculate linear regression gradient over the
    observations contained in the current rolling window.
    """
    if len(x) < 2:
        return np.nan

    # Time in hours relative to the first observation
    t = (x.index - x.index[0]).total_seconds() / 3600

    slope, intercept, r, p, stderr = linregress(t, x.values)

    return slope


def get_feature_importances(X_train, y_train, monitor=None):
    """
    Fit a quick RandomForest on the training data only 
    and return the names of the top_k most important features by
    feature_importances_, ranked descending.
    """
    ranker = RandomForestRegressor(random_state=42, n_estimators=100)
    ranker.fit(X_train, y_train)

    # Get feature importances
    importances = ranker.feature_importances_
    
    indices = np.argsort(importances)

    fig, ax = plt.subplots()
    ax.barh(range(len(importances)), importances[indices])
    ax.set_yticks(range(len(importances)))
    _ = ax.set_yticklabels(np.array(X_train.columns)[indices])
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.title(f"Random forest regression model - feature importance for {monitor}")
    
    
    importances = pd.Series(ranker.feature_importances_, index=X_train.columns)
    return pd.Series(importances, index=X_train.columns).sort_values(ascending=False)


def run_baseline(df, target_col=None, train_end="2025-12-01"):
    info = unit_map.get(df["measure_type"].mode().iloc[0], {"label": "value", "unit": ""})
    target_col = target_col or info.get("target_col")
    df_prep, X_train, X_test, y_train, y_test, train_idx, test_idx = prepare_data(df, train_end=train_end, target_col=target_col)
    
    # Prepare a prediction DataFrame aligned with test index
    test_pred = y_test.copy()  # keep the true values for reference
    
    # Full series for shifting (must have the same index as df_air_quality)
    
    full_series = df_prep[target_col]
    
    # Persistence baselines
    test_pred["pred_persist_1h"]   = full_series.shift(1).loc[X_test.index]
    test_pred["pred_persist_24h"]  = full_series.shift(24).loc[X_test.index]
    test_pred["pred_persist_168h"] = full_series.shift(168).loc[X_test.index]
    
    # Seasonal daily baseline: average by hour from training data
    test_pred["seasonal_daily"] = X_test.index.hour.map(y_train.groupby(X_train.index.hour).mean())
    
    # Weekly Seasonal Baseline (much better for weekdays vs weekends)
    # Basically calculates the average target value during training for this same day of the week and same hour
    test_pred["seasonal_weekly"] = X_test.apply(lambda row: y_train[(X_train.index.dayofweek == row.name.dayofweek) & (X_train.index.hour == row.name.hour)].mean(), axis=1)
    
    # Evaluate each baseline
    baseline_results = []
    for col in ["pred_persist_1h", "pred_persist_24h", "pred_persist_168h", "seasonal_daily", "seasonal_weekly"]:
        rmse = root_mean_squared_error(y_test, test_pred[col])
        nrmse = rmse / np.std(y_test)
        mae = mean_absolute_error(y_test, test_pred[col])
        nmae = mae / np.std(y_test)
        r2 = r2_score(y_test, test_pred[col])
        smape = np.mean(2 * np.abs(test_pred[col] - y_test.values) / (np.abs(y_test.values) + np.abs(test_pred[col]))) * 100
            
        baseline_results.append({
            "model": col,
            "train_end": train_end,
            "lag_config": None,
            "rolling": None,
            "window": None,
            "horizon": None,
            "num_features": None, 
            "unit": info["unit"],
            "unit_label": info["label"],
            "RMSE": rmse,
            "NRMSE": nrmse,
            "MAE": mae,
            "NMAE": nmae,
            "SMAPE": smape,
            "r2": r2,
            "time": 0.000,
            "y_pred": test_pred[col].values,
            "y_test": y_test
        })
        
    return baseline_results

def evaluate_model(model, X_train, X_test, y_train, y_test):
    print(f"Evaluating {model} model. Train: {len(X_train)} rows, test: {len(X_test)} rows")
    results = {}
    start = time.time()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    end = time.time()
    elapsed = end - start

    rmse = root_mean_squared_error(y_test.values, y_pred)
    nrmse = rmse / np.std(y_test.values)
    mae = mean_absolute_error(y_test.values, y_pred)
    nmae = mae / np.std(y_test.values)
    r2 = r2_score(y_test, y_pred)
    smape = np.mean(2 * np.abs(y_pred - y_test.values) / (np.abs(y_test.values) + np.abs(y_pred))) * 100

    results = {
        "model": model,
        "RMSE": rmse,
        "NRMSE": nrmse,
        "MAE": mae,
        "NMAE": nmae,
        "SMAPE": smape,
        "r2": r2,
        "time": elapsed,
        "y_pred": y_pred,
        "y_test": y_test
    }
    return results
    
def rolling_window(df, model, X_train, y_train, X_test, y_test, window, horizon):
    print(f"Evaluating {model} model. Train: {len(X_train)} rows, test: {len(X_test)} rows")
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
    nrmse = rmse / np.std(y_test.values)
    mae = mean_absolute_error(y_test.values, predictions)
    nmae = mae / np.std(y_test.values)
    r2 = r2_score(y_test, predictions)
    smape = np.mean(2 * np.abs(predictions - y_test.values) / (np.abs(y_test.values) + np.abs(predictions))) * 100
    # print(f"r2: {r2:.3f}")
    results = {
        "model": f"{model.__class__.__name__}",
        "RMSE": rmse,
        "NRMSE": nrmse,
        "MAE": mae,
        "NMAE": nmae,
        "SMAPE": smape,
        "r2": r2,
        "time": elapsed,
        "y_pred": predictions,
        "y_test": y_test
    }
    return results


def plot_forecast(result, experiment):
    y_test = result["y_test"]
    y_pred = result["y_pred"]
    mae = result["MAE"]

    model = result["model"]
    rolling = result["rolling"]
    window = result["window"]
    unit = result["unit"]
    label = result["unit_label"]

    title = f"Timeseries plot of top performing model ({model}), experiment: {experiment}"
    fig, (ax1, ax2, ax3) = plt.subplots(
    3, 1,
    sharex=False,
    figsize=(24, 18),
    constrained_layout=True
    )
    
    ax1.plot(y_test.index, y_test.values, label=f"Measured values", color="orange")
    ax1.plot(y_test.index, y_pred, label=f"Forecasted values", color="green")
    ax1.set_title(title)
    ax1.set_xlabel("Date")
    ax1.set_ylabel(label)
    ax1.set_ylim(min(y_test.values.min() / 1.1, min(y_pred) / 1.1), max(y_test.values.max() * 1.1, max(y_pred) * 1.1))
    ax1.grid(alpha=0.3)
    ax1.legend()
    
    
    residuals = y_test.values - y_pred
    ax2.plot(y_test.index, residuals, label="Residuals", linestyle="dashed", color="gray")
    ax2.axhline(y=0, label=f"y = 0 {unit}", color="red", linestyle="--", alpha=0.5)
    rolling_mean = pd.Series(residuals, index=y_test.index).rolling(window=24).mean()
    ax2.plot(y_test.index, rolling_mean, color="blue", label="24-hour rolling mean")
    ax2.set_title(f"{model} model evaluation, residuals")
    ax2.set_xlabel("Date")
    ax2.set_ylabel(f"Residuals ({unit})")
    min_lim = min(10, residuals.min() * 1.1)
    max_lim = max(10, residuals.max() * 1.1)
    ax2.set_ylim(min_lim, max_lim)
    ax2.grid(alpha=0.3)
    ax2.legend()

    ax3.plot(y_test.index, abs(y_test.values - y_pred), label="Absolute residuals", linestyle="dashed", color="gray")
    ax3.axhline(y=mean_absolute_error(y_test.values, y_pred), label=f"MAE = {mae:.3f} {unit}", color='green', linestyle='--', alpha=0.5)
    rolling_mean = pd.Series(abs(y_test.values - y_pred)).rolling(window=24).mean()
    ax3.plot(y_test.index, rolling_mean, color='blue', label='24‑hour rolling mean')
    ax3.set_title(f"{model} model evaluation, absolute residuals")
    ax3.set_xlabel("Date")
    ax3.set_ylabel(f"Absolute residuals ({unit})")
    m = max(10, abs(y_test.values - y_pred).max() * 1.1)
    ax3.set_ylim(0, m)
    ax3.grid(alpha=0.6)
    ax3.legend()
    
    
def rolling_conformal(df, model, X_train, y_train, X_cal, y_cal, X_test, y_test, confidence_levels, window=720, cal_size=168, horizon=24):
    # print(f"Evaluating {model} model. Train: {len(X_train)} rows, test: {len(X_test)} rows")
    # Stitch train + test back into one continuous series so i indexes into something the right length.
    X_full = pd.concat([X_train, X_cal, X_test])
    y_full = pd.concat([y_train, y_cal, y_test])
 
    train_size = len(X_train) + len(X_cal)

    predictions, intervals = [], []
    for i in range(train_size, len(X_full), horizon):
        X_window = X_full.iloc[i-window:i]
        y_window = y_full.iloc[i-window:i]
        
        # Oldest part of the window trains, newest part calibrates
        X_fit, y_fit = X_window.iloc[:-cal_size], y_window.iloc[:-cal_size]
        X_cal, y_cal = X_window.iloc[-cal_size:], y_window.iloc[-cal_size:]
        X_next = X_full.iloc[i:i+horizon]

        scr = SplitConformalRegressor(
            estimator=clone(model),
            confidence_level=confidence_levels,
            prefit=False,
        )
        scr.fit(X_fit.values, y_fit.values)
        scr.conformalize(X_cal.values, y_cal.values)
        pred, interval = scr.predict_interval(X_next.values)   # interval: (n, 2, n_levels)

        upper = y_window.max() * 1.5                       # same clipping as rolling_window
        predictions.append(np.clip(pred, 0, upper))
        intervals.append(np.clip(interval, 0, upper))

    return np.concatenate(predictions), np.concatenate(intervals, axis=0)



def run_experiment(df, model, train_end="2025-12-01", lag_config="minimal_lags", rolling=True, window=720, horizon=24, plot=False, top_k_features=None, features=None, target_col=None):
    info = unit_map.get(df["measure_type"].mode().iloc[0], {"label": "value", "unit": ""})
    
    df, X_train, X_test, y_train, y_test, train_idx, test_idx = prepare_data(df, train_end=train_end, lag_config=lag_config, target_col=target_col)
    
    selected_features = list(X_train.columns)
    if features is not None:
        selected_features = features
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]
    if top_k_features is not None:
        selected_features = get_top_features(X_train, y_train, top_k_features)
        X_train = X_train[selected_features]
        X_test = X_test[selected_features]

    print(f"Columns for features: {X_train.columns.tolist()}")
        
    if rolling == True:
        result = rolling_window(df, model, X_train, y_train, X_test, y_test, window=window, horizon=horizon)
    else:
        result = evaluate_model(model, X_train, X_test, y_train, y_test)


    experiment = {
        "model": f"{model.__class__.__name__}",
        "train_end": train_end,
        "lag_config": lag_config,
        "rolling": rolling,
        "window": window if rolling else None,
        "horizon": horizon if rolling else None,
        "num_features": len(selected_features), 
        "unit": info["unit"],
        "unit_label": info["label"],
        "RMSE": result["RMSE"],
        "NRMSE": result["NRMSE"],
        "MAE": result["MAE"],
        "NMAE": result["NMAE"],
        "SMAPE": result["SMAPE"],
        "r2": result["r2"],
        "time": result["time"],
        "y_pred": result["y_pred"],
        "y_test": result["y_test"]
    }
    return experiment





def experiment_to_df(experiment):
    results_df = pd.DataFrame(experiment)
    numeric_cols = ["RMSE", "NRMSE", "MAE", "NMAE", "r2", "SMAPE", "time"]
    for col in numeric_cols:
        results_df[col] = results_df[col].astype(float).round(3)
    results_df = results_df.sort_values("NRMSE")
    return results_df

def highlight_default_params(row):
    is_default = row["is_default"] == True
    color = "background-color: #D9F2D9" if is_default else ""
    return [color] * len(row)