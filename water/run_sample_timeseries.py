
import os
import sys
import math
import json
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.ensemble import RandomForestRegressor

# ---------- Metrics ----------
def nse(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    denom = np.sum((y_true - np.mean(y_true))**2)
    if denom == 0:
        return np.nan
    return 1 - np.sum((y_true - y_pred)**2) / denom

def kge(y_true, y_pred):
    y_true = np.asarray(y_true); y_pred = np.asarray(y_pred)
    if np.std(y_true)==0 or np.std(y_pred)==0 or np.mean(y_true)==0:
        return np.nan
    r = np.corrcoef(y_true, y_pred)[0,1]
    beta = np.mean(y_pred) / np.mean(y_true)
    gamma = np.std(y_pred) / np.std(y_true)
    return 1 - np.sqrt((r-1)**2 + (beta-1)**2 + (gamma-1)**2)

# ---------- Feature Engineering ----------
def build_features(df):
    # Basic features
    feats = ["강수량(mm)", "기온(°C)", "습도(%)", "현지기압(hPa)", "풍속(m/s)", "지면온도(°C)"]
    for c in feats:
        if c not in df.columns:
            raise ValueError(f"Missing column: {c}")
    out = df[feats].copy()

    # Lags for rainfall and temperature to capture delayed response
    for lag in [1, 3, 6]:
        out[f"rain_lag{lag}"] = df["강수량(mm)"].shift(lag)
        out[f"temp_lag{lag}"] = df["기온(°C)"].shift(lag)

    # Rolling sums/means (window in hours)
    for w in [6, 12, 24]:
        out[f"rain_rollsum_{w}h"] = df["강수량(mm)"].rolling(w, min_periods=1).sum()
        out[f"temp_rollmean_{w}h"] = df["기온(°C)"].rolling(w, min_periods=1).mean()

    # Fill small gaps
    out = out.interpolate(limit_direction="both")
    return out

# ---------- Train/Test split by time ----------
def time_split(df, frac=0.7):
    n = len(df)
    split = int(n*frac)
    return df.iloc[:split].copy(), df.iloc[split:].copy()

# ---------- Main pipeline per station ----------
def run_station(df_all, station_id, outdir):
    d = df_all[df_all["code_new"]==station_id].sort_values("ymd").reset_index(drop=True)
    if len(d) < 20:
        return {"station": int(station_id), "message": "too short", "n": len(d)}

    # target
    target = "elev"
    # build features
    X = build_features(d)
    y = d[target].interpolate(limit_direction="both")

    # align & drop NA from lags
    data = pd.concat([X, y], axis=1).dropna()
    X, y = data.iloc[:,:-1], data.iloc[:,-1]

    # scale based on train only
    tr, te = time_split(data, frac=0.7)
    sx = MinMaxScaler(); sy = MinMaxScaler()
    Xtr = sx.fit_transform(tr.iloc[:,:-1])
    ytr = sy.fit_transform(tr[[target]]).ravel()
    Xte = sx.transform(te.iloc[:,:-1])
    yte = sy.transform(te[[target]]).ravel()

    # If sequence long enough, try simple LSTM; otherwise RandomForest
    use_lstm = len(tr) >= 500  # heuristic
    y_pred_inv = None

    if use_lstm:
        try:
            import tensorflow as tf
            from tensorflow.keras.models import Sequential
            from tensorflow.keras.layers import LSTM, Dense, Dropout
            from tensorflow.keras.callbacks import EarlyStopping

            # reshape to (n, lookback, d) with sliding window
            def make_supervised(arrX, arry, lookback=72, horizon=1):
                Xs, ys = [], []
                for i in range(lookback, len(arrX)-horizon+1):
                    Xs.append(arrX[i-lookback:i, :])
                    ys.append(arry[i+horizon-1])
                return np.array(Xs), np.array(ys)

            lookback = 72  # 3 days
            Xtr_seq, ytr_seq = make_supervised(Xtr, ytr, lookback, 1)
            Xte_seq, yte_seq = make_supervised(Xte, yte, lookback, 1)

            model = Sequential([
                LSTM(64, input_shape=(Xtr_seq.shape[1], Xtr_seq.shape[2])),
                Dropout(0.2),
                Dense(1)
            ])
            model.compile(optimizer="adam", loss="mse")
            es = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
            model.fit(Xtr_seq, ytr_seq, epochs=30, batch_size=128, validation_split=0.1, callbacks=[es], verbose=0)

            y_pred = model.predict(Xte_seq, verbose=0).ravel()
            y_true = sy.inverse_transform(yte_seq.reshape(-1,1)).ravel()
            y_pred_inv = sy.inverse_transform(y_pred.reshape(-1,1)).ravel()
            # recover aligned time for test
            t_test = d["ymd"].iloc[len(tr)+lookback:len(tr)+lookback+len(y_true)]
        except Exception as e:
            use_lstm = False
            err = str(e)

    if not use_lstm:
        # RandomForest baseline with tabular lag features
        rf = RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1)
        rf.fit(Xtr, ytr)
        y_pred = rf.predict(Xte)
        y_true = sy.inverse_transform(yte.reshape(-1,1)).ravel()
        y_pred_inv = sy.inverse_transform(y_pred.reshape(-1,1)).ravel()
        t_test = d["ymd"].iloc[len(tr):len(tr)+len(y_true)]

    # metrics
    nse_val = nse(y_true, y_pred_inv)
    kge_val = kge(y_true, y_pred_inv)

    # plot
    plt.figure(figsize=(11,3.8))
    plt.plot(t_test, y_true, label="Observed")
    plt.plot(t_test, y_pred_inv, label="Predicted")
    plt.title(f"Station {station_id} - {'LSTM' if use_lstm else 'RandomForest'}")
    plt.xlabel("Time"); plt.ylabel("Elev")
    plt.legend(); plt.tight_layout()
    os.makedirs(outdir, exist_ok=True)
    png_path = os.path.join(outdir, f"station_{station_id}_pred.png")
    plt.savefig(png_path, dpi=150)
    plt.close()

    return {
        "station": int(station_id),
        "model": "LSTM" if use_lstm else "RandomForest",
        "n_test": int(len(y_true)),
        "NSE": float(nse_val) if nse_val==nse_val else None,
        "KGE": float(kge_val) if kge_val==kge_val else None,
        "plot": png_path
    }

def main():
    # Paths
    ts_path = "/mnt/data/시계열_지하수_기상_sample.csv"
    enc = "cp949"
    try:
        df = pd.read_csv(ts_path, encoding=enc)
    except Exception:
        df = pd.read_csv(ts_path)

    df["ymd"] = pd.to_datetime(df["ymd"])
    results = []
    outdir = "/mnt/data/sample_run_outputs"

    for sid in sorted(df["code_new"].unique().tolist()):
        res = run_station(df, sid, outdir)
        results.append(res)

    # Save summary
    summ = pd.DataFrame(results)
    summ_path = os.path.join(outdir, "summary_metrics.csv")
    os.makedirs(outdir, exist_ok=True)
    summ.to_csv(summ_path, index=False, encoding="utf-8-sig")

    # Print quick mean metrics over stations with values
    val = summ.dropna(subset=["NSE","KGE"])
    mean_nse = float(val["NSE"].mean()) if not val.empty else None
    mean_kge = float(val["KGE"].mean()) if not val.empty else None
    out = {
        "summary_csv": summ_path,
        "mean_NSE": mean_nse,
        "mean_KGE": mean_kge,
        "details": results
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
