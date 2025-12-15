# train_ai_sl_tp_rrr.py
"""
Train an ML model that predicts SL and TP for XAUUSD (M15) with enforced 1:2 RRR.
- The model predicts two regression outputs: [SL_pips, TP_pips].
- During label creation we FORCE TP = 2 * SL (clamped inside MIN/MAX).
- Classification/probability head removed.
- Lot sizing is NOT learned by the network (OPTION A). A helper function is provided
  to compute lot from account risk, SL in pips and the user's per-pip value.
"""

import os
import sys
import math
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from keras import layers, models, optimizers, callbacks

# ----------------- SETTINGS (edit as needed) -----------------
CSV_PATH = "data/XAUUSD_M15.csv"
MODEL_OUT = "ML_model.h5"
SCALER_OUT = "ML_scaler.pkl"

WINDOW = 50
LOOKAHEAD = 80

# Label constraints (pips)
MIN_SL = 15.0
MAX_SL = 500.0
MIN_TP = 30.0
MAX_TP = 1500.0

# training params
BATCH = 256
EPOCHS = 60
LR = 1e-3
TEST_SIZE = 0.15
VAL_SIZE = 0.1
SEED = 42

# ----------------- helpers -----------------
def pips_from_price_diff(point, diff):
    if point is None or point == 0:
        return 0.0
    return diff / point

def safe_series_stat(s, func, default=0.0):
    try:
        if s is None or len(s) == 0:
            return default
        val = func()
        if pd.isna(val):
            return default
        return val
    except Exception:
        return default

def build_features_for_inference(df_window, window=WINDOW):
    if df_window is None or len(df_window) < window:
        return None

    w = df_window.copy().reset_index(drop=True)
    w = w.replace([np.inf, -np.inf], np.nan).fillna(method="ffill").fillna(method="bfill").fillna(0.0)

    try:
        atr10 = ((w['high'] - w['low']).rolling(10).mean()).iloc[-1]
        atr20 = ((w['high'] - w['low']).rolling(20).mean()).iloc[-1]
        ema8 = w['close'].ewm(span=8, adjust=False).mean().iloc[-1]
        ema33 = w['close'].ewm(span=33, adjust=False).mean().iloc[-1]
        ema_diff = ema8 - ema33

        bb_ma20 = w['close'].rolling(20).mean().iloc[-1]
        bb_sd20 = w['close'].rolling(20).std().iloc[-1]
        bb_width = (bb_ma20 + 2 * bb_sd20) - (bb_ma20 - 2 * bb_sd20)

        vol10 = w['close'].pct_change().replace([np.inf, -np.inf], 0).fillna(0).rolling(10).std().iloc[-1]
        avg_body10 = (w['close'] - w['open']).abs().rolling(10).mean().iloc[-1]

        rets = w['close'].pct_change().replace([np.inf, -np.inf], 0).fillna(0).values
        if len(rets) < window:
            return None
    except Exception:
        return None

    fea = {
        "atr10": float(0 if pd.isna(atr10) else atr10),
        "atr20": float(0 if pd.isna(atr20) else atr20),
        "ema_diff": float(0 if pd.isna(ema_diff) else ema_diff),
        "bb_width": float(0 if pd.isna(bb_width) else bb_width),
        "vol10": float(0 if pd.isna(vol10) else vol10),
        "avg_body10": float(0 if pd.isna(avg_body10) else avg_body10)
    }

    for i in range(window):
        fea[f"r_{i}"] = float(rets[i] if i < len(rets) and not pd.isna(rets[i]) else 0.0)

    return pd.DataFrame([fea])

def label_for_sample_enforce_rrr(df, idx_entry, direction, point, lookahead=LOOKAHEAD):
    """
    Compute sl_pips and tp_pips for sample starting at idx_entry.
    ENFORCE TP = 2 * SL (1:2 RRR) before clamping.
    Returns (sl_pips, tp_pips) or None if insufficient data.
    """
    n = len(df)
    if idx_entry < 0 or idx_entry >= n:
        return None
    if idx_entry + 1 >= n:
        return None

    entry_price = float(df['close'].iat[idx_entry])
    future = df.iloc[idx_entry + 1 : idx_entry + 1 + lookahead].reset_index(drop=True)
    if future is None or len(future) == 0:
        return None

    future = future.replace([np.inf, -np.inf], np.nan).fillna(method="ffill").fillna(method="bfill").fillna(0.0)
    highest = safe_series_stat(future['high'], future['high'].max, default=entry_price)
    lowest = safe_series_stat(future['low'], future['low'].min, default=entry_price)

    if direction == "BUY":
        raw_sl = pips_from_price_diff(point, entry_price - float(lowest))
    else:  # SELL
        raw_sl = pips_from_price_diff(point, float(highest) - entry_price)

    # ensure non-negative
    raw_sl = float(raw_sl if not math.isnan(raw_sl) else MIN_SL)
    # clamp raw SL to allowed bounds
    sl_pips = float(max(MIN_SL, min(MAX_SL, raw_sl)))

    # ENFORCE 1:2 RRR
    tp_pips = float(2.0 * sl_pips)

    # clamp TP as well to allowed bounds
    tp_pips = float(max(MIN_TP, min(MAX_TP, tp_pips)))

    return sl_pips, tp_pips

# ----------------- main training function -----------------
def build_and_train(csv_path=CSV_PATH):
    if not os.path.exists(csv_path):
        print("CSV not found:", csv_path)
        return False

    df = pd.read_csv(csv_path)
    if 'time' in df.columns:
        df['time'] = pd.to_datetime(df['time'], errors='coerce')

    required_cols = ['open', 'high', 'low', 'close', 'tick_volume', 'real_volume']
    for col in required_cols:
        if col not in df.columns:
            print("Missing column in CSV:", col)
            return False

    df = df.replace([np.inf, -np.inf], np.nan).fillna(method="ffill").fillna(method="bfill").fillna(0.0)

    diffs = df['close'].diff().abs().dropna()
    if len(diffs) == 0:
        print("No close diffs to infer POINT. Exiting.")
        return False
    POINT = float(diffs.median()) if diffs.median() > 0 else float(diffs.abs().min())
    if POINT is None or POINT == 0:
        POINT = 0.01
    print("Inferred POINT:", POINT)

    X_rows = []
    y_reg = []
    n = len(df)
    print("Total rows in data:", n)

    for i in range(WINDOW, n - LOOKAHEAD - 1):
        w = df.iloc[i - WINDOW:i].copy().reset_index(drop=True)
        feat_df = build_features_for_inference(w, window=WINDOW)
        if feat_df is None:
            continue

        lab_buy = label_for_sample_enforce_rrr(df, i, "BUY", POINT, lookahead=LOOKAHEAD)
        if lab_buy is not None:
            sl_b, tp_b = lab_buy
            rrr_b = float(tp_b/sl_b) if sl_b > 0 else 2.0
            X_rows.append(feat_df)
            y_reg.append([sl_b, tp_b, rrr_b])

        lab_sell = label_for_sample_enforce_rrr(df, i, "SELL", POINT, lookahead=LOOKAHEAD)
        if lab_sell is not None:
            sl_s, tp_s = lab_sell
            rrr_s = float(tp_s / sl_s) if sl_s > 0 else 2.0
            X_rows.append(feat_df)
            y_reg.append([sl_s, tp_s, rrr_s])

    if len(X_rows) == 0:
        print("No samples collected. Exiting.")
        return False

    X_df = pd.concat(X_rows, ignore_index=True).astype(float)
    y_reg = np.array(y_reg, dtype=float)

    print("Samples collected:", len(X_df))

    # simple train/test split (no stratify for regression)
    X_train, X_test, yreg_train, yreg_test = train_test_split(
        X_df, y_reg, test_size=TEST_SIZE, random_state=SEED
    )

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    joblib.dump(scaler, SCALER_OUT)
    print("Saved scaler ->", SCALER_OUT)

    # build model: smaller dense network for regression
    in_dim = X_train_s.shape[1]
    inp = layers.Input(shape=(in_dim,))
    x = layers.Dense(256, activation='relu')(inp)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(128, activation='relu')(x)
    x = layers.BatchNormalization()(x)
    x = layers.Dense(64, activation='relu')(x)

    r = layers.Dense(64, activation='relu')(x)
    r = layers.Dense(32, activation='relu')(r)
    out_reg = layers.Dense(3, activation='linear', name='reg_out')(r)  # [SL_pips, TP_pips]

    model = models.Model(inputs=inp, outputs=out_reg)
    model.compile(
        optimizer=optimizers.Adam(learning_rate=LR),
        loss='mse'
    )
    model.summary()

    # callbacks
    cb = [
        callbacks.EarlyStopping(monitor='val_loss', patience=8, restore_best_weights=True, mode='min'),
        callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=4, mode='min')
    ]

    model.fit(
        X_train_s, yreg_train,
        validation_split=VAL_SIZE,
        epochs=EPOCHS, batch_size=BATCH,
        callbacks=cb,
        verbose=1
    )

    evals = model.evaluate(X_test_s, yreg_test, verbose=1)
    print("Eval (loss, mae):", evals)

    model.save("models/ai_sl_tp_rrr_model.keras", include_optimizer=False)
    model.save("models/ai_sl_tp_rrr_model.h5", include_optimizer=False)
    print("Saved model ->  models/ai_sl_tp_rrr_model.keras and .h5")
    return True

# ----------------- inference helpers -----------------
def predict_sl_tp_from_window(model, scaler, df_window):
    """
    Return predicted (sl_pips, tp_pips, rrr).
    """
    feat = build_features_for_inference(df_window, window=WINDOW)
    if feat is None:
        return None
    Xs = scaler.transform(feat.values.astype(float))
    pr = model.predict(Xs, verbose=0)[0]
    # model outputs: [sl, tp, rrr]
    sl_pred = float(max(MIN_SL, min(MAX_SL, pr[0])))
    tp_pred = float(max(MIN_TP, min(MAX_TP, pr[1])))
    rrr_pred = float(pr[2]) if len(pr) > 2 else float(tp_pred / sl_pred if sl_pred > 0 else 2.0)
    # optional: enforce TP = 2*SL again for safety:
    # tp_pred = float(max(MIN_TP, min(MAX_TP, 2.0 * sl_pred)))
    return sl_pred, tp_pred, rrr_pred


def compute_lot_from_risk(account_balance, risk_pct, sl_pips, pip_value_per_pip_per_lot):
    """
    Generic lot sizing helper (OPTION A): compute lot such that risk is <= risk_pct.
    - account_balance: e.g. 10000.0
    - risk_pct: e.g. 0.01 for 1%
    - sl_pips: SL in pips (predicted by model)
    - pip_value_per_pip_per_lot: monetary value of 1 pip for 1 standard lot in your instrument.
       For XAUUSD this depends on broker; you must supply correct value.
    Returns lot_size (float).
    Formula:
      risk_amount = account_balance * risk_pct
      loss_per_lot = sl_pips * pip_value_per_pip_per_lot
      lot = risk_amount / loss_per_lot
    """
    if sl_pips <= 0 or pip_value_per_pip_per_lot <= 0:
        return 0.0
    risk_amount = account_balance * risk_pct
    loss_per_lot = sl_pips * pip_value_per_pip_per_lot
    lot = risk_amount / loss_per_lot
    return float(lot)

# ----------------- entry point -----------------
def main():
    ok = build_and_train(CSV_PATH)
    if not ok:
        print("Training failed or was aborted.")
        sys.exit(1)
    print("Training finished successfully.")

if __name__ == "__main__":
    main()
