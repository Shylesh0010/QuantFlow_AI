#!/usr/bin/env python3
"""
mt5_gold_bot_ai.py
Corrected MT5 trading bot with AI SL/TP integration and fixed indicators.
Usage:
    - Place your trained Keras model file at MODEL_PATH (h5) and scaler at SCALER_PATH (joblib).
    - Run: python mt5_gold_bot_ai.py
"""

import os
import time
import json
import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import MetaTrader5 as mt5

# Optional ML libs (used only if model present)
try:
    import joblib
    import tensorflow as tf
    ML_AVAILABLE = True
except Exception:
    ML_AVAILABLE = False

# ----------------------------- #
# Configurable parameters       #
# ----------------------------- #
SYMBOL = "XAUUSD"
TIMEFRAME = mt5.TIMEFRAME_M15
CANDLE_COUNT = 500  # bars to fetch for runtime decisions (keep >= WINDOW + lookahead)
WINDOW = 50  # last N candles to feed model

# Risk / trade params
RISK_PER_TRADE = 100.0
MIN_SL_PIPS = 150.0
MAX_SL_PIPS = 500.0
MIN_TP_PIPS = 300.0
MAX_TP_PIPS = 1500.0
MIN_TP_TO_SL_RATIO = 2.0  # ensure tp >= ratio * sl

MAGIC = 7860
COMMENT = "goldbot-ai"

# ML files (set paths to your saved model + scaler)
MODEL_PATH = "models/ai_sl_tp_rrr_model.h5"        # Keras model that outputs [sl_pips, tp_pips]
SCALER_PATH = "models/sl_tp_rrr_scaler.pkl"        # joblib/scikit-learn scaler

# Operational
SLEEP_SECONDS = 30
LOG_FILE = "mt5_gold_bot.log"
MARTINGALE_LOG = "martingale_log.json"
MARTINGALE_ENABLE = True

# SuperTrend params
ATR_PERIOD = 10
ST_MULTIPLIER = 3.0

# ----------------------------- #
# Logging setup                 #
# ----------------------------- #
logger = logging.getLogger("mt5_gold_bot")
logger.setLevel(logging.DEBUG)
fmt = logging.Formatter("%(asctime)s %(levelname)s: %(message)s")
ch = logging.StreamHandler()
ch.setFormatter(fmt)
logger.addHandler(ch)
fh = logging.FileHandler(LOG_FILE)
fh.setFormatter(fmt)
logger.addHandler(fh)

# ----------------------------- #
# Martingale Manager            #
# ----------------------------- #
class MartingaleManager:
    """
    Manage martingale state and store trade results to a JSON log file.
    File stores list of records:
      { "ticket": int, "time": iso, "profit": float, "volume": float, "symbol": str }
    """
    def __init__(self, path=MARTINGALE_LOG):
        self.path = path
        self._ensure_file()

    def _ensure_file(self):
        if not os.path.exists(self.path):
            with open(self.path, "w") as f:
                json.dump([], f)

    def _load(self):
        with open(self.path, "r") as f:
            try:
                return json.load(f)
            except json.JSONDecodeError:
                return []

    def append_trade(self, record: dict):
        data = self._load()
        data.append(record)
        with open(self.path, "w") as f:
            json.dump(data, f, indent=2)

    def last_trade(self):
        data = self._load()
        if not data:
            return None
        return data[-1]

    def last_trade_was_loss(self):
        t = self.last_trade()
        if not t:
            return False
        return float(t.get("profit", 0.0)) < 0.0

    def clear(self):
        with open(self.path, "w") as f:
            json.dump([], f)

martingale = MartingaleManager()

# ----------------------------- #
# MT5 utility functions         #
# ----------------------------- #
def mt5_connect(retries=3, delay=5):
    for i in range(retries):
        if mt5.initialize():
            logger.info("MT5 Initialized!")
            return True
        logger.error("MT5 Initialization failed (attempt %d/%d): %s", i+1, retries, mt5.last_error())
        time.sleep(delay)
    raise ConnectionError("MT5 Initialization failed after retries!")

def mt5_quit():
    try:
        mt5.shutdown()
    except Exception:
        pass
    logger.info("MT5 shutdown!")

def print_account_info():
    ai = mt5.account_info()
    if ai is None:
        logger.error("Failed to get account info: %s", mt5.last_error())
        return
    d = ai._asdict() if hasattr(ai, "_asdict") else ai.asdict()
    logger.info("Account Info: LOGIN=%s, NAME=%s, BALANCE=%s, EQUITY=%s, LEVERAGE=%s",
                d.get("login"), d.get("name"), d.get("balance"), d.get("equity"), d.get("leverage"))

def get_symbol_props(symbol):
    info = mt5.symbol_info(symbol)
    if info is None:
        logger.error("Symbol %s not found", symbol)
        return None
    # make visible if not
    if not info.visible:
        try:
            ok = mt5.symbol_select(symbol, True)
            if not ok:
                logger.warning("Failed to select symbol %s", symbol)
        except Exception:
            pass
    # extract properties safely
    props = {
        "spread": getattr(info, "spread", None),
        "point": getattr(info, "point", None),
        "tick_value": getattr(info, "trade_tick_value", None),
        "contract_size": getattr(info, "trade_contract_size", None),
        "volume_min": getattr(info, "volume_min", None),
        "volume_max": getattr(info, "volume_max", None),
        "volume_step": getattr(info, "volume_step", None),
    }
    logger.info("Symbol %s properties: %s", symbol, props)
    return props

def get_data(symbol, timeframe=TIMEFRAME, bars=CANDLE_COUNT):
    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, bars)
    if rates is None:
        logger.error("Failed to get rates for %s: %s", symbol, mt5.last_error())
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    return df

# ----------------------------- #
# Indicators (SuperTrend, EMA)  #
# ----------------------------- #
def ema(series, period):
    return series.ewm(span=period, adjust=False).mean()

def compute_supertrend(df, period=ATR_PERIOD, multiplier=ST_MULTIPLIER):
    """
    Compute SuperTrend columns:
      - 'supertrend' (value)
      - 'in_uptrend' (bool)
    This implementation uses ATR and band logic.
    """
    df = df.copy()
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # True Range
    tr1 = high - low
    tr2 = (high - close.shift(1)).abs()
    tr3 = (low - close.shift(1)).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(period).mean()

    hl2 = (high + low) / 2.0
    basic_upperband = hl2 + (multiplier * atr)
    basic_lowerband = hl2 - (multiplier * atr)

    final_upperband = basic_upperband.copy()
    final_lowerband = basic_lowerband.copy()

    # compute final bands iteratively
    for i in range(period, len(df)):
        # final upper
        if (basic_upperband.iat[i] < final_upperband.iat[i - 1]) or (close.iat[i - 1] > final_upperband.iat[i - 1]):
            final_upperband.iat[i] = basic_upperband.iat[i]
        else:
            final_upperband.iat[i] = final_upperband.iat[i - 1]

        # final lower
        if (basic_lowerband.iat[i] > final_lowerband.iat[i - 1]) or (close.iat[i - 1] < final_lowerband.iat[i - 1]):
            final_lowerband.iat[i] = basic_lowerband.iat[i]
        else:
            final_lowerband.iat[i] = final_lowerband.iat[i - 1]

    supertrend = pd.Series(index=df.index, dtype=float)
    in_uptrend = pd.Series(index=df.index, dtype=bool)

    # initialize
    in_uptrend.iloc[:period] = True
    supertrend.iloc[:period] = basic_lowerband.iloc[:period]

    for i in range(period, len(df)):
        if close.iat[i] > final_upperband.iat[i - 1]:
            in_uptrend.iat[i] = True
        elif close.iat[i] < final_lowerband.iat[i - 1]:
            in_uptrend.iat[i] = False
        else:
            in_uptrend.iat[i] = in_uptrend.iat[i - 1]

        if in_uptrend.iat[i]:
            supertrend.iat[i] = final_lowerband.iat[i]
        else:
            supertrend.iat[i] = final_upperband.iat[i]

    df["supertrend"] = supertrend
    df["in_uptrend"] = in_uptrend.fillna(method="ffill").fillna(True)
    return df

# ----------------------------- #
# Feature builder for ML model  #
# ----------------------------- #
def build_features_for_inference(df_window):
    """
    Given a dataframe of the last WINDOW candles (oldest first, newest last),
    compute the feature vector expected by the ML model.
    Returns a 1D numpy array or dict that matches scaler/model ordering.
    """
    w = df_window.copy().reset_index(drop=True)
    # basic features
    atr10 = ( (w['high'] - w['low']).rolling(10).mean() ).iloc[-1]
    atr20 = ( (w['high'] - w['low']).rolling(20).mean() ).iloc[-1]
    ema8 = ema(w['close'], 8).iloc[-1]
    ema33 = ema(w['close'], 33).iloc[-1]
    ema_diff = ema8 - ema33
    bb_ma20 = w['close'].rolling(20).mean().iloc[-1]
    bb_sd20 = w['close'].rolling(20).std().iloc[-1]
    bb_width = (bb_ma20 + 2 * bb_sd20) - (bb_ma20 - 2 * bb_sd20)
    vol10 = w['close'].pct_change().rolling(10).std().iloc[-1]
    avg_body10 = (w['close'] - w['open']).abs().rolling(10).mean().iloc[-1]

    # flatten last WINDOW returns (normalized)
    rets = w['close'].pct_change().fillna(0).values  # length WINDOW

    # Build feature order (must match scaler training)
    fea = {
        "atr10": atr10,
        "atr20": atr20,
        "ema_diff": ema_diff,
        "bb_width": bb_width,
        "vol10": vol10,
        "avg_body10": avg_body10
    }
    for i in range(WINDOW):
        fea[f"r_{i}"] = rets[i] if i < len(rets) else 0.0

    # Return as DataFrame (one row) for scaler compatibility
    return pd.DataFrame([fea])

# ----------------------------- #
# Price distance / conversion   #
# ----------------------------- #
def pips_to_price(symbol, pips):
    info = mt5.symbol_info(symbol)
    if info is None:
        raise RuntimeError(f"symbol_info not available for {symbol}")
    point = getattr(info, "point", None)
    if point is None or point == 0:
        raise RuntimeError("Symbol point size unknown")
    return pips * point

# ----------------------------- #
# Order sending                 #
# ----------------------------- #
def send_order(symbol, order_type, volume, sl_price, tp_price, deviation=20, retries=5):
    info = mt5.symbol_info(symbol)
    if info is None:
        logger.error("Symbol info not found")
        return None

    for attempt in range(1, retries + 1):
        try:
            tick = mt5.symbol_info_tick(symbol)
            if tick is None:
                logger.warning(f"[Attempt {attempt}] Tick fetch failed")
                time.sleep(1)
                continue

            price = tick.ask if order_type == "BUY" else tick.bid

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "symbol": symbol,
                "volume": float(volume),
                "type": mt5.ORDER_TYPE_BUY if order_type == "BUY" else mt5.ORDER_TYPE_SELL,
                "price": float(price),
                "sl": float(sl_price),
                "tp": float(tp_price),
                "magic": MAGIC,
                "comment": COMMENT,
                "type_time": mt5.ORDER_TIME_GTC,
                "deviation": deviation
            }

            result = mt5.order_send(request)

            if result and result.retcode == mt5.TRADE_RETCODE_DONE:
                logger.info(f"ORDER SUCCESS after {attempt} attempts → {result}")
                return result

            logger.warning(f"[Attempt {attempt}] Order failed: {result}")

            time.sleep(1.2)

        except Exception as e:
            logger.error(f"[Attempt {attempt}] Order exception: {e}")
            time.sleep(1.2)

    logger.error(" Order FAILED after all retries")
    return None


# ----------------------------- #
# ML Model loading / inference  #
# ----------------------------- #
ml_model = None
ml_scaler = None

def load_ml_model():
    global ml_model, ml_scaler
    if not ML_AVAILABLE:
        logger.warning("ML libraries not available - running without AI SL/TP.")
        return
    # load scaler then model
    if os.path.exists(SCALER_PATH):
        try:
            ml_scaler = joblib.load(SCALER_PATH)
            logger.info("Loaded scaler from %s", SCALER_PATH)
        except Exception as e:
            print("SCALER LOAD ERROR:",e)
            raise
    else:
        logger.warning("Scaler file not found at %s", SCALER_PATH)
    if os.path.exists(MODEL_PATH):
        try:
            ml_model = tf.keras.models.load_model(MODEL_PATH)
            logger.info("Loaded ML model from %s", MODEL_PATH)
        except Exception as e:
            logger.exception("Failed to load ML model: %s", e)
            ml_model = None
    else:
        logger.warning("Model file not found at %s", MODEL_PATH)
    if ml_model is None or ml_scaler is None:
        logger.info("AI model/scaler incomplete - bot will use fallback SL/TP.")

def predict_sl_tp_from_model(df_window):
    try:
        if ml_model is None or ml_scaler is None:
            return None

        features_df = build_features_for_inference(df_window)
        logger.debug(f"ML Feature shape = {features_df.shape}")
        X = ml_scaler.transform(features_df)
        pred = ml_model.predict(X, verbose=0)

        sl_pips = float(pred[0][0])
        tp_pips = float(pred[0][1])

        # enforce boundaries
        sl_pips = float(np.clip(sl_pips, MIN_SL_PIPS, MAX_SL_PIPS))
        tp_pips = float(np.clip(tp_pips, MIN_TP_PIPS, MAX_TP_PIPS))

        # enforce 1:2 RRR
        if tp_pips < sl_pips * MIN_TP_TO_SL_RATIO:
            tp_pips = sl_pips * MIN_TP_TO_SL_RATIO

        return sl_pips, tp_pips

    except Exception as e:
        logger.error(f"AI SL/TP prediction failed: {e}")
        return None   

# ----------------------------- #
# LOT sizing  
# ----------------------------- #
def compute_lot_size(sl_pips, symbol_props):
    pip_value = symbol_props.get("tick_value", 1.0)  # $ per pip for 1 lot

    loss_per_lot = sl_pips * pip_value
    if loss_per_lot <= 0:
        return symbol_props["volume_min"]

    lot = RISK_PER_TRADE / loss_per_lot

    lot = max(symbol_props["volume_min"], min(lot, symbol_props["volume_max"]))

    step = symbol_props["volume_step"]
    lot = round(lot / step) * step

    return lot

# ----------------------------- #
# Strategy / Signal generation  #
# ----------------------------- #
def trend_signal(df):
    """
    Uses EMA8, EMA33 and SuperTrend to return:
      'BUY' -> bullish alignment
      'SELL' -> bearish alignment
      None -> no clear signal
    """
    df = df.copy().reset_index(drop=True)
    df = compute_supertrend(df, period=ATR_PERIOD, multiplier=ST_MULTIPLIER)
    df["ema_fast"] = ema(df["close"], 8)
    df["ema_slow"] = ema(df["close"], 33)

    last = df.iloc[-1]

    logger.debug("EMA8= %.5f EMA33= %.5f in_uptrend= %s", last["ema_fast"], last["ema_slow"], last["in_uptrend"])
    bullish = (last["ema_fast"] > last["ema_slow"]) and (last["in_uptrend"])
    bearish = (last["ema_fast"] < last["ema_slow"]) and (not last["in_uptrend"])

    if bullish and not bearish:
        logger.info("Signal -> BUY")
        return "BUY"
    if bearish and not bullish:
        logger.info("Signal -> SELL")
        return "SELL"
    logger.info("Signal -> None")
    return None

# ----------------------------- #
# Main loop                     #
# ----------------------------- #
def main_loop():
    if not mt5_connect():
        return
    try:
        print_account_info()
        props = get_symbol_props(SYMBOL)
        if props is None:
            logger.error("Cannot fetch symbol props - exiting.")
            return

        logger.info("Broker volume limits: min=%s max=%s step=%s", props.get("volume_min"), props.get("volume_max"), props.get("volume_step"))

        # Load ML model once
        load_ml_model()

        while True:
            try:
                df = get_data(SYMBOL, TIMEFRAME, CANDLE_COUNT)
                if df is None or df.shape[0] < max(33, ATR_PERIOD) + WINDOW:
                    logger.warning("Not enough bars yet, waiting...")
                    time.sleep(SLEEP_SECONDS)
                    continue

                # use last WINDOW+some for indicators
                df_recent = df.tail(WINDOW + 10).reset_index(drop=True)  # keep extra for indicators stability
                signal = trend_signal(df_recent)

                if signal in ("BUY", "SELL"):
                    tick = mt5.symbol_info_tick(SYMBOL)
                    if tick is None:
                        logger.warning("Failed to get tick for %s", SYMBOL)
                        time.sleep(SLEEP_SECONDS)
                        continue
                    price = tick.ask if signal == "BUY" else tick.bid

                    # Try ML model prediction (in pips)
                    last_window = df.tail(WINDOW).reset_index(drop=True)
                    ml_pred = predict_sl_tp_from_model(last_window)
                    if ml_pred is  None:
                        logger.warning("ML SL/TP not available - SKIPPING TRADE")
                        time.sleep(SLEEP_SECONDS)
                        continue

                    sl_pips, tp_pips = ml_pred
                    logger.info("ML predicted SL=%s pips, TP=%s pips", sl_pips, tp_pips)
                       
                    price_diff_sl = pips_to_price(SYMBOL, sl_pips)
                    price_diff_tp = pips_to_price(SYMBOL, tp_pips)

                    # Compute absolute SL/TP price
                    if signal == "BUY":
                        sl_price = price - price_diff_sl
                        tp_price = price + price_diff_tp
                    else:
                        sl_price = price + price_diff_sl
                        tp_price = price - price_diff_tp

                    # Compute base lot from risk system
                    volume_to_use = compute_lot_size(sl_pips, props)

                    # Apply martingale if enabled
                    if MARTINGALE_ENABLE and martingale.last_trade_was_loss():
                       volume_to_use *= 2
                       step = props["volume_step"]
                       volume_to_use = round(volume_to_use / step) * step
                       volume_to_use = min(volume_to_use, props["volume_max"])
                       logger.info(f"Martingale applied. Lot = {volume_to_use}")

                    # Sanity checks: ensure tp and sl are not inside spread or equal
                    if signal == "BUY" and not (tp_price > price and sl_price < price):
                        logger.warning("Sanity fail for BUY prices; skipping order. price=%s sl=%s tp=%s", price, sl_price, tp_price)
                    elif signal == "SELL" and not (tp_price < price and sl_price > price):
                        logger.warning("Sanity fail for SELL prices; skipping order. price=%s sl=%s tp=%s", price, sl_price, tp_price)
                    else:
                        result = send_order(SYMBOL, signal, volume_to_use, sl_price, tp_price)
                        if result:
                            # try to extract ticket and log
                            ticket = getattr(result, "order", None) or getattr(result, "ticket", None)
                            logger.info("Order send result: ticket=%s res=%s", ticket, result)
                        else:
                            logger.warning("Order not placed or not filled.")

                # Poll closed deals in recent history & update martingale log
                to_time = datetime.now()
                from_time = to_time - timedelta(days=1)
                history = mt5.history_deals_get(from_time, to_time)
                if history:
                    for deal in history:
                        try:
                            if getattr(deal, "symbol", "") != SYMBOL:
                                continue
                            rec = {
                                "ticket": int(getattr(deal, "ticket", 0)),
                                "time": datetime.fromtimestamp(getattr(deal, "time", 0)).isoformat(),
                                "profit": float(getattr(deal, "profit", 0.0)),
                                "volume": float(getattr(deal, "volume", 0.0)),
                                "symbol": getattr(deal, "symbol", "")
                            }
                            existing = martingale._load()
                            if not any(x.get("ticket") == rec["ticket"] for x in existing):
                                martingale.append_trade(rec)
                                logger.info("Recorded history deal to martingale log: %s", rec)
                        except Exception:
                            logger.exception("Error while processing history deal: %s", deal)
                        ai = mt5.account_info()
                        logger.info(f"Current Equity -> {ai.equity}")
                time.sleep(SLEEP_SECONDS)
            except KeyboardInterrupt:
                logger.info("Interrupted by user. Exiting loop.")
                break
            except Exception:
                logger.exception("Error in main loop; sleeping briefly.")
                time.sleep(SLEEP_SECONDS)
    finally:
        mt5_quit()


if __name__ == "__main__":
    try:
        main_loop()
    except Exception as exc:
        logger.exception("Fatal error in bot: %s", exc)
        try:
            mt5_quit()
        except Exception:
            pass