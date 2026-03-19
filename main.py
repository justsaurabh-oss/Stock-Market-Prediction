"""
StockSim ML Service
===================
FastAPI microservice that:
  1. Fetches historical OHLCV data via yfinance
  2. Engineers features (RSI, MACD, Bollinger Bands, lag returns)
  3. Trains an LSTM (PyTorch) + Random Forest ensemble
  4. Returns predicted next-day price + BUY/HOLD/SELL signal

Run:  uvicorn main:app --host 0.0.0.0 --port 8000 --reload
"""

import warnings
warnings.filterwarnings("ignore")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
import yfinance as yf
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_percentage_error
import torch
import torch.nn as nn
from typing import Dict
import logging
import time

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("stocksim-ml")

app = FastAPI(title="StockSim ML Service", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Simple in-memory model cache (ticker → {model, scaler, last_trained}) ───
_model_cache: Dict[str, dict] = {}
CACHE_TTL_SECONDS = 3600  # retrain every hour


# ─── Feature Engineering ─────────────────────────────────────────────────────

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(period).mean()
    loss = (-delta.clip(upper=0)).rolling(period).mean()
    rs = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))


def compute_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = series.ewm(span=fast).mean()
    ema_slow = series.ewm(span=slow).mean()
    macd = ema_fast - ema_slow
    signal_line = macd.ewm(span=signal).mean()
    return macd, signal_line


def compute_bollinger(series: pd.Series, period=20):
    sma = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = sma + 2 * std
    lower = sma - 2 * std
    return upper, sma, lower


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    close = df["Close"]

    df["return_1d"] = close.pct_change(1)
    df["return_5d"] = close.pct_change(5)
    df["return_20d"] = close.pct_change(20)

    df["rsi_14"] = compute_rsi(close, 14)
    df["macd"], df["macd_signal"] = compute_macd(close)
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["bb_upper"], df["bb_mid"], df["bb_lower"] = compute_bollinger(close, 20)
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_pos"] = (close - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-9)

    df["sma_10"] = close.rolling(10).mean()
    df["sma_50"] = close.rolling(50).mean()
    df["ema_12"] = close.ewm(span=12).mean()

    df["volume_change"] = df["Volume"].pct_change()
    df["price_volume"] = close * df["Volume"]

    # Lag features
    for lag in [1, 2, 3, 5, 10]:
        df[f"lag_{lag}"] = close.shift(lag)

    df["target"] = close.shift(-1)  # next-day close
    df.dropna(inplace=True)
    return df


# ─── LSTM Model ──────────────────────────────────────────────────────────────

class LSTMPredictor(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers,
                            batch_first=True, dropout=0.2)
        self.fc = nn.Sequential(
            nn.Linear(hidden_size, 32),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :]).squeeze(-1)


def train_lstm(X: np.ndarray, y: np.ndarray, seq_len: int = 10,
               epochs: int = 30, lr: float = 1e-3) -> tuple:
    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_scaled = scaler_X.fit_transform(X)
    y_scaled = scaler_y.fit_transform(y.reshape(-1, 1)).flatten()

    # Build sequences
    Xs, ys = [], []
    for i in range(seq_len, len(X_scaled)):
        Xs.append(X_scaled[i - seq_len:i])
        ys.append(y_scaled[i])
    Xs = np.array(Xs, dtype=np.float32)
    ys = np.array(ys, dtype=np.float32)

    split = int(len(Xs) * 0.8)
    X_train, X_val = torch.tensor(Xs[:split]), torch.tensor(Xs[split:])
    y_train, y_val = torch.tensor(ys[:split]), torch.tensor(ys[split:])

    model = LSTMPredictor(input_size=X.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.HuberLoss()

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()
        pred = model(X_train)
        loss = criterion(pred, y_train)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    model.eval()
    return model, scaler_X, scaler_y, seq_len


# ─── Ensemble Prediction ─────────────────────────────────────────────────────

def get_prediction_for_ticker(ticker: str) -> dict:
    # Check cache
    cached = _model_cache.get(ticker)
    if cached and (time.time() - cached["trained_at"]) < CACHE_TTL_SECONDS:
        return _run_cached_prediction(ticker, cached)

    # Fetch data
    logger.info(f"Fetching data + training models for {ticker}")
    df_raw = yf.download(ticker, period="2y", interval="1d", progress=False)
    if df_raw.empty or len(df_raw) < 100:
        raise HTTPException(status_code=404, detail=f"Insufficient data for {ticker}")

    df = build_features(df_raw)

    feature_cols = [c for c in df.columns
                    if c not in ("target", "Open", "High", "Low", "Close",
                                 "Adj Close", "Volume")]
    X = df[feature_cols].values
    y = df["target"].values
    current_price = float(df_raw["Close"].iloc[-1])

    # Train Random Forest
    rf = RandomForestRegressor(n_estimators=200, max_depth=8,
                               n_jobs=-1, random_state=42)
    gb = GradientBoostingRegressor(n_estimators=150, max_depth=4,
                                   learning_rate=0.05, random_state=42)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, shuffle=False)
    rf.fit(X_tr, y_tr)
    gb.fit(X_tr, y_tr)
    rf_mape = mean_absolute_percentage_error(y_te, rf.predict(X_te))
    gb_mape = mean_absolute_percentage_error(y_te, gb.predict(X_te))

    # Train LSTM
    lstm_model, sc_X, sc_y, seq_len = train_lstm(X, y, epochs=25)

    # Predict next day
    last_X = X[-1:].copy()
    rf_pred = float(rf.predict(last_X)[0])
    gb_pred = float(gb.predict(last_X)[0])

    # LSTM prediction
    lstm_model.eval()
    with torch.no_grad():
        X_seq = sc_X.transform(X[-seq_len:]).reshape(1, seq_len, X.shape[1])
        lstm_raw = lstm_model(torch.tensor(X_seq, dtype=torch.float32)).item()
        lstm_pred = float(sc_y.inverse_transform([[lstm_raw]])[0][0])

    # Ensemble (weight by inverse MAPE)
    w_rf = 1 / (rf_mape + 1e-6)
    w_gb = 1 / (gb_mape + 1e-6)
    w_lstm = (w_rf + w_gb) / 2  # equal to average tree weight
    total_w = w_rf + w_gb + w_lstm
    predicted_price = (w_rf * rf_pred + w_gb * gb_pred + w_lstm * lstm_pred) / total_w

    # Signal generation
    pct_change = (predicted_price - current_price) / current_price
    rsi_val = float(df["rsi_14"].iloc[-1])
    macd_hist_val = float(df["macd_hist"].iloc[-1])

    signal, confidence = _compute_signal(pct_change, rsi_val, macd_hist_val)

    result = {
        "ticker": ticker,
        "current_price": round(current_price, 4),
        "predicted_price": round(predicted_price, 4),
        "signal": signal,
        "confidence": round(confidence, 4),
        "pct_change_expected": round(pct_change * 100, 2),
        "rsi": round(rsi_val, 2),
        "macd_hist": round(macd_hist_val, 4),
        "rf_mape_pct": round(rf_mape * 100, 2),
        "gb_mape_pct": round(gb_mape * 100, 2),
    }

    _model_cache[ticker] = {
        "trained_at": time.time(),
        "result": result,
        "rf": rf, "gb": gb,
        "lstm": lstm_model, "sc_X": sc_X, "sc_y": sc_y,
        "seq_len": seq_len, "feature_cols": feature_cols,
    }
    return result


def _run_cached_prediction(ticker: str, cached: dict) -> dict:
    logger.info(f"Using cached prediction for {ticker}")
    return cached["result"]


def _compute_signal(pct_change: float, rsi: float, macd_hist: float):
    """
    Multi-factor signal:
    - Price prediction direction (weight 0.5)
    - RSI momentum (weight 0.3)
    - MACD histogram (weight 0.2)
    """
    score = 0.0
    score += 0.5 * np.clip(pct_change / 0.05, -1, 1)      # ±5% = full weight
    rsi_score = (rsi - 50) / 50                             # +1 overbought, -1 oversold
    score += 0.3 * (-rsi_score)                             # contrarian RSI
    score += 0.2 * np.sign(macd_hist)

    confidence = abs(score)
    if score > 0.2:
        return "BUY", min(0.95, 0.5 + confidence)
    elif score < -0.2:
        return "SELL", min(0.95, 0.5 + confidence)
    else:
        return "HOLD", max(0.5, 1 - confidence * 2)


# ─── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {"service": "StockSim ML", "status": "running"}


@app.get("/predict/{ticker}")
def predict(ticker: str):
    """Main endpoint consumed by the Spring Boot backend."""
    try:
        return get_prediction_for_ticker(ticker.upper())
    except HTTPException:
        raise
    except Exception as e:
        logger.exception(f"Prediction failed for {ticker}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/backtest/{ticker}")
def backtest(ticker: str, days: int = 30):
    """
    Walk-forward backtest: for each day in the last N days,
    predict and compare to actual. Returns accuracy metrics.
    """
    df_raw = yf.download(ticker.upper(), period="1y", interval="1d", progress=False)
    if df_raw.empty:
        raise HTTPException(status_code=404, detail="Ticker not found")

    df = build_features(df_raw)
    feature_cols = [c for c in df.columns
                    if c not in ("target", "Open", "High", "Low", "Close",
                                 "Adj Close", "Volume")]
    X = df[feature_cols].values
    y = df["target"].values
    closes = df_raw["Close"].values[-len(y):]

    rf = RandomForestRegressor(n_estimators=100, n_jobs=-1, random_state=42)
    results = []
    n = len(X)
    test_start = max(50, n - days)

    rf.fit(X[:test_start], y[:test_start])

    for i in range(test_start, n):
        pred = float(rf.predict(X[i:i+1])[0])
        actual = float(y[i]) if i < len(y) else None
        pct_err = abs(pred - actual) / actual * 100 if actual else None
        results.append({
            "day": i - test_start + 1,
            "predicted": round(pred, 2),
            "actual": round(actual, 2) if actual else None,
            "error_pct": round(pct_err, 2) if pct_err else None,
        })

    errors = [r["error_pct"] for r in results if r["error_pct"] is not None]
    return {
        "ticker": ticker.upper(),
        "days_tested": len(results),
        "avg_error_pct": round(float(np.mean(errors)), 2) if errors else None,
        "results": results,
    }


@app.get("/health")
def health():
    return {"status": "ok", "cached_tickers": list(_model_cache.keys())}
