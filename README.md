# ₿ Crypto Trading Strategy Backtest — RSI × Bollinger Bands × ATR

An algorithmic trading strategy for **Bitcoin (BTC/USDT, 1-hour candles)** that combines three technical indicators — **RSI**, **Bollinger Bands** and **ATR** — and evaluates it with [`backtesting.py`](https://kernc.github.io/backtesting.py/) across **bullish, bearish and sideways** market regimes, followed by parameter optimization on the combined dataset.

> Final project for the *Computer Programming* course — Department of Industrial & Systems Engineering, Spring 2025 (1404).
> Full write-up (Persian): [`docs/Strategy_Report.docx`](docs/Strategy_Report.docx)

---

## 📌 Highlights

- **Mean-reversion strategy** built as a clean, configurable `Strategy` class
- **Dynamic risk management** — stop-loss and take-profit scale with market volatility (ATR multiples)
- **Regime analysis** — separate backtests on upward, downward and sideways BTC periods
- **Random-search optimization** over 7 parameters, maximizing total return
- **Robust data pipeline** — column validation, type coercion, NaN/∞ checks, optional resampling to 1h
- **Rich outputs** — metrics CSV, equity curves, trade-return boxplots, correlation heatmap and an interactive HTML chart

---

## 🧠 Strategy Logic

| Component | Role |
|---|---|
| **Bollinger Bands** (window 20, 2σ) | Detects price stretching away from its moving average |
| **RSI** (period 14) | Momentum filter that confirms entries and triggers exits |
| **ATR** (period 14) | Sets volatility-adjusted stop-loss / take-profit levels |

**Entry rules**
- 🟢 **Long** — close crosses back *above* the lower band **and** RSI > `rsi_buy_threshold` (40)
- 🔴 **Short** — close crosses back *below* the upper band **and** RSI < `rsi_sell_threshold` (60)

**Exit rules**
- Stop-loss = `1.5 × ATR`, take-profit = `2.5 × ATR` from the entry price
- Longs are closed when RSI > 70, shorts when RSI < 30

**Backtest settings:** initial cash $1,000,000 · commission 0.1% · position size 10% · exclusive orders.

---

## 📊 Market Regimes

| Regime | Period | Data file |
|---|---|---|
| 📉 Downward | 2021-11-10 → 2022-11-10 | `data/btc-downward.csv` (resampled to 1h) |
| 📈 Upward | 2023-03-15 → 2024-03-15 | `data/btc-upward.csv` |
| ↔️ Sideways | 2022-08-01 → 2023-08-01 | `data/btc-sideways.csv` |
| ⚙️ Optimization | All three combined | — |

All CSVs use the columns `Timestamp, Open, High, Low, Close, Volume`.

---

## ⚙️ Optimization

Random search (`max_tries=50`) over:

| Parameter | Search space |
|---|---|
| `rsi_period` | 10 – 20 (step 2) |
| `bb_window` | 10 – 30 (step 5) |
| `bb_std` | 1.5, 2.0, 2.5 |
| `rsi_buy_threshold` | 30 – 45 (step 5) |
| `rsi_sell_threshold` | 50 – 65 (step 5) |
| `sl_atr_mult` | 1.0, 1.5, 2.0 |
| `tp_atr_mult` | 2.0, 2.5, 3.0 |

Objective: maximize `Return [%]`. Results are also scored with a custom **SQN** (System Quality Number).

---

## 📈 Results

| Market Condition | Return [%] | Sharpe Ratio | SQN |
|---|---:|---:|---:|
| Downward | −0.55 | −0.22 | −0.25 |
| Upward | −1.01 | −0.72 | −0.76 |
| Sideways | −0.47 | −0.23 | −0.27 |
| **Optimization** | **+2.04** | **0.71** | **1.07** |

With default parameters the strategy loses slightly in every single regime, while the optimized parameter set turns it profitable on the combined data — showing how sensitive mean-reversion systems are to their parameters (and why out-of-sample validation is the natural next step).

<p align="center">
  <img src="results/result_optimization_equity.png" width="48%" alt="Equity curve — optimized">
  <img src="results/result_heatmap.png" width="48%" alt="Metric correlation heatmap">
</p>

<details>
<summary><b>More charts (per regime)</b></summary>

| Regime | Equity curve | Trade returns |
|---|---|---|
| Upward | ![](results/result_upward_equity.png) | ![](results/result_upward_boxplot.png) |
| Downward | ![](results/result_downward_equity.png) | ![](results/result_downward_boxplot.png) |
| Sideways | ![](results/result_sideways_equity.png) | ![](results/result_sideways_boxplot.png) |
| Optimization | ![](results/result_optimization_equity.png) | ![](results/result_optimization_boxplot.png) |

</details>

An interactive Bokeh chart of the optimized run (entries, exits, equity and P&L) is in [`results/MyStrategy.html`](results/MyStrategy.html) — download and open it in a browser.

---

## 🗂️ Project Structure

```
.
├── strategy_backtest.py        # Strategy, data loading, backtesting, plotting
├── requirements.txt
├── data/
│   ├── btc-downward.csv
│   ├── btc-upward.csv
│   ├── btc-sideways.csv
│   └── btc-opt.csv             # Full 1h BTC history (2018 →), reference data
├── results/
│   ├── market_analysis_metrics.csv
│   ├── result_*_equity.png
│   ├── result_*_boxplot.png
│   ├── result_heatmap.png
│   └── MyStrategy.html         # Interactive chart
└── docs/
    └── Strategy_Report.docx    # Full project report (Persian)
```

---

## 🚀 Getting Started

```bash
git clone <this-repo-url>
cd <repo-folder>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python strategy_backtest.py
```

The script writes `market_analysis_metrics.csv`, the PNG charts and `MyStrategy.html` to the working directory.

> **Note:** `pandas_ta` may need an older NumPy/pandas on recent Python versions. If installation fails, try Python 3.10–3.11.

---

## 🔭 Future Improvements

- Trend filter (ADX / EMA) to avoid entries in directionless markets
- Trailing stop-loss to lock in profits
- Volume filter — trade only on above-average volume
- Indicator ensembles (MACD, Stochastic RSI)
- Walk-forward / out-of-sample validation of the optimized parameters

---

## 👥 Team

Mahya Hamidi · Sepehr Azani · Fatemeh Soltanpour

Course: Computer Programming — Instructor: Dr. Ali Yeganeh

---

## ⚠️ Disclaimer

This project is for educational purposes only and is **not financial advice**. Past backtest performance does not guarantee future results.
