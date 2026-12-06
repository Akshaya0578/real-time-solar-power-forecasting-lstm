# real-time-solar-power-forecasting-lstm
3-layer stacked LSTM with online learning for real-time solar power forecasting.

# Real-Time Solar Forecasting: Advancing Accuracy Through Online LSTM Learning

A PyTorch deep learning framework for short-term photovoltaic (PV) solar power forecasting that combines **dynamic sunrise–sunset daylight windowing** ($\theta = 2\text{ hours}$) with **real-time online learning** on the CN-SGCC21 benchmark dataset.

---

## Overview & Motivation
Traditional batch-trained solar forecasting models remain static after offline training, struggling to adapt to sudden cloud cover transients and suffering from severe percentage error inflation during zero-generation nighttime and shoulder hours.

This project addresses both challenges through:
1. **Dynamic Daylight Windowing ($\Omega$):** Filters out non-generating nocturnal hours using a dynamic sunrise–sunset margin ($\theta = 2\text{ hours}$), focusing gradient updates strictly on active solar generation windows.
2. **Continuous Online Adaptation:** Updates model weights sequentially on incoming test streams via micro-step gradient descent without requiring full historical dataset retraining.
3. **Multi-Feature Meteorological Input:** Ingests **Total Solar Irradiance (TSI)**, **Direct Normal Irradiance (DNI)**, **Global Horizontal Irradiance (GHI)**, and **Ambient Air Temperature (AT)** over a 128-step lookback window to forecast an 8-step (2-hour) horizon.

---

## Model Architecture
* **Input Shape:** `(batch_size, 128, 4)` — 128 historical 15-minute intervals across `[TSI, DNI, GHI, AT]`
* **LSTM Layer 1:** 100 hidden units (`return_sequences=True`)
* **LSTM Layer 2:** 85 hidden units (`return_sequences=True`)
* **LSTM Layer 3:** 75 hidden units (`return_sequences=False`)
* **Output Layer:** Fully connected linear layer predicting 8 future power steps (`2 hours`)
* **Training Setup:** MSE Loss, Adam optimizer (`lr = 1e-3`), batch size `16`, `300` initial batch epochs (Nov 2019 – Feb 2020), followed by `50` online adaptation epochs per streaming step across `1,853` March 2020 test windows (~`2.24s` per step).

---

## Quantitative Results (CN-SGCC21 Site 1 – 50 MW)

| Metric | Base Paper Benchmark | Model Output |
| :--- | :---: | :---: |
| **NMAE (Mean-based)** | 0.16% | **0.27%** |
| **MAPE** | 0.17% | **0.44%** |
| **RMSE** | 4.7200 MW | **3.3343 MW** |
| **$R^2$ Score** | 0.99958 | **0.99920** |

---

## Repository Structure

```text
├── lstmdataimport.py          # Sensor log loading, column mapping & cleaning
├── lstmdynamicwindowing.py    # Dynamic sunrise–sunset daylight windowing (theta = 2h)
├── lstmtraintestsplit.py      # Min-Max normalization & 128-step sliding window creation
├── lstmmodeltraining.py       # 3-layer stacked LSTM initial batch training (300 epochs)
├── lstmimplementation.py      # Full end-to-end batch training & online learning stream loop
├── lstmmodelevaluation.py     # Daylight-masked NMAE, MAPE, RMSE, and R^2 evaluation
├── requirements.txt
└── README.md
