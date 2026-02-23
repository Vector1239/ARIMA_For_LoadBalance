# ARIMA Load Balancing Simulation

This project simulates load balancing strategies (Round Robin, Least Connections, and ARIMA-based) and visualizes results in a local Dash web app. The ARIMA strategy forecasts traffic using an ARIMA(1,1,0) model with continuous retraining.

## Requirements
- Python 3.10+ (tested with 3.14)

## Setup
```bash
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
```

## Run
```bash
.venv\Scripts\python app.py
```

Open:
```
http://127.0.0.1:8050
```

## How It Works
- **Simulation**: Generates Poisson traffic with a base rate and a peak window.
- **Strategies**:
  - Round Robin
  - Least Connections
  - ARIMA (predictive)
- **Metrics**: Average response time, peak response time, P95 response time, load imbalance.

## Files
- `app.py`: Dash web app UI + plotting + results table and run log
- `simulation.py`: Core simulation + ARIMA load balancer
- `requirements.txt`: Python dependencies

