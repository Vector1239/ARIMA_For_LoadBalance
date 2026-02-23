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
- **Request generation**: Each time step draws `traffic_count ~ Poisson(rate * time_step)` and creates that many `Request` objects with `arrival_time = current_time`.
- **Strategies**:
  - Round Robin
  - Least Connections
  - ARIMA (predictive)
- **Metrics**: Average response time, peak response time, P95 response time, load imbalance.

## Flowchart
```mermaid
flowchart TD
    A["Start Simulation"] --> B["Initialize Servers + Strategy"]
    B --> C{"For each time step"}
    C --> D["Set traffic rate<br/>base or peak"]
    D --> E["Sample traffic_count from Poisson(rate x time_step)"]
    E --> F["Create requests<br/>arrival_time = current_time"]
    F --> G["Select server<br/>RR/Least/ARIMA"]
    G --> H["Assign to server queue"]
    H --> I["Update servers<br/>process completed requests"]
    I --> J["Record response times<br/>update metrics"]
    J --> C
    C -->|done| K["Aggregate metrics<br/>and visualize"]
```

## Files
- `app.py`: Dash web app UI + plotting + results table and run log
- `simulation.py`: Core simulation + ARIMA load balancer
- `requirements.txt`: Python dependencies
