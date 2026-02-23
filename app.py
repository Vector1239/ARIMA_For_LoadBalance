from dataclasses import replace
from dash import Dash, Input, Output, State, dash_table, dcc, html, exceptions
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from simulation import SimulationConfig, SimulationManager, SimulationResult


def build_figure(results):
    strategy_names = list(results.keys())
    server_count = len(next(iter(results.values())).server_loads)
    server_ids = list(range(server_count))

    fig = make_subplots(
        rows=3,
        cols=2,
        subplot_titles=(
            "Server Load Distribution",
            "Response Time Distribution (CDF)",
            "ARIMA Predictions vs Actual Traffic",
            "Strategy Traffic Comparison",
            "Average Response Times Over Time",
            "Server Utilization Rates",
        ),
    )

    for name in strategy_names:
        fig.add_trace(
            go.Bar(x=server_ids, y=results[name].server_loads, name=name),
            row=1,
            col=1,
        )

    for name in strategy_names:
        data = np.sort(results[name].response_times)
        if data.size == 0:
            continue
        cdf = np.arange(1, data.size + 1) / data.size
        fig.add_trace(
            go.Scatter(x=data, y=cdf, mode="lines", name=name),
            row=1,
            col=2,
        )

    if "ARIMA" in results:
        arima = results["ARIMA"]
        fig.add_trace(
            go.Scatter(x=list(range(len(arima.arima_actual))), y=arima.arima_actual, mode="lines", name="Actual"),
            row=2,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                x=list(range(len(arima.arima_predicted))),
                y=arima.arima_predicted,
                mode="lines",
                name="Predicted",
                line=dict(dash="dash"),
            ),
            row=2,
            col=1,
        )

    for name in strategy_names:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(results[name].traffic_over_time))),
                y=results[name].traffic_over_time,
                mode="lines",
                name=name,
            ),
            row=2,
            col=2,
        )

    for name in strategy_names:
        fig.add_trace(
            go.Scatter(
                x=list(range(len(results[name].avg_response_over_time))),
                y=results[name].avg_response_over_time,
                mode="lines",
                name=name,
            ),
            row=3,
            col=1,
        )

    for name in strategy_names:
        fig.add_trace(
            go.Bar(x=server_ids, y=results[name].server_utilization, name=name),
            row=3,
            col=2,
        )

    fig.update_layout(
        height=900,
        title_text="ARIMA Load Balancing Simulation Results",
        barmode="group",
        legend=dict(orientation="h"),
        margin=dict(l=30, r=30, t=80, b=30),
    )
    fig.update_xaxes(title_text="Server", row=1, col=1)
    fig.update_yaxes(title_text="Requests", row=1, col=1)
    fig.update_xaxes(title_text="Response Time (s)", row=1, col=2)
    fig.update_yaxes(title_text="CDF", row=1, col=2)
    fig.update_xaxes(title_text="Time Step", row=2, col=1)
    fig.update_yaxes(title_text="Requests", row=2, col=1)
    fig.update_xaxes(title_text="Time Step", row=2, col=2)
    fig.update_yaxes(title_text="Requests", row=2, col=2)
    fig.update_xaxes(title_text="Time Step", row=3, col=1)
    fig.update_yaxes(title_text="Response Time (s)", row=3, col=1)
    fig.update_xaxes(title_text="Server", row=3, col=2)
    fig.update_yaxes(title_text="Utilization", row=3, col=2)

    return fig


def build_table_rows(results):
    rows = []
    for name, result in results.items():
        m = result.metrics
        rows.append(
            {
                "strategy": name,
                "avg": f"{m['average_response_time']:.2f}",
                "peak": f"{m['peak_response_time']:.2f}",
                "p95": f"{m['p95_response_time']:.2f}",
                "imbalance": f"{m['load_imbalance']:.2f}",
            }
        )
    return rows


def format_metrics(results):
    lines = []
    for name, result in results.items():
        m = result.metrics
        lines.append(f"{name}")
        lines.append(f"Average Response Time: {m['average_response_time']:.2f} s")
        lines.append(f"Peak Response Time: {m['peak_response_time']:.2f} s")
        lines.append(f"P95 Response Time: {m['p95_response_time']:.2f} s")
        lines.append(f"Load Imbalance: {m['load_imbalance']:.2f}")
        lines.append("")
    return "\n".join(lines).strip()


def aggregate_results(runs):
    if not runs:
        return {}

    strategy_names = list(runs[0].keys())
    aggregated = {}

    for name in strategy_names:
        run_results = [run[name] for run in runs]

        response_times = []
        for run in run_results:
            response_times.extend(run.response_times)

        traffic = np.mean([run.traffic_over_time for run in run_results], axis=0).tolist()
        avg_response = np.nanmean([run.avg_response_over_time for run in run_results], axis=0).tolist()
        server_loads = np.mean([run.server_loads for run in run_results], axis=0).tolist()
        server_utilization = np.mean([run.server_utilization for run in run_results], axis=0).tolist()

        arima_predicted = []
        arima_actual = []
        prediction_errors = []
        if run_results[0].arima_predicted:
            arima_predicted = np.mean([run.arima_predicted for run in run_results], axis=0).tolist()
            arima_actual = np.mean([run.arima_actual for run in run_results], axis=0).tolist()
            prediction_errors = np.mean([run.prediction_errors for run in run_results], axis=0).tolist()

        metric_keys = run_results[0].metrics.keys()
        metrics = {key: float(np.mean([run.metrics[key] for run in run_results])) for key in metric_keys}

        aggregated[name] = SimulationResult(
            name=name,
            response_times=response_times,
            traffic_over_time=traffic,
            avg_response_over_time=avg_response,
            server_loads=server_loads,
            server_utilization=server_utilization,
            arima_predicted=arima_predicted,
            arima_actual=arima_actual,
            prediction_errors=prediction_errors,
            metrics=metrics,
        )

    return aggregated


app = Dash(__name__)
app.title = "ARIMA Load Balancing Simulation"

app.layout = html.Div(
    style={"maxWidth": "1200px", "margin": "0 auto", "padding": "20px"},
    children=[
        html.H1("ARIMA Load Balancing Simulation"),
        html.Div(
            style={
                "display": "grid",
                "gridTemplateColumns": "repeat(5, minmax(0, 1fr))",
                "gap": "10px",
                "alignItems": "end",
            },
            children=[
                html.Div(
                    children=[html.Label("Servers"), dcc.Input(id="num_servers", type="number", value=4, min=1)]
                ),
                html.Div(
                    children=[html.Label("Duration"), dcc.Input(id="duration", type="number", value=300, min=1)]
                ),
                html.Div(
                    children=[html.Label("Base Rate"), dcc.Input(id="base_rate", type="number", value=2, min=0)]
                ),
                html.Div(
                    children=[html.Label("Peak Rate"), dcc.Input(id="peak_rate", type="number", value=3.8, min=0)]
                ),
                html.Div(
                    children=[html.Label("Peak Start"), dcc.Input(id="peak_start", type="number", value=100, min=0)]
                ),
                html.Div(
                    children=[html.Label("Peak End"), dcc.Input(id="peak_end", type="number", value=200, min=0)]
                ),
                html.Div(
                    children=[
                        html.Label("Service Mean"),
                        dcc.Input(id="service_time_mean", type="number", value=1.0, min=0.01, step=0.01),
                    ]
                ),
                html.Div(
                    children=[
                        html.Label("History Window"),
                        dcc.Input(id="history_window", type="number", value=40, min=2),
                    ]
                ),
                html.Div(
                    children=[
                        html.Label("Rolling Window"),
                        dcc.Input(id="rolling_window", type="number", value=10, min=1),
                    ]
                ),
                html.Div(
                    children=[
                        html.Label("Runs"),
                        dcc.Input(id="num_runs", type="number", value=20, min=1),
                    ]
                ),
                html.Div(children=[html.Label("Seed"), dcc.Input(id="seed", type="number", value=42)]),
                html.Div(children=[html.Button("Run Simulation", id="run_button")]),
                html.Div(id="status", style={"paddingTop": "20px"}),
            ],
        ),
        html.H2("Results"),
        dcc.Loading(dcc.Graph(id="results_graph", figure=go.Figure())),
        html.H2("Comparative Stats"),
        dash_table.DataTable(
            id="stats_table",
            columns=[
                {"name": "Strategy", "id": "strategy"},
                {"name": "Average Response Time", "id": "avg"},
                {"name": "Peak Response Time", "id": "peak"},
                {"name": "P95 Response Time", "id": "p95"},
                {"name": "Load Imbalance", "id": "imbalance"},
            ],
            data=[],
            style_cell={"textAlign": "center", "padding": "6px"},
            style_header={"fontWeight": "bold"},
        ),
        html.H2("Metrics Summary"),
        html.Pre(id="metrics_summary", style={"whiteSpace": "pre-wrap"}),
        html.H2("Run Log"),
        html.Pre(id="run_log", style={"whiteSpace": "pre-wrap"}),
    ],
)


@app.callback(
    Output("results_graph", "figure"),
    Output("stats_table", "data"),
    Output("metrics_summary", "children"),
    Output("status", "children"),
    Output("run_log", "children"),
    Input("run_button", "n_clicks"),
    State("num_servers", "value"),
    State("duration", "value"),
    State("base_rate", "value"),
    State("peak_rate", "value"),
    State("peak_start", "value"),
    State("peak_end", "value"),
    State("service_time_mean", "value"),
    State("history_window", "value"),
    State("rolling_window", "value"),
    State("num_runs", "value"),
    State("seed", "value"),
)
def run_simulation(
    n_clicks,
    num_servers,
    duration,
    base_rate,
    peak_rate,
    peak_start,
    peak_end,
    service_time_mean,
    history_window,
    rolling_window,
    num_runs,
    seed,
):
    if not n_clicks:
        raise exceptions.PreventUpdate

    try:
        config = SimulationConfig(
            num_servers=int(num_servers),
            duration=int(duration),
            base_rate=float(base_rate),
            peak_rate=float(peak_rate),
            peak_start=int(peak_start),
            peak_end=int(peak_end),
            service_time_mean=float(service_time_mean),
            history_window=int(history_window),
            rolling_window=int(rolling_window),
            seed=int(seed) if seed not in (None, "") else None,
        )
        runs = int(num_runs) if num_runs not in (None, "") else 1
    except (TypeError, ValueError) as exc:
        return go.Figure(), [], f"Invalid input: {exc}", "Input error", ""

    if config.peak_end <= config.peak_start:
        return go.Figure(), [], "Peak End must be greater than Peak Start.", "Input error", ""
    if config.num_servers <= 0:
        return go.Figure(), [], "Number of servers must be positive.", "Input error", ""
    if runs <= 0:
        return go.Figure(), [], "Runs must be at least 1.", "Input error", ""

    all_runs = []
    for run_idx in range(runs):
        if config.seed is None:
            run_config = config
        else:
            run_config = replace(config, seed=config.seed + run_idx)
        manager = SimulationManager(run_config)
        all_runs.append(manager.run_all())

    results = all_runs[0] if runs == 1 else aggregate_results(all_runs)

    fig = build_figure(results)
    table_rows = build_table_rows(results)
    summary = format_metrics(results)

    status = "Done" if runs == 1 else f"Done (averaged over {runs} runs)"
    log_lines = []
    log_lines.append(f"Runs: {runs}")
    log_lines.append(
        "Config: "
        f"servers={config.num_servers}, service_mean={config.service_time_mean}, "
        f"base_rate={config.base_rate}, peak_rate={config.peak_rate}, "
        f"peak_window=({config.peak_start}-{config.peak_end}), duration={config.duration}"
    )

    capacity = config.num_servers / config.service_time_mean
    base_rho = config.base_rate / capacity if capacity > 0 else float("inf")
    peak_rho = config.peak_rate / capacity if capacity > 0 else float("inf")
    log_lines.append(f"Capacity (approx): {capacity:.2f} req/s")
    log_lines.append(f"Load factor: base={base_rho:.2f}, peak={peak_rho:.2f}")
    if peak_rho >= 1.0:
        log_lines.append("Warning: peak load >= capacity; expect long queues and muted strategy differences.")

    ref_name = "Round Robin"
    if ref_name in results:
        traffic = np.array(results[ref_name].traffic_over_time, dtype=float)
        log_lines.append(
            f"Traffic stats: mean={traffic.mean():.2f}, max={traffic.max():.2f}, "
            f"p95={np.percentile(traffic, 95):.2f}"
        )

    if "ARIMA" in results and results["ARIMA"].arima_predicted:
        actual = np.array(results["ARIMA"].arima_actual, dtype=float)
        predicted = np.array(results["ARIMA"].arima_predicted, dtype=float)
        errors = predicted - actual
        mae = np.mean(np.abs(errors))
        rmse = float(np.sqrt(np.mean(errors**2)))
        bias = float(np.mean(errors))
        log_lines.append(
            f"ARIMA prediction error: MAE={mae:.2f}, RMSE={rmse:.2f}, bias={bias:.2f}"
        )
        log_lines.append("ARIMA high-load threshold: mean + 0.5*std")
        arima_metrics = results["ARIMA"].metrics
        if "arima_fallback_ratio" in arima_metrics:
            log_lines.append(
                f"ARIMA fallback ratio: {arima_metrics['arima_fallback_ratio']:.2f} "
                "(higher means more mean-based prediction)"
            )
        if "arima_high_load_ratio" in arima_metrics:
            log_lines.append(
                f"ARIMA high-load steps: {arima_metrics['arima_high_load_ratio']:.2f}"
            )

    log_lines.append("Strategy metrics:")
    for name, result in results.items():
        m = result.metrics
        log_lines.append(
            f"- {name}: avg={m['average_response_time']:.2f}s, "
            f"peak={m['peak_response_time']:.2f}s, "
            f"p95={m['p95_response_time']:.2f}s, "
            f"imbalance={m['load_imbalance']:.2f}"
        )

    log_text = "\n".join(log_lines)
    return fig, table_rows, summary, status, log_text


if __name__ == "__main__":
    app.run(debug=False)
