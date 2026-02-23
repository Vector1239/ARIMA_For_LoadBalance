from __future__ import annotations

from dataclasses import dataclass
import warnings
from typing import Dict, List, Optional

import numpy as np
from statsmodels.tsa.arima.model import ARIMA


@dataclass
class Request:
    request_id: int
    arrival_time: float
    start_time: Optional[float] = None
    completion_time: Optional[float] = None
    server_id: Optional[int] = None
    queuing_time: Optional[float] = None

    def set_start_time(self, start_time: float, server_id: int) -> None:
        self.start_time = start_time
        self.server_id = server_id
        self.queuing_time = start_time - self.arrival_time

    def set_completion_time(self, completion_time: float) -> None:
        self.completion_time = completion_time

    @property
    def response_time(self) -> Optional[float]:
        if self.completion_time is None:
            return None
        return self.completion_time - self.arrival_time


class Server:
    def __init__(self, server_id: int) -> None:
        self.server_id = server_id
        self.busy = False
        self.queue: List[Request] = []
        self.processed_requests: List[Request] = []
        self.current_request: Optional[Request] = None
        self.remaining_time = 0.0
        self.busy_time = 0.0

    def assign_request(self, request: Request) -> None:
        self.queue.append(request)

    def active_connections(self) -> int:
        return (1 if self.busy else 0) + len(self.queue)

    def update(self, dt: float, current_time: float, service_time_mean: float) -> List[Request]:
        completed: List[Request] = []

        if self.busy:
            self.remaining_time -= dt
            self.busy_time += dt
            if self.remaining_time <= 0:
                self.current_request.set_completion_time(current_time)
                completed.append(self.current_request)
                self.processed_requests.append(self.current_request)
                self.current_request = None
                self.busy = False

        if not self.busy and self.queue:
            request = self.queue.pop(0)
            request.set_start_time(current_time, self.server_id)
            self.current_request = request
            self.busy = True
            self.remaining_time = float(max(np.random.exponential(scale=service_time_mean), 1e-6))

        return completed


class LoadBalancer:
    def __init__(self, servers: List[Server], strategy: str) -> None:
        self.servers = servers
        self.strategy = strategy
        self.round_robin_index = 0
        self.response_times: List[float] = []
        self.requests_per_server: Dict[int, int] = {s.server_id: 0 for s in servers}

    def select_server(self, request: Request) -> Server:
        if self.strategy == "round_robin":
            server = self.servers[self.round_robin_index]
            self.round_robin_index = (self.round_robin_index + 1) % len(self.servers)
            return server

        if self.strategy == "least_connections":
            return min(self.servers, key=lambda s: s.active_connections())

        raise ValueError(f"Unknown strategy: {self.strategy}")

    def record_completion(self, request: Request) -> None:
        if request.response_time is None or request.server_id is None:
            return
        self.response_times.append(request.response_time)
        self.requests_per_server[request.server_id] += 1


class ARIMALoadBalancer(LoadBalancer):
    def __init__(self, servers: List[Server], history_window: int = 30) -> None:
        super().__init__(servers, strategy="arima")
        self.traffic_history: List[int] = []
        self.history_window = history_window
        self.high_load_std_multiplier = 0.5
        self.model = None
        self.predicted_traffic: List[float] = []
        self.actual_traffic: List[float] = []
        self.prediction_errors: List[float] = []
        self.current_predicted = 0.0
        self.current_high_load = False
        self.high_load_flags: List[bool] = []
        self.fallback_count = 0
        self.forecast_count = 0

    def update_traffic_history(self, traffic_count: int) -> None:
        self.traffic_history.append(traffic_count)
        if len(self.traffic_history) > self.history_window:
            self.traffic_history.pop(0)

        self.train_model()
        predicted = self.predict_traffic()
        self.current_predicted = predicted
        self.predicted_traffic.append(predicted)
        self.actual_traffic.append(float(traffic_count))
        self.prediction_errors.append(predicted - float(traffic_count))

        self.current_high_load = False
        if len(self.traffic_history) >= 2:
            mean_val = float(np.mean(self.traffic_history))
            std_val = float(np.std(self.traffic_history))
            threshold = mean_val + self.high_load_std_multiplier * std_val
            self.current_high_load = predicted > threshold
        self.high_load_flags.append(self.current_high_load)

    def train_model(self) -> None:
        if len(self.traffic_history) < self.history_window:
            return
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = ARIMA(self.traffic_history, order=(1, 1, 0))
                self.model = model.fit()
        except Exception:
            self.model = None

    def predict_traffic(self) -> float:
        if self.model is None:
            if not self.traffic_history:
                self.fallback_count += 1
                return 0.0
            self.fallback_count += 1
            return float(np.mean(self.traffic_history))
        try:
            forecast = self.model.forecast(steps=1)
            self.forecast_count += 1
            return float(forecast[0])
        except Exception:
            if not self.traffic_history:
                self.fallback_count += 1
                return 0.0
            self.fallback_count += 1
            return float(np.mean(self.traffic_history))

    def select_server(self, request: Request) -> Server:
        if self.current_high_load:
            return min(self.servers, key=lambda s: s.active_connections())

        min_active = min(s.active_connections() for s in self.servers)
        candidates = [s for s in self.servers if s.active_connections() <= min_active + 1]
        server = candidates[self.round_robin_index % len(candidates)]
        self.round_robin_index = (self.round_robin_index + 1) % len(candidates)
        return server


@dataclass
class SimulationConfig:
    num_servers: int = 4
    duration: int = 300
    time_step: float = 1.0
    base_rate: float = 5.0
    peak_rate: float = 12.0
    peak_start: int = 100
    peak_end: int = 200
    service_time_mean: float = 1.0
    history_window: int = 30
    rolling_window: int = 10
    seed: Optional[int] = None


@dataclass
class SimulationResult:
    name: str
    response_times: List[float]
    traffic_over_time: List[int]
    avg_response_over_time: List[float]
    server_loads: List[int]
    server_utilization: List[float]
    arima_predicted: List[float]
    arima_actual: List[float]
    prediction_errors: List[float]
    metrics: Dict[str, float]


class SimulationManager:
    def __init__(self, config: SimulationConfig) -> None:
        self.config = config
        self.rng = np.random.default_rng(config.seed)

    def run_all(self) -> Dict[str, SimulationResult]:
        results = {}
        for name in ["Round Robin", "Least Connections", "ARIMA"]:
            results[name] = self._run_strategy(name)
        return results

    def _traffic_rate(self, step: int) -> float:
        if self.config.peak_start <= step < self.config.peak_end:
            return self.config.peak_rate
        return self.config.base_rate

    def _rolling_average(self, interval_response_times: List[List[float]]) -> float:
        window = self.config.rolling_window
        flat: List[float] = []
        for interval in interval_response_times[-window:]:
            flat.extend(interval)
        if not flat:
            return float("nan")
        return float(np.mean(flat))

    def _run_strategy(self, name: str) -> SimulationResult:
        servers = [Server(i) for i in range(self.config.num_servers)]

        if name == "ARIMA":
            balancer: LoadBalancer = ARIMALoadBalancer(servers, history_window=self.config.history_window)
        elif name == "Round Robin":
            balancer = LoadBalancer(servers, strategy="round_robin")
        elif name == "Least Connections":
            balancer = LoadBalancer(servers, strategy="least_connections")
        else:
            raise ValueError(f"Unknown strategy: {name}")

        traffic_over_time: List[int] = []
        interval_response_times: List[List[float]] = []
        avg_response_over_time: List[float] = []

        request_id = 0

        for step in range(self.config.duration):
            current_time = step * self.config.time_step
            rate = self._traffic_rate(step)
            traffic_count = int(self.rng.poisson(rate * self.config.time_step))
            traffic_over_time.append(traffic_count)

            if isinstance(balancer, ARIMALoadBalancer):
                balancer.update_traffic_history(traffic_count)

            for _ in range(traffic_count):
                request_id += 1
                request = Request(request_id=request_id, arrival_time=current_time)
                server = balancer.select_server(request)
                server.assign_request(request)

            completed_requests: List[Request] = []
            for server in servers:
                completed_requests.extend(
                    server.update(self.config.time_step, current_time + self.config.time_step, self.config.service_time_mean)
                )

            for request in completed_requests:
                balancer.record_completion(request)

            interval_times = [r.response_time for r in completed_requests if r.response_time is not None]
            interval_response_times.append(interval_times)
            avg_response_over_time.append(self._rolling_average(interval_response_times))

        server_loads = [balancer.requests_per_server[s.server_id] for s in servers]
        total_time = self.config.duration * self.config.time_step
        server_utilization = [s.busy_time / total_time for s in servers]

        response_times = balancer.response_times
        metrics = self._compute_metrics(response_times, server_loads)
        if isinstance(balancer, ARIMALoadBalancer):
            total_preds = balancer.fallback_count + balancer.forecast_count
            if total_preds <= 0:
                metrics["arima_fallback_ratio"] = 1.0
            else:
                metrics["arima_fallback_ratio"] = balancer.fallback_count / total_preds
            if balancer.high_load_flags:
                metrics["arima_high_load_ratio"] = sum(balancer.high_load_flags) / len(balancer.high_load_flags)
            else:
                metrics["arima_high_load_ratio"] = 0.0

        arima_predicted: List[float] = []
        arima_actual: List[float] = []
        prediction_errors: List[float] = []
        if isinstance(balancer, ARIMALoadBalancer):
            arima_predicted = balancer.predicted_traffic
            arima_actual = balancer.actual_traffic
            prediction_errors = balancer.prediction_errors

        return SimulationResult(
            name=name,
            response_times=response_times,
            traffic_over_time=traffic_over_time,
            avg_response_over_time=avg_response_over_time,
            server_loads=server_loads,
            server_utilization=server_utilization,
            arima_predicted=arima_predicted,
            arima_actual=arima_actual,
            prediction_errors=prediction_errors,
            metrics=metrics,
        )

    def _compute_metrics(self, response_times: List[float], server_loads: List[int]) -> Dict[str, float]:
        if response_times:
            avg_response = float(np.mean(response_times))
            peak_response = float(np.max(response_times))
            p95_response = float(np.percentile(response_times, 95))
        else:
            avg_response = 0.0
            peak_response = 0.0
            p95_response = 0.0

        mean_load = float(np.mean(server_loads)) if server_loads else 0.0
        if mean_load <= 0:
            load_imbalance = 0.0
        else:
            load_imbalance = float((max(server_loads) - min(server_loads)) / mean_load)

        return {
            "average_response_time": avg_response,
            "peak_response_time": peak_response,
            "p95_response_time": p95_response,
            "load_imbalance": load_imbalance,
        }
