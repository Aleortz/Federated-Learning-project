"""Servidor local del dashboard y ejecutor de simulaciones CenFL."""
import argparse
import csv
import json
import os
import re
import threading
import time
import uuid
import webbrowser
from datetime import datetime
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

from common import data
from common.fl_config import FLConfig
from common.simulacion import simular
from worker_node.fl_worker import SimulacionCaida

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DASHBOARD_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results"
MAX_REQUEST_BYTES = 16_384

CONFIG_FIELDS = {
    "n_clients",
    "rounds",
    "min_clients",
    "local_epochs",
    "batch_size",
    "lr",
    "l2",
    "seed",
    "val_frac",
    "test_frac",
    "scheme",
    "alpha",
    "min_partition_size",
    "min_js",
    "round_timeout",
    "connect_timeout",
    "round_retries",
    "retry_interval",
    "reconnect_interval",
    "round_delay",
}
INTEGER_FIELDS = {
    "n_clients",
    "rounds",
    "min_clients",
    "local_epochs",
    "batch_size",
    "seed",
    "min_partition_size",
    "round_retries",
}
REQUEST_FIELDS = CONFIG_FIELDS | {"dataset", "method", "policy", "execution_mode"}
WORKER_PATTERN = re.compile(r"WORKER_[1-9][0-9]*\Z")
RECONNECT_OBSERVATION_MARGIN_S = 0.5

_RUN_LOCK = threading.RLock()
_RUN = {
    "id": None,
    "status": "idle",
    "error": None,
    "started_at": None,
    "finished_at": None,
    "config": None,
    "summary": None,
}


class RequestError(ValueError):
    """Un parámetro de la petición no cumple el contrato del ejecutor local."""


def _validate_drop(drop, config):
    if drop is None:
        return None
    if not isinstance(drop, dict):
        raise RequestError("La desconexión simulada debe ser un objeto JSON.")
    if set(drop) != {"worker", "round", "seconds"}:
        raise RequestError("La desconexión necesita worker, round y seconds.")

    worker = drop["worker"]
    round_number = drop["round"]
    seconds = drop["seconds"]
    if not isinstance(worker, str) or not WORKER_PATTERN.fullmatch(worker):
        raise RequestError("ID de peer inválido.")
    if int(worker.rsplit("_", 1)[1]) > config.n_clients:
        raise RequestError("El peer seleccionado no está en esta ejecución.")
    if isinstance(round_number, bool) or not isinstance(round_number, int):
        raise RequestError("La ronda de desconexión debe ser un entero.")
    if not 1 <= round_number <= config.rounds:
        raise RequestError("La ronda de desconexión debe estar dentro de las rondas configuradas.")
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)):
        raise RequestError("La duración de la desconexión debe ser numérica.")
    if not 0.5 <= seconds <= 3600:
        raise RequestError("La duración debe estar entre 0.5 y 3600 segundos.")
    return worker, SimulacionCaida(round_number, "offline", float(seconds))


def parse_run_request(request):
    """Valida la petición y devuelve la configuración CenFL y la caída opcional."""
    if not isinstance(request, dict):
        raise RequestError("La petición debe ser un objeto JSON.")
    if set(request) - {"config", "drop"}:
        raise RequestError("La petición incluye campos no reconocidos.")

    raw_config = request.get("config")
    if not isinstance(raw_config, dict):
        raise RequestError("Falta el objeto config.")
    unknown = set(raw_config) - REQUEST_FIELDS
    if unknown:
        raise RequestError(f"Campos no reconocidos para CenFL: {sorted(unknown)}.")
    for field in ("dataset", "method", "policy", "execution_mode"):
        if field not in raw_config:
            raise RequestError(f"Falta el campo {field}.")
    if raw_config["dataset"] != "adult":
        raise RequestError("El CenFL ejecutable usa Adult; los otros datasets pertenecen al diseño pendiente.")
    if raw_config["method"] != "fedavg":
        raise RequestError("El CenFL actual solo implementa FedAvg.")
    if raw_config["policy"] != "fixed":
        raise RequestError("El CenFL actual usa coordinador fijo; las políticas de selección aún no están implementadas.")
    if raw_config["execution_mode"] != "simulation":
        raise RequestError("Esta integración ejecuta simulaciones locales, no la demo física.")

    values = {name: raw_config[name] for name in CONFIG_FIELDS if name in raw_config}
    for name in CONFIG_FIELDS - {"scheme"}:
        if name not in values:
            continue
        value = values[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise RequestError(f"El parámetro {name} debe ser numérico.")
        if name in INTEGER_FIELDS and not isinstance(value, int):
            raise RequestError(f"El parámetro {name} debe ser entero.")
    if "scheme" in values and values["scheme"] not in ("iid", "noniid"):
        raise RequestError("scheme debe ser iid o noniid.")

    run_id = f"dashboard_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
    try:
        config = FLConfig(
            **values,
            results_dir=str(RESULTS_DIR),
            run_name=run_id,
            log_level="WARNING",
        ).validar()
    except (TypeError, ValueError) as error:
        raise RequestError(str(error)) from error
    drop = _validate_drop(request.get("drop"), config)
    return run_id, config, drop


def ensure_reconnect_observable(config, drop):
    """Reserva tiempo de simulación para registrar la reconexión antes de cerrar workers."""
    if not drop:
        return config.round_delay
    _, failure = drop
    rounds_left = max(1, config.rounds - failure.en_ronda + 1)
    reconnect_window = failure.segundos + config.reconnect_interval + RECONNECT_OBSERVATION_MARGIN_S
    config.round_delay = max(config.round_delay, reconnect_window / rounds_left)
    return config.round_delay


def _execute(run_id, config, drop):
    try:
        simulations = {drop[0]: drop[1]} if drop else {}
        summary, _ = simular(
            config,
            csv=data.ADULT_CSV,
            simulaciones=simulations,
            reconnect_s=config.reconnect_interval,
            graficos=False,
        )
        status = "aborted" if summary.get("aborted") else "completed"
        with _RUN_LOCK:
            if _RUN["id"] == run_id:
                _RUN.update(
                    status=status,
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                    summary=summary,
                )
    except Exception as error:
        with _RUN_LOCK:
            if _RUN["id"] == run_id:
                _RUN.update(
                    status="failed",
                    finished_at=datetime.now().isoformat(timespec="seconds"),
                    error=f"{type(error).__name__}: {error}",
                )


def start_run(request):
    run_id, config, drop = parse_run_request(request)
    effective_round_delay = ensure_reconnect_observable(config, drop)
    with _RUN_LOCK:
        if _RUN["status"] == "running":
            raise RuntimeError("Ya hay una ejecución en curso.")
        _RUN.update(
            id=run_id,
            status="running",
            error=None,
            started_at=datetime.now().isoformat(timespec="seconds"),
            finished_at=None,
            config=config.as_dict(),
            summary=None,
        )
    thread = threading.Thread(target=_execute, args=(run_id, config, drop), daemon=True, name=run_id)
    thread.start()
    return run_id, effective_round_delay


def _parse_value(value):
    if value in ("", None):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    return int(number) if number.is_integer() else number


def _read_csv(path):
    if not path.is_file():
        return []
    with path.open("r", newline="", encoding="utf-8") as file:
        return [
            {key: _parse_value(value) for key, value in row.items() if key is not None}
            for row in csv.DictReader(file)
            if row
        ]


def _client_states(count, client_rows, events):
    states = {
        f"WORKER_{index}": {
            "id": f"WORKER_{index}",
            "connection": "awaiting",
            "last_round": None,
            "last_round_status": "—",
        }
        for index in range(1, count + 1)
    }
    for row in client_rows:
        client = row.get("client")
        if client in states:
            states[client]["last_round"] = row.get("round")
            states[client]["last_round_status"] = row.get("status") or "—"

    connection_events = {
        "connected": "connected",
        "registered": "connected",
        "partition_confirmed": "ready",
        "reconnected": "reconnected",
        "synced": "ready",
        "disconnected": "disconnected",
    }
    for event in events:
        client = event.get("client")
        connection = connection_events.get(event.get("event"))
        if client in states and connection:
            states[client]["connection"] = connection
    return list(states.values())


def snapshot():
    with _RUN_LOCK:
        run = dict(_RUN)

    metrics = []
    client_rows = []
    events = []
    read_error = None
    if run["id"]:
        out_dir = RESULTS_DIR / run["id"]
        try:
            metrics = _read_csv(out_dir / "global_metrics.csv")
            client_rows = _read_csv(out_dir / "client_metrics.csv")
            events = _read_csv(out_dir / "events.csv")
        except (OSError, csv.Error, UnicodeError) as error:
            read_error = f"No se pudieron leer los resultados en curso: {error}"

    config = run["config"] or {}
    clients = _client_states(config.get("n_clients", 0), client_rows, events)
    current_round = max(
        [
            row.get("round") or 0
            for row in metrics + events
            if isinstance(row.get("round"), (int, float))
        ],
        default=0,
    )
    rounds_completed = sum(1 for row in metrics if row.get("aggregated") == 1)
    rounds_attempted = len(metrics)
    active_clients = sum(1 for client in clients if client["connection"] in ("connected", "ready", "reconnected"))
    return {
        "run": {
            "id": run["id"],
            "status": run["status"],
            "error": run["error"],
            "started_at": run["started_at"],
            "finished_at": run["finished_at"],
            "current_round": current_round,
            "rounds_completed": rounds_completed,
            "rounds_attempted": rounds_attempted,
            "rounds_total": config.get("rounds", 0),
            "active_clients": active_clients,
            "clients_total": config.get("n_clients", 0),
            "summary": run["summary"],
        },
        "metrics": metrics[-250:],
        "clients": clients,
        "events": events[-100:],
        "data_error": read_error,
    }


class DashboardHandler(SimpleHTTPRequestHandler):
    server_version = "SFLDashboard/1.0"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DASHBOARD_DIR), **kwargs)

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if urlsplit(self.path).path == "/api/status":
            self._send_json(200, snapshot())
            return
        if urlsplit(self.path).path.startswith("/api/"):
            self._send_json(404, {"error": "Ruta API no encontrada."})
            return
        super().do_GET()

    def do_POST(self):
        if urlsplit(self.path).path != "/api/runs":
            self._send_json(404, {"error": "Ruta API no encontrada."})
            return
        if not self._is_local_request():
            self._send_json(403, {"error": "Solo se aceptan solicitudes del dashboard local."})
            return
        if self.headers.get_content_type() != "application/json":
            self._send_json(415, {"error": "Se requiere Content-Type: application/json."})
            return
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self._send_json(400, {"error": "Content-Length inválido."})
            return
        if size < 1 or size > MAX_REQUEST_BYTES:
            self._send_json(413, {"error": "La solicitud debe tener entre 1 y 16384 bytes."})
            return
        try:
            request = json.loads(self.rfile.read(size).decode("utf-8"))
            run_id, effective_round_delay = start_run(request)
        except (UnicodeDecodeError, json.JSONDecodeError, RequestError) as error:
            self._send_json(400, {"error": str(error)})
            return
        except RuntimeError as error:
            self._send_json(409, {"error": str(error)})
            return
        self._send_json(202, {
            "run_id": run_id,
            "status": "running",
            "round_delay_effective": effective_round_delay,
        })

    def _is_local_request(self):
        host = self.headers.get("Host", "").split(":")[0].lower()
        if host not in ("127.0.0.1", "localhost"):
            return False
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        port = self.server.server_port
        return origin in (f"http://127.0.0.1:{port}", f"http://localhost:{port}")

    def _send_json(self, status, value):
        body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="no abrir el navegador automáticamente")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("--port debe estar entre 1 y 65535")

    server = ThreadingHTTPServer(("127.0.0.1", args.port), DashboardHandler)
    address = f"http://127.0.0.1:{server.server_port}/"
    print(f"Dashboard SFL: {address}")
    print("Solo accesible desde este equipo. Presiona Ctrl+C para detener el servidor.")
    if not args.no_browser:
        webbrowser.open(address)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServidor del dashboard detenido.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
