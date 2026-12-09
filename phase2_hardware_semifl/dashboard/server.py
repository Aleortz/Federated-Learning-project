"""
Servidor local del dashboard: ejecuta y monitorea el FL desde el navegador.

Tres modos (todos locales; el servidor solo escucha en 127.0.0.1):
  - SEMIDESCENTRALIZADO (simulacion): orquestador + N peers como hilos con sockets reales y
    cifrado (scripts/run_semi_local.simular_semi). Dataset, metodo de agregacion, politica de
    seleccion, particion, red heterogenea, degradacion de un peer y caida del agregador.
  - CenFL (simulacion): el coordinador fijo original con Adult y FedAvg, con desconexion de un worker.
  - OBSERVAR una ejecucion real: lee results/<run>/ mientras el orquestador de la demo en las
    5 PCs escribe sus CSV (el dashboard corre en la PC del orquestador).

    python -m dashboard.server            (desde phase2_hardware_semifl/)
"""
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

from common import data, datasets
from common import fl_config as flc
from common.fl_config import FLConfig
from common.simulacion import simular
from dashboard import conexiones as cx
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
    "architecture": None,      # "semi" | "cenfl"
    "mode": None,              # "simulation" | "watch"
    "network": None,           # red simulada: {"bw_mbps": {peer: Mbps}, "degradado", "desde_ronda"}
    "scenario": None,          # opciones de la simulacion semi (heterogeneo, degradar, fallo_agregador)
}

# ---- semidescentralizado ----
SEMI_NUMBER_FIELDS = {
    "n_clients", "rounds", "min_clients", "local_epochs", "batch_size", "lr", "l2", "seed", "val_frac",
    "test_frac", "alpha", "min_partition_size", "min_js", "round_timeout", "connect_timeout", "round_retries",
    "retry_interval", "round_delay", "mu", "server_momentum", "server_lr", "handoff_timeout", "bandit_c",
    "bandit_gamma", "reward_beta", "hash_dim", "max_rows",
}
SEMI_INTEGER_FIELDS = {"n_clients", "rounds", "min_clients", "local_epochs", "batch_size", "seed",
                       "min_partition_size", "round_retries", "hash_dim", "max_rows"}
SEMI_TEXT_FIELDS = {"dataset", "method", "policy", "scheme", "momentum_handoff", "fixed_aggregator"}
SEMI_REQUIRED = {"dataset", "method", "policy", "n_clients", "rounds"}
NETWORK_FIELDS = {"heterogeneo", "bw_min", "bw_max", "degradar", "fallo_agregador"}
MAX_SEMI_PEERS = 12
RUN_NAME_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")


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
    if set(request) - {"config", "drop", "architecture"}:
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


def _begin(run_id, config_dict, architecture, mode, scenario=None):
    with _RUN_LOCK:
        if _RUN["status"] in ("running", "watching"):
            raise RuntimeError("Ya hay una ejecución en curso.")
        _RUN.update(
            id=run_id,
            status="watching" if mode == "watch" else "running",
            error=None,
            started_at=datetime.now().isoformat(timespec="seconds"),
            finished_at=None,
            config=config_dict,
            summary=None,
            architecture=architecture,
            mode=mode,
            network=None,
            scenario=scenario,
        )


def start_run(request):
    """Lanza una simulacion. Devuelve (run_id, pausa efectiva entre rondas)."""
    if isinstance(request, dict) and request.get("architecture") == "semi":
        run_id, config, network = parse_semi_request(request)
        _begin(run_id, config.as_dict(), "semi", "simulation", network)
        threading.Thread(target=_execute_semi, args=(run_id, config, network), daemon=True, name=run_id).start()
        return run_id, config.round_delay
    run_id, config, drop = parse_run_request(request)
    effective_round_delay = ensure_reconnect_observable(config, drop)
    _begin(run_id, config.as_dict(), "cenfl", "simulation")
    thread = threading.Thread(target=_execute, args=(run_id, config, drop), daemon=True, name=run_id)
    thread.start()
    return run_id, effective_round_delay


# =====================================================================
#  Semidescentralizado: validacion y ejecucion
# =====================================================================
def _numero(name, value, integer=False, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RequestError(f"El parámetro {name} debe ser numérico.")
    if integer and not float(value).is_integer():
        raise RequestError(f"El parámetro {name} debe ser entero.")
    return int(value) if integer else float(value)


def parse_semi_request(request):
    """Valida una peticion del FL semidescentralizado. Devuelve (run_id, FLConfig, escenario de red)."""
    if set(request) - {"architecture", "config", "network"}:
        raise RequestError("La petición incluye campos no reconocidos.")
    raw = request.get("config")
    if not isinstance(raw, dict):
        raise RequestError("Falta el objeto config.")
    unknown = set(raw) - SEMI_NUMBER_FIELDS - SEMI_TEXT_FIELDS
    if unknown:
        raise RequestError(f"Campos no reconocidos para el semidescentralizado: {sorted(unknown)}.")
    faltan = SEMI_REQUIRED - set(raw)
    if faltan:
        raise RequestError(f"Faltan campos: {sorted(faltan)}.")
    values = {}
    for name, value in raw.items():
        if name in SEMI_TEXT_FIELDS:
            if not isinstance(value, str):
                raise RequestError(f"El parámetro {name} debe ser texto.")
            values[name] = value
        else:
            values[name] = _numero(name, value, name in SEMI_INTEGER_FIELDS)
    if not 2 <= values["n_clients"] <= MAX_SEMI_PEERS:
        raise RequestError(f"La simulación admite entre 2 y {MAX_SEMI_PEERS} peers.")
    if not 1 <= values["rounds"] <= 200:
        raise RequestError("Las rondas deben estar entre 1 y 200.")

    net = request.get("network") or {}
    if not isinstance(net, dict) or set(net) - NETWORK_FIELDS:
        raise RequestError("network solo admite heterogeneo, bw_min, bw_max, degradar y fallo_agregador.")
    heterogeneo = net.get("heterogeneo", False)
    if not isinstance(heterogeneo, bool):
        raise RequestError("heterogeneo debe ser verdadero o falso.")
    bw_min = _numero("bw_min", net.get("bw_min", 0.1))
    bw_max = _numero("bw_max", net.get("bw_max", 10.0))
    if not 0.01 <= bw_min <= bw_max <= 10000:
        raise RequestError("El ancho de banda debe cumplir 0.01 <= mínimo <= máximo <= 10000 Mbps.")
    degradar = _numero("degradar", net.get("degradar"), integer=True, allow_none=True)
    fallo = _numero("fallo_agregador", net.get("fallo_agregador"), integer=True, allow_none=True)
    for nombre, ronda in (("degradar", degradar), ("fallo_agregador", fallo)):
        if ronda is not None and not 1 <= ronda <= values["rounds"]:
            raise RequestError(f"La ronda de {nombre} debe estar dentro de las rondas configuradas.")
    if degradar is not None and not heterogeneo:
        raise RequestError("Degradar un peer requiere la red heterogénea.")

    run_id = f"dashboard_semi_{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    try:
        config = flc.cargar(**values, results_dir=str(RESULTS_DIR), run_name=run_id, log_level="WARNING",
                            partition_timeout=60.0).validar()
    except (TypeError, ValueError) as error:
        raise RequestError(str(error)) from error
    if fallo is not None and config.round_retries < 1:
        raise RequestError("Para simular la caída del agregador se necesita al menos 1 reintento de ronda.")
    network = {"heterogeneo": heterogeneo, "bw_min": bw_min, "bw_max": bw_max, "degradar": degradar,
               "fallo_agregador": fallo}
    return run_id, config, network


def _execute_semi(run_id, config, network):
    from scripts.run_semi_local import simular_semi           # importa la malla solo si se usa

    def al_preparar(red):
        with _RUN_LOCK:
            if _RUN["id"] == run_id:
                _RUN["network"] = red

    try:
        summary, _, _ = simular_semi(
            config,
            heterogeneo=network["heterogeneo"],
            degradar=network["degradar"],
            fallo_agregador=network["fallo_agregador"],
            graficos=False,
            bw_rango=(network["bw_min"], network["bw_max"]),
            al_preparar=al_preparar,
        )
        status = "aborted" if summary.get("aborted") else "completed"
        with _RUN_LOCK:
            if _RUN["id"] == run_id:
                _RUN.update(status=status, finished_at=datetime.now().isoformat(timespec="seconds"), summary=summary)
    except Exception as error:
        with _RUN_LOCK:
            if _RUN["id"] == run_id:
                _RUN.update(status="failed", finished_at=datetime.now().isoformat(timespec="seconds"),
                            error=f"{type(error).__name__}: {error}")


# =====================================================================
#  Observar una ejecucion real (demo en las 5 PCs)
# =====================================================================
def _leer_json(path):
    try:
        with path.open("r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def list_results(limit=30):
    """Ejecuciones en results/ con config.json, de la mas reciente a la mas antigua."""
    salida = []
    if not RESULTS_DIR.is_dir():
        return salida
    for d in RESULTS_DIR.iterdir():
        cfg_path = d / "config.json"
        if not d.is_dir() or d.name.startswith("_") or not cfg_path.is_file():
            continue
        info = _leer_json(cfg_path) or {}
        cfg = info.get("config", {})
        salida.append({
            "run": d.name,
            "architecture": info.get("architecture", "cenfl"),
            "dataset": cfg.get("dataset", "adult"),
            "method": cfg.get("method", "fedavg"),
            "policy": cfg.get("policy"),
            "finished": (d / "summary.json").is_file(),
            "mtime": cfg_path.stat().st_mtime,
        })
    salida.sort(key=lambda x: x["mtime"], reverse=True)
    return salida[:limit]


def watch_run(request):
    """Monitorea results/<run>/ (lo escribe el orquestador real o una ejecucion por consola)."""
    if not isinstance(request, dict) or set(request) != {"run"}:
        raise RequestError("La petición debe ser {\"run\": \"<nombre de la ejecución>\"}.")
    name = request["run"]
    if not isinstance(name, str) or not RUN_NAME_PATTERN.fullmatch(name) or ".." in name:
        raise RequestError("Nombre de ejecución inválido (letras, números, _ . -).")
    info = _leer_json(RESULTS_DIR / name / "config.json")
    config = (info or {}).get("config") or {}
    architecture = "semi" if (info or {}).get("architecture") == "semidecentralized" else (
        "cenfl" if info else "semi")
    _begin(name, config, architecture, "watch")
    return name


def _refresh_watch():
    """En modo observacion: carga config.json cuando aparece y marca el fin cuando existe summary.json."""
    with _RUN_LOCK:
        if _RUN["mode"] != "watch" or _RUN["status"] != "watching":
            return
        out_dir = RESULTS_DIR / _RUN["id"]
        if not _RUN["config"]:
            info = _leer_json(out_dir / "config.json")
            if info:
                _RUN["config"] = info.get("config") or {}
                if info.get("architecture") != "semidecentralized":
                    _RUN["architecture"] = "cenfl"
        summary = _leer_json(out_dir / "summary.json") if (out_dir / "summary.json").is_file() else None
        if summary:
            _RUN.update(status="aborted" if summary.get("aborted") else "completed", summary=summary,
                        finished_at=datetime.now().isoformat(timespec="seconds"))


def stop_watch():
    with _RUN_LOCK:
        if _RUN["mode"] == "watch" and _RUN["status"] == "watching":
            _RUN.update(status="completed", finished_at=datetime.now().isoformat(timespec="seconds"))
            return True
    return False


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


def _json_cell(value):
    if isinstance(value, str) and value[:1] in "{[":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _semi_peers(config, metrics, client_rows, events, trace, network):
    """Estado de cada peer del semidescentralizado (IDs reales: en la demo fisica son los de cada PC)."""
    ids = []

    def agregar(pid):
        if pid and pid != "MASTER" and pid not in ids:
            ids.append(pid)

    for e in events:
        if e.get("event") in ("registered", "reconnected", "late_join", "partition_sent", "partition_confirmed"):
            agregar(e.get("client"))
    for row in client_rows:
        agregar(row.get("client"))
    bw = (network or {}).get("bw_mbps") or {}
    if not ids:
        for pid in sorted(bw) or [f"PEER_{i}" for i in range(1, int(config.get("n_clients") or 0) + 1)]:
            agregar(pid)

    estados = {pid: {"id": pid, "connection": "awaiting", "last_round": None, "last_round_status": "—",
                     "unreachable": False, "times_aggregator": 0, "is_aggregator": False, "is_holder": False,
                     "bw_mbps": bw.get(pid), "rtt_ms": None, "degraded": False, "mean_reward": None, "n_eff": None,
                     "ucb": None}
               for pid in ids}
    # RTT medio hacia cada peer, del probe de conectividad (util en la demo fisica, sin red simulada)
    probes = [e for e in events if e.get("event") == "probe_done" and "rtt_s=" in str(e.get("detail", ""))]
    if probes:
        try:
            rtts = json.loads(str(probes[-1]["detail"]).split("rtt_s=", 1)[1])
            for pid in estados:
                vals = [v[pid] for v in rtts.values() if isinstance(v, dict) and isinstance(v.get(pid), (int, float))]
                if vals:
                    estados[pid]["rtt_ms"] = 1000.0 * sum(vals) / len(vals)
        except (ValueError, IndexError):
            pass
    conexion = {"registered": "connected", "reconnected": "reconnected", "partition_confirmed": "ready",
                "disconnected": "disconnected"}
    for e in events:
        pid = e.get("client")
        if pid in estados:
            if e.get("event") in conexion:
                estados[pid]["connection"] = conexion[e["event"]]
            if e.get("event") == "peer_unreachable":
                estados[pid]["unreachable"] = True
    for row in client_rows:
        pid = row.get("client")
        if pid in estados:
            estados[pid]["last_round"] = row.get("round")
            estados[pid]["last_round_status"] = row.get("status") or "—"
    for row in metrics:
        pid = row.get("aggregator")
        if pid in estados:
            estados[pid]["times_aggregator"] += 1
    # agregador en curso: el ultimo aggregator_selected (puede ir por delante de global_metrics)
    seleccion = [e for e in events if e.get("event") == "aggregator_selected"]
    actual = seleccion[-1].get("client") if seleccion else (metrics[-1].get("aggregator") if metrics else None)
    if actual in estados:
        estados[actual]["is_aggregator"] = True
    if config.get("method") == "fedavgm":
        ok = [row for row in metrics if row.get("aggregated") == 1]
        if ok and ok[-1].get("aggregator") in estados:
            estados[ok[-1]["aggregator"]]["is_holder"] = True
    degradado, desde = (network or {}).get("degradado"), (network or {}).get("desde_ronda")
    ronda_actual = max([r.get("round") or 0 for r in metrics] or [0])
    if degradado in estados and desde and ronda_actual >= desde:
        estados[degradado]["degraded"] = True
    if trace:
        ultimo = trace[-1]
        for campo, clave in (("media", "mean_reward"), ("N", "n_eff"), ("ucb", "ucb")):
            valores = ultimo.get(campo)
            if isinstance(valores, dict):
                for pid, v in valores.items():
                    if pid in estados:
                        estados[pid][clave] = v
    return list(estados.values())


def _comm_totals(metrics):
    tot = {}
    for campo in ("bytes_update", "bytes_global", "bytes_handshake", "bytes_handoff", "bytes_data", "bytes_control"):
        tot[campo] = int(sum(row.get(campo) or 0 for row in metrics if isinstance(row.get(campo), (int, float))))
    tot["aggregator_changes"] = int(sum(row.get("aggregator_changed") or 0 for row in metrics
                                        if isinstance(row.get("aggregator_changed"), (int, float))))
    tot["handoffs"] = {}
    for row in metrics:
        h = row.get("handoff")
        if h:
            tot["handoffs"][h] = tot["handoffs"].get(h, 0) + 1
    tot["total_reward"] = float(sum(row.get("reward") or 0 for row in metrics
                                    if isinstance(row.get("reward"), (int, float))))
    return tot


def snapshot():
    _refresh_watch()
    with _RUN_LOCK:
        run = dict(_RUN)

    metrics = []
    client_rows = []
    events = []
    trace = []
    read_error = None
    if run["id"]:
        out_dir = RESULTS_DIR / run["id"]
        try:
            metrics = _read_csv(out_dir / "global_metrics.csv")
            client_rows = _read_csv(out_dir / "client_metrics.csv")
            events = _read_csv(out_dir / "events.csv")
            if run["architecture"] == "semi":
                trace = [{k: _json_cell(v) for k, v in row.items()} for row in _read_csv(out_dir / "policy_trace.csv")]
        except (OSError, csv.Error, UnicodeError) as error:
            read_error = f"No se pudieron leer los resultados en curso: {error}"

    config = run["config"] or {}
    semi = run["architecture"] == "semi"
    if semi:
        clients = _semi_peers(config, metrics, client_rows, events, trace, run["network"])
    else:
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
    seleccion = [e for e in events if e.get("event") == "aggregator_selected"]
    return {
        "run": {
            "id": run["id"],
            "status": run["status"],
            "error": run["error"],
            "started_at": run["started_at"],
            "finished_at": run["finished_at"],
            "architecture": run["architecture"],
            "mode": run["mode"],
            "dataset": config.get("dataset", "adult"),
            "method": config.get("method", "fedavg"),
            "policy": config.get("policy", "fixed"),
            "scheme": config.get("scheme"),
            "alpha": config.get("alpha"),
            "current_round": current_round,
            "current_aggregator": seleccion[-1].get("client") if seleccion else None,
            "rounds_completed": rounds_completed,
            "rounds_attempted": rounds_attempted,
            "rounds_total": config.get("rounds", 0),
            "active_clients": active_clients,
            "clients_total": config.get("n_clients", 0),
            "summary": run["summary"],
            "scenario": run["scenario"],
        },
        "metrics": metrics[-250:],
        "clients": clients,
        "events": events[-100:],
        "trace": trace[-250:],
        "network": run["network"],
        "comm": _comm_totals(metrics) if semi else None,
        "partition": cx.particion(RESULTS_DIR / run["id"], events) if run["id"] else None,
        "has_model": bool(run["id"]) and (RESULTS_DIR / run["id"] / "checkpoints" / "latest.npz").is_file(),
        "processes": cx.estado_procesos(),
        "data_error": read_error,
    }


def _sin_nan(value):
    """JSON estricto: NaN/inf (p. ej. AUC sin una de las clases) pasan a null."""
    if isinstance(value, float) and (value != value or value in (float("inf"), float("-inf"))):
        return None
    if isinstance(value, dict):
        return {k: _sin_nan(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sin_nan(v) for v in value]
    return value


def start_process(request):
    """
    Lanza un proceso real desde el panel:
      {"kind": "orquestador", "config": {...FLConfig...}, "run_name": "demo_revision",
       "peer": {"id": "BRYAN", "listen": 8081, "advertise": "<IP>", "respaldo": "<IP_R>:8082"}}
                                    (peer opcional: el de la PC del orquestador)
      {"kind": "orquestador", ..., "respaldo_de": "<IP_PRINCIPAL>:8080",
       "peer": {"id": "Erick", "master": "<IP_PRINCIPAL>", "advertise": "<IP>", "listen": 8080}}
                                    (orquestador de RESPALDO MASTER2 en el 8082 + su peer)
      {"kind": "peer", "peer": {"id": "Erick", "master": "<IP>", "dataset": "bank", "advertise": "<IP>",
                                "respaldo": "<IP_R>:8082"}}
      {"kind": "baseline" | "grilla" | "politicas", "options": {...}}
    """
    if not isinstance(request, dict) or request.get("kind") not in cx.MODULOS:
        raise RequestError(f"kind debe ser uno de {sorted(cx.MODULOS)}.")
    kind = request["kind"]
    lanzados = []
    if kind == "orquestador":
        run_name = request.get("run_name")
        args = cx.args_orquestador(request.get("config"), run_name)
        respaldo_de = request.get("respaldo_de")
        if respaldo_de:
            args += cx.args_respaldo(respaldo_de)
        peer = request.get("peer")
        peer_args = None
        if peer:
            if not isinstance(peer, dict):
                raise RequestError("peer debe ser un objeto.")
            cfg_req = request.get("config") or {}
            # el peer de la PC del orquestador habla con el orquestador local; el de la PC del
            # respaldo, con el principal (el respaldo esta inactivo hasta que este caiga)
            master = peer.get("master") if respaldo_de else (peer.get("advertise") or "127.0.0.1")
            extra = {k: cfg_req[k] for k in ("seed", "hash_dim", "max_rows") if cfg_req.get(k) is not None}
            peer_args = cx.args_peer({**peer, **extra, "master": master, "dataset": cfg_req.get("dataset", "adult"),
                                      "listen": peer.get("listen", 8080 if respaldo_de else 8081)})
        with _RUN_LOCK:
            if _RUN["status"] in ("running", "watching"):
                raise RuntimeError("Ya hay una ejecución en curso en el panel: detenla antes de lanzar el orquestador.")
        lanzados.append(cx.lanzar("orquestador", "orquestador", args, RESULTS_DIR,
                                  {"run_name": run_name, "backup": bool(respaldo_de)}))
        if peer_args:
            time.sleep(1.0)                                       # que el orquestador ya escuche
            lanzados.append(cx.lanzar(f"peer_{peer['id']}", "peer", peer_args, RESULTS_DIR, {"id": peer["id"]}))
        watch_run({"run": run_name})                              # el monitor sigue la ejecucion real
    elif kind == "peer":
        args = cx.args_peer(request.get("peer"))
        pid = request["peer"]["id"]
        lanzados.append(cx.lanzar(f"peer_{pid}", "peer", args, RESULTS_DIR, {"id": pid}))
    else:
        args = cx.args_experimento(kind, request.get("options"), RESULTS_DIR)
        lanzados.append(cx.lanzar(kind, kind, args, RESULTS_DIR))
    return {"started": lanzados}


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
        ruta = urlsplit(self.path).path
        if ruta == "/api/results":
            self._send_json(200, {"results": list_results()})
            return
        if ruta == "/api/experiments":
            self._send_json(200, cx.experimentos(RESULTS_DIR))
            return
        if ruta == "/api/peer_status":
            from urllib.parse import parse_qs
            pid = (parse_qs(urlsplit(self.path).query).get("id") or [""])[0]
            self._send_json(200, cx.estado_peer(RESULTS_DIR, pid))
            return
        if ruta == "/api/environment":
            self._send_json(200, {"ip": cx.ip_local(), "keys": cx.claves_locales(),
                                  "datasets": {n: os.path.exists(datasets.ruta_por_defecto(n)) for n in datasets.NOMBRES}})
            return
        if ruta == "/api/download":
            self._download()
            return
        if urlsplit(self.path).path.startswith("/api/"):
            self._send_json(404, {"error": "Ruta API no encontrada."})
            return
        super().do_GET()

    def do_POST(self):
        ruta = urlsplit(self.path).path
        if ruta not in ("/api/runs", "/api/watch", "/api/watch/stop", "/api/compare", "/api/process/start",
                        "/api/process/stop"):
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
            if ruta == "/api/watch":
                self._send_json(202, {"run_id": watch_run(request), "status": "watching"})
                return
            if ruta == "/api/watch/stop":
                self._send_json(200, {"stopped": stop_watch()})
                return
            if ruta == "/api/compare":
                if not isinstance(request, dict):
                    raise RequestError("La petición debe ser un objeto JSON.")
                self._send_json(200, {"runs": cx.comparar(RESULTS_DIR, request.get("runs"))})
                return
            if ruta == "/api/process/start":
                self._send_json(202, start_process(request))
                return
            if ruta == "/api/process/stop":
                if not isinstance(request, dict) or not isinstance(request.get("name"), str):
                    raise RequestError("Indica el proceso a detener.")
                self._send_json(200, {"stopped": cx.detener(request["name"])})
                return
            run_id, effective_round_delay = start_run(request)
        except (UnicodeDecodeError, json.JSONDecodeError, RequestError, cx.ConexionError) as error:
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

    def _download(self):
        from urllib.parse import parse_qs
        q = parse_qs(urlsplit(self.path).query)
        try:
            path = cx.ruta_descarga(RESULTS_DIR, (q.get("run") or [""])[0], (q.get("file") or [""])[0])
        except cx.ConexionError as error:
            self._send_json(404, {"error": str(error)})
            return
        body = path.read_bytes()
        tipo = {".png": "image/png", ".json": "application/json", ".csv": "text/csv; charset=utf-8"}.get(
            path.suffix, "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", tipo)
        self.send_header("Content-Length", str(len(body)))
        if path.suffix != ".png":
            self.send_header("Content-Disposition", f'attachment; filename="{path.name}"')
        self.end_headers()
        self.wfile.write(body)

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
        body = json.dumps(_sin_nan(value), ensure_ascii=False, allow_nan=False).encode("utf-8")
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
        cx.detener_todos()                         # no dejar orquestadores/peers huerfanos
        server.server_close()


if __name__ == "__main__":
    main()
