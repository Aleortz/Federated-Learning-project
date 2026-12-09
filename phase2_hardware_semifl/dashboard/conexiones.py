"""
Lo que conecta el dashboard con el resto del proyecto, ademas de la simulacion:

  - PROCESOS reales lanzados desde el panel (subprocess, con su log):
      orquestador  python -m master_edge.run_orquestador ...   (PC de Bryan, demo fisica)
      peer         python -m worker_node.run_peer ...          (cada PC de la demo fisica)
      baseline     python -m scripts.baseline_tradicional ...  (aprendizaje tradicional)
      grilla       python -m scripts.grilla ...                (experimentos)
      politicas    python -m scripts.sim_politicas             (comparacion sintetica de politicas)
    Solo se lanzan modulos de esta lista, con argumentos validados (nunca una linea de comandos libre).

  - RESULTADOS guardados: particion por peer, comparacion de ejecuciones, linea base, grilla
    y descarga de archivos de una ejecucion (CSV, summary, modelo final).
"""
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

from common import datasets
from common import fl_config as flc

DASHBOARD_DIR = Path(__file__).resolve().parent
PROJECT_DIR = DASHBOARD_DIR.parent
LOG_DIR_NAME = "_dashboard_logs"

ID_PATTERN = re.compile(r"[A-Za-z0-9_]{1,19}\Z")                  # igual que el canal seguro
HOST_PATTERN = re.compile(r"[A-Za-z0-9.\-:]{1,64}\Z")
RUN_PATTERN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}\Z")
DESCARGABLES = {
    "summary.json", "config.json", "global_metrics.csv", "client_metrics.csv", "events.csv", "policy_trace.csv",
    "comm_bytes.csv", "partition_statistics.csv", "checkpoints/latest.npz", "checkpoints/policy_state.json",
}
MODULOS = {
    "orquestador": "master_edge.run_orquestador",
    "peer": "worker_node.run_peer",
    "baseline": "scripts.baseline_tradicional",
    "grilla": "scripts.grilla",
    "politicas": "scripts.sim_politicas",
}
# campos de FLConfig que el panel puede pasar al orquestador real
ORQ_FIELDS = {
    "n_clients", "rounds", "min_clients", "local_epochs", "batch_size", "lr", "l2", "seed", "val_frac", "test_frac",
    "scheme", "alpha", "min_partition_size", "min_js", "round_timeout", "connect_timeout", "round_retries",
    "retry_interval", "round_delay", "dataset", "method", "policy", "mu", "server_momentum", "server_lr",
    "momentum_handoff", "handoff_timeout", "bandit_c", "bandit_gamma", "reward_beta", "hash_dim", "max_rows",
    "fixed_aggregator",
}

_LOCK = threading.RLock()
_PROCS = {}          # nombre -> {"popen", "kind", "args", "log", "started", "meta"}


class ConexionError(ValueError):
    """Peticion invalida para lanzar un proceso o leer resultados."""


# =====================================================================
#  Procesos
# =====================================================================
def _log_dir(results_dir):
    d = Path(results_dir) / LOG_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _flag(nombre):
    return "--" + nombre.replace("_", "-")


def args_orquestador(config, run_name):
    """Valida la configuracion (FLConfig) y la convierte en flags del orquestador real."""
    if not isinstance(config, dict):
        raise ConexionError("config debe ser un objeto.")
    desconocidos = set(config) - ORQ_FIELDS
    if desconocidos:
        raise ConexionError(f"Campos no reconocidos para el orquestador: {sorted(desconocidos)}.")
    if not isinstance(run_name, str) or not RUN_PATTERN.fullmatch(run_name):
        raise ConexionError("run-name inválido (letras, números, _ . -).")
    try:
        cfg = flc.cargar(**config, run_name=run_name).validar()
    except (TypeError, ValueError) as e:
        raise ConexionError(str(e)) from e
    args = []
    for campo in sorted(config):
        valor = str(getattr(cfg, campo))
        if valor != "":                                  # campos de texto vacios = valor por defecto
            args += [_flag(campo), valor]
    return args + ["--run-name", run_name]


def args_peer(peer):
    if not isinstance(peer, dict):
        raise ConexionError("peer debe ser un objeto.")
    pid, master = peer.get("id"), peer.get("master")
    if not isinstance(pid, str) or not ID_PATTERN.fullmatch(pid):
        raise ConexionError("ID de peer inválido: 1 a 19 letras, números o _ (el de tu clave en keys/).")
    if not isinstance(master, str) or not HOST_PATTERN.fullmatch(master):
        raise ConexionError("IP del orquestador inválida.")
    dataset = peer.get("dataset") or "auto"         # auto: el orquestador le dice que dataset usar
    if dataset != "auto" and dataset not in datasets.NOMBRES:
        raise ConexionError(f"dataset debe ser auto o uno de {datasets.NOMBRES}.")
    args = ["--id", pid, "--master", master, "--dataset", dataset]
    listen = peer.get("listen")
    if listen is not None:
        if isinstance(listen, bool) or not isinstance(listen, int) or not 1 <= listen <= 65535:
            raise ConexionError("Puerto de escucha inválido.")
        args += ["--listen", str(listen)]
    advertise = peer.get("advertise") or ""
    if advertise:
        if not HOST_PATTERN.fullmatch(advertise):
            raise ConexionError("IP anunciada inválida.")
        args += ["--advertise", advertise]
    respaldo = peer.get("respaldo") or ""
    if respaldo:
        args += ["--respaldo", _host_puerto(respaldo, "IP:puerto del orquestador de respaldo")]
        rid = peer.get("respaldo_id")
        if rid:
            if not isinstance(rid, str) or not ID_PATTERN.fullmatch(rid):
                raise ConexionError("ID del respaldo inválido.")
            args += ["--respaldo-id", rid]
    for campo in ("hash_dim", "max_rows", "seed"):
        v = peer.get(campo)
        if v is not None:
            if isinstance(v, bool) or not isinstance(v, int) or v < 0:
                raise ConexionError(f"{campo} debe ser un entero >= 0.")
            args += [_flag(campo), str(v)]
    return args


def _host_puerto(valor, nombre, puerto_defecto=None):
    """'IP:PUERTO' (o 'IP' si hay puerto por defecto) validado."""
    if not isinstance(valor, str):
        raise ConexionError(f"{nombre} inválido.")
    host, sep, puerto = valor.strip().rpartition(":")
    if not sep:
        host, puerto = valor.strip(), puerto_defecto
    if not HOST_PATTERN.fullmatch(host or "") or not str(puerto or "").isdigit() or not 1 <= int(puerto) <= 65535:
        raise ConexionError(f"{nombre} inválido (formato IP:PUERTO).")
    return f"{host}:{int(puerto)}"


RESPALDO_ID = "MASTER2"
RESPALDO_PUERTO = 8082


def args_respaldo(respaldo_de):
    """Flags para que el orquestador arranque como RESPALDO (MASTER2, puerto 8082) del primario."""
    return ["--id", RESPALDO_ID, "--port", str(RESPALDO_PUERTO),
            "--respaldo-de", _host_puerto(respaldo_de, "IP del orquestador principal", 8080)]


def _lista(valor, permitidos, nombre):
    if not isinstance(valor, list) or not valor or any(v not in permitidos for v in valor):
        raise ConexionError(f"{nombre} debe ser una lista con valores de {tuple(permitidos)}.")
    return [str(v) for v in valor]


def _enteros(valor, nombre, minimo=0, maximo=10**9):
    if not isinstance(valor, list) or not valor or any(
            isinstance(v, bool) or not isinstance(v, int) or not minimo <= v <= maximo for v in valor):
        raise ConexionError(f"{nombre} debe ser una lista de enteros entre {minimo} y {maximo}.")
    return [str(v) for v in valor]


def args_experimento(kind, opciones, results_dir):
    opciones = opciones or {}
    if not isinstance(opciones, dict):
        raise ConexionError("opciones debe ser un objeto.")
    if kind == "baseline":
        args = ["--datasets", *_lista(opciones.get("datasets", ["bank", "diabetes", "agnews"]), datasets.NOMBRES, "datasets"),
                "--seeds", *_enteros(opciones.get("seeds", [42]), "seeds")]
        epochs = opciones.get("epochs", 30)
        if isinstance(epochs, bool) or not isinstance(epochs, int) or not 1 <= epochs <= 500:
            raise ConexionError("epochs debe estar entre 1 y 500.")
        return args + ["--epochs", str(epochs), "--out", str(Path(results_dir) / "baseline_tradicional")]
    if kind == "grilla":
        args = ["--datasets", *_lista(opciones.get("datasets", ["bank"]), datasets.NOMBRES, "datasets"),
                "--methods", *_lista(opciones.get("methods", list(flc.METODOS)), flc.METODOS, "methods"),
                "--policies", *_lista(opciones.get("policies", ["rr", "lottery", "bandit"]), flc.POLITICAS, "policies"),
                "--seeds", *_enteros(opciones.get("seeds", [42]), "seeds")]
        rondas = opciones.get("rounds", 30)
        if isinstance(rondas, bool) or not isinstance(rondas, int) or not 1 <= rondas <= 200:
            raise ConexionError("rounds debe estar entre 1 y 200.")
        nombre = opciones.get("out", "grilla")
        if not isinstance(nombre, str) or not RUN_PATTERN.fullmatch(nombre):
            raise ConexionError("Nombre de carpeta de la grilla inválido.")
        return args + ["--rounds", str(rondas), "--out", str(Path(results_dir) / nombre)]
    if kind == "politicas":
        return ["--out", str(Path(results_dir) / "politicas")]
    raise ConexionError(f"Experimento desconocido: {kind}.")


def lanzar(nombre, kind, args, results_dir, meta=None):
    """Lanza `python -m <modulo de kind> <args>` en phase2_hardware_semifl/ con su log."""
    if kind not in MODULOS:
        raise ConexionError(f"Tipo de proceso desconocido: {kind}.")
    with _LOCK:
        actual = _PROCS.get(nombre)
        if actual and actual["popen"].poll() is None:
            raise RuntimeError(f"El proceso «{nombre}» ya está en ejecución.")
        log = _log_dir(results_dir) / f"{nombre}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
        fh = open(log, "w", encoding="utf-8", errors="replace")
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        popen = subprocess.Popen([sys.executable, "-m", MODULOS[kind], *args], cwd=str(PROJECT_DIR),
                                 stdout=fh, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, env=env)
        fh.close()
        _PROCS[nombre] = {"popen": popen, "kind": kind, "args": args, "log": log,
                          "started": datetime.now().isoformat(timespec="seconds"), "meta": meta or {}}
    return nombre


def detener(nombre):
    with _LOCK:
        p = _PROCS.get(nombre)
    if not p or p["popen"].poll() is not None:
        return False
    p["popen"].terminate()
    try:
        p["popen"].wait(timeout=5)
    except subprocess.TimeoutExpired:
        p["popen"].kill()
    return True


def detener_todos():
    for nombre in list(_PROCS):
        detener(nombre)


def _cola(path, lineas=40):
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return [ln.rstrip("\n") for ln in f.readlines()[-lineas:]]
    except OSError:
        return []


def estado_procesos():
    salida = []
    with _LOCK:
        items = list(_PROCS.items())
    for nombre, p in items:
        rc = p["popen"].poll()
        salida.append({
            "name": nombre, "kind": p["kind"], "running": rc is None, "returncode": rc, "started": p["started"],
            "command": "python -m " + MODULOS[p["kind"]] + " " + " ".join(p["args"]),
            "log_tail": _cola(p["log"]), "meta": p["meta"],
        })
    return salida


# =====================================================================
#  Resultados guardados
# =====================================================================
def _num(v):
    if v in ("", None):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return v
    if x != x or x in (float("inf"), float("-inf")):
        return None
    return int(x) if x.is_integer() else x


def leer_csv(path):
    if not Path(path).is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return [{k: _num(v) for k, v in row.items() if k is not None} for row in csv.DictReader(f)]


def leer_json(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def particion(out_dir, events):
    """Histograma de clases y JS de cada peer (partition_statistics.csv + eventos partition_sent)."""
    filas = leer_csv(Path(out_dir) / "partition_statistics.csv")
    if not filas:
        return None
    clases = [k[2:] for k in filas[0] if k.startswith("n_")]
    posicion = {}
    for e in events:
        if e.get("event") == "partition_sent":
            m = re.search(r"posicion (\d+)", str(e.get("detail", "")))
            if m:
                posicion[int(m.group(1))] = e.get("client")
    peers = []
    for i, fila in enumerate(filas):
        peers.append({"id": posicion.get(i) or fila.get("cliente"), "n": fila.get("total"),
                      "hist": [fila.get(f"n_{c}") or 0 for c in clases], "js": fila.get("js_vs_global")})
    return {"classes": clases, "scheme": filas[0].get("scheme"), "peers": peers}


def resumen_ejecucion(out_dir):
    out_dir = Path(out_dir)
    info = leer_json(out_dir / "config.json") or {}
    cfg = info.get("config") or {}
    summary = leer_json(out_dir / "summary.json")
    g = leer_csv(out_dir / "global_metrics.csv")
    return {
        "run": out_dir.name,
        "architecture": "semi" if info.get("architecture") == "semidecentralized" else "cenfl",
        "dataset": cfg.get("dataset", "adult"), "method": cfg.get("method", "fedavg"),
        "policy": cfg.get("policy", "fixed"), "scheme": cfg.get("scheme"), "alpha": cfg.get("alpha"),
        "n_clients": cfg.get("n_clients"), "rounds": cfg.get("rounds"), "finished": summary is not None,
        "summary": summary,
        "series": [{k: r.get(k) for k in ("round", "aggregated", "aggregator", "test_accuracy", "test_f1_macro",
                                           "test_auc_macro", "duration_s", "bytes_data", "reward")} for r in g],
        "has_model": (out_dir / "checkpoints" / "latest.npz").is_file(),
    }


def comparar(results_dir, nombres):
    if not isinstance(nombres, list) or not 1 <= len(nombres) <= 8:
        raise ConexionError("Elige entre 1 y 8 ejecuciones para comparar.")
    salida = []
    for n in nombres:
        if not isinstance(n, str) or not RUN_PATTERN.fullmatch(n) or ".." in n:
            raise ConexionError(f"Nombre de ejecución inválido: {n!r}.")
        d = Path(results_dir) / n
        if not (d / "config.json").is_file():
            raise ConexionError(f"No existe la ejecución {n}.")
        salida.append(resumen_ejecucion(d))
    return salida


def experimentos(results_dir):
    """Linea base tradicional y grillas encontradas en results/."""
    results_dir = Path(results_dir)
    base = leer_csv(results_dir / "baseline_tradicional" / "resumen.csv")
    grillas = []
    if results_dir.is_dir():
        for d in sorted(results_dir.iterdir()):
            if d.is_dir() and (d / "resultados.csv").is_file():
                res = leer_csv(d / "resultados.csv")
                grillas.append({"dir": d.name, "n_runs": len(res), "resumen": leer_csv(d / "resumen.csv"),
                                "plots": sorted(p.name for p in (d / "plots").glob("*.png")) if (d / "plots").is_dir() else []})
    pol = results_dir / "politicas"
    politicas = {"resumen": leer_csv(pol / "resumen.csv"),
                 "plots": sorted(p.name for p in (pol / "plots").glob("*.png")) if (pol / "plots").is_dir() else []}
    base_plots = sorted(p.name for p in (results_dir / "baseline_tradicional" / "plots").glob("*.png")) \
        if (results_dir / "baseline_tradicional" / "plots").is_dir() else []
    return {"baseline": base, "baseline_plots": base_plots, "grids": grillas, "policies": politicas}


def ruta_descarga(results_dir, run, nombre):
    """Ruta de un archivo descargable de results/<run>/ o de una grafica de una grilla (validada)."""
    if not isinstance(run, str) or not RUN_PATTERN.fullmatch(run) or ".." in run:
        raise ConexionError("Ejecución inválida.")
    if nombre not in DESCARGABLES and not re.fullmatch(r"plots/[A-Za-z0-9_.-]+\.png", nombre or ""):
        raise ConexionError("Archivo no descargable.")
    path = (Path(results_dir) / run / nombre).resolve()
    if Path(results_dir).resolve() not in path.parents or not path.is_file():
        raise ConexionError("El archivo no existe.")
    return path


def ip_local():
    """IP de LAN de esta PC (para prellenar la demo fisica)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"
    finally:
        s.close()


def estado_peer(results_dir, peer_id):
    """results/peer_status/<ID>.json que escribe el peer de ESTA PC (config recibida, calidad de sus datos,
    metricas por ronda). {"status": None} si aun no existe."""
    if not isinstance(peer_id, str) or not ID_PATTERN.fullmatch(peer_id):
        return {"status": None, "error": "ID inválido"}
    ruta = Path(results_dir) / "peer_status" / f"{peer_id}.json"
    try:
        return {"status": json.loads(ruta.read_text(encoding="utf-8"))}
    except (OSError, ValueError):
        return {"status": None}


def claves_locales(keydir=None):
    """IDs con clave privada en keys/ y cuantas publicas hay en authorized.txt (sin mostrar claves)."""
    from common import config
    kd = Path(keydir or config.KEYDIR)
    privadas = sorted(p.stem for p in kd.glob("*.key")) if kd.is_dir() else []
    publicas = 0
    if (kd / "authorized.txt").is_file():
        publicas = sum(1 for ln in (kd / "authorized.txt").read_text(encoding="utf-8").splitlines()
                       if "=" in ln and not ln.lstrip().startswith("#"))      # sin la linea de comentario
    return {"private_ids": privadas, "authorized": publicas}
