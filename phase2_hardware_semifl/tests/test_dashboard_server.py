import os

from common import datasets
import pytest

from dashboard.server import RequestError, ensure_reconnect_observable, parse_run_request


def cenfl_request(**overrides):
    config = {
        "dataset": "adult",
        "method": "fedavg",
        "policy": "fixed",
        "execution_mode": "simulation",
        "n_clients": 4,
        "rounds": 4,
        "min_clients": 2,
        "local_epochs": 1,
        "batch_size": 64,
        "lr": 0.1,
        "l2": 1e-4,
        "seed": 42,
        "val_frac": 0.1,
        "test_frac": 0.2,
        "scheme": "iid",
        "alpha": 0.3,
        "min_partition_size": 200,
        "min_js": 0.0,
        "round_timeout": 5.0,
        "connect_timeout": 30.0,
        "round_retries": 1,
        "retry_interval": 0.1,
        "reconnect_interval": 0.5,
        "round_delay": 0.0,
    }
    config.update(overrides)
    return {"config": config}


def test_accepts_cenfl_run_with_simulated_disconnect():
    request = cenfl_request()
    request["drop"] = {"worker": "WORKER_3", "round": 2, "seconds": 1.5}

    run_id, config, drop = parse_run_request(request)

    assert run_id.startswith("dashboard_")
    assert config.scheme == "iid"
    assert config.n_clients == 4
    assert drop[0] == "WORKER_3"
    assert drop[1].modo == "offline"
    assert drop[1].en_ronda == 2
    assert drop[1].segundos == 1.5


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("dataset", "bank", "usa Adult"),
        ("method", "fedprox", "solo implementa FedAvg"),
        ("policy", "bandit", "coordinador fijo"),
        ("execution_mode", "physical", "simulaciones locales"),
    ],
)
def test_rejects_unimplemented_design_options(field, value, message):
    with pytest.raises(RequestError, match=message):
        parse_run_request(cenfl_request(**{field: value}))


def test_rejects_disconnect_for_unconfigured_peer():
    request = cenfl_request()
    request["drop"] = {"worker": "WORKER_5", "round": 2, "seconds": 1}

    with pytest.raises(RequestError, match="no está en esta ejecución"):
        parse_run_request(request)


def test_rejects_disconnect_outside_run_rounds():
    request = cenfl_request()
    request["drop"] = {"worker": "WORKER_1", "round": 5, "seconds": 1}

    with pytest.raises(RequestError, match="dentro de las rondas"):
        parse_run_request(request)


def test_keeps_simulation_open_long_enough_to_observe_reconnection():
    request = cenfl_request()
    request["config"]["rounds"] = 10
    request["drop"] = {"worker": "WORKER_1", "round": 3, "seconds": 2}
    _, config, drop = parse_run_request(request)

    delay = ensure_reconnect_observable(config, drop)

    assert delay > 0
    assert delay == config.round_delay
    assert ensure_reconnect_observable(config, None) == delay


# ---------------------------------------------------------------- semidescentralizado
import json
import time

from dashboard import server as dash


def semi_request(network=None, **overrides):
    config = {"dataset": "bank", "method": "fedavgm", "policy": "bandit", "n_clients": 3, "rounds": 3,
              "scheme": "noniid", "alpha": 0.5, "min_js": 0.0, "round_timeout": 5.0, "round_retries": 1,
              "retry_interval": 0.5, "connect_timeout": 30.0, "momentum_handoff": "transfer"}
    config.update(overrides)
    req = {"architecture": "semi", "config": config}
    if network is not None:
        req["network"] = network
    return req


def test_semi_request_valida_y_construye_la_config():
    run_id, cfg, net = dash.parse_semi_request(
        semi_request({"heterogeneo": True, "bw_min": 0.5, "bw_max": 5, "degradar": 2, "fallo_agregador": 3}))
    assert run_id.startswith("dashboard_semi_") and cfg.method == "fedavgm" and cfg.dataset == "bank"
    assert net == {"heterogeneo": True, "bw_min": 0.5, "bw_max": 5.0, "degradar": 2, "fallo_agregador": 3}


@pytest.mark.parametrize(("network", "overrides", "message"), [
    (None, {"method": "scaffold"}, "method"),
    (None, {"n_clients": 30}, "entre 2 y 12"),
    ({"degradar": 2}, {}, "red heterogénea"),
    ({"heterogeneo": True, "fallo_agregador": 9}, {}, "dentro de las rondas"),
    ({"heterogeneo": True, "bw_min": 5, "bw_max": 1}, {}, "ancho de banda"),
    (None, {"lr": "0.1"}, "numérico"),
])
def test_semi_request_rechaza_valores_invalidos(network, overrides, message):
    with pytest.raises(RequestError, match=message):
        dash.parse_semi_request(semi_request(network, **overrides))


def test_watch_rechaza_nombres_peligrosos():
    for nombre in ("../x", "a/b", "", "a" * 90):
        with pytest.raises(RequestError):
            dash.watch_run({"run": nombre})


@pytest.mark.integration
def test_semi_desde_el_dashboard_de_extremo_a_extremo(tmp_path, monkeypatch):
    if not os.path.exists(datasets.ruta_por_defecto("bank")):
        pytest.skip("falta data/bank-additional-full.csv")
    monkeypatch.setattr(dash, "RESULTS_DIR", tmp_path)
    run_id, _ = dash.start_run(semi_request({"heterogeneo": True, "bw_min": 1, "bw_max": 10}))
    fin = time.time() + 90
    while time.time() < fin and dash.snapshot()["run"]["status"] == "running":
        time.sleep(0.5)
    snap = dash.snapshot()
    assert snap["run"]["status"] == "completed", snap["run"]["error"]
    assert snap["run"]["architecture"] == "semi" and snap["run"]["rounds_completed"] == 3
    assert [m["aggregator"] for m in snap["metrics"]] and snap["trace"]
    assert {p["id"] for p in snap["clients"]} == {"PEER_1", "PEER_2", "PEER_3"}
    assert all(p["bw_mbps"] for p in snap["clients"])
    assert snap["comm"]["bytes_data"] > 0 and "first" in snap["comm"]["handoffs"]
    json.dumps(snap, allow_nan=False)                               # serializable para la API
    # observar la misma carpeta como si fuera la demo fisica
    dash._RUN["status"] = "completed"
    assert dash.watch_run({"run": run_id}) == run_id
    vista = dash.snapshot()
    assert vista["run"]["mode"] == "watch" and vista["run"]["status"] == "completed"
    assert any(r["run"] == run_id for r in dash.list_results())


# ---------------------------------------------------------------- conexiones: procesos y resultados
from dashboard import conexiones as cx


def test_args_del_orquestador_validan_la_config():
    args = cx.args_orquestador({"n_clients": 5, "dataset": "bank", "method": "fedavgm", "policy": "bandit"}, "demo_1")
    assert args[-2:] == ["--run-name", "demo_1"] and "--n-clients" in args and "fedavgm" in args
    for config, run in (({"policy": "x"}, "r"), ({"comando": "rm"}, "r"), ({"n_clients": 5}, "../r")):
        with pytest.raises(cx.ConexionError):
            cx.args_orquestador(config, run)


def test_args_del_peer_y_experimentos():
    assert cx.args_peer({"id": "Erick", "master": "192.168.1.50", "dataset": "bank"})[:4] == ["--id", "Erick", "--master", "192.168.1.50"]
    for malo in ({"id": "a b", "master": "1.2.3.4"}, {"id": "E", "master": "1.2.3.4; rm"}, {"id": "E", "master": "x", "dataset": "mnist"}):
        with pytest.raises(cx.ConexionError):
            cx.args_peer(malo)
    assert "--seeds" in cx.args_experimento("grilla", {"datasets": ["bank"], "seeds": [1, 2]}, "/tmp/r")
    with pytest.raises(cx.ConexionError):
        cx.args_experimento("grilla", {"datasets": ["bank"], "out": "../fuera"}, "/tmp/r")
    with pytest.raises(cx.ConexionError):
        cx.lanzar("x", "shell", [], "/tmp/r")


def test_descargas_solo_dentro_de_results(tmp_path):
    (tmp_path / "run1" / "checkpoints").mkdir(parents=True)
    (tmp_path / "run1" / "checkpoints" / "latest.npz").write_bytes(b"x")
    assert cx.ruta_descarga(tmp_path, "run1", "checkpoints/latest.npz").name == "latest.npz"
    for run, nombre in (("..", "summary.json"), ("run1", "../../etc/passwd"), ("run1", "keys/MASTER.key"), ("run1", "summary.json")):
        with pytest.raises(cx.ConexionError):
            cx.ruta_descarga(tmp_path, run, nombre)


def test_particion_asocia_cada_fila_a_su_peer(tmp_path):
    (tmp_path / "partition_statistics.csv").write_text(
        "scheme,cliente,total,n_no,n_yes,pct_no,pct_yes,js_vs_global\n"
        "noniid,cliente_1,10,9,1,90,10,0.1\nnoniid,cliente_2,20,5,15,25,75,0.3\n", encoding="utf-8")
    eventos = [{"event": "partition_sent", "client": "Erick", "detail": "posicion 1, n=20"},
               {"event": "partition_sent", "client": "BRYAN", "detail": "posicion 0, n=10"}]
    p = cx.particion(tmp_path, eventos)
    assert p["classes"] == ["no", "yes"] and [x["id"] for x in p["peers"]] == ["BRYAN", "Erick"]
    assert p["peers"][1]["hist"] == [5, 15]


def test_demo_fisica_con_orquestador_de_respaldo():
    from dashboard import conexiones as cx
    assert cx.args_respaldo("172.23.1.1") == ["--id", "MASTER2", "--port", "8082", "--respaldo-de", "172.23.1.1:8080"]
    assert cx.args_respaldo("172.23.1.1:9000")[-1] == "172.23.1.1:9000"
    args = cx.args_peer({"id": "Erick", "master": "172.23.1.1", "advertise": "172.23.1.5",
                         "respaldo": "172.23.1.9:8082"})
    assert args[args.index("--respaldo") + 1] == "172.23.1.9:8082" and "--advertise" in args
    for malo in ("172.23.1.9:abc", "172.23.1.9; rm -rf /", 8082):
        with pytest.raises(cx.ConexionError):
            cx.args_peer({"id": "Erick", "master": "172.23.1.1", "respaldo": malo})
    with pytest.raises(cx.ConexionError):
        cx.args_respaldo("$(whoami)")


def test_claves_locales_no_cuenta_el_comentario(tmp_path):
    from dashboard import conexiones as cx
    (tmp_path / "authorized.txt").write_text("# ID=clave publica\nA=04AB\nB=04CD\n", encoding="utf-8")
    (tmp_path / "A.key").write_text("00", encoding="utf-8")
    assert cx.claves_locales(tmp_path) == {"private_ids": ["A"], "authorized": 2}


def test_orquestador_acepta_alpha_libre_y_agregador_fijo():
    from dashboard import conexiones as cx
    args = cx.args_orquestador({"n_clients": 6, "scheme": "noniid", "alpha": 0.05, "policy": "fixed",
                                "fixed_aggregator": "Erick"}, "pc_fija")
    assert args[args.index("--alpha") + 1] == "0.05" and args[args.index("--fixed-aggregator") + 1] == "Erick"
    assert "--fixed-aggregator" not in cx.args_orquestador({"policy": "rr", "fixed_aggregator": ""}, "pc_rr")
    with pytest.raises(cx.ConexionError):
        cx.args_orquestador({"policy": "fixed", "fixed_aggregator": "a;b"}, "pc_x")
