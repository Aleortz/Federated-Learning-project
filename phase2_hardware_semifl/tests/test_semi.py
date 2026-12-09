"""FL semidescentralizado de extremo a extremo: orquestador + peers con sockets reales en 127.0.0.1."""
import copy
import csv
import json
import os
import tempfile

import pytest

from common import fl_config
from scripts.run_semi_local import simular_semi


def _cfg(tmp_path, **kw):
    base = dict(n_clients=3, rounds=3, round_timeout=5, results_dir=str(tmp_path / "results"),
                connect_timeout=30, partition_timeout=30, log_level="WARNING", retry_interval=0.5)
    return fl_config.cargar(**{**base, **kw})


def _filas(out, nombre):
    with open(os.path.join(out, nombre), encoding="utf-8") as f:
        return list(csv.DictReader(f))


@pytest.mark.integration
def test_semi_round_robin_rota_el_agregador_y_aprende(tmp_path, ds):
    resumen, out, _ = simular_semi(_cfg(tmp_path, policy="rr", run_name="semi_rr"), graficos=False, dataset=ds)
    assert resumen["rounds_completed"] == 3 and resumen["rounds_failed"] == 0 and not resumen["aborted"]
    g = _filas(out, "global_metrics.csv")
    assert [f["aggregator"] for f in g] == ["PEER_1", "PEER_2", "PEER_3"]       # cambia en cada ronda
    assert all(f["responded"] == "3" for f in g)
    assert resumen["final_test_accuracy"] > 0.80
    # el plano de datos (updates y globales) lo cuenta el agregador; el orquestador no lo ve pasar
    assert all(int(f["bytes_update"]) > 0 and int(f["bytes_global"]) > 0 for f in g)
    assert resumen["candidates"] == ["PEER_1", "PEER_2", "PEER_3"]
    eventos = {f["event"] for f in _filas(out, "events.csv")}
    assert {"probe_done", "aggregator_selected", "round_aggregated"} <= eventos


@pytest.mark.integration
def test_semi_caida_del_agregador_y_recuperacion(tmp_path, ds):
    cfg = _cfg(tmp_path, policy="bandit", rounds=4, round_timeout=3, round_retries=2, run_name="semi_fallo")
    resumen, out, _ = simular_semi(cfg, fallo_agregador=2, graficos=False, dataset=ds)
    assert resumen["rounds_completed"] == 4 and resumen["rounds_failed"] == 1 and not resumen["aborted"]
    g = _filas(out, "global_metrics.csv")
    caida = [f for f in g if f["aggregated"] == "0"][0]
    assert float(caida["reward"]) == -1.0 and "round_report" in caida["failed_reason"]
    siguiente = g[g.index(caida) + 1]
    assert siguiente["aggregated"] == "1" and int(siguiente["models_resent"]) == 3   # se reenvia el modelo a todos
    assert siguiente["version"] == str(int(caida["version"]) + 1)                     # el modelo no avanzo en la caida
    traza = _filas(out, "policy_trace.csv")
    assert len(traza) == len(g)


@pytest.mark.integration
def test_semi_caida_del_orquestador_toma_el_control_el_respaldo(tmp_path, ds):
    """El primario muere tras enviar el plan de la ronda 3; el respaldo (MASTER2) sigue con el mismo
    modelo y la memoria del agente, y completa las rondas pedidas."""
    cfg = _cfg(tmp_path, policy="bandit", rounds=5, round_timeout=3, run_name="semi_caida_orq")
    resumen, out, _ = simular_semi(cfg, caida_orquestador=3, failover_s=1.5, graficos=False, dataset=ds)
    prim = resumen["primary"]
    assert prim["rounds_completed"] == 2 and "caida simulada" in prim["aborted"]
    assert resumen["orchestrator_id"] == "MASTER2" and resumen["took_over_at_round"] == 4
    assert resumen["rounds_completed"] == 3 and not resumen["aborted"]          # 2 + 3 = las 5 pedidas
    assert resumen["final_test_accuracy"] > 0.80
    g = _filas(out, "global_metrics.csv")
    assert g[0]["round"] == "4" and g[0]["version"] == "3"       # la ronda 3 se perdio; sigue desde v2
    assert int(g[0]["models_resent"]) == 3                       # reenvia el modelo a todos
    eventos = [f["event"] for f in _filas(out, "events.csv")]
    assert eventos.index("primary_lost") < eventos.index("takeover") < eventos.index("resumed")
    # el agente conserva lo aprendido por el primario (PEER_1 y PEER_2 ya tenian visitas)
    n0 = json.loads(_filas(out, "policy_trace.csv")[0]["N"])
    assert n0["PEER_1"] > 0 and n0["PEER_2"] > 0


@pytest.mark.integration
def test_semi_respaldo_sale_sin_actuar_si_el_primario_termina(tmp_path, ds):
    cfg = _cfg(tmp_path, policy="rr", rounds=2, run_name="semi_respaldo_ok")
    from master_edge.run_orquestador import ejecutar_orquestador
    import threading
    from common.simulacion import claves_temporales, puerto_libre
    from worker_node.peer import Peer
    with tempfile.TemporaryDirectory() as kd:
        ids = ["PEER_1", "PEER_2", "PEER_3"]
        claves_temporales(kd, ["MASTER", "MASTER2"] + ids)
        port, port_r, res, peers = puerto_libre(), puerto_libre(), {}, []
        cfg_r = copy.copy(cfg)
        cfg_r.run_name = "semi_respaldo_ok_r"
        t = threading.Thread(target=lambda: res.update(r=ejecutar_orquestador(
            cfg_r, kd, port_r, graficos=False, bind_host="127.0.0.1", dataset=ds, mi_id="MASTER2",
            respaldo_de=("127.0.0.1", port), failover_s=1.0)), daemon=True)

        def lanzar(orq):
            t.start()
            for p in ids:
                peer = Peer(p, "127.0.0.1", port, puerto_libre(), "127.0.0.1", kd, dataset=ds, reconnect_s=0.5,
                            bind_host="127.0.0.1", respaldo=("MASTER2", "127.0.0.1", port_r))
                peers.append(peer.start())
                threading.Thread(target=peer.run, daemon=True).start()
        try:
            resumen, _ = ejecutar_orquestador(cfg, kd, port, tras_arrancar=lanzar, graficos=False,
                                              bind_host="127.0.0.1", dataset=ds)
            t.join(timeout=30)
        finally:
            for p in peers:
                p.stop()
    assert resumen["rounds_completed"] == 2
    assert res["r"][0]["backup_action"] == "fin" and res["r"][0]["attempts"] == 0


@pytest.mark.integration
def test_semi_politica_fija_con_agregador_elegido(tmp_path, ds):
    cfg = _cfg(tmp_path, policy="fixed", fixed_aggregator="PEER_2", rounds=2, run_name="semi_fija")
    resumen, _, _ = simular_semi(cfg, graficos=False, dataset=ds)
    assert resumen["aggregator_counts"] == {"PEER_2": 2}
    # un peer fijo que no existe: rondas fallidas y aborto controlado (no excepcion)
    cfg = _cfg(tmp_path, policy="fixed", fixed_aggregator="NO_EXISTE", rounds=2, round_retries=0, run_name="semi_fija_mal")
    resumen, _, _ = simular_semi(cfg, graficos=False, dataset=ds)
    assert resumen["rounds_completed"] == 0 and "no pudo elegir" in resumen["aborted"]


def test_calidad_local_de_los_datos_del_peer():
    import numpy as np
    from worker_node.peer import calidad_local
    X = np.array([[0, 1], [0, 1], [1, 0], [1, 1]], dtype=float)
    q = calidad_local(X, np.array([0, 0, 0, 1]), 2, ["a", "b"], global_hist=[50, 50], n_total=100)
    assert q["n"] == 4 and q["hist"] == [3, 1] and q["share"] == 0.04 and q["imbalance_ratio"] == 3.0
    assert q["duplicates"] == 1 and 0 < q["js_vs_global"] < 1 and 0 < q["label_entropy"] < 1
    q = calidad_local(X, np.array([0, 0, 0, 0]), 2, ["a", "b"], global_hist=[50, 50])
    assert q["classes_missing"] == ["b"] and q["imbalance_ratio"] is None and q["label_entropy"] == 0.0


@pytest.mark.integration
def test_semi_cada_peer_conoce_la_config_y_la_calidad_de_sus_datos(tmp_path, ds):
    cfg = _cfg(tmp_path, policy="bandit", method="fedprox", scheme="noniid", alpha=0.5, rounds=2,
               run_name="semi_estado", min_js=0)
    simular_semi(cfg, graficos=False, dataset=ds, estado_dir=str(tmp_path / "peer_status"))
    total = 0
    for p in ("PEER_1", "PEER_2", "PEER_3"):
        with open(tmp_path / "peer_status" / f"{p}.json", encoding="utf-8") as f:
            e = json.load(f)
        ex, q = e["experiment"], e["quality"]
        assert (ex["scheme"], ex["alpha"], ex["method"], ex["policy"]) == ("noniid", 0.5, "fedprox", "bandit")
        assert q["n"] == sum(q["hist"]) and "js_vs_global" in q and len(e["rounds"]) == 2
        assert e["phase"].startswith("terminado")
        total += q["share"]
    assert abs(total - 1.0) < 1e-3                    # las proporciones de los peers suman el 100 %


@pytest.mark.integration
def test_semi_el_peer_recibe_el_dataset_del_orquestador(tmp_path):
    """Los peers arrancan sin dataset (auto): el orquestador les manda dataset y semilla."""
    cfg = _cfg(tmp_path, policy="rr", rounds=1, run_name="semi_auto", max_rows=3000)
    resumen, _, _ = simular_semi(cfg, graficos=False, peers_auto=True, estado_dir=str(tmp_path / "st"))
    assert resumen["rounds_completed"] == 1 and not resumen["aborted"]
    with open(tmp_path / "st" / "PEER_1.json", encoding="utf-8") as f:
        assert json.load(f)["dataset"] == cfg.dataset
