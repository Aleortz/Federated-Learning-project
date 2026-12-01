"""FL semidescentralizado de extremo a extremo: orquestador + peers con sockets reales en 127.0.0.1."""
import csv
import os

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
