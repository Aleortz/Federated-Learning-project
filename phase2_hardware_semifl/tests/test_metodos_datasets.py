"""
Metodos de agregacion (FedProx, FedAvgM), modelo softmax, AUC y datasets del examen final.
Los tests que necesitan un CSV de data/ se omiten si el archivo no esta.
"""
import csv
import os
import subprocess
import sys

import numpy as np
import pytest

from common import aggregation, datasets, fl_config, metrics
from common.aggregation import AgregadorFedAvgM, UpdateInvalido, crear_agregador, fedavg
from common.model import LogisticModel, SoftmaxModel, como_b, crear_modelo
from worker_node.logistic_model import EntrenadorLocal

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _hay(nombre):
    return os.path.exists(datasets.ruta_por_defecto(nombre))


def _toy(n=400, d=6, c=3, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, d))
    Wv = rng.normal(size=(d, c))
    y = np.argmax(X @ Wv + 0.3 * rng.normal(size=(n, c)), axis=1)
    return X, y


# ---------------------------------------------------------------- metricas
def test_auc_con_valores_conocidos():
    assert metrics.auc_macro([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert metrics.auc_macro([0, 1], [0.5, 0.5]) == pytest.approx(0.5)            # empate
    assert np.isnan(metrics.auc_macro([1, 1], [0.2, 0.3]))                         # una sola clase


def test_auc_multiclase_perfecta():
    y = np.array([0, 1, 2, 0, 1, 2])
    p = np.eye(3)[y] * 0.8 + 0.1
    assert metrics.auc_macro(y, p, 3) == pytest.approx(1.0)


# ---------------------------------------------------------------- modelo softmax
def test_softmax_aprende_y_valida_formas():
    X, y = _toy()
    m = SoftmaxModel(6, 3)
    antes = m.loss(X, y)
    m.entrenar(X, y, epochs=5, batch_size=32, lr=0.5, seed=1)
    ev = m.evaluar(X, y)
    assert m.loss(X, y) < antes and ev["accuracy"] > 0.7 and np.array(ev["confusion"]).shape == (3, 3)
    with pytest.raises(ValueError, match="forma"):
        m.set_params(np.zeros(6), np.zeros(3))
    assert isinstance(crear_modelo(6, 2), LogisticModel) and isinstance(crear_modelo(6, 3), SoftmaxModel)


def test_como_b():
    assert como_b(np.array([0.5])) == 0.5 and isinstance(como_b(0.5), float)
    assert como_b([1, 2, 3]).shape == (3,)


# ---------------------------------------------------------------- FedProx
@pytest.mark.parametrize("c", [2, 3])
def test_fedprox_con_mu_cero_es_fedavg_y_con_mu_grande_se_queda_cerca(c):
    X, y = _toy(c=c)
    W0 = np.zeros(6) if c == 2 else np.zeros((6, c))
    b0 = 0.0 if c == 2 else np.zeros(c)
    r0 = EntrenadorLocal(X, y, c).ronda(W0, b0, 3, 32, 0.5, 0.0, seed=4)
    rp = EntrenadorLocal(X, y, c).ronda(W0, b0, 3, 32, 0.5, 0.0, seed=4, mu=0.0)
    assert np.array_equal(r0["W"], rp["W"])
    rg = EntrenadorLocal(X, y, c).ronda(W0, b0, 3, 32, 0.5, 0.0, seed=4, mu=1.0)
    assert np.linalg.norm(rg["W"] - W0) < np.linalg.norm(r0["W"] - W0)


# ---------------------------------------------------------------- FedAvgM
def test_fedavgm_con_beta_cero_es_fedavg():
    Wg, bg = np.array([1.0, 1.0]), 0.5
    Wa, ba = np.array([0.6, 0.8]), 0.1
    W, b = AgregadorFedAvgM(beta=0.0, lr_servidor=1.0).agregar(Wg, bg, Wa, ba)
    assert np.allclose(W, Wa) and b == pytest.approx(ba)


def test_fedavgm_valores_conocidos_y_estado():
    srv = AgregadorFedAvgM(beta=0.5, lr_servidor=1.0)
    W1, _ = srv.agregar(np.array([1.0]), 0.0, np.array([0.8]), 0.0)     # delta 0.2 -> v 0.2 -> 0.8
    assert W1 == pytest.approx([0.8])
    W2, _ = srv.agregar(W1, 0.0, np.array([0.7]), 0.0)                  # delta 0.1 -> v 0.5*0.2+0.1=0.2 -> 0.6
    assert W2 == pytest.approx([0.6])
    otro = AgregadorFedAvgM(beta=0.5)
    otro.cargar(srv.estado())                                            # handoff: el nuevo agregador sigue igual
    W3a, _ = srv.agregar(W2, 0.0, np.array([0.55]), 0.0)
    W3b, _ = otro.agregar(W2, 0.0, np.array([0.55]), 0.0)
    assert np.allclose(W3a, W3b)
    reset = AgregadorFedAvgM(beta=0.5)                                   # sin handoff: v = 0
    W3c, _ = reset.agregar(W2, 0.0, np.array([0.55]), 0.0)
    assert not np.allclose(W3a, W3c)


def test_fedavgm_multiclase_y_estado_invalido():
    srv = crear_agregador("fedavgm", 0.9, 1.0)
    W, b = srv.agregar(np.ones((4, 3)), np.zeros(3), np.zeros((4, 3)), np.ones(3))
    assert W.shape == (4, 3) and b.shape == (3,)
    with pytest.raises(UpdateInvalido):
        srv.cargar({"vW": np.full((4, 3), np.nan), "vb": np.zeros(3)})
    assert not crear_agregador("fedprox").con_estado
    with pytest.raises(ValueError):
        crear_agregador("scaffold")


def test_fedavg_y_validacion_multiclase():
    ups = [(np.ones((3, 2)), np.zeros(2), 1), (3 * np.ones((3, 2)), np.ones(2), 3)]
    W, b, pesos = fedavg(ups)
    assert np.allclose(W, 2.5) and np.allclose(b, 0.75) and pesos == [0.25, 0.75]
    with pytest.raises(UpdateInvalido, match="dimension"):
        aggregation.validar_parametros(np.ones((3, 2)), np.zeros(3), 3, 2 + 1)
    W, b, _ = fedavg([(np.ones(3), 0.5, 2), (np.zeros(3), 0.0, 2)])         # binario intacto
    assert isinstance(b, float) and b == pytest.approx(0.25)


def test_config_valida_metodos_y_datasets():
    fl_config.cargar(dataset="bank", method="fedavgm", momentum_handoff="reset").validar()
    for malo in ({"method": "scaffold"}, {"dataset": "mnist"}, {"momentum_handoff": "x"}, {"server_momentum": 1.0}):
        with pytest.raises(ValueError):
            fl_config.cargar(**malo).validar()


# ---------------------------------------------------------------- datasets
@pytest.mark.skipif(not _hay("bank"), reason="falta data/bank-additional-full.csv")
def test_bank_sin_duration_y_splits():
    ds = datasets.cargar("bank")
    assert ds.n_classes == 2 and "duration" not in ds.feature_names and len(ds.y) == 41188
    assert len(set(ds.train_idx) & set(ds.test_idx)) == 0


def _huella_en_otro_proceso(nombre, **kw):
    codigo = (f"from common import datasets; print(datasets.cargar({nombre!r}, **{kw!r}).huella())")
    r = subprocess.run([sys.executable, "-c", codigo], cwd=BASE, capture_output=True, text=True, timeout=300,
                       env={**os.environ, "PYTHONHASHSEED": "123"})
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.mark.skipif(not _hay("agnews"), reason="falta data/agnews_train.csv")
def test_agnews_huella_identica_en_otro_proceso():
    """El hashing usa crc32: la matriz no cambia entre procesos (hash() de Python si cambiaria)."""
    kw = {"max_rows": 2000, "hash_dim": 256}
    ds = datasets.cargar("agnews", **kw)
    assert ds.X.shape == (2000, 256) and ds.n_classes == 4 and np.bincount(ds.y).min() >= 490
    assert _huella_en_otro_proceso("agnews", **kw) == ds.huella()


# ---------------------------------------------------------------- de extremo a extremo
def _filas(out, nombre):
    with open(os.path.join(out, nombre), encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _cfg(tmp_path, **kw):
    base = dict(n_clients=3, rounds=4, round_timeout=8, results_dir=str(tmp_path / "results"), connect_timeout=30,
                partition_timeout=30, log_level="WARNING", retry_interval=0.5, policy="rr")
    return fl_config.cargar(**{**base, **kw})


@pytest.mark.integration
@pytest.mark.skipif(not _hay("bank"), reason="falta data/bank-additional-full.csv")
@pytest.mark.parametrize("handoff", ["transfer", "reset"])
def test_semi_fedavgm_handoff_entre_agregadores(tmp_path, handoff):
    from scripts.run_semi_local import simular_semi
    cfg = _cfg(tmp_path, dataset="bank", method="fedavgm", momentum_handoff=handoff, run_name=f"avgm_{handoff}")
    resumen, out, _ = simular_semi(cfg, graficos=False)
    assert resumen["rounds_completed"] == 4 and not resumen["aborted"]
    g = _filas(out, "global_metrics.csv")
    assert [f["aggregator"] for f in g] == ["PEER_1", "PEER_2", "PEER_3", "PEER_1"]
    assert g[0]["handoff"] == "first" and g[0]["state_holder"] == ""
    assert [f["state_holder"] for f in g[1:]] == ["PEER_1", "PEER_2", "PEER_3"]
    if handoff == "transfer":
        assert [f["handoff"] for f in g[1:]] == ["received"] * 3
        assert all(int(f["bytes_handoff"]) > 0 for f in g[1:]) and resumen["bytes_handoff_total"] > 0
    else:
        assert [f["handoff"] for f in g[1:]] == ["reset"] * 3 and resumen["bytes_handoff_total"] == 0
    assert resumen["final_test_accuracy"] > 0.85


@pytest.mark.integration
@pytest.mark.skipif(not _hay("diabetes"), reason="falta data/diabetes_012_health_indicators_BRFSS2015.csv")
def test_semi_fedprox_multiclase_diabetes(tmp_path):
    from scripts.run_semi_local import simular_semi
    cfg = _cfg(tmp_path, dataset="diabetes", method="fedprox", mu=0.01, rounds=3, scheme="noniid", alpha=0.5,
               min_js=0.0, run_name="prox_diab")
    resumen, out, _ = simular_semi(cfg, graficos=False)
    assert resumen["rounds_completed"] == 3 and resumen["method"] == "fedprox"
    assert np.isfinite(resumen["final_test_auc_macro"]) and len(resumen["final_confusion_matrix"]) == 3
    assert {f["method"] for f in _filas(out, "global_metrics.csv")} == {"fedprox"}
